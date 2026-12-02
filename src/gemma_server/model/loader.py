"""Unified inference backend abstraction for Tiny Gemma and Hugging Face Gemma.

Both backends expose the exact same low-level primitives to the continuous
batching engine:
- `format_chat(messages)` -> formatted Gemma prompt string
- `encode(text)` / `decode_token(id)` / `token_label(id)`
- `create_kv_cache()` -> opaque per-sequence cache state
- `prefill(prompt_ids, kv_cache)` -> next-token logits `[vocab_size]`
- `decode_batch(token_ids, positions, kv_caches)` -> logits `[B, vocab_size]`
- `forward_no_cache(full_token_ids)` -> next-token logits `[vocab_size]` (for KV-OFF mode)

This design lets you learn every tensor operation in `TinyGemmaBackend` and then
flip `GEMMA_MODE=huggingface GEMMA_MODEL_ID=google/gemma-3-270m-it` to serve
real pretrained Gemma weights through the exact same scheduler, sampler, and API.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch
from safetensors.torch import load_file

from gemma_server.config import GemmaArchConfig, ServerConfig
from gemma_server.engine.kv_cache import SequenceKVCache
from gemma_server.model.gemma import GemmaForCausalLM
from gemma_server.model.tiny_trainer import train_and_save_tiny_gemma
from gemma_server.model.tokenizer import TinyGemmaTokenizer

logger = logging.getLogger(__name__)


@dataclass
class ModelMetadata:
    """Architectural summary displayed by /health, /v1/models, and the UI."""

    model_name: str
    mode: str
    device: str
    dtype: str
    parameter_count: int
    vocab_size: int
    num_layers: int
    hidden_size: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    max_seq_len: int


class InferenceBackend(Protocol):
    metadata: ModelMetadata
    stop_token_ids: set[int]

    def format_chat(self, messages: list[dict[str, str]]) -> str: ...
    def encode(self, text: str) -> list[int]: ...
    def decode_token(self, token_id: int) -> str: ...
    def decode(self, token_ids: list[int]) -> str: ...
    def token_label(self, token_id: int) -> str: ...
    def create_kv_cache(self) -> Any: ...
    def cache_used_bytes(self, kv_cache: Any) -> int: ...
    def cache_allocated_bytes(self, kv_cache: Any) -> int: ...
    def cache_seq_len(self, kv_cache: Any) -> int: ...
    def prefill(self, prompt_ids: list[int], kv_cache: Any | None) -> torch.Tensor: ...
    def decode_batch(
        self,
        token_ids: list[int],
        positions: list[int],
        kv_caches: list[Any],
    ) -> torch.Tensor: ...
    def forward_no_cache(self, full_token_ids: list[int]) -> torch.Tensor: ...


def _resolve_dtype(name: str, device: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
    }
    dt = mapping.get(name.lower(), torch.float32)
    if device == "cpu" and dt == torch.float16:
        return torch.float32
    return dt


class TinyGemmaBackend:
    """Runs our from-scratch PyTorch `GemmaForCausalLM` with explicit `SequenceKVCache`."""

    def __init__(self, server_config: ServerConfig) -> None:
        self.device = torch.device(server_config.device)
        self.dtype = _resolve_dtype(server_config.dtype, server_config.device)
        ckpt_dir: Path = server_config.tiny_checkpoint_dir

        weights_path = ckpt_dir / "model.safetensors"
        config_path = ckpt_dir / "config.json"
        tok_path = ckpt_dir / "tokenizer.json"

        if not (weights_path.exists() and config_path.exists() and tok_path.exists()):
            logger.info("Tiny Gemma checkpoint not found at %s — training quick educational weights...", ckpt_dir)
            train_and_save_tiny_gemma(ckpt_dir, verbose=True)

        arch_dict = json.loads(config_path.read_text(encoding="utf-8"))
        self.arch_config = GemmaArchConfig(**arch_dict)
        self.max_seq_len = min(server_config.max_seq_len, self.arch_config.max_position_embeddings)

        self.tokenizer = TinyGemmaTokenizer.load(tok_path)
        self.model = GemmaForCausalLM(self.arch_config)
        state_dict = load_file(str(weights_path), device="cpu")
        self.model.load_state_dict(state_dict)
        self.model.to(device=self.device, dtype=self.dtype)
        self.model.eval()

        self.stop_token_ids = set(self.tokenizer.stop_token_ids)
        self.metadata = ModelMetadata(
            model_name=server_config.served_model_name,
            mode="tiny-gemma",
            device=str(self.device),
            dtype=str(self.dtype).replace("torch.", ""),
            parameter_count=self.model.parameter_count(),
            vocab_size=self.arch_config.vocab_size,
            num_layers=self.arch_config.num_hidden_layers,
            hidden_size=self.arch_config.hidden_size,
            num_attention_heads=self.arch_config.num_attention_heads,
            num_kv_heads=self.arch_config.num_key_value_heads,
            head_dim=self.arch_config.head_dim,
            max_seq_len=self.max_seq_len,
        )

    def format_chat(self, messages: list[dict[str, str]]) -> str:
        return self.tokenizer.apply_chat_template(messages)

    def encode(self, text: str) -> list[int]:
        ids = self.tokenizer.encode(text, add_bos=True)
        return ids[: self.max_seq_len - 1]

    def decode_token(self, token_id: int) -> str:
        return self.tokenizer.decode_token(token_id)

    def decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    def token_label(self, token_id: int) -> str:
        return self.tokenizer.token_label(token_id)

    def create_kv_cache(self) -> SequenceKVCache:
        return SequenceKVCache(
            num_layers=self.arch_config.num_hidden_layers,
            num_kv_heads=self.arch_config.num_key_value_heads,
            head_dim=self.arch_config.head_dim,
            max_seq_len=self.max_seq_len,
            dtype=self.dtype,
            device=self.device,
        )

    def cache_used_bytes(self, kv_cache: SequenceKVCache | None) -> int:
        return kv_cache.used_bytes() if kv_cache is not None else 0

    def cache_allocated_bytes(self, kv_cache: SequenceKVCache | None) -> int:
        return kv_cache.allocated_bytes() if kv_cache is not None else 0

    def cache_seq_len(self, kv_cache: SequenceKVCache | None) -> int:
        return kv_cache.seq_len if kv_cache is not None else 0

    @torch.inference_mode()
    def prefill(self, prompt_ids: list[int], kv_cache: SequenceKVCache | None) -> torch.Tensor:
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        positions = torch.arange(len(prompt_ids), dtype=torch.long, device=self.device).unsqueeze(0)
        caches = [kv_cache] if kv_cache is not None else None
        logits = self.model(input_ids, positions=positions, kv_caches=caches)
        return logits[0, -1, :]

    @torch.inference_mode()
    def decode_batch(
        self,
        token_ids: list[int],
        positions: list[int],
        kv_caches: list[SequenceKVCache],
    ) -> torch.Tensor:
        # Single batched forward pass: [B, 1] token IDs & [B, 1] positions
        input_tensor = torch.tensor(token_ids, dtype=torch.long, device=self.device).unsqueeze(1)
        pos_tensor = torch.tensor(positions, dtype=torch.long, device=self.device).unsqueeze(1)
        logits = self.model(input_tensor, positions=pos_tensor, kv_caches=kv_caches)
        return logits[:, -1, :]  # [B, vocab_size]

    @torch.inference_mode()
    def forward_no_cache(self, full_token_ids: list[int]) -> torch.Tensor:
        # Recompute the entire sequence from scratch without KV caching!
        truncated = full_token_ids[-self.max_seq_len :]
        input_ids = torch.tensor([truncated], dtype=torch.long, device=self.device)
        positions = torch.arange(len(truncated), dtype=torch.long, device=self.device).unsqueeze(0)
        logits = self.model(input_ids, positions=positions, kv_caches=None)
        return logits[0, -1, :]


@dataclass
class _HFSequenceCache:
    """Wrapper holding Hugging Face `past_key_values` for a single active sequence."""

    past_key_values: Any = None
    seq_len: int = 0
    bytes_per_token: int = 0
    max_seq_len: int = 512


class HuggingFaceGemmaBackend:
    """Loads real pretrained `google/gemma-*` models via Hugging Face `transformers`.

    Supports Gemma 3 (e.g. `google/gemma-3-270m-it`, `google/gemma-3-1b-it`),
    Gemma 2 (`google/gemma-2-2b-it`), or any Hugging Face causal LM checkpoint.
    """

    def __init__(self, server_config: ServerConfig) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = torch.device(server_config.device)
        self.dtype = _resolve_dtype(server_config.dtype, server_config.device)
        self.model_id = server_config.model_id
        self.max_seq_len = server_config.max_seq_len

        logger.info("Loading Hugging Face model %s on %s (%s)...", self.model_id, self.device, self.dtype)
        token = server_config.hf_token
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, token=token)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            token=token,
            torch_dtype=self.dtype,
        )
        self.model.to(self.device)
        self.model.eval()

        cfg = self.model.config
        # Handle nested text_config (e.g., multimodal Gemma 3 configs)
        text_cfg = getattr(cfg, "text_config", cfg)
        num_layers = int(getattr(text_cfg, "num_hidden_layers", 18))
        hidden_size = int(getattr(text_cfg, "hidden_size", 1152))
        num_heads = int(getattr(text_cfg, "num_attention_heads", 4))
        num_kv_heads = int(getattr(text_cfg, "num_key_value_heads", num_heads))
        head_dim = int(getattr(text_cfg, "head_dim", hidden_size // max(num_heads, 1)))
        vocab_size = int(getattr(text_cfg, "vocab_size", len(self.tokenizer)))

        dtype_bytes = torch.tensor([], dtype=self.dtype).element_size()
        self._bytes_per_token = 2 * num_layers * num_kv_heads * head_dim * dtype_bytes

        self.stop_token_ids: set[int] = set()
        if self.tokenizer.eos_token_id is not None:
            if isinstance(self.tokenizer.eos_token_id, list):
                self.stop_token_ids.update(self.tokenizer.eos_token_id)
            else:
                self.stop_token_ids.add(int(self.tokenizer.eos_token_id))
        eot_id = self.tokenizer.convert_tokens_to_ids("<end_of_turn>")
        if isinstance(eot_id, int) and eot_id >= 0:
            self.stop_token_ids.add(eot_id)

        self.metadata = ModelMetadata(
            model_name=self.model_id,
            mode="huggingface",
            device=str(self.device),
            dtype=str(self.dtype).replace("torch.", ""),
            parameter_count=sum(p.numel() for p in self.model.parameters()),
            vocab_size=vocab_size,
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            max_seq_len=self.max_seq_len,
        )

    def format_chat(self, messages: list[dict[str, str]]) -> str:
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        # Fallback to manual Gemma turn template
        parts = []
        for m in messages:
            role = "model" if m.get("role") == "assistant" else "user"
            parts.append(f"<start_of_turn>{role}\n{m.get('content', '')}<end_of_turn>\n")
        parts.append("<start_of_turn>model\n")
        return "".join(parts)

    def encode(self, text: str) -> list[int]:
        ids = self.tokenizer.encode(text, add_special_tokens=True)
        return ids[: self.max_seq_len - 1]

    def decode_token(self, token_id: int) -> str:
        if token_id in self.stop_token_ids:
            return ""
        return self.tokenizer.decode([token_id], skip_special_tokens=True)

    def decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    def token_label(self, token_id: int) -> str:
        return self.tokenizer.decode([token_id], skip_special_tokens=False)

    def create_kv_cache(self) -> _HFSequenceCache:
        return _HFSequenceCache(
            past_key_values=None,
            seq_len=0,
            bytes_per_token=self._bytes_per_token,
            max_seq_len=self.max_seq_len,
        )

    def cache_used_bytes(self, kv_cache: _HFSequenceCache | None) -> int:
        return kv_cache.seq_len * kv_cache.bytes_per_token if kv_cache is not None else 0

    def cache_allocated_bytes(self, kv_cache: _HFSequenceCache | None) -> int:
        return self.cache_used_bytes(kv_cache)

    def cache_seq_len(self, kv_cache: _HFSequenceCache | None) -> int:
        return kv_cache.seq_len if kv_cache is not None else 0

    @torch.inference_mode()
    def prefill(self, prompt_ids: list[int], kv_cache: _HFSequenceCache | None) -> torch.Tensor:
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        outputs = self.model(input_ids=input_ids, use_cache=kv_cache is not None)
        if kv_cache is not None:
            kv_cache.past_key_values = outputs.past_key_values
            kv_cache.seq_len = len(prompt_ids)
        return outputs.logits[0, -1, :]

    @torch.inference_mode()
    def decode_batch(
        self,
        token_ids: list[int],
        positions: list[int],
        kv_caches: list[_HFSequenceCache],
    ) -> torch.Tensor:
        # Execute each sequence's cached decode step cleanly using its DynamicCache.
        # (For true GPU batched ragged decode across HF models, engines use
        # PagedAttention kernels like vLLM or FlashInfer.)
        logits_list: list[torch.Tensor] = []
        for tid, pos, cache in zip(token_ids, positions, kv_caches):
            inp = torch.tensor([[tid]], dtype=torch.long, device=self.device)
            pos_t = torch.tensor([[pos]], dtype=torch.long, device=self.device)
            outputs = self.model(
                input_ids=inp,
                position_ids=pos_t,
                past_key_values=cache.past_key_values,
                use_cache=True,
            )
            cache.past_key_values = outputs.past_key_values
            cache.seq_len += 1
            logits_list.append(outputs.logits[0, -1, :])
        return torch.stack(logits_list, dim=0)

    @torch.inference_mode()
    def forward_no_cache(self, full_token_ids: list[int]) -> torch.Tensor:
        truncated = full_token_ids[-self.max_seq_len :]
        input_ids = torch.tensor([truncated], dtype=torch.long, device=self.device)
        outputs = self.model(input_ids=input_ids, use_cache=False)
        return outputs.logits[0, -1, :]


def load_backend(config: ServerConfig) -> InferenceBackend:
    """Factory that loads either `TinyGemmaBackend` or `HuggingFaceGemmaBackend`."""
    if config.mode == "huggingface":
        return HuggingFaceGemmaBackend(config)
    return TinyGemmaBackend(config)
