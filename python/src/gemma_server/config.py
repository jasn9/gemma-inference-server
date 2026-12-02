"""Configuration for the Gemma LLM Inference Server.

Settings can be configured via environment variables (prefixed with GEMMA_)
or CLI arguments when starting the server.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

ModelMode = Literal["tiny-gemma", "huggingface"]

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TINY_CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "tiny-gemma"


@dataclass
class GemmaArchConfig:
    """Hyperparameters for our pure-PyTorch Gemma transformer.

    Mirrors real Gemma architecture choices:
    - Grouped-Query Attention (num_kv_heads < num_attention_heads)
    - RMSNorm with (1 + weight) scaling
    - Rotary Positional Embeddings (RoPE)
    - GeGLU feed-forward network
    - Embedding scaling by sqrt(hidden_size)
    """

    vocab_size: int = 512
    hidden_size: int = 128
    intermediate_size: int = 384
    num_hidden_layers: int = 4
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 32
    max_position_embeddings: int = 512
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int = 0


@dataclass
class ServerConfig:
    """Runtime configuration for the inference engine and HTTP API."""

    # "tiny-gemma" runs our from-scratch PyTorch Gemma architecture immediately
    # with zero external credentials; "huggingface" loads real google/gemma-*
    # checkpoints (e.g., google/gemma-3-270m-it or google/gemma-3-1b-it).
    mode: ModelMode = "tiny-gemma"
    model_id: str = "google/gemma-3-270m-it"
    tiny_checkpoint_dir: Path = field(default_factory=lambda: DEFAULT_TINY_CHECKPOINT_DIR)

    # Hardware / precision
    device: str = "cpu"
    dtype: str = "float32"  # "float32" | "bfloat16" | "float16"

    # Continuous batching & KV cache limits
    max_batch_size: int = 4
    max_seq_len: int = 512
    scheduler_poll_ms: float = 5.0

    # HTTP server
    host: str = "0.0.0.0"
    port: int = 8000

    # Optional HF token for gated google/gemma-* repositories
    hf_token: str | None = None

    @property
    def served_model_name(self) -> str:
        if self.mode == "tiny-gemma":
            return "tiny-gemma-from-scratch"
        return self.model_id

    @classmethod
    def from_env(cls) -> "ServerConfig":
        mode_raw = os.getenv("GEMMA_MODE", "tiny-gemma").strip().lower()
        mode: ModelMode = "huggingface" if mode_raw in {"huggingface", "hf"} else "tiny-gemma"

        default_device = "cpu"
        try:
            import torch

            if torch.cuda.is_available():
                default_device = "cuda"
        except Exception:
            pass

        return cls(
            mode=mode,
            model_id=os.getenv("GEMMA_MODEL_ID", "google/gemma-3-270m-it"),
            tiny_checkpoint_dir=Path(
                os.getenv("GEMMA_TINY_CHECKPOINT_DIR", str(DEFAULT_TINY_CHECKPOINT_DIR))
            ),
            device=os.getenv("GEMMA_DEVICE", default_device),
            dtype=os.getenv("GEMMA_DTYPE", "float32"),
            max_batch_size=int(os.getenv("GEMMA_MAX_BATCH_SIZE", "4")),
            max_seq_len=int(os.getenv("GEMMA_MAX_SEQ_LEN", "512")),
            scheduler_poll_ms=float(os.getenv("GEMMA_SCHEDULER_POLL_MS", "5.0")),
            host=os.getenv("GEMMA_HOST", "0.0.0.0"),
            port=int(os.getenv("GEMMA_PORT", "8000")),
            hf_token=os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN"),
        )
