"""From-scratch PyTorch implementation of the Gemma Decoder-Only Transformer.

This module implements the real architectural ingredients of Google's Gemma
family in ~250 lines of clean, readable PyTorch so every tensor shape and
inference optimization is transparent:

1. Embedding Scaling: Gemma multiplies token embeddings by `sqrt(hidden_size)`.
2. GemmaRMSNorm: Normalizes by root-mean-square and scales by `(1 + weight)`
   (initialized to zeros so initial scale is 1.0).
3. RoPE (Rotary Positional Embeddings): Rotates Q and K vectors by position-
   dependent angles so attention scores depend on relative token distances.
4. Grouped-Query Attention (GQA): Uses `num_kv_heads <= num_attention_heads`,
   repeating K/V heads across Q head groups to cut KV cache size.
5. GeGLU MLP: `down_proj(gelu_tanh(gate_proj(x)) * up_proj(x))`.
6. Tied LM Head: Output projection shares weights with `embed_tokens`.
7. Explicit KV-Cache Support:
   - `forward_no_cache`: Full causal forward pass (used for training & KV-OFF benchmark).
   - `prefill`: Processes an entire prompt in parallel and populates a `SequenceKVCache`.
   - `decode_batch`: Runs batched linear projections for `B` active sequences
     (1 token each) while each sequence attends over its own variable-length KV cache.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from gemma_server.config import GemmaArchConfig
from gemma_server.engine.kv_cache import SequenceKVCache


class GemmaRMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with Gemma's `(1 + weight)` offset."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normed = x_fp32 * rms
        return (normed * (1.0 + self.weight.float())).to(x.dtype)


class RotaryEmbedding(nn.Module):
    """Precomputed Rotary Positional Embeddings (RoPE) cosine & sine tables."""

    def __init__(
        self,
        head_dim: int,
        max_position_embeddings: int = 512,
        theta: float = 10000.0,
    ) -> None:
        super().__init__()
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        t = torch.arange(max_position_embeddings, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)  # [max_pos, head_dim // 2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [max_pos, head_dim]
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Look up cos/sin for integer `positions` of shape `[B, T]`."""
        return self.cos_cached[positions], self.sin_cached[positions]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to Q `[B, H_q, T, D]` and K `[B, H_kv, T, D]`."""
    # cos, sin have shape [B, T, D] -> unsqueeze head dim -> [B, 1, T, D]
    cos_u = cos.unsqueeze(1).to(q.dtype)
    sin_u = sin.unsqueeze(1).to(q.dtype)
    q_rot = (q * cos_u) + (_rotate_half(q) * sin_u)
    k_rot = (k * cos_u) + (_rotate_half(k) * sin_u)
    return q_rot, k_rot


def repeat_kv(x: torch.Tensor, num_groups: int) -> torch.Tensor:
    """Expand KV heads `[H_kv, T, D]` or `[B, H_kv, T, D]` to match `num_attention_heads`."""
    if num_groups == 1:
        return x
    if x.ndim == 3:
        h_kv, t, d = x.shape
        return x[:, None, :, :].expand(h_kv, num_groups, t, d).reshape(h_kv * num_groups, t, d)
    b, h_kv, t, d = x.shape
    return (
        x[:, :, None, :, :]
        .expand(b, h_kv, num_groups, t, d)
        .reshape(b, h_kv * num_groups, t, d)
    )


class GemmaAttention(nn.Module):
    """Grouped-Query Self-Attention with explicit prefill & ragged batched KV-cache decode."""

    def __init__(self, config: GemmaArchConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_groups = self.num_heads // self.num_kv_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_caches: list[SequenceKVCache] | None = None,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: `[B, T, hidden_size]`
            cos, sin: `[B, T, head_dim]`
            kv_caches:
                - `None`: standard causal self-attention over `T` tokens (training / KV-OFF).
                - `list[SequenceKVCache]` of length `B`: updates each sequence's cache
                  and attends over its cached prefix (works for both prefill `T>1` and
                  batched decode `T=1` with different prefix lengths per sequence!).
        """
        batch_size, seq_len, _ = hidden_states.shape

        # Batched Q/K/V projections: shared matrix multiply across the whole batch!
        q = self.q_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(batch_size, seq_len, self.num_kv_heads, self.head_dim)

        q = q.transpose(1, 2)  # [B, H_q, T, D]
        k = k.transpose(1, 2)  # [B, H_kv, T, D]
        v = v.transpose(1, 2)  # [B, H_kv, T, D]

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if kv_caches is None:
            # Full causal attention without KV cache
            k_rep = repeat_kv(k, self.num_groups)
            v_rep = repeat_kv(v, self.num_groups)
            scores = torch.matmul(q, k_rep.transpose(-2, -1)) * self.scale
            if seq_len > 1:
                causal = torch.triu(
                    torch.ones((seq_len, seq_len), device=hidden_states.device, dtype=torch.bool),
                    diagonal=1,
                )
                scores = scores.masked_fill(causal, float("-inf"))
            attn_weights = F.softmax(scores.float(), dim=-1).to(q.dtype)
            attn_out = torch.matmul(attn_weights, v_rep)  # [B, H_q, T, D]
        else:
            # Variable-length KV-cached attention per sequence in the batch.
            # This mirrors how continuous-batching engines handle sequences at
            # different generation offsets inside one decode step.
            outputs: list[torch.Tensor] = []
            for i, cache in enumerate(kv_caches):
                k_full, v_full = cache.update(self.layer_idx, k[i], v[i])
                k_rep = repeat_kv(k_full, self.num_groups)  # [H_q, total_len, D]
                v_rep = repeat_kv(v_full, self.num_groups)  # [H_q, total_len, D]
                q_i = q[i]  # [H_q, T, D]
                total_len = k_rep.shape[1]

                scores = torch.matmul(q_i, k_rep.transpose(-2, -1)) * self.scale  # [H_q, T, total_len]
                if seq_len > 1:
                    # Causal mask for prefill (or chunked prefill) where past tokens are visible
                    past_len = total_len - seq_len
                    q_pos = torch.arange(past_len, total_len, device=hidden_states.device)[:, None]
                    k_pos = torch.arange(total_len, device=hidden_states.device)[None, :]
                    scores = scores.masked_fill(k_pos > q_pos, float("-inf"))

                attn_weights = F.softmax(scores.float(), dim=-1).to(q.dtype)
                outputs.append(torch.matmul(attn_weights, v_rep))  # [H_q, T, D]

            attn_out = torch.stack(outputs, dim=0)  # [B, H_q, T, D]

        attn_out = attn_out.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        return self.o_proj(attn_out)


class GemmaMLP(nn.Module):
    """Gemma's GeGLU feed-forward block."""

    def __init__(self, config: GemmaArchConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x))


class GemmaDecoderLayer(nn.Module):
    """Single Gemma Transformer Decoder block (Pre-RMSNorm + GQA + GeGLU)."""

    def __init__(self, config: GemmaArchConfig, layer_idx: int) -> None:
        super().__init__()
        self.input_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = GemmaAttention(config, layer_idx=layer_idx)
        self.post_attention_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = GemmaMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_caches: list[SequenceKVCache] | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, cos, sin, kv_caches=kv_caches)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class GemmaForCausalLM(nn.Module):
    """Complete Gemma Causal Language Model for educational inference."""

    def __init__(self, config: GemmaArchConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.embed_scale = math.sqrt(config.hidden_size)
        self.rotary_emb = RotaryEmbedding(
            head_dim=config.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            theta=config.rope_theta,
        )
        self.layers = nn.ModuleList(
            [GemmaDecoderLayer(config, layer_idx=i) for i in range(config.num_hidden_layers)]
        )
        self.norm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor | None = None,
        kv_caches: list[SequenceKVCache] | None = None,
    ) -> torch.Tensor:
        """Run forward pass and return next-token logits `[B, T, vocab_size]`.

        Args:
            input_ids: Token IDs `[B, T]`.
            positions: Explicit position IDs `[B, T]`. Defaults to `0..T-1`.
            kv_caches: Optional list of per-sequence `SequenceKVCache` of length `B`.
        """
        batch_size, seq_len = input_ids.shape
        if positions is None:
            positions = (
                torch.arange(seq_len, device=input_ids.device, dtype=torch.long)
                .unsqueeze(0)
                .expand(batch_size, seq_len)
            )

        hidden_states = self.embed_tokens(input_ids) * self.embed_scale
        cos, sin = self.rotary_emb(positions)

        for layer in self.layers:
            hidden_states = layer(hidden_states, cos, sin, kv_caches=kv_caches)

        hidden_states = self.norm(hidden_states)
        # Tied LM head (reuses token embedding weights, just like Gemma)
        logits = F.linear(hidden_states, self.embed_tokens.weight)
        return logits

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
