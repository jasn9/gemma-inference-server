"""Explicit KV Cache management for autoregressive LLM inference.

Why does a KV Cache exist?
--------------------------
During autoregressive generation, predicting token `t` requires attending to
all previous tokens `0 .. t-1`. Without a KV cache, every decode step must
recompute K and V projections for the entire prefix — making generation of N
tokens cost O(N^2) transformer work.

With a KV cache:
1. PREFILL computes K and V for all prompt tokens once in parallel and stores
   them in the cache.
2. DECODE only runs the model on the single newest token, appends its new K/V
   slice to the cache, and attends over `[cached_K, new_K]` and `[cached_V, new_V]`.
   Each decode step now only runs linear projections on 1 token instead of `t` tokens.

Memory formula (per active sequence):
    bytes = 2 (K and V)
            * num_layers
            * num_kv_heads
            * head_dim
            * seq_len
            * dtype_bytes

Note on Grouped-Query Attention (GQA):
Gemma uses fewer KV heads than query heads (e.g., 4 Q heads, 2 KV heads, or
8 Q heads, 1 KV head in Gemma 2B), directly shrinking KV cache memory and
memory-bandwidth pressure during decode.

Note on PagedAttention (vLLM):
Here we pre-allocate contiguous `[num_kv_heads, max_seq_len, head_dim]` tensors
per active sequence for clarity. Production engines like vLLM split this buffer
into fixed-size non-contiguous "pages" (e.g. 16 tokens/block) so memory isn't
wasted on unused `max_seq_len` headroom and prefixes can be shared across requests.
"""

from __future__ import annotations

from dataclasses import dataclass
import torch


@dataclass
class KVCacheStats:
    """Snapshot of memory usage for a KV cache."""

    active_sequences: int
    total_cached_tokens: int
    allocated_bytes: int
    used_bytes: int

    @property
    def allocated_mb(self) -> float:
        return self.allocated_bytes / (1024 * 1024)

    @property
    def used_mb(self) -> float:
        return self.used_bytes / (1024 * 1024)


class SequenceKVCache:
    """Contiguous per-sequence KV cache across all transformer layers.

    Tensor layout per layer:
        k_cache[layer]: [num_kv_heads, max_seq_len, head_dim]
        v_cache[layer]: [num_kv_heads, max_seq_len, head_dim]
    """

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.dtype = dtype
        self.device = torch.device(device)

        self.k_cache: list[torch.Tensor] = [
            torch.zeros(
                (num_kv_heads, max_seq_len, head_dim),
                dtype=dtype,
                device=self.device,
            )
            for _ in range(num_layers)
        ]
        self.v_cache: list[torch.Tensor] = [
            torch.zeros(
                (num_kv_heads, max_seq_len, head_dim),
                dtype=dtype,
                device=self.device,
            )
            for _ in range(num_layers)
        ]
        # Track per-layer written length; after a full forward pass all layers equal seq_len.
        self._layer_lens: list[int] = [0] * num_layers

    @property
    def seq_len(self) -> int:
        """Number of tokens currently stored across all layers."""
        return self._layer_lens[-1] if self._layer_lens else 0

    def update(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append new K/V tensors for one sequence at `layer_idx` and return the full prefix.

        Args:
            layer_idx: Transformer layer index.
            k_new: Shape `[num_kv_heads, new_tokens, head_dim]`.
            v_new: Shape `[num_kv_heads, new_tokens, head_dim]`.

        Returns:
            Tuple `(k_full, v_full)` each of shape `[num_kv_heads, total_len, head_dim]`.
        """
        new_tokens = k_new.shape[1]
        start = self._layer_lens[layer_idx]
        end = start + new_tokens
        if end > self.max_seq_len:
            raise ValueError(
                f"Sequence length {end} exceeds KV cache max_seq_len={self.max_seq_len}."
            )

        self.k_cache[layer_idx][:, start:end, :] = k_new
        self.v_cache[layer_idx][:, start:end, :] = v_new
        self._layer_lens[layer_idx] = end

        return (
            self.k_cache[layer_idx][:, :end, :],
            self.v_cache[layer_idx][:, :end, :],
        )

    def reset(self) -> None:
        """Clear cached sequence length without reallocating tensors."""
        self._layer_lens = [0] * self.num_layers

    @property
    def dtype_bytes(self) -> int:
        return torch.tensor([], dtype=self.dtype).element_size()

    def allocated_bytes(self) -> int:
        return (
            2
            * self.num_layers
            * self.num_kv_heads
            * self.max_seq_len
            * self.head_dim
            * self.dtype_bytes
        )

    def used_bytes(self) -> int:
        return (
            2
            * self.num_layers
            * self.num_kv_heads
            * self.seq_len
            * self.head_dim
            * self.dtype_bytes
        )
