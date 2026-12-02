//! Explicit per-sequence KV Cache in pure Rust.
//!
//! Layout per layer:
//! - `k_cache[layer]`: `[num_kv_heads, max_seq_len, head_dim]`
//! - `v_cache[layer]`: `[num_kv_heads, max_seq_len, head_dim]`
//!
//! Memory per sequence:
//! `2 * num_layers * num_kv_heads * head_dim * seq_len * sizeof(f32)`

pub struct SequenceKVCache {
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub max_seq_len: usize,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    layer_lens: Vec<usize>,
}

impl SequenceKVCache {
    pub fn new(
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
    ) -> Self {
        let cap = num_kv_heads * max_seq_len * head_dim;
        Self {
            num_layers,
            num_kv_heads,
            head_dim,
            max_seq_len,
            k_cache: (0..num_layers).map(|_| vec![0.0f32; cap]).collect(),
            v_cache: (0..num_layers).map(|_| vec![0.0f32; cap]).collect(),
            layer_lens: vec![0; num_layers],
        }
    }

    pub fn seq_len(&self) -> usize {
        self.layer_lens.last().copied().unwrap_or(0)
    }

    /// Append `new_tokens` frames (`[new_tokens, num_kv_heads * head_dim]`) at `layer_idx`.
    pub fn append(
        &mut self,
        layer_idx: usize,
        k_new: &[f32],
        v_new: &[f32],
        new_tokens: usize,
    ) -> usize {
        let start = self.layer_lens[layer_idx];
        let end = start + new_tokens;
        assert!(
            end <= self.max_seq_len,
            "KV cache overflow: {end} > {}",
            self.max_seq_len
        );
        let stride_t = self.num_kv_heads * self.head_dim;
        let kc = &mut self.k_cache[layer_idx];
        let vc = &mut self.v_cache[layer_idx];

        for t in 0..new_tokens {
            let pos = start + t;
            let kt = &k_new[t * stride_t..(t + 1) * stride_t];
            let vt = &v_new[t * stride_t..(t + 1) * stride_t];
            for h in 0..self.num_kv_heads {
                let dst_start = (h * self.max_seq_len + pos) * self.head_dim;
                let src_start = h * self.head_dim;
                kc[dst_start..dst_start + self.head_dim]
                    .copy_from_slice(&kt[src_start..src_start + self.head_dim]);
                vc[dst_start..dst_start + self.head_dim]
                    .copy_from_slice(&vt[src_start..src_start + self.head_dim]);
            }
        }
        self.layer_lens[layer_idx] = end;
        end
    }

    pub fn k_head_slice(&self, layer_idx: usize, kv_head: usize) -> &[f32] {
        let base = kv_head * self.max_seq_len * self.head_dim;
        &self.k_cache[layer_idx][base..base + self.max_seq_len * self.head_dim]
    }

    pub fn v_head_slice(&self, layer_idx: usize, kv_head: usize) -> &[f32] {
        let base = kv_head * self.max_seq_len * self.head_dim;
        &self.v_cache[layer_idx][base..base + self.max_seq_len * self.head_dim]
    }

    pub fn used_bytes(&self) -> usize {
        2 * self.num_layers * self.num_kv_heads * self.seq_len() * self.head_dim * 4
    }

    pub fn allocated_bytes(&self) -> usize {
        2 * self.num_layers * self.num_kv_heads * self.max_seq_len * self.head_dim * 4
    }
}
