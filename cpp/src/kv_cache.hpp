#pragma once

// Explicit per-sequence KV Cache in pure C++20.
// Tensor layout per layer:
//   k_cache[layer]: [num_kv_heads, max_seq_len, head_dim]
//   v_cache[layer]: [num_kv_heads, max_seq_len, head_dim]
//
// Memory per active sequence:
//   bytes = 2 * num_layers * num_kv_heads * head_dim * seq_len * sizeof(float)

#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace gemma {

class SequenceKVCache {
public:
    size_t num_layers = 0;
    size_t num_kv_heads = 0;
    size_t head_dim = 0;
    size_t max_seq_len = 0;

    std::vector<std::vector<float>> k_cache;
    std::vector<std::vector<float>> v_cache;
    std::vector<size_t> layer_lens;

    SequenceKVCache(size_t layers, size_t kv_heads, size_t h_dim, size_t max_len)
        : num_layers(layers),
          num_kv_heads(kv_heads),
          head_dim(h_dim),
          max_seq_len(max_len),
          k_cache(layers, std::vector<float>(kv_heads * max_len * h_dim, 0.0f)),
          v_cache(layers, std::vector<float>(kv_heads * max_len * h_dim, 0.0f)),
          layer_lens(layers, 0) {}

    size_t seq_len() const {
        return layer_lens.empty() ? 0 : layer_lens.back();
    }

    // Append `new_tokens` frames for each KV head at `layer_idx`.
    // k_new / v_new layout: [new_tokens, num_kv_heads * head_dim]
    size_t append(size_t layer_idx, const float* k_new, const float* v_new, size_t new_tokens) {
        size_t start = layer_lens[layer_idx];
        size_t end = start + new_tokens;
        if (end > max_seq_len) {
            throw std::runtime_error("KV cache overflow: sequence exceeds max_seq_len");
        }
        auto& kc = k_cache[layer_idx];
        auto& vc = v_cache[layer_idx];
        const size_t stride_t = num_kv_heads * head_dim;

        for (size_t t = 0; t < new_tokens; ++t) {
            size_t pos = start + t;
            const float* kt = k_new + t * stride_t;
            const float* vt = v_new + t * stride_t;
            for (size_t h = 0; h < num_kv_heads; ++h) {
                float* k_dst = kc.data() + (h * max_seq_len + pos) * head_dim;
                float* v_dst = vc.data() + (h * max_seq_len + pos) * head_dim;
                std::memcpy(k_dst, kt + h * head_dim, head_dim * sizeof(float));
                std::memcpy(v_dst, vt + h * head_dim, head_dim * sizeof(float));
            }
        }
        layer_lens[layer_idx] = end;
        return end;
    }

    const float* k_head_ptr(size_t layer_idx, size_t kv_head) const {
        return k_cache[layer_idx].data() + kv_head * max_seq_len * head_dim;
    }

    const float* v_head_ptr(size_t layer_idx, size_t kv_head) const {
        return v_cache[layer_idx].data() + kv_head * max_seq_len * head_dim;
    }

    size_t used_bytes() const {
        return 2 * num_layers * num_kv_heads * seq_len() * head_dim * sizeof(float);
    }

    size_t allocated_bytes() const {
        return 2 * num_layers * num_kv_heads * max_seq_len * head_dim * sizeof(float);
    }
};

}  // namespace gemma
