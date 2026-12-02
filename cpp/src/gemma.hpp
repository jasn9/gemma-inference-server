#pragma once

// From-scratch C++20 implementation of the Gemma Decoder-Only Transformer.
//
// Architectural parity with Python's GemmaForCausalLM:
//   1. Token embeddings scaled by sqrt(hidden_size)
//   2. GemmaRMSNorm: normalized * (1.0f + weight)
//   3. Rotary Positional Embeddings (RoPE)
//   4. Grouped-Query Attention (GQA) with explicit KV-cache prefill & batched decode
//   5. GeGLU feed-forward network: down_proj(gelu_tanh(gate_proj(x)) * up_proj(x))
//   6. Tied LM head sharing weights with embed_tokens

#include "json.hpp"
#include "kv_cache.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gemma {

struct GemmaConfig {
    size_t vocab_size = 512;
    size_t hidden_size = 128;
    size_t intermediate_size = 384;
    size_t num_hidden_layers = 4;
    size_t num_attention_heads = 4;
    size_t num_key_value_heads = 2;
    size_t head_dim = 32;
    size_t max_position_embeddings = 512;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000.0f;
    int bos_token_id = 1;
    int eos_token_id = 2;
    int pad_token_id = 0;

    static GemmaConfig load(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs) throw std::runtime_error("Failed to open config.json: " + path);
        std::ostringstream oss;
        oss << ifs.rdbuf();
        auto j = json::parse(oss.str());
        GemmaConfig c;
        c.vocab_size = static_cast<size_t>(j.at("vocab_size").as_int(512));
        c.hidden_size = static_cast<size_t>(j.at("hidden_size").as_int(128));
        c.intermediate_size = static_cast<size_t>(j.at("intermediate_size").as_int(384));
        c.num_hidden_layers = static_cast<size_t>(j.at("num_hidden_layers").as_int(4));
        c.num_attention_heads = static_cast<size_t>(j.at("num_attention_heads").as_int(4));
        c.num_key_value_heads = static_cast<size_t>(j.at("num_key_value_heads").as_int(2));
        c.head_dim = static_cast<size_t>(j.at("head_dim").as_int(32));
        c.max_position_embeddings = static_cast<size_t>(j.at("max_position_embeddings").as_int(512));
        c.rms_norm_eps = static_cast<float>(j.at("rms_norm_eps").as_double(1e-6));
        c.rope_theta = static_cast<float>(j.at("rope_theta").as_double(10000.0));
        c.bos_token_id = static_cast<int>(j.at("bos_token_id").as_int(1));
        c.eos_token_id = static_cast<int>(j.at("eos_token_id").as_int(2));
        c.pad_token_id = static_cast<int>(j.at("pad_token_id").as_int(0));
        return c;
    }
};

struct LayerWeights {
    std::vector<float> input_layernorm;           // [H]
    std::vector<float> q_proj;                    // [num_heads * head_dim, H]
    std::vector<float> k_proj;                    // [num_kv_heads * head_dim, H]
    std::vector<float> v_proj;                    // [num_kv_heads * head_dim, H]
    std::vector<float> o_proj;                    // [H, num_heads * head_dim]
    std::vector<float> post_attention_layernorm;  // [H]
    std::vector<float> gate_proj;                 // [I, H]
    std::vector<float> up_proj;                   // [I, H]
    std::vector<float> down_proj;                 // [H, I]
};

class GemmaModel {
public:
    GemmaConfig config;
    std::vector<float> embed_tokens;  // [vocab_size, hidden_size]
    std::vector<LayerWeights> layers;
    std::vector<float> norm_weight;   // [hidden_size]

    std::vector<float> rope_cos;      // [max_pos, head_dim]
    std::vector<float> rope_sin;      // [max_pos, head_dim]

    static GemmaModel load(const std::string& checkpoint_dir) {
        GemmaModel m;
        m.config = GemmaConfig::load(checkpoint_dir + "/config.json");
        SafeTensorsFile st(checkpoint_dir + "/model.safetensors");

        m.embed_tokens = st.load_f32("embed_tokens.weight");
        m.norm_weight = st.load_f32("norm.weight");
        m.layers.resize(m.config.num_hidden_layers);

        for (size_t i = 0; i < m.config.num_hidden_layers; ++i) {
            std::string p = "layers." + std::to_string(i) + ".";
            auto& lw = m.layers[i];
            lw.input_layernorm = st.load_f32(p + "input_layernorm.weight");
            lw.q_proj = st.load_f32(p + "self_attn.q_proj.weight");
            lw.k_proj = st.load_f32(p + "self_attn.k_proj.weight");
            lw.v_proj = st.load_f32(p + "self_attn.v_proj.weight");
            lw.o_proj = st.load_f32(p + "self_attn.o_proj.weight");
            lw.post_attention_layernorm = st.load_f32(p + "post_attention_layernorm.weight");
            lw.gate_proj = st.load_f32(p + "mlp.gate_proj.weight");
            lw.up_proj = st.load_f32(p + "mlp.up_proj.weight");
            lw.down_proj = st.load_f32(p + "mlp.down_proj.weight");
        }

        m.precompute_rope();
        return m;
    }

    void precompute_rope() {
        const size_t max_pos = config.max_position_embeddings;
        const size_t D = config.head_dim;
        const size_t half = D / 2;
        rope_cos.resize(max_pos * D);
        rope_sin.resize(max_pos * D);

        std::vector<float> inv_freq(half);
        for (size_t j = 0; j < half; ++j) {
            inv_freq[j] = 1.0f / std::pow(config.rope_theta, static_cast<float>(2 * j) / static_cast<float>(D));
        }
        for (size_t pos = 0; pos < max_pos; ++pos) {
            for (size_t j = 0; j < half; ++j) {
                float angle = static_cast<float>(pos) * inv_freq[j];
                float c = std::cos(angle);
                float s = std::sin(angle);
                rope_cos[pos * D + j] = c;
                rope_cos[pos * D + j + half] = c;
                rope_sin[pos * D + j] = s;
                rope_sin[pos * D + j + half] = s;
            }
        }
    }

    size_t parameter_count() const {
        size_t total = embed_tokens.size() + norm_weight.size();
        for (const auto& l : layers) {
            total += l.input_layernorm.size() + l.q_proj.size() + l.k_proj.size() +
                     l.v_proj.size() + l.o_proj.size() + l.post_attention_layernorm.size() +
                     l.gate_proj.size() + l.up_proj.size() + l.down_proj.size();
        }
        return total;
    }

    // Batched linear projection: out[b, o] = sum_k x[b, k] * W[o, k]
    static void linear_batch(
        const float* x, size_t rows, size_t in_dim,
        const float* w, size_t out_dim,
        float* out) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (rows * out_dim >= 4096)
#endif
        for (size_t r = 0; r < rows; ++r) {
            const float* xr = x + r * in_dim;
            float* yr = out + r * out_dim;
            for (size_t o = 0; o < out_dim; ++o) {
                const float* wo = w + o * in_dim;
                float sum = 0.0f;
                for (size_t k = 0; k < in_dim; ++k) {
                    sum += xr[k] * wo[k];
                }
                yr[o] = sum;
            }
        }
    }

    // GemmaRMSNorm: y = (x / sqrt(mean(x^2) + eps)) * (1.0f + weight)
    static void rms_norm(
        const float* x, size_t rows, size_t dim,
        const float* weight, float eps,
        float* out) {
        for (size_t r = 0; r < rows; ++r) {
            const float* xr = x + r * dim;
            float* yr = out + r * dim;
            float sq = 0.0f;
            for (size_t i = 0; i < dim; ++i) sq += xr[i] * xr[i];
            float inv_rms = 1.0f / std::sqrt(sq / static_cast<float>(dim) + eps);
            for (size_t i = 0; i < dim; ++i) {
                yr[i] = xr[i] * inv_rms * (1.0f + weight[i]);
            }
        }
    }

    // Apply RoPE in-place on `vec` of shape [num_heads, head_dim] for a single token at `pos`.
    void apply_rope_token(float* vec, size_t num_heads, size_t pos) const {
        const size_t D = config.head_dim;
        const size_t half = D / 2;
        const float* c = rope_cos.data() + pos * D;
        const float* s = rope_sin.data() + pos * D;
        for (size_t h = 0; h < num_heads; ++h) {
            float* vh = vec + h * D;
            for (size_t j = 0; j < half; ++j) {
                float x0 = vh[j];
                float x1 = vh[j + half];
                vh[j] = x0 * c[j] - x1 * s[j];
                vh[j + half] = x1 * c[j + half] + x0 * s[j + half];
            }
        }
    }

    static inline float gelu_tanh(float x) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        constexpr float kCoeff = 0.044715f;
        return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + kCoeff * x * x * x)));
    }

    // Prefill a full prompt (length T) and return logits [vocab_size] for the final prompt token.
    // If `cache` is non-null, appends all T K/V frames to `cache`.
    std::vector<float> prefill(const std::vector<int>& prompt_ids, SequenceKVCache* cache) const {
        const size_t T = prompt_ids.size();
        const size_t H = config.hidden_size;
        const size_t I = config.intermediate_size;
        const size_t n_heads = config.num_attention_heads;
        const size_t n_kv = config.num_key_value_heads;
        const size_t D = config.head_dim;
        const size_t groups = n_heads / n_kv;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const float embed_scale = std::sqrt(static_cast<float>(H));

        // 1. Embeddings * sqrt(hidden_size)
        std::vector<float> hidden(T * H);
        for (size_t t = 0; t < T; ++t) {
            int tid = std::clamp(prompt_ids[t], 0, static_cast<int>(config.vocab_size) - 1);
            const float* src = embed_tokens.data() + static_cast<size_t>(tid) * H;
            float* dst = hidden.data() + t * H;
            for (size_t d = 0; d < H; ++d) dst[d] = src[d] * embed_scale;
        }

        std::vector<float> normed(T * H);
        std::vector<float> q(T * n_heads * D);
        std::vector<float> k(T * n_kv * D);
        std::vector<float> v(T * n_kv * D);
        std::vector<float> attn_out(T * n_heads * D);
        std::vector<float> proj_out(T * H);
        std::vector<float> gate(T * I);
        std::vector<float> up(T * I);
        std::vector<float> scores(T);

        for (size_t l = 0; l < config.num_hidden_layers; ++l) {
            const auto& lw = layers[l];

            // Pre-Attention RMSNorm
            rms_norm(hidden.data(), T, H, lw.input_layernorm.data(), config.rms_norm_eps, normed.data());

            // Q, K, V projections
            linear_batch(normed.data(), T, H, lw.q_proj.data(), n_heads * D, q.data());
            linear_batch(normed.data(), T, H, lw.k_proj.data(), n_kv * D, k.data());
            linear_batch(normed.data(), T, H, lw.v_proj.data(), n_kv * D, v.data());

            // RoPE per token position 0..T-1
            for (size_t t = 0; t < T; ++t) {
                apply_rope_token(q.data() + t * n_heads * D, n_heads, t);
                apply_rope_token(k.data() + t * n_kv * D, n_kv, t);
            }

            if (cache != nullptr) {
                cache->append(l, k.data(), v.data(), T);
            }

            // Causal Grouped-Query Self-Attention
            std::fill(attn_out.begin(), attn_out.end(), 0.0f);
            for (size_t t = 0; t < T; ++t) {
                for (size_t h = 0; h < n_heads; ++h) {
                    size_t kv_h = h / groups;
                    const float* q_vec = q.data() + (t * n_heads + h) * D;

                    float max_s = -std::numeric_limits<float>::infinity();
                    for (size_t s = 0; s <= t; ++s) {
                        const float* k_vec = k.data() + (s * n_kv + kv_h) * D;
                        float dot = 0.0f;
                        for (size_t d = 0; d < D; ++d) dot += q_vec[d] * k_vec[d];
                        scores[s] = dot * scale;
                        if (scores[s] > max_s) max_s = scores[s];
                    }

                    float denom = 0.0f;
                    for (size_t s = 0; s <= t; ++s) {
                        scores[s] = std::exp(scores[s] - max_s);
                        denom += scores[s];
                    }
                    float inv_denom = 1.0f / denom;

                    float* out_vec = attn_out.data() + (t * n_heads + h) * D;
                    for (size_t s = 0; s <= t; ++s) {
                        float w_att = scores[s] * inv_denom;
                        const float* v_vec = v.data() + (s * n_kv + kv_h) * D;
                        for (size_t d = 0; d < D; ++d) out_vec[d] += w_att * v_vec[d];
                    }
                }
            }

            linear_batch(attn_out.data(), T, n_heads * D, lw.o_proj.data(), H, proj_out.data());
            for (size_t idx = 0; idx < T * H; ++idx) hidden[idx] += proj_out[idx];

            // Pre-MLP RMSNorm + GeGLU
            rms_norm(hidden.data(), T, H, lw.post_attention_layernorm.data(), config.rms_norm_eps, normed.data());
            linear_batch(normed.data(), T, H, lw.gate_proj.data(), I, gate.data());
            linear_batch(normed.data(), T, H, lw.up_proj.data(), I, up.data());
            for (size_t idx = 0; idx < T * I; ++idx) gate[idx] = gelu_tanh(gate[idx]) * up[idx];
            linear_batch(gate.data(), T, I, lw.down_proj.data(), H, proj_out.data());
            for (size_t idx = 0; idx < T * H; ++idx) hidden[idx] += proj_out[idx];
        }

        // Final RMSNorm + tied LM head on last token position (T - 1)
        std::vector<float> last_normed(H);
        rms_norm(hidden.data() + (T - 1) * H, 1, H, norm_weight.data(), config.rms_norm_eps, last_normed.data());
        std::vector<float> logits(config.vocab_size);
        linear_batch(last_normed.data(), 1, H, embed_tokens.data(), config.vocab_size, logits.data());
        return logits;
    }

    // Batched decode step: B concurrent sequences (1 new token each) attending over
    // their own variable-length KV caches. Returns B logit vectors of length vocab_size.
    std::vector<std::vector<float>> decode_batch(
        const std::vector<int>& token_ids,
        const std::vector<size_t>& positions,
        const std::vector<SequenceKVCache*>& caches) const {
        const size_t B = token_ids.size();
        const size_t H = config.hidden_size;
        const size_t I = config.intermediate_size;
        const size_t n_heads = config.num_attention_heads;
        const size_t n_kv = config.num_key_value_heads;
        const size_t D = config.head_dim;
        const size_t groups = n_heads / n_kv;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const float embed_scale = std::sqrt(static_cast<float>(H));

        std::vector<float> hidden(B * H);
        for (size_t b = 0; b < B; ++b) {
            int tid = std::clamp(token_ids[b], 0, static_cast<int>(config.vocab_size) - 1);
            const float* src = embed_tokens.data() + static_cast<size_t>(tid) * H;
            float* dst = hidden.data() + b * H;
            for (size_t d = 0; d < H; ++d) dst[d] = src[d] * embed_scale;
        }

        std::vector<float> normed(B * H);
        std::vector<float> q(B * n_heads * D);
        std::vector<float> k(B * n_kv * D);
        std::vector<float> v(B * n_kv * D);
        std::vector<float> attn_out(B * n_heads * D);
        std::vector<float> proj_out(B * H);
        std::vector<float> gate(B * I);
        std::vector<float> up(B * I);

        for (size_t l = 0; l < config.num_hidden_layers; ++l) {
            const auto& lw = layers[l];

            rms_norm(hidden.data(), B, H, lw.input_layernorm.data(), config.rms_norm_eps, normed.data());

            // Single batched Q/K/V projection across all B sequences!
            linear_batch(normed.data(), B, H, lw.q_proj.data(), n_heads * D, q.data());
            linear_batch(normed.data(), B, H, lw.k_proj.data(), n_kv * D, k.data());
            linear_batch(normed.data(), B, H, lw.v_proj.data(), n_kv * D, v.data());

            std::fill(attn_out.begin(), attn_out.end(), 0.0f);

            // Ragged per-sequence KV-cached attention (each sequence has its own prefix length!)
            for (size_t b = 0; b < B; ++b) {
                float* qb = q.data() + b * n_heads * D;
                float* kb = k.data() + b * n_kv * D;
                float* vb = v.data() + b * n_kv * D;

                apply_rope_token(qb, n_heads, positions[b]);
                apply_rope_token(kb, n_kv, positions[b]);

                size_t total_len = caches[b]->append(l, kb, vb, 1);
                std::vector<float> scores(total_len);

                for (size_t h = 0; h < n_heads; ++h) {
                    size_t kv_h = h / groups;
                    const float* q_vec = qb + h * D;
                    const float* k_base = caches[b]->k_head_ptr(l, kv_h);
                    const float* v_base = caches[b]->v_head_ptr(l, kv_h);

                    float max_s = -std::numeric_limits<float>::infinity();
                    for (size_t s = 0; s < total_len; ++s) {
                        const float* k_vec = k_base + s * D;
                        float dot = 0.0f;
                        for (size_t d = 0; d < D; ++d) dot += q_vec[d] * k_vec[d];
                        scores[s] = dot * scale;
                        if (scores[s] > max_s) max_s = scores[s];
                    }

                    float denom = 0.0f;
                    for (size_t s = 0; s < total_len; ++s) {
                        scores[s] = std::exp(scores[s] - max_s);
                        denom += scores[s];
                    }
                    float inv_denom = 1.0f / denom;

                    float* out_vec = attn_out.data() + (b * n_heads + h) * D;
                    for (size_t s = 0; s < total_len; ++s) {
                        float w_att = scores[s] * inv_denom;
                        const float* v_vec = v_base + s * D;
                        for (size_t d = 0; d < D; ++d) out_vec[d] += w_att * v_vec[d];
                    }
                }
            }

            linear_batch(attn_out.data(), B, n_heads * D, lw.o_proj.data(), H, proj_out.data());
            for (size_t idx = 0; idx < B * H; ++idx) hidden[idx] += proj_out[idx];

            rms_norm(hidden.data(), B, H, lw.post_attention_layernorm.data(), config.rms_norm_eps, normed.data());
            linear_batch(normed.data(), B, H, lw.gate_proj.data(), I, gate.data());
            linear_batch(normed.data(), B, H, lw.up_proj.data(), I, up.data());
            for (size_t idx = 0; idx < B * I; ++idx) gate[idx] = gelu_tanh(gate[idx]) * up[idx];
            linear_batch(gate.data(), B, I, lw.down_proj.data(), H, proj_out.data());
            for (size_t idx = 0; idx < B * H; ++idx) hidden[idx] += proj_out[idx];
        }

        // Batched final RMSNorm + tied LM head
        rms_norm(hidden.data(), B, H, norm_weight.data(), config.rms_norm_eps, normed.data());
        std::vector<float> flat_logits(B * config.vocab_size);
        linear_batch(normed.data(), B, H, embed_tokens.data(), config.vocab_size, flat_logits.data());

        std::vector<std::vector<float>> results(B);
        for (size_t b = 0; b < B; ++b) {
            results[b].assign(
                flat_logits.begin() + b * config.vocab_size,
                flat_logits.begin() + (b + 1) * config.vocab_size);
        }
        return results;
    }

    // Recompute full sequence without KV caching (used for KV-OFF mode & benchmarks).
    std::vector<float> forward_no_cache(const std::vector<int>& full_ids) const {
        return prefill(full_ids, nullptr);
    }
};

}  // namespace gemma
