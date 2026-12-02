#pragma once

// Sampling & decoding pipeline in pure C++20:
// repetition penalty -> greedy / temperature -> top-k -> top-p (nucleus) -> multinomial.

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace gemma {

struct SamplingParams {
    size_t max_tokens = 96;
    float temperature = 0.7f;
    float top_p = 0.9f;
    int top_k = 40;
    float repetition_penalty = 1.08f;
    std::vector<std::string> stop;
    std::optional<uint64_t> seed;
};

struct SampledToken {
    int token_id = 0;
    float prob = 0.0f;
    std::vector<std::pair<int, float>> top_candidates;
};

inline std::vector<float> softmax(const std::vector<float>& logits) {
    float max_v = -std::numeric_limits<float>::infinity();
    for (float v : logits) {
        if (v > max_v) max_v = v;
    }
    std::vector<float> probs(logits.size(), 0.0f);
    float sum = 0.0f;
    for (size_t i = 0; i < logits.size(); ++i) {
        if (std::isfinite(logits[i])) {
            probs[i] = std::exp(logits[i] - max_v);
            sum += probs[i];
        }
    }
    if (sum > 0.0f) {
        float inv = 1.0f / sum;
        for (float& p : probs) p *= inv;
    }
    return probs;
}

inline SampledToken sample_next_token(
    const std::vector<float>& raw_logits,
    const SamplingParams& params,
    const std::vector<int>& generated_ids,
    std::mt19937_64& rng,
    size_t top_n_inspect = 5) {
    std::vector<float> work = raw_logits;
    const size_t V = work.size();

    // 1. Repetition penalty
    if (params.repetition_penalty != 1.0f && !generated_ids.empty()) {
        std::unordered_set<int> seen(generated_ids.begin(), generated_ids.end());
        for (int tid : seen) {
            if (tid >= 0 && static_cast<size_t>(tid) < V) {
                float s = work[tid];
                work[tid] = (s < 0.0f) ? (s * params.repetition_penalty)
                                       : (s / params.repetition_penalty);
            }
        }
    }

    auto extract_top_n = [&](const std::vector<float>& probs) {
        std::vector<int> idx(V);
        std::iota(idx.begin(), idx.end(), 0);
        size_t k = std::min(top_n_inspect, V);
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](int a, int b) { return probs[a] > probs[b]; });
        std::vector<std::pair<int, float>> out;
        out.reserve(k);
        for (size_t i = 0; i < k; ++i) out.emplace_back(idx[i], probs[idx[i]]);
        return out;
    };

    // 2. Greedy path
    if (params.temperature <= 0.0f) {
        auto probs = softmax(work);
        auto best_it = std::max_element(probs.begin(), probs.end());
        int best_id = static_cast<int>(std::distance(probs.begin(), best_it));
        return SampledToken{best_id, probs[best_id], extract_top_n(probs)};
    }

    // 3. Temperature scaling
    for (float& v : work) v /= params.temperature;

    // 4. Sort indices descending for Top-K and Top-P filtering
    std::vector<int> order(V);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return work[a] > work[b]; });

    size_t keep = V;
    if (params.top_k > 0 && static_cast<size_t>(params.top_k) < keep) {
        keep = static_cast<size_t>(params.top_k);
    }

    // Mask outside top-k
    for (size_t i = keep; i < V; ++i) {
        work[order[i]] = -std::numeric_limits<float>::infinity();
    }

    // 5. Top-P (nucleus) filtering
    if (params.top_p > 0.0f && params.top_p < 1.0f) {
        auto probs_tmp = softmax(work);
        float cum = 0.0f;
        for (size_t i = 0; i < keep; ++i) {
            int tid = order[i];
            if (i > 0 && cum > params.top_p) {
                work[tid] = -std::numeric_limits<float>::infinity();
            }
            cum += probs_tmp[tid];
        }
    }

    auto probs = softmax(work);
    float total_p = std::accumulate(probs.begin(), probs.end(), 0.0f);
    if (!(total_p > 0.0f) || !std::isfinite(total_p)) {
        probs = softmax(raw_logits);
    }

    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng);
    float acc = 0.0f;
    int chosen = order[0];
    for (size_t i = 0; i < V; ++i) {
        acc += probs[i];
        if (r <= acc) {
            chosen = static_cast<int>(i);
            break;
        }
    }

    return SampledToken{chosen, probs[chosen], extract_top_n(probs)};
}

}  // namespace gemma
