// Unit tests for the C++20 Gemma inference engine.
// Verifies:
//   1. KV-cached prefill + decode matches full uncached forward pass (atol = 1e-4)
//   2. Ragged batched decode (2 sequences of different lengths) matches solo passes
//   3. Sampling strategies (greedy, top-k=1, repetition penalty)
//   4. Loading the shared `checkpoints/tiny-gemma` safetensors weights & generating text

#include "gemma.hpp"
#include "kv_cache.hpp"
#include "sampler.hpp"
#include "scheduler.hpp"
#include "tokenizer.hpp"

#include <cassert>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <random>

using namespace gemma;

static void assert_allclose(const std::vector<float>& a, const std::vector<float>& b, float atol = 1e-4f) {
    assert(a.size() == b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        float diff = std::fabs(a[i] - b[i]);
        if (diff > atol) {
            std::cerr << "Mismatch at index " << i << ": " << a[i] << " vs " << b[i]
                      << " (diff=" << diff << ")\n";
            assert(false);
        }
    }
}

static GemmaModel build_random_tiny_model() {
    GemmaModel m;
    m.config.vocab_size = 64;
    m.config.hidden_size = 32;
    m.config.intermediate_size = 64;
    m.config.num_hidden_layers = 2;
    m.config.num_attention_heads = 4;
    m.config.num_key_value_heads = 2;
    m.config.head_dim = 8;
    m.config.max_position_embeddings = 64;

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.05f);
    auto rand_vec = [&](size_t n) {
        std::vector<float> v(n);
        for (float& x : v) x = dist(rng);
        return v;
    };

    m.embed_tokens = rand_vec(m.config.vocab_size * m.config.hidden_size);
    m.norm_weight = std::vector<float>(m.config.hidden_size, 0.0f);
    m.layers.resize(m.config.num_hidden_layers);
    for (auto& lw : m.layers) {
        lw.input_layernorm = std::vector<float>(m.config.hidden_size, 0.0f);
        lw.q_proj = rand_vec(m.config.num_attention_heads * m.config.head_dim * m.config.hidden_size);
        lw.k_proj = rand_vec(m.config.num_key_value_heads * m.config.head_dim * m.config.hidden_size);
        lw.v_proj = rand_vec(m.config.num_key_value_heads * m.config.head_dim * m.config.hidden_size);
        lw.o_proj = rand_vec(m.config.hidden_size * m.config.num_attention_heads * m.config.head_dim);
        lw.post_attention_layernorm = std::vector<float>(m.config.hidden_size, 0.0f);
        lw.gate_proj = rand_vec(m.config.intermediate_size * m.config.hidden_size);
        lw.up_proj = rand_vec(m.config.intermediate_size * m.config.hidden_size);
        lw.down_proj = rand_vec(m.config.hidden_size * m.config.intermediate_size);
    }
    m.precompute_rope();
    return m;
}

static void test_kv_cache_equivalence() {
    auto model = build_random_tiny_model();
    std::vector<int> prompt = {1, 7, 12, 5, 19};
    std::vector<int> extra = {23, 8, 31, 4};

    SequenceKVCache cache(2, 2, 8, 64);
    auto prefill_logits = model.prefill(prompt, &cache);
    auto ref_prefill = model.forward_no_cache(prompt);
    assert_allclose(prefill_logits, ref_prefill, 1e-4f);

    std::vector<int> running = prompt;
    for (int tok : extra) {
        size_t pos = running.size();
        auto step_logits = model.decode_batch({tok}, {pos}, {&cache})[0];
        running.push_back(tok);
        auto ref_logits = model.forward_no_cache(running);
        assert_allclose(step_logits, ref_logits, 1e-4f);
    }
    std::cout << "[PASS] test_kv_cache_equivalence\n";
}

static void test_ragged_batched_decode() {
    auto model = build_random_tiny_model();
    std::vector<int> seq_a = {1, 5, 9, 14};
    std::vector<int> seq_b = {1, 20, 3, 8, 17, 22, 11};
    int next_a = 30, next_b = 41;

    SequenceKVCache cache_a(2, 2, 8, 64);
    SequenceKVCache cache_b(2, 2, 8, 64);
    model.prefill(seq_a, &cache_a);
    model.prefill(seq_b, &cache_b);

    auto batch = model.decode_batch({next_a, next_b}, {seq_a.size(), seq_b.size()}, {&cache_a, &cache_b});

    seq_a.push_back(next_a);
    seq_b.push_back(next_b);
    assert_allclose(batch[0], model.forward_no_cache(seq_a), 1e-4f);
    assert_allclose(batch[1], model.forward_no_cache(seq_b), 1e-4f);
    std::cout << "[PASS] test_ragged_batched_decode\n";
}

static void test_sampling() {
    std::vector<float> logits = {0.1f, 2.5f, 1.0f, 5.0f, -1.0f, 3.2f};
    std::mt19937_64 rng(123);

    SamplingParams greedy;
    greedy.temperature = 0.0f;
    greedy.repetition_penalty = 1.0f;
    assert(sample_next_token(logits, greedy, {}, rng).token_id == 3);

    SamplingParams top1;
    top1.temperature = 1.0f;
    top1.top_k = 1;
    top1.top_p = 1.0f;
    top1.repetition_penalty = 1.0f;
    assert(sample_next_token(logits, top1, {}, rng).token_id == 3);

    SamplingParams pen;
    pen.temperature = 0.0f;
    pen.repetition_penalty = 2.0f;
    assert(sample_next_token(logits, pen, {3}, rng).token_id == 5);
    std::cout << "[PASS] test_sampling\n";
}

static void test_shared_checkpoint_generation() {
    std::filesystem::path ckpt = "checkpoints/tiny-gemma";
    if (!std::filesystem::exists(ckpt / "model.safetensors")) {
        ckpt = "../checkpoints/tiny-gemma";
    }
    if (!std::filesystem::exists(ckpt / "model.safetensors")) {
        ckpt = "../../checkpoints/tiny-gemma";
    }
    if (!std::filesystem::exists(ckpt / "model.safetensors")) {
        std::cout << "[SKIP] test_shared_checkpoint_generation (checkpoint not built yet)\n";
        return;
    }

    auto model = GemmaModel::load(ckpt.string());
    auto tok = TinyGemmaTokenizer::load((ckpt / "tokenizer.json").string());
    ContinuousBatchingEngine engine(std::move(model), std::move(tok), 3, 256);
    engine.start();

    std::string prompt = engine.tokenizer().apply_chat_template({
        {"user", "What is prefill vs decode in LLM inference?"},
    });
    SamplingParams sp;
    sp.temperature = 0.0f;
    sp.max_tokens = 32;
    auto req = engine.submit(prompt, sp, true);

    std::string out;
    while (true) {
        auto ev = req->channel->pop();
        if (ev.finished) break;
        out += ev.text_delta;
    }
    assert(out.find("Prefill") != std::string::npos || out.find("prefill") != std::string::npos);

    auto bench = engine.benchmark_kv_cache(prompt, 16);
    assert(bench.at("outputs_match").as_bool() == true);

    engine.stop();
    std::cout << "[PASS] test_shared_checkpoint_generation -> \"" << out.substr(0, 72) << "...\"\n";
}

int main() {
    test_kv_cache_equivalence();
    test_ragged_batched_decode();
    test_sampling();
    test_shared_checkpoint_generation();
    std::cout << "All C++20 Gemma engine tests passed!\n";
    return 0;
}
