#pragma once

// Continuous (Iteration-Level) Batching Engine in pure C++20.
// Mirrors Python's ContinuousBatchingEngine:
//   - waiting_queue -> bounded running_batch (up to max_batch_size)
//   - Prefill newly admitted sequences -> Batched Decode active sequences
//   - Immediate eviction on <eos>, stop string, or max_tokens
//   - Thread-safe per-request TokenChannel for zero-delay SSE streaming

#include "gemma.hpp"
#include "json.hpp"
#include "kv_cache.hpp"
#include "sampler.hpp"
#include "tokenizer.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace gemma {

using SteadyClock = std::chrono::steady_clock;

inline double elapsed_ms(SteadyClock::time_point a, SteadyClock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

inline double round2(double v) {
    return std::round(v * 100.0) / 100.0;
}

inline double round3(double v) {
    return std::round(v * 1000.0) / 1000.0;
}

struct TokenEvent {
    int token_id = -1;
    std::string text_delta;
    float prob = 0.0f;
    std::vector<std::pair<int, float>> top_candidates;
    double step_ms = 0.0;
    bool is_prefill = false;
    bool finished = false;
    std::string finish_reason;
    json::Value metrics;
};

class TokenChannel {
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<TokenEvent> queue_;

public:
    void push(TokenEvent ev) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            queue_.push_back(std::move(ev));
        }
        cv_.notify_one();
    }

    TokenEvent pop() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return !queue_.empty(); });
        auto ev = std::move(queue_.front());
        queue_.pop_front();
        return ev;
    }
};

struct StepTrace {
    size_t step_id = 0;
    std::string phase;
    size_t batch_size = 0;
    std::vector<std::string> request_ids;
    double duration_ms = 0.0;
    size_t tokens_generated = 0;
    size_t kv_cache_used_bytes = 0;
    size_t queue_depth = 0;
};

struct RequestSummary {
    std::string request_id;
    size_t prompt_tokens = 0;
    size_t completion_tokens = 0;
    bool use_kv_cache = true;
    double ttft_ms = 0.0;
    double avg_itl_ms = 0.0;
    double total_ms = 0.0;
    double tokens_per_sec = 0.0;
    std::string finish_reason;
};

struct InferenceRequest {
    std::string request_id;
    std::string prompt_text;
    std::vector<int> prompt_ids;
    SamplingParams sampling_params;
    bool use_kv_cache = true;
    std::shared_ptr<TokenChannel> channel = std::make_shared<TokenChannel>();

    std::string state = "waiting";
    std::unique_ptr<SequenceKVCache> kv_cache;
    std::vector<int> generated_ids;
    std::string generated_text;
    std::string finish_reason;
    std::atomic<bool> cancelled{false};

    SteadyClock::time_point created_at = SteadyClock::now();
    SteadyClock::time_point admitted_at;
    bool has_admitted = false;
    SteadyClock::time_point first_token_at;
    bool has_first_token = false;
    SteadyClock::time_point last_token_at;
    bool has_last_token = false;
    SteadyClock::time_point finished_at;
    bool has_finished = false;
    double prefill_ms = 0.0;
    std::vector<double> itl_ms;
    std::mt19937_64 rng;

    json::Value build_metrics() const {
        auto end_t = has_finished ? finished_at : SteadyClock::now();
        double total = elapsed_ms(created_at, end_t);
        double ttft = has_first_token ? elapsed_ms(created_at, first_token_at) : 0.0;
        double avg_itl = 0.0;
        if (!itl_ms.empty()) {
            double s = 0.0;
            for (double v : itl_ms) s += v;
            avg_itl = s / static_cast<double>(itl_ms.size());
        }
        double tps = !generated_ids.empty()
                         ? (static_cast<double>(generated_ids.size()) / std::max(total / 1000.0, 1e-6))
                         : 0.0;
        double decode_sec =
            std::max(elapsed_ms(has_first_token ? first_token_at : created_at, end_t) / 1000.0, 1e-6);
        double decode_tps = generated_ids.size() > 1
                                ? (static_cast<double>(generated_ids.size() - 1) / decode_sec)
                                : tps;

        auto m = json::Value::object();
        m["request_id"] = request_id;
        m["prompt_tokens"] = prompt_ids.size();
        m["completion_tokens"] = generated_ids.size();
        m["total_tokens"] = prompt_ids.size() + generated_ids.size();
        m["use_kv_cache"] = use_kv_cache;
        m["prefill_ms"] = round2(prefill_ms);
        m["ttft_ms"] = round2(ttft);
        m["avg_itl_ms"] = round2(avg_itl);
        m["total_ms"] = round2(total);
        m["tokens_per_sec"] = round2(tps);
        m["decode_tokens_per_sec"] = round2(decode_tps);
        m["finish_reason"] = finish_reason;
        return m;
    }
};

class ContinuousBatchingEngine {
    GemmaModel model_;
    TinyGemmaTokenizer tokenizer_;
    size_t max_batch_size_;
    size_t max_seq_len_;

    mutable std::mutex state_mu_;
    std::condition_variable wake_cv_;
    std::deque<std::shared_ptr<InferenceRequest>> waiting_queue_;
    std::vector<std::shared_ptr<InferenceRequest>> running_batch_;

    // Mutex protecting exclusive model access (used by KV benchmark)
    std::mutex compute_mu_;

    std::thread worker_;
    std::atomic<bool> stop_flag_{false};
    std::atomic<uint64_t> req_seq_{1};

    SteadyClock::time_point started_at_ = SteadyClock::now();
    size_t step_counter_ = 0;
    size_t total_requests_served_ = 0;
    size_t total_prompt_tokens_ = 0;
    size_t total_generated_tokens_ = 0;
    std::deque<StepTrace> recent_steps_;
    std::deque<RequestSummary> completed_requests_;
    std::deque<std::pair<SteadyClock::time_point, size_t>> throughput_window_;

    size_t current_kv_bytes_locked() const {
        size_t total = 0;
        for (const auto& r : running_batch_) {
            if (r->kv_cache) total += r->kv_cache->used_bytes();
        }
        return total;
    }

    bool apply_sampled_token(
        const std::shared_ptr<InferenceRequest>& req,
        const SampledToken& sampled,
        double step_ms,
        bool is_prefill) {
        auto now = SteadyClock::now();
        if (is_prefill) {
            req->first_token_at = now;
            req->has_first_token = true;
            req->prefill_ms = step_ms;
        } else if (req->has_last_token) {
            req->itl_ms.push_back(elapsed_ms(req->last_token_at, now));
        }
        req->last_token_at = now;
        req->has_last_token = true;

        bool is_eos = tokenizer_.is_stop_token(sampled.token_id);
        std::string delta = is_eos ? "" : tokenizer_.decode_token(sampled.token_id);
        if (!is_eos) {
            req->generated_ids.push_back(sampled.token_id);
            req->generated_text += delta;
            ++total_generated_tokens_;
        }

        std::string finish_reason;
        if (is_eos) {
            finish_reason = "stop";
        } else {
            for (const auto& stop_s : req->sampling_params.stop) {
                if (!stop_s.empty() && req->generated_text.find(stop_s) != std::string::npos) {
                    finish_reason = "stop";
                    break;
                }
            }
            if (finish_reason.empty() && req->generated_ids.size() >= req->sampling_params.max_tokens) {
                finish_reason = "length";
            } else if (finish_reason.empty() &&
                       req->prompt_ids.size() + req->generated_ids.size() >= max_seq_len_ - 1) {
                finish_reason = "length";
            }
        }

        if (!finish_reason.empty()) {
            req->finish_reason = finish_reason;
            req->finished_at = now;
            req->has_finished = true;
            req->state = "finished";
            auto metrics = req->build_metrics();

            if (!delta.empty()) {
                req->channel->push(TokenEvent{
                    sampled.token_id, delta, sampled.prob, sampled.top_candidates,
                    round2(step_ms), is_prefill, false, "", json::Value{}});
            }
            req->channel->push(TokenEvent{
                -1, "", 0.0f, {}, 0.0, false, true, finish_reason, metrics});

            ++total_requests_served_;
            completed_requests_.push_back(RequestSummary{
                req->request_id,
                req->prompt_ids.size(),
                req->generated_ids.size(),
                req->use_kv_cache,
                metrics.at("ttft_ms").as_double(),
                metrics.at("avg_itl_ms").as_double(),
                metrics.at("total_ms").as_double(),
                metrics.at("tokens_per_sec").as_double(),
                finish_reason,
            });
            if (completed_requests_.size() > 40) completed_requests_.pop_front();
            return true;
        }

        req->channel->push(TokenEvent{
            sampled.token_id, delta, sampled.prob, sampled.top_candidates,
            round2(step_ms), is_prefill, false, "", json::Value{}});
        req->state = "decoding";
        return false;
    }

    void worker_loop() {
        while (!stop_flag_.load()) {
            std::vector<std::shared_ptr<InferenceRequest>> newly_admitted;
            std::vector<std::shared_ptr<InferenceRequest>> decoding_reqs;

            {
                std::unique_lock<std::mutex> lk(state_mu_);
                wake_cv_.wait_for(lk, std::chrono::milliseconds(50), [&] {
                    return stop_flag_.load() || !waiting_queue_.empty() || !running_batch_.empty();
                });
                if (stop_flag_.load()) break;

                // Evict cancelled
                while (!waiting_queue_.empty() && waiting_queue_.front()->cancelled.load()) {
                    waiting_queue_.pop_front();
                }
                running_batch_.erase(
                    std::remove_if(running_batch_.begin(), running_batch_.end(),
                                   [](const auto& r) {
                                       if (r->cancelled.load()) {
                                           r->kv_cache.reset();
                                           r->state = "cancelled";
                                           return true;
                                       }
                                       return false;
                                   }),
                    running_batch_.end());

                // Admit waiting requests into free batch slots
                while (!waiting_queue_.empty() && running_batch_.size() < max_batch_size_) {
                    auto req = waiting_queue_.front();
                    waiting_queue_.pop_front();
                    if (req->cancelled.load()) continue;
                    req->admitted_at = SteadyClock::now();
                    req->has_admitted = true;
                    req->state = "prefill";
                    if (req->use_kv_cache) {
                        req->kv_cache = std::make_unique<SequenceKVCache>(
                            model_.config.num_hidden_layers,
                            model_.config.num_key_value_heads,
                            model_.config.head_dim,
                            max_seq_len_);
                    }
                    running_batch_.push_back(req);
                    newly_admitted.push_back(req);
                }
            }

            std::lock_guard<std::mutex> comp_lk(compute_mu_);

            // 1. PREFILL newly admitted requests
            for (const auto& req : newly_admitted) {
                if (req->cancelled.load()) continue;
                auto t0 = SteadyClock::now();
                auto logits = model_.prefill(req->prompt_ids, req->use_kv_cache ? req->kv_cache.get() : nullptr);
                double step_ms = elapsed_ms(t0, SteadyClock::now());

                auto sampled = sample_next_token(logits, req->sampling_params, req->generated_ids, req->rng);

                std::lock_guard<std::mutex> lk(state_mu_);
                total_prompt_tokens_ += req->prompt_ids.size();
                bool done = apply_sampled_token(req, sampled, step_ms, true);
                ++step_counter_;
                throughput_window_.emplace_back(SteadyClock::now(), 1);
                if (throughput_window_.size() > 200) throughput_window_.pop_front();
                recent_steps_.push_back(StepTrace{
                    step_counter_, "prefill", 1, {req->request_id}, round2(step_ms), 1,
                    current_kv_bytes_locked(), waiting_queue_.size()});
                if (recent_steps_.size() > 80) recent_steps_.pop_front();

                if (done) {
                    req->kv_cache.reset();
                    running_batch_.erase(
                        std::remove(running_batch_.begin(), running_batch_.end(), req),
                        running_batch_.end());
                }
            }

            // 2. BATCHED DECODE for all active decoding sequences
            {
                std::lock_guard<std::mutex> lk(state_mu_);
                for (const auto& r : running_batch_) {
                    if (!r->cancelled.load() && r->state == "decoding") {
                        decoding_reqs.push_back(r);
                    }
                }
            }
            if (decoding_reqs.empty()) continue;

            std::vector<std::shared_ptr<InferenceRequest>> cached_reqs;
            std::vector<std::shared_ptr<InferenceRequest>> uncached_reqs;
            for (const auto& r : decoding_reqs) {
                if (r->use_kv_cache) cached_reqs.push_back(r);
                else uncached_reqs.push_back(r);
            }

            auto t0 = SteadyClock::now();
            std::unordered_map<std::string, std::vector<float>> logits_by_id;

            if (!cached_reqs.empty()) {
                std::vector<int> tids;
                std::vector<size_t> pos;
                std::vector<SequenceKVCache*> caches;
                tids.reserve(cached_reqs.size());
                pos.reserve(cached_reqs.size());
                caches.reserve(cached_reqs.size());
                for (const auto& r : cached_reqs) {
                    tids.push_back(r->generated_ids.back());
                    pos.push_back(r->prompt_ids.size() + r->generated_ids.size() - 1);
                    caches.push_back(r->kv_cache.get());
                }
                auto batch_logits = model_.decode_batch(tids, pos, caches);
                for (size_t i = 0; i < cached_reqs.size(); ++i) {
                    logits_by_id[cached_reqs[i]->request_id] = std::move(batch_logits[i]);
                }
            }
            for (const auto& r : uncached_reqs) {
                std::vector<int> full = r->prompt_ids;
                full.insert(full.end(), r->generated_ids.begin(), r->generated_ids.end());
                logits_by_id[r->request_id] = model_.forward_no_cache(full);
            }

            double step_ms = elapsed_ms(t0, SteadyClock::now());

            std::lock_guard<std::mutex> lk(state_mu_);
            std::vector<std::string> step_ids;
            step_ids.reserve(decoding_reqs.size());
            std::vector<std::shared_ptr<InferenceRequest>> finished;

            for (const auto& r : decoding_reqs) {
                step_ids.push_back(r->request_id);
                auto sampled = sample_next_token(
                    logits_by_id[r->request_id], r->sampling_params, r->generated_ids, r->rng);
                if (apply_sampled_token(r, sampled, step_ms, false)) {
                    finished.push_back(r);
                }
            }

            ++step_counter_;
            throughput_window_.emplace_back(SteadyClock::now(), decoding_reqs.size());
            if (throughput_window_.size() > 200) throughput_window_.pop_front();
            recent_steps_.push_back(StepTrace{
                step_counter_, "decode", decoding_reqs.size(), std::move(step_ids),
                round2(step_ms), decoding_reqs.size(), current_kv_bytes_locked(),
                waiting_queue_.size()});
            if (recent_steps_.size() > 80) recent_steps_.pop_front();

            // Immediately evict finished requests & free their KV caches!
            for (const auto& f : finished) {
                f->kv_cache.reset();
                running_batch_.erase(
                    std::remove(running_batch_.begin(), running_batch_.end(), f),
                    running_batch_.end());
            }
        }
    }

public:
    ContinuousBatchingEngine(
        GemmaModel model,
        TinyGemmaTokenizer tokenizer,
        size_t max_batch_size = 4,
        size_t max_seq_len = 512)
        : model_(std::move(model)),
          tokenizer_(std::move(tokenizer)),
          max_batch_size_(std::max<size_t>(1, max_batch_size)),
          max_seq_len_(std::min(max_seq_len, model_.config.max_position_embeddings)) {}

    ~ContinuousBatchingEngine() { stop(); }

    void start() {
        stop_flag_.store(false);
        worker_ = std::thread([this] { worker_loop(); });
    }

    void stop() {
        if (worker_.joinable()) {
            stop_flag_.store(true);
            wake_cv_.notify_all();
            worker_.join();
        }
    }

    const GemmaModel& model() const { return model_; }
    const TinyGemmaTokenizer& tokenizer() const { return tokenizer_; }
    size_t max_batch_size() const { return max_batch_size_; }
    size_t max_seq_len() const { return max_seq_len_; }
    std::string served_model_name() const { return "tiny-gemma-cpp"; }

    std::shared_ptr<InferenceRequest> submit(
        const std::string& prompt_text,
        const SamplingParams& params,
        bool use_kv_cache = true,
        const std::string& custom_id = "") {
        auto req = std::make_shared<InferenceRequest>();
        req->request_id = custom_id.empty()
                              ? ("req-cpp-" + std::to_string(req_seq_.fetch_add(1)))
                              : custom_id;
        req->prompt_text = prompt_text;
        req->prompt_ids = tokenizer_.encode(prompt_text, true);
        if (req->prompt_ids.size() >= max_seq_len_) {
            req->prompt_ids.resize(max_seq_len_ - 1);
        }
        if (req->prompt_ids.empty()) req->prompt_ids.push_back(tokenizer_.bos_token_id);
        req->sampling_params = params;
        req->use_kv_cache = use_kv_cache;
        req->rng.seed(params.seed.value_or(
            static_cast<uint64_t>(SteadyClock::now().time_since_epoch().count())));

        {
            std::lock_guard<std::mutex> lk(state_mu_);
            waiting_queue_.push_back(req);
        }
        wake_cv_.notify_one();
        return req;
    }

    json::Value benchmark_kv_cache(const std::string& prompt_text, size_t num_tokens = 40) {
        std::lock_guard<std::mutex> comp_lk(compute_mu_);
        auto prompt_ids = tokenizer_.encode(prompt_text, true);
        size_t cap = (max_seq_len_ > prompt_ids.size() + 2) ? (max_seq_len_ - prompt_ids.size() - 2) : 4;
        num_tokens = std::clamp<size_t>(num_tokens, 4, cap);

        SamplingParams greedy;
        greedy.max_tokens = num_tokens;
        greedy.temperature = 0.0f;
        greedy.repetition_penalty = 1.0f;
        std::mt19937_64 rng(0);

        // Path A: WITH KV CACHE
        SequenceKVCache cache(
            model_.config.num_hidden_layers,
            model_.config.num_key_value_heads,
            model_.config.head_dim,
            max_seq_len_);
        std::vector<int> cached_ids;
        auto cached_ms_arr = json::Value::array();
        double cached_total = 0.0;

        auto t0 = SteadyClock::now();
        auto logits = model_.prefill(prompt_ids, &cache);
        double ms0 = elapsed_ms(t0, SteadyClock::now());
        cached_ms_arr.push_back(round3(ms0));
        cached_total += ms0;
        cached_ids.push_back(sample_next_token(logits, greedy, {}, rng).token_id);

        for (size_t i = 1; i < num_tokens; ++i) {
            size_t pos = prompt_ids.size() + cached_ids.size() - 1;
            auto ts = SteadyClock::now();
            auto step_logits = model_.decode_batch({cached_ids.back()}, {pos}, {&cache})[0];
            double ms = elapsed_ms(ts, SteadyClock::now());
            cached_ms_arr.push_back(round3(ms));
            cached_total += ms;
            cached_ids.push_back(sample_next_token(step_logits, greedy, {}, rng).token_id);
        }

        // Path B: WITHOUT KV CACHE
        std::vector<int> uncached_ids;
        auto uncached_ms_arr = json::Value::array();
        double uncached_total = 0.0;

        t0 = SteadyClock::now();
        logits = model_.forward_no_cache(prompt_ids);
        ms0 = elapsed_ms(t0, SteadyClock::now());
        uncached_ms_arr.push_back(round3(ms0));
        uncached_total += ms0;
        uncached_ids.push_back(sample_next_token(logits, greedy, {}, rng).token_id);

        for (size_t i = 1; i < num_tokens; ++i) {
            std::vector<int> full = prompt_ids;
            full.insert(full.end(), uncached_ids.begin(), uncached_ids.end());
            auto ts = SteadyClock::now();
            auto step_logits = model_.forward_no_cache(full);
            double ms = elapsed_ms(ts, SteadyClock::now());
            uncached_ms_arr.push_back(round3(ms));
            uncached_total += ms;
            uncached_ids.push_back(sample_next_token(step_logits, greedy, {}, rng).token_id);
        }

        auto kv_obj = json::Value::object();
        kv_obj["used_bytes"] = cache.used_bytes();
        kv_obj["allocated_bytes"] = cache.allocated_bytes();
        kv_obj["used_kb"] = round2(static_cast<double>(cache.used_bytes()) / 1024.0);
        kv_obj["formula"] = "2 x " + std::to_string(model_.config.num_hidden_layers) +
                            " layers x " + std::to_string(model_.config.num_key_value_heads) +
                            " kv_heads x " + std::to_string(model_.config.head_dim) +
                            " head_dim x " + std::to_string(prompt_ids.size() + num_tokens - 1) +
                            " tokens";

        auto res = json::Value::object();
        res["prompt_tokens"] = prompt_ids.size();
        res["generated_tokens"] = num_tokens;
        res["outputs_match"] = (cached_ids == uncached_ids);
        res["generated_text"] = tokenizer_.decode(cached_ids);
        res["cached_step_ms"] = std::move(cached_ms_arr);
        res["uncached_step_ms"] = std::move(uncached_ms_arr);
        res["cached_total_ms"] = round2(cached_total);
        res["uncached_total_ms"] = round2(uncached_total);
        res["speedup"] = round2(uncached_total / std::max(cached_total, 1e-6));
        res["kv_cache"] = std::move(kv_obj);
        return res;
    }

    size_t current_step_id() const {
        std::lock_guard<std::mutex> lk(state_mu_);
        return step_counter_;
    }

    json::Value get_steps_after(size_t step_before) const {
        std::lock_guard<std::mutex> lk(state_mu_);
        auto arr = json::Value::array();
        for (const auto& s : recent_steps_) {
            if (s.step_id <= step_before) continue;
            auto item = json::Value::object();
            item["step_id"] = s.step_id;
            item["phase"] = s.phase;
            item["batch_size"] = s.batch_size;
            auto ids = json::Value::array();
            for (const auto& id : s.request_ids) ids.push_back(id);
            item["request_ids"] = std::move(ids);
            item["duration_ms"] = s.duration_ms;
            item["queue_depth"] = s.queue_depth;
            arr.push_back(std::move(item));
        }
        return arr;
    }

    json::Value get_metrics() const {
        std::lock_guard<std::mutex> lk(state_mu_);
        auto now = SteadyClock::now();

        size_t recent_toks = 0;
        SteadyClock::time_point first_ts = now, last_ts = now;
        size_t recent_cnt = 0;
        for (const auto& [ts, n] : throughput_window_) {
            if (elapsed_ms(ts, now) <= 10000.0) {
                if (recent_cnt == 0) first_ts = ts;
                last_ts = ts;
                recent_toks += n;
                ++recent_cnt;
            }
        }
        double rolling_tps = 0.0;
        if (recent_cnt >= 2) {
            double span = std::max(elapsed_ms(first_ts, last_ts) / 1000.0, 0.05);
            rolling_tps = static_cast<double>(recent_toks) / span;
        }

        double avg_ttft = 0.0, avg_itl = 0.0;
        if (!completed_requests_.empty()) {
            for (const auto& c : completed_requests_) {
                avg_ttft += c.ttft_ms;
                avg_itl += c.avg_itl_ms;
            }
            avg_ttft /= static_cast<double>(completed_requests_.size());
            avg_itl /= static_cast<double>(completed_requests_.size());
        }

        size_t kv_used = current_kv_bytes_locked();
        size_t kv_alloc = 0;
        for (const auto& r : running_batch_) {
            if (r->kv_cache) kv_alloc += r->kv_cache->allocated_bytes();
        }

        auto m = json::Value::object();
        m["name"] = served_model_name();
        m["mode"] = "cpp20-native";
        m["device"] = "cpu";
        m["dtype"] = "float32";
        m["parameter_count"] = model_.parameter_count();
        m["vocab_size"] = model_.config.vocab_size;
        m["num_layers"] = model_.config.num_hidden_layers;
        m["hidden_size"] = model_.config.hidden_size;
        m["num_attention_heads"] = model_.config.num_attention_heads;
        m["num_kv_heads"] = model_.config.num_key_value_heads;
        m["head_dim"] = model_.config.head_dim;
        m["max_seq_len"] = max_seq_len_;

        auto active_slots = json::Value::array();
        for (const auto& r : running_batch_) {
            auto sl = json::Value::object();
            sl["request_id"] = r->request_id;
            sl["state"] = r->state;
            sl["prompt_tokens"] = r->prompt_ids.size();
            sl["generated_tokens"] = r->generated_ids.size();
            sl["max_tokens"] = r->sampling_params.max_tokens;
            sl["use_kv_cache"] = r->use_kv_cache;
            sl["kv_cache_kb"] = round2(r->kv_cache ? (static_cast<double>(r->kv_cache->used_bytes()) / 1024.0) : 0.0);
            active_slots.push_back(std::move(sl));
        }

        auto q_arr = json::Value::array();
        for (const auto& r : waiting_queue_) {
            auto qi = json::Value::object();
            qi["request_id"] = r->request_id;
            qi["prompt_tokens"] = r->prompt_ids.size();
            qi["max_tokens"] = r->sampling_params.max_tokens;
            qi["wait_ms"] = round2(elapsed_ms(r->created_at, now));
            q_arr.push_back(std::move(qi));
        }

        auto sched = json::Value::object();
        sched["max_batch_size"] = max_batch_size_;
        sched["active_batch_size"] = running_batch_.size();
        sched["queue_depth"] = waiting_queue_.size();
        sched["utilization_pct"] = round2(100.0 * static_cast<double>(running_batch_.size()) / static_cast<double>(max_batch_size_));
        sched["total_steps"] = step_counter_;
        sched["active_slots"] = std::move(active_slots);
        sched["waiting_queue"] = std::move(q_arr);

        auto kv = json::Value::object();
        kv["used_bytes"] = kv_used;
        kv["allocated_bytes"] = kv_alloc;
        kv["used_kb"] = round2(static_cast<double>(kv_used) / 1024.0);
        kv["allocated_kb"] = round2(static_cast<double>(kv_alloc) / 1024.0);

        auto totals = json::Value::object();
        totals["uptime_sec"] = round2(elapsed_ms(started_at_, now) / 1000.0);
        totals["requests_served"] = total_requests_served_;
        totals["prompt_tokens"] = total_prompt_tokens_;
        totals["generated_tokens"] = total_generated_tokens_;
        totals["rolling_tokens_per_sec"] = round2(rolling_tps);
        totals["avg_ttft_ms"] = round2(avg_ttft);
        totals["avg_itl_ms"] = round2(avg_itl);

        auto steps = json::Value::array();
        size_t s_start = recent_steps_.size() > 32 ? recent_steps_.size() - 32 : 0;
        for (size_t i = s_start; i < recent_steps_.size(); ++i) {
            const auto& s = recent_steps_[i];
            auto si = json::Value::object();
            si["step_id"] = s.step_id;
            si["phase"] = s.phase;
            si["batch_size"] = s.batch_size;
            auto ids = json::Value::array();
            for (const auto& id : s.request_ids) ids.push_back(id);
            si["request_ids"] = std::move(ids);
            si["duration_ms"] = s.duration_ms;
            si["tokens_generated"] = s.tokens_generated;
            si["kv_cache_kb"] = round2(static_cast<double>(s.kv_cache_used_bytes) / 1024.0);
            si["queue_depth"] = s.queue_depth;
            steps.push_back(std::move(si));
        }

        auto reqs = json::Value::array();
        size_t r_start = completed_requests_.size() > 12 ? completed_requests_.size() - 12 : 0;
        for (size_t i = r_start; i < completed_requests_.size(); ++i) {
            const auto& c = completed_requests_[i];
            auto ri = json::Value::object();
            ri["request_id"] = c.request_id;
            ri["prompt_tokens"] = c.prompt_tokens;
            ri["completion_tokens"] = c.completion_tokens;
            ri["use_kv_cache"] = c.use_kv_cache;
            ri["ttft_ms"] = c.ttft_ms;
            ri["avg_itl_ms"] = c.avg_itl_ms;
            ri["total_ms"] = c.total_ms;
            ri["tokens_per_sec"] = c.tokens_per_sec;
            ri["finish_reason"] = c.finish_reason;
            reqs.push_back(std::move(ri));
        }

        auto out = json::Value::object();
        out["model"] = std::move(m);
        out["scheduler"] = std::move(sched);
        out["kv_cache"] = std::move(kv);
        out["totals"] = std::move(totals);
        out["recent_steps"] = std::move(steps);
        out["recent_requests"] = std::move(reqs);
        return out;
    }
};

}  // namespace gemma
