#pragma once

// Zero-dependency multi-threaded HTTP/1.1 + Server-Sent Events (SSE) server in C++20.
// Exposes the exact same OpenAI-compatible API and serves the shared `web/` playground.

#include "json.hpp"
#include "scheduler.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <csignal>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace gemma {

struct HttpRequest {
    std::string method;
    std::string path;
    std::unordered_map<std::string, std::string> headers;
    std::string body;
};

class HttpServer {
    ContinuousBatchingEngine& engine_;
    std::string host_;
    int port_;
    std::filesystem::path web_dir_;
    std::atomic<bool> running_{false};
    int server_fd_ = -1;

    static constexpr std::pair<const char*, size_t> kDefaultBatchPrompts[8] = {
        {"What is prefill vs decode in LLM inference?", 48},
        {"How does the KV cache work?", 24},
        {"What is continuous batching?", 56},
        {"What is Grouped-Query Attention in Gemma?", 20},
        {"How do temperature, top-k, and top-p sampling work?", 44},
        {"What is TTFT and ITL?", 18},
        {"What makes the Gemma architecture distinctive?", 36},
        {"How does streaming SSE work in an LLM server?", 28},
    };

    static bool send_all(int fd, const char* data, size_t len) {
        size_t sent = 0;
        while (sent < len) {
            ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
            if (n <= 0) return false;
            sent += static_cast<size_t>(n);
        }
        return true;
    }

    static bool send_str(int fd, const std::string& s) {
        return send_all(fd, s.data(), s.size());
    }

    static bool send_chunk(int fd, const std::string& chunk) {
        if (chunk.empty()) return true;
        std::ostringstream oss;
        oss << std::hex << chunk.size() << "\r\n";
        std::string hdr = oss.str();
        return send_str(fd, hdr) && send_str(fd, chunk) && send_str(fd, "\r\n");
    }

    static void send_response(
        int fd,
        int status,
        const std::string& status_text,
        const std::string& content_type,
        const std::string& body) {
        std::ostringstream oss;
        oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
            << "Content-Type: " << content_type << "\r\n"
            << "Content-Length: " << body.size() << "\r\n"
            << "Access-Control-Allow-Origin: *\r\n"
            << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            << "Connection: close\r\n\r\n";
        send_str(fd, oss.str());
        if (!body.empty()) send_str(fd, body);
    }

    static void send_json(int fd, int status, const json::Value& j) {
        send_response(fd, status, status == 200 ? "OK" : "Error",
                      "application/json", j.dump());
    }

    static std::string to_lower_ascii(std::string s) {
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return s;
    }

    static bool read_http_request(int fd, HttpRequest& req) {
        std::string buf;
        char tmp[4096];
        size_t header_end = std::string::npos;

        while (header_end == std::string::npos) {
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) return false;
            buf.append(tmp, static_cast<size_t>(n));
            header_end = buf.find("\r\n\r\n");
            if (buf.size() > 1024 * 1024) return false;
        }

        std::string head = buf.substr(0, header_end);
        std::istringstream iss(head);
        std::string line;
        if (!std::getline(iss, line)) return false;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        {
            std::istringstream ls(line);
            ls >> req.method >> req.path;
            auto qpos = req.path.find('?');
            if (qpos != std::string::npos) req.path = req.path.substr(0, qpos);
        }

        size_t content_length = 0;
        while (std::getline(iss, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            auto colon = line.find(':');
            if (colon == std::string::npos) continue;
            std::string k = to_lower_ascii(line.substr(0, colon));
            std::string v = line.substr(colon + 1);
            size_t first = v.find_first_not_of(" \t");
            if (first != std::string::npos) v = v.substr(first);
            req.headers[k] = v;
            if (k == "content-length") {
                content_length = static_cast<size_t>(std::stoul(v));
            }
        }

        req.body = buf.substr(header_end + 4);
        while (req.body.size() < content_length) {
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) break;
            req.body.append(tmp, static_cast<size_t>(n));
        }
        if (req.body.size() > content_length) {
            req.body.resize(content_length);
        }
        return true;
    }

    static SamplingParams parse_sampling(const json::Value& body) {
        SamplingParams p;
        if (body.contains("max_tokens")) p.max_tokens = static_cast<size_t>(std::max<int64_t>(1, body.at("max_tokens").as_int(96)));
        if (body.contains("temperature")) p.temperature = static_cast<float>(body.at("temperature").as_double(0.7));
        if (body.contains("top_p")) p.top_p = static_cast<float>(body.at("top_p").as_double(0.9));
        if (body.contains("top_k")) p.top_k = static_cast<int>(body.at("top_k").as_int(40));
        if (body.contains("repetition_penalty")) p.repetition_penalty = static_cast<float>(body.at("repetition_penalty").as_double(1.08));
        if (body.contains("seed") && body.at("seed").is_number()) {
            p.seed = static_cast<uint64_t>(body.at("seed").as_int());
        }
        if (body.contains("stop")) {
            const auto& st = body.at("stop");
            if (st.is_string() && !st.as_string().empty()) {
                p.stop.push_back(st.as_string());
            } else if (st.is_array()) {
                for (const auto& item : st.as_array()) {
                    if (item.is_string() && !item.as_string().empty()) p.stop.push_back(item.as_string());
                }
            }
        }
        return p;
    }

    json::Value build_token_detail(const TokenEvent& ev) const {
        auto td = json::Value::object();
        td["token_id"] = ev.token_id;
        td["text"] = ev.text_delta;
        td["prob"] = round3(ev.prob);
        td["step_ms"] = ev.step_ms;
        td["phase"] = ev.is_prefill ? "prefill" : "decode";
        auto cands = json::Value::array();
        for (const auto& [tid, prob] : ev.top_candidates) {
            auto c = json::Value::object();
            c["token_id"] = tid;
            c["token"] = engine_.tokenizer().token_label(tid);
            c["prob"] = round3(prob);
            cands.push_back(std::move(c));
        }
        td["top_candidates"] = std::move(cands);
        return td;
    }

    void serve_static_file(int fd, const std::filesystem::path& file_path, const std::string& mime) {
        std::ifstream ifs(file_path, std::ios::binary);
        if (!ifs) {
            send_response(fd, 404, "Not Found", "text/plain", "Not Found");
            return;
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        send_response(fd, 200, "OK", mime, oss.str());
    }

    void handle_chat_or_completion(int fd, const json::Value& body, bool is_chat) {
        std::string prompt_text;
        if (is_chat) {
            if (!body.contains("messages") || !body.at("messages").is_array() ||
                body.at("messages").as_array().empty()) {
                auto err = json::Value::object();
                err["detail"] = "messages must be a non-empty list";
                send_json(fd, 400, err);
                return;
            }
            std::vector<ChatMessage> msgs;
            for (const auto& m : body.at("messages").as_array()) {
                msgs.push_back(ChatMessage{
                    m.contains("role") ? m.at("role").as_string_or("user") : "user",
                    m.contains("content") ? m.at("content").as_string_or("") : "",
                });
            }
            prompt_text = engine_.tokenizer().apply_chat_template(msgs);
        } else {
            prompt_text = body.contains("prompt") ? body.at("prompt").as_string_or("") : "";
        }

        auto params = parse_sampling(body);
        bool stream = body.contains("stream") && body.at("stream").as_bool(false);
        bool use_kv_cache = !body.contains("use_kv_cache") || body.at("use_kv_cache").as_bool(true);
        bool include_details = body.contains("include_token_details") &&
                               body.at("include_token_details").as_bool(false);

        int64_t created_ts = static_cast<int64_t>(std::time(nullptr));
        auto req = engine_.submit(prompt_text, params, use_kv_cache);
        std::string model_name = engine_.served_model_name();

        if (stream) {
            std::ostringstream hdr;
            hdr << "HTTP/1.1 200 OK\r\n"
                << "Content-Type: text/event-stream\r\n"
                << "Cache-Control: no-cache\r\n"
                << "Transfer-Encoding: chunked\r\n"
                << "Access-Control-Allow-Origin: *\r\n"
                << "Connection: close\r\n\r\n";
            if (!send_str(fd, hdr.str())) {
                req->cancelled.store(true);
                return;
            }

            if (is_chat) {
                auto first = json::Value::object();
                first["id"] = req->request_id;
                first["object"] = "chat.completion.chunk";
                first["created"] = created_ts;
                first["model"] = model_name;
                auto ch = json::Value::object();
                ch["index"] = 0;
                auto delta = json::Value::object();
                delta["role"] = "assistant";
                delta["content"] = "";
                ch["delta"] = std::move(delta);
                ch["finish_reason"] = nullptr;
                auto choices = json::Value::array();
                choices.push_back(std::move(ch));
                first["choices"] = std::move(choices);
                if (!send_chunk(fd, "data: " + first.dump() + "\n\n")) {
                    req->cancelled.store(true);
                    return;
                }
            }

            while (true) {
                auto ev = req->channel->pop();
                if (ev.finished) {
                    auto fin = json::Value::object();
                    fin["id"] = req->request_id;
                    fin["object"] = is_chat ? "chat.completion.chunk" : "text_completion";
                    fin["created"] = created_ts;
                    fin["model"] = model_name;
                    auto ch = json::Value::object();
                    ch["index"] = 0;
                    if (is_chat) ch["delta"] = json::Value::object();
                    else ch["text"] = "";
                    ch["finish_reason"] = ev.finish_reason;
                    auto choices = json::Value::array();
                    choices.push_back(std::move(ch));
                    fin["choices"] = std::move(choices);
                    auto usage = json::Value::object();
                    usage["prompt_tokens"] = ev.metrics.at("prompt_tokens").as_int();
                    usage["completion_tokens"] = ev.metrics.at("completion_tokens").as_int();
                    usage["total_tokens"] = ev.metrics.at("total_tokens").as_int();
                    fin["usage"] = std::move(usage);
                    fin["inference_metrics"] = ev.metrics;

                    send_chunk(fd, "data: " + fin.dump() + "\n\n");
                    send_chunk(fd, "data: [DONE]\n\n");
                    send_str(fd, "0\r\n\r\n");
                    return;
                }

                auto chunk = json::Value::object();
                chunk["id"] = req->request_id;
                chunk["object"] = is_chat ? "chat.completion.chunk" : "text_completion";
                chunk["created"] = created_ts;
                chunk["model"] = model_name;
                auto ch = json::Value::object();
                ch["index"] = 0;
                if (is_chat) {
                    auto delta = json::Value::object();
                    delta["content"] = ev.text_delta;
                    ch["delta"] = std::move(delta);
                } else {
                    ch["text"] = ev.text_delta;
                }
                ch["finish_reason"] = nullptr;
                auto choices = json::Value::array();
                choices.push_back(std::move(ch));
                chunk["choices"] = std::move(choices);
                if (include_details) {
                    chunk["token_detail"] = build_token_detail(ev);
                }
                if (!send_chunk(fd, "data: " + chunk.dump() + "\n\n")) {
                    req->cancelled.store(true);
                    return;
                }
            }
        }

        // Non-streaming path
        std::string full_text;
        std::string finish_reason = "stop";
        json::Value metrics;
        auto details = json::Value::array();

        while (true) {
            auto ev = req->channel->pop();
            if (ev.finished) {
                finish_reason = ev.finish_reason;
                metrics = ev.metrics;
                break;
            }
            full_text += ev.text_delta;
            if (include_details) details.push_back(build_token_detail(ev));
        }

        auto resp = json::Value::object();
        resp["id"] = req->request_id;
        resp["object"] = is_chat ? "chat.completion" : "text_completion";
        resp["created"] = created_ts;
        resp["model"] = model_name;
        auto ch = json::Value::object();
        ch["index"] = 0;
        if (is_chat) {
            auto msg = json::Value::object();
            msg["role"] = "assistant";
            msg["content"] = full_text;
            ch["message"] = std::move(msg);
        } else {
            ch["text"] = full_text;
        }
        ch["finish_reason"] = finish_reason;
        auto choices = json::Value::array();
        choices.push_back(std::move(ch));
        resp["choices"] = std::move(choices);
        auto usage = json::Value::object();
        usage["prompt_tokens"] = metrics.at("prompt_tokens").as_int();
        usage["completion_tokens"] = metrics.at("completion_tokens").as_int();
        usage["total_tokens"] = metrics.at("total_tokens").as_int();
        resp["usage"] = std::move(usage);
        resp["inference_metrics"] = metrics;
        if (include_details) resp["token_details"] = std::move(details);
        send_json(fd, 200, resp);
    }

    void handle_batch_benchmark(int fd, const json::Value& body) {
        size_t concurrency = body.contains("concurrency")
                                 ? static_cast<size_t>(std::clamp<int64_t>(body.at("concurrency").as_int(6), 2, 12))
                                 : 6;
        float temp = body.contains("temperature") ? static_cast<float>(body.at("temperature").as_double(0.2)) : 0.2f;

        std::vector<std::pair<std::string, size_t>> workload;
        if (body.contains("items") && body.at("items").is_array() && !body.at("items").as_array().empty()) {
            for (const auto& item : body.at("items").as_array()) {
                workload.emplace_back(
                    item.at("prompt").as_string_or(""),
                    static_cast<size_t>(item.contains("max_tokens") ? item.at("max_tokens").as_int(32) : 32));
            }
        } else {
            for (size_t i = 0; i < concurrency; ++i) {
                const auto& [p, m] = kDefaultBatchPrompts[i % 8];
                workload.emplace_back(p, m);
            }
        }

        auto batch_t0 = SteadyClock::now();
        size_t step_before = engine_.current_step_id();

        struct PendingItem {
            std::string prompt;
            size_t max_tok;
            std::shared_ptr<InferenceRequest> req;
        };
        std::vector<PendingItem> pending;
        pending.reserve(workload.size());

        for (size_t i = 0; i < workload.size(); ++i) {
            std::string formatted = engine_.tokenizer().apply_chat_template({{"user", workload[i].first}});
            SamplingParams sp;
            sp.max_tokens = workload[i].second;
            sp.temperature = temp;
            sp.top_p = 0.9f;
            sp.top_k = 40;
            char id_buf[32];
            std::snprintf(id_buf, sizeof(id_buf), "batch-%02zu", i + 1);
            auto req = engine_.submit(formatted, sp, true, id_buf);
            pending.push_back(PendingItem{workload[i].first, workload[i].second, std::move(req)});
        }

        // Consume all concurrent streams in parallel
        std::vector<std::future<json::Value>> futs;
        for (const auto& item : pending) {
            futs.push_back(std::async(std::launch::async, [item, batch_t0]() {
                std::string text;
                std::string finish_reason = "stop";
                json::Value metrics;
                while (true) {
                    auto ev = item.req->channel->pop();
                    if (ev.finished) {
                        finish_reason = ev.finish_reason;
                        metrics = ev.metrics;
                        break;
                    }
                    text += ev.text_delta;
                }
                auto r = json::Value::object();
                r["request_id"] = item.req->request_id;
                r["prompt"] = item.prompt;
                r["target_max_tokens"] = item.max_tok;
                r["output_preview"] = text.substr(0, 160);
                r["finish_reason"] = finish_reason;
                r["admitted_offset_ms"] = round2(item.req->has_admitted ? elapsed_ms(batch_t0, item.req->admitted_at) : 0.0);
                r["first_token_offset_ms"] = round2(item.req->has_first_token ? elapsed_ms(batch_t0, item.req->first_token_at) : 0.0);
                r["finished_offset_ms"] = round2(item.req->has_finished ? elapsed_ms(batch_t0, item.req->finished_at) : elapsed_ms(batch_t0, SteadyClock::now()));
                r["metrics"] = std::move(metrics);
                return r;
            }));
        }

        auto results_arr = json::Value::array();
        size_t total_comp_tokens = 0;
        for (auto& f : futs) {
            auto r = f.get();
            total_comp_tokens += static_cast<size_t>(r.at("metrics").at("completion_tokens").as_int());
            results_arr.push_back(std::move(r));
        }

        double wall_ms = elapsed_ms(batch_t0, SteadyClock::now());
        double agg_tps = static_cast<double>(total_comp_tokens) / std::max(wall_ms / 1000.0, 1e-6);

        auto res = json::Value::object();
        res["concurrency"] = workload.size();
        res["max_batch_size"] = engine_.max_batch_size();
        res["wall_time_ms"] = round2(wall_ms);
        res["total_completion_tokens"] = total_comp_tokens;
        res["aggregate_tokens_per_sec"] = round2(agg_tps);
        res["requests"] = std::move(results_arr);
        res["scheduler_trace"] = engine_.get_steps_after(step_before);
        send_json(fd, 200, res);
    }

    void handle_client(int fd) {
        try {
            HttpRequest req;
            if (!read_http_request(fd, req)) {
                ::close(fd);
                return;
            }

            if (req.method == "OPTIONS") {
                send_response(fd, 204, "No Content", "text/plain", "");
            } else if (req.method == "GET" && req.path == "/") {
                serve_static_file(fd, web_dir_ / "index.html", "text/html; charset=utf-8");
            } else if (req.method == "GET" && req.path == "/static/styles.css") {
                serve_static_file(fd, web_dir_ / "styles.css", "text/css; charset=utf-8");
            } else if (req.method == "GET" && req.path == "/static/app.js") {
                serve_static_file(fd, web_dir_ / "app.js", "text/javascript; charset=utf-8");
            } else if (req.method == "GET" && req.path == "/health") {
                auto m = engine_.get_metrics();
                auto h = json::Value::object();
                h["status"] = "ok";
                h["model"] = engine_.served_model_name();
                h["mode"] = "cpp20-native";
                h["device"] = "cpu";
                h["dtype"] = "float32";
                h["max_batch_size"] = engine_.max_batch_size();
                h["active_batch_size"] = m.at("scheduler").at("active_batch_size").as_int();
                h["queue_depth"] = m.at("scheduler").at("queue_depth").as_int();
                send_json(fd, 200, h);
            } else if (req.method == "GET" && req.path == "/v1/models") {
                auto item = json::Value::object();
                item["id"] = engine_.served_model_name();
                item["object"] = "model";
                item["created"] = static_cast<int64_t>(std::time(nullptr));
                item["owned_by"] = "gemma-inference-server-cpp";
                auto data = json::Value::array();
                data.push_back(std::move(item));
                auto out = json::Value::object();
                out["object"] = "list";
                out["data"] = std::move(data);
                send_json(fd, 200, out);
            } else if (req.method == "GET" && req.path == "/v1/engine/metrics") {
                send_json(fd, 200, engine_.get_metrics());
            } else if (req.method == "POST" && req.path == "/v1/debug/tokenize") {
                auto body = json::parse(req.body);
                std::string formatted;
                if (body.contains("messages") && body.at("messages").is_array()) {
                    std::vector<ChatMessage> msgs;
                    for (const auto& m : body.at("messages").as_array()) {
                        msgs.push_back(ChatMessage{
                            m.at("role").as_string_or("user"),
                            m.at("content").as_string_or(""),
                        });
                    }
                    formatted = engine_.tokenizer().apply_chat_template(msgs);
                } else {
                    formatted = body.contains("text") ? body.at("text").as_string_or("") : "";
                }
                auto ids = engine_.tokenizer().encode(formatted, true);
                auto toks = json::Value::array();
                for (size_t i = 0; i < ids.size(); ++i) {
                    auto t = json::Value::object();
                    t["index"] = i;
                    t["id"] = ids[i];
                    t["text"] = engine_.tokenizer().token_label(ids[i]);
                    toks.push_back(std::move(t));
                }
                auto out = json::Value::object();
                out["formatted_prompt"] = formatted;
                out["token_count"] = ids.size();
                out["tokens"] = std::move(toks);
                send_json(fd, 200, out);
            } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
                handle_chat_or_completion(fd, json::parse(req.body), true);
            } else if (req.method == "POST" && req.path == "/v1/completions") {
                handle_chat_or_completion(fd, json::parse(req.body), false);
            } else if (req.method == "POST" && req.path == "/v1/benchmark/kv-cache") {
                auto body = json::parse(req.body);
                std::string prompt = body.contains("prompt")
                                         ? body.at("prompt").as_string_or("How does the KV cache work?")
                                         : "How does the KV cache work?";
                size_t num_tokens = body.contains("num_tokens")
                                        ? static_cast<size_t>(body.at("num_tokens").as_int(40))
                                        : 40;
                std::string formatted = engine_.tokenizer().apply_chat_template({{"user", prompt}});
                send_json(fd, 200, engine_.benchmark_kv_cache(formatted, num_tokens));
            } else if (req.method == "POST" && req.path == "/v1/benchmark/batch") {
                handle_batch_benchmark(fd, json::parse(req.body));
            } else {
                auto err = json::Value::object();
                err["detail"] = "Not Found";
                send_json(fd, 404, err);
            }
        } catch (const std::exception& e) {
            auto err = json::Value::object();
            err["detail"] = e.what();
            send_json(fd, 500, err);
        }
        ::close(fd);
    }

public:
    HttpServer(
        ContinuousBatchingEngine& engine,
        std::string host,
        int port,
        std::filesystem::path web_dir)
        : engine_(engine), host_(std::move(host)), port_(port), web_dir_(std::move(web_dir)) {}

    void serve() {
        std::signal(SIGPIPE, SIG_IGN);
        server_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (server_fd_ < 0) throw std::runtime_error("socket() failed");

        int opt = 1;
        ::setsockopt(server_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port_));
        if (host_ == "0.0.0.0" || host_.empty()) {
            addr.sin_addr.s_addr = INADDR_ANY;
        } else {
            ::inet_pton(AF_INET, host_.c_str(), &addr.sin_addr);
        }

        if (::bind(server_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            ::close(server_fd_);
            throw std::runtime_error("bind() failed on port " + std::to_string(port_));
        }
        if (::listen(server_fd_, 64) < 0) {
            ::close(server_fd_);
            throw std::runtime_error("listen() failed");
        }

        running_.store(true);
        std::cout << "[gemma-server-cpp] listening on http://" << host_ << ":" << port_
                  << " | params=" << engine_.model().parameter_count()
                  << " | max_batch_size=" << engine_.max_batch_size() << std::endl;

        while (running_.load()) {
            sockaddr_in client_addr{};
            socklen_t client_len = sizeof(client_addr);
            int client_fd = ::accept(server_fd_, reinterpret_cast<sockaddr*>(&client_addr), &client_len);
            if (client_fd < 0) {
                if (!running_.load()) break;
                continue;
            }
            std::thread(&HttpServer::handle_client, this, client_fd).detach();
        }
        ::close(server_fd_);
    }
};

}  // namespace gemma
