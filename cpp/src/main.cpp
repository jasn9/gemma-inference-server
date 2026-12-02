// CLI entry point for the C++20 Gemma LLM Inference Server.

#include "gemma.hpp"
#include "scheduler.hpp"
#include "server.hpp"
#include "tokenizer.hpp"

#include <filesystem>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    std::string checkpoint_dir = "checkpoints/tiny-gemma";
    std::string web_dir = "web";
    std::string host = "0.0.0.0";
    int port = 8001;
    size_t max_batch_size = 4;
    size_t max_seq_len = 512;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_val = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + arg);
            return argv[++i];
        };
        if (arg == "--checkpoint") checkpoint_dir = next_val();
        else if (arg == "--web-dir") web_dir = next_val();
        else if (arg == "--host") host = next_val();
        else if (arg == "--port") port = std::stoi(next_val());
        else if (arg == "--max-batch-size") max_batch_size = std::stoul(next_val());
        else if (arg == "--max-seq-len") max_seq_len = std::stoul(next_val());
        else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: gemma-server-cpp [options]\n"
                      << "  --checkpoint <dir>      Checkpoint dir (default: checkpoints/tiny-gemma)\n"
                      << "  --web-dir <dir>         Shared web UI dir (default: web)\n"
                      << "  --host <ip>             Bind host (default: 0.0.0.0)\n"
                      << "  --port <port>           Bind port (default: 8001)\n"
                      << "  --max-batch-size <n>    Max concurrent batch slots (default: 4)\n"
                      << "  --max-seq-len <n>       Max sequence length (default: 512)\n";
            return 0;
        }
    }

    try {
        auto model = gemma::GemmaModel::load(checkpoint_dir);
        auto tokenizer = gemma::TinyGemmaTokenizer::load(checkpoint_dir + "/tokenizer.json");

        gemma::ContinuousBatchingEngine engine(
            std::move(model), std::move(tokenizer), max_batch_size, max_seq_len);
        engine.start();

        gemma::HttpServer server(engine, host, port, std::filesystem::path(web_dir));
        server.serve();
        engine.stop();
    } catch (const std::exception& e) {
        std::cerr << "[gemma-server-cpp] fatal error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
