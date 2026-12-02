#pragma once

// Gemma-compatible tokenizer matching Python's TinyGemmaTokenizer & official Gemma turn template.

#include "json.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace gemma {

struct ChatMessage {
    std::string role;
    std::string content;
};

class TinyGemmaTokenizer {
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int> token_to_id_;
    std::regex pattern_;

    static std::string to_lower(const std::string& s) {
        std::string out = s;
        for (char& c : out) {
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        return out;
    }

    static std::string trim(const std::string& s) {
        size_t a = 0;
        while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
        size_t b = s.size();
        while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
        return s.substr(a, b - a);
    }

public:
    int pad_token_id = 0;
    int bos_token_id = 1;
    int eos_token_id = 2;
    int unk_token_id = 3;
    int start_of_turn_id = 4;
    int end_of_turn_id = 5;

    TinyGemmaTokenizer()
        : pattern_(
              R"(<pad>|<bos>|<eos>|<unk>|<start_of_turn>|<end_of_turn>|\n| ?[A-Za-z0-9_'-]+| ?[^\sA-Za-z0-9_'-])") {}

    explicit TinyGemmaTokenizer(std::vector<std::string> vocab) : TinyGemmaTokenizer() {
        id_to_token_ = std::move(vocab);
        for (int i = 0; i < static_cast<int>(id_to_token_.size()); ++i) {
            token_to_id_[id_to_token_[i]] = i;
        }
        auto get_id = [&](const std::string& tok, int fallback) {
            auto it = token_to_id_.find(tok);
            return it != token_to_id_.end() ? it->second : fallback;
        };
        pad_token_id = get_id("<pad>", 0);
        bos_token_id = get_id("<bos>", 1);
        eos_token_id = get_id("<eos>", 2);
        unk_token_id = get_id("<unk>", 3);
        start_of_turn_id = get_id("<start_of_turn>", 4);
        end_of_turn_id = get_id("<end_of_turn>", 5);
    }

    static TinyGemmaTokenizer load(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs) throw std::runtime_error("Failed to open tokenizer.json: " + path);
        std::ostringstream oss;
        oss << ifs.rdbuf();
        auto root = json::parse(oss.str());
        std::vector<std::string> vocab;
        for (const auto& item : root.at("vocab").as_array()) {
            vocab.push_back(item.as_string());
        }
        return TinyGemmaTokenizer(std::move(vocab));
    }

    size_t vocab_size() const { return id_to_token_.size(); }

    bool is_stop_token(int token_id) const {
        return token_id == eos_token_id || token_id == end_of_turn_id;
    }

    std::vector<int> encode(const std::string& text, bool add_bos = true) const {
        std::vector<int> ids;
        if (add_bos) ids.push_back(bos_token_id);

        auto begin = std::sregex_iterator(text.begin(), text.end(), pattern_);
        auto end = std::sregex_iterator();
        for (auto it = begin; it != end; ++it) {
            std::string piece = it->str();
            if (auto f = token_to_id_.find(piece); f != token_to_id_.end()) {
                ids.push_back(f->second);
            } else if (auto fl = token_to_id_.find(to_lower(piece)); fl != token_to_id_.end()) {
                ids.push_back(fl->second);
            } else {
                size_t first_non_space = piece.find_first_not_of(' ');
                std::string stripped =
                    first_non_space == std::string::npos ? "" : piece.substr(first_non_space);
                if (auto fs = token_to_id_.find(stripped); fs != token_to_id_.end()) {
                    ids.push_back(fs->second);
                } else if (auto fsl = token_to_id_.find(to_lower(stripped));
                           fsl != token_to_id_.end()) {
                    ids.push_back(fsl->second);
                } else {
                    ids.push_back(unk_token_id);
                }
            }
        }
        return ids;
    }

    std::string decode_token(int token_id) const {
        if (token_id < 0 || token_id >= static_cast<int>(id_to_token_.size())) return "";
        const std::string& tok = id_to_token_[token_id];
        if (tok == "<pad>" || tok == "<bos>" || tok == "<eos>" || tok == "<unk>" ||
            tok == "<start_of_turn>" || tok == "<end_of_turn>") {
            return "";
        }
        return tok;
    }

    std::string token_label(int token_id) const {
        if (token_id >= 0 && token_id < static_cast<int>(id_to_token_.size())) {
            return id_to_token_[token_id];
        }
        return "<id:" + std::to_string(token_id) + ">";
    }

    std::string decode(const std::vector<int>& token_ids) const {
        std::string out;
        for (int tid : token_ids) out += decode_token(tid);
        return out;
    }

    std::string apply_chat_template(const std::vector<ChatMessage>& messages) const {
        std::string out;
        std::string system_prefix;
        for (const auto& msg : messages) {
            std::string content = trim(msg.content);
            if (msg.role == "system") {
                system_prefix = content.empty() ? "" : (content + "\n");
                continue;
            }
            std::string gemma_role = (msg.role == "assistant") ? "model" : "user";
            if (gemma_role == "user" && !system_prefix.empty()) {
                content = system_prefix + content;
                system_prefix.clear();
            }
            out += "<start_of_turn>" + gemma_role + "\n" + content + "<end_of_turn>\n";
        }
        out += "<start_of_turn>model\n";
        return out;
    }
};

}  // namespace gemma
