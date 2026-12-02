#pragma once

// Minimal, zero-dependency JSON parser and serializer for C++20.
// Supports null, bool, double/int64, string (with escape handling), array, and object.

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace gemma::json {

class Value {
public:
    using Array = std::vector<Value>;
    using Object = std::map<std::string, Value>;

private:
    std::variant<std::nullptr_t, bool, double, std::string, Array, Object> data_;

public:
    Value() : data_(nullptr) {}
    Value(std::nullptr_t) : data_(nullptr) {}
    Value(bool b) : data_(b) {}
    Value(int v) : data_(static_cast<double>(v)) {}
    Value(int64_t v) : data_(static_cast<double>(v)) {}
    Value(size_t v) : data_(static_cast<double>(v)) {}
    Value(double v) : data_(v) {}
    Value(const char* s) : data_(std::string(s)) {}
    Value(std::string s) : data_(std::move(s)) {}
    Value(Array a) : data_(std::move(a)) {}
    Value(Object o) : data_(std::move(o)) {}

    static Value array() { return Value(Array{}); }
    static Value object() { return Value(Object{}); }

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(data_); }
    bool is_bool() const { return std::holds_alternative<bool>(data_); }
    bool is_number() const { return std::holds_alternative<double>(data_); }
    bool is_string() const { return std::holds_alternative<std::string>(data_); }
    bool is_array() const { return std::holds_alternative<Array>(data_); }
    bool is_object() const { return std::holds_alternative<Object>(data_); }

    bool as_bool(bool def = false) const {
        return is_bool() ? std::get<bool>(data_) : def;
    }
    double as_double(double def = 0.0) const {
        return is_number() ? std::get<double>(data_) : def;
    }
    int64_t as_int(int64_t def = 0) const {
        return is_number() ? static_cast<int64_t>(std::get<double>(data_)) : def;
    }
    const std::string& as_string() const {
        if (!is_string()) throw std::runtime_error("JSON value is not a string");
        return std::get<std::string>(data_);
    }
    std::string as_string_or(const std::string& def) const {
        return is_string() ? std::get<std::string>(data_) : def;
    }
    const Array& as_array() const {
        if (!is_array()) throw std::runtime_error("JSON value is not an array");
        return std::get<Array>(data_);
    }
    Array& as_array() {
        if (!is_array()) data_ = Array{};
        return std::get<Array>(data_);
    }
    const Object& as_object() const {
        if (!is_object()) throw std::runtime_error("JSON value is not an object");
        return std::get<Object>(data_);
    }
    Object& as_object() {
        if (!is_object()) data_ = Object{};
        return std::get<Object>(data_);
    }

    bool contains(const std::string& key) const {
        if (!is_object()) return false;
        const auto& obj = std::get<Object>(data_);
        return obj.find(key) != obj.end();
    }

    const Value& at(const std::string& key) const {
        return as_object().at(key);
    }

    Value& operator[](const std::string& key) {
        return as_object()[key];
    }

    void push_back(Value v) {
        as_array().push_back(std::move(v));
    }

    std::string dump() const {
        std::ostringstream oss;
        write_to(oss);
        return oss.str();
    }

private:
    static void write_escaped(std::ostringstream& oss, const std::string& s) {
        oss << '"';
        for (unsigned char c : s) {
            switch (c) {
                case '"': oss << "\\\""; break;
                case '\\': oss << "\\\\"; break;
                case '\b': oss << "\\b"; break;
                case '\f': oss << "\\f"; break;
                case '\n': oss << "\\n"; break;
                case '\r': oss << "\\r"; break;
                case '\t': oss << "\\t"; break;
                default:
                    if (c < 0x20) {
                        oss << "\\u00" << std::hex << std::setw(2) << std::setfill('0')
                            << static_cast<int>(c) << std::dec;
                    } else {
                        oss << static_cast<char>(c);
                    }
            }
        }
        oss << '"';
    }

    void write_to(std::ostringstream& oss) const {
        if (is_null()) {
            oss << "null";
        } else if (is_bool()) {
            oss << (std::get<bool>(data_) ? "true" : "false");
        } else if (is_number()) {
            double v = std::get<double>(data_);
            if (!std::isfinite(v)) {
                oss << "null";
            } else if (std::floor(v) == v && std::abs(v) < 9e15) {
                oss << static_cast<int64_t>(v);
            } else {
                oss << std::setprecision(6) << v;
            }
        } else if (is_string()) {
            write_escaped(oss, std::get<std::string>(data_));
        } else if (is_array()) {
            oss << '[';
            const auto& arr = std::get<Array>(data_);
            for (size_t i = 0; i < arr.size(); ++i) {
                if (i > 0) oss << ',';
                arr[i].write_to(oss);
            }
            oss << ']';
        } else if (is_object()) {
            oss << '{';
            const auto& obj = std::get<Object>(data_);
            bool first = true;
            for (const auto& [k, v] : obj) {
                if (!first) oss << ',';
                first = false;
                write_escaped(oss, k);
                oss << ':';
                v.write_to(oss);
            }
            oss << '}';
        }
    }
};

class Parser {
    const std::string& src_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < src_.size() &&
               (src_[pos_] == ' ' || src_[pos_] == '\t' || src_[pos_] == '\r' || src_[pos_] == '\n')) {
            ++pos_;
        }
    }

    char peek() const {
        if (pos_ >= src_.size()) throw std::runtime_error("Unexpected end of JSON");
        return src_[pos_];
    }

    std::string parse_string() {
        if (src_[pos_++] != '"') throw std::runtime_error("Expected '\"'");
        std::string out;
        while (pos_ < src_.size()) {
            char c = src_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos_ >= src_.size()) throw std::runtime_error("Truncated escape in JSON");
                char esc = src_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > src_.size()) throw std::runtime_error("Invalid \\u escape");
                        unsigned code = std::stoul(src_.substr(pos_, 4), nullptr, 16);
                        pos_ += 4;
                        if (code < 0x80) {
                            out.push_back(static_cast<char>(code));
                        } else if (code < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (code >> 6)));
                            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (code >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                        }
                        break;
                    }
                    default:
                        out.push_back(esc);
                        break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    Value parse_number() {
        size_t start = pos_;
        if (src_[pos_] == '-') ++pos_;
        while (pos_ < src_.size() && (std::isdigit(static_cast<unsigned char>(src_[pos_])) ||
                                      src_[pos_] == '.' || src_[pos_] == 'e' || src_[pos_] == 'E' ||
                                      src_[pos_] == '+' || src_[pos_] == '-')) {
            if ((src_[pos_] == '+' || src_[pos_] == '-') && pos_ > start &&
                src_[pos_ - 1] != 'e' && src_[pos_ - 1] != 'E') {
                break;
            }
            ++pos_;
        }
        return Value(std::stod(src_.substr(start, pos_ - start)));
    }

    Value parse_array() {
        ++pos_;  // '['
        Value::Array arr;
        skip_ws();
        if (peek() == ']') {
            ++pos_;
            return Value(std::move(arr));
        }
        while (true) {
            skip_ws();
            arr.push_back(parse_value());
            skip_ws();
            char c = peek();
            if (c == ']') {
                ++pos_;
                return Value(std::move(arr));
            }
            if (c != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
            ++pos_;
        }
    }

    Value parse_object() {
        ++pos_;  // '{'
        Value::Object obj;
        skip_ws();
        if (peek() == '}') {
            ++pos_;
            return Value(std::move(obj));
        }
        while (true) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            if (peek() != ':') throw std::runtime_error("Expected ':' in JSON object");
            ++pos_;
            skip_ws();
            obj[std::move(key)] = parse_value();
            skip_ws();
            char c = peek();
            if (c == '}') {
                ++pos_;
                return Value(std::move(obj));
            }
            if (c != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
            ++pos_;
        }
    }

public:
    explicit Parser(const std::string& src) : src_(src) {}

    Value parse_value() {
        skip_ws();
        char c = peek();
        if (c == '"') return Value(parse_string());
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == 't' && src_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            return Value(true);
        }
        if (c == 'f' && src_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            return Value(false);
        }
        if (c == 'n' && src_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            return Value(nullptr);
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            return parse_number();
        }
        throw std::runtime_error(std::string("Unexpected character in JSON: ") + c);
    }
};

inline Value parse(const std::string& src) {
    Parser p(src);
    return p.parse_value();
}

}  // namespace gemma::json
