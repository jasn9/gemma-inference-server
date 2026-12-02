#pragma once

// Native Safetensors (.safetensors) binary weight loader in pure C++20.
// Format:
//   [0..8)          uint64 little-endian header byte length `N`
//   [8..8+N)        UTF-8 JSON header mapping tensor name -> {dtype, shape, data_offsets}
//   [8+N..EOF)      Contiguous raw tensor bytes (supports F32, BF16, F16)

#include "json.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace gemma {

struct TensorInfo {
    std::string dtype;
    std::vector<size_t> shape;
    size_t offset_begin = 0;
    size_t offset_end = 0;
};

class SafeTensorsFile {
    std::vector<uint8_t> raw_data_;
    size_t data_base_ = 0;
    std::unordered_map<std::string, TensorInfo> tensors_;

    static float bf16_to_f32(uint16_t bits) {
        uint32_t u = static_cast<uint32_t>(bits) << 16;
        float out = 0.0f;
        std::memcpy(&out, &u, sizeof(float));
        return out;
    }

    static float f16_to_f32(uint16_t h) {
        uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
        uint32_t exp = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x03FFu;
        uint32_t f = 0;
        if (exp == 0) {
            if (mant == 0) {
                f = sign;
            } else {
                exp = 1;
                while ((mant & 0x0400u) == 0) {
                    mant <<= 1;
                    --exp;
                }
                mant &= 0x03FFu;
                f = sign | ((exp + 112) << 23) | (mant << 13);
            }
        } else if (exp == 31) {
            f = sign | 0x7F800000u | (mant << 13);
        } else {
            f = sign | ((exp + 112) << 23) | (mant << 13);
        }
        float out = 0.0f;
        std::memcpy(&out, &f, sizeof(float));
        return out;
    }

public:
    explicit SafeTensorsFile(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            throw std::runtime_error("Failed to open safetensors file: " + path);
        }
        std::streamsize total_size = ifs.tellg();
        if (total_size < 8) {
            throw std::runtime_error("Safetensors file too small: " + path);
        }
        ifs.seekg(0, std::ios::beg);
        raw_data_.resize(static_cast<size_t>(total_size));
        if (!ifs.read(reinterpret_cast<char*>(raw_data_.data()), total_size)) {
            throw std::runtime_error("Failed to read safetensors file: " + path);
        }

        uint64_t header_len = 0;
        std::memcpy(&header_len, raw_data_.data(), sizeof(uint64_t));
        if (8 + header_len > raw_data_.size()) {
            throw std::runtime_error("Corrupt safetensors header length");
        }
        data_base_ = static_cast<size_t>(8 + header_len);

        std::string header_str(reinterpret_cast<const char*>(raw_data_.data() + 8),
                               static_cast<size_t>(header_len));
        auto header_json = json::parse(header_str);

        for (const auto& [name, entry] : header_json.as_object()) {
            if (name == "__metadata__") continue;
            TensorInfo info;
            info.dtype = entry.at("dtype").as_string();
            for (const auto& dim : entry.at("shape").as_array()) {
                info.shape.push_back(static_cast<size_t>(dim.as_int()));
            }
            const auto& offs = entry.at("data_offsets").as_array();
            info.offset_begin = static_cast<size_t>(offs[0].as_int());
            info.offset_end = static_cast<size_t>(offs[1].as_int());
            tensors_[name] = std::move(info);
        }
    }

    bool has_tensor(const std::string& name) const {
        return tensors_.find(name) != tensors_.end();
    }

    std::vector<float> load_f32(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            // Also support Hugging Face "model." prefix seamlessly
            it = tensors_.find("model." + name);
        }
        if (it == tensors_.end()) {
            throw std::runtime_error("Missing tensor in safetensors: " + name);
        }

        const TensorInfo& info = it->second;
        size_t start = data_base_ + info.offset_begin;
        size_t end = data_base_ + info.offset_end;
        if (end > raw_data_.size() || end < start) {
            throw std::runtime_error("Out-of-bounds tensor offsets for " + name);
        }

        size_t byte_len = end - start;
        const uint8_t* ptr = raw_data_.data() + start;

        if (info.dtype == "F32") {
            size_t count = byte_len / sizeof(float);
            std::vector<float> out(count);
            std::memcpy(out.data(), ptr, byte_len);
            return out;
        }
        if (info.dtype == "BF16") {
            size_t count = byte_len / 2;
            std::vector<float> out(count);
            for (size_t i = 0; i < count; ++i) {
                uint16_t bits = 0;
                std::memcpy(&bits, ptr + i * 2, 2);
                out[i] = bf16_to_f32(bits);
            }
            return out;
        }
        if (info.dtype == "F16") {
            size_t count = byte_len / 2;
            std::vector<float> out(count);
            for (size_t i = 0; i < count; ++i) {
                uint16_t bits = 0;
                std::memcpy(&bits, ptr + i * 2, 2);
                out[i] = f16_to_f32(bits);
            }
            return out;
        }
        throw std::runtime_error("Unsupported safetensors dtype '" + info.dtype + "' for " + name);
    }
};

}  // namespace gemma
