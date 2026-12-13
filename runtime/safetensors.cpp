#include "safetensors.hpp"
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <algorithm>
#include <cstring>
#include "../memory/mmap.hpp"

namespace osmium {

static std::string json_escape(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
        else out.push_back(c);
    }
    return out;
}

bool save_safetensors(const std::string& path, const std::vector<ParamRef>& params) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;

    // Build JSON header.
    std::ostringstream json;
    json << "{";
    std::size_t offset = 0;
    for (std::size_t i = 0; i < params.size(); ++i) {
        const auto& p = params[i];
        std::size_t bytes = p.tensor.numel() * sizeof(float);
        json << "\"" << json_escape(p.name) << "\":{";
        json << "\"dtype\":\"F32\",\"shape\":[";
        for (std::size_t d = 0; d < p.tensor.ndim(); ++d) {
            if (d) json << ",";
            json << p.tensor.shape()[d];
        }
        json << "],\"data_offsets\":[" << offset << "," << (offset + bytes) << "]}";
        if (i + 1 < params.size()) json << ",";
        offset += bytes;
    }
    json << "}";
    std::string header = json.str();
    // Pad to 8-byte alignment for neatness.
    while (header.size() % 8 != 0) header.push_back(' ');
    std::uint64_t header_len = static_cast<std::uint64_t>(header.size());
    f.write(reinterpret_cast<const char*>(&header_len), sizeof(header_len));
    f.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto& p : params) {
        f.write(reinterpret_cast<const char*>(p.tensor.data()), static_cast<std::streamsize>(p.tensor.numel() * sizeof(float)));
    }
    return static_cast<bool>(f);
}

// Very small JSON-ish parser for our own safetensors header subset.
static bool extract_string(const std::string& s, const std::string& key, std::size_t pos, std::string& out, std::size_t* endpos) {
    std::string needle = "\"" + key + "\":\"";
    auto p = s.find(needle, pos);
    if (p == std::string::npos) return false;
    p += needle.size();
    auto e = s.find('"', p);
    if (e == std::string::npos) return false;
    out = s.substr(p, e - p);
    if (endpos) *endpos = e + 1;
    return true;
}

static bool extract_array_u64(const std::string& s, const std::string& key, std::size_t pos, std::vector<std::uint64_t>& out, std::size_t* endpos) {
    std::string needle = "\"" + key + "\":[";
    auto p = s.find(needle, pos);
    if (p == std::string::npos) return false;
    p += needle.size();
    auto e = s.find(']', p);
    if (e == std::string::npos) return false;
    out.clear();
    std::string inner = s.substr(p, e - p);
    std::stringstream ss(inner);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        out.push_back(static_cast<std::uint64_t>(std::stoull(tok)));
    }
    if (endpos) *endpos = e + 1;
    return true;
}

bool load_safetensors(const std::string& path, std::vector<ParamRef>& params) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::uint64_t header_len = 0;
    f.read(reinterpret_cast<char*>(&header_len), sizeof(header_len));
    if (!f || header_len == 0 || header_len > (64ull<<20)) return false;
    std::string header(header_len, '\0');
    f.read(header.data(), static_cast<std::streamsize>(header_len));
    if (!f) return false;
    // data begins after 8 + header_len
    std::streampos data_start = static_cast<std::streampos>(8 + header_len);
    f.clear();
    f.seekg(0, std::ios::end);
    std::streamoff file_end = f.tellg();
    if (file_end < 0) return false;
    std::uint64_t file_size = static_cast<std::uint64_t>(file_end);
    std::uint64_t data_start_u64 = 8ull + header_len;
    if (data_start_u64 > file_size) return false;
    std::uint64_t data_size = file_size - data_start_u64;

    for (auto& p : params) {
        // Find tensor entry by name.
        std::string needle = "\"" + p.name + "\":{";
        auto pos = header.find(needle);
        if (pos == std::string::npos) continue; // leave unchanged
        auto obj_end = header.find("}", pos);
        if (obj_end == std::string::npos) return false;
        std::string obj = header.substr(pos, obj_end - pos + 1);

        std::string dtype;
        if (!extract_string(obj, "dtype", 0, dtype, nullptr)) return false;
        if (dtype != "F32") throw std::runtime_error("safetensors loader: unsupported dtype " + dtype + " for " + p.name);
        std::vector<std::uint64_t> shape_u64;
        if (!extract_array_u64(obj, "shape", 0, shape_u64, nullptr)) return false;
        std::vector<std::uint64_t> offsets;
        if (!extract_array_u64(obj, "data_offsets", 0, offsets, nullptr) || offsets.size() != 2) return false;
        if (offsets[1] < offsets[0]) throw std::runtime_error("safetensors loader: invalid data_offsets");
        if (offsets[1] < offsets[0]) throw std::runtime_error("safetensors mmap loader: invalid data_offsets for " + p.name);
        if (offsets[1] < offsets[0]) throw std::runtime_error("safetensors loader: invalid data_offsets for " + p.name);

        Shape shape;
        shape.reserve(shape_u64.size());
        for (auto v : shape_u64) shape.push_back(static_cast<std::size_t>(v));
        std::size_t expected_numel = numel(shape);
        if (shape != p.tensor.shape() || expected_numel != p.tensor.numel()) {
            throw std::runtime_error("safetensors loader: shape mismatch for " + p.name);
        }
        std::size_t bytes = expected_numel * sizeof(float);
        if (offsets[1] - offsets[0] != bytes) throw std::runtime_error("safetensors loader: byte size mismatch for " + p.name);
        if (offsets[1] > data_size) throw std::runtime_error("safetensors loader: data offset out of bounds for " + p.name);

        f.clear();
        f.seekg(data_start + static_cast<std::streamoff>(offsets[0]));
        f.read(reinterpret_cast<char*>(p.tensor.data()), static_cast<std::streamsize>(bytes));
        if (!f) return false;
    }
    return true;
}


bool load_safetensors_mmap(const std::string& path, std::vector<ParamRef>& params) {
    MMapFile mf;
    if (!mf.open_read(path)) return false;
    if (mf.size() < 8) return false;
    std::uint64_t header_len = 0;
    std::memcpy(&header_len, mf.data(), sizeof(header_len));
    if (8 + header_len > mf.size() || header_len > (64ull<<20)) return false;
    std::string header(reinterpret_cast<const char*>(mf.data() + 8), static_cast<std::size_t>(header_len));
    const unsigned char* data_base = mf.data() + 8 + header_len;
    std::size_t data_size = mf.size() - (8 + static_cast<std::size_t>(header_len));

    for (auto& p : params) {
        std::string needle = "\"" + p.name + "\":{";
        auto pos = header.find(needle);
        if (pos == std::string::npos) continue;
        auto obj_end = header.find("}", pos);
        if (obj_end == std::string::npos) return false;
        std::string obj = header.substr(pos, obj_end - pos + 1);

        std::string dtype;
        if (!extract_string(obj, "dtype", 0, dtype, nullptr)) return false;
        if (dtype != "F32") throw std::runtime_error("safetensors mmap loader: unsupported dtype " + dtype);
        std::vector<std::uint64_t> shape_u64;
        if (!extract_array_u64(obj, "shape", 0, shape_u64, nullptr)) return false;
        std::vector<std::uint64_t> offsets;
        if (!extract_array_u64(obj, "data_offsets", 0, offsets, nullptr) || offsets.size() != 2) return false;

        Shape shape;
        shape.reserve(shape_u64.size());
        for (auto v : shape_u64) shape.push_back(static_cast<std::size_t>(v));
        std::size_t expected_numel = numel(shape);
        if (shape != p.tensor.shape() || expected_numel != p.tensor.numel()) {
            throw std::runtime_error("safetensors mmap loader: shape mismatch for " + p.name);
        }
        std::size_t bytes = expected_numel * sizeof(float);
        if (offsets[1] - offsets[0] != bytes) throw std::runtime_error("safetensors mmap loader: byte size mismatch");
        if (offsets[1] > data_size) throw std::runtime_error("safetensors mmap loader: offset out of range");
        std::memcpy(p.tensor.data(), data_base + offsets[0], bytes);
    }
    return true;
}

} // namespace osmium
