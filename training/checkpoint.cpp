#include "checkpoint.hpp"

#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace osmium {

static void write_u32(std::ofstream& f, std::uint32_t v) { f.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
static void write_u64(std::ofstream& f, std::uint64_t v) { f.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
static void write_f32(std::ofstream& f, float v) { f.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
static std::uint32_t read_u32(std::ifstream& f) { std::uint32_t v=0; f.read(reinterpret_cast<char*>(&v), sizeof(v)); return v; }
static std::uint64_t read_u64(std::ifstream& f) { std::uint64_t v=0; f.read(reinterpret_cast<char*>(&v), sizeof(v)); return v; }
static float read_f32(std::ifstream& f) { float v=0; f.read(reinterpret_cast<char*>(&v), sizeof(v)); return v; }

bool save_checkpoint(const std::string& path,
                     const std::vector<ParamRef>& params,
                     const CheckpointMeta& meta) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    const char magic[8] = {'O','S','M','C','H','K','1','\0'};
    f.write(magic, 8);
    write_u32(f, meta.version);
    write_u64(f, static_cast<std::uint64_t>(meta.step));
    write_f32(f, meta.loss);
    write_u32(f, static_cast<std::uint32_t>(params.size()));
    for (const auto& p : params) {
        write_u32(f, static_cast<std::uint32_t>(p.name.size()));
        f.write(p.name.data(), p.name.size());
        write_u32(f, static_cast<std::uint32_t>(p.tensor.ndim()));
        for (std::size_t i = 0; i < p.tensor.ndim(); ++i) write_u64(f, static_cast<std::uint64_t>(p.tensor.shape()[i]));
        write_u64(f, static_cast<std::uint64_t>(p.tensor.numel()));
        f.write(reinterpret_cast<const char*>(p.tensor.data()), p.tensor.numel() * sizeof(float));
    }
    return static_cast<bool>(f);
}

bool load_checkpoint(const std::string& path,
                     std::vector<ParamRef>& params,
                     CheckpointMeta* meta_out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[8] = {};
    f.read(magic, 8);
    if (std::string(magic, 7) != "OSMCHK1") return false;
    CheckpointMeta meta;
    meta.version = read_u32(f);
    meta.step = static_cast<std::size_t>(read_u64(f));
    meta.loss = read_f32(f);
    std::uint32_t n = read_u32(f);
    // Read all tensors from file into a map-like lookup.
    struct Entry { std::string name; Shape shape; std::vector<float> data; };
    std::vector<Entry> entries;
    entries.reserve(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        std::uint32_t name_len = read_u32(f);
        std::string name(name_len, '\0');
        f.read(name.data(), name_len);
        std::uint32_t ndim = read_u32(f);
        Shape shape(ndim);
        for (std::uint32_t d = 0; d < ndim; ++d) shape[d] = static_cast<std::size_t>(read_u64(f));
        std::uint64_t numel = read_u64(f);
        std::vector<float> data(static_cast<std::size_t>(numel));
        f.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(float));
        entries.push_back({std::move(name), std::move(shape), std::move(data)});
    }
    if (!f) return false;
    // Apply to matching params.
    for (auto& p : params) {
        for (const auto& e : entries) {
            if (e.name == p.name) {
                if (p.tensor.shape() != e.shape || p.tensor.numel() != e.data.size()) {
                    throw std::runtime_error("load_checkpoint: shape mismatch for param " + p.name);
                }
                std::copy(e.data.begin(), e.data.end(), p.tensor.data());
            }
        }
    }
    if (meta_out) *meta_out = meta;
    return true;
}

} // namespace osmium
