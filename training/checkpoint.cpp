#include "checkpoint.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>

namespace osmium {
namespace {

void write_u32(std::ofstream& f, std::uint32_t v) { f.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
void write_u64(std::ofstream& f, std::uint64_t v) { f.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
void write_f32(std::ofstream& f, float v) { f.write(reinterpret_cast<const char*>(&v), sizeof(v)); }

bool read_u32(std::ifstream& f, std::uint32_t& v) { return static_cast<bool>(f.read(reinterpret_cast<char*>(&v), sizeof(v))); }
bool read_u64(std::ifstream& f, std::uint64_t& v) { return static_cast<bool>(f.read(reinterpret_cast<char*>(&v), sizeof(v))); }
bool read_f32(std::ifstream& f, float& v) { return static_cast<bool>(f.read(reinterpret_cast<char*>(&v), sizeof(v))); }

struct Entry { std::string name; Shape shape; std::vector<float> data; };

} // namespace

bool save_checkpoint(const std::string& path,
                     const std::vector<ParamRef>& params,
                     const CheckpointMeta& meta) {
    if (meta.version != 1 || !std::isfinite(meta.loss) || params.size() > std::numeric_limits<std::uint32_t>::max()) return false;
    const std::string tmp_path = path + ".tmp";
    std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    const char magic[8] = {'O','S','M','C','H','K','1','\0'};
    f.write(magic, 8);
    write_u32(f, meta.version);
    write_u64(f, static_cast<std::uint64_t>(meta.step));
    write_f32(f, meta.loss);
    write_u32(f, static_cast<std::uint32_t>(params.size()));
    for (const auto& p : params) {
        if (!p.tensor.defined() || p.name.size() > std::numeric_limits<std::uint32_t>::max() ||
            p.tensor.ndim() > std::numeric_limits<std::uint32_t>::max()) {
            f.close(); std::remove(tmp_path.c_str()); return false;
        }
        write_u32(f, static_cast<std::uint32_t>(p.name.size()));
        f.write(p.name.data(), static_cast<std::streamsize>(p.name.size()));
        write_u32(f, static_cast<std::uint32_t>(p.tensor.ndim()));
        for (std::size_t d : p.tensor.shape()) write_u64(f, static_cast<std::uint64_t>(d));
        write_u64(f, static_cast<std::uint64_t>(p.tensor.numel()));
        f.write(reinterpret_cast<const char*>(p.tensor.data()), static_cast<std::streamsize>(p.tensor.numel() * sizeof(float)));
        if (!f) { f.close(); std::remove(tmp_path.c_str()); return false; }
    }
    f.flush();
    if (!f) { f.close(); std::remove(tmp_path.c_str()); return false; }
    f.close();
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        return false;
    }
    return true;
}

bool load_checkpoint(const std::string& path,
                     std::vector<ParamRef>& params,
                     CheckpointMeta* meta_out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    std::streamoff end_pos = f.tellg();
    if (end_pos < 28) return false;
    const std::uint64_t file_size = static_cast<std::uint64_t>(end_pos);
    f.seekg(0, std::ios::beg);

    char magic[8] = {};
    if (!f.read(magic, 8) || std::string(magic, 7) != "OSMCHK1") return false;
    CheckpointMeta meta;
    std::uint64_t step = 0;
    std::uint32_t n = 0;
    if (!read_u32(f, meta.version) || !read_u64(f, step) || !read_f32(f, meta.loss) || !read_u32(f, n)) return false;
    if (meta.version != 1 || step > std::numeric_limits<std::size_t>::max() || !std::isfinite(meta.loss)) return false;
    meta.step = static_cast<std::size_t>(step);
    // Every entry needs at least name length, ndim, and numel fields.
    if (n > (file_size - 28) / 16) return false;

    std::vector<Entry> entries;
    entries.reserve(n);
    std::set<std::string> names;
    for (std::uint32_t i = 0; i < n; ++i) {
        std::uint32_t name_len = 0, ndim = 0;
        if (!read_u32(f, name_len) || name_len > (1u << 20)) return false;
        Entry e;
        e.name.resize(name_len);
        if (name_len && !f.read(e.name.data(), static_cast<std::streamsize>(name_len))) return false;
        if (!names.insert(e.name).second) return false;
        if (!read_u32(f, ndim) || ndim > 32) return false;
        e.shape.resize(ndim);
        for (std::uint32_t d = 0; d < ndim; ++d) {
            std::uint64_t extent = 0;
            if (!read_u64(f, extent) || extent > std::numeric_limits<std::size_t>::max()) return false;
            e.shape[d] = static_cast<std::size_t>(extent);
        }
        std::uint64_t count = 0;
        if (!read_u64(f, count) || count > std::numeric_limits<std::size_t>::max()) return false;
        std::size_t shape_count;
        try { shape_count = osmium::numel(e.shape); }
        catch (...) { return false; }
        if (shape_count != static_cast<std::size_t>(count)) return false;
        std::streampos pos = f.tellg();
        if (pos < 0 || static_cast<std::uint64_t>(pos) > file_size) return false;
        std::uint64_t remaining = file_size - static_cast<std::uint64_t>(pos);
        if (count > remaining / sizeof(float)) return false;
        e.data.resize(static_cast<std::size_t>(count));
        const std::size_t bytes = e.data.size() * sizeof(float);
        if (bytes && !f.read(reinterpret_cast<char*>(e.data.data()), static_cast<std::streamsize>(bytes))) return false;
        entries.push_back(std::move(e));
    }
    // Reject trailing/truncated data, rather than silently accepting a damaged file.
    if (f.peek() != std::char_traits<char>::eof()) return false;

    // Validate all target shapes before mutating any parameter (transactional load).
    for (const auto& p : params) {
        if (!p.tensor.defined()) continue;
        for (const auto& e : entries) {
            if (e.name == p.name && p.tensor.shape() != e.shape)
                throw std::runtime_error("load_checkpoint: shape mismatch for param " + p.name);
        }
    }
    for (auto& p : params) {
        if (!p.tensor.defined()) continue;
        for (const auto& e : entries) {
            if (e.name == p.name && !e.data.empty()) {
                std::copy(e.data.begin(), e.data.end(), p.tensor.data());
                break;
            }
        }
    }
    if (meta_out) *meta_out = meta;
    return true;
}

} // namespace osmium
