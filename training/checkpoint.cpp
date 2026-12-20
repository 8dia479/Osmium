#include "checkpoint.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>

namespace osmium {
namespace {

void write_u32(std::ofstream& f, std::uint32_t v) { f.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
void write_u64(std::ofstream& f, std::uint64_t v) { f.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
void write_f32(std::ofstream& f, float v) { f.write(reinterpret_cast<const char*>(&v), sizeof(v)); }

bool read_u32(std::ifstream& f, std::uint32_t& v) { return static_cast<bool>(f.read(reinterpret_cast<char*>(&v), sizeof(v))); }
bool read_u64(std::ifstream& f, std::uint64_t& v) { return static_cast<bool>(f.read(reinterpret_cast<char*>(&v), sizeof(v))); }
bool read_f32(std::ifstream& f, float& v) { return static_cast<bool>(f.read(reinterpret_cast<char*>(&v), sizeof(v))); }

struct Entry { std::string name; Shape shape; std::vector<float> data; };

void write_bytes(std::ofstream& f, const std::vector<uint8_t>& b) {
    write_u64(f, static_cast<uint64_t>(b.size()));
    if (!b.empty()) f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
}
void write_string(std::ofstream& f, const std::string& s) {
    write_u64(f, static_cast<uint64_t>(s.size()));
    if (!s.empty()) f.write(s.data(), static_cast<std::streamsize>(s.size()));
}
uint64_t checksum_prefix(const std::string& path, uint64_t bytes) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("checkpoint checksum: cannot open temp file");
    uint64_t h = 1469598103934665603ull;
    char block[65536];
    while (bytes) {
        std::size_t n = static_cast<std::size_t>(std::min<uint64_t>(sizeof(block), bytes));
        if (!f.read(block, static_cast<std::streamsize>(n))) throw std::runtime_error("checkpoint checksum: short read");
        for (std::size_t i=0;i<n;++i) { h ^= static_cast<uint8_t>(block[i]); h *= 1099511628211ull; }
        bytes -= n;
    }
    return h;
}
bool verify_v3_checksum(const std::string& path, uint64_t& payload_size) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    std::streamoff end = f.tellg();
    if (end < 8) return false;
    payload_size = static_cast<uint64_t>(end - 8);
    f.seekg(static_cast<std::streamoff>(payload_size));
    uint64_t stored=0;
    if (!read_u64(f, stored)) return false;
    try { return checksum_prefix(path, payload_size) == stored; }
    catch (...) { return false; }
}
bool durable_sync(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    bool ok = (::fsync(fd) == 0);
    ::close(fd);
    return ok;
}
void sync_parent_dir(const std::string& path) {
    std::size_t slash = path.find_last_of('/');
    std::string dir = slash == std::string::npos ? "." : (slash == 0 ? "/" : path.substr(0, slash));
    int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
    if (fd >= 0) { (void)::fsync(fd); ::close(fd); }
}

} // namespace

static bool save_checkpoint_impl(const std::string& path,
                                 const std::vector<ParamRef>& params,
                                 const CheckpointMeta& meta,
                                 const std::vector<uint8_t>* optimizer_state,
                                 const TrainingResumeState* resume_state) {
    if ((meta.version < 1 || meta.version > 3) || !std::isfinite(meta.loss) ||
        params.size() > std::numeric_limits<std::uint32_t>::max() ||
        ((meta.version >= 2) != (optimizer_state != nullptr)) ||
        ((meta.version == 3) != (resume_state != nullptr))) return false;
    std::string tmp_pattern = path + ".tmp.XXXXXX";
    std::vector<char> tmp_name(tmp_pattern.begin(),tmp_pattern.end());
    tmp_name.push_back('\0');
    int tmp_fd = ::mkstemp(tmp_name.data());
    if (tmp_fd < 0) return false;
    ::close(tmp_fd);
    const std::string tmp_path(tmp_name.data());
    std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
    if (!f) { std::remove(tmp_path.c_str()); return false; }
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
    if (optimizer_state) {
        write_u64(f, static_cast<std::uint64_t>(optimizer_state->size()));
        if (!optimizer_state->empty())
            f.write(reinterpret_cast<const char*>(optimizer_state->data()), static_cast<std::streamsize>(optimizer_state->size()));
    }
    if (resume_state) {
        if (!std::isfinite(resume_state->scaler_scale) || resume_state->scaler_scale <= 0.0f ||
            resume_state->global_step != meta.step ||
            (resume_state->gradient_accumulation_progress > 0 && resume_state->accumulated_gradients.size() != params.size()) ||
            (resume_state->gradient_accumulation_progress == 0 && !resume_state->accumulated_gradients.empty())) {
            f.close(); std::remove(tmp_path.c_str()); return false;
        }
        write_u64(f, resume_state->global_step);
        write_u64(f, resume_state->epoch);
        write_u64(f, resume_state->data_cursor);
        write_string(f, resume_state->data_ordering);
        write_string(f, resume_state->dataset_identity);
        write_string(f, resume_state->training_config);
        write_bytes(f, resume_state->cpu_rng_state);
        write_bytes(f, resume_state->gpu_rng_state);
        write_u64(f, resume_state->gradient_accumulation_progress);
        write_u32(f, static_cast<uint32_t>(resume_state->accumulated_gradients.size()));
        for (std::size_t i=0;i<resume_state->accumulated_gradients.size();++i) {
            if (!params[i].tensor.defined() || resume_state->accumulated_gradients[i].size() != params[i].tensor.numel()) {
                f.close(); std::remove(tmp_path.c_str()); return false;
            }
            write_u64(f, resume_state->accumulated_gradients[i].size());
            for (float g : resume_state->accumulated_gradients[i]) {
                if (!std::isfinite(g)) { f.close(); std::remove(tmp_path.c_str()); return false; }
                write_f32(f, g);
            }
        }
        f.put(resume_state->scaler_enabled ? 1 : 0);
        write_f32(f, resume_state->scaler_scale);
        write_u64(f, resume_state->scaler_growth_tracker);
        write_string(f, resume_state->scheduler_type);
        write_bytes(f, resume_state->scheduler_state);
    }
    f.flush();
    if (!f) { f.close(); std::remove(tmp_path.c_str()); return false; }
    f.close();
    if (meta.version == 3) {
        try {
            std::ifstream in(tmp_path, std::ios::binary | std::ios::ate);
            if (!in) { std::remove(tmp_path.c_str()); return false; }
            uint64_t payload_len = static_cast<uint64_t>(in.tellg());
            in.close();
            uint64_t checksum = checksum_prefix(tmp_path, payload_len);
            std::ofstream append(tmp_path, std::ios::binary | std::ios::app);
            write_u64(append, checksum);
            append.flush();
            if (!append) { append.close(); std::remove(tmp_path.c_str()); return false; }
            append.close();
        } catch (...) { std::remove(tmp_path.c_str()); return false; }
    }
    if (!durable_sync(tmp_path)) { std::remove(tmp_path.c_str()); return false; }
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        return false;
    }
    sync_parent_dir(path);
    return true;
}

bool save_checkpoint(const std::string& path,
                     const std::vector<ParamRef>& params,
                     const CheckpointMeta& meta) {
    return save_checkpoint_impl(path, params, meta, nullptr, nullptr);
}

bool save_training_checkpoint(const std::string& path,
                              const std::vector<ParamRef>& params,
                              const Optimizer& optimizer,
                              CheckpointMeta meta) {
    meta.version = 2;
    meta.format = "osmium-checkpoint-v2";
    std::vector<uint8_t> state = optimizer.save_state();
    if (state.empty()) return false;
    return save_checkpoint_impl(path, params, meta, &state, nullptr);
}

static bool load_checkpoint_impl(const std::string& path,
                                 std::vector<ParamRef>& params,
                                 CheckpointMeta* meta_out,
                                 std::vector<uint8_t>* optimizer_state_out,
                                 TrainingResumeState* resume_out,
                                 const TrainingResumeRequirements* requirements) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    std::streamoff end_pos = f.tellg();
    if (end_pos < 28) return false;
    std::uint64_t file_size = static_cast<std::uint64_t>(end_pos);
    f.seekg(0, std::ios::beg);

    char magic[8] = {};
    if (!f.read(magic, 8) || std::string(magic, 7) != "OSMCHK1") return false;
    CheckpointMeta meta;
    std::uint64_t step = 0;
    std::uint32_t n = 0;
    if (!read_u32(f, meta.version) || !read_u64(f, step) || !read_f32(f, meta.loss) || !read_u32(f, n)) return false;
    if ((meta.version < 1 || meta.version > 3) || step > std::numeric_limits<std::size_t>::max() || !std::isfinite(meta.loss)) return false;
    if (meta.version == 3) {
        uint64_t payload_len=0;
        if (!verify_v3_checksum(path, payload_len) || payload_len < 28 || payload_len > file_size) return false;
        file_size = payload_len;
        f.clear(); f.seekg(28, std::ios::beg);
    }
    meta.step = static_cast<std::size_t>(step);
    meta.format = meta.version == 3 ? "osmium-checkpoint-v3" : (meta.version == 2 ? "osmium-checkpoint-v2" : "osmium-checkpoint-v1");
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
    // Version 2 appends a length-delimited optimizer state. Version 1 has no trailing section.
    std::vector<uint8_t> optimizer_state;
    if (meta.version >= 2) {
        uint64_t state_size = 0;
        if (!read_u64(f, state_size)) return false;
        std::streampos pos = f.tellg();
        if (pos < 0 || static_cast<uint64_t>(pos) > file_size || state_size > file_size - static_cast<uint64_t>(pos)) return false;
        if (optimizer_state_out) {
            optimizer_state.resize(static_cast<std::size_t>(state_size));
            if (state_size && !f.read(reinterpret_cast<char*>(optimizer_state.data()), static_cast<std::streamsize>(state_size))) return false;
        } else {
            f.seekg(static_cast<std::streamoff>(state_size), std::ios::cur);
            if (!f) return false;
        }
    } else if (optimizer_state_out) {
        return false;
    }
    TrainingResumeState resume;
    if (meta.version == 3) {
        uint64_t gs=0, epoch=0, cursor=0, accum=0;
        if (!read_u64(f,gs) || !read_u64(f,epoch) || !read_u64(f,cursor) ||
            gs > std::numeric_limits<std::size_t>::max() || epoch > std::numeric_limits<std::size_t>::max() ||
            accum > std::numeric_limits<std::size_t>::max()) return false;
        resume.global_step=static_cast<std::size_t>(gs); resume.epoch=static_cast<std::size_t>(epoch); resume.data_cursor=cursor;
        auto read_string_checked = [&](std::string& out) -> bool {
            uint64_t n=0; if (!read_u64(f,n)) return false;
            std::streampos p=f.tellg(); if (p<0 || static_cast<uint64_t>(p)>file_size || n>file_size-static_cast<uint64_t>(p) || n>(1ull<<30)) return false;
            out.resize(static_cast<std::size_t>(n)); return n==0 || static_cast<bool>(f.read(out.data(),static_cast<std::streamsize>(n)));
        };
        auto read_blob_checked = [&](std::vector<uint8_t>& out) -> bool {
            uint64_t n=0; if (!read_u64(f,n)) return false;
            std::streampos p=f.tellg(); if (p<0 || static_cast<uint64_t>(p)>file_size || n>file_size-static_cast<uint64_t>(p) || n>(1ull<<32)) return false;
            out.resize(static_cast<std::size_t>(n)); return n==0 || static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()),static_cast<std::streamsize>(n)));
        };
        if (!read_string_checked(resume.data_ordering) || !read_string_checked(resume.dataset_identity) ||
            !read_string_checked(resume.training_config) || !read_blob_checked(resume.cpu_rng_state) || !read_blob_checked(resume.gpu_rng_state) ||
            !read_u64(f, accum) || accum > std::numeric_limits<std::size_t>::max()) return false;
        resume.gradient_accumulation_progress=static_cast<std::size_t>(accum);
        uint32_t ng=0; if (!read_u32(f,ng) || (ng != 0 && ng != params.size())) return false;
        resume.accumulated_gradients.resize(ng);
        for (uint32_t i=0;i<ng;++i) {
            uint64_t n=0; if (!read_u64(f,n) || !params[i].tensor.defined() || n != params[i].tensor.numel()) return false;
            std::streampos p=f.tellg(); if (p<0 || static_cast<uint64_t>(p)>file_size || n>(file_size-static_cast<uint64_t>(p))/sizeof(float)) return false;
            resume.accumulated_gradients[i].resize(static_cast<std::size_t>(n));
            for (float& g : resume.accumulated_gradients[i]) if (!read_f32(f,g) || !std::isfinite(g)) return false;
        }
        int enabled=f.get(); if (enabled==EOF || (enabled!=0 && enabled!=1) || !read_f32(f,resume.scaler_scale) || !read_u64(f,resume.scaler_growth_tracker) ||
            resume.scaler_scale<=0.0f || !std::isfinite(resume.scaler_scale)) return false;
        resume.scaler_enabled=enabled!=0;
        if (!read_string_checked(resume.scheduler_type) || !read_blob_checked(resume.scheduler_state)) return false;
        if (resume.global_step != meta.step || (resume.gradient_accumulation_progress>0 && resume.accumulated_gradients.size()!=params.size()) ||
            (resume.gradient_accumulation_progress==0 && !resume.accumulated_gradients.empty())) return false;
    } else if (resume_out) {
        return false;
    }
    // Version 3 reserves the final eight bytes for its checksum, so the parser
    // must end exactly at the payload boundary; legacy versions must reach EOF.
    std::streampos parsed_end = f.tellg();
    if (parsed_end < 0 || static_cast<uint64_t>(parsed_end) != file_size) return false;
    if (meta.version != 3 && f.peek() != std::char_traits<char>::eof()) return false;

    if (requirements && (meta.version != 3 ||
        resume.dataset_identity != requirements->dataset_identity ||
        resume.data_ordering != requirements->data_ordering ||
        resume.training_config != requirements->training_config)) return false;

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
    if (optimizer_state_out) *optimizer_state_out = std::move(optimizer_state);
    if (resume_out) *resume_out = std::move(resume);
    return true;
}

bool load_checkpoint(const std::string& path,
                     std::vector<ParamRef>& params,
                     CheckpointMeta* meta_out) {
    return load_checkpoint_impl(path, params, meta_out, nullptr, nullptr, nullptr);
}

bool load_training_checkpoint(const std::string& path,
                              std::vector<ParamRef>& params,
                              Optimizer& optimizer,
                              CheckpointMeta* meta_out) {
    std::vector<uint8_t> optimizer_state;
    CheckpointMeta meta;
    // Keep a rollback copy for the rare case that optimizer state validation fails.
    std::vector<std::vector<float>> old_values;
    old_values.reserve(params.size());
    for (const auto& p : params) {
        old_values.emplace_back();
        if (p.tensor.defined()) old_values.back().assign(p.tensor.data(), p.tensor.data() + p.tensor.numel());
    }
    if (!load_checkpoint_impl(path, params, &meta, &optimizer_state, nullptr, nullptr)) return false;
    if (!optimizer.load_state(optimizer_state)) {
        for (std::size_t i=0;i<params.size();++i)
            if (params[i].tensor.defined() && !old_values[i].empty())
                std::copy(old_values[i].begin(), old_values[i].end(), params[i].tensor.data());
        return false;
    }
    if (meta_out) *meta_out = meta;
    return true;
}

bool save_training_checkpoint_v3(const std::string& path,
                                 const std::vector<ParamRef>& params,
                                 const Optimizer& optimizer,
                                 const LRScheduler* scheduler,
                                 const TrainingResumeState& resume_in,
                                 float loss) {
    if (!std::isfinite(loss)) return false;
    TrainingResumeState resume = resume_in;
    if (scheduler) {
        resume.scheduler_type = scheduler->name();
        resume.scheduler_state = scheduler->save_state();
    } else if (resume.scheduler_type != "none" || !resume.scheduler_state.empty()) {
        return false;
    }
    CheckpointMeta meta;
    meta.version = 3;
    meta.format = "osmium-checkpoint-v3";
    meta.step = resume.global_step;
    meta.loss = loss;
    std::vector<uint8_t> optimizer_state = optimizer.save_state();
    if (optimizer_state.empty()) return false;
    return save_checkpoint_impl(path, params, meta, &optimizer_state, &resume);
}

bool load_training_checkpoint_v3(const std::string& path,
                                 std::vector<ParamRef>& params,
                                 Optimizer& optimizer,
                                 LRScheduler* scheduler,
                                 TrainingResumeState& resume_out,
                                 CheckpointMeta* meta_out,
                                 const TrainingResumeRequirements* requirements) {
    std::vector<uint8_t> optimizer_state;
    TrainingResumeState resume;
    CheckpointMeta meta;
    std::vector<std::vector<float>> old_values;
    old_values.reserve(params.size());
    for (const auto& p : params) {
        old_values.emplace_back();
        if (p.tensor.defined()) old_values.back().assign(p.tensor.data(), p.tensor.data() + p.tensor.numel());
    }
    const std::vector<uint8_t> old_optimizer = optimizer.save_state();
    const std::vector<uint8_t> old_scheduler = scheduler ? scheduler->save_state() : std::vector<uint8_t>{};
    if (!load_checkpoint_impl(path, params, &meta, &optimizer_state, &resume, requirements)) return false;
    if (meta.version != 3) {
        for (std::size_t i=0;i<params.size();++i) if (params[i].tensor.defined() && !old_values[i].empty())
            std::copy(old_values[i].begin(), old_values[i].end(), params[i].tensor.data());
        return false;
    }
    bool scheduler_ok = false;
    if (resume.scheduler_type == "none") scheduler_ok = (scheduler == nullptr && resume.scheduler_state.empty());
    else scheduler_ok = scheduler && scheduler->name() == resume.scheduler_type && scheduler->load_state(resume.scheduler_state);
    if (!scheduler_ok || !optimizer.load_state(optimizer_state)) {
        for (std::size_t i=0;i<params.size();++i) if (params[i].tensor.defined() && !old_values[i].empty())
            std::copy(old_values[i].begin(), old_values[i].end(), params[i].tensor.data());
        if (!old_optimizer.empty()) (void)optimizer.load_state(old_optimizer);
        if (scheduler && !old_scheduler.empty()) (void)scheduler->load_state(old_scheduler);
        return false;
    }
    // Restore or clear partial gradients only after every serialized component validated.
    for (std::size_t i=0;i<params.size();++i) {
        auto& impl = params[i].tensor.impl();
        if (resume.gradient_accumulation_progress == 0) {
            if (impl.grad) std::fill(impl.grad->data(), impl.grad->data()+impl.grad->numel(), 0.0f);
        } else {
            if (!impl.grad || impl.grad->shape != impl.shape)
                impl.grad = std::make_shared<TensorImpl>(impl.shape, DType::F32, impl.device, false);
            std::copy(resume.accumulated_gradients[i].begin(), resume.accumulated_gradients[i].end(), impl.grad->data());
        }
    }
    resume_out = std::move(resume);
    if (meta_out) *meta_out = meta;
    return true;
}

} // namespace osmium
