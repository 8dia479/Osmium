#include "gguf.hpp"
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <algorithm>

namespace osmium {

static constexpr uint32_t GGUF_MAGIC = 0x46554747u; // "GGUF" LE
static constexpr uint32_t GGUF_VERSION_SUPPORTED = 3;
static constexpr uint64_t GGUF_DEFAULT_ALIGNMENT = 32;

// GGUF metadata value type IDs (spec)
enum GgufValueType : uint32_t {
    GGUF_VALUE_UINT8 = 0,
    GGUF_VALUE_INT8 = 1,
    GGUF_VALUE_UINT16 = 2,
    GGUF_VALUE_INT16 = 3,
    GGUF_VALUE_UINT32 = 4,
    GGUF_VALUE_INT32 = 5,
    GGUF_VALUE_FLOAT32 = 6,
    GGUF_VALUE_BOOL = 7,
    GGUF_VALUE_STRING = 8,
    GGUF_VALUE_ARRAY = 9,
    GGUF_VALUE_UINT64 = 10,
    GGUF_VALUE_INT64 = 11,
    GGUF_VALUE_FLOAT64 = 12,
};

const char* gguf_type_name(uint32_t type) {
    switch (type) {
        case 0: return "F32";
        case 1: return "F16";
        case 2: return "Q4_0";
        case 3: return "Q4_1";
        case 6: return "Q5_0";
        case 7: return "Q5_1";
        case 8: return "Q8_0";
        case 9: return "Q8_1";
        default: return "UNKNOWN";
    }
}

static bool write_bytes(std::ofstream& out, const void* data, std::size_t n) {
    out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n));
    return static_cast<bool>(out);
}
static bool read_bytes(std::ifstream& in, void* data, std::size_t n) {
    in.read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(n));
    return static_cast<bool>(in) && in.gcount() == static_cast<std::streamsize>(n);
}

template <typename T>
static bool write_pod(std::ofstream& out, const T& v) { return write_bytes(out, &v, sizeof(T)); }
template <typename T>
static bool read_pod(std::ifstream& in, T& v) { return read_bytes(in, &v, sizeof(T)); }

static bool write_string(std::ofstream& out, const std::string& s) {
    uint64_t len = s.size();
    if (!write_pod(out, len)) return false;
    if (len == 0) return true;
    return write_bytes(out, s.data(), s.size());
}

static bool read_string(std::ifstream& in, std::string& s, std::size_t max_len = 16 * 1024 * 1024) {
    uint64_t len = 0;
    if (!read_pod(in, len)) return false;
    if (len > max_len) return false;
    s.assign(static_cast<std::size_t>(len), '\0');
    if (len == 0) return true;
    return read_bytes(in, s.data(), static_cast<std::size_t>(len));
}

static uint64_t align_up_u64(uint64_t v, uint64_t align) {
    if (align == 0) return v;
    return (v + align - 1) / align * align;
}

static std::size_t gguf_type_size(uint32_t type) {
    switch (type) {
        case 0: return 4; // F32
        case 1: return 2; // F16
        default: return 0;
    }
}

bool save_gguf(const std::string& path,
               const std::vector<ParamRef>& params,
               const std::unordered_map<std::string, GgufMetadataValue>& metadata) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;

    // Header
    uint32_t magic = GGUF_MAGIC;
    uint32_t version = GGUF_VERSION_SUPPORTED;
    uint64_t tensor_count = params.size();
    bool has_alignment = metadata.find("general.alignment") != metadata.end();
    uint64_t kv_count = metadata.size() + (has_alignment ? 0 : 1);

    if (!write_pod(out, magic)) return false;
    if (!write_pod(out, version)) return false;
    if (!write_pod(out, tensor_count)) return false;
    if (!write_pod(out, kv_count)) return false;

    // Metadata: write general.alignment first (unless caller provided it)
    if (!has_alignment) {
        if (!write_string(out, "general.alignment")) return false;
        uint32_t vt = GGUF_VALUE_UINT32;
        if (!write_pod(out, vt)) return false;
        uint32_t align = static_cast<uint32_t>(GGUF_DEFAULT_ALIGNMENT);
        if (!write_pod(out, align)) return false;
    }
    for (const auto& kv : metadata) {
        if (!write_string(out, kv.first)) return false;
        const auto& v = kv.second;
        switch (v.kind) {
            case GgufMetadataValue::Kind::Str: {
                uint32_t vt = GGUF_VALUE_STRING; if (!write_pod(out, vt)) return false; if (!write_string(out, v.s)) return false; break;
            }
            case GgufMetadataValue::Kind::U32: {
                uint32_t vt = GGUF_VALUE_UINT32; if (!write_pod(out, vt)) return false; if (!write_pod(out, v.u32)) return false; break;
            }
            case GgufMetadataValue::Kind::I32: {
                uint32_t vt = GGUF_VALUE_INT32; if (!write_pod(out, vt)) return false; if (!write_pod(out, v.i32)) return false; break;
            }
            case GgufMetadataValue::Kind::F32: {
                uint32_t vt = GGUF_VALUE_FLOAT32; if (!write_pod(out, vt)) return false; if (!write_pod(out, v.f32)) return false; break;
            }
            case GgufMetadataValue::Kind::Bool: {
                uint32_t vt = GGUF_VALUE_BOOL; if (!write_pod(out, vt)) return false;
                uint8_t b = v.b ? 1 : 0; if (!write_pod(out, b)) return false; break;
            }
        }
    }

    // Tensor infos
    std::vector<uint64_t> offsets;
    offsets.reserve(params.size());
    uint64_t cur_offset = 0;
    for (const auto& p : params) {
        if (!p.tensor.defined() || p.tensor.dtype() != DType::F32) return false;
        if (!write_string(out, p.name)) return false;
        uint32_t n_dims = static_cast<uint32_t>(p.tensor.shape().size());
        if (!write_pod(out, n_dims)) return false;
        // GGUF stores dims in ggml order (innermost first). For our row-major [d0,d1,...,dn-1]
        // we reverse to match ggml convention.
        for (int i = static_cast<int>(p.tensor.shape().size()) - 1; i >= 0; --i) {
            uint64_t d = static_cast<uint64_t>(p.tensor.shape()[static_cast<std::size_t>(i)]);
            if (!write_pod(out, d)) return false;
        }
        uint32_t type = static_cast<uint32_t>(GgufType::F32);
        if (!write_pod(out, type)) return false;
        uint64_t aligned = align_up_u64(cur_offset, GGUF_DEFAULT_ALIGNMENT);
        if (!write_pod(out, aligned)) return false;
        offsets.push_back(aligned);
        uint64_t nbytes = static_cast<uint64_t>(p.tensor.numel() * sizeof(float));
        cur_offset = aligned + nbytes;
    }

    // Padding to align data section start relative to file
    // GGUF spec: tensor data starts at offset aligned to general.alignment from start of file.
    // We compute current position and pad.
    std::streampos pos = out.tellp();
    if (pos < 0) return false;
    uint64_t cur = static_cast<uint64_t>(pos);
    uint64_t aligned_data_start = align_up_u64(cur, GGUF_DEFAULT_ALIGNMENT);
    std::vector<uint8_t> zeros(static_cast<std::size_t>(aligned_data_start - cur), 0);
    if (!zeros.empty()) { if (!write_bytes(out, zeros.data(), zeros.size())) return false; }

    // Write tensor data at aligned offsets
    // We need to write in offset order with padding.
    uint64_t data_written = 0;
    for (std::size_t i = 0; i < params.size(); ++i) {
        uint64_t want = offsets[i];
        if (want < data_written) return false;
        if (want > data_written) {
            std::vector<uint8_t> pad(static_cast<std::size_t>(want - data_written), 0);
            if (!write_bytes(out, pad.data(), pad.size())) return false;
            data_written = want;
        }
        const auto& t = params[i].tensor;
        std::size_t nbytes = t.numel() * sizeof(float);
        if (!write_bytes(out, t.data(), nbytes)) return false;
        data_written += nbytes;
    }
    return static_cast<bool>(out);
}

static bool read_value(std::ifstream& in, uint32_t type, GgufMetadataValue& v) {
    switch (type) {
        case GGUF_VALUE_STRING: v.kind = GgufMetadataValue::Kind::Str; return read_string(in, v.s);
        case GGUF_VALUE_UINT32: v.kind = GgufMetadataValue::Kind::U32; return read_pod(in, v.u32);
        case GGUF_VALUE_INT32: v.kind = GgufMetadataValue::Kind::I32; return read_pod(in, v.i32);
        case GGUF_VALUE_FLOAT32: v.kind = GgufMetadataValue::Kind::F32; return read_pod(in, v.f32);
        case GGUF_VALUE_BOOL: {
            v.kind = GgufMetadataValue::Kind::Bool;
            uint8_t b = 0; if (!read_pod(in, b)) return false; v.b = (b != 0); return true;
        }
        case GGUF_VALUE_UINT64: { uint64_t x; if (!read_pod(in, x)) return false; v.kind=GgufMetadataValue::Kind::U32; v.u32=(uint32_t)x; return true; }
        case GGUF_VALUE_INT64: { int64_t x; if (!read_pod(in, x)) return false; v.kind=GgufMetadataValue::Kind::I32; v.i32=(int32_t)x; return true; }
        case GGUF_VALUE_FLOAT64: { double x; if (!read_pod(in, x)) return false; v.kind=GgufMetadataValue::Kind::F32; v.f32=(float)x; return true; }
        case GGUF_VALUE_UINT8: { uint8_t x; if (!read_pod(in, x)) return false; v.kind=GgufMetadataValue::Kind::U32; v.u32=x; return true; }
        case GGUF_VALUE_INT8: { int8_t x; if (!read_pod(in, x)) return false; v.kind=GgufMetadataValue::Kind::I32; v.i32=x; return true; }
        case GGUF_VALUE_UINT16: { uint16_t x; if (!read_pod(in, x)) return false; v.kind=GgufMetadataValue::Kind::U32; v.u32=x; return true; }
        case GGUF_VALUE_INT16: { int16_t x; if (!read_pod(in, x)) return false; v.kind=GgufMetadataValue::Kind::I32; v.i32=x; return true; }
        case GGUF_VALUE_ARRAY: {
            // read and skip array
            uint32_t elem_type = 0; uint64_t n = 0;
            if (!read_pod(in, elem_type)) return false;
            if (!read_pod(in, n)) return false;
            if (n > 10000000ull) return false;
            for (uint64_t i=0;i<n;++i) {
                GgufMetadataValue tmp;
                // Arrays may contain strings or scalars; handle common cases.
                if (elem_type == GGUF_VALUE_STRING) { std::string s; if (!read_string(in, s)) return false; }
                else {
                    std::size_t sz = 0;
                    switch (elem_type) {
                        case GGUF_VALUE_UINT8: case GGUF_VALUE_INT8: case GGUF_VALUE_BOOL: sz=1; break;
                        case GGUF_VALUE_UINT16: case GGUF_VALUE_INT16: sz=2; break;
                        case GGUF_VALUE_UINT32: case GGUF_VALUE_INT32: case GGUF_VALUE_FLOAT32: sz=4; break;
                        case GGUF_VALUE_UINT64: case GGUF_VALUE_INT64: case GGUF_VALUE_FLOAT64: sz=8; break;
                        default: return false; // unsupported nested array type
                    }
                    std::vector<uint8_t> buf(sz);
                    if (!read_bytes(in, buf.data(), sz)) return false;
                }
            }
            v.kind = GgufMetadataValue::Kind::Str; v.s = "<array>";
            return true;
        }
        default:
            return false;
    }
}

bool load_gguf(const std::string& path, GgufFile& out, std::string* error) {
    auto fail = [&](const std::string& msg) { if (error) *error = msg; return false; };
    std::ifstream in(path, std::ios::binary);
    if (!in) return fail("cannot open file");

    uint32_t magic=0, version=0;
    uint64_t tensor_count=0, kv_count=0;
    if (!read_pod(in, magic)) return fail("cannot read magic");
    if (magic != GGUF_MAGIC) return fail("bad magic (not GGUF)");
    if (!read_pod(in, version)) return fail("cannot read version");
    if (version < 2 || version > 3) return fail("unsupported GGUF version");
    if (!read_pod(in, tensor_count)) return fail("cannot read tensor_count");
    if (!read_pod(in, kv_count)) return fail("cannot read kv_count");
    if (tensor_count > 100000) return fail("tensor_count too large");
    if (kv_count > 100000) return fail("kv_count too large");

    out.version = version;
    out.metadata.clear();
    out.tensors.clear();
    out.data.clear();

    uint64_t alignment = GGUF_DEFAULT_ALIGNMENT;
    for (uint64_t i=0;i<kv_count;++i) {
        std::string key;
        if (!read_string(in, key)) return fail("bad metadata key");
        uint32_t vtype = 0;
        if (!read_pod(in, vtype)) return fail("bad metadata value type");
        GgufMetadataValue val;
        if (!read_value(in, vtype, val)) return fail("bad/unsupported metadata value for key: " + key);
        if (key == "general.alignment" && val.kind == GgufMetadataValue::Kind::U32 && val.u32 > 0) {
            alignment = val.u32;
        }
        out.metadata[key] = val;
    }

    for (uint64_t i=0;i<tensor_count;++i) {
        GgufTensorInfo ti;
        if (!read_string(in, ti.name)) return fail("bad tensor name");
        uint32_t n_dims = 0;
        if (!read_pod(in, n_dims)) return fail("bad tensor ndims");
        if (n_dims > 8) return fail("tensor ndims too large");
        ti.dims.resize(n_dims);
        for (uint32_t d=0; d<n_dims; ++d) {
            uint64_t dim = 0;
            if (!read_pod(in, dim)) return fail("bad tensor dim");
            if (dim == 0) return fail("tensor dim is zero");
            ti.dims[d] = dim;
        }
        if (!read_pod(in, ti.type)) return fail("bad tensor type");
        if (!read_pod(in, ti.offset)) return fail("bad tensor offset");

        // Only support F32 for actual loading.
        if (ti.type != static_cast<uint32_t>(GgufType::F32)) {
            return fail("unsupported tensor type " + std::to_string(ti.type) + " (" + gguf_type_name(ti.type) + ") for tensor " + ti.name + "; this minimal implementation supports F32 only");
        }
        std::size_t type_size = gguf_type_size(ti.type);
        if (type_size == 0) return fail("unknown type size");

        // compute element count with overflow check
        uint64_t nels = 1;
        for (auto d : ti.dims) {
            if (d > 0 && nels > (UINT64_MAX / d)) return fail("tensor size overflow");
            nels *= d;
        }
        uint64_t nbytes64 = nels * type_size;
        if (nels != 0 && nbytes64 / nels != type_size) return fail("tensor byte size overflow");
        ti.nbytes = static_cast<std::size_t>(nbytes64);
        out.tensors.push_back(std::move(ti));
    }

    // Data section starts at aligned file offset
    std::streampos pos = in.tellg();
    if (pos < 0) return fail("bad stream position");
    uint64_t data_start = align_up_u64(static_cast<uint64_t>(pos), alignment);
    in.seekg(0, std::ios::end);
    std::streampos end = in.tellg();
    if (end < 0) return fail("bad file end");
    uint64_t file_size = static_cast<uint64_t>(end);
    if (data_start > file_size) return fail("data section starts past EOF");

    uint64_t data_size = file_size - data_start;
    // Validate bounds for all tensors
    for (const auto& ti : out.tensors) {
        uint64_t end_off = ti.offset + static_cast<uint64_t>(ti.nbytes);
        if (end_off < ti.offset) return fail("tensor offset overflow");
        if (end_off > data_size) return fail("tensor data out of bounds: " + ti.name);
    }

    out.data.assign(static_cast<std::size_t>(data_size), 0);
    in.seekg(static_cast<std::streamoff>(data_start), std::ios::beg);
    if (!read_bytes(in, out.data.data(), out.data.size())) return fail("cannot read tensor data section");
    return true;
}

bool load_gguf_into_params(const std::string& path, std::vector<ParamRef>& params, std::string* error) {
    GgufFile gf;
    if (!load_gguf(path, gf, error)) return false;
    std::unordered_map<std::string, const GgufTensorInfo*> by_name;
    for (const auto& t : gf.tensors) by_name[t.name] = &t;

    for (auto& p : params) {
        auto it = by_name.find(p.name);
        if (it == by_name.end()) {
            if (error) *error = "missing tensor in GGUF: " + p.name;
            return false;
        }
        const GgufTensorInfo* ti = it->second;
        if (ti->type != static_cast<uint32_t>(GgufType::F32)) {
            if (error) *error = "unsupported tensor type for " + p.name;
            return false;
        }
        // Convert ggml dims (reversed) back to our shape
        std::vector<std::size_t> shape;
        shape.resize(ti->dims.size());
        for (std::size_t i=0;i<ti->dims.size();++i) {
            shape[i] = static_cast<std::size_t>(ti->dims[ti->dims.size() - 1 - i]);
        }
        // Validate shape/numel match
        std::size_t nels = 1;
        for (auto d : shape) nels *= d;
        if (nels != p.tensor.numel()) {
            if (error) *error = "tensor element count mismatch for " + p.name;
            return false;
        }
        if (p.tensor.shape() != shape) {
            if (error) *error = "tensor shape mismatch for " + p.name;
            return false;
        }
        std::memcpy(p.tensor.data(), gf.data.data() + ti->offset, ti->nbytes);
    }
    return true;
}

} // namespace osmium
