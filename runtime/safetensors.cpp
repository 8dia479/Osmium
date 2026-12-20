#include "safetensors.hpp"
#include <cstdint>
#include <limits>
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

static bool save_safetensors_impl(const std::string& path,const std::vector<ParamRef>& params,
                                  const std::string& dtype,LowPrecisionFormat format,bool low_precision) {
    const std::size_t element_bytes=low_precision?2:4;
    std::ofstream f(path,std::ios::binary);
    if(!f)return false;
    std::ostringstream json;
    json<<"{";
    std::size_t offset=0;
    for(std::size_t i=0;i<params.size();++i) {
        const auto& p=params[i];
        if(!p.tensor.defined() || p.tensor.numel()>std::numeric_limits<std::size_t>::max()/element_bytes) return false;
        const std::size_t bytes=p.tensor.numel()*element_bytes;
        if(offset>std::numeric_limits<std::size_t>::max()-bytes)return false;
        json<<"\""<<json_escape(p.name)<<"\":{";
        json<<"\"dtype\":\""<<dtype<<"\",\"shape\":[";
        for(std::size_t d=0;d<p.tensor.ndim();++d){if(d)json<<",";json<<p.tensor.shape()[d];}
        json<<"],\"data_offsets\":["<<offset<<","<<(offset+bytes)<<"]}";
        if(i+1<params.size())json<<",";
        offset+=bytes;
    }
    json<<"}";
    std::string header=json.str();
    while(header.size()%8!=0)header.push_back(' ');
    const std::uint64_t header_len=static_cast<std::uint64_t>(header.size());
    f.write(reinterpret_cast<const char*>(&header_len),sizeof(header_len));
    f.write(header.data(),static_cast<std::streamsize>(header.size()));
    if(low_precision) {
        for(const auto& p:params) for(std::size_t i=0;i<p.tensor.numel();++i) {
            const std::uint16_t v=format==LowPrecisionFormat::BINARY16
                ? float_to_binary16(p.tensor.data()[i]) : float_to_bfloat16(p.tensor.data()[i]);
            const char bytes[2]={static_cast<char>(v&0xffu),static_cast<char>((v>>8)&0xffu)};
            f.write(bytes,2);
        }
    } else {
        for(const auto& p:params)
            f.write(reinterpret_cast<const char*>(p.tensor.data()),static_cast<std::streamsize>(p.tensor.numel()*sizeof(float)));
    }
    return static_cast<bool>(f);
}

bool save_safetensors(const std::string& path,const std::vector<ParamRef>& params) {
    return save_safetensors_impl(path,params,"F32",LowPrecisionFormat::BINARY16,false);
}
bool save_safetensors_low_precision(const std::string& path,const std::vector<ParamRef>& params,LowPrecisionFormat format) {
    if(format!=LowPrecisionFormat::BINARY16 && format!=LowPrecisionFormat::BFLOAT16)return false;
    return save_safetensors_impl(path,params,format==LowPrecisionFormat::BINARY16?"F16":"BF16",format,true);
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

static std::size_t safetensors_element_bytes(const std::string& dtype) {
    if(dtype=="F32")return 4;
    if(dtype=="F16" || dtype=="BF16")return 2;
    throw std::runtime_error("safetensors loader: unsupported dtype " + dtype);
}
static void decode_safetensors_payload(const std::string& dtype,const std::uint8_t* src,std::size_t n,float* dst) {
    if(n==0)return;
    if(dtype=="F32") {std::memcpy(dst,src,n*sizeof(float));return;}
    for(std::size_t i=0;i<n;++i) {
        const std::uint16_t v=static_cast<std::uint16_t>(src[i*2]) |
                              static_cast<std::uint16_t>(static_cast<std::uint16_t>(src[i*2+1])<<8);
        dst[i]=dtype=="F16"?binary16_to_float(v):bfloat16_to_float(v);
    }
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
        const std::size_t element_bytes=safetensors_element_bytes(dtype);
        std::vector<std::uint64_t> shape_u64;
        if (!extract_array_u64(obj, "shape", 0, shape_u64, nullptr)) return false;
        std::vector<std::uint64_t> offsets;
        if (!extract_array_u64(obj, "data_offsets", 0, offsets, nullptr) || offsets.size() != 2) return false;
        if (offsets[1] < offsets[0]) throw std::runtime_error("safetensors loader: invalid data_offsets for " + p.name);

        Shape shape;
        shape.reserve(shape_u64.size());
        for (auto v : shape_u64) shape.push_back(static_cast<std::size_t>(v));
        std::size_t expected_numel = numel(shape);
        if (shape != p.tensor.shape() || expected_numel != p.tensor.numel()) {
            throw std::runtime_error("safetensors loader: shape mismatch for " + p.name);
        }
        if (expected_numel > std::numeric_limits<std::size_t>::max()/element_bytes)
            throw std::runtime_error("safetensors loader: tensor byte size overflow for " + p.name);
        const std::size_t bytes=expected_numel*element_bytes;
        if (offsets[1]-offsets[0] != bytes) throw std::runtime_error("safetensors loader: byte size mismatch for " + p.name);
        if (offsets[0] > data_size || offsets[1] > data_size) throw std::runtime_error("safetensors loader: data offset out of bounds for " + p.name);

        std::vector<std::uint8_t> raw(bytes);
        f.clear();
        f.seekg(data_start + static_cast<std::streamoff>(offsets[0]));
        if(bytes)f.read(reinterpret_cast<char*>(raw.data()),static_cast<std::streamsize>(bytes));
        if (!f) return false;
        decode_safetensors_payload(dtype,raw.data(),expected_numel,p.tensor.data());
    }
    return true;
}


bool load_safetensors_mmap(const std::string& path, std::vector<ParamRef>& params) {
    MMapFile mf;
    if (!mf.open_read(path)) return false;
    if (mf.size() < 8) return false;
    std::uint64_t header_len = 0;
    std::memcpy(&header_len, mf.data(), sizeof(header_len));
    if (header_len > (64ull<<20) || header_len > mf.size()-8) return false;
    const std::size_t header_bytes=static_cast<std::size_t>(header_len);
    std::string header(reinterpret_cast<const char*>(mf.data() + 8), header_bytes);
    const unsigned char* data_base = mf.data() + 8 + header_bytes;
    std::size_t data_size = mf.size() - 8 - header_bytes;

    for (auto& p : params) {
        std::string needle = "\"" + p.name + "\":{";
        auto pos = header.find(needle);
        if (pos == std::string::npos) continue;
        auto obj_end = header.find("}", pos);
        if (obj_end == std::string::npos) return false;
        std::string obj = header.substr(pos, obj_end - pos + 1);

        std::string dtype;
        if (!extract_string(obj, "dtype", 0, dtype, nullptr)) return false;
        const std::size_t element_bytes=safetensors_element_bytes(dtype);
        std::vector<std::uint64_t> shape_u64;
        if (!extract_array_u64(obj, "shape", 0, shape_u64, nullptr)) return false;
        std::vector<std::uint64_t> offsets;
        if (!extract_array_u64(obj, "data_offsets", 0, offsets, nullptr) || offsets.size() != 2) return false;

        if(offsets[1]<offsets[0])throw std::runtime_error("safetensors mmap loader: invalid data_offsets for " + p.name);
        Shape shape;
        shape.reserve(shape_u64.size());
        for (auto v : shape_u64) shape.push_back(static_cast<std::size_t>(v));
        std::size_t expected_numel = numel(shape);
        if (shape != p.tensor.shape() || expected_numel != p.tensor.numel()) {
            throw std::runtime_error("safetensors mmap loader: shape mismatch for " + p.name);
        }
        if(expected_numel>std::numeric_limits<std::size_t>::max()/element_bytes)
            throw std::runtime_error("safetensors mmap loader: tensor byte size overflow for " + p.name);
        const std::size_t bytes=expected_numel*element_bytes;
        if (offsets[1] - offsets[0] != bytes) throw std::runtime_error("safetensors mmap loader: byte size mismatch");
        if (offsets[0] > data_size || offsets[1] > data_size) throw std::runtime_error("safetensors mmap loader: offset out of range");
        decode_safetensors_payload(dtype,data_base+offsets[0],expected_numel,p.tensor.data());
    }
    return true;
}

} // namespace osmium
