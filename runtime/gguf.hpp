#pragma once
#include "../core/tensor.hpp"
#include "../training/optimizer.hpp"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace osmium {

// Minimal GGUF v3 reader/writer (F32 tensors only).
// Purpose: interoperability scaffold and model-container support.
// Supported tensor type: GGUF_TYPE_F32 (0) only.
// Unsupported GGUF tensor types are rejected explicitly (no silent decode).
// Metadata supported: string, uint32, int32, float32, bool (written as GGUF types).

enum class GgufType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q8_0 = 8,
    // others exist in GGUF spec but are not supported by this implementation
};

struct GgufTensorInfo {
    std::string name;
    std::vector<uint64_t> dims; // gguf stores dims in ggml order
    uint32_t type = 0;
    uint64_t offset = 0; // relative to data section start
    std::size_t nbytes = 0;
};

struct GgufMetadataValue {
    enum class Kind { Str, U32, I32, F32, Bool } kind = Kind::Str;
    std::string s;
    uint32_t u32 = 0;
    int32_t i32 = 0;
    float f32 = 0.0f;
    bool b = false;
};

struct GgufFile {
    uint32_t version = 3;
    std::unordered_map<std::string, GgufMetadataValue> metadata;
    std::vector<GgufTensorInfo> tensors;
    std::vector<uint8_t> data; // raw tensor data section
};

// Save F32 parameters as GGUF v3. Tensor dims are stored in GGUF/ggml order
// (reversed relative to our row-major shape) to follow GGUF convention for 2D matrices;
// for 1D/ND we preserve the dimension list in reverse as well and document this.
bool save_gguf(const std::string& path,
               const std::vector<ParamRef>& params,
               const std::unordered_map<std::string, GgufMetadataValue>& metadata = {});

// Load GGUF file (F32 tensors only). Returns false on invalid/malformed/unsupported input.
bool load_gguf(const std::string& path, GgufFile& out, std::string* error = nullptr);

// Load GGUF tensors into existing params by name. Only F32 tensors supported.
bool load_gguf_into_params(const std::string& path, std::vector<ParamRef>& params, std::string* error = nullptr);

const char* gguf_type_name(uint32_t type);

} // namespace osmium
