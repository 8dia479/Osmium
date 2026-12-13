#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace osmium {

enum class DType : uint8_t {
    F32 = 0,
    F16 = 1,   // reserved (not implemented in Phase 1)
    I32 = 2,   // reserved
};

inline std::size_t dtype_size(DType dt) {
    switch (dt) {
        case DType::F32: return 4;
        case DType::F16: return 2;
        case DType::I32: return 4;
    }
    throw std::runtime_error("unknown dtype");
}

inline const char* dtype_name(DType dt) {
    switch (dt) {
        case DType::F32: return "f32";
        case DType::F16: return "f16";
        case DType::I32: return "i32";
    }
    return "unknown";
}

} // namespace osmium
