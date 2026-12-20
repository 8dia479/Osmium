#pragma once
#include "tensor.hpp"
#include <cstdint>
#include <vector>

namespace osmium {

// IEEE-754 binary16 and bfloat16 bit conversions. These utilities do not
// change Tensor's storage type and do not imply hardware-accelerated math.
std::uint16_t float_to_binary16(float value) noexcept;
float binary16_to_float(std::uint16_t value) noexcept;
std::uint16_t float_to_bfloat16(float value) noexcept;
float bfloat16_to_float(std::uint16_t value) noexcept;

enum class LowPrecisionFormat { BINARY16, BFLOAT16 };

// Explicit packed host-side weight/data representation for conversion and
// error experiments. Arithmetic/dequantization returns ordinary F32 Tensor.
struct PackedLowPrecisionTensor {
    LowPrecisionFormat format = LowPrecisionFormat::BINARY16;
    Shape shape;
    std::vector<std::uint16_t> values;

    static PackedLowPrecisionTensor from_tensor(const Tensor& source, LowPrecisionFormat format);
    Tensor to_tensor() const;
    std::size_t bytes() const noexcept { return values.size() * sizeof(std::uint16_t); }
};

} // namespace osmium
