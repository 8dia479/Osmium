#pragma once

#include "tensor.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace osmium::obsidian {

// CPU research prototype: signed, symmetric, groupwise quantization with
// per-group adaptive bit widths. This is not the final Obsidian format and
// does not implement a GPU kernel. Values are packed at their selected bit
// width; matvec decodes values while accumulating on CPU.
struct GroupMeta {
    std::size_t element_offset = 0;
    std::size_t element_count = 0;
    std::size_t bit_offset = 0;
    uint8_t bits = 0;
    float scale = 1.0f;
    float rmse = 0.0f;
};

struct AdaptiveTensor {
    Shape shape;
    std::size_t group_size = 0;
    std::vector<GroupMeta> groups;
    std::vector<uint8_t> packed;
    std::size_t original_bytes = 0;

    // Actual compact file representation (bit widths + scales + packed values).
    std::vector<uint8_t> serialize() const;
    static AdaptiveTensor deserialize(const std::vector<uint8_t>& bytes);
    std::size_t compressed_bytes() const; // in-memory C++ object estimate
    std::size_t serialized_bytes() const;
    float average_bits_per_value() const;
};

struct Config {
    std::size_t group_size = 64;
    // Allowed signed quantizer widths, in ascending order. Width 8 has range
    // [-127,127], leaving -128 unused to preserve symmetric scaling.
    std::vector<uint8_t> bit_widths{2, 3, 4, 6, 8};
    // Select the lowest width whose group RMSE <= max_relative_rmse * group RMS.
    float max_relative_rmse = 0.08f;
};

AdaptiveTensor compress(const Tensor& input, const Config& config = {});
Tensor decompress(const AdaptiveTensor& input);

// Decode packed weights on-the-fly for y = W*x; W must be rank-2 and x rank-1.
// This CPU reference path intentionally does not claim GPU acceleration.
Tensor matvec(const AdaptiveTensor& weights, const Tensor& vector);

float mse(const Tensor& a, const Tensor& b);
float max_abs_error(const Tensor& a, const Tensor& b);

} // namespace osmium::obsidian
