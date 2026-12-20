#include "obsidian.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace osmium::obsidian {
namespace {

void validate_config(const Config& c) {
    if (c.group_size == 0) throw std::invalid_argument("Obsidian: group_size must be positive");
    if (c.bit_widths.empty()) throw std::invalid_argument("Obsidian: bit_widths must not be empty");
    if (!(c.max_relative_rmse >= 0.0f) || !std::isfinite(c.max_relative_rmse))
        throw std::invalid_argument("Obsidian: max_relative_rmse must be finite and non-negative");
    uint8_t prev = 1;
    for (uint8_t bits : c.bit_widths) {
        if (bits < 2 || bits > 8 || bits <= prev)
            throw std::invalid_argument("Obsidian: bit widths must be strictly increasing in [2,8]");
        prev = bits;
    }
}

inline void write_bits(std::vector<uint8_t>& bytes, std::size_t bit_pos, uint32_t value, uint8_t width) {
    for (uint8_t b = 0; b < width; ++b) {
        if ((value >> b) & 1u) bytes[(bit_pos + b) >> 3] |= static_cast<uint8_t>(1u << ((bit_pos + b) & 7));
    }
}

inline uint32_t read_bits(const std::vector<uint8_t>& bytes, std::size_t bit_pos, uint8_t width) {
    uint32_t value = 0;
    for (uint8_t b = 0; b < width; ++b) {
        value |= ((bytes[(bit_pos + b) >> 3] >> ((bit_pos + b) & 7)) & 1u) << b;
    }
    return value;
}

inline int32_t sign_extend(uint32_t value, uint8_t width) {
    const uint32_t sign = 1u << (width - 1);
    return (value & sign) ? static_cast<int32_t>(value) - static_cast<int32_t>(1u << width)
                          : static_cast<int32_t>(value);
}

float group_rms(const float* x, std::size_t n) {
    double s = 0.0;
    for (std::size_t i=0;i<n;++i) s += static_cast<double>(x[i]) * x[i];
    return n ? static_cast<float>(std::sqrt(s / static_cast<double>(n))) : 0.0f;
}

float compute_scale(const float* x, std::size_t n, uint8_t bits) {
    float maxabs = 0.0f;
    for (std::size_t i=0;i<n;++i) {
        if (!std::isfinite(x[i])) throw std::invalid_argument("Obsidian: input contains NaN or Inf");
        maxabs = std::max(maxabs, std::fabs(x[i]));
    }
    if (maxabs == 0.0f) return 1.0f;
    int32_t qmax = (1 << (bits - 1)) - 1;
    return maxabs / static_cast<float>(qmax);
}

float quantized_rmse(const float* x, std::size_t n, uint8_t bits, float scale) {
    double err = 0.0;
    int32_t qmax = (1 << (bits - 1)) - 1;
    for (std::size_t i=0;i<n;++i) {
        int32_t q = scale == 0.0f ? 0 : static_cast<int32_t>(std::nearbyint(x[i] / scale));
        q = std::max(-qmax, std::min(qmax, q));
        double d = static_cast<double>(x[i]) - static_cast<double>(q) * scale;
        err += d * d;
    }
    return n ? static_cast<float>(std::sqrt(err / static_cast<double>(n))) : 0.0f;
}

float decode(const AdaptiveTensor& input, const GroupMeta& group, std::size_t in_group) {
    std::size_t pos = group.bit_offset + in_group * group.bits;
    int32_t q = sign_extend(read_bits(input.packed, pos, group.bits), group.bits);
    return static_cast<float>(q) * group.scale;
}

void validate_packed(const AdaptiveTensor& input) {
    if (input.group_size == 0) throw std::invalid_argument("Obsidian: invalid group size");
    if (numel(input.shape) != input.original_bytes / sizeof(float))
        throw std::invalid_argument("Obsidian: invalid original size metadata");
    std::size_t expected_offset = 0;
    std::size_t expected_bit_offset = 0;
    const std::size_t packed_bits = checked_mul_size(input.packed.size(), 8, "Obsidian packed bytes");
    for (const auto& g : input.groups) {
        if (g.bits < 2 || g.bits > 8 || g.element_offset != expected_offset ||
            g.bit_offset != expected_bit_offset || g.element_count == 0 ||
            !(g.scale > 0.0f) || !std::isfinite(g.scale))
            throw std::invalid_argument("Obsidian: malformed group metadata");
        if (expected_offset > numel(input.shape) || g.element_count > numel(input.shape) - expected_offset)
            throw std::invalid_argument("Obsidian: group extends past tensor");
        std::size_t bits = checked_mul_size(g.element_count, g.bits, "Obsidian group bit length");
        if (g.bit_offset > packed_bits || bits > packed_bits - g.bit_offset)
            throw std::invalid_argument("Obsidian: packed data is truncated");
        expected_offset = checked_add_size(expected_offset, g.element_count, "Obsidian element offset");
        expected_bit_offset = checked_add_size(expected_bit_offset, bits, "Obsidian bit offset");
    }
    if (expected_offset != numel(input.shape)) throw std::invalid_argument("Obsidian: incomplete group coverage");
    if (expected_bit_offset > packed_bits || packed_bits - expected_bit_offset >= 8)
        throw std::invalid_argument("Obsidian: inconsistent packed byte length");
}

} // namespace

std::size_t AdaptiveTensor::compressed_bytes() const {
    return checked_add_size(packed.size(), checked_mul_size(groups.size(), sizeof(GroupMeta), "Obsidian metadata bytes"), "Obsidian total bytes");
}

float AdaptiveTensor::average_bits_per_value() const {
    std::size_t n = osmium::numel(shape);
    if (!n) return 0.0f;
    std::size_t bits = 0;
    for (const auto& g : groups)
        bits = checked_add_size(bits, checked_mul_size(g.element_count, g.bits, "Obsidian bit count"), "Obsidian bit count");
    return static_cast<float>(bits) / static_cast<float>(n);
}

AdaptiveTensor compress(const Tensor& input, const Config& config) {
    validate_config(config);
    check_cpu_f32(input, "obsidian::compress");
    AdaptiveTensor out;
    out.shape = input.shape();
    out.group_size = config.group_size;
    out.original_bytes = checked_mul_size(input.numel(), sizeof(float), "Obsidian original bytes");

    std::size_t total_bits = 0;
    for (std::size_t offset=0; offset<input.numel(); offset += config.group_size) {
        std::size_t count = std::min(config.group_size, input.numel() - offset);
        const float* src = input.data() + offset;
        uint8_t chosen = config.bit_widths.back();
        float chosen_scale = compute_scale(src, count, chosen);
        float chosen_rmse = quantized_rmse(src, count, chosen, chosen_scale);
        float allowed = config.max_relative_rmse * group_rms(src, count);
        for (uint8_t bits : config.bit_widths) {
            float scale = compute_scale(src, count, bits);
            float rmse = quantized_rmse(src, count, bits, scale);
            if (rmse <= allowed || bits == config.bit_widths.back()) {
                chosen = bits;
                chosen_scale = scale;
                chosen_rmse = rmse;
                break;
            }
        }
        GroupMeta meta;
        meta.element_offset = offset;
        meta.element_count = count;
        meta.bit_offset = total_bits;
        meta.bits = chosen;
        meta.scale = chosen_scale;
        meta.rmse = chosen_rmse;
        out.groups.push_back(meta);
        total_bits = checked_add_size(total_bits, checked_mul_size(count, chosen, "Obsidian packed bits"), "Obsidian packed bits");
    }
    out.packed.assign(checked_add_size(total_bits, 7, "Obsidian packed byte count") / 8, 0);
    for (const auto& g : out.groups) {
        int32_t qmax = (1 << (g.bits - 1)) - 1;
        for (std::size_t i=0;i<g.element_count;++i) {
            int32_t q = g.scale == 0.0f ? 0 : static_cast<int32_t>(std::nearbyint(input.data()[g.element_offset+i] / g.scale));
            q = std::max(-qmax, std::min(qmax, q));
            write_bits(out.packed, g.bit_offset + i * g.bits, static_cast<uint32_t>(q) & ((1u << g.bits)-1u), g.bits);
        }
    }
    return out;
}

Tensor decompress(const AdaptiveTensor& input) {
    validate_packed(input);
    Tensor out = Tensor::zeros(input.shape);
    for (const auto& g : input.groups) {
        for (std::size_t i=0;i<g.element_count;++i)
            out.data()[g.element_offset+i] = decode(input, g, i);
    }
    return out;
}

Tensor matvec(const AdaptiveTensor& weights, const Tensor& vector) {
    validate_packed(weights);
    check_cpu_f32(vector, "obsidian::matvec");
    if (weights.shape.size() != 2 || vector.ndim() != 1 || weights.shape[1] != vector.shape()[0])
        throw std::invalid_argument("Obsidian matvec: expected weights (M,K) and vector (K)");
    const std::size_t rows = weights.shape[0], cols = weights.shape[1];
    Tensor out = Tensor::zeros({rows});
    std::size_t group_index = 0;
    for (std::size_t r=0;r<rows;++r) {
        double sum = 0.0;
        std::size_t row_start = r * cols;
        for (std::size_t c=0;c<cols;++c) {
            std::size_t index = row_start + c;
            while (group_index + 1 < weights.groups.size() && index >= weights.groups[group_index].element_offset + weights.groups[group_index].element_count)
                ++group_index;
            const auto& g = weights.groups[group_index];
            sum += static_cast<double>(decode(weights, g, index - g.element_offset)) * vector.data()[c];
        }
        out.data()[r] = static_cast<float>(sum);
    }
    return out;
}

float mse(const Tensor& a, const Tensor& b) {
    check_same_shape(a, b, "obsidian::mse");
    if (a.numel() == 0) return 0.0f;
    double sum = 0.0;
    for (std::size_t i=0;i<a.numel();++i) { double d = a.data()[i] - b.data()[i]; sum += d*d; }
    return static_cast<float>(sum / static_cast<double>(a.numel()));
}

float max_abs_error(const Tensor& a, const Tensor& b) {
    check_same_shape(a, b, "obsidian::max_abs_error");
    float mx = 0.0f;
    for (std::size_t i=0;i<a.numel();++i) mx = std::max(mx, std::fabs(a.data()[i] - b.data()[i]));
    return mx;
}

} // namespace osmium::obsidian
