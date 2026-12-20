#pragma once
#include "tensor.hpp"
#include <cstdint>
#include <vector>
#include <string>

namespace osmium {

enum class QuantType { INT8_PER_TENSOR, INT8_PER_CHANNEL, INT4_PER_TENSOR };

struct QuantizedTensor {
    QuantType type = QuantType::INT8_PER_TENSOR;
    Shape shape;                  // original shape (2D expected for weights)
    std::vector<int8_t> qdata;    // int8 data (or packed int4)
    std::vector<float> scales;    // per-tensor: [1], per-channel: [out_channels]
    std::vector<int32_t> zero_points; // usually 0 for symmetric
    std::size_t axis = 0;         // channel axis (for per-channel, usually 0 = output rows)
    std::size_t packed = 1;       // 1 for int8, 2 values per byte for int4 (stored as int8 pairs)

    std::size_t bytes() const { return qdata.size() * sizeof(int8_t) + scales.size()*sizeof(float) + zero_points.size()*sizeof(int32_t); }
};

// Quantize float tensor to int8/int4.
QuantizedTensor quantize_per_tensor_int8(const Tensor& t);
QuantizedTensor quantize_per_channel_int8(const Tensor& t, std::size_t axis = 0);
QuantizedTensor quantize_per_tensor_int4(const Tensor& t);

Tensor dequantize(const QuantizedTensor& qt);

// Quantized linear: y = x * W^T style? We use (B,in) x (in,out) like existing Linear.
// Stores weight as (in,out) quantized; for per-channel we quantize along out axis (axis=1).
struct QuantizedLinear {
    QuantType type = QuantType::INT8_PER_TENSOR;
    std::size_t in_features = 0;
    std::size_t out_features = 0;
    std::vector<int8_t> w_q;      // int8: one value/weight; int4: two signed nibbles/byte, row-major (in,out)
    std::vector<float> scales;    // per-tensor [1] or per-channel [out]
    std::vector<float> bias;      // (out) optional, empty if none

    static QuantizedLinear from_linear(const Tensor& weight, const Tensor& bias, QuantType type);

    // Actual quantized compute: dynamic activation quantization to int8, int32 accumulator matmul, dequant to float32.
    // input: (B,in) float32 -> output: (B,out) float32
    Tensor forward(const Tensor& input) const;

    std::size_t weight_bytes() const { return w_q.size() + scales.size()*sizeof(float) + bias.size()*sizeof(float); }
};

float quantization_mse(const Tensor& original, const Tensor& dequantized);
float quantization_max_abs_error(const Tensor& original, const Tensor& dequantized);

} // namespace osmium
