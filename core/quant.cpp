#include "quant.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <limits>

namespace osmium {

static inline int8_t clamp_i8(int v) {
    if (v > 127) return 127;
    if (v < -127) return -127;
    return static_cast<int8_t>(v);
}
static inline int8_t clamp_i4(int v) {
    if (v > 7) return 7;
    if (v < -7) return -7;
    return static_cast<int8_t>(v);
}

QuantizedTensor quantize_per_tensor_int8(const Tensor& t) {
    if (!t.defined()) throw std::runtime_error("quantize: undefined tensor");
    QuantizedTensor q;
    q.type = QuantType::INT8_PER_TENSOR;
    q.shape = t.shape();
    q.axis = 0;
    q.packed = 1;
    float max_abs = 0.0f;
    for (std::size_t i=0;i<t.numel();++i) max_abs = std::max(max_abs, std::fabs(t.data()[i]));
    float scale = (max_abs == 0.0f) ? 1.0f : (max_abs / 127.0f);
    q.scales = {scale};
    q.zero_points = {0};
    q.qdata.resize(t.numel());
    for (std::size_t i=0;i<t.numel();++i) {
        int v = static_cast<int>(std::round(t.data()[i] / scale));
        q.qdata[i] = clamp_i8(v);
    }
    return q;
}

QuantizedTensor quantize_per_channel_int8(const Tensor& t, std::size_t axis) {
    if (!t.defined() || t.ndim() != 2) throw std::runtime_error("quantize_per_channel_int8: expects 2D tensor");
    QuantizedTensor q;
    q.type = QuantType::INT8_PER_CHANNEL;
    q.shape = t.shape();
    q.axis = axis;
    q.packed = 1;
    std::size_t rows = t.shape()[0], cols = t.shape()[1];
    std::size_t channels = (axis == 0) ? rows : cols;
    q.scales.assign(channels, 1.0f);
    q.zero_points.assign(channels, 0);
    q.qdata.assign(t.numel(), 0);

    for (std::size_t c=0;c<channels;++c) {
        float max_abs = 0.0f;
        if (axis == 0) {
            for (std::size_t j=0;j<cols;++j) max_abs = std::max(max_abs, std::fabs(t.data()[c*cols + j]));
        } else {
            for (std::size_t i=0;i<rows;++i) max_abs = std::max(max_abs, std::fabs(t.data()[i*cols + c]));
        }
        q.scales[c] = (max_abs == 0.0f) ? 1.0f : (max_abs / 127.0f);
    }
    for (std::size_t i=0;i<rows;++i) {
        for (std::size_t j=0;j<cols;++j) {
            std::size_t c = (axis == 0) ? i : j;
            float scale = q.scales[c];
            int v = static_cast<int>(std::round(t.data()[i*cols + j] / scale));
            q.qdata[i*cols + j] = clamp_i8(v);
        }
    }
    return q;
}

QuantizedTensor quantize_per_tensor_int4(const Tensor& t) {
    if (!t.defined()) throw std::runtime_error("quantize: undefined tensor");
    QuantizedTensor q;
    q.type = QuantType::INT4_PER_TENSOR;
    q.shape = t.shape();
    q.axis = 0;
    q.packed = 2;
    float max_abs = 0.0f;
    for (std::size_t i=0;i<t.numel();++i) max_abs = std::max(max_abs, std::fabs(t.data()[i]));
    float scale = (max_abs == 0.0f) ? 1.0f : (max_abs / 7.0f);
    q.scales = {scale};
    q.zero_points = {0};
    // store one int4 value per byte for simplicity/correctness (packed nibble format would be smaller;
    // we report logical int4 quantization and also provide packed-byte size accounting via bytes()).
    // To be explicit about memory, we pack 2 values into one int8 byte.
    std::size_t n = t.numel();
    q.qdata.assign((n + 1) / 2, 0);
    for (std::size_t i=0;i<n;++i) {
        int v = static_cast<int>(std::round(t.data()[i] / scale));
        int8_t qv = clamp_i4(v);
        std::size_t byte_idx = i / 2;
        if (i % 2 == 0) {
            // low nibble
            q.qdata[byte_idx] = static_cast<int8_t>((q.qdata[byte_idx] & 0xF0) | (qv & 0x0F));
        } else {
            // high nibble
            q.qdata[byte_idx] = static_cast<int8_t>((q.qdata[byte_idx] & 0x0F) | ((qv & 0x0F) << 4));
        }
    }
    return q;
}

static inline int8_t unpack_int4(int8_t byte, bool high) {
    int8_t nib = high ? static_cast<int8_t>((byte >> 4) & 0x0F) : static_cast<int8_t>(byte & 0x0F);
    // sign extend 4-bit
    if (nib & 0x08) nib = static_cast<int8_t>(nib | 0xF0);
    return nib;
}

Tensor dequantize(const QuantizedTensor& qt) {
    Tensor out = Tensor::zeros(qt.shape, DType::F32, Device::cpu(), false);
    std::size_t n = out.numel();
    if (qt.type == QuantType::INT4_PER_TENSOR) {
        float scale = qt.scales.empty() ? 1.0f : qt.scales[0];
        for (std::size_t i=0;i<n;++i) {
            int8_t byte = qt.qdata[i/2];
            int8_t v = unpack_int4(byte, (i % 2) == 1);
            out.data()[i] = static_cast<float>(v) * scale;
        }
        return out;
    }
    if (qt.type == QuantType::INT8_PER_TENSOR) {
        float scale = qt.scales.empty() ? 1.0f : qt.scales[0];
        for (std::size_t i=0;i<n;++i) out.data()[i] = static_cast<float>(qt.qdata[i]) * scale;
        return out;
    }
    // per-channel 2D
    if (qt.shape.size() != 2) throw std::runtime_error("dequantize: per-channel expects 2D");
    std::size_t rows = qt.shape[0], cols = qt.shape[1];
    for (std::size_t i=0;i<rows;++i) {
        for (std::size_t j=0;j<cols;++j) {
            std::size_t c = (qt.axis == 0) ? i : j;
            out.data()[i*cols+j] = static_cast<float>(qt.qdata[i*cols+j]) * qt.scales[c];
        }
    }
    return out;
}

QuantizedLinear QuantizedLinear::from_linear(const Tensor& weight, const Tensor& bias, QuantType type) {
    if (!weight.defined() || weight.ndim() != 2) throw std::runtime_error("QuantizedLinear: weight must be 2D (in,out)");
    QuantizedLinear ql;
    ql.type = type;
    ql.in_features = weight.shape()[0];
    ql.out_features = weight.shape()[1];
    if (type == QuantType::INT8_PER_CHANNEL) {
        // per output-channel (axis=1)
        QuantizedTensor qt = quantize_per_channel_int8(weight, 1);
        ql.w_q = qt.qdata;
        ql.scales = qt.scales;
    } else if (type == QuantType::INT8_PER_TENSOR) {
        QuantizedTensor qt = quantize_per_tensor_int8(weight);
        ql.w_q = qt.qdata;
        ql.scales = qt.scales;
    } else {
        // INT4: store unpacked int8 values for compute simplicity but keep int4 range/quantization.
        // Weight bytes accounting reflects packed int4.
        QuantizedTensor qt = quantize_per_tensor_int4(weight);
        // unpack to int8 for compute path
        ql.w_q.assign(weight.numel(), 0);
        for (std::size_t i=0;i<weight.numel();++i) {
            ql.w_q[i] = unpack_int4(qt.qdata[i/2], (i%2)==1);
        }
        ql.scales = qt.scales;
    }
    if (bias.defined()) {
        ql.bias.assign(bias.data(), bias.data() + bias.numel());
        // if bias is (1,out) or (out)
        if (ql.bias.size() != ql.out_features && ql.bias.size() == ql.out_features) {}
    }
    return ql;
}

Tensor QuantizedLinear::forward(const Tensor& input) const {
    if (!input.defined() || input.ndim() != 2) throw std::runtime_error("QuantizedLinear: input must be 2D (B,in)");
    std::size_t B = input.shape()[0];
    std::size_t In = input.shape()[1];
    if (In != in_features) throw std::runtime_error("QuantizedLinear: input feature mismatch");
    std::size_t Out = out_features;

    // Dynamic per-tensor activation quantization to int8.
    float max_abs = 0.0f;
    for (std::size_t i=0;i<input.numel();++i) max_abs = std::max(max_abs, std::fabs(input.data()[i]));
    float a_scale = (max_abs == 0.0f) ? 1.0f : (max_abs / 127.0f);
    std::vector<int8_t> a_q(input.numel());
    for (std::size_t i=0;i<input.numel();++i) a_q[i] = clamp_i8(static_cast<int>(std::round(input.data()[i] / a_scale)));

    Tensor out = Tensor::zeros({B, Out}, DType::F32, Device::cpu(), false);
    // Integer matmul: acc is int32.
    for (std::size_t b=0;b<B;++b) {
        for (std::size_t k=0;k<In;++k) {
            int32_t a = static_cast<int32_t>(a_q[b*In + k]);
            const int8_t* w_row = &w_q[k*Out];
            float* out_row = out.data() + b*Out;
            // inner loop over out features
            for (std::size_t o=0;o<Out;++o) {
                // integer multiply-accumulate
                int32_t acc_term = a * static_cast<int32_t>(w_row[o]);
                float scale = (type == QuantType::INT8_PER_CHANNEL) ? (a_scale * scales[o]) : (a_scale * scales[0]);
                out_row[o] += static_cast<float>(acc_term) * scale;
            }
        }
    }
    // add bias
    if (!bias.empty()) {
        for (std::size_t b=0;b<B;++b) {
            for (std::size_t o=0;o<Out && o<bias.size();++o) out.data()[b*Out+o] += bias[o];
        }
    }
    return out;
}

float quantization_mse(const Tensor& original, const Tensor& dequantized) {
    if (original.numel() != dequantized.numel()) throw std::runtime_error("quantization_mse: size mismatch");
    double sum = 0.0;
    for (std::size_t i=0;i<original.numel();++i) {
        double d = static_cast<double>(original.data()[i]) - static_cast<double>(dequantized.data()[i]);
        sum += d*d;
    }
    return static_cast<float>(sum / static_cast<double>(original.numel()));
}

float quantization_max_abs_error(const Tensor& original, const Tensor& dequantized) {
    if (original.numel() != dequantized.numel()) throw std::runtime_error("quantization_max_abs_error: size mismatch");
    float m = 0.0f;
    for (std::size_t i=0;i<original.numel();++i) m = std::max(m, std::fabs(original.data()[i] - dequantized.data()[i]));
    return m;
}

} // namespace osmium
