#include "quant.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <limits>
#include <string>
#include <utility>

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
static void require_finite_values(const Tensor& t, const char* op) {
    if (!t.defined()) throw std::runtime_error(std::string(op) + ": undefined tensor");
    for (std::size_t i=0;i<t.numel();++i)
        if (!std::isfinite(t.data()[i])) throw std::runtime_error(std::string(op) + ": non-finite input");
}

QuantizedTensor quantize_per_tensor_int8(const Tensor& t) {
    require_finite_values(t, "quantize_per_tensor_int8");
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
    require_finite_values(t, "quantize_per_channel_int8");
    if (t.ndim() != 2) throw std::runtime_error("quantize_per_channel_int8: expects 2D tensor");
    QuantizedTensor q;
    q.type = QuantType::INT8_PER_CHANNEL;
    q.shape = t.shape();
    if (axis > 1) throw std::runtime_error("quantize_per_channel_int8: axis must be 0 or 1");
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
    require_finite_values(t, "quantize_per_tensor_int4");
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
    // Signed two's-complement nibbles, low nibble first; odd payloads leave the final high nibble zero.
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
    const std::size_t expected_qbytes = qt.type == QuantType::INT4_PER_TENSOR ? n/2+n%2 : n;
    if (qt.qdata.size() != expected_qbytes) throw std::runtime_error("dequantize: packed data size mismatch");
    if (qt.type == QuantType::INT4_PER_TENSOR || qt.type == QuantType::INT8_PER_TENSOR) {
        if (qt.scales.size() != 1 || !std::isfinite(qt.scales[0]) || qt.scales[0] <= 0.0f)
            throw std::runtime_error("dequantize: invalid per-tensor scale");
    }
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
    if (qt.type != QuantType::INT8_PER_CHANNEL || qt.shape.size() != 2 || qt.axis > 1)
        throw std::runtime_error("dequantize: invalid per-channel metadata");
    const std::size_t channels = qt.axis == 0 ? qt.shape[0] : qt.shape[1];
    if (qt.scales.size() != channels) throw std::runtime_error("dequantize: per-channel scale count mismatch");
    for (float scale : qt.scales)
        if (!std::isfinite(scale) || scale <= 0.0f) throw std::runtime_error("dequantize: invalid per-channel scale");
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
    if (type != QuantType::INT8_PER_TENSOR && type != QuantType::INT8_PER_CHANNEL && type != QuantType::INT4_PER_TENSOR)
        throw std::runtime_error("QuantizedLinear: unsupported quantization type");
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
        // Keep the actual packed payload; decoding happens in the reference CPU kernel.
        QuantizedTensor qt = quantize_per_tensor_int4(weight);
        ql.w_q = std::move(qt.qdata);
        ql.scales = std::move(qt.scales);
    }
    if (bias.defined()) {
        if (bias.numel() != ql.out_features)
            throw std::runtime_error("QuantizedLinear: bias size must equal out_features");
        ql.bias.assign(bias.data(), bias.data() + bias.numel());
    }
    return ql;
}

Tensor QuantizedLinear::forward(const Tensor& input) const {
    if (!input.defined() || input.ndim() != 2) throw std::runtime_error("QuantizedLinear: input must be 2D (B,in)");
    std::size_t B = input.shape()[0];
    std::size_t In = input.shape()[1];
    if (In != in_features) throw std::runtime_error("QuantizedLinear: input feature mismatch");
    const std::size_t Out = out_features;
    if (In > static_cast<std::size_t>(std::numeric_limits<int32_t>::max()) / (127u * 127u))
        throw std::overflow_error("QuantizedLinear: int32 accumulator could overflow for this reduction size");
    if (out_features != 0 && in_features > std::numeric_limits<std::size_t>::max() / out_features)
        throw std::overflow_error("QuantizedLinear: weight size overflow");
    const std::size_t weight_count = in_features * out_features;
    const std::size_t expected_weights = type == QuantType::INT4_PER_TENSOR
        ? weight_count / 2 + weight_count % 2 : weight_count;
    if (w_q.size() != expected_weights || scales.empty() ||
        (type == QuantType::INT8_PER_CHANNEL && scales.size() != out_features) ||
        (type != QuantType::INT8_PER_CHANNEL && scales.size() != 1) ||
        (!bias.empty() && bias.size() != out_features))
        throw std::runtime_error("QuantizedLinear: inconsistent packed weight metadata");
    for (float scale : scales)
        if (!std::isfinite(scale) || scale <= 0.0f) throw std::runtime_error("QuantizedLinear: invalid weight scale");
    for (float b : bias)
        if (!std::isfinite(b)) throw std::runtime_error("QuantizedLinear: non-finite bias");

    // Dynamic per-tensor activation quantization to int8.
    float max_abs = 0.0f;
    for (std::size_t i=0;i<input.numel();++i) {
        const float x = input.data()[i];
        if (!std::isfinite(x)) throw std::runtime_error("QuantizedLinear: non-finite activation");
        max_abs = std::max(max_abs, std::fabs(x));
    }
    const float a_scale = max_abs == 0.0f ? 1.0f : max_abs / 127.0f;
    std::vector<int8_t> a_q(input.numel());
    for (std::size_t i=0;i<input.numel();++i)
        a_q[i] = clamp_i8(static_cast<int>(std::round(input.data()[i] / a_scale)));

    Tensor out = Tensor::zeros({B, Out}, DType::F32, Device::cpu(), false);
    std::vector<int32_t> accum(Out);
    for (std::size_t b=0;b<B;++b) {
        std::fill(accum.begin(), accum.end(), 0);
        for (std::size_t k=0;k<In;++k) {
            const int32_t a = static_cast<int32_t>(a_q[b*In + k]);
            const std::size_t row_offset = k * Out;
            for (std::size_t o=0;o<Out;++o) {
                const std::size_t wi = row_offset + o;
                const int32_t w = type == QuantType::INT4_PER_TENSOR
                    ? static_cast<int32_t>(unpack_int4(w_q[wi/2], (wi%2)!=0))
                    : static_cast<int32_t>(w_q[wi]);
                accum[o] += a * w;
            }
        }
        for (std::size_t o=0;o<Out;++o) {
            const float weight_scale = type == QuantType::INT8_PER_CHANNEL ? scales[o] : scales[0];
            out.data()[b*Out+o] = static_cast<float>(accum[o]) * (a_scale * weight_scale) +
                                  (bias.empty() ? 0.0f : bias[o]);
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
