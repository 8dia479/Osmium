#include "test_common.hpp"
#include "../core/tensor.hpp"
#include "../core/ops.hpp"
#include "../core/quant.hpp"
#include "../architecture/model.hpp"
#include <iostream>

using namespace osmium;

OSMIUM_TEST(quant_int8_per_tensor_roundtrip) {
    Tensor w = Tensor::randn({16, 8}, 0.0f, 0.5f, 42);
    auto q = quantize_per_tensor_int8(w);
    Tensor w2 = dequantize(q);
    float mse = quantization_mse(w, w2);
    float maxe = quantization_max_abs_error(w, w2);
    std::cout << "  int8 per-tensor mse=" << mse << " max_err=" << maxe << "\n";
    CHECK(mse < 0.01f);
    CHECK(maxe < 0.2f);
}

OSMIUM_TEST(quant_int8_per_channel_roundtrip) {
    Tensor w = Tensor::randn({16, 8}, 0.0f, 0.5f, 42);
    auto q = quantize_per_channel_int8(w, 1); // per output channel
    Tensor w2 = dequantize(q);
    float mse = quantization_mse(w, w2);
    float maxe = quantization_max_abs_error(w, w2);
    std::cout << "  int8 per-channel mse=" << mse << " max_err=" << maxe << "\n";
    CHECK(mse < 0.01f);
}

OSMIUM_TEST(quant_int4_roundtrip) {
    Tensor w = Tensor::randn({16, 8}, 0.0f, 0.5f, 42);
    auto q = quantize_per_tensor_int4(w);
    Tensor w2 = dequantize(q);
    float mse = quantization_mse(w, w2);
    float maxe = quantization_max_abs_error(w, w2);
    std::cout << "  int4 per-tensor mse=" << mse << " max_err=" << maxe << " bytes=" << q.bytes() << " fp32_bytes=" << (w.numel()*4) << "\n";
    CHECK(mse < 0.1f);
    CHECK(q.bytes() < w.numel()*4);
}

OSMIUM_TEST(quantized_linear_close_to_fp32) {
    Tensor weight = Tensor::randn({8, 4}, 0.0f, 0.5f, 1);
    Tensor bias = Tensor::zeros({1,4});
    Tensor input = Tensor::randn({2, 8}, 0.0f, 1.0f, 2);

    Linear fp(weight.shape()[0], weight.shape()[1], true, 1);
    // overwrite weights
    for (size_t i=0;i<weight.numel();++i) fp.weight.data()[i] = weight.data()[i];
    for (size_t i=0;i<bias.numel();++i) fp.bias.data()[i] = bias.data()[i];
    Tensor y_fp = fp.forward(input);

    auto ql = QuantizedLinear::from_linear(weight, bias, QuantType::INT8_PER_TENSOR);
    Tensor y_q = ql.forward(input);

    float mse = quantization_mse(y_fp, y_q);
    float maxe = quantization_max_abs_error(y_fp, y_q);
    std::cout << "  quantized linear mse=" << mse << " max_err=" << maxe << "\n";
    std::cout << "  weight bytes fp32=" << (weight.numel()*4) << " int8=" << ql.weight_bytes() << "\n";
    CHECK(mse < 0.5f);
    CHECK(ql.weight_bytes() < weight.numel()*4);
}

OSMIUM_TEST(quantized_linear_per_channel) {
    Tensor weight = Tensor::randn({16, 8}, 0.0f, 0.5f, 3);
    Tensor bias = Tensor::zeros({1,8});
    Tensor input = Tensor::randn({4, 16}, 0.0f, 1.0f, 4);
    Tensor y_fp = ops::matmul(input, weight); // no bias for simplicity
    auto ql = QuantizedLinear::from_linear(weight, Tensor(), QuantType::INT8_PER_CHANNEL);
    Tensor y_q = ql.forward(input);
    float mse = quantization_mse(y_fp, y_q);
    std::cout << "  per-channel linear mse=" << mse << "\n";
    CHECK(mse < 0.5f);
}

int main(){ return osmium_test::run_all("test_quant"); }
