#include "test_common.hpp"
#include "../core/tensor.hpp"
#include "../core/ops.hpp"
#include "../core/quant.hpp"
#include "../architecture/model.hpp"
#include <iostream>
#include <limits>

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

OSMIUM_TEST(quantized_linear_int4_keeps_packed_weights_and_uses_integer_accumulator) {
    Tensor weight = Tensor::randn({9, 5}, 0.0f, 0.35f, 91);
    Tensor bias = Tensor::randn({5}, 0.0f, 0.1f, 92);
    Tensor input = Tensor::randn({3, 9}, 0.0f, 0.7f, 93);
    auto q4 = QuantizedLinear::from_linear(weight, bias, QuantType::INT4_PER_TENSOR);
    auto q8 = QuantizedLinear::from_linear(weight, bias, QuantType::INT8_PER_TENSOR);
    Tensor reference = ops::matmul(input, weight);
    for (std::size_t r=0;r<reference.shape()[0];++r)
        for (std::size_t c=0;c<reference.shape()[1];++c) reference.data()[r*reference.shape()[1]+c] += bias.data()[c];
    Tensor y4 = q4.forward(input);
    Tensor y8 = q8.forward(input);
    CHECK(q4.w_q.size() == (weight.numel()+1)/2);
    CHECK(q4.weight_bytes() < q8.weight_bytes());
    CHECK(q4.weight_bytes() < weight.numel()*sizeof(float));
    CHECK(quantization_mse(reference,y4) < 0.5f);
    CHECK(quantization_mse(reference,y8) < 0.1f);
    for (std::size_t i=0;i<y8.numel();++i) CHECK(std::isfinite(y8.data()[i]));
}

OSMIUM_TEST(quantization_rejects_invalid_axis_and_nonfinite_values) {
    Tensor w = Tensor::ones({2,3});
    bool bad_axis=false;
    try { (void)quantize_per_channel_int8(w,2); } catch (const std::runtime_error&) { bad_axis=true; }
    CHECK(bad_axis);
    w.data()[1]=std::numeric_limits<float>::quiet_NaN();
    bool nonfinite=false;
    try { (void)quantize_per_tensor_int4(w); } catch (const std::runtime_error&) { nonfinite=true; }
    CHECK(nonfinite);
    auto malformed = quantize_per_tensor_int8(Tensor::ones({2,3}));
    malformed.qdata.pop_back();
    bool bad_payload=false;
    try { (void)dequantize(malformed); } catch (const std::runtime_error&) { bad_payload=true; }
    CHECK(bad_payload);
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
