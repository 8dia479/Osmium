#include "test_common.hpp"
#include "../core/low_precision.hpp"
#include "../core/quant.hpp"

#include <cmath>
#include <cstdint>
#include <limits>

using namespace osmium;

OSMIUM_TEST(binary16_rounding_special_values_and_subnormals) {
    CHECK(float_to_binary16(0.0f)==0x0000u);
    CHECK(float_to_binary16(-0.0f)==0x8000u);
    CHECK(float_to_binary16(1.0f)==0x3c00u);
    CHECK(float_to_binary16(-2.0f)==0xc000u);
    CHECK(float_to_binary16(65504.0f)==0x7bffu);
    CHECK(std::isinf(binary16_to_float(float_to_binary16(65520.0f))));
    CHECK(float_to_binary16(std::ldexp(1.0f,-14))==0x0400u); // smallest normal
    CHECK(float_to_binary16(std::ldexp(1.0f,-24))==0x0001u); // smallest subnormal
    CHECK(float_to_binary16(std::ldexp(1.0f,-25))==0x0000u); // tie to even zero
    CHECK(float_to_binary16(1.0f+std::ldexp(1.0f,-11))==0x3c00u); // tie to even
    CHECK(float_to_binary16(1.0f+3.0f*std::ldexp(1.0f,-11))==0x3c02u);
    CHECK(std::isinf(binary16_to_float(float_to_binary16(std::numeric_limits<float>::infinity()))));
    CHECK(std::isnan(binary16_to_float(float_to_binary16(std::numeric_limits<float>::quiet_NaN()))));
}

OSMIUM_TEST(bfloat16_rounding_special_values) {
    CHECK(float_to_bfloat16(1.0f)==0x3f80u);
    CHECK(float_to_bfloat16(-2.0f)==0xc000u);
    CHECK(float_to_bfloat16(1.0f+std::ldexp(1.0f,-8))==0x3f80u); // tie to even
    CHECK(float_to_bfloat16(1.0f+3.0f*std::ldexp(1.0f,-8))==0x3f82u);
    CHECK(bfloat16_to_float(0x3f80u)==1.0f);
    CHECK(std::isinf(bfloat16_to_float(float_to_bfloat16(-std::numeric_limits<float>::infinity()))));
    CHECK(std::isnan(bfloat16_to_float(float_to_bfloat16(std::numeric_limits<float>::quiet_NaN()))));
}

OSMIUM_TEST(packed_low_precision_tensor_memory_and_error) {
    Tensor source=Tensor::randn({257,31},0.0f,0.4f,184);
    auto f16=PackedLowPrecisionTensor::from_tensor(source,LowPrecisionFormat::BINARY16);
    auto bf16=PackedLowPrecisionTensor::from_tensor(source,LowPrecisionFormat::BFLOAT16);
    Tensor rf16=f16.to_tensor();
    Tensor rbf16=bf16.to_tensor();
    const std::size_t expected=source.numel()*2;
    CHECK(f16.bytes()==expected);
    CHECK(bf16.bytes()==expected);
    CHECK(f16.bytes()*2==source.numel()*sizeof(float));
    CHECK(quantization_mse(source,rf16)<1e-7f);
    CHECK(quantization_mse(source,rbf16)<1e-5f);
    CHECK(quantization_max_abs_error(source,rf16)<0.002f);
    CHECK(quantization_max_abs_error(source,rbf16)<0.02f);
}

OSMIUM_TEST(packed_low_precision_rejects_shape_payload_mismatch) {
    Tensor source=Tensor::ones({2,3});
    auto packed=PackedLowPrecisionTensor::from_tensor(source,LowPrecisionFormat::BINARY16);
    packed.values.pop_back();
    bool rejected=false;
    try {(void)packed.to_tensor();} catch(const std::runtime_error&) {rejected=true;}
    CHECK(rejected);
}

int main(){return osmium_test::run_all("test_low_precision");}
