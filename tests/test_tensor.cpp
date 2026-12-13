#include "test_common.hpp"
#include "../core/tensor.hpp"
#include "../core/ops.hpp"

using namespace osmium;

OSMIUM_TEST(tensor_zeros_shape) {
    auto t = Tensor::zeros({2,3});
    CHECK(t.defined());
    CHECK(t.ndim() == 2);
    CHECK(t.shape()[0] == 2);
    CHECK(t.shape()[1] == 3);
    CHECK(t.numel() == 6);
    for (std::size_t i=0;i<t.numel();++i) CHECK_NEAR(t.data()[i], 0.0f, 1e-6f);
}

OSMIUM_TEST(tensor_ones_fill) {
    auto t = Tensor::ones({4});
    for (std::size_t i=0;i<4;++i) CHECK_NEAR(t.data()[i], 1.0f, 1e-6f);
}

OSMIUM_TEST(tensor_from_vector) {
    auto t = Tensor::from_vector({1,2,3,4,5,6}, {2,3});
    CHECK(t.numel() == 6);
    CHECK_NEAR(t.data()[0], 1.0f, 1e-6f);
    CHECK_NEAR(t.data()[5], 6.0f, 1e-6f);
}

OSMIUM_TEST(tensor_randn_stats) {
    auto t = Tensor::randn({1000}, 0.0f, 1.0f, 123);
    double sum=0, sum2=0;
    for (std::size_t i=0;i<t.numel();++i) { sum += t.data()[i]; sum2 += t.data()[i]*t.data()[i]; }
    double mean = sum / 1000.0;
    double var = sum2 / 1000.0 - mean*mean;
    CHECK(std::fabs(mean) < 0.1);
    CHECK(std::fabs(var - 1.0) < 0.15);
}

OSMIUM_TEST(tensor_reshape) {
    auto t = Tensor::from_vector({1,2,3,4,5,6}, {2,3});
    auto r = t.reshape({3,2});
    CHECK(r.shape()[0] == 3);
    CHECK(r.shape()[1] == 2);
    CHECK_NEAR(r.data()[0], 1.0f, 1e-6f);
    CHECK_NEAR(r.data()[5], 6.0f, 1e-6f);
}

OSMIUM_TEST(tensor_contiguous_strides) {
    auto t = Tensor::zeros({2,3,4});
    CHECK(t.strides()[0] == 12);
    CHECK(t.strides()[1] == 4);
    CHECK(t.strides()[2] == 1);
}

int main() {
    return osmium_test::run_all("test_tensor");
}
