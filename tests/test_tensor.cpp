#include "test_common.hpp"
#include "../core/tensor.hpp"
#include "../core/ops.hpp"
#include "../memory/allocator.hpp"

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

OSMIUM_TEST(memory_stats_reset_preserves_live_baseline_and_zero_size) {
    auto& manager=MemoryManager::instance();
    manager.reset_stats();
    const MemoryStats initial=manager.stats();
    {
        Tensor before_reset=Tensor::zeros({4});
        MemoryStats after_alloc=manager.stats();
        CHECK(after_alloc.live_bytes==initial.live_bytes+4*sizeof(float));
        CHECK(after_alloc.live_allocations==initial.live_allocations+1);
        manager.reset_stats();
        MemoryStats reset=manager.stats();
        CHECK(reset.bytes_allocated==0);
        CHECK(reset.bytes_freed==0);
        CHECK(reset.live_bytes==initial.live_bytes+4*sizeof(float));
        CHECK(reset.peak_bytes==reset.live_bytes);
        CHECK(reset.live_allocations==initial.live_allocations+1);
        {
            Tensor after_reset=Tensor::zeros({8});
            MemoryStats grown=manager.stats();
            CHECK(grown.bytes_allocated==8*sizeof(float));
            CHECK(grown.live_bytes==initial.live_bytes+12*sizeof(float));
            CHECK(grown.peak_bytes==grown.live_bytes);
        }
        MemoryStats after_free=manager.stats();
        CHECK(after_free.bytes_freed==8*sizeof(float));
        CHECK(after_free.live_bytes==initial.live_bytes+4*sizeof(float));
        {
            Tensor empty=Tensor::zeros({0});
            MemoryStats zero=manager.stats();
            CHECK(zero.live_bytes==after_free.live_bytes);
            CHECK(zero.live_allocations==after_free.live_allocations);
        }
        CHECK(manager.stats().live_bytes==after_free.live_bytes);
    }
    CHECK(manager.stats().live_bytes==initial.live_bytes);
    CHECK(manager.stats().live_allocations==initial.live_allocations);
    CHECK(manager.stats().bytes_freed==12*sizeof(float));
    manager.reset_stats();
}

int main() {
    return osmium_test::run_all("test_tensor");
}
