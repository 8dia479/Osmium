#include "test_common.hpp"
#include "../core/tensor.hpp"
#include "../core/ops.hpp"

using namespace osmium;

OSMIUM_TEST(add_basic) {
    auto a = Tensor::from_vector({1,2,3,4}, {2,2});
    auto b = Tensor::from_vector({10,20,30,40}, {2,2});
    auto c = ops::add(a,b);
    CHECK_NEAR(c.data()[0], 11.0f, 1e-6f);
    CHECK_NEAR(c.data()[3], 44.0f, 1e-6f);
}

OSMIUM_TEST(mul_basic) {
    auto a = Tensor::from_vector({1,2,3,4}, {2,2});
    auto b = Tensor::from_vector({2,3,4,5}, {2,2});
    auto c = ops::mul(a,b);
    CHECK_NEAR(c.data()[0], 2.0f, 1e-6f);
    CHECK_NEAR(c.data()[3], 20.0f, 1e-6f);
}

OSMIUM_TEST(matmul_basic) {
    // [1,2; 3,4] x [5,6; 7,8] = [19,22; 43,50]
    auto a = Tensor::from_vector({1,2,3,4}, {2,2});
    auto b = Tensor::from_vector({5,6,7,8}, {2,2});
    auto c = ops::matmul(a,b);
    CHECK(c.shape()[0] == 2);
    CHECK(c.shape()[1] == 2);
    CHECK_NEAR(c.data()[0], 19.0f, 1e-5f);
    CHECK_NEAR(c.data()[1], 22.0f, 1e-5f);
    CHECK_NEAR(c.data()[2], 43.0f, 1e-5f);
    CHECK_NEAR(c.data()[3], 50.0f, 1e-5f);
}

OSMIUM_TEST(matmul_rectangular) {
    // (2,3) x (3,2) -> (2,2)
    auto a = Tensor::from_vector({1,2,3,4,5,6}, {2,3});
    auto b = Tensor::from_vector({7,8,9,10,11,12}, {3,2});
    auto c = ops::matmul(a,b);
    // row0: 1*7+2*9+3*11 = 7+18+33=58, 1*8+2*10+3*12=8+20+36=64
    // row1: 4*7+5*9+6*11 = 28+45+66=139, 4*8+5*10+6*12=32+50+72=154
    CHECK_NEAR(c.data()[0], 58.0f, 1e-4f);
    CHECK_NEAR(c.data()[1], 64.0f, 1e-4f);
    CHECK_NEAR(c.data()[2], 139.0f, 1e-4f);
    CHECK_NEAR(c.data()[3], 154.0f, 1e-4f);
}

OSMIUM_TEST(relu_basic) {
    auto a = Tensor::from_vector({-1,0,1,2,-3}, {5});
    auto b = ops::relu(a);
    CHECK_NEAR(b.data()[0], 0.0f, 1e-6f);
    CHECK_NEAR(b.data()[1], 0.0f, 1e-6f);
    CHECK_NEAR(b.data()[2], 1.0f, 1e-6f);
    CHECK_NEAR(b.data()[4], 0.0f, 1e-6f);
}

OSMIUM_TEST(softmax_rows_sum_to_one) {
    auto a = Tensor::from_vector({1,2,3, 1,1,1}, {2,3});
    auto s = ops::softmax_last_dim(a);
    float r0 = s.data()[0]+s.data()[1]+s.data()[2];
    float r1 = s.data()[3]+s.data()[4]+s.data()[5];
    CHECK_NEAR(r0, 1.0f, 1e-5f);
    CHECK_NEAR(r1, 1.0f, 1e-5f);
    CHECK(s.data()[2] > s.data()[1]);
    CHECK(s.data()[1] > s.data()[0]);
}

OSMIUM_TEST(cross_entropy_basic) {
    // logits favor class 0 strongly, target is 0 => low loss
    auto logits = Tensor::from_vector({10.0f, 0.0f, 0.0f,  0.0f, 10.0f, 0.0f}, {2,3});
    std::vector<int> targets = {0, 1};
    auto loss = ops::cross_entropy_indices(logits, targets);
    CHECK(loss.numel() == 1);
    CHECK(loss.data()[0] < 0.01f);
}

OSMIUM_TEST(cross_entropy_wrong_target) {
    auto logits = Tensor::from_vector({10.0f, 0.0f, 0.0f}, {1,3});
    std::vector<int> targets = {2};
    auto loss = ops::cross_entropy_indices(logits, targets);
    CHECK(loss.data()[0] > 5.0f);
}

OSMIUM_TEST(transpose_basic) {
    auto a = Tensor::from_vector({1,2,3,4,5,6}, {2,3});
    auto t = ops::transpose(a);
    CHECK(t.shape()[0] == 3);
    CHECK(t.shape()[1] == 2);
    CHECK_NEAR(t.data()[0], 1.0f, 1e-6f); // (0,0)
    CHECK_NEAR(t.data()[1], 4.0f, 1e-6f); // (0,1) was (1,0)
    CHECK_NEAR(t.data()[2], 2.0f, 1e-6f); // (1,0)
}

OSMIUM_TEST(gather_rows_basic) {
    auto w = Tensor::from_vector({1,2,  10,20,  100,200}, {3,2});
    auto g = ops::gather_rows(w, {2,0,1});
    CHECK(g.shape()[0] == 3);
    CHECK(g.shape()[1] == 2);
    CHECK_NEAR(g.data()[0], 100.0f, 1e-6f);
    CHECK_NEAR(g.data()[2], 1.0f, 1e-6f);
    CHECK_NEAR(g.data()[5], 20.0f, 1e-6f);
}

int main() { return osmium_test::run_all("test_ops"); }
