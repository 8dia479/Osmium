#include "test_common.hpp"
#include "../core/tensor.hpp"
#include "../core/ops.hpp"
#include "../architecture/model.hpp"

using namespace osmium;

static float loss_scalar_matmul(const std::vector<float>& a_data, const std::vector<float>& b_data) {
    auto a = Tensor::from_vector(a_data, {2,2});
    auto b = Tensor::from_vector(b_data, {2,2});
    auto c = ops::matmul(a,b);
    auto s = ops::sum(c);
    return s.data()[0];
}

OSMIUM_TEST(autograd_matmul_grad) {
    auto a = Tensor::from_vector({1,2,3,4}, {2,2}, DType::F32, Device::cpu(), true);
    auto b = Tensor::from_vector({5,6,7,8}, {2,2}, DType::F32, Device::cpu(), true);
    auto c = ops::matmul(a,b);
    auto loss = ops::sum(c);
    loss.backward();

    CHECK(a.has_grad());
    CHECK(b.has_grad());
    // d(sum(A*B))/dA = ones(2,2) * B^T = [[5+6,7+8],[5+6,7+8]] = [[11,15],[11,15]]
    CHECK_NEAR(a.grad().data()[0], 11.0f, 1e-4f);
    CHECK_NEAR(a.grad().data()[1], 15.0f, 1e-4f);
    CHECK_NEAR(a.grad().data()[2], 11.0f, 1e-4f);
    CHECK_NEAR(a.grad().data()[3], 15.0f, 1e-4f);
    // d(sum(A*B))/dB = A^T * ones(2,2) = [[1+3,1+3],[2+4,2+4]] = [[4,4],[6,6]]
    CHECK_NEAR(b.grad().data()[0], 4.0f, 1e-4f);
    CHECK_NEAR(b.grad().data()[1], 4.0f, 1e-4f);
    CHECK_NEAR(b.grad().data()[2], 6.0f, 1e-4f);
    CHECK_NEAR(b.grad().data()[3], 6.0f, 1e-4f);
}

OSMIUM_TEST(autograd_numerical_grad_matmul) {
    // Numerical gradient check for matmul+sum
    std::vector<float> a_data = {1.0f, 2.0f, -1.0f, 0.5f};
    std::vector<float> b_data = {0.5f, -1.0f, 2.0f, 3.0f};
    float eps = 1e-3f;

    auto a = Tensor::from_vector(a_data, {2,2}, DType::F32, Device::cpu(), true);
    auto b = Tensor::from_vector(b_data, {2,2}, DType::F32, Device::cpu(), true);
    auto loss = ops::sum(ops::matmul(a,b));
    loss.backward();

    for (std::size_t i=0;i<a_data.size();++i) {
        std::vector<float> ap = a_data, am = a_data;
        ap[i] += eps; am[i] -= eps;
        float num = (loss_scalar_matmul(ap,b_data) - loss_scalar_matmul(am,b_data)) / (2*eps);
        CHECK_NEAR(a.grad().data()[i], num, 1e-2f);
    }
    for (std::size_t i=0;i<b_data.size();++i) {
        std::vector<float> bp = b_data, bm = b_data;
        bp[i] += eps; bm[i] -= eps;
        float num = (loss_scalar_matmul(a_data,bp) - loss_scalar_matmul(a_data,bm)) / (2*eps);
        CHECK_NEAR(b.grad().data()[i], num, 1e-2f);
    }
}

OSMIUM_TEST(autograd_relu_grad) {
    auto a = Tensor::from_vector({-1.0f, 2.0f, 0.0f, -0.5f, 3.0f}, {1,5}, DType::F32, Device::cpu(), true);
    auto b = ops::relu(a);
    auto loss = ops::sum(b);
    loss.backward();
    CHECK_NEAR(a.grad().data()[0], 0.0f, 1e-6f);
    CHECK_NEAR(a.grad().data()[1], 1.0f, 1e-6f);
    CHECK_NEAR(a.grad().data()[2], 0.0f, 1e-6f); // at 0, derivative is 0 in our impl
    CHECK_NEAR(a.grad().data()[3], 0.0f, 1e-6f);
    CHECK_NEAR(a.grad().data()[4], 1.0f, 1e-6f);
}

OSMIUM_TEST(autograd_chain_rule) {
    // y = relu(x * w), loss = sum(y)
    auto x = Tensor::from_vector({1.0f, -2.0f, 3.0f}, {1,3}, DType::F32, Device::cpu(), false);
    auto w = Tensor::from_vector({2.0f, 1.0f, -1.0f}, {3,1}, DType::F32, Device::cpu(), true);
    // x*w = [1*2 + (-2)*1 + 3*(-1)] = [ -3 ]
    auto y = ops::matmul(x,w); // (1,1)
    auto r = ops::relu(y);
    auto loss = ops::sum(r);
    loss.backward();
    // relu(-3) = 0, grad should be 0
    CHECK_NEAR(w.grad().data()[0], 0.0f, 1e-5f);
    CHECK_NEAR(w.grad().data()[1], 0.0f, 1e-5f);
    CHECK_NEAR(w.grad().data()[2], 0.0f, 1e-5f);
}

OSMIUM_TEST(autograd_cross_entropy_numerical) {
    std::vector<float> logits_data = {0.2f, -0.1f, 0.5f, 1.0f, -0.5f, 0.1f}; // (2,3)
    std::vector<int> targets = {2, 0};
    float eps = 1e-3f;

    auto logits = Tensor::from_vector(logits_data, {2,3}, DType::F32, Device::cpu(), true);
    auto loss = ops::cross_entropy_indices(logits, targets);
    loss.backward();

    for (std::size_t i=0;i<logits_data.size();++i) {
        std::vector<float> lp = logits_data, lm = logits_data;
        lp[i] += eps; lm[i] -= eps;
        auto lplus = ops::cross_entropy_indices(Tensor::from_vector(lp,{2,3}), targets);
        auto lminus = ops::cross_entropy_indices(Tensor::from_vector(lm,{2,3}), targets);
        float num = (lplus.data()[0] - lminus.data()[0]) / (2*eps);
        CHECK_NEAR(logits.grad().data()[i], num, 1e-2f);
    }
}

OSMIUM_TEST(autograd_mlp_backward) {
    TinyMLP model(2, 4, 2, 77);
    auto x = Tensor::from_vector({1.0f, 0.0f}, {1,2});
    auto logits = model.forward(x);
    auto loss = ops::cross_entropy_indices(logits, {1});
    loss.backward();
    // At least some gradients should be non-zero.
    auto params = model.parameters();
    bool any_nonzero = false;
    for (auto& p : params) {
        CHECK(p.tensor.has_grad());
        for (std::size_t i=0;i<p.tensor.numel();++i) if (std::fabs(p.tensor.grad().data()[i]) > 1e-9f) any_nonzero = true;
    }
    CHECK(any_nonzero);
}

int main() { return osmium_test::run_all("test_autograd"); }
