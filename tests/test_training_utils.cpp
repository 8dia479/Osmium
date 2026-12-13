#include "test_common.hpp"
#include "../core/tensor.hpp"
#include "../core/ops.hpp"
#include "../architecture/model.hpp"
#include "../training/optimizer.hpp"
#include "../training/utils.hpp"

using namespace osmium;

OSMIUM_TEST(clip_grad_norm_scales) {
    auto w = Tensor::from_vector({3.0f, 4.0f}, {2,1}, DType::F32, Device::cpu(), true);
    // create grad manually via backward
    auto x = Tensor::from_vector({3.0f, 4.0f}, {1,2});
    auto y = ops::matmul(x, w); // 25
    auto loss = ops::sum(y);
    loss.backward();
    // grad of w is [3,4], norm 5
    std::vector<ParamRef> params = {{"w", w}};
    float norm = clip_grad_norm(params, 1.0f);
    CHECK_NEAR(norm, 5.0f, 1e-4f);
    CHECK_NEAR(w.grad().data()[0], 0.6f, 1e-4f);
    CHECK_NEAR(w.grad().data()[1], 0.8f, 1e-4f);
}

OSMIUM_TEST(detect_nan_inf) {
    auto t = Tensor::from_vector({1.0f, 2.0f, 3.0f}, {3});
    CHECK(tensor_is_finite(t));
    auto bad = Tensor::from_vector({1.0f, std::numeric_limits<float>::quiet_NaN()}, {2});
    CHECK(!tensor_is_finite(bad));
    bool threw = false;
    try { check_tensor_finite(bad, "bad"); } catch (const std::exception&) { threw = true; }
    CHECK(threw);
}

OSMIUM_TEST(training_with_clip_and_nan_guard) {
    TinyMLP model(2, 8, 2, 1234);
    std::vector<ParamRef> params = model.parameters();
    AdamWOptimizer opt(params, 0.05f, 0.9f, 0.999f, 1e-8f, 0.0f);
    std::vector<float> x_data = {0,0, 1,1, 0,1, 1,0};
    std::vector<int> targets = {0,0,1,1};
    float initial_loss = 0.0f, final_loss = 0.0f;
    for (int step=0; step<200; ++step) {
        zero_grad(params);
        Tensor x = Tensor::from_vector(x_data, {4,2});
        Tensor loss = ops::cross_entropy_indices(model.forward(x), targets);
        if (step == 0) initial_loss = loss.data()[0];
        final_loss = loss.data()[0];
        check_tensor_finite(loss, "loss");
        loss.backward();
        float gnorm = clip_grad_norm(params, 5.0f);
        CHECK(std::isfinite(gnorm));
        opt.step();
    }
    CHECK(final_loss < initial_loss);
    CHECK(std::isfinite(final_loss));
}

int main() { return osmium_test::run_all("test_training_utils"); }
