#include "test_common.hpp"
#include "../core/tensor.hpp"
#include "../core/ops.hpp"
#include "../architecture/model.hpp"
#include "../training/optimizer.hpp"

#include <iostream>
#include <vector>
#include <cmath>

using namespace osmium;

OSMIUM_TEST(glr_block_forward_shape) {
    GLRBlock block(16, 32, 1e-5f, 42);
    Tensor x = Tensor::randn({8, 16}, 0.0f, 1.0f, 7);
    Tensor y = block.forward(x);
    CHECK(y.shape().size() == 2);
    CHECK(y.shape()[0] == 8);
    CHECK(y.shape()[1] == 16);
    // outputs should be finite
    for (std::size_t i=0;i<y.numel();++i) {
        CHECK(std::isfinite(y.data()[i]));
    }
}

OSMIUM_TEST(glr_block_backward_has_grads) {
    GLRBlock block(8, 16, 1e-5f, 42);
    Tensor x = Tensor::randn({4, 8}, 0.0f, 1.0f, 7);
    Tensor y = block.forward(x);
    Tensor loss = ops::mean(y);
    loss.backward();
    auto params = block.parameters();
    bool any_nonzero = false;
    for (auto& p : params) {
        CHECK(p.tensor.has_grad());
        for (std::size_t i=0;i<p.tensor.numel();++i) {
            if (std::fabs(p.tensor.grad().data()[i]) > 1e-12f) any_nonzero = true;
        }
    }
    CHECK(any_nonzero);
}

OSMIUM_TEST(glr_parameter_count_matches_allocated_model) {
    GLRConfig cfg;
    cfg.vocab_size = 23; cfg.dim = 12; cfg.hidden_dim = 29; cfg.num_layers = 3;
    std::size_t estimate = glr_model_parameter_count(cfg);
    OsmiumTinyGLRModel model(cfg);
    std::size_t actual = 0;
    for (const auto& p : model.parameters()) actual += p.tensor.numel();
    CHECK(estimate == actual);
    std::cout << "  GLR exact parameter count=" << estimate << "\n";
}

OSMIUM_TEST(glr_tiny_lm_forward_and_train_step) {
    GLRConfig cfg;
    cfg.vocab_size = 16;
    cfg.dim = 16;
    cfg.hidden_dim = 32;
    cfg.num_layers = 1;
    cfg.seq_len = 4;
    OsmiumTinyGLRModel model(cfg);
    std::vector<int> tokens = {1,2,3,4};
    Tensor logits = model.forward_tokens(tokens);
    CHECK(logits.shape()[0] == 4);
    CHECK(logits.shape()[1] == 16);

    // Train a few steps on a trivial repeating pattern: 1->2,2->3,3->4,4->1
    auto params = model.parameters();
    AdamWOptimizer opt(params, 0.01f, 0.9f, 0.999f, 1e-8f, 0.0f);
    std::vector<int> input  = {1,2,3,4};
    std::vector<int> target = {2,3,4,1};
    float initial = 0.0f, final_loss = 0.0f;
    for (int step=0; step<120; ++step) {
        opt.zero_grad();
        Tensor logits2 = model.forward_tokens(input);
        Tensor loss = ops::cross_entropy_indices(logits2, target);
        if (step == 0) initial = loss.data()[0];
        final_loss = loss.data()[0];
        loss.backward();
        opt.step();
    }
    std::cout << "  GLR tiny LM initial_loss=" << initial << " final_loss=" << final_loss << "\n";
    CHECK(final_loss < initial);
}

int main() { return osmium_test::run_all("test_glr"); }
