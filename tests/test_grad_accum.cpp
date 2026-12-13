#include "test_common.hpp"
#include "../core/tensor.hpp"
#include "../core/ops.hpp"
#include "../architecture/model.hpp"
#include "../training/optimizer.hpp"
#include "../training/utils.hpp"

using namespace osmium;

OSMIUM_TEST(gradient_accumulation_equivalence_small) {
    // Compare 1 step with full batch vs 2 accumulated microbatches (same data).
    std::vector<float> x_data = {0,0, 1,1, 0,1, 1,0};
    std::vector<int> targets = {0,0,1,1};
    std::vector<float> x0 = {0,0, 1,1};
    std::vector<float> x1 = {0,1, 1,0};
    std::vector<int> t0 = {0,0};
    std::vector<int> t1 = {1,1};

    TinyMLP m_full(2, 8, 2, 777);
    TinyMLP m_acc(2, 8, 2, 777); // same seed
    auto p_full = m_full.parameters();
    auto p_acc = m_acc.parameters();
    SGDOptimizer opt_full(p_full, 0.1f);
    SGDOptimizer opt_acc(p_acc, 0.1f);

    // full batch
    zero_grad(p_full);
    Tensor loss_full = ops::cross_entropy_indices(m_full.forward(Tensor::from_vector(x_data,{4,2})), targets);
    loss_full.backward();
    opt_full.step();

    // accumulated (2 microbatches), scale loss by 1/2
    zero_grad(p_acc);
    Tensor l0 = ops::cross_entropy_indices(m_acc.forward(Tensor::from_vector(x0,{2,2})), t0);
    Tensor l0s = ops::mul_scalar(l0, 0.5f);
    l0s.backward();
    Tensor l1 = ops::cross_entropy_indices(m_acc.forward(Tensor::from_vector(x1,{2,2})), t1);
    Tensor l1s = ops::mul_scalar(l1, 0.5f);
    l1s.backward();
    opt_acc.step();

    // parameters should be close (same effective gradient)
    for (std::size_t i=0;i<p_full.size();++i) {
        for (std::size_t j=0;j<p_full[i].tensor.numel();++j) {
            CHECK_NEAR(p_full[i].tensor.data()[j], p_acc[i].tensor.data()[j], 1e-3f);
        }
    }
}

int main(){ return osmium_test::run_all("test_grad_accum"); }
