#include "test_common.hpp"
#include "../core/tensor.hpp"
#include "../core/ops.hpp"
#include "../architecture/model.hpp"
#include "../training/checkpointing.hpp"
#include "../training/optimizer.hpp"
#include "../training/utils.hpp"
#include "../memory/allocator.hpp"

using namespace osmium;

OSMIUM_TEST(checkpointed_matmul_matches_normal) {
    auto a = Tensor::from_vector({1,2,3,4,5,6}, {2,3}, DType::F32, Device::cpu(), true);
    auto b = Tensor::from_vector({1,0,0,1,1,1}, {3,2}, DType::F32, Device::cpu(), true);
    auto c = ops::matmul(a,b);
    auto loss = ops::sum(c);
    loss.backward();
    auto ga = std::vector<float>(a.grad().data(), a.grad().data()+a.grad().numel());
    auto gb = std::vector<float>(b.grad().data(), b.grad().data()+b.grad().numel());

    auto a2 = Tensor::from_vector({1,2,3,4,5,6}, {2,3}, DType::F32, Device::cpu(), true);
    auto b2 = Tensor::from_vector({1,0,0,1,1,1}, {3,2}, DType::F32, Device::cpu(), true);
    Tensor out = checkpointed([&](const std::vector<Tensor>& ins) {
        return ops::matmul(ins[0], ins[1]);
    }, {a2,b2});
    auto loss2 = ops::sum(out);
    loss2.backward();
    for (size_t i=0;i<ga.size();++i) CHECK_NEAR(a2.grad().data()[i], ga[i], 1e-4f);
    for (size_t i=0;i<gb.size();++i) CHECK_NEAR(b2.grad().data()[i], gb[i], 1e-4f);
}

OSMIUM_TEST(checkpointed_mlp_training) {
    // Train with checkpointed forward segments; loss should decrease.
    TinyMLP model(2, 8, 2, 123);
    auto params = model.parameters();
    AdamWOptimizer opt(params, 0.05f, 0.9f, 0.999f, 1e-8f, 0.0f);
    std::vector<float> x_data = {0,0, 1,1, 0,1, 1,0};
    std::vector<int> targets = {0,0,1,1};
    float first=0,last=0;
    for (int step=0; step<200; ++step) {
        zero_grad(params);
        Tensor x = Tensor::from_vector(x_data, {4,2});
        // checkpoint the first linear+relu as a segment
        Tensor h = checkpointed([&](const std::vector<Tensor>& ins){
            Tensor y = model.fc1.forward(ins[0]);
            return ops::relu(y);
        }, {x});
        Tensor logits = model.fc2.forward(h);
        Tensor loss = ops::cross_entropy_indices(logits, targets);
        if (step==0) first = loss.data()[0];
        last = loss.data()[0];
        loss.backward();
        opt.step();
    }
    CHECK(last < first);
    CHECK(last < 0.2f);
}


OSMIUM_TEST(checkpointed_stacked_blocks_match_normal) {
    // Two GLR blocks stacked: checkpoint each block. Gradients must match normal.
    GLRConfig cfg; cfg.vocab_size=16; cfg.dim=16; cfg.hidden_dim=32; cfg.num_layers=2; cfg.seq_len=4;
    OsmiumTinyGLRModel model_normal(cfg);
    OsmiumTinyGLRModel model_ckpt(cfg);
    // copy weights
    auto pn = model_normal.parameters();
    auto pc = model_ckpt.parameters();
    CHECK(pn.size() == pc.size());
    for (size_t i=0;i<pn.size();++i) {
        CHECK(pn[i].tensor.numel() == pc[i].tensor.numel());
        std::copy(pn[i].tensor.data(), pn[i].tensor.data()+pn[i].tensor.numel(), pc[i].tensor.data());
    }

    std::vector<int> tokens = {1,2,3,4};
    std::vector<int> tgt = {2,3,4,5};
    Tensor target = Tensor::zeros({4, cfg.vocab_size});
    for (size_t i=0;i<4;++i) target.data()[i*cfg.vocab_size + tgt[i]] = 1.0f;

    // normal
    zero_grad(pn);
    Tensor logits_n = model_normal.forward_tokens(tokens);
    Tensor loss_n = ops::cross_entropy(logits_n, target);
    loss_n.backward();

    // checkpointed block-by-block
    zero_grad(pc);
    Tensor x = ops::gather_rows(model_ckpt.embed, tokens);
    for (size_t i=0;i<model_ckpt.blocks.size();++i) {
        auto blk = model_ckpt.blocks[i].get();
        x = checkpointed([blk](const std::vector<Tensor>& ins){ return blk->forward(ins[0]); }, {x});
    }
    x = ops::rms_norm(x, model_ckpt.final_norm, cfg.eps);
    Tensor logits_c = ops::matmul(x, model_ckpt.lm_head);
    Tensor loss_c = ops::cross_entropy(logits_c, target);
    loss_c.backward();

    CHECK_NEAR(loss_n.data()[0], loss_c.data()[0], 1e-4f);
    float max_diff = 0.0f;
    for (size_t i=0;i<pn.size();++i) {
        if (!pn[i].tensor.has_grad() || !pc[i].tensor.has_grad()) continue;
        for (size_t j=0;j<pn[i].tensor.numel();++j) {
            float d = std::abs(pn[i].tensor.grad().data()[j] - pc[i].tensor.grad().data()[j]);
            if (d > max_diff) max_diff = d;
        }
    }
    std::cout << "  stacked block checkpoint grad max_diff=" << max_diff << " loss_n=" << loss_n.data()[0] << " loss_c=" << loss_c.data()[0] << "\n";
    CHECK(max_diff < 1e-3f);
}

int main(){ return osmium_test::run_all("test_checkpointing"); }

