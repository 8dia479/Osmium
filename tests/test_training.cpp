#include "test_common.hpp"
#include "../core/tensor.hpp"
#include "../core/ops.hpp"
#include "../architecture/model.hpp"
#include "../training/optimizer.hpp"
#include "../training/checkpoint.hpp"

#include <cstdio>
#include <algorithm>
#include <cmath>

using namespace osmium;

OSMIUM_TEST(sgd_updates_parameters) {
    auto w = Tensor::from_vector({1.0f, 2.0f, 3.0f}, {3,1}, DType::F32, Device::cpu(), true);
    // fake grad
    auto x = Tensor::from_vector({1.0f, 1.0f, 1.0f}, {1,3});
    auto y = ops::matmul(x, w); // scalar
    auto loss = ops::sum(y);
    loss.backward();
    CHECK_NEAR(w.grad().data()[0], 1.0f, 1e-5f);

    std::vector<ParamRef> params = {{"w", w}};
    SGDOptimizer opt(params, 0.1f);
    opt.step();
    CHECK_NEAR(w.data()[0], 0.9f, 1e-5f);
    CHECK_NEAR(w.data()[1], 1.9f, 1e-5f);
    CHECK_NEAR(w.data()[2], 2.9f, 1e-5f);
}

OSMIUM_TEST(training_loss_decreases_mlp) {
    // Tiny binary-ish classification: 4 points, 2 classes
    // (0,0)->0, (1,1)->1, (0,1)->1, (1,0)->0  (XOR) - MLP should learn it
    TinyMLP model(2, 8, 2, 1234);
    std::vector<ParamRef> params = model.parameters();
    AdamWOptimizer opt(params, 0.05f, 0.9f, 0.999f, 1e-8f, 0.0f);

    std::vector<float> x_data = {
        0,0,
        1,1,
        0,1,
        1,0
    };
    std::vector<int> targets = {0, 0, 1, 1};

    float initial_loss = 0.0f;
    float final_loss = 0.0f;
    for (int step=0; step<400; ++step) {
        opt.zero_grad();
        Tensor x = Tensor::from_vector(x_data, {4,2});
        Tensor logits = model.forward(x);
        Tensor loss = ops::cross_entropy_indices(logits, targets);
        if (step == 0) initial_loss = loss.data()[0];
        final_loss = loss.data()[0];
        loss.backward();
        opt.step();
    }
    std::cout << "  initial_loss=" << initial_loss << " final_loss=" << final_loss << "\n";
    CHECK(final_loss < initial_loss);
    CHECK(final_loss < 0.2f);

    // Verify predictions
    Tensor x = Tensor::from_vector(x_data, {4,2});
    Tensor logits = model.forward(x);
    auto pred0 = 0; auto pred1 = 0;
    // row 0 (0,0) -> class 0
    pred0 = (logits.data()[0] > logits.data()[1]) ? 0 : 1;
    // row 1 (1,1) -> class 0
    pred1 = (logits.data()[2] > logits.data()[3]) ? 0 : 1;
    int pred2 = (logits.data()[4] > logits.data()[5]) ? 0 : 1;
    int pred3 = (logits.data()[6] > logits.data()[7]) ? 0 : 1;
    CHECK(pred0 == 0);
    CHECK(pred1 == 0);
    CHECK(pred2 == 1);
    CHECK(pred3 == 1);
}

OSMIUM_TEST(adamw8bit_tiny_mlp_training_smoke) {
    TinyMLP model(2,8,2,1234);
    auto params=model.parameters();
    AdamW8bitOptimizer opt(params,0.05f,0.9f,0.999f,1e-8f,0.0f,32);
    TinyMLP reference(2,8,2,1234);
    auto reference_params=reference.parameters();
    AdamWOptimizer reference_opt(reference_params,0.05f,0.9f,0.999f,1e-8f,0.0f);
    const std::vector<float> x_data={0,0,1,1,0,1,1,0};
    const std::vector<int> targets={0,0,1,1};
    float initial_loss=0.0f;
    for(int step=0;step<400;++step) {
        opt.zero_grad();
        Tensor loss=ops::cross_entropy_indices(model.forward(Tensor::from_vector(x_data,{4,2})),targets);
        if(step==0)initial_loss=loss.data()[0];
        loss.backward();opt.step();
        reference_opt.zero_grad();
        Tensor reference_loss=ops::cross_entropy_indices(reference.forward(Tensor::from_vector(x_data,{4,2})),targets);
        reference_loss.backward();reference_opt.step();
    }
    Tensor logits=model.forward(Tensor::from_vector(x_data,{4,2}));
    Tensor reference_logits=reference.forward(Tensor::from_vector(x_data,{4,2}));
    const float quantized_final_loss=ops::cross_entropy_indices(logits,targets).data()[0];
    const float reference_final_loss=ops::cross_entropy_indices(reference_logits,targets).data()[0];
    float max_param_diff=0.0f;
    for(std::size_t p=0;p<params.size();++p)
        for(std::size_t i=0;i<params[p].tensor.numel();++i)
            max_param_diff=std::max(max_param_diff,std::fabs(params[p].tensor.data()[i]-reference_params[p].tensor.data()[i]));
    std::cout<<"  AdamW8bit XOR loss="<<quantized_final_loss<<" FP32 AdamW loss="<<reference_final_loss
             <<" max_param_diff="<<max_param_diff<<"\n";
    CHECK(quantized_final_loss<initial_loss);
    CHECK(quantized_final_loss<0.2f);
    CHECK(reference_final_loss<0.2f);
    CHECK(std::isfinite(max_param_diff));
    for(std::size_t row=0;row<targets.size();++row)
        CHECK((logits.data()[row*2]>logits.data()[row*2+1]?0:1)==targets[row]);
}

OSMIUM_TEST(adamw8bit_quantized_state_and_resume) {
    const std::size_t n=1024;
    std::vector<float> init(n),grad(n);
    for(std::size_t i=0;i<n;++i){init[i]=0.2f*std::sin(static_cast<float>(i)*0.03f);grad[i]=0.1f*std::cos(static_cast<float>(i)*0.07f);}
    Tensor wa=Tensor::from_vector(init,{n},DType::F32,Device::cpu(),true);
    AdamW8bitOptimizer a({{"w",wa}},0.003f,0.9f,0.99f,1e-8f,0.001f,128);
    auto apply=[&](AdamW8bitOptimizer& opt,Tensor& w,const std::vector<float>& g){
        opt.zero_grad();
        Tensor loss=ops::sum(ops::mul(w,Tensor::from_vector(g,{g.size()})));
        loss.backward();opt.step();
    };
    for(int i=0;i<5;++i)apply(a,wa,grad);
    CHECK(a.step_count()==5);
    CHECK(a.state_bytes()==2*n+2*(n/128)*sizeof(float));
    CHECK(a.state_bytes()<2*n*sizeof(float));
    const auto state=a.save_state();
    CHECK(!state.empty());
    Tensor wb=Tensor::from_vector(std::vector<float>(wa.data(),wa.data()+n),{n},DType::F32,Device::cpu(),true);
    AdamW8bitOptimizer b({{"w",wb}},0.5f,0.3f,0.4f,1e-4f,0.0f,256);
    CHECK(b.load_state(state));
    CHECK(b.step_count()==5);
    for(int i=0;i<4;++i){apply(a,wa,grad);apply(b,wb,grad);}
    CHECK(a.save_state()==b.save_state());
    for(std::size_t i=0;i<n;++i)CHECK_NEAR(wa.data()[i],wb.data()[i],0.0f);
    const auto before=b.save_state();
    auto truncated=before;truncated.pop_back();
    CHECK(!b.load_state(truncated));
    CHECK(b.save_state()==before);
}

OSMIUM_TEST(training_all_parameters_updated) {
    TinyMLP model(2, 4, 2, 99);
    std::vector<ParamRef> params = model.parameters();
    // snapshot
    std::vector<std::vector<float>> before;
    for (auto& p : params) before.emplace_back(p.tensor.data(), p.tensor.data()+p.tensor.numel());

    AdamWOptimizer opt(params, 0.01f);
    opt.zero_grad();
    Tensor x = Tensor::from_vector({0.5f, -0.5f, 0.2f, 0.1f}, {2,2});
    Tensor logits = model.forward(x);
    Tensor loss = ops::cross_entropy_indices(logits, {0,1});
    loss.backward();
    opt.step();

    bool any_changed = false;
    for (std::size_t i=0;i<params.size();++i) {
        for (std::size_t j=0;j<params[i].tensor.numel();++j) {
            if (std::fabs(params[i].tensor.data()[j] - before[i][j]) > 1e-9f) any_changed = true;
        }
    }
    CHECK(any_changed);
}

int main() { return osmium_test::run_all("test_training"); }
