#include "../architecture/model.hpp"
#include "../core/quant.hpp"
#include "../training/optimizer.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace osmium;

static float mse(const Tensor& a,const Tensor& b) {
    double sum=0;
    for(std::size_t i=0;i<a.numel();++i) {
        const double d=static_cast<double>(a.data()[i])-b.data()[i];
        sum+=d*d;
    }
    return a.numel()?static_cast<float>(sum/a.numel()):0.0f;
}
static float max_error(const Tensor& a,const Tensor& b) {
    float e=0;
    for(std::size_t i=0;i<a.numel();++i)e=std::max(e,std::fabs(a.data()[i]-b.data()[i]));
    return e;
}
static std::size_t correct(const Tensor& logits,const std::vector<int>& y) {
    std::size_t n=0;
    for(std::size_t r=0;r<y.size();++r) {
        int best=0;
        for(int c=1;c<2;++c) if(logits.data()[r*2+c]>logits.data()[r*2+best]) best=c;
        if(best==y[r])++n;
    }
    return n;
}

int main() {
    const std::vector<float> xv={0,0,1,1,0,1,1,0};
    const std::vector<int> y={0,0,1,1};
    Tensor x=Tensor::from_vector(xv,{4,2});
    TinyMLP model(2,8,2,42);
    auto params=model.parameters();
    AdamWOptimizer opt(params,0.03f);
    for(int step=0;step<400;++step) {
        opt.zero_grad();
        Tensor loss=ops::cross_entropy_indices(model.forward(x),y);
        loss.backward();
        opt.step();
    }
    const Tensor reference=model.forward(x);
    const QuantType types[]={QuantType::INT8_PER_TENSOR,QuantType::INT8_PER_CHANNEL,QuantType::INT4_PER_TENSOR};
    const char* names[]={"int8_per_tensor","int8_per_output_channel","int4_packed"};
    std::cout << "=== trained TinyMLP quantized-output comparison (CPU reference) ===\n"
              << "task=4-example XOR; train_steps=400; validation uses same four cases (not independent/generalization evidence)\n"
              << "quantizes linear weights; biases remain F32; activation dynamically quantized per tensor; quantized compute is inference-only; output F32\n"
              << "format\tweight_bytes\tlogits_MSE\tlogits_max_abs\tcorrect/4\n";
    std::cout << "fp32\t" << (params[0].tensor.numel()+params[2].tensor.numel())*sizeof(float)+
                                  (params[1].tensor.numel()+params[3].tensor.numel())*sizeof(float)
              << "\t0\t0\t" << correct(reference,y) << "/4\n";
    for(std::size_t t=0;t<3;++t) {
        QuantizedLinear q1=QuantizedLinear::from_linear(model.fc1.weight,model.fc1.bias,types[t]);
        QuantizedLinear q2=QuantizedLinear::from_linear(model.fc2.weight,model.fc2.bias,types[t]);
        Tensor hidden=ops::relu(q1.forward(x));
        Tensor output=q2.forward(hidden);
        std::cout << names[t] << '\t' << q1.weight_bytes()+q2.weight_bytes()
                  << '\t' << std::scientific << mse(reference,output)
                  << '\t' << max_error(reference,output)
                  << '\t' << correct(output,y) << "/4\n";
    }
    std::cout << "NOTE: Tiny trained MLP only; does not imply language-model quality, large-model throughput, or GPU performance.\n";
    return 0;
}
