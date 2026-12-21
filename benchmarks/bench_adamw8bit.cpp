#include "../core/ops.hpp"
#include "../training/optimizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <vector>

using namespace osmium;
using Clock=std::chrono::steady_clock;

struct Sample { double ms; std::size_t state_bytes; };

static Sample run(bool compressed,std::size_t n,std::size_t steps) {
    std::vector<float> values(n),gradients(n);
    for(std::size_t i=0;i<n;++i) {
        values[i]=0.05f*std::sin(static_cast<float>(i)*0.001f);
        gradients[i]=0.02f*std::cos(static_cast<float>(i)*0.003f);
    }
    Tensor w=Tensor::from_vector(values,{n},DType::F32,Device::cpu(),true);
    std::vector<ParamRef> params{{"w",w}};
    std::unique_ptr<Optimizer> opt;
    AdamW8bitOptimizer* qopt=nullptr;
    if(compressed) {
        auto q=std::make_unique<AdamW8bitOptimizer>(params,1e-3f,0.9f,0.999f,1e-8f,0.01f,256);
        qopt=q.get();opt=std::move(q);
    } else {
        opt=std::make_unique<AdamWOptimizer>(params,1e-3f,0.9f,0.999f,1e-8f,0.01f);
    }
    Tensor seed_loss=ops::sum(w);
    seed_loss.backward();
    opt->zero_grad();
    Tensor g=w.grad();
    const auto start=Clock::now();
    for(std::size_t s=0;s<steps;++s) {
        opt->zero_grad();
        std::copy(gradients.begin(),gradients.end(),g.data());
        opt->step();
    }
    const double elapsed=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    const std::size_t bytes=qopt?qopt->state_bytes():2*n*sizeof(float);
    return {elapsed,bytes};
}

static double median(std::vector<double> x) {
    std::sort(x.begin(),x.end());
    return x[x.size()/2];
}

int main() {
    constexpr std::size_t n=262144,steps=20,repeats=5;
    std::vector<double> fp32_times,q8_times;
    std::size_t fp32_bytes=0,q8_bytes=0;
    for(std::size_t r=0;r<repeats;++r) {
        const Sample fp=run(false,n,steps);
        const Sample q=run(true,n,steps);
        fp32_times.push_back(fp.ms);q8_times.push_back(q.ms);
        fp32_bytes=fp.state_bytes;q8_bytes=q.state_bytes;
    }
    std::cout<<"AdamW optimizer state benchmark (CPU scalar, F32 parameters/gradients/math)\n"
             <<"parameters="<<n<<" steps="<<steps<<" repetitions="<<repeats<<" block=256\n"
             <<"FP32 AdamW state_payload_bytes="<<fp32_bytes<<" median_total_ms="<<median(fp32_times)<<"\n"
             <<"AdamW8bit state_payload_bytes="<<q8_bytes<<" median_total_ms="<<median(q8_times)<<"\n"
             <<"state_reduction_pct="<<(100.0*(1.0-static_cast<double>(q8_bytes)/fp32_bytes))<<"\n";
    return 0;
}
