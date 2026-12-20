#include "../architecture/model.hpp"
#include "../core/quant.hpp"
#include "../data/tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace osmium;

struct Metrics {
    double sqerr=0.0;
    double ce=0.0;
    float max_abs=0.0f;
    std::size_t logits=0;
    std::size_t correct=0;
    std::size_t tokens=0;
};

static Tensor hidden_for(OsmiumTinyGLRModel& model,const std::vector<int>& ids) {
    NoGradGuard guard;
    Tensor h=ops::gather_rows(model.embed,ids);
    for(auto& block:model.blocks) h=block->forward(h);
    return ops::rms_norm(h,model.final_norm,model.cfg.eps);
}

static void accumulate(Metrics& m,const Tensor& reference,const Tensor& candidate,const std::vector<int>& target) {
    const std::size_t vocab=reference.shape()[1];
    for(std::size_t i=0;i<reference.numel();++i) {
        const double d=static_cast<double>(reference.data()[i])-candidate.data()[i];
        m.sqerr+=d*d;
        m.max_abs=std::max(m.max_abs,static_cast<float>(std::fabs(d)));
    }
    m.logits+=reference.numel();
    Tensor loss=ops::cross_entropy_indices(candidate,target);
    m.ce+=static_cast<double>(loss.data()[0])*target.size();
    for(std::size_t r=0;r<target.size();++r) {
        std::size_t best=0;
        for(std::size_t c=1;c<vocab;++c)
            if(candidate.data()[r*vocab+c]>candidate.data()[r*vocab+best])best=c;
        if(static_cast<int>(best)==target[r])++m.correct;
    }
    m.tokens+=target.size();
}

static double evaluate(OsmiumTinyGLRModel& model,const std::vector<int>& ids,std::size_t train_end,
                       const QuantizedLinear* quant_head,Metrics& metrics) {
    NoGradGuard guard;
    const std::size_t seq=model.cfg.seq_len;
    std::size_t windows=0;
    for(std::size_t start=train_end;start+seq<ids.size();start+=seq) {
        std::vector<int> input(ids.begin()+start,ids.begin()+start+seq);
        std::vector<int> target(ids.begin()+start+1,ids.begin()+start+seq+1);
        Tensor h=hidden_for(model,input);
        Tensor reference=ops::matmul(h,model.lm_head);
        Tensor candidate=quant_head?quant_head->forward(h):reference;
        accumulate(metrics,reference,candidate,target);
        ++windows;
    }
    return windows?static_cast<double>(metrics.ce)/metrics.tokens:0.0;
}

int main() {
    std::string corpus;
    const std::string chunk="osmium learns from local text. the cpu trains a small model. ";
    for(int i=0;i<80;++i)corpus+=chunk;
    CharTokenizer tokenizer(corpus);
    const std::vector<int> ids=tokenizer.encode(corpus);
    GLRConfig cfg; cfg.vocab_size=tokenizer.vocab_size(); cfg.dim=32; cfg.hidden_dim=64; cfg.num_layers=2; cfg.seq_len=16;
    OsmiumTinyGLRModel model(cfg);
    auto params=model.parameters();
    AdamWOptimizer optimizer(params,0.01f,0.9f,0.999f,1e-8f,0.001f);
    const std::size_t train_end=ids.size()*8/10;
    const std::size_t seq=cfg.seq_len;
    if(train_end<=seq+1 || train_end+seq>=ids.size())return 2;
    const std::size_t steps=120;
    for(std::size_t step=0;step<steps;++step) {
        const std::size_t start=(step*seq)%(train_end-seq-1);
        std::vector<int> input(ids.begin()+start,ids.begin()+start+seq);
        std::vector<int> target(ids.begin()+start+1,ids.begin()+start+seq+1);
        optimizer.zero_grad();
        Tensor loss=ops::cross_entropy_indices(model.forward_tokens(input),target);
        loss.backward();
        optimizer.step();
    }

    Metrics base;
    const double fp32_ce=evaluate(model,ids,train_end,nullptr,base);
    const std::size_t head_fp32_bytes=model.lm_head.numel()*sizeof(float);
    const QuantType types[]={QuantType::INT8_PER_TENSOR,QuantType::INT8_PER_CHANNEL,QuantType::INT4_PER_TENSOR};
    const char* names[]={"int8_per_tensor","int8_per_output_channel","int4_packed"};
    std::cout << "=== trained tiny GLR output-head quantization (CPU reference) ===\n"
              << "model vocab="<<cfg.vocab_size<<" dim="<<cfg.dim<<" hidden="<<cfg.hidden_dim<<" layers="<<cfg.num_layers
              <<" train_steps="<<steps<<" train_tokens="<<train_end<<" eval_tokens="<<base.tokens<<"\n"
              << "Only lm_head weights are quantized; embedding/recurrent blocks/norms/activations stay FP32. Eval is a tiny contiguous held-out tail; not a quality benchmark.\n"
              << "format\thead_weight_B\thead_MSE_vs_FP32_logits\thead_max_abs\tCE\tPPL\ttop1_correct\n"
              << "fp32\t"<<head_fp32_bytes<<"\t0\t0\t"<<std::fixed<<std::setprecision(6)<<fp32_ce
              <<'\t'<<std::exp(fp32_ce)<<'\t'<<base.correct<<'/'<<base.tokens<<"\n";
    for(std::size_t i=0;i<3;++i) {
        QuantizedLinear head=QuantizedLinear::from_linear(model.lm_head,Tensor(),types[i]);
        Metrics m;
        const double ce=evaluate(model,ids,train_end,&head,m);
        const double mse=m.logits?m.sqerr/m.logits:0.0;
        std::cout<<names[i]<<'\t'<<head.weight_bytes()<<'\t'<<std::scientific<<mse<<'\t'<<m.max_abs
                 <<'\t'<<std::fixed<<std::setprecision(6)<<ce<<'\t'<<std::exp(ce)
                 <<'\t'<<m.correct<<'/'<<m.tokens<<"\n";
    }
    std::cout<<"NOTE: CPU-only tiny character model; one projection layer quantized. No whole-model quality, generation, speed, or GPU claim.\n";
    return 0;
}
