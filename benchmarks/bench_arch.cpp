#include "../architecture/model.hpp"
#include "../architecture/arch_compare.hpp"
#include "../core/ops.hpp"
#include "../core/tensor.hpp"
#include "../training/optimizer.hpp"
#include "../memory/allocator.hpp"
#include "../core/backend.hpp"
#include <chrono>
#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
#include <functional>
#include <cmath>

using namespace osmium;
using Clock = std::chrono::high_resolution_clock;

static double ms_since(Clock::time_point a, Clock::time_point b){ return std::chrono::duration<double,std::milli>(b-a).count(); }

static std::vector<int> random_tokens(std::size_t n, std::size_t vocab, uint64_t seed){
    std::mt19937 rng((unsigned)seed); std::uniform_int_distribution<int> d(0,(int)vocab-1);
    std::vector<int> t(n); for(auto& v:t) v=d(rng); return t;
}

static std::size_t count_params(const std::vector<ParamRef>& ps){ std::size_t n=0; for(auto& p:ps) n+=p.tensor.numel(); return n; }

static Tensor one_hot(const std::vector<int>& tokens, std::size_t vocab) {
    Tensor t = Tensor::zeros({tokens.size(), vocab});
    for (size_t i=0;i<tokens.size();++i) t.data()[i*vocab + (tokens[i] % (int)vocab)] = 1.0f;
    return t;
}

template <typename ModelT>
static float eval_val_loss(ModelT& model, const std::vector<int>& data, std::size_t vocab, std::size_t seq_len) {
    std::size_t n = 0; double sum = 0.0;
    std::size_t start0 = data.size() / 2;
    for (std::size_t start = start0; start + seq_len + 1 < data.size(); start += seq_len) {
        std::vector<int> in(data.begin()+start, data.begin()+start+seq_len);
        std::vector<int> tgt(data.begin()+start+1, data.begin()+start+1+seq_len);
        Tensor logits = model.forward_tokens(in);
        Tensor loss = ops::cross_entropy(logits, one_hot(tgt, vocab));
        sum += loss.data()[0]; n++;
        if (n >= 20) break;
    }
    return n ? (float)(sum / n) : 0.0f;
}

struct BenchResult {
    std::string name;
    std::size_t params=0;
    double train_ms=0;
    double infer_ms=0;
    std::size_t peak_mem=0;
    float final_train_loss=0;
    float val_loss=0;
    double tokens_per_sec=0;
};

template <typename ModelT>
static BenchResult bench_model(const std::string& name, ModelT& model, const ArchConfig& cfg, const std::vector<int>& train_data, const std::vector<int>& val_data, int steps){
    BenchResult m; m.name=name;
    auto params=model.parameters(); m.params=count_params(params);
    AdamWOptimizer opt(params, 1e-3f);
    std::size_t seq=cfg.seq_len;
    auto t0=Clock::now();
    for(int step=0; step<steps; ++step){
        std::size_t start = (step * seq) % (train_data.size()-seq-1);
        std::vector<int> in(train_data.begin()+start, train_data.begin()+start+seq);
        std::vector<int> tgt(train_data.begin()+start+1, train_data.begin()+start+1+seq);
        Tensor target = one_hot(tgt, cfg.vocab_size);
        opt.zero_grad();
        Tensor logits = model.forward_tokens(in);
        Tensor loss = ops::cross_entropy(logits, target);
        loss.backward();
        opt.step();
        m.final_train_loss = loss.data()[0];
    }
    auto t1=Clock::now();
    m.train_ms = ms_since(t0,t1);
    m.tokens_per_sec = (double)(steps * (int)seq) / (m.train_ms/1000.0);

    // validation loss (no_grad)
    {
        NoGradGuard ng;
        m.val_loss = eval_val_loss(model, val_data, cfg.vocab_size, cfg.seq_len);
    }

    // inference
    auto in = random_tokens(cfg.seq_len, cfg.vocab_size, 7);
    NoGradGuard ng;
    auto ti0=Clock::now();
    for(int i=0;i<50;++i){ Tensor logits=model.forward_tokens(in); (void)logits.data()[0]; }
    auto ti1=Clock::now();
    m.infer_ms = ms_since(ti0,ti1)/50.0;
    m.peak_mem = MemoryManager::instance().stats().peak_bytes;
    return m;
}

static void print_result(const BenchResult& r) {
    std::cout << r.name
              << ": params="<<r.params
              << " train_ms="<<r.train_ms
              << " tok/s="<<r.tokens_per_sec
              << " infer_ms="<<r.infer_ms
              << " peak_mem="<<r.peak_mem
              << " train_loss="<<r.final_train_loss
              << " val_loss="<<r.val_loss
              << "\n";
}

template <typename ModelFactory>
static void bench_context_scaling(const std::string& name, ModelFactory factory, std::size_t vocab, std::size_t dim, std::size_t hidden, std::size_t layers) {
    std::cout << "  " << name << " context scaling (dim="<<dim<<" layers="<<layers<<"):\n";
    for (std::size_t seq : {8u, 16u, 32u, 64u}) {
        ArchConfig cfg; cfg.vocab_size=vocab; cfg.dim=dim; cfg.hidden_dim=hidden; cfg.num_layers=layers; cfg.seq_len=seq;
        auto data = random_tokens(seq*4, vocab, 123);
        MemoryManager::instance().reset_stats();
        auto model = factory(cfg);
        auto params = model->parameters();
        AdamWOptimizer opt(params, 1e-3f);
        std::vector<int> in(data.begin(), data.begin()+seq);
        std::vector<int> tgt(data.begin()+1, data.begin()+1+seq);
        Tensor target = one_hot(tgt, vocab);
        auto t0=Clock::now();
        for(int rep=0; rep<10; ++rep) {
            opt.zero_grad();
            Tensor logits = model->forward_tokens(in);
            Tensor loss = ops::cross_entropy(logits, target);
            loss.backward();
            opt.step();
        }
        auto t1=Clock::now();
        std::size_t peak = MemoryManager::instance().stats().peak_bytes;
        std::cout << "    seq="<<seq<<" step_ms="<<ms_since(t0,t1)/10.0<<" peak_bytes="<<peak<<"\n";
    }
}

static void bench_transformer_checkpointing() {
    std::cout << "\n== TransformerLite activation checkpointing (CPU tracked Tensor memory) ==\n";
    for(bool checkpointing:{false,true}) {
        ArchConfig c;c.vocab_size=256;c.dim=64;c.hidden_dim=128;c.num_layers=3;c.seq_len=64;c.num_heads=4;
        c.activation_checkpointing=checkpointing;
        MemoryManager::instance().reset_stats();
        TransformerLiteModel model(c,818);
        auto params=model.parameters();AdamWOptimizer opt(params,1e-3f);
        std::vector<int> input(c.seq_len),target(c.seq_len);
        for(std::size_t i=0;i<c.seq_len;++i){input[i]=static_cast<int>((i*17+3)%c.vocab_size);target[i]=static_cast<int>((i*17+20)%c.vocab_size);}
        float loss_value=0.0f;
        const auto start=Clock::now();
        for(int step=0;step<6;++step) {
            opt.zero_grad();
            Tensor loss=ops::cross_entropy_indices(model.forward_tokens(input),target);
            loss_value=loss.data()[0];loss.backward();opt.step();
        }
        const double elapsed=ms_since(start,Clock::now());
        std::cout << "  checkpointing="<<(checkpointing?"on":"off")
                  << " steps=6 mean_step_ms="<<elapsed/6.0
                  << " peak_tracked_tensor_bytes="<<MemoryManager::instance().stats().peak_bytes
                  << " final_train_loss="<<loss_value<<"\n";
    }
}

int main(){
    ArchConfig cfg; cfg.vocab_size=32; cfg.dim=64; cfg.hidden_dim=128; cfg.num_layers=2; cfg.seq_len=16;
    std::string corpus;
    for(int i=0;i<400;++i) corpus += "osmium cpu training architecture benchmark. ";
    std::vector<int> all_data; all_data.reserve(corpus.size());
    for(char c:corpus) all_data.push_back(((unsigned char)c) % (int)cfg.vocab_size);
    // split train/val
    std::size_t split = all_data.size() * 8 / 10;
    std::vector<int> train_data(all_data.begin(), all_data.begin()+split);
    std::vector<int> val_data(all_data.begin()+split, all_data.end());
    std::cout << "=== Osmium Arch Compare (CPU baseline) ===\n";
    std::cout << "config: vocab="<<cfg.vocab_size<<" dim="<<cfg.dim<<" hidden="<<cfg.hidden_dim<<" layers="<<cfg.num_layers<<" seq="<<cfg.seq_len<<"\n";
    std::cout << "train_tokens="<<train_data.size()<<" val_tokens="<<val_data.size()<<"\n";
    std::cout << "backend=cpu (osmium default CPU backend)\n";
    int steps=120;

    {
        MemoryManager::instance().reset_stats();
        OsmiumTinyGLRModel m({cfg.vocab_size,cfg.dim,cfg.hidden_dim,cfg.num_layers,cfg.seq_len});
        auto r=bench_model("GLR",m,cfg,train_data,val_data,steps);
        print_result(r);
    }
    {
        MemoryManager::instance().reset_stats();
        RWKVLiteModel m(cfg);
        auto r=bench_model("RWKV-lite",m,cfg,train_data,val_data,steps);
        print_result(r);
    }
    {
        MemoryManager::instance().reset_stats();
        RetNetLiteModel m(cfg);
        auto r=bench_model("RetNet-lite",m,cfg,train_data,val_data,steps);
        print_result(r);
    }
    {
        MemoryManager::instance().reset_stats();
        MambaLiteModel m(cfg);
        auto r=bench_model("Mamba-lite",m,cfg,train_data,val_data,steps);
        print_result(r);
    }
    {
        MemoryManager::instance().reset_stats();
        TransformerLiteModel m(cfg,345);
        auto r=bench_model("Transformer-lite",m,cfg,train_data,val_data,steps);
        print_result(r);
    }

    std::cout << "\n== Context-length scaling (train-step time + peak tensor bytes) ==\n";
    bench_context_scaling("GLR", [](const ArchConfig& c){ return std::make_unique<OsmiumTinyGLRModel>(GLRConfig{c.vocab_size,c.dim,c.hidden_dim,c.num_layers,c.seq_len,1e-5f}); }, cfg.vocab_size, 64, 128, 2);
    bench_context_scaling("RWKV-lite", [](const ArchConfig& c){ return std::make_unique<RWKVLiteModel>(c); }, cfg.vocab_size, 64, 128, 2);
    bench_context_scaling("RetNet-lite", [](const ArchConfig& c){ return std::make_unique<RetNetLiteModel>(c); }, cfg.vocab_size, 64, 128, 2);
    bench_context_scaling("Mamba-lite", [](const ArchConfig& c){ return std::make_unique<MambaLiteModel>(c); }, cfg.vocab_size, 64, 128, 2);
    bench_context_scaling("Transformer-lite", [](const ArchConfig& c){ return std::make_unique<TransformerLiteModel>(c,345); }, cfg.vocab_size, 64, 128, 2);
    bench_transformer_checkpointing();

    std::cout << "\nNOTE: small synthetic/local corpus; not a language-quality claim. Same config/steps/data for relative comparison. Mamba-lite is a simplified selective-SSM reference (no real selective-scan kernel). Transformer-lite is a single-sequence CPU reference with learned absolute positions and causal multi-head attention.\n";
    std::cout << "NOTE: param counts differ by architecture (GLR 94656, Transformer-lite 87360, RWKV/RetNet/Mamba-lite 78272 at this config) because block structure and position embeddings differ; comparison is same dim/layer/hidden scale.\n";
    return 0;
}
