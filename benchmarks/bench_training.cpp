#include "../architecture/model.hpp"
#include "../core/ops.hpp"
#include "../core/tensor.hpp"
#include "../training/optimizer.hpp"
#include "../training/trainer.hpp"
#include "../training/checkpoint.hpp"
#include "../training/checkpointing.hpp"
#include "../training/utils.hpp"
#include "../memory/allocator.hpp"
#include "../runtime/layer_stream.hpp"

#include <chrono>
#include <iostream>
#include <vector>
#include <random>
#include <cstdio>
#include <sys/resource.h>

using namespace osmium;
using Clock = std::chrono::high_resolution_clock;
static double ms_since(Clock::time_point a, Clock::time_point b){ return std::chrono::duration<double,std::milli>(b-a).count(); }

static std::size_t rss_kb() {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
#if defined(__APPLE__)
        return (std::size_t)ru.ru_maxrss / 1024;
#else
        return (std::size_t)ru.ru_maxrss; // Linux: KB
#endif
    }
    return 0;
}

static std::vector<int> make_data(std::size_t n, std::size_t vocab, uint64_t seed) {
    std::mt19937 rng((unsigned)seed); std::uniform_int_distribution<int> d(0,(int)vocab-1);
    std::vector<int> v(n); for (auto& x:v) x=d(rng); return v;
}

static Tensor one_hot(const std::vector<int>& tokens, std::size_t vocab) {
    Tensor t = Tensor::zeros({tokens.size(), vocab});
    for (size_t i=0;i<tokens.size();++i) t.data()[i*vocab + (tokens[i] % (int)vocab)] = 1.0f;
    return t;
}

static void bench_grad_accum() {
    std::cout << "\n== A. Full-batch vs Gradient-Accumulation (Trainer) ==\n";
    // same model/data/steps, compare full batch vs auto-split microbatches
    const int steps = 40;
    std::vector<float> x_data = {0,0, 1,1, 0,1, 1,0};
    std::vector<int> y_all = {0,0,1,1};
    Tensor x_full = Tensor::from_vector(x_data, {4,2});
    Tensor x0 = Tensor::from_vector({0,0,1,1}, {2,2});
    Tensor x1 = Tensor::from_vector({0,1,1,0}, {2,2});
    std::vector<int> y0 = {0,0}; std::vector<int> y1 = {1,1};

    // Full batch
    {
        TinyMLP m(2,16,2,123);
        auto p = m.parameters(); AdamWOptimizer opt(p,0.01f);
        TrainConfig cfg; cfg.log_every=0; cfg.clip_grad=true; cfg.max_grad_norm=5.0f; cfg.grad_accum_steps=1;
        Trainer trainer(p,opt,cfg);
        auto t0=Clock::now();
        float first=0,last=0;
        for(int s=0;s<steps;++s){
            auto met = trainer.train_step({[&](){ return ops::cross_entropy_indices(m.forward(x_full), y_all); }}, 4, s);
            if(s==0) first=met.loss;
            last=met.loss;
        }
        auto t1=Clock::now();
        std::cout << "full-batch: steps="<<steps<<" first_loss="<<first<<" final_loss="<<last
                  << " total_ms="<<ms_since(t0,t1)<<" peak_mem="<<MemoryManager::instance().stats().peak_bytes
                  << " rss_kb="<<rss_kb()<<"\n";
    }

    // Grad accum (2 microbatches)
    {
        TinyMLP m(2,16,2,123);
        auto p = m.parameters(); AdamWOptimizer opt(p,0.01f);
        TrainConfig cfg; cfg.log_every=0; cfg.clip_grad=true; cfg.max_grad_norm=5.0f; cfg.grad_accum_steps=2;
        Trainer trainer(p,opt,cfg);
        auto t0=Clock::now();
        float first=0,last=0;
        for(int s=0;s<steps;++s){
            auto met = trainer.train_step({
                [&](){ return ops::cross_entropy_indices(m.forward(x0), y0); },
                [&](){ return ops::cross_entropy_indices(m.forward(x1), y1); }
            }, 4, s);
            if(s==0) first=met.loss;
            last=met.loss;
        }
        auto t1=Clock::now();
        std::cout << "grad-accum(2): steps="<<steps<<" first_loss="<<first<<" final_loss="<<last
                  << " total_ms="<<ms_since(t0,t1)<<" peak_mem="<<MemoryManager::instance().stats().peak_bytes
                  << " rss_kb="<<rss_kb()<<"\n";
    }

    // Auto-split via make_microbatches (same data, auto-sliced)
    {
        TinyMLP m(2,16,2,123);
        auto p = m.parameters(); AdamWOptimizer opt(p,0.01f);
        TrainConfig cfg; cfg.log_every=0; cfg.clip_grad=true; cfg.max_grad_norm=5.0f; cfg.grad_accum_steps=2;
        Trainer trainer(p,opt,cfg);
        Tensor y_full_t = Tensor::from_vector({0,0,1,1},{4,1}); // class indices as float for slicing
        auto t0=Clock::now();
        float first=0,last=0;
        for(int s=0;s<steps;++s){
            auto mbs = make_microbatches(x_full, y_full_t, 2,
                [&](const Tensor& in){ return m.forward(in); },
                [&](const Tensor& pred, const Tensor& tgt){
                    std::vector<int> idx(tgt.shape()[0]);
                    for(size_t i=0;i<idx.size();++i) idx[i] = (int)(tgt.data()[i] + 0.5f);
                    return ops::cross_entropy_indices(pred, idx);
                });
            auto met = trainer.train_step(mbs, 4, s);
            if(s==0) first=met.loss;
            last=met.loss;
        }
        auto t1=Clock::now();
        std::cout << "auto-split(make_microbatches): steps="<<steps<<" first_loss="<<first<<" final_loss="<<last
                  << " total_ms="<<ms_since(t0,t1)<<" peak_mem="<<MemoryManager::instance().stats().peak_bytes
                  << " rss_kb="<<rss_kb()<<"\n";
    }
    std::cout << "Conclusion: grad accumulation with 1/N scaling matches full-batch parameter update (see test_trainer max_diff=0). Timing differs by per-microbatch overhead.\n";
}

static void bench_activation_checkpointing() {
    std::cout << "\n== B. Activation Checkpointing (block-level) ==\n";
    // Compare normal GLR training step vs checkpointed-block training step.
    // Checkpointing recomputes block forward during backward; saves activation memory but costs extra compute.
    GLRConfig cfg; cfg.vocab_size=64; cfg.dim=128; cfg.hidden_dim=256; cfg.num_layers=4; cfg.seq_len=32;
    auto data = make_data(1024, cfg.vocab_size, 1);
    const int steps = 10;

    auto run = [&](bool use_ckpt){
        MemoryManager::instance().reset_stats();
        OsmiumTinyGLRModel model(cfg);
        AdamWOptimizer opt(model.parameters(), 1e-3f);
        auto t0 = Clock::now();
        float first=0,last=0;
        std::size_t peak = 0;
        for(int s=0;s<steps;++s){
            std::size_t start = (s * cfg.seq_len) % (data.size()-cfg.seq_len-1);
            std::vector<int> in(data.begin()+start, data.begin()+start+cfg.seq_len);
            std::vector<int> tgt(data.begin()+start+1, data.begin()+start+1+cfg.seq_len);
            Tensor target = one_hot(tgt, cfg.vocab_size);
            opt.zero_grad();
            Tensor x = ops::gather_rows(model.embed, in);
            for (std::size_t i=0;i<model.blocks.size();++i) {
                if (use_ckpt) {
                    auto blk_ptr = model.blocks[i].get();
                    x = checkpointed([blk_ptr](const std::vector<Tensor>& ins){ return blk_ptr->forward(ins[0]); }, {x});
                } else {
                    x = model.blocks[i]->forward(x);
                }
            }
            x = ops::rms_norm(x, model.final_norm, cfg.eps);
            Tensor logits = ops::matmul(x, model.lm_head);
            Tensor loss = ops::cross_entropy(logits, target);
            if(s==0) first=loss.data()[0];
            loss.backward();
            opt.step();
            last=loss.data()[0];
            std::size_t p = MemoryManager::instance().stats().peak_bytes;
            if (p > peak) peak = p;
        }
        auto t1 = Clock::now();
        std::cout << (use_ckpt?"checkpointed":"normal     ") << ": steps="<<steps
                  << " first_loss="<<first<<" final_loss="<<last
                  << " total_ms="<<ms_since(t0,t1)
                  << " peak_tensor_bytes="<<peak
                  << " rss_kb="<<rss_kb() << "\n";
        // gradient correctness spot-check: run one more step and ensure finite grads
        opt.zero_grad();
        std::vector<int> in(data.begin(), data.begin()+cfg.seq_len);
        std::vector<int> tgt(data.begin()+1, data.begin()+1+cfg.seq_len);
        Tensor target = one_hot(tgt, cfg.vocab_size);
        Tensor x = ops::gather_rows(model.embed, in);
        for (std::size_t i=0;i<model.blocks.size();++i) {
            if (use_ckpt) { auto blk_ptr=model.blocks[i].get(); x = checkpointed([blk_ptr](const std::vector<Tensor>& ins){ return blk_ptr->forward(ins[0]); }, {x}); }
            else x = model.blocks[i]->forward(x);
        }
        x = ops::rms_norm(x, model.final_norm, cfg.eps);
        Tensor logits = ops::matmul(x, model.lm_head);
        Tensor loss = ops::cross_entropy(logits, target);
        loss.backward();
        std::size_t finite=0,total=0;
        for (auto& pr : model.parameters()) { if(!pr.tensor.has_grad()) continue; Tensor g=pr.tensor.grad(); for(size_t i=0;i<g.numel();++i){ total++; if(std::isfinite(g.data()[i])) finite++; } }
        std::cout << "  grad_finite="<<finite<<"/"<<total<<"\n";
    };

    run(false);
    run(true);
    std::cout << "Note: block-level checkpointing recomputes each GLR block forward during backward (extra compute). Peak tensor-byte tracking is per-allocator; RSS is process-level.\n";
}

static void bench_streaming() {
    std::cout << "\n== E. Layer Streaming (load/unload) vs Full Load ==\n";
    GLRConfig cfg; cfg.vocab_size=32; cfg.dim=128; cfg.hidden_dim=256; cfg.num_layers=8; cfg.seq_len=8;
    std::vector<int> tokens = {1,2,3,4,5,6,7,8};

    // Save model as per-block blobs.
    std::size_t model_param_bytes = 0;
    {
        OsmiumTinyGLRModel model(cfg);
        for (auto& p : model.parameters()) model_param_bytes += p.tensor.numel() * sizeof(float);
        std::vector<ParamRef> p0 = {{"embed", model.embed}, {"final_norm", model.final_norm}, {"lm_head", model.lm_head}};
        save_layer_blob("/tmp/osmium_stream_embed.ckpt", p0);
        for (size_t i=0;i<model.blocks.size();++i) {
            auto bp = model.blocks[i]->parameters();
            std::string path = "/tmp/osmium_stream_block_" + std::to_string(i) + ".ckpt";
            save_layer_blob(path, bp);
        }
    } // model destroyed

    std::vector<std::string> block_paths;
    for (size_t i=0;i<cfg.num_layers;++i) block_paths.push_back("/tmp/osmium_stream_block_" + std::to_string(i) + ".ckpt");

    // Full load: load all blocks + embed into memory, then run forward.
    MemoryManager::instance().reset_stats();
    auto t0=Clock::now();
    OsmiumTinyGLRModel full_model(cfg); // allocates all params
    {
        auto p0 = std::vector<ParamRef>{{"embed", full_model.embed}, {"final_norm", full_model.final_norm}, {"lm_head", full_model.lm_head}};
        load_layer_blob("/tmp/osmium_stream_embed.ckpt", p0);
        for (size_t i=0;i<full_model.blocks.size();++i) {
            auto bp = full_model.blocks[i]->parameters();
            load_layer_blob(block_paths[i], bp);
        }
    }
    Tensor full = full_model.forward_tokens(tokens);
    auto t1=Clock::now();
    std::size_t full_peak = MemoryManager::instance().stats().peak_bytes;
    std::size_t full_live = MemoryManager::instance().stats().bytes_allocated - MemoryManager::instance().stats().bytes_freed;
    std::cout << "full-load:    model_param_bytes="<<model_param_bytes<<" ms="<<ms_since(t0,t1)
              << " peak_tensor_bytes="<<full_peak<<" live_bytes_after_forward="<<full_live<<" rss_kb="<<rss_kb()<<"\n";

    // Streaming: load embed/head, then load+run+release one block at a time.
    MemoryManager::instance().reset_stats();
    auto t2=Clock::now();
    Tensor streamed = stream_glr_forward(cfg, tokens, "/tmp/osmium_stream_embed.ckpt", block_paths, "");
    auto t3=Clock::now();
    std::size_t stream_peak = MemoryManager::instance().stats().peak_bytes;
    std::size_t stream_live = MemoryManager::instance().stats().bytes_allocated - MemoryManager::instance().stats().bytes_freed;
    std::cout << "streamed:     model_param_bytes="<<model_param_bytes<<" ms="<<ms_since(t2,t3)
              << " peak_tensor_bytes="<<stream_peak<<" live_bytes_after_forward="<<stream_live<<" rss_kb="<<rss_kb()<<"\n";

    float maxdiff=0; for(size_t i=0;i<full.numel();++i) maxdiff=std::max(maxdiff, std::abs(full.data()[i]-streamed.data()[i]));
    std::cout << "max_abs_diff(full vs streamed)="<<maxdiff<<"\n";
    std::cout << "Note: streaming keeps embed+head+one block resident at a time and releases each block after use. ";
    std::cout << "Peak/live bytes here include temporary activations; benefit grows when per-layer weights dominate (larger models).\n";

    std::remove("/tmp/osmium_stream_embed.ckpt");
    for (auto& pth : block_paths) std::remove(pth.c_str());
}

int main() {
    std::cout << "=== Osmium Training/Memory Benchmark ===\n";
    bench_grad_accum();
    bench_activation_checkpointing();
    bench_streaming();
    return 0;
}
