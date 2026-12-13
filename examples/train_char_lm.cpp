#include "../core/tensor.hpp"
#include "../core/ops.hpp"
#include "../architecture/model.hpp"
#include "../training/optimizer.hpp"
#include "../training/checkpoint.hpp"
#include "../training/trainer.hpp"
#include "../training/utils.hpp"
#include "../data/tokenizer.hpp"
#include "../backend/cpu/cpu_backend.hpp"
#include "../runtime/runtime.hpp"

#include <iostream>
#include <vector>
#include <string>

using namespace osmium;

int main() {
    register_cpu_backend();
    std::cout << "=== Osmium char-level LM demo (local corpus) ===\n";

    std::string corpus =
        "osmium is a small ai runtime. "
        "osmium learns from text. "
        "osmium trains on cpu. "
        "osmium can run inference. "
        "hello osmium. hello world. ";

    CharTokenizer tok(corpus);
    auto ids = tok.encode(corpus);
    std::cout << "vocab=" << tok.vocab_size() << " tokens=" << ids.size() << "\n";

    GLRConfig cfg;
    cfg.vocab_size = tok.vocab_size();
    cfg.dim = 32;
    cfg.hidden_dim = 64;
    cfg.num_layers = 2;
    cfg.seq_len = 16;
    OsmiumTinyGLRModel model(cfg);
    auto params = model.parameters();
    AdamWOptimizer opt(params, 0.01f, 0.9f, 0.999f, 1e-8f, 0.001f);

    std::size_t seq_len = 16;
    Profiler prof;
    float initial_loss = 0.0f, final_loss = 0.0f;
    const std::size_t steps = 120;
    for (std::size_t step = 0; step < steps; ++step) {
        // build one sequence batch (B=1) sliding window
        std::size_t start = (step * seq_len) % (ids.size() - seq_len - 1);
        std::vector<int> input(ids.begin()+start, ids.begin()+start+seq_len);
        std::vector<int> target(ids.begin()+start+1, ids.begin()+start+seq_len+1);

        prof.begin_step();
        zero_grad(params);
        prof.begin_forward();
        Tensor logits = model.forward_tokens(input); // (T,V)
        Tensor loss = ops::cross_entropy_indices(logits, target);
        prof.end_forward();

        if (step == 0) initial_loss = loss.data()[0];
        final_loss = loss.data()[0];
        check_tensor_finite(loss, "loss");

        prof.begin_backward();
        loss.backward();
        prof.end_backward();
        float gnorm = clip_grad_norm(params, 1.0f);

        prof.begin_optim();
        opt.step();
        prof.end_optim();
        auto m = prof.end_step(step, final_loss, gnorm, seq_len);
        if (step % 20 == 0 || step == steps-1) Profiler::print(m);
    }

    std::cout << "initial_loss=" << initial_loss << " final_loss=" << final_loss << "\n";

    // Generate a short continuation (greedy)
    std::string prompt = "osmium ";
    auto ctx = tok.encode(prompt);
    if (ctx.size() > seq_len) ctx.resize(seq_len);
    std::string generated = prompt;
    for (int i=0;i<40;i++) {
        NoGradGuard ng;
        auto in = ctx;
        if (in.size() > seq_len) in = std::vector<int>(in.end()-seq_len, in.end());
        Tensor logits = model.forward_tokens(in);
        std::size_t T = logits.shape()[0], V = logits.shape()[1];
        std::size_t best=0; float bestv = logits.data()[(T-1)*V];
        for (std::size_t v=1; v<V; ++v) { float val=logits.data()[(T-1)*V+v]; if(val>bestv){bestv=val;best=v;} }
        int next_id = static_cast<int>(best);
        generated += tok.decode({next_id});
        ctx.push_back(next_id);
    }
    std::cout << "generated: " << generated << "\n";

    // Save checkpoint
    CheckpointMeta meta; meta.step = steps; meta.loss = final_loss;
    bool ok = save_checkpoint("build/char_lm.ckpt", params, meta);
    std::cout << "checkpoint_saved=" << (ok?"yes":"no") << "\n";
    std::cout << "RESULT: " << ((final_loss < initial_loss) ? "PASS" : "FAIL") << "\n";
    return (final_loss < initial_loss) ? 0 : 1;
}
