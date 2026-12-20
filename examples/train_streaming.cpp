#include "../core/tensor.hpp"
#include "../core/ops.hpp"
#include "../architecture/model.hpp"
#include "../training/optimizer.hpp"
#include "../training/trainer.hpp"
#include "../training/checkpoint.hpp"
#include "../training/utils.hpp"
#include "../data/tokenizer.hpp"
#include "../memory/allocator.hpp"

#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include <sys/resource.h>
#include <unistd.h>

using namespace osmium;
using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b-a).count();
}
static long peak_rss_kb() {
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) return ru.ru_maxrss; // KB on Linux
    return -1;
}

static std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static std::string fingerprint_text(const std::string& text) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : text) { h ^= c; h *= 1099511628211ull; }
    std::ostringstream os; os << std::hex << std::setw(16) << std::setfill('0') << h;
    return "fnv1a64:" + os.str();
}

static std::string make_default_corpus() {
    // Small deterministic local corpus (no download). Repetitive but real text bytes.
    std::string s;
    const char* lines[] = {
        "osmium is a small local training runtime.\n",
        "the cpu trains tiny models with real gradients.\n",
        "checkpoints save and restore model weights.\n",
        "streaming reads data from files without full token arrays.\n",
        "validation loss is measured on held out data.\n",
        "memory usage and throughput are measured, not guessed.\n",
        "quantization reduces weight size with measured error.\n",
        "layer streaming loads one block at a time.\n",
    };
    for (int rep = 0; rep < 400; ++rep) {
        s += lines[rep % 8];
    }
    return s;
}

static float eval_val_loss(OsmiumTinyGLRModel& model, StreamingTextDataLoader& val, const CharTokenizer& tok, std::size_t max_batches) {
    NoGradGuard ng;
    val.reset();
    double sum = 0.0; std::size_t n = 0;
    while (val.has_next() && n < max_batches) {
        TextBatch b = val.next();
        std::vector<int> in(b.input.begin(), b.input.begin() + b.seq_len);
        std::vector<int> tgt(b.target.begin(), b.target.begin() + b.seq_len);
        Tensor logits = model.forward_tokens(in);
        Tensor target = Tensor::zeros({b.seq_len, tok.vocab_size()});
        for (size_t i=0;i<b.seq_len;++i) target.data()[i*tok.vocab_size() + (std::size_t)tgt[i]] = 1.0f;
        Tensor loss = ops::cross_entropy(logits, target);
        sum += loss.data()[0];
        n++;
    }
    return n ? static_cast<float>(sum / n) : 0.0f;
}

int main(int argc, char** argv) {
    std::string corpus_path = "/tmp/osmium_corpus.txt";
    std::string ckpt_path = "/tmp/osmium_stream_train.ckpt";
    std::string log_path = "/tmp/osmium_stream_train.log";
    bool resume = false;
    for (int i=1;i<argc;++i) {
        std::string a = argv[i];
        if (a == "--corpus" && i+1 < argc) corpus_path = argv[++i];
        else if (a == "--ckpt" && i+1 < argc) ckpt_path = argv[++i];
        else if (a == "--log" && i+1 < argc) log_path = argv[++i];
        else if (a == "--resume") resume = true;
    }

    // Ensure corpus exists (deterministic local corpus, no download).
    {
        std::ifstream f(corpus_path);
        if (!f.good()) {
            std::ofstream out(corpus_path, std::ios::binary);
            out << make_default_corpus();
        }
    }

    std::string corpus_text = read_file(corpus_path);
    if (corpus_text.size() < 256) {
        std::cerr << "Corpus too small: " << corpus_path << "\n";
        return 2;
    }

    // Reproducible tokenizer from full corpus (vocab only; no training leakage into val metric beyond shared vocab).
    CharTokenizer tok(corpus_text);
    std::cout << "=== Osmium Streaming Training Experiment ===\n";
    std::cout << "corpus_path=" << corpus_path << "\n";
    std::cout << "corpus_bytes=" << corpus_text.size() << "\n";
    std::cout << "vocab=" << tok.vocab_size() << "\n";
    std::cout << "seed=42\n";

    // Train/val split by byte offset (no overlap).
    std::size_t split = corpus_text.size() * 9 / 10;
    std::cout << "train_bytes=" << split << " val_bytes=" << (corpus_text.size() - split) << "\n";

    const std::size_t seq_len = 32;
    const std::size_t batch_size = 1; // one sequence per step (bounded memory)
    StreamingTextDataLoader train_loader(corpus_path, tok, seq_len, batch_size, 0, split);
    StreamingTextDataLoader val_loader(corpus_path, tok, seq_len, batch_size, split, corpus_text.size());
    std::cout << "train_batches=" << train_loader.num_batches() << " val_batches=" << val_loader.num_batches() << "\n";

    // Small model (honest: not a language model; measures streaming training pipeline).
    GLRConfig cfg;
    cfg.vocab_size = tok.vocab_size();
    cfg.dim = 64;
    cfg.hidden_dim = 128;
    cfg.num_layers = 2;
    cfg.seq_len = seq_len;
    OsmiumTinyGLRModel model(cfg);
    auto params = model.parameters();
    AdamWOptimizer opt(params, 0.002f);

    std::size_t start_step = 0;
    float best_val = 1e30f;
    TrainingResumeState resume_state;
    resume_state.dataset_identity = fingerprint_text(corpus_text);
    resume_state.data_ordering = "sequential-byte-stream-v1";
    resume_state.training_config = "seq_len=32,batch_size=1,optimizer=AdamW,lr=0.002,seed=42";
    std::mt19937_64 cpu_rng(42);
    std::ostringstream rng_state;
    rng_state << cpu_rng;
    const std::string rng_string = rng_state.str();
    resume_state.cpu_rng_state.assign(rng_string.begin(), rng_string.end());
    if (resume) {
        CheckpointMeta meta;
        TrainingResumeState restored;
        if (load_training_checkpoint_v3(ckpt_path, params, opt, nullptr, restored, &meta)) {
            if (restored.dataset_identity != resume_state.dataset_identity ||
                restored.data_ordering != resume_state.data_ordering ||
                restored.training_config != resume_state.training_config) {
                std::cerr << "resume rejected: dataset/order/training config differs from checkpoint\n";
                return 4;
            }
            resume_state = std::move(restored);
            std::string stored_rng(resume_state.cpu_rng_state.begin(),resume_state.cpu_rng_state.end());
            std::istringstream rng_in(stored_rng);
            if (!rng_in || !(rng_in >> cpu_rng)) {
                std::cerr << "resume rejected: invalid serialized CPU RNG state\n";
                return 5;
            }
            start_step = resume_state.global_step;
            best_val = meta.loss;
            std::cout << "resumed_from=" << ckpt_path << " step=" << start_step << " ckpt_val_loss=" << best_val << "\n";
        } else {
            std::cout << "resume_requested_but_no_valid_v3_checkpoint=true\n";
        }
    }

    // Train
    const std::size_t max_steps = 120;
    const std::size_t log_every = 20;
    const std::size_t val_every = 40;
    const std::size_t ckpt_every = 40;
    std::ofstream log(log_path, std::ios::out | std::ios::app);
    log << "step,train_loss,val_loss,tokens_per_sec,peak_rss_kb,peak_tensor_bytes\n";

    std::cout << "steps=" << max_steps << " seq_len=" << seq_len << " batch_size=" << batch_size << "\n";
    std::cout << "streaming=file-backed(mmap) bounded_batch_buffers=yes\n";

    train_loader.reset();
    if (start_step > 0 && train_loader.total_tokens() > 0) {
        // This deterministic, unshuffled stream derives its exact cursor from global step.
        const std::size_t stride = batch_size * seq_len;
        const std::size_t consumed = checked_mul_size(start_step,stride,"streaming resume cursor");
        const std::size_t cursor = consumed % train_loader.total_tokens();
        const std::size_t epoch = consumed / train_loader.total_tokens();
        if (resume && (resume_state.data_cursor != cursor || resume_state.epoch != epoch)) {
            std::cerr << "resume rejected: checkpoint cursor/epoch inconsistent with deterministic stream\n";
            return 6;
        }
        train_loader.seek(cursor);
        resume_state.data_cursor = cursor;
        resume_state.epoch = epoch;
        std::cout << "resumed_train_cursor_tokens=" << cursor << " epoch=" << resume_state.epoch << "\n";
    }
    MemoryManager::instance().reset_stats();
    auto t_start = Clock::now();
    std::size_t tokens_seen = 0;
    float last_train_loss = 0.0f;

    for (std::size_t step = start_step; step < start_step + max_steps; ++step) {
        if (!train_loader.has_next()) train_loader.reset(); // epoch rollover over train split only
        TextBatch b = train_loader.next();
        std::vector<int> in(b.input.begin(), b.input.begin() + b.seq_len);
        std::vector<int> tgt(b.target.begin(), b.target.begin() + b.seq_len);

        opt.zero_grad();
        Tensor logits = model.forward_tokens(in);
        Tensor target = Tensor::zeros({b.seq_len, tok.vocab_size()});
        for (size_t i=0;i<b.seq_len;++i) target.data()[i*tok.vocab_size() + (std::size_t)tgt[i]] = 1.0f;
        Tensor loss = ops::cross_entropy(logits, target);
        float loss_v = loss.data()[0];
        loss.backward();
        clip_grad_norm(params, 1.0f);
        opt.step();

        last_train_loss = loss_v;
        tokens_seen += b.seq_len;
        double elapsed_s = ms_since(t_start, Clock::now()) / 1000.0;
        double tok_s = elapsed_s > 0 ? (double)tokens_seen / elapsed_s : 0.0;

        if ((step + 1) % val_every == 0 || step == start_step) {
            float val_loss = eval_val_loss(model, val_loader, tok, 20);
            long rss = peak_rss_kb();
            std::size_t peak_mem = MemoryManager::instance().stats().peak_bytes;
            std::cout << "step=" << (step+1)
                      << " train_loss=" << std::fixed << std::setprecision(5) << loss_v
                      << " val_loss=" << val_loss
                      << " tok/s=" << std::setprecision(1) << tok_s
                      << " peak_rss_kb=" << rss
                      << " peak_tensor_bytes=" << peak_mem
                      << "\n";
            log << (step+1) << "," << loss_v << "," << val_loss << "," << tok_s << "," << rss << "," << peak_mem << "\n";
            if (val_loss < best_val) best_val = val_loss;
        } else if ((step + 1) % log_every == 0) {
            long rss = peak_rss_kb();
            std::size_t peak_mem = MemoryManager::instance().stats().peak_bytes;
            std::cout << "step=" << (step+1)
                      << " train_loss=" << std::fixed << std::setprecision(5) << loss_v
                      << " tok/s=" << std::setprecision(1) << tok_s
                      << " peak_rss_kb=" << rss
                      << " peak_tensor_bytes=" << peak_mem
                      << "\n";
            log << (step+1) << "," << loss_v << ",," << tok_s << "," << rss << "," << peak_mem << "\n";
        }

        if ((step + 1) % ckpt_every == 0) {
            resume_state.global_step = step + 1;
            std::size_t consumed = checked_mul_size(step + 1, checked_mul_size(batch_size,seq_len,"streaming step stride"), "streaming consumed tokens");
            resume_state.data_cursor = consumed % train_loader.total_tokens();
            resume_state.epoch = consumed / train_loader.total_tokens();
            resume_state.gradient_accumulation_progress = 0;
            resume_state.accumulated_gradients.clear();
            bool saved = save_training_checkpoint_v3(ckpt_path, params, opt, nullptr, resume_state, best_val);
            std::cout << "checkpoint_saved=" << ckpt_path << " step=" << (step+1)
                      << " format=training_state_v3 ok=" << (saved ? "yes" : "no") << "\n";
            if (!saved) return 3;
        }
    }

    // Final validation
    float final_val = eval_val_loss(model, val_loader, tok, 50);
    double elapsed_s = ms_since(t_start, Clock::now()) / 1000.0;
    double tok_s = elapsed_s > 0 ? (double)tokens_seen / elapsed_s : 0.0;
    long rss = peak_rss_kb();
    std::size_t peak_mem = MemoryManager::instance().stats().peak_bytes;
    std::cout << "final: steps_ran=" << max_steps
              << " train_loss_last=" << last_train_loss
              << " val_loss=" << final_val
              << " tokens_seen=" << tokens_seen
              << " elapsed_s=" << elapsed_s
              << " tok/s=" << tok_s
              << " peak_rss_kb=" << rss
              << " peak_tensor_bytes=" << peak_mem
              << "\n";
    log << "final," << last_train_loss << "," << final_val << "," << tok_s << "," << rss << "," << peak_mem << "\n";
    log.close();

    // Verify checkpoint resume works (load into fresh model)
    {
        OsmiumTinyGLRModel model2(cfg);
        auto p2 = model2.parameters();
        AdamWOptimizer opt2(p2, 0.9f); // restored optimizer hyperparameters/state should replace this
        TrainingResumeState resume2;
        CheckpointMeta meta2;
        bool ok = load_training_checkpoint_v3(ckpt_path, p2, opt2, nullptr, resume2, &meta2);
        std::cout << "checkpoint_full_state_resume_test=" << (ok ? "ok" : "failed")
                  << " loaded_step=" << meta2.step << " version=" << meta2.version
                  << " dataset_identity=" << resume2.dataset_identity << "\n";
        if (ok) {
            float val2 = eval_val_loss(model2, val_loader, tok, 20);
            std::cout << "resumed_model_val_loss=" << val2 << "\n";
        }
    }

    std::cout << "log_path=" << log_path << "\n";
    std::cout << "NOTE: small local corpus/model; this validates streaming pipeline/metrics/checkpoint resume, not language quality.\n";
    return 0;
}
