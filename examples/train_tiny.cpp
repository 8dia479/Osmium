#include "../core/tensor.hpp"
#include "../core/ops.hpp"
#include "../architecture/model.hpp"
#include "../training/optimizer.hpp"
#include "../training/checkpoint.hpp"
#include "../runtime/runtime.hpp"
#include "../backend/cpu/cpu_backend.hpp"
#include "../backend/vulkan/vulkan_backend.hpp"
#include "../core/backend.hpp"

#include <chrono>
#include <iostream>
#include <vector>

using namespace osmium;

static double ms_since(std::chrono::steady_clock::time_point t0) {
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

int main() {
    std::cout << "=== Osmium Phase 1: tiny training + inference demo ===\n";

    // Register backends (capability discovery).
    register_cpu_backend();
    register_vulkan_backend();
    std::cout << "Backends:\n";
    for (auto& b : BackendRegistry::instance().all()) {
        auto cap = b->capabilities();
        std::cout << "  - " << b->name() << " available=" << (b->available() ? "yes" : "no")
                  << " f32=" << cap.f32 << " f16=" << cap.f16 << " notes=" << cap.notes << "\n";
    }

    // Task: XOR classification (tiny model trained from scratch).
    TinyMLP model(2, 8, 2, 1234);
    auto params = model.parameters();
    AdamWOptimizer opt(params, 0.05f, 0.9f, 0.999f, 1e-8f, 0.0f);

    std::vector<float> x_data = {
        0,0,
        1,1,
        0,1,
        1,0
    };
    std::vector<int> targets = {0, 0, 1, 1};

    std::cout << "\nTraining TinyMLP on XOR (4 samples, 2 classes)...\n";
    float initial_loss = 0.0f;
    float final_loss = 0.0f;
    auto t0 = std::chrono::steady_clock::now();
    const int steps = 400;
    for (int step=0; step<steps; ++step) {
        opt.zero_grad();
        Tensor x = Tensor::from_vector(x_data, {4,2});
        Tensor logits = model.forward(x);
        Tensor loss = ops::cross_entropy_indices(logits, targets);
        if (step == 0) initial_loss = loss.data()[0];
        final_loss = loss.data()[0];
        if (step % 50 == 0 || step == steps-1) {
            std::cout << "  step=" << step << " loss=" << loss.data()[0] << "\n";
        }
        loss.backward();
        opt.step();
    }
    double train_ms = ms_since(t0);
    std::cout << "Training done. initial_loss=" << initial_loss << " final_loss=" << final_loss
              << " time_ms=" << train_ms << "\n";

    // Inference before checkpoint.
    Runtime rt;
    Tensor x = Tensor::from_vector(x_data, {4,2});
    auto preds = rt.predict_classes(model, x);
    std::cout << "Predictions (expect 0,0,1,1): ";
    for (size_t i=0;i<preds.size();++i) { if(i) std::cout << ","; std::cout << preds[i]; }
    std::cout << "\n";

    // Checkpoint save/load roundtrip.
    const std::string ckpt = "build/tiny_mlp_checkpoint.bin";
    CheckpointMeta meta; meta.step = steps; meta.loss = final_loss;
    bool saved = save_checkpoint(ckpt, params, meta);
    std::cout << "Checkpoint saved: " << (saved ? "yes" : "no") << " path=" << ckpt << "\n";

    TinyMLP model2(2, 8, 2, 9999);
    auto params2 = model2.parameters();
    CheckpointMeta meta2;
    bool loaded = load_checkpoint(ckpt, params2, &meta2);
    std::cout << "Checkpoint loaded: " << (loaded ? "yes" : "no")
              << " step=" << meta2.step << " loss=" << meta2.loss << "\n";
    auto preds2 = rt.predict_classes(model2, x);
    std::cout << "Predictions after restore (expect 0,0,1,1): ";
    for (size_t i=0;i<preds2.size();++i) { if(i) std::cout << ","; std::cout << preds2[i]; }
    std::cout << "\n";

    bool ok = (initial_loss > final_loss) && (final_loss < 0.2f) &&
              (preds == std::vector<int>({0,0,1,1})) &&
              (preds2 == std::vector<int>({0,0,1,1})) && saved && loaded;
    std::cout << "\nRESULT: " << (ok ? "PASS" : "FAIL") << "\n";
    return ok ? 0 : 1;
}
