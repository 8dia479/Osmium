#pragma once
#include "../architecture/model.hpp"
#include "../training/checkpoint.hpp"
#include <string>
#include <vector>

namespace osmium {

struct RuntimeOptions {
    bool use_cpu = true;
    // Future: vulkan/cuda device selection, memory budget, mmap weights.
    std::size_t memory_budget_bytes = 0; // 0 = no limit (Phase 1)
};

class Runtime {
public:
    explicit Runtime(RuntimeOptions opts = {});

    // Load parameters from an Osmium checkpoint into the given model params.
    bool load_checkpoint(const std::string& path, std::vector<ParamRef>& params, CheckpointMeta* meta = nullptr);

    // Run a TinyMLP inference (B,in_dim) -> (B,out_dim) and return predicted class indices.
    std::vector<int> predict_classes(TinyMLP& model, const Tensor& input);

    // Run GLR model inference: returns next-token logits argmax per position.
    std::vector<int> predict_next_tokens(OsmiumTinyGLRModel& model, const std::vector<int>& tokens);

    const RuntimeOptions& options() const { return opts_; }

private:
    RuntimeOptions opts_;
};

} // namespace osmium
