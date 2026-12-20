#pragma once
#include "optimizer.hpp"
#include <string>
#include <vector>

namespace osmium {

struct CheckpointMeta {
    std::string format = "osmium-checkpoint-v1";
    std::uint32_t version = 1;
    std::size_t step = 0;
    float loss = 0.0f;
};

// Exact external identity constraints checked before any model/optimizer mutation.
// Set these from the currently selected dataset, ordering/sampler and normalized train config.
struct TrainingResumeRequirements {
    std::string dataset_identity;
    std::string data_ordering;
    std::string training_config;
};

struct TrainingResumeState {
    std::size_t global_step = 0;
    std::size_t epoch = 0;
    std::uint64_t data_cursor = 0;
    std::string data_ordering = "";
    std::string dataset_identity = "";
    std::string training_config = "";
    std::vector<uint8_t> cpu_rng_state;
    std::vector<uint8_t> gpu_rng_state; // opaque backend state; empty for CPU-only runs
    std::size_t gradient_accumulation_progress = 0;
    // Optional partial accumulated gradients aligned with model parameters.
    std::vector<std::vector<float>> accumulated_gradients;
    bool scaler_enabled = false;
    float scaler_scale = 1.0f;
    std::uint64_t scaler_growth_tracker = 0;
    std::string scheduler_type = "none";
    std::vector<uint8_t> scheduler_state;
};

// Saves named parameters to a binary file. Returns true on success.
bool save_checkpoint(const std::string& path,
                     const std::vector<ParamRef>& params,
                     const CheckpointMeta& meta = {});

// Loads named parameters from a binary file into matching params (by name).
// Returns true on success. Unknown names in file are ignored; missing names are left unchanged.
bool load_checkpoint(const std::string& path,
                     std::vector<ParamRef>& params,
                     CheckpointMeta* meta_out = nullptr);

// Version 2 includes optimizer state (currently SGD momentum and AdamW moments).
bool save_training_checkpoint(const std::string& path,
                              const std::vector<ParamRef>& params,
                              const Optimizer& optimizer,
                              CheckpointMeta meta = {});
bool load_training_checkpoint(const std::string& path,
                              std::vector<ParamRef>& params,
                              Optimizer& optimizer,
                              CheckpointMeta* meta_out = nullptr);

// Version 3 includes optimizer + scheduler state and caller-supplied training/data/RNG state.
bool save_training_checkpoint_v3(const std::string& path,
                                 const std::vector<ParamRef>& params,
                                 const Optimizer& optimizer,
                                 const LRScheduler* scheduler,
                                 const TrainingResumeState& resume,
                                 float loss = 0.0f);
bool load_training_checkpoint_v3(const std::string& path,
                                 std::vector<ParamRef>& params,
                                 Optimizer& optimizer,
                                 LRScheduler* scheduler,
                                 TrainingResumeState& resume,
                                 CheckpointMeta* meta_out = nullptr,
                                 const TrainingResumeRequirements* requirements = nullptr);

} // namespace osmium
