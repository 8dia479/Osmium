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

} // namespace osmium
