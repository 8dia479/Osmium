#pragma once
#include "../architecture/model.hpp"
#include "../training/checkpoint.hpp"
#include "../training/optimizer.hpp"
#include <functional>
#include <string>
#include <vector>

namespace osmium {

// Simple layer streaming utilities.
// Stores per-layer parameters on disk and loads them one at a time.

struct LayerBlob {
    std::string name;
    std::string path; // checkpoint file
};

inline bool save_layer_blob(const std::string& path, const std::vector<ParamRef>& params) {
    CheckpointMeta meta; meta.step = 0; meta.loss = 0;
    return save_checkpoint(path, params, meta);
}

inline bool load_layer_blob(const std::string& path, std::vector<ParamRef>& params) {
    return load_checkpoint(path, params, nullptr);
}

// Runs GLR model inference in "streaming" mode:
// loads embedding+norm+head once, loads each block from its blob, runs it, releases block params.
// Uses NoGradGuard to avoid building an autograd graph that would keep blocks alive.
inline Tensor stream_glr_forward(const GLRConfig& cfg,
                                 const std::vector<int>& tokens,
                                 const std::string& embed_ckpt,
                                 const std::vector<std::string>& block_ckpts,
                                 const std::string& /*final_ckpt*/) {
    NoGradGuard ng;
    // embedding + final norm + head
    Tensor embed = Tensor::randn({cfg.vocab_size, cfg.dim}, 0.0f, 0.02f, 1, DType::F32, Device::cpu(), false);
    Tensor final_norm = Tensor::ones({cfg.dim}, DType::F32, Device::cpu(), false);
    Tensor lm_head = Tensor::zeros({cfg.dim, cfg.vocab_size}, DType::F32, Device::cpu(), false);
    std::vector<ParamRef> p0 = {{"embed", embed}, {"final_norm", final_norm}, {"lm_head", lm_head}};
    load_layer_blob(embed_ckpt, p0);
    Tensor x = ops::gather_rows(embed, tokens);

    for (const auto& bpath : block_ckpts) {
        GLRBlock block(cfg.dim, cfg.hidden_dim, cfg.eps, 123);
        auto bp = block.parameters();
        load_layer_blob(bpath, bp);
        x = block.forward(x);
        // block and bp go out of scope here -> parameters released
    }

    x = ops::rms_norm(x, final_norm, cfg.eps);
    Tensor logits = ops::matmul(x, lm_head);
    return logits;
}

} // namespace osmium
