#pragma once
#include "../core/tensor.hpp"
#include "../core/ops.hpp"
#include "../training/optimizer.hpp"
#include "model.hpp"
#include <memory>
#include <string>
#include <vector>

namespace osmium {

struct ArchConfig {
    std::size_t vocab_size = 32;
    std::size_t dim = 32;
    std::size_t hidden_dim = 64;
    std::size_t num_layers = 2;
    std::size_t seq_len = 16;
    std::size_t num_heads = 4; // used by TransformerLiteModel; must divide dim
    bool activation_checkpointing = false; // recompute TransformerLite blocks during backward
};

// --- RWKV-lite (simplified reference) ---
class RWKVLiteBlock : public Module {
public:
    RWKVLiteBlock(std::size_t dim, std::size_t hidden_dim, uint64_t seed = 0);
    Tensor forward(const Tensor& x) override; // (T,D)
    std::vector<ParamRef> parameters() override;
    std::string name() const override { return "RWKVLiteBlock"; }
private:
    std::size_t dim_, hidden_;
    Tensor norm1_w_, norm2_w_;
    // time mix
    Tensor w_r_, w_k_, w_v_, w_o_;
    Tensor time_decay_; // (1,D)
    // channel mix
    Tensor w_cr_, w_ck_, w_cv_;
};

class RWKVLiteModel : public Module {
public:
    explicit RWKVLiteModel(const ArchConfig& cfg);
    Tensor forward_tokens(const std::vector<int>& tokens);
    Tensor forward(const Tensor&) override { throw std::runtime_error("use forward_tokens"); }
    std::vector<ParamRef> parameters() override;
    std::string name() const override { return "RWKVLiteModel"; }
private:
    ArchConfig cfg_;
    Tensor embed_, final_norm_, lm_head_;
    std::vector<std::unique_ptr<RWKVLiteBlock>> blocks_;
};

// --- RetNet-lite (simplified retention reference) ---
class RetNetLiteBlock : public Module {
public:
    RetNetLiteBlock(std::size_t dim, std::size_t hidden_dim, uint64_t seed = 0);
    Tensor forward(const Tensor& x) override; // (T,D)
    std::vector<ParamRef> parameters() override;
    std::string name() const override { return "RetNetLiteBlock"; }
private:
    std::size_t dim_, hidden_;
    Tensor norm1_w_, norm2_w_;
    Tensor w_q_, w_k_, w_v_, w_o_, w_g_;
    Tensor gamma_; // (1,D)
    Tensor w_up_, w_down_;
};

class RetNetLiteModel : public Module {
public:
    explicit RetNetLiteModel(const ArchConfig& cfg);
    Tensor forward_tokens(const std::vector<int>& tokens);
    Tensor forward(const Tensor&) override { throw std::runtime_error("use forward_tokens"); }
    std::vector<ParamRef> parameters() override;
    std::string name() const override { return "RetNetLiteModel"; }
private:
    ArchConfig cfg_;
    Tensor embed_, final_norm_, lm_head_;
    std::vector<std::unique_ptr<RetNetLiteBlock>> blocks_;
};

// --- Mamba-lite (simplified selective-SSM reference) ---
// Not a full Mamba implementation: no CUDA selective-scan kernel, no depthwise conv,
// simplified diagonal selective recurrence. Included as a Mamba-family reference point.
class MambaLiteBlock : public Module {
public:
    MambaLiteBlock(std::size_t dim, std::size_t hidden_dim, uint64_t seed = 0);
    Tensor forward(const Tensor& x) override; // (T,D)
    std::vector<ParamRef> parameters() override;
    std::string name() const override { return "MambaLiteBlock"; }
private:
    std::size_t dim_, hidden_;
    Tensor norm1_w_, norm2_w_;
    Tensor w_in_, w_gate_, w_out_;
    Tensor a_log_; // (1,D) decay parameter
    Tensor w_b_, w_c_; // input-dependent B,C projections
    Tensor w_up_, w_down_;
};

class MambaLiteModel : public Module {
public:
    explicit MambaLiteModel(const ArchConfig& cfg);
    Tensor forward_tokens(const std::vector<int>& tokens);
    Tensor forward(const Tensor&) override { throw std::runtime_error("use forward_tokens"); }
    std::vector<ParamRef> parameters() override;
    std::string name() const override { return "MambaLiteModel"; }
private:
    ArchConfig cfg_;
    Tensor embed_, final_norm_, lm_head_;
    std::vector<std::unique_ptr<MambaLiteBlock>> blocks_;
};

// Small, single-sequence decoder-only Transformer reference (learned positions, causal multi-head attention + SwiGLU).
std::size_t transformer_lite_parameter_count(const ArchConfig& cfg);

class TransformerLiteBlock : public Module {
public:
    TransformerLiteBlock(std::size_t dim,std::size_t hidden_dim,std::size_t heads,
                         uint64_t seed=0,float eps=1e-5f);
    Tensor forward(const Tensor& input) override; // (T,D)
    std::vector<ParamRef> parameters() override;
    std::string name() const override { return "TransformerLiteBlock"; }
private:
    std::size_t dim_,hidden_,heads_;
    float eps_;
    Tensor norm1_w_,norm2_w_;
    Tensor w_q_,w_k_,w_v_,w_o_;
    Tensor w_up_,w_gate_,w_down_;
};

class TransformerLiteModel : public Module {
public:
    explicit TransformerLiteModel(const ArchConfig& cfg,uint64_t seed=0);
    Tensor forward_tokens(const std::vector<int>& tokens);
    Tensor forward(const Tensor&) override { throw std::runtime_error("use forward_tokens"); }
    std::vector<ParamRef> parameters() override;
    std::string name() const override { return "TransformerLiteModel"; }
private:
    ArchConfig cfg_;
    Tensor embed_,position_,final_norm_,lm_head_;
    std::vector<std::unique_ptr<TransformerLiteBlock>> blocks_;
};

struct ArchMetrics {
    std::string name;
    std::size_t params = 0;
    double train_ms = 0.0;
    double infer_ms = 0.0;
    std::size_t peak_mem = 0;
    float final_loss = 0.0f;
    double tokens_per_sec = 0.0;
};

} // namespace osmium
