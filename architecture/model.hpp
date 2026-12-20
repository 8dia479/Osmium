#pragma once
#include "../core/tensor.hpp"
#include "../core/ops.hpp"
#include "../training/optimizer.hpp"
#include <memory>
#include <string>
#include <vector>

namespace osmium {

class Module {
public:
    virtual ~Module() = default;
    virtual Tensor forward(const Tensor& input) = 0;
    virtual std::vector<ParamRef> parameters() = 0;
    virtual std::string name() const = 0;

    void zero_grad() {
        for (auto& p : parameters()) if (p.tensor.defined()) p.tensor.zero_grad();
    }
};

class Linear : public Module {
public:
    Linear(std::size_t in_features, std::size_t out_features, bool bias = true, uint64_t seed = 42);

    // input: (B, in_features) -> (B, out_features)
    Tensor forward(const Tensor& input) override;
    std::vector<ParamRef> parameters() override;
    std::string name() const override { return "Linear"; }

    Tensor weight; // (in_features, out_features)
    Tensor bias;   // (1, out_features) or undefined
    bool use_bias;
};

class Embedding : public Module {
public:
    Embedding(std::size_t vocab_size, std::size_t dim, uint64_t seed = 42);

    // indices: (B*T) flattened -> returns (B*T, dim)
    Tensor forward_indices(const std::vector<int>& indices);
    Tensor forward(const Tensor& /*unused*/) override {
        throw std::runtime_error("Embedding::forward expects indices; use forward_indices");
    }
    std::vector<ParamRef> parameters() override;
    std::string name() const override { return "Embedding"; }

    Tensor weight; // (vocab_size, dim)
    std::size_t vocab_size;
    std::size_t dim;
};

class RMSNorm : public Module {
public:
    RMSNorm(std::size_t dim, float eps = 1e-5f);
    Tensor forward(const Tensor& input) override; // (B, D)
    std::vector<ParamRef> parameters() override;
    std::string name() const override { return "RMSNorm"; }

    Tensor weight; // (D)
    float eps;
};

// ---------------------------------------------------------------------------
// Osmium GLR Block (Phase 1 selected architecture component)
// "Gated Linear Recurrent" block: linear-recurrent sequence mixing + SwiGLU FFN.
// This is NOT a Transformer self-attention block. It uses a recurrent state
// update (O(T*D) per sequence) instead of quadratic attention (O(T^2*D)).
// ---------------------------------------------------------------------------
struct GLRConfig {
    std::size_t vocab_size = 256;
    std::size_t dim = 64;
    std::size_t hidden_dim = 128; // FFN hidden
    std::size_t num_layers = 2;
    std::size_t seq_len = 32;
    float eps = 1e-5f;
};

// Exact parameter-count estimate from the current GLR implementation; does not allocate tensors.
std::size_t glr_model_parameter_count(const GLRConfig& cfg);

class GLRBlock : public Module {
public:
    GLRBlock(std::size_t dim, std::size_t hidden_dim, float eps = 1e-5f, uint64_t seed = 42);

    // Input: (T, D) for a single sequence (Phase 1 simple form).
    // Returns: (T, D)
    Tensor forward(const Tensor& input) override;
    std::vector<ParamRef> parameters() override;
    std::string name() const override { return "GLRBlock"; }

    // Mixer projections
    Tensor w_r; // (D,D)
    Tensor w_k; // (D,D)
    Tensor w_v; // (D,D)
    Tensor w_g; // (D,D)
    Tensor w_o; // (D,D)
    Tensor decay; // (1,D) learnable decay logits
    // FFN
    Tensor w_up;   // (D,H)
    Tensor w_gate; // (D,H)
    Tensor w_down; // (H,D)
    // Norms
    Tensor norm1_w; // (D)
    Tensor norm2_w; // (D)
    std::size_t dim_;
    std::size_t hidden_;
    float eps_;
};

class OsmiumTinyGLRModel : public Module {
public:
    explicit OsmiumTinyGLRModel(const GLRConfig& cfg);

    // Forward over token ids for one sequence. Returns logits (T, vocab_size).
    Tensor forward_tokens(const std::vector<int>& tokens);
    Tensor forward(const Tensor& /*unused*/) override {
        throw std::runtime_error("Use forward_tokens");
    }
    std::vector<ParamRef> parameters() override;
    std::string name() const override { return "OsmiumTinyGLRModel"; }

    GLRConfig cfg;
    Tensor embed; // (V,D)
    std::vector<std::unique_ptr<GLRBlock>> blocks;
    Tensor final_norm; // (D)
    Tensor lm_head;    // (D,V)
};

// A tiny MLP for end-to-end smoke/training tests.
class TinyMLP : public Module {
public:
    TinyMLP(std::size_t in_dim, std::size_t hidden, std::size_t out_dim, uint64_t seed = 42);
    Tensor forward(const Tensor& input) override; // (B,in_dim) -> (B,out_dim)
    std::vector<ParamRef> parameters() override;
    std::string name() const override { return "TinyMLP"; }

    Linear fc1;
    Linear fc2;
};

} // namespace osmium
