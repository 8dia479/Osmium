#pragma once
#include "tensor.hpp"

namespace osmium {
namespace ops {

void set_num_threads(int n);
int get_num_threads();

// Elementwise binary (same shape)
Tensor add(const Tensor& a, const Tensor& b);
Tensor sub(const Tensor& a, const Tensor& b);
Tensor mul(const Tensor& a, const Tensor& b);

// Scalar ops
Tensor add_scalar(const Tensor& a, float s);
Tensor mul_scalar(const Tensor& a, float s);

// Matrix multiply: (M,K) x (K,N) -> (M,N)
Tensor matmul(const Tensor& a, const Tensor& b);

// Single-sequence causal multi-head self-attention, q/k/v: (T,D), D divisible by heads.
Tensor causal_multihead_attention(const Tensor& q, const Tensor& k, const Tensor& v, std::size_t heads);

// Transpose 2D: (M,N) -> (N,M)
Tensor transpose(const Tensor& a);

// Activations
Tensor relu(const Tensor& a);
Tensor sigmoid(const Tensor& a);
Tensor tanh_act(const Tensor& a);
Tensor silu(const Tensor& a);
Tensor gelu(const Tensor& a); // tanh approximation

// Elementwise unary
Tensor exp(const Tensor& a);
Tensor log(const Tensor& a);
Tensor neg(const Tensor& a);

// Reductions
Tensor sum(const Tensor& a);          // scalar
Tensor mean(const Tensor& a);         // scalar
Tensor sum_rows(const Tensor& a);     // (M,N) -> (1,N)  (keeps 2D)
Tensor mean_rows(const Tensor& a);    // (M,N) -> (1,N)

// Softmax / losses
Tensor softmax_last_dim(const Tensor& a);          // (M,N)
Tensor log_softmax_last_dim(const Tensor& a);     // (M,N)
Tensor cross_entropy(const Tensor& logits, const Tensor& targets_one_hot); // scalar mean loss
Tensor cross_entropy_indices(const Tensor& logits, const std::vector<int>& targets); // scalar mean loss

// Embedding: weight (V,D), indices (B,T) as int32 stored in float vector -> (B,T,D)
// Phase 1: indices passed as vector<int> for simplicity.
Tensor embedding(const Tensor& weight, const std::vector<int>& indices, std::size_t seq_len);

// LayerNorm (last dim) / RMSNorm
Tensor rms_norm(const Tensor& x, const Tensor& weight, float eps = 1e-5f);
Tensor layer_norm(const Tensor& x, const Tensor& weight, const Tensor& bias, float eps = 1e-5f);

// Gather rows by indices: weight (V,D), indices [n] -> (n,D)
Tensor gather_rows(const Tensor& weight, const std::vector<int>& indices);

// Concat/slice helpers
Tensor row_slice(const Tensor& x, std::size_t start, std::size_t count); // (M,N) -> (count,N)

} // namespace ops
} // namespace osmium
