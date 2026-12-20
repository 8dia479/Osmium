#include "model.hpp"
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace osmium {

static Tensor xavier(std::size_t fan_in, std::size_t fan_out, const Shape& shape, uint64_t seed) {
    float stddev = std::sqrt(2.0f / static_cast<float>(fan_in + fan_out));
    return Tensor::randn(shape, 0.0f, stddev, seed, DType::F32, Device::cpu(), true);
}

Linear::Linear(std::size_t in_features, std::size_t out_features, bool bias_, uint64_t seed)
    : use_bias(bias_) {
    weight = xavier(in_features, out_features, {in_features, out_features}, seed);
    if (use_bias) {
        bias = Tensor::zeros({1, out_features}, DType::F32, Device::cpu(), true);
    }
}

Tensor Linear::forward(const Tensor& input) {
    // input: (B, in)
    Tensor y = ops::matmul(input, weight);
    if (use_bias) {
        // broadcast bias (1,out) to (B,out) manually
        if (y.shape()[0] == 1) {
            y = ops::add(y, bias);
        } else {
            // expand bias
            std::size_t B = y.shape()[0];
            std::size_t O = y.shape()[1];
            std::vector<float> expanded(B * O);
            for (std::size_t b=0;b<B;++b) std::copy(bias.data(), bias.data()+O, expanded.data()+b*O);
            Tensor b2 = Tensor::from_vector(expanded, {B,O}, DType::F32, Device::cpu(), bias.requires_grad());
            // Need to wire bias grad manually through expand? Simpler: loop add.
            // Use a simple approach: add row by row via ops by constructing.
            // Easier: just do manual expand with autograd support.
            // We'll implement by repeating add of bias rows.
            Tensor out = y;
            // make bias broadcast: create (B,O) that shares grad with bias
            Tensor bexp = Tensor::zeros({B,O}, DType::F32, Device::cpu(), true);
            for (std::size_t b=0;b<B;++b) for (std::size_t o=0;o<O;++o) bexp.data()[b*O+o] = bias.data()[o];
            // Wire backward for bexp -> bias
            {
                auto out_impl = bexp.impl_ptr();
                auto bias_impl = bias.impl_ptr();
                auto fn = std::make_shared<GradFn>();
                fn->name = "BiasBroadcastBackward";
                fn->inputs.push_back(Edge{bias_impl, bias_impl->grad_fn});
                fn->backward = [bias_impl, out_impl, B, O](const Tensor&) {
                    if (!bias_impl->requires_grad) return;
                    if (!bias_impl->grad) bias_impl->grad = std::make_shared<TensorImpl>(Shape{1,O}, DType::F32, Device::cpu(), false);
                    const float* go = out_impl->grad->data();
                    for (std::size_t b=0;b<B;++b) for (std::size_t o=0;o<O;++o) bias_impl->grad->data()[o] += go[b*O+o];
                };
                out_impl->grad_fn = fn;
            }
            y = ops::add(out, bexp);
        }
    }
    return y;
}

std::vector<ParamRef> Linear::parameters() {
    std::vector<ParamRef> p;
    p.push_back({"weight", weight});
    if (use_bias) p.push_back({"bias", bias});
    return p;
}

Embedding::Embedding(std::size_t vocab_size_, std::size_t dim_, uint64_t seed)
    : vocab_size(vocab_size_), dim(dim_) {
    weight = Tensor::randn({vocab_size, dim}, 0.0f, 0.02f, seed, DType::F32, Device::cpu(), true);
}

Tensor Embedding::forward_indices(const std::vector<int>& indices) {
    return ops::gather_rows(weight, indices);
}

std::vector<ParamRef> Embedding::parameters() {
    return {{"weight", weight}};
}

RMSNorm::RMSNorm(std::size_t dim, float eps_) : eps(eps_) {
    weight = Tensor::ones({dim}, DType::F32, Device::cpu(), true);
}

Tensor RMSNorm::forward(const Tensor& input) {
    return ops::rms_norm(input, weight, eps);
}

std::vector<ParamRef> RMSNorm::parameters() { return {{"weight", weight}}; }

// ---- GLR Block ----

std::size_t glr_model_parameter_count(const GLRConfig& cfg) {
    if (cfg.vocab_size == 0 || cfg.dim == 0 || cfg.hidden_dim == 0 || cfg.num_layers == 0)
        throw std::invalid_argument("glr_model_parameter_count: dimensions and layer count must be positive");
    const std::size_t d2 = checked_mul_size(cfg.dim, cfg.dim, "GLR parameter count");
    const std::size_t dh = checked_mul_size(cfg.dim, cfg.hidden_dim, "GLR parameter count");
    const std::size_t per_layer = checked_add_size(
        checked_add_size(checked_mul_size(5, d2, "GLR parameter count"),
                         checked_mul_size(3, dh, "GLR parameter count"), "GLR parameter count"),
        checked_mul_size(3, cfg.dim, "GLR parameter count"), "GLR parameter count");
    const std::size_t embedding_and_head = checked_mul_size(
        2, checked_mul_size(cfg.vocab_size, cfg.dim, "GLR parameter count"), "GLR parameter count");
    return checked_add_size(
        checked_add_size(embedding_and_head, cfg.dim, "GLR parameter count"),
        checked_mul_size(cfg.num_layers, per_layer, "GLR parameter count"), "GLR parameter count");
}

GLRBlock::GLRBlock(std::size_t dim, std::size_t hidden_dim, float eps, uint64_t seed)
    : dim_(dim), hidden_(hidden_dim), eps_(eps) {
    w_r = xavier(dim, dim, {dim, dim}, seed + 1);
    w_k = xavier(dim, dim, {dim, dim}, seed + 2);
    w_v = xavier(dim, dim, {dim, dim}, seed + 3);
    w_g = xavier(dim, dim, {dim, dim}, seed + 4);
    w_o = xavier(dim, dim, {dim, dim}, seed + 5);
    decay = Tensor::full({1, dim}, 2.0f, DType::F32, Device::cpu(), true); // sigmoid(2)=~0.88
    w_up = xavier(dim, hidden_dim, {dim, hidden_dim}, seed + 6);
    w_gate = xavier(dim, hidden_dim, {dim, hidden_dim}, seed + 7);
    w_down = xavier(hidden_dim, dim, {hidden_dim, dim}, seed + 8);
    norm1_w = Tensor::ones({dim}, DType::F32, Device::cpu(), true);
    norm2_w = Tensor::ones({dim}, DType::F32, Device::cpu(), true);
}

static Tensor row_at(const Tensor& x, std::size_t row) {
    // x: (T,D) -> (1,D)
    std::size_t D = x.shape()[1];
    bool need_grad = GradMode::is_enabled() && x.requires_grad();
    Tensor out = Tensor::zeros({1,D}, DType::F32, Device::cpu(), need_grad);
    std::copy(x.data() + row*D, x.data() + (row+1)*D, out.data());
    if (need_grad) {
        auto out_impl = out.impl_ptr();
        auto x_impl = x.impl_ptr();
        auto fn = std::make_shared<GradFn>();
        fn->name = "RowAtBackward";
        fn->inputs.push_back(Edge{x_impl, x_impl->grad_fn});
        fn->backward = [x_impl, out_impl, row, D](const Tensor&) {
            if (!x_impl->requires_grad) return;
            if (!x_impl->grad) x_impl->grad = std::make_shared<TensorImpl>(x_impl->shape, DType::F32, Device::cpu(), false);
            for (std::size_t d=0; d<D; ++d) x_impl->grad->data()[row*D+d] += out_impl->grad->data()[d];
        };
        out_impl->grad_fn = fn;
    }
    return out;
}

static Tensor concat_rows(const std::vector<Tensor>& rows) {
    if (rows.empty()) throw std::runtime_error("concat_rows: empty");
    std::size_t T = rows.size();
    std::size_t D = rows[0].shape()[1];
    bool rg = GradMode::is_enabled() && std::any_of(rows.begin(), rows.end(), [](const Tensor& r){ return r.requires_grad(); });
    Tensor out = Tensor::zeros({T,D}, DType::F32, Device::cpu(), rg);
    for (std::size_t t=0;t<T;++t) std::copy(rows[t].data(), rows[t].data()+D, out.data()+t*D);
    // Wire backward
    if (rg) {
        auto out_impl = out.impl_ptr();
        auto fn = std::make_shared<GradFn>();
        fn->name = "ConcatRowsBackward";
        std::vector<TensorPtr> row_impls;
        row_impls.reserve(T);
        for (auto& r : rows) { row_impls.push_back(r.impl_ptr()); fn->inputs.push_back(Edge{r.impl_ptr(), r.impl_ptr()->grad_fn}); }
        fn->backward = [row_impls, out_impl, T, D](const Tensor&) {
            const float* go = out_impl->grad->data();
            for (std::size_t t=0;t<T;++t) {
                auto& ri = row_impls[t];
                if (!ri->requires_grad) continue;
                if (!ri->grad) ri->grad = std::make_shared<TensorImpl>(ri->shape, DType::F32, Device::cpu(), false);
                for (std::size_t d=0; d<D; ++d) ri->grad->data()[d] += go[t*D+d];
            }
        };
        out_impl->grad_fn = fn;
    }
    return out;
}

Tensor GLRBlock::forward(const Tensor& input) {
    // input: (T,D)
    if (input.ndim() != 2) throw std::runtime_error("GLRBlock expects (T,D)");
    std::size_t T = input.shape()[0];
    std::size_t D = input.shape()[1];
    if (D != dim_) throw std::runtime_error("GLRBlock dim mismatch");

    // Pre-norm
    Tensor x = ops::rms_norm(input, norm1_w, eps_);

    // Per-token linear recurrence.
    // state: (1,D)
    Tensor state = Tensor::zeros({1,D}, DType::F32, Device::cpu(), true);
    Tensor a = ops::sigmoid(decay); // (1,D)
    std::vector<Tensor> ys;
    ys.reserve(T);
    for (std::size_t t=0;t<T;++t) {
        Tensor xt = row_at(x, t);                 // (1,D)
        Tensor r = ops::matmul(xt, w_r);           // (1,D)
        Tensor k = ops::matmul(xt, w_k);           // (1,D)
        Tensor v = ops::matmul(xt, w_v);           // (1,D)
        Tensor g = ops::sigmoid(ops::matmul(xt, w_g)); // (1,D)
        // state = a*state + k*v
        Tensor kv = ops::mul(k, v);
        Tensor astate = ops::mul(a, state);
        state = ops::add(astate, kv);
        // y = g * (r * state_normalized_scalar) - simplified mixing
        // keep it simple: y = g * (r * tanh(state))
        Tensor st = ops::tanh_act(state);
        Tensor y = ops::mul(g, ops::mul(r, st));
        ys.push_back(y);
    }
    Tensor mixed = concat_rows(ys); // (T,D)
    Tensor proj = ops::matmul(mixed, w_o); // (T,D)

    // Residual
    Tensor h = ops::add(input, proj);

    // FFN (SwiGLU) with pre-norm
    Tensor hn = ops::rms_norm(h, norm2_w, eps_);
    Tensor up = ops::matmul(hn, w_up);     // (T,H)
    Tensor gate = ops::silu(ops::matmul(hn, w_gate)); // (T,H)
    Tensor ffn = ops::matmul(ops::mul(up, gate), w_down); // (T,D)
    Tensor out = ops::add(h, ffn);
    return out;
}

std::vector<ParamRef> GLRBlock::parameters() {
    return {
        {"w_r", w_r}, {"w_k", w_k}, {"w_v", w_v}, {"w_g", w_g}, {"w_o", w_o},
        {"decay", decay},
        {"w_up", w_up}, {"w_gate", w_gate}, {"w_down", w_down},
        {"norm1_w", norm1_w}, {"norm2_w", norm2_w}
    };
}

// ---- Tiny GLR Model ----

OsmiumTinyGLRModel::OsmiumTinyGLRModel(const GLRConfig& cfg_) : cfg(cfg_) {
    embed = Tensor::randn({cfg.vocab_size, cfg.dim}, 0.0f, 0.02f, 100, DType::F32, Device::cpu(), true);
    for (std::size_t i = 0; i < cfg.num_layers; ++i) {
        blocks.push_back(std::make_unique<GLRBlock>(cfg.dim, cfg.hidden_dim, cfg.eps, 200 + i * 10));
    }
    final_norm = Tensor::ones({cfg.dim}, DType::F32, Device::cpu(), true);
    lm_head = xavier(cfg.dim, cfg.vocab_size, {cfg.dim, cfg.vocab_size}, 999);
}

Tensor OsmiumTinyGLRModel::forward_tokens(const std::vector<int>& tokens) {
    // tokens: (T)
    Tensor x = ops::gather_rows(embed, tokens); // (T,D)
    for (auto& b : blocks) x = b->forward(x);
    x = ops::rms_norm(x, final_norm, cfg.eps);
    Tensor logits = ops::matmul(x, lm_head); // (T,V)
    return logits;
}

std::vector<ParamRef> OsmiumTinyGLRModel::parameters() {
    std::vector<ParamRef> p;
    p.push_back({"embed", embed});
    for (std::size_t i=0;i<blocks.size();++i) {
        for (auto& bp : blocks[i]->parameters()) {
            p.push_back({"blocks."+std::to_string(i)+"."+bp.name, bp.tensor});
        }
    }
    p.push_back({"final_norm", final_norm});
    p.push_back({"lm_head", lm_head});
    return p;
}

// ---- TinyMLP ----

TinyMLP::TinyMLP(std::size_t in_dim, std::size_t hidden, std::size_t out_dim, uint64_t seed)
    : fc1(in_dim, hidden, true, seed), fc2(hidden, out_dim, true, seed+1) {}

Tensor TinyMLP::forward(const Tensor& input) {
    Tensor h = fc1.forward(input);
    h = ops::relu(h);
    h = fc2.forward(h);
    return h;
}

std::vector<ParamRef> TinyMLP::parameters() {
    auto p = fc1.parameters();
    auto p2 = fc2.parameters();
    p[0].name = "fc1.weight"; p[1].name = "fc1.bias";
    p2[0].name = "fc2.weight"; p2[1].name = "fc2.bias";
    p.insert(p.end(), p2.begin(), p2.end());
    return p;
}

} // namespace osmium
