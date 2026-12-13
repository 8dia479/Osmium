#pragma once
#include "optimizer.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace osmium {

inline bool tensor_is_finite(const Tensor& t) {
    if (!t.defined()) return true;
    for (std::size_t i = 0; i < t.numel(); ++i) {
        float v = t.data()[i];
        if (!std::isfinite(v)) return false;
    }
    return true;
}

inline void check_tensor_finite(const Tensor& t, const std::string& name) {
    if (!t.defined()) return;
    for (std::size_t i = 0; i < t.numel(); ++i) {
        float v = t.data()[i];
        if (std::isnan(v)) throw std::runtime_error("NaN detected in tensor: " + name);
        if (std::isinf(v)) throw std::runtime_error("Inf detected in tensor: " + name);
    }
}

// Clips global gradient norm across params. Returns original norm.
inline float clip_grad_norm(std::vector<ParamRef>& params, float max_norm) {
    double total_sq = 0.0;
    for (auto& p : params) {
        if (!p.tensor.defined() || !p.tensor.has_grad()) continue;
        Tensor g = p.tensor.grad();
        for (std::size_t i = 0; i < g.numel(); ++i) {
            double v = g.data()[i];
            total_sq += v * v;
        }
    }
    float norm = static_cast<float>(std::sqrt(total_sq));
    if (norm > max_norm && norm > 0.0f) {
        float scale = max_norm / norm;
        for (auto& p : params) {
            if (!p.tensor.defined() || !p.tensor.has_grad()) continue;
            Tensor g = p.tensor.grad();
            for (std::size_t i = 0; i < g.numel(); ++i) g.data()[i] *= scale;
        }
    }
    return norm;
}

inline void zero_grad(std::vector<ParamRef>& params) {
    for (auto& p : params) if (p.tensor.defined()) p.tensor.zero_grad();
}

} // namespace osmium
