#pragma once
#include "../core/tensor.hpp"
#include <cmath>
#include <string>
#include <vector>

namespace osmium {

struct ParamRef {
    std::string name;
    Tensor tensor;
};

class Optimizer {
public:
    virtual ~Optimizer() = default;
    virtual void step() = 0;
    virtual void zero_grad() = 0;
    virtual std::string name() const = 0;
    virtual void set_lr(float) {}
    virtual float get_lr() const { return 0.0f; }
};

class SGDOptimizer : public Optimizer {
public:
    SGDOptimizer(std::vector<ParamRef> params, float lr, float momentum = 0.0f, float weight_decay = 0.0f)
        : params_(std::move(params)), lr_(lr), momentum_(momentum), weight_decay_(weight_decay) {
        velocities_.assign(params_.size(), std::vector<float>{});
    }

    void step() override {
        for (std::size_t p = 0; p < params_.size(); ++p) {
            auto& t = params_[p].tensor;
            if (!t.defined() || !t.has_grad()) continue;
            Tensor g = t.grad();
            if (velocities_[p].empty()) velocities_[p].assign(t.numel(), 0.0f);
            for (std::size_t i = 0; i < t.numel(); ++i) {
                float grad = g.data()[i];
                if (weight_decay_ != 0.0f) grad += weight_decay_ * t.data()[i];
                if (momentum_ != 0.0f) {
                    velocities_[p][i] = momentum_ * velocities_[p][i] + grad;
                    grad = velocities_[p][i];
                }
                t.data()[i] -= lr_ * grad;
            }
        }
    }

    void zero_grad() override {
        for (auto& p : params_) if (p.tensor.defined()) p.tensor.zero_grad();
    }

    std::string name() const override { return "SGD"; }
    void set_lr(float lr) override { lr_ = lr; }
    float get_lr() const override { return lr_; }

private:
    std::vector<ParamRef> params_;
    float lr_;
    float momentum_;
    float weight_decay_;
    std::vector<std::vector<float>> velocities_;
};

class AdamWOptimizer : public Optimizer {
public:
    AdamWOptimizer(std::vector<ParamRef> params, float lr = 1e-3f, float beta1 = 0.9f,
                   float beta2 = 0.999f, float eps = 1e-8f, float weight_decay = 0.01f)
        : params_(std::move(params)), lr_(lr), beta1_(beta1), beta2_(beta2), eps_(eps), weight_decay_(weight_decay) {
        m_.assign(params_.size(), {});
        v_.assign(params_.size(), {});
    }

    void step() override {
        step_++;
        for (std::size_t p = 0; p < params_.size(); ++p) {
            auto& t = params_[p].tensor;
            if (!t.defined() || !t.has_grad()) continue;
            Tensor g = t.grad();
            if (m_[p].empty()) { m_[p].assign(t.numel(), 0.0f); v_[p].assign(t.numel(), 0.0f); }
            for (std::size_t i = 0; i < t.numel(); ++i) {
                float grad = g.data()[i];
                // Decoupled weight decay
                t.data()[i] -= lr_ * weight_decay_ * t.data()[i];
                m_[p][i] = beta1_ * m_[p][i] + (1.0f - beta1_) * grad;
                v_[p][i] = beta2_ * v_[p][i] + (1.0f - beta2_) * grad * grad;
                float mhat = m_[p][i] / (1.0f - std::pow(beta1_, static_cast<float>(step_)));
                float vhat = v_[p][i] / (1.0f - std::pow(beta2_, static_cast<float>(step_)));
                t.data()[i] -= lr_ * mhat / (std::sqrt(vhat) + eps_);
            }
        }
    }

    void zero_grad() override {
        for (auto& p : params_) if (p.tensor.defined()) p.tensor.zero_grad();
    }

    std::string name() const override { return "AdamW"; }
    void set_lr(float lr) override { lr_ = lr; }
    float get_lr() const override { return lr_; }

private:
    std::vector<ParamRef> params_;
    float lr_, beta1_, beta2_, eps_, weight_decay_;
    std::vector<std::vector<float>> m_;
    std::vector<std::vector<float>> v_;
    std::size_t step_ = 0;
};

} // namespace osmium
