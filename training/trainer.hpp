#pragma once
#include "optimizer.hpp"
#include "utils.hpp"
#include "checkpoint.hpp"
#include "../core/ops.hpp"
#include "../memory/allocator.hpp"
#include <chrono>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <string>
#include <vector>
#include <fstream>

namespace osmium {

inline Tensor slice_rows(const Tensor& t, std::size_t start, std::size_t count) {
    if (!t.defined() || t.ndim() == 0) throw std::runtime_error("slice_rows: invalid tensor");
    std::size_t n = t.shape()[0];
    if (start + count > n) throw std::runtime_error("slice_rows: out of range");
    Shape s = t.shape(); s[0] = count;
    Tensor out = Tensor::zeros(s, t.dtype(), t.device(), false);
    std::size_t row_elems = t.numel() / n;
    std::copy(t.data() + start * row_elems, t.data() + (start + count) * row_elems, out.data());
    return out;
}

// Auto-split a full batch into microbatch closures for Trainer::train_step().
// forward_fn: (const Tensor& inputs) -> Tensor predictions/logits
// loss_fn:    (const Tensor& pred, const Tensor& targets) -> scalar Tensor
inline std::vector<std::function<Tensor()>> make_microbatches(
    const Tensor& inputs,
    const Tensor& targets,
    std::size_t microbatch_size,
    const std::function<Tensor(const Tensor&)>& forward_fn,
    const std::function<Tensor(const Tensor&, const Tensor&)>& loss_fn) {
    std::size_t n = inputs.shape()[0];
    if (microbatch_size == 0 || microbatch_size > n) microbatch_size = n;
    std::vector<std::function<Tensor()>> mbs;
    for (std::size_t start = 0; start < n; start += microbatch_size) {
        std::size_t count = std::min(microbatch_size, n - start);
        Tensor in = slice_rows(inputs, start, count);
        Tensor tgt = slice_rows(targets, start, count);
        mbs.push_back([=]() { return loss_fn(forward_fn(in), tgt); });
    }
    return mbs;
}

struct StepMetrics {
    std::size_t step = 0;
    float loss = 0.0f;
    float grad_norm = 0.0f;
    double step_ms = 0.0;
    double forward_ms = 0.0;
    double backward_ms = 0.0;
    double optim_ms = 0.0;
    std::size_t tokens = 0;
    double tokens_per_sec = 0.0;
    std::size_t memory_peak_bytes = 0;
    float lr = 0.0f;
};

class ConstantLRScheduler : public LRScheduler {
public:
    explicit ConstantLRScheduler(float lr) : lr_(lr) {}
    float lr_at(std::size_t) const override { return lr_; }
    std::string name() const override { return "constant"; }
    std::vector<uint8_t> save_state() const override {
        std::vector<uint8_t> out; optimizer_state_detail::put_f32(out, lr_); return out;
    }
    bool load_state(const std::vector<uint8_t>& state) override {
        optimizer_state_detail::Reader r{state}; float lr=0;
        if (!r.f32(lr) || r.pos != state.size() || lr < 0.0f) return false;
        lr_ = lr; return true;
    }
private:
    float lr_;
};

class CosineLRScheduler : public LRScheduler {
public:
    CosineLRScheduler(float base_lr, std::size_t warmup_steps, std::size_t total_steps, float min_lr = 0.0f)
        : base_(base_lr), warmup_(warmup_steps), total_(total_steps), min_lr_(min_lr) {}
    float lr_at(std::size_t step) const override {
        if (total_ == 0) return base_;
        if (step < warmup_) return base_ * static_cast<float>(step + 1) / static_cast<float>(warmup_ ? warmup_ : 1);
        if (step >= total_) return min_lr_;
        std::size_t t = step - warmup_;
        std::size_t d = total_ > warmup_ ? (total_ - warmup_) : 1;
        float cosv = 0.5f * (1.0f + std::cos(3.14159265358979323846f * static_cast<float>(t) / static_cast<float>(d)));
        return min_lr_ + (base_ - min_lr_) * cosv;
    }
    std::string name() const override { return "cosine"; }
    std::vector<uint8_t> save_state() const override {
        std::vector<uint8_t> out;
        optimizer_state_detail::put_f32(out, base_);
        optimizer_state_detail::put_u64(out, warmup_);
        optimizer_state_detail::put_u64(out, total_);
        optimizer_state_detail::put_f32(out, min_lr_);
        return out;
    }
    bool load_state(const std::vector<uint8_t>& state) override {
        optimizer_state_detail::Reader r{state}; float base=0,min_lr=0; uint64_t warm=0,total=0;
        if (!r.f32(base) || !r.u64(warm) || !r.u64(total) || !r.f32(min_lr) || r.pos != state.size() ||
            warm > std::numeric_limits<std::size_t>::max() || total > std::numeric_limits<std::size_t>::max() || base < 0.0f || min_lr < 0.0f) return false;
        base_=base; warmup_=static_cast<std::size_t>(warm); total_=static_cast<std::size_t>(total); min_lr_=min_lr; return true;
    }
private:
    float base_; std::size_t warmup_; std::size_t total_; float min_lr_;
};

class StepLRScheduler : public LRScheduler {
public:
    StepLRScheduler(float base_lr, std::size_t decay_every, float gamma)
        : base_(base_lr), every_(decay_every), gamma_(gamma) {}
    float lr_at(std::size_t step) const override {
        if (every_ == 0) return base_;
        std::size_t n = step / every_;
        return base_ * std::pow(gamma_, static_cast<float>(n));
    }
    std::string name() const override { return "step"; }
    std::vector<uint8_t> save_state() const override {
        std::vector<uint8_t> out;
        optimizer_state_detail::put_f32(out, base_);
        optimizer_state_detail::put_u64(out, every_);
        optimizer_state_detail::put_f32(out, gamma_);
        return out;
    }
    bool load_state(const std::vector<uint8_t>& state) override {
        optimizer_state_detail::Reader r{state}; float base=0,gamma=0; uint64_t every=0;
        if (!r.f32(base) || !r.u64(every) || !r.f32(gamma) || r.pos != state.size() ||
            every > std::numeric_limits<std::size_t>::max() || base < 0.0f || gamma < 0.0f) return false;
        base_=base; every_=static_cast<std::size_t>(every); gamma_=gamma; return true;
    }
private:
    float base_; std::size_t every_; float gamma_;
};

class Profiler {
public:
    void begin_step() { t_step_ = now_(); fwd_ms_ = bwd_ms_ = opt_ms_ = 0; }
    void begin_forward() { t_fwd_ = now_(); }
    void end_forward() { fwd_ms_ += ms_(t_fwd_); }
    void begin_backward() { t_bwd_ = now_(); }
    void end_backward() { bwd_ms_ += ms_(t_bwd_); }
    void begin_optim() { t_opt_ = now_(); }
    void end_optim() { opt_ms_ += ms_(t_opt_); }
    StepMetrics end_step(std::size_t step, float loss, float grad_norm, std::size_t tokens, float lr = 0.0f) {
        StepMetrics m;
        m.step = step; m.loss = loss; m.grad_norm = grad_norm;
        m.step_ms = ms_(t_step_);
        m.forward_ms = fwd_ms_; m.backward_ms = bwd_ms_; m.optim_ms = opt_ms_;
        m.tokens = tokens;
        m.tokens_per_sec = (m.tokens > 0 && m.step_ms > 0) ? (m.tokens / (m.step_ms / 1000.0)) : 0.0;
        m.memory_peak_bytes = MemoryManager::instance().stats().peak_bytes;
        m.lr = lr;
        history_.push_back(m);
        return m;
    }
    const std::vector<StepMetrics>& history() const { return history_; }

    static void print(const StepMetrics& m) {
        std::cout << "step=" << m.step
                  << " loss=" << m.loss
                  << " grad_norm=" << m.grad_norm
                  << " lr=" << m.lr
                  << " step_ms=" << m.step_ms
                  << " fwd_ms=" << m.forward_ms
                  << " bwd_ms=" << m.backward_ms
                  << " opt_ms=" << m.optim_ms
                  << " tok/s=" << m.tokens_per_sec
                  << " peak_mem=" << m.memory_peak_bytes
                  << "\n";
    }

private:
    using Clock = std::chrono::steady_clock;
    static Clock::time_point now_() { return Clock::now(); }
    static double ms_(Clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
    Clock::time_point t_step_{}, t_fwd_{}, t_bwd_{}, t_opt_{};
    double fwd_ms_ = 0, bwd_ms_ = 0, opt_ms_ = 0;
    std::vector<StepMetrics> history_;
};

struct TrainConfig {
    std::size_t steps = 100;
    std::size_t grad_accum_steps = 1;
    float max_grad_norm = 1.0f;
    bool clip_grad = true;
    bool check_finite = true;
    std::size_t log_every = 10;
    std::size_t ckpt_every = 0; // 0 = disabled
    std::string ckpt_path;
};

class Trainer {
public:
    Trainer(std::vector<ParamRef> params, Optimizer& opt, TrainConfig cfg)
        : params_(std::move(params)), opt_(opt), cfg_(std::move(cfg)) {
        current_lr_ = opt_.get_lr();
        base_lr_ = current_lr_;
    }

    void set_lr_scheduler(LRScheduler* sched) { lr_sched_ = sched; mutable_lr_sched_ = sched; }
    void set_lr_scheduler(const LRScheduler* sched) { lr_sched_ = sched; mutable_lr_sched_ = nullptr; }
    void set_lr_scheduler(std::nullptr_t) { lr_sched_ = nullptr; mutable_lr_sched_ = nullptr; }
    void set_base_lr(float lr) { base_lr_ = lr; current_lr_ = lr; }
    void set_resume_state(const TrainingResumeState& state) { resume_state_ = state; }
    const TrainingResumeState& resume_state() const { return resume_state_; }
    // The next zero-based train_step index; global_step counts completed optimizer updates.
    std::size_t next_step_index() const { return resume_state_.global_step; }
    bool load_training_state(const std::string& path) {
        if (!load_training_checkpoint_v3(path, params_, opt_, mutable_lr_sched_, resume_state_)) return false;
        current_lr_ = opt_.get_lr();
        return true;
    }
    bool load_training_state(const std::string& path, const TrainingResumeRequirements& requirements) {
        if (!load_training_checkpoint_v3(path, params_, opt_, mutable_lr_sched_, resume_state_, nullptr, &requirements)) return false;
        current_lr_ = opt_.get_lr();
        return true;
    }
    bool save_training_state(const std::string& path, float loss = 0.0f) const {
        return save_training_checkpoint_v3(path, params_, opt_, lr_sched_, resume_state_, loss);
    }

    // Runs one optimizer step. Each microbatch closure returns a scalar loss Tensor.
    // The Trainer scales loss by 1/microbatches.size() before backward for gradient accumulation.
    StepMetrics train_step(const std::vector<std::function<Tensor()>>& microbatches,
                           std::size_t tokens_in_step,
                           std::size_t step_index) {
        if (microbatches.empty()) throw std::runtime_error("Trainer: no microbatches");
        if (step_index == std::numeric_limits<std::size_t>::max())
            throw std::overflow_error("Trainer: step index cannot be incremented");
        if (cfg_.grad_accum_steps > 0 && microbatches.size() != cfg_.grad_accum_steps) {
            // allow mismatch but warn by using actual count
        }
        float lr = current_lr_;
        if (lr_sched_) {
            lr = lr_sched_->lr_at(step_index);
            current_lr_ = lr;
            opt_.set_lr(lr);
        }

        prof_.begin_step();
        zero_grad(params_);
        float loss_sum = 0.0f;
        const float scale = 1.0f / static_cast<float>(microbatches.size());
        for (auto& mb : microbatches) {
            prof_.begin_forward();
            Tensor loss = mb();
            prof_.end_forward();
            if (!loss.defined() || loss.numel() != 1) throw std::runtime_error("Trainer: microbatch must return scalar loss");
            float lv = loss.data()[0];
            if (cfg_.check_finite) check_tensor_finite(loss, "loss");
            loss_sum += lv;
            Tensor scaled = ops::mul_scalar(loss, scale);
            prof_.begin_backward();
            scaled.backward();
            prof_.end_backward();
        }
        float grad_norm = 0.0f;
        if (cfg_.clip_grad) grad_norm = clip_grad_norm(params_, cfg_.max_grad_norm);
        else {
            // compute norm for logging
            grad_norm = clip_grad_norm(params_, 1e30f);
            // clip_grad_norm scaled nothing because max_norm huge
        }
        prof_.begin_optim();
        opt_.step();
        prof_.end_optim();
        resume_state_.global_step = step_index + 1;

        float avg_loss = loss_sum / static_cast<float>(microbatches.size());
        StepMetrics m = prof_.end_step(step_index, avg_loss, grad_norm, tokens_in_step, lr);

        if (cfg_.log_every > 0 && (step_index % cfg_.log_every == 0)) {
            Profiler::print(m);
        }
        const std::size_t completed_steps = step_index + 1;
        if (cfg_.ckpt_every > 0 && !cfg_.ckpt_path.empty() && (completed_steps % cfg_.ckpt_every == 0)) {
            resume_state_.global_step = completed_steps;
            resume_state_.gradient_accumulation_progress = 0;
            resume_state_.accumulated_gradients.clear();
            if (!save_training_checkpoint_v3(cfg_.ckpt_path, params_, opt_, lr_sched_, resume_state_, avg_loss))
                throw std::runtime_error("Trainer: failed to save v3 training checkpoint: " + cfg_.ckpt_path);
        }
        return m;
    }

    const std::vector<StepMetrics>& history() const { return prof_.history(); }
    const TrainConfig& config() const { return cfg_; }
    std::vector<ParamRef>& params() { return params_; }

private:
    std::vector<ParamRef> params_;
    Optimizer& opt_;
    TrainConfig cfg_;
    Profiler prof_;
    const LRScheduler* lr_sched_ = nullptr;
    LRScheduler* mutable_lr_sched_ = nullptr;
    TrainingResumeState resume_state_;
    float base_lr_ = 0.0f;
    float current_lr_ = 0.0f;
};

} // namespace osmium
