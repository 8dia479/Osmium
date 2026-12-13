#pragma once
#include "optimizer.hpp"
#include "utils.hpp"
#include "checkpoint.hpp"
#include "../memory/allocator.hpp"
#include <chrono>
#include <iostream>
#include <string>
#include <vector>

namespace osmium {

struct StepMetrics {
    std::size_t step = 0;
    float loss = 0.0f;
    float grad_norm = 0.0f;
    double step_ms = 0.0;
    double forward_ms = 0.0;
    double backward_ms = 0.0;
    double optim_ms = 0.0;
    std::size_t tokens = 0;
    std::size_t memory_peak_bytes = 0;
};

class Profiler {
public:
    void begin_step() { t_step_ = now_(); }
    void begin_forward() { t_fwd_ = now_(); }
    void end_forward() { fwd_ms_ = ms_(t_fwd_); }
    void begin_backward() { t_bwd_ = now_(); }
    void end_backward() { bwd_ms_ = ms_(t_bwd_); }
    void begin_optim() { t_opt_ = now_(); }
    void end_optim() { opt_ms_ = ms_(t_opt_); }
    StepMetrics end_step(std::size_t step, float loss, float grad_norm, std::size_t tokens) {
        StepMetrics m;
        m.step = step; m.loss = loss; m.grad_norm = grad_norm;
        m.step_ms = ms_(t_step_);
        m.forward_ms = fwd_ms_; m.backward_ms = bwd_ms_; m.optim_ms = opt_ms_;
        m.tokens = tokens;
        m.memory_peak_bytes = MemoryManager::instance().stats().peak_bytes;
        history_.push_back(m);
        return m;
    }
    const std::vector<StepMetrics>& history() const { return history_; }

    static void print(const StepMetrics& m) {
        double tok_s = (m.tokens > 0 && m.step_ms > 0) ? (m.tokens / (m.step_ms / 1000.0)) : 0.0;
        std::cout << "step=" << m.step
                  << " loss=" << m.loss
                  << " grad_norm=" << m.grad_norm
                  << " step_ms=" << m.step_ms
                  << " fwd_ms=" << m.forward_ms
                  << " bwd_ms=" << m.backward_ms
                  << " opt_ms=" << m.optim_ms
                  << " tok/s=" << tok_s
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

} // namespace osmium
