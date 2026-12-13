#pragma once
#include "../core/tensor.hpp"
#include "../core/ops.hpp"
#include <functional>
#include <vector>

namespace osmium {

// Activation checkpointing wrapper.
// Runs fn(inputs) without graph to save memory; recomputes during backward.
// fn must be deterministic given the same inputs.
inline Tensor checkpointed(const std::function<Tensor(const std::vector<Tensor>&)>& fn,
                           const std::vector<Tensor>& inputs) {
    // Forward pass without graph.
    Tensor out_val;
    {
        NoGradGuard ng;
        out_val = fn(inputs);
    }
    // If no input needs grad, return detached value.
    bool any_req = false;
    for (auto& t : inputs) if (t.defined() && t.requires_grad()) { any_req = true; break; }
    if (!any_req || !GradMode::is_enabled()) return out_val;

    // Return a tensor with same values but with a recompute grad_fn.
    Tensor out = out_val.detach();
    out.set_requires_grad(true);

    auto out_impl = out.impl_ptr();
    auto fn_copy = fn;
    std::vector<TensorPtr> input_impls;
    std::vector<Tensor> input_copies = inputs;
    input_impls.reserve(inputs.size());
    auto grad_fn = std::make_shared<GradFn>();
    grad_fn->name = "CheckpointBackward";
    for (auto& in : input_copies) {
        input_impls.push_back(in.impl_ptr());
        grad_fn->inputs.push_back(Edge{in.impl_ptr(), in.impl_ptr()->grad_fn});
    }
    grad_fn->backward = [fn_copy, input_copies, out_impl](const Tensor&) mutable {
        // Recompute forward with grad enabled.
        // We need to make sure inputs still require grad for this recomputation.
        // Temporarily set requires_grad on inputs that participate.
        std::vector<bool> prev_req;
        prev_req.reserve(input_copies.size());
        for (auto& in : input_copies) {
            prev_req.push_back(in.impl() .requires_grad);
            if (in.impl().grad || in.impl().grad_fn || in.impl().requires_grad) {
                in.impl().requires_grad = true;
            }
        }
        Tensor recomputed;
        {
            // Ensure grad mode on for recompute
            bool prev = GradMode::is_enabled();
            GradMode::set_enabled(true);
            recomputed = fn_copy(input_copies);
            GradMode::set_enabled(prev);
        }
        // Seed recomputed output with outer output's grad and backward.
        if (recomputed.defined() && recomputed.impl().grad_fn) {
            // copy grad
            Tensor g = Tensor(recomputed.impl().grad ? recomputed.impl().grad : TensorPtr());
            // build grad tensor from out_impl->grad
            Tensor out_grad(out_impl->grad);
            recomputed.backward(out_grad);
        } else if (recomputed.defined()) {
            // no graph built (shouldn't happen) - nothing to propagate
        }
        // restore requires_grad flags? keep as-is; inputs were originally requiring grad.
        for (std::size_t i=0;i<input_copies.size();++i) {
            input_copies[i].impl().requires_grad = prev_req[i];
        }
    };
    out_impl->grad_fn = grad_fn;
    return out;
}

} // namespace osmium
