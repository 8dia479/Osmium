#pragma once
#include "../core/tensor.hpp"
#include "../core/ops.hpp"
#include <functional>
#include <utility>
#include <vector>

namespace osmium {

// Activation checkpointing wrapper.
// Runs fn(inputs) without graph to save memory; recomputes fn during backward.
// fn must be deterministic given the same inputs.
// This is a block-level friendly primitive: wrap a block forward as fn.
inline Tensor checkpointed(const std::function<Tensor(const std::vector<Tensor>&)>& fn,
                           const std::vector<Tensor>& inputs) {
    // Forward pass without graph (saves intermediate activations).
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
        // Recompute forward with grad enabled, but treat inputs as leaves for this
        // recomputation so we don't cascade into the outer graph (the outer backward
        // will visit those nodes itself).
        struct Saved { bool req; std::shared_ptr<GradFn> gf; };
        std::vector<Saved> saved;
        saved.reserve(input_copies.size());
        for (auto& in : input_copies) {
            saved.push_back({in.impl().requires_grad, in.impl().grad_fn});
            // Enable grad tracking for inputs that participate in autograd.
            if (saved.back().req || saved.back().gf || in.has_grad()) {
                in.impl().requires_grad = true;
            }
            // Cut the outer-graph link so recomputed.backward() stops at inputs.
            in.impl().grad_fn = nullptr;
        }

        Tensor recomputed;
        {
            bool prev = GradMode::is_enabled();
            GradMode::set_enabled(true);
            recomputed = fn_copy(input_copies);
            GradMode::set_enabled(prev);
        }

        // Backprop through recomputed subgraph only.
        if (recomputed.defined() && out_impl->grad) {
            Tensor out_grad(out_impl->grad);
            recomputed.backward(out_grad);
        }

        // Restore outer-graph links/flags. Gradients accumulated into input impls remain.
        for (std::size_t i = 0; i < input_copies.size(); ++i) {
            input_copies[i].impl().requires_grad = saved[i].req;
            input_copies[i].impl().grad_fn = saved[i].gf;
        }
    };
    out_impl->grad_fn = grad_fn;
    return out;
}

// Convenience: checkpoint a single-input function.
inline Tensor checkpointed_forward(const Tensor& input,
                                   std::function<Tensor(const Tensor&)> fn) {
    return checkpointed([fn=std::move(fn)](const std::vector<Tensor>& ins) { return fn(ins[0]); }, {input});
}

} // namespace osmium
