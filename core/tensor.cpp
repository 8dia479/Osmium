#include "tensor.hpp"
#include "../memory/allocator.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <queue>
#include <set>
#include <sstream>
#include <unordered_set>

namespace osmium {

static thread_local bool g_grad_enabled = true;
bool GradMode::is_enabled() { return g_grad_enabled; }
void GradMode::set_enabled(bool v) { g_grad_enabled = v; }

Storage::~Storage() {
    if (!data.empty()) {
        MemoryManager::instance().record_free(data.size() * sizeof(float));
    }
}

TensorImpl::TensorImpl(const Shape& s, DType dt, Device dev, bool req_grad)
    : shape(s), strides(make_strides_contiguous(s)), dtype(dt), device(dev), requires_grad(req_grad) {
    if (dt != DType::F32) {
        throw std::runtime_error("Phase 1 TensorImpl supports only F32 storage");
    }
    if (!dev.is_cpu()) {
        throw std::runtime_error("Phase 1 TensorImpl supports only CPU device");
    }
    storage = std::make_shared<Storage>(numel(), 0.0f);
    MemoryManager::instance().record_alloc(numel() * sizeof(float));
}

Tensor Tensor::zeros(const Shape& shape, DType dtype, Device device, bool requires_grad) {
    return Tensor(std::make_shared<TensorImpl>(shape, dtype, device, requires_grad));
}

Tensor Tensor::ones(const Shape& shape, DType dtype, Device device, bool requires_grad) {
    Tensor t = zeros(shape, dtype, device, requires_grad);
    std::fill(t.data(), t.data() + t.numel(), 1.0f);
    return t;
}

Tensor Tensor::full(const Shape& shape, float value, DType dtype, Device device, bool requires_grad) {
    Tensor t = zeros(shape, dtype, device, requires_grad);
    std::fill(t.data(), t.data() + t.numel(), value);
    return t;
}

Tensor Tensor::randn(const Shape& shape, float mean, float stddev, uint64_t seed,
                     DType dtype, Device device, bool requires_grad) {
    Tensor t = zeros(shape, dtype, device, requires_grad);
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(mean, stddev);
    for (std::size_t i = 0; i < t.numel(); ++i) t.data()[i] = dist(rng);
    return t;
}

Tensor Tensor::from_vector(const std::vector<float>& data, const Shape& shape,
                           DType dtype, Device device, bool requires_grad) {
    Tensor t = zeros(shape, dtype, device, requires_grad);
    if (data.size() != t.numel()) {
        throw std::runtime_error("from_vector: data size does not match shape");
    }
    std::copy(data.begin(), data.end(), t.data());
    return t;
}

Tensor Tensor::scalar(float v, bool requires_grad) {
    Tensor t = zeros({}, DType::F32, Device::cpu(), requires_grad);
    t.data()[0] = v;
    return t;
}

void Tensor::zero_grad() {
    if (!impl_) return;
    if (impl_->grad) {
        std::fill(impl_->grad->data(), impl_->grad->data() + impl_->grad->numel(), 0.0f);
    }
}

Tensor Tensor::detach() const {
    if (!impl_) return Tensor();
    Tensor out = zeros(impl_->shape, impl_->dtype, impl_->device, false);
    std::copy(data(), data() + numel(), out.data());
    return out;
}

Tensor Tensor::reshape(const Shape& new_shape) const {
    if (numel() != osmium::numel(new_shape)) {
        throw std::runtime_error("reshape: numel mismatch");
    }
    Tensor out = zeros(new_shape, impl_->dtype, impl_->device, impl_->requires_grad);
    std::copy(data(), data() + numel(), out.data());
    // If autograd is needed, wire reshape backward.
    if (impl_->requires_grad) {
        auto self_impl = impl_;
        auto out_impl = out.impl_ptr();
        auto fn = std::make_shared<GradFn>();
        fn->name = "ReshapeBackward";
        fn->inputs.push_back(Edge{self_impl, self_impl->grad_fn});
        fn->backward = [self_impl, old_shape = impl_->shape](const Tensor& grad_output) {
            // grad flows back unchanged, just reshaped to original.
            if (!self_impl->requires_grad) return;
            if (!self_impl->grad) {
                self_impl->grad = std::make_shared<TensorImpl>(old_shape, DType::F32, Device::cpu(), false);
            }
            for (std::size_t i = 0; i < self_impl->grad->numel(); ++i) {
                self_impl->grad->data()[i] += grad_output.data()[i];
            }
        };
        out_impl->grad_fn = fn;
    }
    return out;
}

std::string Tensor::to_string(std::size_t max_elems) const {
    if (!impl_) return "Tensor(undefined)";
    std::ostringstream oss;
    oss << "Tensor(shape=" << shape_to_string(shape())
        << ", dtype=" << dtype_name(dtype())
        << ", device=" << device().str()
        << ", requires_grad=" << (requires_grad() ? "true" : "false")
        << ", data=[";
    std::size_t n = std::min(numel(), max_elems);
    for (std::size_t i = 0; i < n; ++i) {
        if (i) oss << ", ";
        oss << data()[i];
    }
    if (numel() > max_elems) oss << ", ...";
    oss << "])";
    return oss.str();
}

void check_same_shape(const Tensor& a, const Tensor& b, const char* op) {
    if (a.shape() != b.shape()) {
        throw std::runtime_error(std::string(op) + ": shape mismatch " +
                                 shape_to_string(a.shape()) + " vs " + shape_to_string(b.shape()));
    }
}

void check_cpu_f32(const Tensor& a, const char* op) {
    if (!a.defined()) throw std::runtime_error(std::string(op) + ": undefined tensor");
    if (!a.device().is_cpu() || a.dtype() != DType::F32) {
        throw std::runtime_error(std::string(op) + ": Phase 1 supports only CPU f32 tensors");
    }
}

// --- Backward engine ---
//
// Minimal dynamic autograd engine.
// Convention:
// - Each op creates a GradFn whose `apply(output_grad_tensor)` accumulates gradients
//   into its input tensor impls' .grad buffers.
// - Each GradFn stores `next_edges` pointing to input tensor impls (and their grad_fns)
//   for topo ordering.
// - The output tensor's grad is seeded at the root; for non-root nodes the grad has
//   already been accumulated into the output tensor by its consumers before its own
//   node runs.

static void topo_visit(const GradFnPtr& fn,
                       std::vector<GradFnPtr>& order,
                       std::unordered_set<GradFn*>& seen) {
    if (!fn) return;
    if (seen.count(fn.get())) return;
    seen.insert(fn.get());
    for (const auto& e : fn->inputs) {
        if (e.grad_fn) topo_visit(e.grad_fn, order, seen);
    }
    order.push_back(fn);
}

static void ensure_grad(const TensorPtr& t) {
    if (!t) return;
    if (!t->grad) {
        t->grad = std::make_shared<TensorImpl>(t->shape, DType::F32, Device::cpu(), false);
    }
}

void Tensor::backward() {
    if (!impl_) throw std::runtime_error("backward() on undefined tensor");
    if (numel() != 1) {
        throw std::runtime_error("backward() without grad requires scalar output (use sum()/mean() first)");
    }
    Tensor g = ones(shape(), dtype(), device(), false);
    backward(g);
}

void Tensor::backward(const Tensor& grad_output) {
    if (!impl_) throw std::runtime_error("backward() on undefined tensor");
    if (grad_output.shape() != shape()) {
        throw std::runtime_error("backward(): grad_output shape mismatch: got " +
                                 shape_to_string(grad_output.shape()) + " expected " +
                                 shape_to_string(shape()));
    }

    // Seed gradient on this tensor.
    ensure_grad(impl_);
    for (std::size_t i = 0; i < numel(); ++i) impl_->grad->data()[i] += grad_output.data()[i];

    if (!impl_->grad_fn) return; // leaf

    // Build topological order.
    std::vector<GradFnPtr> order;
    std::unordered_set<GradFn*> seen;
    topo_visit(impl_->grad_fn, order, seen);

    // Execute in reverse topological order.
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        const auto& fn = *it;
        if (fn && fn->backward) {
            // The backward closure reads the output tensor's grad (captured) and
            // accumulates into input tensors' grads.
            fn->backward(Tensor()); // argument unused; closure captures output grad
        }
    }

    // Free graph to break shared_ptr cycles (closures capture out_impls) and
    // release intermediate activations/grad metadata promptly.
    for (auto& fn : order) {
        if (!fn) continue;
        fn->backward = nullptr;
        for (auto& e : fn->inputs) {
            // Clear grad_fn on reachable input impls; root is cleared below.
            if (e.tensor) e.tensor->grad_fn = nullptr;
        }
        fn->inputs.clear();
    }
    impl_->grad_fn = nullptr;
}

} // namespace osmium
