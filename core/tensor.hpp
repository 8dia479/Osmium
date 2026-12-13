#pragma once
#include "dtype.hpp"
#include "device.hpp"
#include "shape.hpp"

#include <cstddef>
#include <functional>
#include <initializer_list>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace osmium {

class GradMode {
public:
    static bool is_enabled();
    static void set_enabled(bool v);
};

class NoGradGuard {
public:
    NoGradGuard() : prev_(GradMode::is_enabled()) { GradMode::set_enabled(false); }
    ~NoGradGuard() { GradMode::set_enabled(prev_); }
    NoGradGuard(const NoGradGuard&) = delete;
    NoGradGuard& operator=(const NoGradGuard&) = delete;
private:
    bool prev_;
};

struct TensorImpl;
class Tensor;
struct GradFn;

using TensorPtr = std::shared_ptr<TensorImpl>;
using GradFnPtr = std::shared_ptr<GradFn>;

// A saved edge in the autograd graph.
struct Edge {
    TensorPtr tensor;   // the input tensor impl (may be null)
    GradFnPtr grad_fn;  // its grad function
};

struct GradFn {
    std::string name;
    std::vector<Edge> inputs;
    // backward receives grad w.r.t. output and must propagate to inputs.
    std::function<void(const Tensor& grad_output)> backward;
};

struct Storage {
    std::vector<float> data; // Phase 1: f32 contiguous CPU storage
    explicit Storage(std::size_t n = 0, float v = 0.0f) : data(n, v) {}
    ~Storage();
    std::size_t bytes() const { return data.size() * sizeof(float); }
};

struct TensorImpl {
    std::shared_ptr<Storage> storage;
    Shape shape;
    Shape strides;
    DType dtype = DType::F32;
    Device device = Device::cpu();
    bool requires_grad = false;
    TensorPtr grad;        // accumulated gradient (same shape)
    GradFnPtr grad_fn;     // producer

    TensorImpl() = default;
    TensorImpl(const Shape& s, DType dt, Device dev, bool req_grad = false);

    std::size_t numel() const { return osmium::numel(shape); }
    std::size_t ndim() const { return shape.size(); }
    float* data() { return storage->data.data(); }
    const float* data() const { return storage->data.data(); }
};

class Tensor {
public:
    Tensor() = default;
    explicit Tensor(TensorPtr impl) : impl_(std::move(impl)) {}

    static Tensor zeros(const Shape& shape, DType dtype = DType::F32,
                        Device device = Device::cpu(), bool requires_grad = false);
    static Tensor ones(const Shape& shape, DType dtype = DType::F32,
                       Device device = Device::cpu(), bool requires_grad = false);
    static Tensor full(const Shape& shape, float value, DType dtype = DType::F32,
                       Device device = Device::cpu(), bool requires_grad = false);
    static Tensor randn(const Shape& shape, float mean = 0.0f, float stddev = 1.0f,
                        uint64_t seed = 42, DType dtype = DType::F32,
                        Device device = Device::cpu(), bool requires_grad = false);
    static Tensor from_vector(const std::vector<float>& data, const Shape& shape,
                              DType dtype = DType::F32, Device device = Device::cpu(),
                              bool requires_grad = false);
    static Tensor scalar(float v, bool requires_grad = false);

    bool defined() const { return impl_ != nullptr; }
    TensorImpl& impl() { return *impl_; }
    const TensorImpl& impl() const { return *impl_; }
    TensorPtr impl_ptr() const { return impl_; }

    std::size_t numel() const { return impl_->numel(); }
    std::size_t ndim() const { return impl_->ndim(); }
    const Shape& shape() const { return impl_->shape; }
    const Shape& strides() const { return impl_->strides; }
    DType dtype() const { return impl_->dtype; }
    Device device() const { return impl_->device; }
    bool requires_grad() const { return impl_->requires_grad; }
    void set_requires_grad(bool v) { impl_->requires_grad = v; }

    float* data() { return impl_->data(); }
    const float* data() const { return impl_->data(); }

    float& at(std::size_t i) { return impl_->data()[i]; }
    float at(std::size_t i) const { return impl_->data()[i]; }

    Tensor grad() const { return impl_->grad ? Tensor(impl_->grad) : Tensor(); }
    bool has_grad() const { return impl_->grad != nullptr; }
    void zero_grad();

    // Backward from a scalar or provided gradient.
    void backward();
    void backward(const Tensor& grad_output);

    // Detach from graph (shares storage in this simple implementation).
    Tensor detach() const;

    // Reshape (contiguous only).
    Tensor reshape(const Shape& new_shape) const;

    // Sum all elements to scalar.
    Tensor sum() const;
    Tensor mean() const;

    // Print brief info.
    std::string to_string(std::size_t max_elems = 16) const;

private:
    TensorPtr impl_;
};

// Utility: ensure same shape/device/dtype for basic ops.
void check_same_shape(const Tensor& a, const Tensor& b, const char* op);
void check_cpu_f32(const Tensor& a, const char* op);

} // namespace osmium
