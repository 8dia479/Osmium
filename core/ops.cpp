#include "ops.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace osmium {
namespace ops {

static void ensure_grad(const TensorPtr& t) {
    if (!t) return;
    if (!t->grad) {
        t->grad = std::make_shared<TensorImpl>(t->shape, DType::F32, Device::cpu(), false);
    }
}

static Tensor make_out(const Shape& shape, bool requires_grad) {
    return Tensor::zeros(shape, DType::F32, Device::cpu(), requires_grad);
}


Tensor add(const Tensor& a, const Tensor& b) {
    check_cpu_f32(a, "add"); check_cpu_f32(b, "add"); check_same_shape(a, b, "add");
    Tensor out = make_out(a.shape(), a.requires_grad() || b.requires_grad());
    for (std::size_t i = 0; i < a.numel(); ++i) out.data()[i] = a.data()[i] + b.data()[i];
    if (out.requires_grad()) {
        auto out_impl = out.impl_ptr();
        auto a_impl = a.impl_ptr();
        auto b_impl = b.impl_ptr();
        auto fn = std::make_shared<GradFn>();
        fn->name = "AddBackward";
        fn->inputs.push_back(Edge{a_impl, a_impl->grad_fn});
        fn->inputs.push_back(Edge{b_impl, b_impl->grad_fn});
        fn->backward = [a_impl, b_impl, out_impl](const Tensor&) {
            const float* go = out_impl->grad->data();
            std::size_t n = out_impl->numel();
            if (a_impl->requires_grad) {
                ensure_grad(a_impl);
                for (std::size_t i = 0; i < n; ++i) a_impl->grad->data()[i] += go[i];
            }
            if (b_impl->requires_grad) {
                ensure_grad(b_impl);
                for (std::size_t i = 0; i < n; ++i) b_impl->grad->data()[i] += go[i];
            }
        };
        out_impl->grad_fn = fn;
    }
    return out;
}

Tensor sub(const Tensor& a, const Tensor& b) {
    check_cpu_f32(a, "sub"); check_cpu_f32(b, "sub"); check_same_shape(a, b, "sub");
    Tensor out = make_out(a.shape(), a.requires_grad() || b.requires_grad());
    for (std::size_t i = 0; i < a.numel(); ++i) out.data()[i] = a.data()[i] - b.data()[i];
    if (out.requires_grad()) {
        auto out_impl = out.impl_ptr();
        auto a_impl = a.impl_ptr();
        auto b_impl = b.impl_ptr();
        auto fn = std::make_shared<GradFn>();
        fn->name = "SubBackward";
        fn->inputs.push_back(Edge{a_impl, a_impl->grad_fn});
        fn->inputs.push_back(Edge{b_impl, b_impl->grad_fn});
        fn->backward = [a_impl, b_impl, out_impl](const Tensor&) {
            const float* go = out_impl->grad->data();
            std::size_t n = out_impl->numel();
            if (a_impl->requires_grad) { ensure_grad(a_impl); for (std::size_t i=0;i<n;++i) a_impl->grad->data()[i] += go[i]; }
            if (b_impl->requires_grad) { ensure_grad(b_impl); for (std::size_t i=0;i<n;++i) b_impl->grad->data()[i] -= go[i]; }
        };
        out_impl->grad_fn = fn;
    }
    return out;
}

Tensor mul(const Tensor& a, const Tensor& b) {
    check_cpu_f32(a, "mul"); check_cpu_f32(b, "mul"); check_same_shape(a, b, "mul");
    Tensor out = make_out(a.shape(), a.requires_grad() || b.requires_grad());
    for (std::size_t i = 0; i < a.numel(); ++i) out.data()[i] = a.data()[i] * b.data()[i];
    if (out.requires_grad()) {
        auto out_impl = out.impl_ptr();
        auto a_impl = a.impl_ptr();
        auto b_impl = b.impl_ptr();
        auto fn = std::make_shared<GradFn>();
        fn->name = "MulBackward";
        fn->inputs.push_back(Edge{a_impl, a_impl->grad_fn});
        fn->inputs.push_back(Edge{b_impl, b_impl->grad_fn});
        fn->backward = [a_impl, b_impl, out_impl](const Tensor&) {
            const float* go = out_impl->grad->data();
            std::size_t n = out_impl->numel();
            if (a_impl->requires_grad) { ensure_grad(a_impl); for (std::size_t i=0;i<n;++i) a_impl->grad->data()[i] += go[i] * b_impl->data()[i]; }
            if (b_impl->requires_grad) { ensure_grad(b_impl); for (std::size_t i=0;i<n;++i) b_impl->grad->data()[i] += go[i] * a_impl->data()[i]; }
        };
        out_impl->grad_fn = fn;
    }
    return out;
}

Tensor add_scalar(const Tensor& a, float s) {
    check_cpu_f32(a, "add_scalar");
    Tensor out = make_out(a.shape(), a.requires_grad());
    for (std::size_t i = 0; i < a.numel(); ++i) out.data()[i] = a.data()[i] + s;
    if (out.requires_grad()) {
        auto out_impl = out.impl_ptr();
        auto a_impl = a.impl_ptr();
        auto fn = std::make_shared<GradFn>();
        fn->name = "AddScalarBackward";
        fn->inputs.push_back(Edge{a_impl, a_impl->grad_fn});
        fn->backward = [a_impl, out_impl](const Tensor&) {
            if (!a_impl->requires_grad) return;
            ensure_grad(a_impl);
            const float* go = out_impl->grad->data();
            for (std::size_t i=0;i<a_impl->numel();++i) a_impl->grad->data()[i] += go[i];
        };
        out_impl->grad_fn = fn;
    }
    return out;
}

Tensor mul_scalar(const Tensor& a, float s) {
    check_cpu_f32(a, "mul_scalar");
    Tensor out = make_out(a.shape(), a.requires_grad());
    for (std::size_t i = 0; i < a.numel(); ++i) out.data()[i] = a.data()[i] * s;
    if (out.requires_grad()) {
        auto out_impl = out.impl_ptr();
        auto a_impl = a.impl_ptr();
        auto fn = std::make_shared<GradFn>();
        fn->name = "MulScalarBackward";
        fn->inputs.push_back(Edge{a_impl, a_impl->grad_fn});
        fn->backward = [a_impl, out_impl, s](const Tensor&) {
            if (!a_impl->requires_grad) return;
            ensure_grad(a_impl);
            const float* go = out_impl->grad->data();
            for (std::size_t i=0;i<a_impl->numel();++i) a_impl->grad->data()[i] += go[i] * s;
        };
        out_impl->grad_fn = fn;
    }
    return out;
}

Tensor matmul(const Tensor& a, const Tensor& b) {
    check_cpu_f32(a, "matmul"); check_cpu_f32(b, "matmul");
    if (a.ndim() != 2 || b.ndim() != 2) throw std::runtime_error("matmul: Phase 1 supports 2D tensors only");
    std::size_t M = a.shape()[0];
    std::size_t K = a.shape()[1];
    std::size_t K2 = b.shape()[0];
    std::size_t N = b.shape()[1];
    if (K != K2) throw std::runtime_error("matmul: inner dimensions mismatch");
    Tensor out = make_out({M, N}, a.requires_grad() || b.requires_grad());
    // Naive O(M*N*K) CPU matmul - clear and correct (Phase 1 baseline).
    for (std::size_t m = 0; m < M; ++m) {
        for (std::size_t k = 0; k < K; ++k) {
            float av = a.data()[m * K + k];
            for (std::size_t n = 0; n < N; ++n) {
                out.data()[m * N + n] += av * b.data()[k * N + n];
            }
        }
    }
    if (out.requires_grad()) {
        auto out_impl = out.impl_ptr();
        auto a_impl = a.impl_ptr();
        auto b_impl = b.impl_ptr();
        auto fn = std::make_shared<GradFn>();
        fn->name = "MatmulBackward";
        fn->inputs.push_back(Edge{a_impl, a_impl->grad_fn});
        fn->inputs.push_back(Edge{b_impl, b_impl->grad_fn});
        fn->backward = [a_impl, b_impl, out_impl, M, K, N](const Tensor&) {
            const float* go = out_impl->grad->data();
            // dA = dOut * B^T
            if (a_impl->requires_grad) {
                ensure_grad(a_impl);
                for (std::size_t m = 0; m < M; ++m) {
                    for (std::size_t k = 0; k < K; ++k) {
                        float sumv = 0.0f;
                        for (std::size_t n = 0; n < N; ++n) {
                            sumv += go[m * N + n] * b_impl->data()[k * N + n];
                        }
                        a_impl->grad->data()[m * K + k] += sumv;
                    }
                }
            }
            // dB = A^T * dOut
            if (b_impl->requires_grad) {
                ensure_grad(b_impl);
                for (std::size_t k = 0; k < K; ++k) {
                    for (std::size_t m = 0; m < M; ++m) {
                        float av = a_impl->data()[m * K + k];
                        for (std::size_t n = 0; n < N; ++n) {
                            b_impl->grad->data()[k * N + n] += av * go[m * N + n];
                        }
                    }
                }
            }
        };
        out_impl->grad_fn = fn;
    }
    return out;
}

Tensor transpose(const Tensor& a) {
    check_cpu_f32(a, "transpose");
    if (a.ndim() != 2) throw std::runtime_error("transpose: Phase 1 supports 2D only");
    std::size_t M = a.shape()[0], N = a.shape()[1];
    Tensor out = make_out({N, M}, a.requires_grad());
    for (std::size_t m = 0; m < M; ++m)
        for (std::size_t n = 0; n < N; ++n)
            out.data()[n * M + m] = a.data()[m * N + n];
    if (out.requires_grad()) {
        auto out_impl = out.impl_ptr();
        auto a_impl = a.impl_ptr();
        auto fn = std::make_shared<GradFn>();
        fn->name = "TransposeBackward";
        fn->inputs.push_back(Edge{a_impl, a_impl->grad_fn});
        fn->backward = [a_impl, out_impl, M, N](const Tensor&) {
            if (!a_impl->requires_grad) return;
            ensure_grad(a_impl);
            const float* go = out_impl->grad->data();
            // out is (N,M), grad flows back transposed to (M,N)
            for (std::size_t m = 0; m < M; ++m)
                for (std::size_t n = 0; n < N; ++n)
                    a_impl->grad->data()[m * N + n] += go[n * M + m];
        };
        out_impl->grad_fn = fn;
    }
    return out;
}

Tensor relu(const Tensor& a) {
    check_cpu_f32(a, "relu");
    Tensor out = make_out(a.shape(), a.requires_grad());
    for (std::size_t i=0;i<a.numel();++i) out.data()[i] = a.data()[i] > 0.0f ? a.data()[i] : 0.0f;
    if (out.requires_grad()) {
        auto out_impl = out.impl_ptr();
        auto a_impl = a.impl_ptr();
        auto fn = std::make_shared<GradFn>();
        fn->name = "ReluBackward";
        fn->inputs.push_back(Edge{a_impl, a_impl->grad_fn});
        fn->backward = [a_impl, out_impl](const Tensor&) {
            if (!a_impl->requires_grad) return;
            ensure_grad(a_impl);
            const float* go = out_impl->grad->data();
            for (std::size_t i=0;i<a_impl->numel();++i)
                a_impl->grad->data()[i] += (a_impl->data()[i] > 0.0f ? go[i] : 0.0f);
        };
        out_impl->grad_fn = fn;
    }
    return out;
}

Tensor sigmoid(const Tensor& a) {
    check_cpu_f32(a, "sigmoid");
    Tensor out = make_out(a.shape(), a.requires_grad());
    for (std::size_t i=0;i<a.numel();++i) {
        float x = a.data()[i];
        out.data()[i] = 1.0f / (1.0f + std::exp(-x));
    }
    if (out.requires_grad()) {
        auto out_impl = out.impl_ptr();
        auto a_impl = a.impl_ptr();
        auto fn = std::make_shared<GradFn>();
        fn->name = "SigmoidBackward";
        fn->inputs.push_back(Edge{a_impl, a_impl->grad_fn});
        fn->backward = [a_impl, out_impl](const Tensor&) {
            if (!a_impl->requires_grad) return;
            ensure_grad(a_impl);
            const float* go = out_impl->grad->data();
            for (std::size_t i=0;i<a_impl->numel();++i) {
                float y = out_impl->data()[i];
                a_impl->grad->data()[i] += go[i] * y * (1.0f - y);
            }
        };
        out_impl->grad_fn = fn;
    }
    return out;
}

Tensor tanh_act(const Tensor& a) {
    check_cpu_f32(a, "tanh");
    Tensor out = make_out(a.shape(), a.requires_grad());
    for (std::size_t i=0;i<a.numel();++i) out.data()[i] = std::tanh(a.data()[i]);
    if (out.requires_grad()) {
        auto out_impl = out.impl_ptr();
        auto a_impl = a.impl_ptr();
        auto fn = std::make_shared<GradFn>();
        fn->name = "TanhBackward";
        fn->inputs.push_back(Edge{a_impl, a_impl->grad_fn});
        fn->backward = [a_impl, out_impl](const Tensor&) {
            if (!a_impl->requires_grad) return;
            ensure_grad(a_impl);
            const float* go = out_impl->grad->data();
            for (std::size_t i=0;i<a_impl->numel();++i) {
                float y = out_impl->data()[i];
                a_impl->grad->data()[i] += go[i] * (1.0f - y * y);
            }
        };
        out_impl->grad_fn = fn;
    }
    return out;
}

Tensor silu(const Tensor& a) {
    // silu(x) = x * sigmoid(x)
    check_cpu_f32(a, "silu");
    Tensor out = make_out(a.shape(), a.requires_grad());
    for (std::size_t i=0;i<a.numel();++i) {
        float x = a.data()[i];
        float s = 1.0f / (1.0f + std::exp(-x));
        out.data()[i] = x * s;
    }
    if (out.requires_grad()) {
        auto out_impl = out.impl_ptr();
        auto a_impl = a.impl_ptr();
        auto fn = std::make_shared<GradFn>();
        fn->name = "SiluBackward";
        fn->inputs.push_back(Edge{a_impl, a_impl->grad_fn});
        fn->backward = [a_impl, out_impl](const Tensor&) {
            if (!a_impl->requires_grad) return;
            ensure_grad(a_impl);
            const float* go = out_impl->grad->data();
            for (std::size_t i=0;i<a_impl->numel();++i) {
                float x = a_impl->data()[i];
                float s = 1.0f / (1.0f + std::exp(-x));
                float dy = s * (1.0f + x * (1.0f - s)); // d/dx x*sigmoid(x)
                a_impl->grad->data()[i] += go[i] * dy;
            }
        };
        out_impl->grad_fn = fn;
    }
    return out;
}

Tensor gelu(const Tensor& a) {
    // tanh approximation
    check_cpu_f32(a, "gelu");
    Tensor out = make_out(a.shape(), a.requires_grad());
    const float k = std::sqrt(2.0f / 3.14159265358979323846f);
    for (std::size_t i=0;i<a.numel();++i) {
        float x = a.data()[i];
        float inner = k * (x + 0.044715f * x * x * x);
        out.data()[i] = 0.5f * x * (1.0f + std::tanh(inner));
    }
    if (out.requires_grad()) {
        auto out_impl = out.impl_ptr();
        auto a_impl = a.impl_ptr();
        auto fn = std::make_shared<GradFn>();
        fn->name = "GeluBackward";
        fn->inputs.push_back(Edge{a_impl, a_impl->grad_fn});
        fn->backward = [a_impl, out_impl, k](const Tensor&) {
            if (!a_impl->requires_grad) return;
            ensure_grad(a_impl);
            const float* go = out_impl->grad->data();
            for (std::size_t i=0;i<a_impl->numel();++i) {
                float x = a_impl->data()[i];
                float x3 = x * x * x;
                float inner = k * (x + 0.044715f * x3);
                float th = std::tanh(inner);
                float sech2 = 1.0f - th * th;
                float d_inner = k * (1.0f + 3.0f * 0.044715f * x * x);
                float dy = 0.5f * (1.0f + th) + 0.5f * x * sech2 * d_inner;
                a_impl->grad->data()[i] += go[i] * dy;
            }
        };
        out_impl->grad_fn = fn;
    }
    return out;
}

Tensor exp(const Tensor& a) {
    check_cpu_f32(a, "exp");
    Tensor out = make_out(a.shape(), a.requires_grad());
    for (std::size_t i=0;i<a.numel();++i) out.data()[i] = std::exp(a.data()[i]);
    if (out.requires_grad()) {
        auto out_impl = out.impl_ptr();
        auto a_impl = a.impl_ptr();
        auto fn = std::make_shared<GradFn>();
        fn->name = "ExpBackward";
        fn->inputs.push_back(Edge{a_impl, a_impl->grad_fn});
        fn->backward = [a_impl, out_impl](const Tensor&) {
            if (!a_impl->requires_grad) return;
            ensure_grad(a_impl);
            const float* go = out_impl->grad->data();
            for (std::size_t i=0;i<a_impl->numel();++i) a_impl->grad->data()[i] += go[i] * out_impl->data()[i];
        };
        out_impl->grad_fn = fn;
    }
    return out;
}

Tensor log(const Tensor& a) {
    check_cpu_f32(a, "log");
    Tensor out = make_out(a.shape(), a.requires_grad());
    for (std::size_t i=0;i<a.numel();++i) out.data()[i] = std::log(a.data()[i]);
    if (out.requires_grad()) {
        auto out_impl = out.impl_ptr();
        auto a_impl = a.impl_ptr();
        auto fn = std::make_shared<GradFn>();
        fn->name = "LogBackward";
        fn->inputs.push_back(Edge{a_impl, a_impl->grad_fn});
        fn->backward = [a_impl, out_impl](const Tensor&) {
            if (!a_impl->requires_grad) return;
            ensure_grad(a_impl);
            const float* go = out_impl->grad->data();
            for (std::size_t i=0;i<a_impl->numel();++i) a_impl->grad->data()[i] += go[i] / a_impl->data()[i];
        };
        out_impl->grad_fn = fn;
    }
    return out;
}

Tensor neg(const Tensor& a) {
    return mul_scalar(a, -1.0f);
}

Tensor sum(const Tensor& a) {
    check_cpu_f32(a, "sum");
    Tensor out = Tensor::scalar(0.0f, a.requires_grad());
    float s = 0.0f;
    for (std::size_t i=0;i<a.numel();++i) s += a.data()[i];
    out.data()[0] = s;
    if (out.requires_grad()) {
        auto out_impl = out.impl_ptr();
        auto a_impl = a.impl_ptr();
        auto fn = std::make_shared<GradFn>();
        fn->name = "SumBackward";
        fn->inputs.push_back(Edge{a_impl, a_impl->grad_fn});
        fn->backward = [a_impl, out_impl](const Tensor&) {
            if (!a_impl->requires_grad) return;
            ensure_grad(a_impl);
            float go = out_impl->grad->data()[0];
            for (std::size_t i=0;i<a_impl->numel();++i) a_impl->grad->data()[i] += go;
        };
        out_impl->grad_fn = fn;
    }
    return out;
}

Tensor mean(const Tensor& a) {
    check_cpu_f32(a, "mean");
    Tensor s = sum(a);
    float scale = 1.0f / static_cast<float>(a.numel());
    return mul_scalar(s, scale);
}

Tensor sum_rows(const Tensor& a) {
    check_cpu_f32(a, "sum_rows");
    if (a.ndim() != 2) throw std::runtime_error("sum_rows: expects 2D");
    std::size_t M = a.shape()[0], N = a.shape()[1];
    Tensor out = make_out({1, N}, a.requires_grad());
    for (std::size_t m=0;m<M;++m) for (std::size_t n=0;n<N;++n) out.data()[n] += a.data()[m*N+n];
    if (out.requires_grad()) {
        auto out_impl = out.impl_ptr();
        auto a_impl = a.impl_ptr();
        auto fn = std::make_shared<GradFn>();
        fn->name = "SumRowsBackward";
        fn->inputs.push_back(Edge{a_impl, a_impl->grad_fn});
        fn->backward = [a_impl, out_impl, M, N](const Tensor&) {
            if (!a_impl->requires_grad) return;
            ensure_grad(a_impl);
            for (std::size_t m=0;m<M;++m) for (std::size_t n=0;n<N;++n)
                a_impl->grad->data()[m*N+n] += out_impl->grad->data()[n];
        };
        out_impl->grad_fn = fn;
    }
    return out;
}

Tensor mean_rows(const Tensor& a) {
    if (a.ndim() != 2) throw std::runtime_error("mean_rows: expects 2D");
    Tensor s = sum_rows(a);
    return mul_scalar(s, 1.0f / static_cast<float>(a.shape()[0]));
}

Tensor softmax_last_dim(const Tensor& a) {
    check_cpu_f32(a, "softmax");
    if (a.ndim() != 2) throw std::runtime_error("softmax_last_dim: Phase 1 expects 2D (B,N)");
    std::size_t B = a.shape()[0], N = a.shape()[1];
    Tensor out = make_out(a.shape(), a.requires_grad());
    for (std::size_t b = 0; b < B; ++b) {
        float maxv = -std::numeric_limits<float>::infinity();
        for (std::size_t j=0;j<N;++j) maxv = std::max(maxv, a.data()[b*N+j]);
        float sumv = 0.0f;
        for (std::size_t j=0;j<N;++j) { out.data()[b*N+j] = std::exp(a.data()[b*N+j] - maxv); sumv += out.data()[b*N+j]; }
        float inv = 1.0f / sumv;
        for (std::size_t j=0;j<N;++j) out.data()[b*N+j] *= inv;
    }
    if (out.requires_grad()) {
        auto out_impl = out.impl_ptr();
        auto a_impl = a.impl_ptr();
        auto fn = std::make_shared<GradFn>();
        fn->name = "SoftmaxBackward";
        fn->inputs.push_back(Edge{a_impl, a_impl->grad_fn});
        fn->backward = [a_impl, out_impl, B, N](const Tensor&) {
            if (!a_impl->requires_grad) return;
            ensure_grad(a_impl);
            const float* go = out_impl->grad->data();
            const float* y = out_impl->data();
            for (std::size_t b=0;b<B;++b) {
                float dot = 0.0f;
                for (std::size_t j=0;j<N;++j) dot += go[b*N+j] * y[b*N+j];
                for (std::size_t j=0;j<N;++j) {
                    a_impl->grad->data()[b*N+j] += y[b*N+j] * (go[b*N+j] - dot);
                }
            }
        };
        out_impl->grad_fn = fn;
    }
    return out;
}

Tensor log_softmax_last_dim(const Tensor& a) {
    check_cpu_f32(a, "log_softmax");
    if (a.ndim() != 2) throw std::runtime_error("log_softmax_last_dim: Phase 1 expects 2D (B,N)");
    std::size_t B = a.shape()[0], N = a.shape()[1];
    Tensor out = make_out(a.shape(), a.requires_grad());
    for (std::size_t b = 0; b < B; ++b) {
        float maxv = -std::numeric_limits<float>::infinity();
        for (std::size_t j=0;j<N;++j) maxv = std::max(maxv, a.data()[b*N+j]);
        float sumexp = 0.0f;
        for (std::size_t j=0;j<N;++j) sumexp += std::exp(a.data()[b*N+j] - maxv);
        float logsum = std::log(sumexp);
        for (std::size_t j=0;j<N;++j) out.data()[b*N+j] = (a.data()[b*N+j] - maxv) - logsum;
    }
    if (out.requires_grad()) {
        auto out_impl = out.impl_ptr();
        auto a_impl = a.impl_ptr();
        auto fn = std::make_shared<GradFn>();
        fn->name = "LogSoftmaxBackward";
        fn->inputs.push_back(Edge{a_impl, a_impl->grad_fn});
        fn->backward = [a_impl, out_impl, B, N](const Tensor&) {
            if (!a_impl->requires_grad) return;
            ensure_grad(a_impl);
            const float* go = out_impl->grad->data();
            // d/dx log_softmax = go - softmax(x) * sum(go)
            for (std::size_t b=0;b<B;++b) {
                float sumgo = 0.0f;
                for (std::size_t j=0;j<N;++j) sumgo += go[b*N+j];
                // recompute softmax from log_softmax values
                for (std::size_t j=0;j<N;++j) {
                    float sm = std::exp(out_impl->data()[b*N+j]);
                    a_impl->grad->data()[b*N+j] += go[b*N+j] - sm * sumgo;
                }
            }
        };
        out_impl->grad_fn = fn;
    }
    return out;
}

Tensor cross_entropy_indices(const Tensor& logits, const std::vector<int>& targets) {
    check_cpu_f32(logits, "cross_entropy_indices");
    if (logits.ndim() != 2) throw std::runtime_error("cross_entropy_indices: logits must be (B,C)");
    std::size_t B = logits.shape()[0], C = logits.shape()[1];
    if (targets.size() != B) throw std::runtime_error("cross_entropy_indices: targets size mismatch");
    Tensor out = Tensor::scalar(0.0f, logits.requires_grad());
    // compute per-sample negative log softmax
    double loss_sum = 0.0;
    std::vector<float> probs(B * C, 0.0f);
    for (std::size_t b=0;b<B;++b) {
        float maxv = -std::numeric_limits<float>::infinity();
        for (std::size_t j=0;j<C;++j) maxv = std::max(maxv, logits.data()[b*C+j]);
        float sumexp = 0.0f;
        for (std::size_t j=0;j<C;++j) { probs[b*C+j] = std::exp(logits.data()[b*C+j] - maxv); sumexp += probs[b*C+j]; }
        float inv = 1.0f / sumexp;
        for (std::size_t j=0;j<C;++j) probs[b*C+j] *= inv;
        int t = targets[b];
        if (t < 0 || static_cast<std::size_t>(t) >= C) throw std::runtime_error("cross_entropy_indices: target out of range");
        loss_sum -= std::log(std::max(probs[b*C + t], 1e-12f));
    }
    out.data()[0] = static_cast<float>(loss_sum / static_cast<double>(B));
    if (out.requires_grad()) {
        auto out_impl = out.impl_ptr();
        auto logits_impl = logits.impl_ptr();
        auto fn = std::make_shared<GradFn>();
        fn->name = "CrossEntropyBackward";
        fn->inputs.push_back(Edge{logits_impl, logits_impl->grad_fn});
        fn->backward = [logits_impl, out_impl, probs = std::move(probs), targets, B, C](const Tensor&) mutable {
            if (!logits_impl->requires_grad) return;
            ensure_grad(logits_impl);
            float go = out_impl->grad->data()[0];
            float invB = go / static_cast<float>(B);
            for (std::size_t b=0;b<B;++b) {
                for (std::size_t j=0;j<C;++j) {
                    float g = probs[b*C+j];
                    if (static_cast<int>(j) == targets[b]) g -= 1.0f;
                    logits_impl->grad->data()[b*C+j] += invB * g;
                }
            }
        };
        out_impl->grad_fn = fn;
    }
    return out;
}

Tensor cross_entropy(const Tensor& logits, const Tensor& targets_one_hot) {
    // targets_one_hot same shape as logits (B,C)
    check_cpu_f32(logits, "cross_entropy");
    check_cpu_f32(targets_one_hot, "cross_entropy");
    check_same_shape(logits, targets_one_hot, "cross_entropy");
    if (logits.ndim() != 2) throw std::runtime_error("cross_entropy: expects 2D");
    std::size_t B = logits.shape()[0], C = logits.shape()[1];
    Tensor out = Tensor::scalar(0.0f, logits.requires_grad());
    double loss_sum = 0.0;
    std::vector<float> probs(B*C, 0.0f);
    for (std::size_t b=0;b<B;++b) {
        float maxv = -std::numeric_limits<float>::infinity();
        for (std::size_t j=0;j<C;++j) maxv = std::max(maxv, logits.data()[b*C+j]);
        float sumexp = 0.0f;
        for (std::size_t j=0;j<C;++j) { probs[b*C+j] = std::exp(logits.data()[b*C+j]-maxv); sumexp += probs[b*C+j]; }
        for (std::size_t j=0;j<C;++j) { probs[b*C+j] /= sumexp; loss_sum -= targets_one_hot.data()[b*C+j] * std::log(std::max(probs[b*C+j], 1e-12f)); }
    }
    out.data()[0] = static_cast<float>(loss_sum / static_cast<double>(B));
    if (out.requires_grad()) {
        auto out_impl = out.impl_ptr();
        auto logits_impl = logits.impl_ptr();
        auto fn = std::make_shared<GradFn>();
        fn->name = "CrossEntropyOneHotBackward";
        fn->inputs.push_back(Edge{logits_impl, logits_impl->grad_fn});
        fn->backward = [logits_impl, out_impl, probs=std::move(probs), t=targets_one_hot.impl_ptr(), B, C](const Tensor&) mutable {
            if (!logits_impl->requires_grad) return;
            ensure_grad(logits_impl);
            float invB = out_impl->grad->data()[0] / static_cast<float>(B);
            for (std::size_t b=0;b<B;++b) for (std::size_t j=0;j<C;++j)
                logits_impl->grad->data()[b*C+j] += invB * (probs[b*C+j] - t->data()[b*C+j]);
        };
        out_impl->grad_fn = fn;
    }
    return out;
}

Tensor gather_rows(const Tensor& weight, const std::vector<int>& indices) {
    check_cpu_f32(weight, "gather_rows");
    if (weight.ndim() != 2) throw std::runtime_error("gather_rows: weight must be 2D (V,D)");
    std::size_t V = weight.shape()[0], D = weight.shape()[1];
    std::size_t N = indices.size();
    Tensor out = make_out({N, D}, weight.requires_grad());
    for (std::size_t i=0;i<N;++i) {
        int idx = indices[i];
        if (idx < 0 || static_cast<std::size_t>(idx) >= V) throw std::runtime_error("gather_rows: index out of range");
        std::copy(weight.data() + static_cast<std::size_t>(idx) * D,
                  weight.data() + (static_cast<std::size_t>(idx) + 1) * D,
                  out.data() + i * D);
    }
    if (out.requires_grad()) {
        auto out_impl = out.impl_ptr();
        auto w_impl = weight.impl_ptr();
        auto fn = std::make_shared<GradFn>();
        fn->name = "GatherRowsBackward";
        fn->inputs.push_back(Edge{w_impl, w_impl->grad_fn});
        fn->backward = [w_impl, out_impl, indices, D](const Tensor&) {
            if (!w_impl->requires_grad) return;
            ensure_grad(w_impl);
            const float* go = out_impl->grad->data();
            for (std::size_t i=0;i<indices.size();++i) {
                int idx = indices[i];
                float* gdst = w_impl->grad->data() + static_cast<std::size_t>(idx) * D;
                const float* gsrc = go + i * D;
                for (std::size_t d=0; d<D; ++d) gdst[d] += gsrc[d];
            }
        };
        out_impl->grad_fn = fn;
    }
    return out;
}

Tensor embedding(const Tensor& weight, const std::vector<int>& indices, std::size_t seq_len) {
    // returns (B, T, D) flattened as (B*T, D)? No - better return (B,T,D) as 3D? 
    // Phase 1 keeps 2D/1D simple. Return (B*T, D) and let caller reshape.
    (void)seq_len;
    return gather_rows(weight, indices);
}

Tensor row_slice(const Tensor& x, std::size_t start, std::size_t count) {
    check_cpu_f32(x, "row_slice");
    if (x.ndim() != 2) throw std::runtime_error("row_slice: expects 2D");
    std::size_t M = x.shape()[0], N = x.shape()[1];
    if (start + count > M) throw std::runtime_error("row_slice: out of range");
    Tensor out = make_out({count, N}, x.requires_grad());
    std::copy(x.data() + start*N, x.data() + (start+count)*N, out.data());
    if (out.requires_grad()) {
        auto out_impl = out.impl_ptr();
        auto x_impl = x.impl_ptr();
        auto fn = std::make_shared<GradFn>();
        fn->name = "RowSliceBackward";
        fn->inputs.push_back(Edge{x_impl, x_impl->grad_fn});
        fn->backward = [x_impl, out_impl, start, count, N](const Tensor&) {
            if (!x_impl->requires_grad) return;
            ensure_grad(x_impl);
            for (std::size_t i=0;i<count*N;++i) x_impl->grad->data()[start*N+i] += out_impl->grad->data()[i];
        };
        out_impl->grad_fn = fn;
    }
    return out;
}

Tensor rms_norm(const Tensor& x, const Tensor& weight, float eps) {
    check_cpu_f32(x, "rms_norm"); check_cpu_f32(weight, "rms_norm");
    if (x.ndim() != 2) throw std::runtime_error("rms_norm: expects 2D (B,D)");
    std::size_t B = x.shape()[0], D = x.shape()[1];
    if (weight.ndim() != 1 || weight.shape()[0] != D) throw std::runtime_error("rms_norm: weight must be (D)");
    Tensor out = make_out(x.shape(), x.requires_grad() || weight.requires_grad());
    std::vector<float> invrms(B, 0.0f);
    for (std::size_t b=0;b<B;++b) {
        float ss = 0.0f;
        for (std::size_t d=0; d<D; ++d) { float v = x.data()[b*D+d]; ss += v*v; }
        float ir = 1.0f / std::sqrt(ss / static_cast<float>(D) + eps);
        invrms[b] = ir;
        for (std::size_t d=0; d<D; ++d) out.data()[b*D+d] = x.data()[b*D+d] * ir * weight.data()[d];
    }
    if (out.requires_grad()) {
        auto out_impl = out.impl_ptr();
        auto x_impl = x.impl_ptr();
        auto w_impl = weight.impl_ptr();
        auto fn = std::make_shared<GradFn>();
        fn->name = "RMSNormBackward";
        fn->inputs.push_back(Edge{x_impl, x_impl->grad_fn});
        fn->inputs.push_back(Edge{w_impl, w_impl->grad_fn});
        fn->backward = [x_impl, w_impl, out_impl, invrms, B, D](const Tensor&) {
            const float* go = out_impl->grad->data();
            if (w_impl->requires_grad) {
                ensure_grad(w_impl);
                for (std::size_t b=0;b<B;++b)
                    for (std::size_t d=0; d<D; ++d)
                        w_impl->grad->data()[d] += go[b*D+d] * x_impl->data()[b*D+d] * invrms[b];
            }
            if (x_impl->requires_grad) {
                ensure_grad(x_impl);
                for (std::size_t b=0;b<B;++b) {
                    // g1 = go * w * invrms ; dot = sum(g1 * x * invrms)
                    float dot = 0.0f;
                    for (std::size_t d=0; d<D; ++d) {
                        float g1 = go[b*D+d] * w_impl->data()[d] * invrms[b];
                        dot += g1 * x_impl->data()[b*D+d] * invrms[b];
                    }
                    dot /= static_cast<float>(D);
                    for (std::size_t d=0; d<D; ++d) {
                        float g1 = go[b*D+d] * w_impl->data()[d] * invrms[b];
                        x_impl->grad->data()[b*D+d] += g1 - x_impl->data()[b*D+d] * invrms[b] * dot;
                    }
                }
            }
        };
        out_impl->grad_fn = fn;
    }
    return out;
}

Tensor layer_norm(const Tensor& x, const Tensor& weight, const Tensor& bias, float eps) {
    check_cpu_f32(x, "layer_norm");
    if (x.ndim() != 2) throw std::runtime_error("layer_norm: expects 2D (B,D)");
    std::size_t B = x.shape()[0], D = x.shape()[1];
    Tensor out = make_out(x.shape(), x.requires_grad() || weight.requires_grad() || bias.requires_grad());
    std::vector<float> meanv(B, 0.0f), invstd(B, 0.0f);
    for (std::size_t b=0;b<B;++b) {
        float m=0.0f; for (std::size_t d=0; d<D; ++d) m += x.data()[b*D+d]; m /= static_cast<float>(D);
        float var=0.0f; for (std::size_t d=0; d<D; ++d) { float dv=x.data()[b*D+d]-m; var += dv*dv; } var /= static_cast<float>(D);
        float is = 1.0f / std::sqrt(var + eps);
        meanv[b]=m; invstd[b]=is;
        for (std::size_t d=0; d<D; ++d) out.data()[b*D+d] = (x.data()[b*D+d]-m)*is * weight.data()[d] + bias.data()[d];
    }
    if (out.requires_grad()) {
        auto out_impl = out.impl_ptr();
        auto x_impl = x.impl_ptr(); auto w_impl = weight.impl_ptr(); auto b_impl = bias.impl_ptr();
        auto fn = std::make_shared<GradFn>();
        fn->name = "LayerNormBackward";
        fn->inputs.push_back(Edge{x_impl, x_impl->grad_fn});
        fn->inputs.push_back(Edge{w_impl, w_impl->grad_fn});
        fn->inputs.push_back(Edge{b_impl, b_impl->grad_fn});
        fn->backward = [x_impl,w_impl,b_impl,out_impl,meanv,invstd,B,D](const Tensor&) {
            const float* go = out_impl->grad->data();
            if (b_impl->requires_grad) { ensure_grad(b_impl); for (std::size_t b=0;b<B;++b) for(std::size_t d=0;d<D;++d) b_impl->grad->data()[d]+=go[b*D+d]; }
            if (w_impl->requires_grad) { ensure_grad(w_impl); for (std::size_t b=0;b<B;++b) for(std::size_t d=0;d<D;++d) w_impl->grad->data()[d]+=go[b*D+d]*(x_impl->data()[b*D+d]-meanv[b])*invstd[b]; }
            if (x_impl->requires_grad) {
                ensure_grad(x_impl);
                for (std::size_t b=0;b<B;++b) {
                    float sum1=0.0f,sum2=0.0f;
                    for (std::size_t d=0; d<D; ++d) {
                        float xhat=(x_impl->data()[b*D+d]-meanv[b])*invstd[b];
                        float g = go[b*D+d]*w_impl->data()[d];
                        sum1 += g; sum2 += g * xhat;
                    }
                    float invD = 1.0f/static_cast<float>(D);
                    for (std::size_t d=0; d<D; ++d) {
                        float xhat=(x_impl->data()[b*D+d]-meanv[b])*invstd[b];
                        float g = go[b*D+d]*w_impl->data()[d];
                        x_impl->grad->data()[b*D+d] += invD * invstd[b] * (static_cast<float>(D)*g - sum1 - xhat*sum2);
                    }
                }
            }
        };
        out_impl->grad_fn = fn;
    }
    return out;
}

} // namespace ops
} // namespace osmium
