#pragma once
#include <cstddef>
#include <string>

namespace osmium::cuda_backend {

// Low-level CUDA device-buffer API. All device pointer arguments must refer to
// CUDA allocations created by this module or another CUDA runtime consumer.
// Launches are asynchronous on the optional stream; caller owns pointer and
// host-buffer lifetimes until completion. This module is not yet wired into
// Tensor Storage/autograd/Optimizer.

enum class UnaryOp { RELU, SIGMOID, TANH, EXP, LOG };

bool available() noexcept;
void device_memory_info(std::size_t& free_bytes, std::size_t& total_bytes);
void* allocate(std::size_t bytes);
void deallocate(void* device_ptr) noexcept;
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t bytes) : ptr_(allocate(bytes)) {}
    ~DeviceBuffer() { deallocate(ptr_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept : ptr_(other.ptr_) { other.ptr_=nullptr; }
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if(this!=&other){deallocate(ptr_);ptr_=other.ptr_;other.ptr_=nullptr;} return *this;
    }
    void* get() const noexcept { return ptr_; }
    template<class T> T* as() const noexcept { return static_cast<T*>(ptr_); }
private:
    void* ptr_ = nullptr;
};
void copy_host_to_device(void* dst, const void* src, std::size_t bytes, void* stream = nullptr);
void copy_device_to_host(void* dst, const void* src, std::size_t bytes, void* stream = nullptr);
void synchronize(void* stream = nullptr);
const char* runtime_version() noexcept;

void binary(const float* a, const float* b, float* out, std::size_t n, char op, void* stream = nullptr); // '+','-','*'
void scalar(const float* a, float value, float* out, std::size_t n, char op, void* stream = nullptr); // '+','*'
void unary(const float* a, float* out, std::size_t n, UnaryOp op, void* stream = nullptr);
void reduce_sum(const float* a, float* out_scalar, std::size_t n, void* stream = nullptr);
void reduce_mean(const float* a, float* out_scalar, std::size_t n, void* stream = nullptr);
void matmul(const float* a, const float* b, float* out,
            std::size_t m, std::size_t k, std::size_t n, void* stream = nullptr);
void rms_norm(const float* x, const float* weight, float* out,
              std::size_t rows, std::size_t cols, float eps, void* stream = nullptr);
void embedding(const float* weight, const int* ids, float* out,
               std::size_t count, std::size_t vocab, std::size_t dim, void* stream = nullptr);
void softmax_rows(const float* logits, float* out,
                  std::size_t rows, std::size_t cols, void* stream = nullptr);
void cross_entropy_indices(const float* logits, const int* targets, float* out_scalar,
                           float* scratch_row_losses, std::size_t rows, std::size_t cols,
                           void* stream = nullptr);
// Correctness/reference scaled dot-product attention; deliberately simple and
// not fused/tiled/FlashAttention. Layout [B,H,S,D], all F32.
void attention_forward(const float* q, const float* k, const float* v, float* out,
                       std::size_t batch, std::size_t heads, std::size_t seq, std::size_t dim,
                       void* stream = nullptr);

} // namespace osmium::cuda_backend
