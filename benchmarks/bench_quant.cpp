#include "../core/tensor.hpp"
#include "../core/ops.hpp"
#include "../core/quant.hpp"
#include "../memory/allocator.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace osmium;
using Clock = std::chrono::high_resolution_clock;

static double ms_since(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

struct BenchRow {
    std::string name;
    std::string dtype;
    int M=0,N=0,K=0;
    int warmup=0;
    int iters=0;
    double avg_ms=0;
    double p50_ms=0;
    double min_ms=0;
    double gflops=0;
    double mats_per_sec=0;
    std::size_t weight_bytes=0;
    std::size_t activation_bytes=0;
    std::size_t output_bytes=0;
    float mse_vs_fp32=0;
    float max_abs_err_vs_fp32=0;
    std::string note;
};

static void print_header() {
    std::cout << std::left
              << std::setw(28) << "name"
              << std::setw(10) << "dtype"
              << std::setw(14) << "shape(MxKxN)"
              << std::setw(8) << "warmup"
              << std::setw(8) << "iters"
              << std::setw(12) << "avg_ms"
              << std::setw(12) << "p50_ms"
              << std::setw(12) << "min_ms"
              << std::setw(12) << "GFLOP/s"
              << std::setw(14) << "weight_bytes"
              << std::setw(14) << "act_bytes"
              << std::setw(14) << "mse_vs_fp32"
              << std::setw(14) << "max_abs"
              << "note" << "\n";
}

static void print_row(const BenchRow& r) {
    std::string shape = std::to_string(r.M) + "x" + std::to_string(r.K) + "x" + std::to_string(r.N);
    std::cout << std::left
              << std::setw(28) << r.name
              << std::setw(10) << r.dtype
              << std::setw(14) << shape
              << std::setw(8) << r.warmup
              << std::setw(8) << r.iters
              << std::setw(12) << std::fixed << std::setprecision(4) << r.avg_ms
              << std::setw(12) << std::fixed << std::setprecision(4) << r.p50_ms
              << std::setw(12) << std::fixed << std::setprecision(4) << r.min_ms
              << std::setw(12) << std::fixed << std::setprecision(3) << r.gflops
              << std::setw(14) << r.weight_bytes
              << std::setw(14) << r.activation_bytes
              << std::setw(14) << std::scientific << std::setprecision(3) << r.mse_vs_fp32
              << std::setw(14) << std::scientific << std::setprecision(3) << r.max_abs_err_vs_fp32
              << r.note << "\n";
    std::cout.unsetf(std::ios::floatfield);
}

static BenchRow bench_fp32(const Tensor& A, const Tensor& W, int warmup, int iters) {
    BenchRow r;
    r.name = "fp32_matmul";
    r.dtype = "fp32";
    r.M = (int)A.shape()[0]; r.K = (int)A.shape()[1]; r.N = (int)W.shape()[1];
    r.warmup = warmup; r.iters = iters;
    r.weight_bytes = W.numel() * sizeof(float);
    r.activation_bytes = A.numel() * sizeof(float);
    r.output_bytes = (std::size_t)r.M * (std::size_t)r.N * sizeof(float);

    for (int i=0;i<warmup;++i) { Tensor out = ops::matmul(A,W); (void)out.data()[0]; }
    std::vector<double> times;
    times.reserve(iters);
    for (int i=0;i<iters;++i) {
        auto t0=Clock::now();
        Tensor out = ops::matmul(A,W);
        volatile float sink = out.data()[0]; (void)sink;
        auto t1=Clock::now();
        times.push_back(ms_since(t0,t1));
    }
    std::sort(times.begin(), times.end());
    double sum=0; for(double x:times) sum+=x;
    r.avg_ms = sum / times.size();
    r.p50_ms = times[times.size()/2];
    r.min_ms = times.front();
    double flops = 2.0 * (double)r.M * (double)r.N * (double)r.K;
    r.gflops = flops / (r.avg_ms/1000.0) / 1e9;
    r.mats_per_sec = 1000.0 / r.avg_ms;
    r.note = "reference (existing CPU matmul)";
    return r;
}

static BenchRow bench_quant(const std::string& name, QuantType type, const Tensor& A, const Tensor& W,
                            const Tensor& ref, int warmup, int iters, const std::string& note) {
    BenchRow r;
    r.name = name;
    r.dtype = (type == QuantType::INT4_PER_TENSOR) ? "int4(pt)" : (type == QuantType::INT8_PER_CHANNEL ? "int8(pc)" : "int8(pt)");
    r.M = (int)A.shape()[0]; r.K = (int)A.shape()[1]; r.N = (int)W.shape()[1];
    r.warmup = warmup; r.iters = iters;
    r.activation_bytes = A.numel() * sizeof(float); // dynamic quantized activations are computed per call
    r.output_bytes = (std::size_t)r.M * (std::size_t)r.N * sizeof(float);

    auto ql = QuantizedLinear::from_linear(W, Tensor(), type);
    r.weight_bytes = ql.weight_bytes();

    // correctness vs fp32
    {
        Tensor out = ql.forward(A);
        r.mse_vs_fp32 = quantization_mse(ref, out);
        r.max_abs_err_vs_fp32 = quantization_max_abs_error(ref, out);
    }

    for (int i=0;i<warmup;++i) { Tensor out = ql.forward(A); (void)out.data()[0]; }
    std::vector<double> times; times.reserve(iters);
    for (int i=0;i<iters;++i) {
        auto t0=Clock::now();
        Tensor out = ql.forward(A);
        volatile float sink = out.data()[0]; (void)sink;
        auto t1=Clock::now();
        times.push_back(ms_since(t0,t1));
    }
    std::sort(times.begin(), times.end());
    double sum=0; for(double x:times) sum+=x;
    r.avg_ms = sum / times.size();
    r.p50_ms = times[times.size()/2];
    r.min_ms = times.front();
    double flops = 2.0 * (double)r.M * (double)r.N * (double)r.K;
    r.gflops = flops / (r.avg_ms/1000.0) / 1e9;
    r.mats_per_sec = 1000.0 / r.avg_ms;
    r.note = note;
    return r;
}

static void run_case(int M, int K, int N, int warmup, int iters, uint64_t seed) {
    Tensor A = Tensor::randn({(std::size_t)M,(std::size_t)K}, 0.0f, 0.5f, seed);
    Tensor W = Tensor::randn({(std::size_t)K,(std::size_t)N}, 0.0f, 0.5f, seed+1);

    BenchRow fp = bench_fp32(A,W,warmup,iters);
    print_row(fp);

    Tensor ref = ops::matmul(A,W); // FP32 reference for error measurement
    BenchRow q8t = bench_quant("quant_int8_per_tensor", QuantType::INT8_PER_TENSOR, A,W,
                               ref, warmup, iters,
                               "dynamic act int8 + int32 accum; dequant to fp32");
    print_row(q8t);

    BenchRow q8c = bench_quant("quant_int8_per_channel", QuantType::INT8_PER_CHANNEL, A,W,
                               ref, warmup, iters,
                               "per-channel weight scales; dynamic act int8");
    print_row(q8c);

    BenchRow q4 = bench_quant("quant_int4_per_tensor", QuantType::INT4_PER_TENSOR, A,W,
                              ref, warmup, iters,
                              "packed weights; scalar nibble extraction + int32 MAC, no int4 kernel");
    print_row(q4);

    // also report theoretical storage
    std::cout << "  [storage] fp32_weight=" << (K*N*4) << "B"
              << " int8_total_quantizedlinear=" << q8t.weight_bytes << "B"
              << " int4_total_quantizedlinear=" << q4.weight_bytes << "B"
              << " int4_packed_payload=" << ((K*N + 1)/2) << "B"
              << "\n";
}

int main() {
    std::cout << "=== Osmium Quantization Benchmark (CPU, measured) ===\n";
    std::cout << "Notes:\n";
    std::cout << "- FP32 reference uses existing ops::matmul (CPU backend).\n";
    std::cout << "- INT8/INT4 use QuantizedLinear: dynamic activation quantization + integer accumulation (int32) + dequantized FP32 output.\n";
    std::cout << "- INT4 is PACKED for storage (2 values/byte) but arithmetic path unpacks nibbles; NO dedicated int4 kernel / NO hardware acceleration claimed.\n";
    std::cout << "- Timings are wall-clock on this sandbox CPU. Reproducible given same build/env.\n\n";

    print_header();
    // Multiple sizes, including larger ones. Iterations chosen to keep runtime reasonable.
    run_case(64, 64, 64, 3, 20, 1);
    run_case(128, 128, 128, 2, 10, 2);
    run_case(256, 256, 256, 2, 8, 3);
    run_case(512, 512, 512, 1, 4, 4);
    run_case(1, 1024, 1024, 1, 4, 5); // vector-matrix style (inference-like)

    std::cout << "\nEnvironment note: CPU-only sandbox; no GPU/NPU acceleration.\n";
    return 0;
}
