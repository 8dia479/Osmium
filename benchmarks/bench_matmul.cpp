#include "../core/tensor.hpp"
#include "../core/ops.hpp"
#include "../training/utils.hpp"
#include <chrono>
#include <iostream>
#include <iomanip>
#include <vector>
#include <thread>

using namespace osmium;

static double seconds_now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static void bench_case(std::size_t M, std::size_t K, std::size_t N, int threads, int iters) {
    ops::set_num_threads(threads);
    Tensor a = Tensor::randn({M,K}, 0.0f, 1.0f, 1);
    Tensor b = Tensor::randn({K,N}, 0.0f, 1.0f, 2);
    // warmup
    Tensor c = ops::matmul(a,b);
    (void)c;
    double t0 = seconds_now();
    for (int i=0;i<iters;++i) {
        Tensor d = ops::matmul(a,b);
        // prevent optimize-out by touching one value
        if (d.data()[0] == 1234567.0f) std::cerr << "unlikely\n";
    }
    double t1 = seconds_now();
    double secs = (t1 - t0) / iters;
    double flops = 2.0 * static_cast<double>(M) * static_cast<double>(K) * static_cast<double>(N);
    double gflops = flops / secs / 1e9;
    std::cout << "  M=" << M << " K=" << K << " N=" << N
              << " threads=" << threads
              << " time_ms=" << std::fixed << std::setprecision(3) << (secs*1000.0)
              << " GFLOP/s=" << std::setprecision(3) << gflops
              << "\n";
}

int main() {
    std::cout << "=== Osmium CPU matmul benchmark ===\n";
    std::cout << "hardware_threads=" << std::thread::hardware_concurrency() << "\n";
    std::vector<int> thread_cases = {1, 2};
    std::vector<std::size_t> sizes = {128, 256, 512};
    for (auto s : sizes) {
        for (auto th : thread_cases) {
            int iters = (s <= 128) ? 20 : (s <= 256 ? 10 : 3);
            bench_case(s, s, s, th, iters);
        }
    }
    return 0;
}
