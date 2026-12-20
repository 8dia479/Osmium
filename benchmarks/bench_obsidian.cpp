#include "../core/obsidian.hpp"
#include "../core/ops.hpp"
#include "../core/quant.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace osmium;
using Clock = std::chrono::steady_clock;

static double millis(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b-a).count();
}

int main() {
    std::cout << "Osmium Obsidian adaptive groupwise quantization CPU prototype\n"
              << "format=packed signed 2/3/4/6/8-bit; symmetric per-group scale; decode-on-the-fly matvec\n"
              << "NOTE: this is a CPU research prototype, not a GPU kernel or final Obsidian format.\n";
    for (std::size_t rows : {256u, 1024u}) {
        const std::size_t cols = rows;
        Tensor w = Tensor::randn({rows, cols}, 0.0f, 0.02f, 20261213);
        Tensor x = Tensor::randn({cols}, 0.0f, 1.0f, 424242);
        obsidian::Config cfg;
        cfg.group_size = 128;
        cfg.max_relative_rmse = 0.035f;

        auto c0 = Clock::now();
        auto q = obsidian::compress(w, cfg);
        auto c1 = Clock::now();
        auto q4 = quantize_per_tensor_int4(w);
        Tensor q4_restored = dequantize(q4);
        Tensor restored = obsidian::decompress(q);
        auto c2 = Clock::now();
        Tensor yq = obsidian::matvec(q, x);
        auto c3 = Clock::now();
        Tensor yf = ops::matmul(w, x.reshape({cols, 1})).reshape({rows});
        auto c4 = Clock::now();
        Tensor yr = ops::matmul(restored, x.reshape({cols, 1})).reshape({rows});
        auto c5 = Clock::now();

        std::size_t original = w.numel() * sizeof(float);
        std::cout << std::fixed << std::setprecision(4)
                  << "shape=" << rows << "x" << cols
                  << " groups=" << q.groups.size()
                  << " average_bits_per_value=" << q.average_bits_per_value()
                  << " bits_histogram=";
        for (uint8_t b : {2,3,4,6,8}) {
            std::size_t n=0;
            for (const auto& g : q.groups) if (g.bits == b) n += g.element_count;
            if (n) std::cout << static_cast<int>(b) << "b:" << n << ",";
        }
        std::cout << "\n"
                  << "  bytes original_f32=" << original
                  << " packed_payload=" << q.packed.size()
                  << " metadata_in_memory=" << q.groups.size() * sizeof(obsidian::GroupMeta)
                  << " total_in_memory_estimate=" << q.compressed_bytes()
                  << " serialized_bytes=" << q.serialized_bytes()
                  << " payload_ratio=" << static_cast<double>(original) / q.packed.size()
                  << " total_ratio=" << static_cast<double>(original) / q.compressed_bytes() << "\n"
                  << "  mse=" << std::scientific << std::setprecision(8) << obsidian::mse(w, restored)
                  << " max_abs_error=" << obsidian::max_abs_error(w, restored)
                  << " int4_per_tensor_mse=" << obsidian::mse(w, q4_restored)
                  << " int4_per_tensor_bytes=" << q4.bytes()
                  << " matvec_max_abs_vs_f32=" << obsidian::max_abs_error(yq, yf)
                  << " matvec_decode_path_consistency=" << obsidian::max_abs_error(yq, yr) << "\n"
                  << std::fixed << std::setprecision(4)
                  << "  compress_ms=" << millis(c0,c1)
                  << " decompress_ms=" << millis(c1,c2)
                  << " packed_matvec_ms=" << millis(c2,c3)
                  << " fp32_matvec_ms=" << millis(c3,c4)
                  << " dequant_fp32_matvec_ms=" << millis(c4,c5) << "\n";
    }
    return 0;
}
