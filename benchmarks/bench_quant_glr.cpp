#include "../architecture/model.hpp"
#include "../core/quant.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace osmium;

struct Summary {
    std::size_t fp32_bytes = 0;
    std::size_t int8_bytes = 0;
    std::size_t int8_pc_bytes = 0;
    std::size_t int4_bytes = 0;
    double int8_sqerr = 0.0;
    double int8_pc_sqerr = 0.0;
    double int4_sqerr = 0.0;
    std::size_t values = 0;
};

static std::string shape_text(const Shape& shape) {
    std::string out="[";
    for (std::size_t i=0;i<shape.size();++i) {
        if (i) out += ",";
        out += std::to_string(shape[i]);
    }
    return out+"]";
}

static double mse(const Tensor& a, const Tensor& b) {
    double sum = 0.0;
    for (std::size_t i=0;i<a.numel();++i) {
        const double d = static_cast<double>(a.data()[i]) - b.data()[i];
        sum += d*d;
    }
    return a.numel() ? sum / static_cast<double>(a.numel()) : 0.0;
}

static void add(Summary& total, const Tensor& t, bool include_pc) {
    const auto q8 = quantize_per_tensor_int8(t);
    const auto q8pc = include_pc ? quantize_per_channel_int8(t,1) : q8;
    const auto q4 = quantize_per_tensor_int4(t);
    const Tensor d8 = dequantize(q8);
    const Tensor d8pc = include_pc ? dequantize(q8pc) : d8;
    const Tensor d4 = dequantize(q4);
    total.fp32_bytes += t.numel()*sizeof(float);
    total.int8_bytes += q8.bytes();
    total.int8_pc_bytes += include_pc ? q8pc.bytes() : q8.bytes();
    total.int4_bytes += q4.bytes();
    total.int8_sqerr += mse(t,d8)*static_cast<double>(t.numel());
    total.int8_pc_sqerr += mse(t,d8pc)*static_cast<double>(t.numel());
    total.int4_sqerr += mse(t,d4)*static_cast<double>(t.numel());
    total.values += t.numel();
}

int main() {
    // Small, deterministic initialized GLR model; this is weight quantization
    // characterization, not a trained-model accuracy/perplexity evaluation.
    GLRConfig cfg;
    cfg.vocab_size=256; cfg.dim=64; cfg.hidden_dim=128; cfg.num_layers=2; cfg.seq_len=32;
    OsmiumTinyGLRModel model(cfg);
    const auto params=model.parameters();
    Summary total;
    std::cout << "=== GLR initialized-weight quantization report (CPU, no training) ===\n"
              << "config vocab=" << cfg.vocab_size << " dim=" << cfg.dim
              << " hidden=" << cfg.hidden_dim << " layers=" << cfg.num_layers
              << " params=" << glr_model_parameter_count(cfg) << "\n"
              << "format: symmetric int8/int4; per-channel axis=1 for 2D weights; bytes include scales and zero-point metadata\n"
              << "name\tshape\tvalues\tfp32_B\tint8_B\tint8_MSE\tint8pc_B\tint8pc_MSE\tint4_B\tint4_MSE\n";
    for (const auto& p : params) {
        const Tensor& t=p.tensor;
        const bool matrix=t.ndim()==2;
        const auto q8=quantize_per_tensor_int8(t);
        const auto q8pc=matrix ? quantize_per_channel_int8(t,1) : q8;
        const auto q4=quantize_per_tensor_int4(t);
        const Tensor d8=dequantize(q8);
        const Tensor d8pc=matrix ? dequantize(q8pc) : d8;
        const Tensor d4=dequantize(q4);
        std::cout << p.name << '\t' << shape_text(t.shape()) << '\t' << t.numel()
                  << '\t' << t.numel()*sizeof(float)
                  << '\t' << q8.bytes() << '\t' << std::scientific << mse(t,d8)
                  << '\t' << q8pc.bytes() << '\t' << mse(t,d8pc)
                  << '\t' << q4.bytes() << '\t' << mse(t,d4) << '\n';
        add(total,t,matrix);
    }
    const double denom=total.values ? static_cast<double>(total.values) : 1.0;
    std::cout << "TOTAL\t-\t" << total.values << '\t' << total.fp32_bytes
              << '\t' << total.int8_bytes << '\t' << std::scientific << total.int8_sqerr/denom
              << '\t' << total.int8_pc_bytes << '\t' << total.int8_pc_sqerr/denom
              << '\t' << total.int4_bytes << '\t' << total.int4_sqerr/denom << '\n'
              << "NOTE: Initialized small-model parameter error only. Not trained weights, activation error, model output error, perplexity, or generation quality.\n";
    return 0;
}
