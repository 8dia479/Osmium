#include "runtime.hpp"
#include <algorithm>

namespace osmium {

Runtime::Runtime(RuntimeOptions opts) : opts_(opts) {}

bool Runtime::load_checkpoint(const std::string& path, std::vector<ParamRef>& params, CheckpointMeta* meta) {
    return osmium::load_checkpoint(path, params, meta);
}

std::vector<int> Runtime::predict_classes(TinyMLP& model, const Tensor& input) {
    NoGradGuard ng;
    Tensor logits = model.forward(input); // (B,C)
    std::size_t B = logits.shape()[0];
    std::size_t C = logits.shape()[1];
    std::vector<int> out(B, 0);
    for (std::size_t b=0;b<B;++b) {
        std::size_t best = 0;
        float bestv = logits.data()[b*C];
        for (std::size_t c=1;c<C;++c) {
            float v = logits.data()[b*C+c];
            if (v > bestv) { bestv = v; best = c; }
        }
        out[b] = static_cast<int>(best);
    }
    return out;
}

std::vector<int> Runtime::predict_next_tokens(OsmiumTinyGLRModel& model, const std::vector<int>& tokens) {
    NoGradGuard ng;
    Tensor logits = model.forward_tokens(tokens); // (T,V)
    std::size_t T = logits.shape()[0];
    std::size_t V = logits.shape()[1];
    std::vector<int> out(T, 0);
    for (std::size_t t=0;t<T;++t) {
        std::size_t best = 0;
        float bestv = logits.data()[t*V];
        for (std::size_t v=1; v<V; ++v) {
            float val = logits.data()[t*V+v];
            if (val > bestv) { bestv = val; best = v; }
        }
        out[t] = static_cast<int>(best);
    }
    return out;
}

} // namespace osmium
