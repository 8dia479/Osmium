#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// Pure CPU numerical references for low-level CUDA kernels whose semantics do
// not exactly match an existing core/ops operator. This header has no CUDA
// headers or runtime dependency and can be tested on ordinary CPU hosts.
namespace osmium::cuda_backend::reference {

inline std::size_t checked_product(std::size_t a,std::size_t b,const char* what) {
    if(a!=0 && b>std::numeric_limits<std::size_t>::max()/a)
        throw std::overflow_error(std::string("CUDA CPU reference ")+what+" size overflow");
    return a*b;
}

// Noncausal scaled dot-product attention matching cuda_backend::attention_forward.
// Layout is contiguous [batch,heads,sequence,dim], accumulation is float32.
inline std::vector<float> attention_forward(const float* q,const float* k,const float* v,
                                           std::size_t batch,std::size_t heads,
                                           std::size_t sequence,std::size_t dim) {
    if(batch==0 || heads==0 || sequence==0 || dim==0)
        throw std::invalid_argument("CUDA CPU reference attention dimensions must be nonzero");
    if(!q || !k || !v) throw std::invalid_argument("CUDA CPU reference attention input is null");
    const std::size_t rows=checked_product(checked_product(batch,heads,"attention"),sequence,"attention");
    const std::size_t total=checked_product(rows,dim,"attention");
    std::vector<float> out(total,0.0f),scores(sequence);
    const float scale=1.0f/std::sqrt(static_cast<float>(dim));
    for(std::size_t b=0;b<batch;++b) {
        for(std::size_t h=0;h<heads;++h) {
            const std::size_t base=(b*heads+h)*sequence*dim;
            for(std::size_t qi=0;qi<sequence;++qi) {
                float max_score=-std::numeric_limits<float>::infinity();
                for(std::size_t ki=0;ki<sequence;++ki) {
                    float dot=0.0f;
                    for(std::size_t d=0;d<dim;++d)
                        dot+=q[base+qi*dim+d]*k[base+ki*dim+d];
                    scores[ki]=dot*scale;
                    if(scores[ki]>max_score)max_score=scores[ki];
                }
                double denominator=0.0;
                for(float& score:scores) {
                    score=std::exp(score-max_score);
                    denominator+=score;
                }
                if(!(denominator>0.0) || !std::isfinite(denominator))
                    throw std::runtime_error("CUDA CPU reference attention softmax is nonfinite");
                for(std::size_t ki=0;ki<sequence;++ki) {
                    const float probability=static_cast<float>(scores[ki]/denominator);
                    for(std::size_t d=0;d<dim;++d)
                        out[base+qi*dim+d]+=probability*v[base+ki*dim+d];
                }
            }
        }
    }
    return out;
}

} // namespace osmium::cuda_backend::reference
