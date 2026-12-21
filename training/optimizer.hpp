#pragma once
#include "../core/tensor.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace osmium {

struct ParamRef {
    std::string name;
    Tensor tensor;
};

namespace optimizer_state_detail {
inline void put_u32(std::vector<uint8_t>& out, uint32_t v) {
    for (int i=0;i<4;++i) out.push_back(static_cast<uint8_t>(v >> (8*i)));
}
inline void put_u64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i=0;i<8;++i) out.push_back(static_cast<uint8_t>(v >> (8*i)));
}
inline void put_f32(std::vector<uint8_t>& out, float v) {
    uint32_t bits = 0; std::memcpy(&bits, &v, sizeof(bits)); put_u32(out, bits);
}
struct Reader {
    const std::vector<uint8_t>& bytes;
    std::size_t pos = 0;
    bool take(void* dst, std::size_t n) {
        if (pos > bytes.size() || n > bytes.size() - pos) return false;
        if (n) std::memcpy(dst, bytes.data() + pos, n);
        pos += n; return true;
    }
    bool u32(uint32_t& v) {
        uint8_t b[4]; if (!take(b,4)) return false;
        v = uint32_t(b[0]) | (uint32_t(b[1])<<8) | (uint32_t(b[2])<<16) | (uint32_t(b[3])<<24); return true;
    }
    bool u64(uint64_t& v) {
        uint8_t b[8]; if (!take(b,8)) return false;
        v = 0; for (int i=0;i<8;++i) v |= uint64_t(b[i]) << (8*i); return true;
    }
    bool f32(float& v) {
        uint32_t bits; if (!u32(bits)) return false; std::memcpy(&v, &bits, sizeof(v)); return std::isfinite(v);
    }
};
inline void put_floats(std::vector<uint8_t>& out, const std::vector<float>& v) {
    for (float x : v) put_f32(out, x);
}
inline bool read_floats(Reader& r, std::size_t n, std::vector<float>& out) {
    if (r.pos > r.bytes.size() || n > (r.bytes.size() - r.pos) / sizeof(float)) return false;
    out.resize(n);
    for (float& x : out) if (!r.f32(x)) return false;
    return true;
}
inline bool read_header(Reader& r, uint32_t expected_type, uint32_t& version) {
    const uint8_t magic[8] = {'O','S','O','P','T','1',0,0};
    uint8_t got[8]; uint32_t type=0;
    return r.take(got,8) && std::memcmp(got,magic,8)==0 && r.u32(version) &&
           (version==1 || version==2) && r.u32(type) && type==expected_type;
}
inline void put_param_schema(std::vector<uint8_t>& out,const std::vector<ParamRef>& params) {
    for(const auto& p:params) {
        put_u32(out,static_cast<uint32_t>(p.name.size()));
        out.insert(out.end(),p.name.begin(),p.name.end());
        put_u32(out,static_cast<uint32_t>(p.tensor.ndim()));
        for(std::size_t d:p.tensor.shape())put_u64(out,d);
    }
}
inline bool read_param_schema(Reader& r,const std::vector<ParamRef>& params) {
    for(const auto& p:params) {
        uint32_t name_len=0,ndim=0;
        if(!r.u32(name_len)||name_len>(1u<<20)||r.pos>r.bytes.size()||name_len>r.bytes.size()-r.pos)return false;
        std::string name(name_len,'\0');
        if(name_len&&!r.take(name.data(),name_len))return false;
        if(name!=p.name||!r.u32(ndim)||ndim>32||ndim!=p.tensor.ndim())return false;
        for(uint32_t i=0;i<ndim;++i){uint64_t d=0;if(!r.u64(d)||d!=p.tensor.shape()[i])return false;}
    }
    return true;
}
}

class LRScheduler {
public:
    virtual ~LRScheduler() = default;
    virtual float lr_at(std::size_t step) const = 0;
    virtual std::string name() const = 0;
    // Legacy custom schedulers remain source-compatible, but should override
    // these to persist their configuration/counters for full resume.
    virtual std::vector<uint8_t> save_state() const { return {}; }
    virtual bool load_state(const std::vector<uint8_t>& state) { return state.empty(); }
};

class Optimizer {
public:
    virtual ~Optimizer() = default;
    virtual void step() = 0;
    virtual void zero_grad() = 0;
    virtual std::string name() const = 0;
    virtual void set_lr(float) {}
    virtual float get_lr() const { return 0.0f; }
    // Versioned, self-contained optimizer state for exact local resume.
    virtual std::vector<uint8_t> save_state() const { return {}; }
    virtual bool load_state(const std::vector<uint8_t>&) { return false; }
};

class SGDOptimizer : public Optimizer {
public:
    SGDOptimizer(std::vector<ParamRef> params, float lr, float momentum = 0.0f, float weight_decay = 0.0f)
        : params_(std::move(params)), lr_(lr), momentum_(momentum), weight_decay_(weight_decay) {
        velocities_.assign(params_.size(), std::vector<float>{});
    }

    void step() override {
        for (std::size_t p = 0; p < params_.size(); ++p) {
            auto& t = params_[p].tensor;
            if (!t.defined() || !t.has_grad()) continue;
            Tensor g = t.grad();
            if (velocities_[p].empty()) velocities_[p].assign(t.numel(), 0.0f);
            for (std::size_t i = 0; i < t.numel(); ++i) {
                float grad = g.data()[i];
                if (weight_decay_ != 0.0f) grad += weight_decay_ * t.data()[i];
                if (momentum_ != 0.0f) {
                    velocities_[p][i] = momentum_ * velocities_[p][i] + grad;
                    grad = velocities_[p][i];
                }
                t.data()[i] -= lr_ * grad;
            }
        }
    }

    void zero_grad() override {
        for (auto& p : params_) if (p.tensor.defined()) p.tensor.zero_grad();
    }

    std::string name() const override { return "SGD"; }
    void set_lr(float lr) override { lr_ = lr; }
    float get_lr() const override { return lr_; }
    std::vector<uint8_t> save_state() const override {
        using namespace optimizer_state_detail;
        std::vector<uint8_t> out{'O','S','O','P','T','1',0,0};
        put_u32(out, 2); put_u32(out, 1);
        put_f32(out, lr_); put_f32(out, momentum_); put_f32(out, weight_decay_);
        put_u32(out, static_cast<uint32_t>(params_.size()));
        put_param_schema(out, params_);
        for (std::size_t i=0;i<params_.size();++i) {
            put_u64(out, velocities_[i].size());
            put_floats(out, velocities_[i]);
        }
        return out;
    }
    bool load_state(const std::vector<uint8_t>& state) override {
        using namespace optimizer_state_detail;
        Reader r{state};
        float lr=0, momentum=0, decay=0; uint32_t count=0, version=0;
        if (!read_header(r,1,version) || !r.f32(lr) || !r.f32(momentum) || !r.f32(decay) || !r.u32(count) || count != params_.size()) return false;
        if (version>=2 && !read_param_schema(r,params_)) return false;
        std::vector<std::vector<float>> velocities(count);
        for (std::size_t i=0;i<count;++i) {
            uint64_t n=0;
            if (!r.u64(n) || n > params_[i].tensor.numel() || (n != 0 && n != params_[i].tensor.numel()) || !read_floats(r,static_cast<std::size_t>(n),velocities[i])) return false;
        }
        if (r.pos != state.size()) return false;
        lr_=lr; momentum_=momentum; weight_decay_=decay; velocities_=std::move(velocities);
        return true;
    }

private:
    std::vector<ParamRef> params_;
    float lr_;
    float momentum_;
    float weight_decay_;
    std::vector<std::vector<float>> velocities_;
};

class AdamWOptimizer : public Optimizer {
public:
    AdamWOptimizer(std::vector<ParamRef> params, float lr = 1e-3f, float beta1 = 0.9f,
                   float beta2 = 0.999f, float eps = 1e-8f, float weight_decay = 0.01f)
        : params_(std::move(params)), lr_(lr), beta1_(beta1), beta2_(beta2), eps_(eps), weight_decay_(weight_decay) {
        m_.assign(params_.size(), {});
        v_.assign(params_.size(), {});
    }

    void step() override {
        step_++;
        const float bias1 = 1.0f - std::pow(beta1_, static_cast<float>(step_));
        const float bias2 = 1.0f - std::pow(beta2_, static_cast<float>(step_));
        for (std::size_t p = 0; p < params_.size(); ++p) {
            auto& t = params_[p].tensor;
            if (!t.defined() || !t.has_grad()) continue;
            Tensor g = t.grad();
            if (m_[p].empty()) { m_[p].assign(t.numel(), 0.0f); v_[p].assign(t.numel(), 0.0f); }
            for (std::size_t i = 0; i < t.numel(); ++i) {
                float grad = g.data()[i];
                // Decoupled weight decay
                t.data()[i] -= lr_ * weight_decay_ * t.data()[i];
                m_[p][i] = beta1_ * m_[p][i] + (1.0f - beta1_) * grad;
                v_[p][i] = beta2_ * v_[p][i] + (1.0f - beta2_) * grad * grad;
                float mhat = m_[p][i] / bias1;
                float vhat = v_[p][i] / bias2;
                t.data()[i] -= lr_ * mhat / (std::sqrt(vhat) + eps_);
            }
        }
    }

    void zero_grad() override {
        for (auto& p : params_) if (p.tensor.defined()) p.tensor.zero_grad();
    }

    std::string name() const override { return "AdamW"; }
    void set_lr(float lr) override { lr_ = lr; }
    float get_lr() const override { return lr_; }
    std::vector<uint8_t> save_state() const override {
        using namespace optimizer_state_detail;
        std::vector<uint8_t> out{'O','S','O','P','T','1',0,0};
        put_u32(out, 2); put_u32(out, 2); put_u64(out, step_);
        put_f32(out, lr_); put_f32(out, beta1_); put_f32(out, beta2_); put_f32(out, eps_); put_f32(out, weight_decay_);
        put_u32(out, static_cast<uint32_t>(params_.size()));
        put_param_schema(out, params_);
        for (std::size_t i=0;i<params_.size();++i) {
            put_u64(out, m_[i].size()); put_floats(out, m_[i]);
            put_u64(out, v_[i].size()); put_floats(out, v_[i]);
        }
        return out;
    }
    bool load_state(const std::vector<uint8_t>& state) override {
        using namespace optimizer_state_detail;
        Reader r{state};
        uint64_t step=0; uint32_t count=0,version=0;
        float lr=0,beta1=0,beta2=0,eps=0,decay=0;
        if (!read_header(r,2,version) || !r.u64(step) || !r.f32(lr) || !r.f32(beta1) || !r.f32(beta2) || !r.f32(eps) || !r.f32(decay) || !r.u32(count) || count != params_.size()) return false;
        if (version>=2 && !read_param_schema(r,params_)) return false;
        std::vector<std::vector<float>> m(count), v(count);
        for (std::size_t i=0;i<count;++i) {
            uint64_t mn=0,vn=0;
            if (!r.u64(mn) || mn > params_[i].tensor.numel() || (mn != 0 && mn != params_[i].tensor.numel()) || !read_floats(r,static_cast<std::size_t>(mn),m[i])) return false;
            if (!r.u64(vn) || vn > params_[i].tensor.numel() || vn != mn || !read_floats(r,static_cast<std::size_t>(vn),v[i])) return false;
        }
        if (r.pos != state.size() || step > std::numeric_limits<std::size_t>::max() || lr < 0.0f || beta1 < 0.0f || beta1 >= 1.0f || beta2 < 0.0f || beta2 >= 1.0f || eps <= 0.0f) return false;
        step_=static_cast<std::size_t>(step); lr_=lr; beta1_=beta1; beta2_=beta2; eps_=eps; weight_decay_=decay;
        m_=std::move(m); v_=std::move(v);
        return true;
    }

private:
    std::vector<ParamRef> params_;
    float lr_, beta1_, beta2_, eps_, weight_decay_;
    std::vector<std::vector<float>> m_;
    std::vector<std::vector<float>> v_;
    std::size_t step_ = 0;
};

// Experimental blockwise 8-bit AdamW state for memory-footprint studies.
// Master parameters/gradients and arithmetic remain F32; m is signed INT8,
// v is unsigned INT8, with one F32 scale per block. Not fused or GPU-backed.
class AdamW8bitOptimizer : public Optimizer {
public:
    AdamW8bitOptimizer(std::vector<ParamRef> params,float lr=1e-3f,float beta1=0.9f,
                       float beta2=0.999f,float eps=1e-8f,float weight_decay=0.01f,
                       std::size_t block_size=256)
        : params_(std::move(params)),lr_(lr),beta1_(beta1),beta2_(beta2),eps_(eps),
          weight_decay_(weight_decay),block_size_(block_size) {
        if(block_size_==0)throw std::invalid_argument("AdamW8bitOptimizer: block_size must be positive");
        m_q_.resize(params_.size());v_q_.resize(params_.size());
        m_scale_.resize(params_.size());v_scale_.resize(params_.size());
    }

    void step() override {
        if(step_==std::numeric_limits<std::size_t>::max())throw std::overflow_error("AdamW8bitOptimizer: step overflow");
        ++step_;
        const float bias1=1.0f-std::pow(beta1_,static_cast<float>(step_));
        const float bias2=1.0f-std::pow(beta2_,static_cast<float>(step_));
        for(std::size_t p=0;p<params_.size();++p) {
            Tensor& weight=params_[p].tensor;
            if(!weight.defined()||!weight.has_grad())continue;
            const std::size_t n=weight.numel();
            const std::size_t blocks=n/block_size_+(n%block_size_?1:0);
            if(m_q_[p].empty()&&n) {
                m_q_[p].assign(n,0);v_q_[p].assign(n,0);
                m_scale_[p].assign(blocks,1.0f);v_scale_[p].assign(blocks,1.0f);
            }
            Tensor grad=weight.grad();
            std::vector<float> mtmp,vtmp;
            for(std::size_t block=0;block<blocks;++block) {
                const std::size_t begin=block*block_size_;
                const std::size_t count=std::min(block_size_,n-begin);
                mtmp.resize(count);vtmp.resize(count);
                const float old_ms=m_scale_[p][block],old_vs=v_scale_[p][block];
                float max_m=0.0f,max_v=0.0f;
                for(std::size_t j=0;j<count;++j) {
                    const std::size_t i=begin+j;
                    const float g=grad.data()[i];
                    mtmp[j]=beta1_*(static_cast<float>(m_q_[p][i])*old_ms)+(1.0f-beta1_)*g;
                    vtmp[j]=beta2_*(static_cast<float>(v_q_[p][i])*old_vs)+(1.0f-beta2_)*g*g;
                    max_m=std::max(max_m,std::fabs(mtmp[j]));max_v=std::max(max_v,vtmp[j]);
                    weight.data()[i]-=lr_*weight_decay_*weight.data()[i];
                    const float mhat=mtmp[j]/bias1;
                    const float vhat=vtmp[j]/bias2;
                    weight.data()[i]-=lr_*mhat/(std::sqrt(vhat)+eps_);
                }
                const float new_ms=max_m==0.0f?1.0f:max_m/127.0f;
                const float new_vs=max_v==0.0f?1.0f:max_v/255.0f;
                m_scale_[p][block]=new_ms;v_scale_[p][block]=new_vs;
                for(std::size_t j=0;j<count;++j) {
                    const int mq=static_cast<int>(std::round(mtmp[j]/new_ms));
                    const int vq=static_cast<int>(std::round(vtmp[j]/new_vs));
                    m_q_[p][begin+j]=static_cast<int8_t>(std::max(-127,std::min(127,mq)));
                    v_q_[p][begin+j]=static_cast<uint8_t>(std::max(0,std::min(255,vq)));
                }
            }
        }
    }
    void zero_grad() override {for(auto& p:params_)if(p.tensor.defined())p.tensor.zero_grad();}
    std::string name() const override {return "AdamW8bit";}
    void set_lr(float lr) override {lr_=lr;}
    float get_lr() const override {return lr_;}
    std::size_t step_count() const noexcept {return step_;}
    std::size_t state_bytes() const noexcept {
        std::size_t bytes=0;
        for(std::size_t i=0;i<m_q_.size();++i)
            bytes+=m_q_[i].size()+v_q_[i].size()+(m_scale_[i].size()+v_scale_[i].size())*sizeof(float);
        return bytes;
    }
    std::vector<uint8_t> save_state() const override {
        using namespace optimizer_state_detail;
        if(params_.size()>std::numeric_limits<uint32_t>::max()||block_size_>std::numeric_limits<uint32_t>::max())return {};
        std::vector<uint8_t> out{'O','S','O','P','T','1',0,0};
        put_u32(out,2);put_u32(out,3);put_u64(out,step_);put_u32(out,static_cast<uint32_t>(block_size_));
        put_f32(out,lr_);put_f32(out,beta1_);put_f32(out,beta2_);put_f32(out,eps_);put_f32(out,weight_decay_);
        put_u32(out,static_cast<uint32_t>(params_.size()));put_param_schema(out,params_);
        for(std::size_t i=0;i<params_.size();++i) {
            put_u64(out,m_q_[i].size());out.insert(out.end(),m_q_[i].begin(),m_q_[i].end());
            put_u64(out,v_q_[i].size());out.insert(out.end(),v_q_[i].begin(),v_q_[i].end());
            put_u64(out,m_scale_[i].size());put_floats(out,m_scale_[i]);
            put_u64(out,v_scale_[i].size());put_floats(out,v_scale_[i]);
        }
        return out;
    }
    bool load_state(const std::vector<uint8_t>& state) override {
        using namespace optimizer_state_detail;
        Reader r{state};
        uint32_t version=0,count=0,block=0;uint64_t step=0;
        float lr=0,b1=0,b2=0,eps=0,decay=0;
        if(!read_header(r,3,version)||version!=2||!r.u64(step)||!r.u32(block)||block==0||block>(1u<<20)||
           !r.f32(lr)||!r.f32(b1)||!r.f32(b2)||!r.f32(eps)||!r.f32(decay)||!r.u32(count)||count!=params_.size()||
           !read_param_schema(r,params_))return false;
        std::vector<std::vector<int8_t>> mq(count);
        std::vector<std::vector<uint8_t>> vq(count);
        std::vector<std::vector<float>> ms(count),vs(count);
        for(std::size_t i=0;i<count;++i) {
            uint64_t mn=0,vn=0,msn=0,vsn=0;
            if(!r.u64(mn)||mn>params_[i].tensor.numel()||(mn!=0&&mn!=params_[i].tensor.numel())||mn>state.size()-r.pos)return false;
            mq[i].resize(static_cast<std::size_t>(mn));
            if(mn&&!r.take(mq[i].data(),static_cast<std::size_t>(mn)))return false;
            if(!r.u64(vn)||vn!=mn||vn>state.size()-r.pos)return false;
            vq[i].resize(static_cast<std::size_t>(vn));
            if(vn&&!r.take(vq[i].data(),static_cast<std::size_t>(vn)))return false;
            if(!r.u64(msn))return false;
            const uint64_t expected=mn?mn/block+(mn%block?1:0):0;
            if(msn!=expected||msn>(state.size()-r.pos)/sizeof(float))return false;
            if(!read_floats(r,static_cast<std::size_t>(msn),ms[i])||!r.u64(vsn)||vsn!=msn||
               vsn>(state.size()-r.pos)/sizeof(float)||!read_floats(r,static_cast<std::size_t>(vsn),vs[i]))return false;
            for(float x:ms[i])if(x<=0.0f)return false;
            for(float x:vs[i])if(x<=0.0f)return false;
        }
        if(r.pos!=state.size()||step>std::numeric_limits<std::size_t>::max()||lr<0.0f||b1<0.0f||b1>=1.0f||
           b2<0.0f||b2>=1.0f||eps<=0.0f)return false;
        step_=static_cast<std::size_t>(step);block_size_=block;lr_=lr;beta1_=b1;beta2_=b2;eps_=eps;weight_decay_=decay;
        m_q_=std::move(mq);v_q_=std::move(vq);m_scale_=std::move(ms);v_scale_=std::move(vs);
        return true;
    }
private:
    std::vector<ParamRef> params_;
    float lr_,beta1_,beta2_,eps_,weight_decay_;
    std::size_t block_size_,step_=0;
    std::vector<std::vector<int8_t>> m_q_;
    std::vector<std::vector<uint8_t>> v_q_;
    std::vector<std::vector<float>> m_scale_,v_scale_;
};

} // namespace osmium
