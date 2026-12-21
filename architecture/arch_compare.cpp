#include "arch_compare.hpp"
#include "../training/checkpointing.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace osmium {

static Tensor xavier_(std::size_t fan_in, std::size_t fan_out, const Shape& shape, uint64_t seed) {
    float stddev = std::sqrt(2.0f / static_cast<float>(fan_in + fan_out));
    return Tensor::randn(shape, 0.0f, stddev, seed, DType::F32, Device::cpu(), true);
}
static Tensor row_at_(const Tensor& x, std::size_t row) {
    std::size_t D = x.shape()[1];
    bool need_grad = GradMode::is_enabled() && x.requires_grad();
    Tensor out = Tensor::zeros({1,D}, DType::F32, Device::cpu(), need_grad);
    std::copy(x.data()+row*D, x.data()+(row+1)*D, out.data());
    if (need_grad) {
        auto out_impl = out.impl_ptr(); auto x_impl = x.impl_ptr();
        auto fn = std::make_shared<GradFn>(); fn->name="RowAtBackward"; fn->inputs.push_back(Edge{x_impl,x_impl->grad_fn});
        fn->backward=[x_impl,out_impl,row,D](const Tensor&){ if(!x_impl->requires_grad) return; if(!x_impl->grad) x_impl->grad=std::make_shared<TensorImpl>(x_impl->shape,DType::F32,Device::cpu(),false); for(std::size_t d=0;d<D;++d) x_impl->grad->data()[row*D+d]+=out_impl->grad->data()[d]; };
        out_impl->grad_fn=fn;
    }
    return out;
}
static Tensor concat_rows_(const std::vector<Tensor>& rows) {
    if (rows.empty()) throw std::runtime_error("concat_rows: empty");
    std::size_t T = rows.size(), D = rows[0].shape()[1];
    bool rg = GradMode::is_enabled() && std::any_of(rows.begin(), rows.end(), [](const Tensor& r){ return r.requires_grad(); });
    Tensor out = Tensor::zeros({T,D}, DType::F32, Device::cpu(), rg);
    for (std::size_t t=0;t<T;++t) std::copy(rows[t].data(), rows[t].data()+D, out.data()+t*D);
    if (rg) {
        auto out_impl = out.impl_ptr(); auto fn = std::make_shared<GradFn>(); fn->name="ConcatRowsBackward";
        std::vector<TensorPtr> row_impls; row_impls.reserve(T);
        for (auto& r:rows){ row_impls.push_back(r.impl_ptr()); fn->inputs.push_back(Edge{r.impl_ptr(), r.impl_ptr()->grad_fn}); }
        fn->backward=[row_impls,out_impl,T,D](const Tensor&){ const float* go=out_impl->grad->data(); for(std::size_t t=0;t<T;++t){ auto& ri=row_impls[t]; if(!ri->requires_grad) continue; if(!ri->grad) ri->grad=std::make_shared<TensorImpl>(ri->shape,DType::F32,Device::cpu(),false); for(std::size_t d=0;d<D;++d) ri->grad->data()[d]+=go[t*D+d]; } };
        out_impl->grad_fn=fn;
    }
    return out;
}

// ---------------- RWKV-lite ----------------
RWKVLiteBlock::RWKVLiteBlock(std::size_t dim, std::size_t hidden_dim, uint64_t seed): dim_(dim), hidden_(hidden_dim) {
    norm1_w_ = Tensor::ones({dim}, DType::F32, Device::cpu(), true);
    norm2_w_ = Tensor::ones({dim}, DType::F32, Device::cpu(), true);
    w_r_ = xavier_(dim,dim,{dim,dim},seed+1);
    w_k_ = xavier_(dim,dim,{dim,dim},seed+2);
    w_v_ = xavier_(dim,dim,{dim,dim},seed+3);
    w_o_ = xavier_(dim,dim,{dim,dim},seed+4);
    time_decay_ = Tensor::full({1,dim}, -2.0f, DType::F32, Device::cpu(), true); // sigmoid(-2) small
    w_cr_ = xavier_(dim,dim,{dim,dim},seed+5);
    w_ck_ = xavier_(dim,hidden_dim,{dim,hidden_dim},seed+6);
    w_cv_ = xavier_(hidden_dim,dim,{hidden_dim,dim},seed+7);
}

Tensor RWKVLiteBlock::forward(const Tensor& input) {
    if (input.ndim()!=2) throw std::runtime_error("RWKVLiteBlock expects (T,D)");
    std::size_t T=input.shape()[0], D=input.shape()[1];
    Tensor x = ops::rms_norm(input, norm1_w_, 1e-5f);
    Tensor decay = ops::sigmoid(time_decay_); // (1,D) in (0,1)
    Tensor state = Tensor::zeros({1,D}, DType::F32, Device::cpu(), true);
    std::vector<Tensor> ys; ys.reserve(T);
    for (std::size_t t=0;t<T;++t) {
        Tensor xt = row_at_(x,t);
        Tensor r = ops::sigmoid(ops::matmul(xt,w_r_));
        Tensor k = ops::matmul(xt,w_k_);
        Tensor v = ops::matmul(xt,w_v_);
        // wkv-lite state: state = decay*state + k*v ; out = r * state
        state = ops::add(ops::mul(decay,state), ops::mul(k,v));
        ys.push_back(ops::mul(r, state));
    }
    Tensor mixed = concat_rows_(ys);
    Tensor h = ops::add(input, ops::matmul(mixed, w_o_));
    // channel mix
    Tensor hn = ops::rms_norm(h, norm2_w_, 1e-5f);
    Tensor cr = ops::sigmoid(ops::matmul(hn, w_cr_));
    Tensor ck = ops::relu(ops::matmul(hn, w_ck_));
    Tensor cv = ops::matmul(ops::mul(ck, ck), w_cv_); // squared relu
    Tensor out = ops::add(h, ops::mul(cr, cv));
    return out;
}

std::vector<ParamRef> RWKVLiteBlock::parameters() {
    return {{"norm1_w",norm1_w_},{"norm2_w",norm2_w_},{"w_r",w_r_},{"w_k",w_k_},{"w_v",w_v_},{"w_o",w_o_},{"time_decay",time_decay_},{"w_cr",w_cr_},{"w_ck",w_ck_},{"w_cv",w_cv_}};
}

RWKVLiteModel::RWKVLiteModel(const ArchConfig& cfg): cfg_(cfg) {
    embed_ = Tensor::randn({cfg.vocab_size,cfg.dim},0.0f,0.02f,100,DType::F32,Device::cpu(),true);
    for (std::size_t i=0;i<cfg.num_layers;++i) blocks_.push_back(std::make_unique<RWKVLiteBlock>(cfg.dim,cfg.hidden_dim,200+i*10));
    final_norm_ = Tensor::ones({cfg.dim},DType::F32,Device::cpu(),true);
    lm_head_ = xavier_(cfg.dim,cfg.vocab_size,{cfg.dim,cfg.vocab_size},999);
}
Tensor RWKVLiteModel::forward_tokens(const std::vector<int>& tokens){ Tensor x=ops::gather_rows(embed_,tokens); for(auto& b:blocks_) x=b->forward(x); x=ops::rms_norm(x,final_norm_,1e-5f); return ops::matmul(x,lm_head_); }
std::vector<ParamRef> RWKVLiteModel::parameters(){ std::vector<ParamRef> p; p.push_back({"embed",embed_}); for(std::size_t i=0;i<blocks_.size();++i) for(auto& bp:blocks_[i]->parameters()) p.push_back({"blocks."+std::to_string(i)+"."+bp.name,bp.tensor}); p.push_back({"final_norm",final_norm_}); p.push_back({"lm_head",lm_head_}); return p; }

// ---------------- RetNet-lite ----------------
RetNetLiteBlock::RetNetLiteBlock(std::size_t dim, std::size_t hidden_dim, uint64_t seed): dim_(dim), hidden_(hidden_dim) {
    norm1_w_ = Tensor::ones({dim}, DType::F32, Device::cpu(), true);
    norm2_w_ = Tensor::ones({dim}, DType::F32, Device::cpu(), true);
    w_q_ = xavier_(dim,dim,{dim,dim},seed+1);
    w_k_ = xavier_(dim,dim,{dim,dim},seed+2);
    w_v_ = xavier_(dim,dim,{dim,dim},seed+3);
    w_o_ = xavier_(dim,dim,{dim,dim},seed+4);
    w_g_ = xavier_(dim,dim,{dim,dim},seed+5);
    gamma_ = Tensor::full({1,dim}, 2.0f, DType::F32, Device::cpu(), true); // sigmoid(2) decay
    w_up_ = xavier_(dim,hidden_dim,{dim,hidden_dim},seed+6);
    w_down_ = xavier_(hidden_dim,dim,{hidden_dim,dim},seed+7);
}

Tensor RetNetLiteBlock::forward(const Tensor& input) {
    if (input.ndim()!=2) throw std::runtime_error("RetNetLiteBlock expects (T,D)");
    std::size_t T=input.shape()[0], D=input.shape()[1];
    Tensor x = ops::rms_norm(input, norm1_w_, 1e-5f);
    Tensor gamma = ops::sigmoid(gamma_);
    Tensor state = Tensor::zeros({1,D}, DType::F32, Device::cpu(), true);
    std::vector<Tensor> ys; ys.reserve(T);
    for (std::size_t t=0;t<T;++t) {
        Tensor xt = row_at_(x,t);
        Tensor q = ops::matmul(xt,w_q_);
        Tensor k = ops::matmul(xt,w_k_);
        Tensor v = ops::matmul(xt,w_v_);
        Tensor g = ops::silu(ops::matmul(xt,w_g_));
        // retention (diagonal simplified): S = gamma*S + k*v ; y = g * q * S
        state = ops::add(ops::mul(gamma,state), ops::mul(k,v));
        ys.push_back(ops::mul(g, ops::mul(q, state)));
    }
    Tensor mixed = concat_rows_(ys);
    Tensor h = ops::add(input, ops::matmul(mixed, w_o_));
    Tensor hn = ops::rms_norm(h, norm2_w_, 1e-5f);
    Tensor ffn = ops::matmul(ops::silu(ops::matmul(hn,w_up_)), w_down_);
    return ops::add(h, ffn);
}
std::vector<ParamRef> RetNetLiteBlock::parameters() {
    return {{"norm1_w",norm1_w_},{"norm2_w",norm2_w_},{"w_q",w_q_},{"w_k",w_k_},{"w_v",w_v_},{"w_o",w_o_},{"w_g",w_g_},{"gamma",gamma_},{"w_up",w_up_},{"w_down",w_down_}};
}

RetNetLiteModel::RetNetLiteModel(const ArchConfig& cfg): cfg_(cfg) {
    embed_ = Tensor::randn({cfg.vocab_size,cfg.dim},0.0f,0.02f,100,DType::F32,Device::cpu(),true);
    for (std::size_t i=0;i<cfg.num_layers;++i) blocks_.push_back(std::make_unique<RetNetLiteBlock>(cfg.dim,cfg.hidden_dim,200+i*10));
    final_norm_ = Tensor::ones({cfg.dim},DType::F32,Device::cpu(),true);
    lm_head_ = xavier_(cfg.dim,cfg.vocab_size,{cfg.dim,cfg.vocab_size},999);
}
Tensor RetNetLiteModel::forward_tokens(const std::vector<int>& tokens){ Tensor x=ops::gather_rows(embed_,tokens); for(auto& b:blocks_) x=b->forward(x); x=ops::rms_norm(x,final_norm_,1e-5f); return ops::matmul(x,lm_head_); }
std::vector<ParamRef> RetNetLiteModel::parameters(){ std::vector<ParamRef> p; p.push_back({"embed",embed_}); for(std::size_t i=0;i<blocks_.size();++i) for(auto& bp:blocks_[i]->parameters()) p.push_back({"blocks."+std::to_string(i)+"."+bp.name,bp.tensor}); p.push_back({"final_norm",final_norm_}); p.push_back({"lm_head",lm_head_}); return p; }


// ---------------- Mamba-lite ----------------
MambaLiteBlock::MambaLiteBlock(std::size_t dim, std::size_t hidden_dim, uint64_t seed): dim_(dim), hidden_(hidden_dim) {
    norm1_w_ = Tensor::ones({dim}, DType::F32, Device::cpu(), true);
    norm2_w_ = Tensor::ones({dim}, DType::F32, Device::cpu(), true);
    w_in_ = xavier_(dim, dim, {dim, dim}, seed+1);
    w_gate_ = xavier_(dim, dim, {dim, dim}, seed+2);
    w_out_ = xavier_(dim, dim, {dim, dim}, seed+3);
    a_log_ = Tensor::full({1,dim}, -1.0f, DType::F32, Device::cpu(), true); // exp(-softplus(a_log)) decay
    w_b_ = xavier_(dim, dim, {dim, dim}, seed+4);
    w_c_ = xavier_(dim, dim, {dim, dim}, seed+5);
    w_up_ = xavier_(dim, hidden_dim, {dim, hidden_dim}, seed+6);
    w_down_ = xavier_(hidden_dim, dim, {hidden_dim, dim}, seed+7);
}

Tensor MambaLiteBlock::forward(const Tensor& input) {
    if (input.ndim()!=2) throw std::runtime_error("MambaLiteBlock expects (T,D)");
    std::size_t T=input.shape()[0], D=input.shape()[1];
    Tensor x = ops::rms_norm(input, norm1_w_, 1e-5f);
    // selective parameters (simplified): A is positive decay from a_log; B,C input-dependent
    // decay = exp(-softplus(a_log)) approximated with sigmoid for stability in this tiny reference
    Tensor decay = ops::sigmoid(a_log_); // (0,1)
    Tensor state = Tensor::zeros({1,D}, DType::F32, Device::cpu(), true);
    std::vector<Tensor> ys; ys.reserve(T);
    for (std::size_t t=0;t<T;++t) {
        Tensor xt = row_at_(x,t);
        Tensor u = ops::silu(ops::matmul(xt, w_in_));
        Tensor gate = ops::sigmoid(ops::matmul(xt, w_gate_));
        Tensor B = ops::matmul(xt, w_b_);
        Tensor C = ops::matmul(xt, w_c_);
        // selective scan (diagonal): state = decay*state + B*u ; y = C*state
        state = ops::add(ops::mul(decay, state), ops::mul(B, u));
        Tensor y = ops::mul(C, state);
        ys.push_back(ops::mul(gate, y));
    }
    Tensor mixed = concat_rows_(ys);
    Tensor h = ops::add(input, ops::matmul(mixed, w_out_));
    Tensor hn = ops::rms_norm(h, norm2_w_, 1e-5f);
    Tensor ffn = ops::matmul(ops::silu(ops::matmul(hn,w_up_)), w_down_);
    return ops::add(h, ffn);
}

std::vector<ParamRef> MambaLiteBlock::parameters() {
    return {{"norm1_w",norm1_w_},{"norm2_w",norm2_w_},{"w_in",w_in_},{"w_gate",w_gate_},{"w_out",w_out_},{"a_log",a_log_},{"w_b",w_b_},{"w_c",w_c_},{"w_up",w_up_},{"w_down",w_down_}};
}

MambaLiteModel::MambaLiteModel(const ArchConfig& cfg): cfg_(cfg) {
    embed_ = Tensor::randn({cfg.vocab_size,cfg.dim},0.0f,0.02f,100,DType::F32,Device::cpu(),true);
    for (std::size_t i=0;i<cfg.num_layers;++i) blocks_.push_back(std::make_unique<MambaLiteBlock>(cfg.dim,cfg.hidden_dim,200+i*10));
    final_norm_ = Tensor::ones({cfg.dim},DType::F32,Device::cpu(),true);
    lm_head_ = xavier_(cfg.dim,cfg.vocab_size,{cfg.dim,cfg.vocab_size},999);
}
Tensor MambaLiteModel::forward_tokens(const std::vector<int>& tokens){ Tensor x=ops::gather_rows(embed_,tokens); for(auto& b:blocks_) x=b->forward(x); x=ops::rms_norm(x,final_norm_,1e-5f); return ops::matmul(x,lm_head_); }
std::vector<ParamRef> MambaLiteModel::parameters(){ std::vector<ParamRef> p; p.push_back({"embed",embed_}); for(std::size_t i=0;i<blocks_.size();++i) for(auto& bp:blocks_[i]->parameters()) p.push_back({"blocks."+std::to_string(i)+"."+bp.name,bp.tensor}); p.push_back({"final_norm",final_norm_}); p.push_back({"lm_head",lm_head_}); return p; }

static std::size_t checked_add_count(std::size_t a,std::size_t b) {
    if(b>std::numeric_limits<std::size_t>::max()-a)throw std::overflow_error("TransformerLite parameter count overflow");
    return a+b;
}
static std::size_t checked_mul_count(std::size_t a,std::size_t b) {
    if(a&&b>std::numeric_limits<std::size_t>::max()/a)throw std::overflow_error("TransformerLite parameter count overflow");
    return a*b;
}

std::size_t transformer_lite_parameter_count(const ArchConfig& cfg) {
    if(cfg.vocab_size==0||cfg.dim==0||cfg.hidden_dim==0||cfg.num_layers==0||cfg.seq_len==0||
       cfg.num_heads==0||cfg.dim%cfg.num_heads!=0)
        throw std::invalid_argument("TransformerLite: invalid model configuration");
    const std::size_t d2=checked_mul_count(cfg.dim,cfg.dim);
    const std::size_t dh=checked_mul_count(cfg.dim,cfg.hidden_dim);
    std::size_t block=checked_mul_count(4,d2);
    block=checked_add_count(block,checked_mul_count(3,dh));
    block=checked_add_count(block,checked_mul_count(2,cfg.dim));
    std::size_t total=checked_mul_count(2,checked_mul_count(cfg.vocab_size,cfg.dim));
    total=checked_add_count(total,checked_mul_count(cfg.num_layers,block));
    total=checked_add_count(total,checked_mul_count(cfg.seq_len,cfg.dim));
    return checked_add_count(total,cfg.dim);
}

TransformerLiteBlock::TransformerLiteBlock(std::size_t dim,std::size_t hidden_dim,std::size_t heads,
                                           uint64_t seed,float eps)
    :dim_(dim),hidden_(hidden_dim),heads_(heads),eps_(eps) {
    if(dim_==0||hidden_==0||heads_==0||dim_%heads_!=0)
        throw std::invalid_argument("TransformerLiteBlock: invalid dimensions or head count");
    norm1_w_=Tensor::ones({dim_},DType::F32,Device::cpu(),true);
    norm2_w_=Tensor::ones({dim_},DType::F32,Device::cpu(),true);
    w_q_=xavier_(dim_,dim_,{dim_,dim_},seed+1);
    w_k_=xavier_(dim_,dim_,{dim_,dim_},seed+2);
    w_v_=xavier_(dim_,dim_,{dim_,dim_},seed+3);
    w_o_=xavier_(dim_,dim_,{dim_,dim_},seed+4);
    w_up_=xavier_(dim_,hidden_,{dim_,hidden_},seed+5);
    w_gate_=xavier_(dim_,hidden_,{dim_,hidden_},seed+6);
    w_down_=xavier_(hidden_,dim_,{hidden_,dim_},seed+7);
}

Tensor TransformerLiteBlock::forward(const Tensor& input) {
    if(input.ndim()!=2||input.shape()[1]!=dim_)
        throw std::runtime_error("TransformerLiteBlock expects (T, dim)");
    Tensor norm=ops::rms_norm(input,norm1_w_,eps_);
    Tensor q=ops::matmul(norm,w_q_),k=ops::matmul(norm,w_k_),v=ops::matmul(norm,w_v_);
    Tensor attended=ops::causal_multihead_attention(q,k,v,heads_);
    Tensor h=ops::add(input,ops::matmul(attended,w_o_));
    Tensor ffn_input=ops::rms_norm(h,norm2_w_,eps_);
    Tensor up=ops::matmul(ffn_input,w_up_);
    Tensor gate=ops::silu(ops::matmul(ffn_input,w_gate_));
    Tensor ffn=ops::matmul(ops::mul(up,gate),w_down_);
    return ops::add(h,ffn);
}

std::vector<ParamRef> TransformerLiteBlock::parameters() {
    return {{"norm1_w",norm1_w_},{"norm2_w",norm2_w_},{"w_q",w_q_},{"w_k",w_k_},
            {"w_v",w_v_},{"w_o",w_o_},{"w_up",w_up_},{"w_gate",w_gate_},{"w_down",w_down_}};
}

TransformerLiteModel::TransformerLiteModel(const ArchConfig& cfg,uint64_t seed):cfg_(cfg) {
    (void)transformer_lite_parameter_count(cfg_);
    embed_=Tensor::randn({cfg_.vocab_size,cfg_.dim},0.0f,0.02f,seed+100,DType::F32,Device::cpu(),true);
    position_=Tensor::randn({cfg_.seq_len,cfg_.dim},0.0f,0.02f,seed+101,DType::F32,Device::cpu(),true);
    for(std::size_t i=0;i<cfg_.num_layers;++i)
        blocks_.push_back(std::make_unique<TransformerLiteBlock>(cfg_.dim,cfg_.hidden_dim,cfg_.num_heads,seed+200+i*16));
    final_norm_=Tensor::ones({cfg_.dim},DType::F32,Device::cpu(),true);
    lm_head_=xavier_(cfg_.dim,cfg_.vocab_size,{cfg_.dim,cfg_.vocab_size},seed+999);
}

Tensor TransformerLiteModel::forward_tokens(const std::vector<int>& tokens) {
    if(tokens.empty())throw std::invalid_argument("TransformerLiteModel: token sequence must not be empty");
    if(tokens.size()>cfg_.seq_len)throw std::invalid_argument("TransformerLiteModel: sequence exceeds configured maximum");
    Tensor x=ops::add(ops::gather_rows(embed_,tokens),ops::row_slice(position_,0,tokens.size()));
    for(auto& block:blocks_) {
        if(cfg_.activation_checkpointing) {
            TransformerLiteBlock* block_ptr=block.get();
            x=checkpointed_forward(x,[block_ptr](const Tensor& input){return block_ptr->forward(input);});
        } else {
            x=block->forward(x);
        }
    }
    return ops::matmul(ops::rms_norm(x,final_norm_,1e-5f),lm_head_);
}

std::vector<ParamRef> TransformerLiteModel::parameters() {
    std::vector<ParamRef> params{{"embed",embed_},{"position",position_}};
    for(std::size_t i=0;i<blocks_.size();++i)
        for(const auto& p:blocks_[i]->parameters())params.push_back({"blocks."+std::to_string(i)+"."+p.name,p.tensor});
    params.push_back({"final_norm",final_norm_});params.push_back({"lm_head",lm_head_});
    return params;
}

} // namespace osmium
