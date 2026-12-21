#include "test_common.hpp"
#include "../core/ops.hpp"

#include <cmath>
#include <vector>

using namespace osmium;

static Tensor attention_objective(const Tensor& q,const Tensor& k,const Tensor& v,
                                  const Tensor& weights,std::size_t heads) {
    return ops::sum(ops::mul(ops::causal_multihead_attention(q,k,v,heads),weights));
}

OSMIUM_TEST(causal_attention_shape_and_future_mask) {
    Tensor q=Tensor::from_vector({0.2f,-0.1f,0.4f,0.3f, 0.1f,0.7f,-0.2f,0.5f,
                                  -0.4f,0.3f,0.8f,-0.1f},{3,4});
    Tensor k=Tensor::from_vector({0.3f,0.5f,-0.2f,0.1f, -0.1f,0.2f,0.6f,-0.4f,
                                  0.7f,-0.3f,0.2f,0.5f},{3,4});
    Tensor v=Tensor::from_vector({1.0f,2.0f,3.0f,4.0f, 0.5f,-0.5f,1.5f,-1.5f,
                                  -2.0f,1.0f,0.25f,0.75f},{3,4});
    Tensor out=ops::causal_multihead_attention(q,k,v,2);
    CHECK(out.shape()==Shape({3,4}));
    Tensor v_changed=Tensor::from_vector({1.0f,2.0f,3.0f,4.0f, 0.5f,-0.5f,1.5f,-1.5f,
                                          100.0f,-100.0f,50.0f,-50.0f},{3,4});
    Tensor out_changed=ops::causal_multihead_attention(q,k,v_changed,2);
    for(std::size_t i=0;i<8;++i)CHECK_NEAR(out.data()[i],out_changed.data()[i],0.0f);
    CHECK(std::fabs(out.data()[8]-out_changed.data()[8])>1e-3f);
}

OSMIUM_TEST(causal_attention_gradients_match_finite_difference) {
    const std::vector<float> qv={0.1f,-0.2f,0.3f,0.5f, -0.3f,0.4f,0.2f,-0.1f, 0.6f,0.1f,-0.5f,0.2f};
    const std::vector<float> kv={-0.2f,0.3f,0.4f,-0.1f, 0.5f,-0.4f,0.1f,0.2f, 0.3f,0.2f,-0.2f,0.7f};
    const std::vector<float> vv={0.2f,0.7f,-0.4f,0.3f, -0.5f,0.1f,0.6f,-0.2f, 0.8f,-0.3f,0.2f,0.4f};
    const std::vector<float> weights={0.4f,-0.2f,0.5f,0.1f, -0.3f,0.6f,0.2f,-0.4f, 0.7f,0.3f,-0.5f,0.2f};
    Tensor q=Tensor::from_vector(qv,{3,4},DType::F32,Device::cpu(),true);
    Tensor k=Tensor::from_vector(kv,{3,4},DType::F32,Device::cpu(),true);
    Tensor v=Tensor::from_vector(vv,{3,4},DType::F32,Device::cpu(),true);
    Tensor w=Tensor::from_vector(weights,{3,4});
    attention_objective(q,k,v,w,2).backward();
    const float eps=1e-3f;
    auto check_tensor=[&](Tensor& x,const std::vector<float>& base,const Tensor& gx) {
        for(std::size_t i=0;i<base.size();++i) {
            x.data()[i]=base[i]+eps;
            const float plus=attention_objective(q,k,v,w,2).data()[0];
            x.data()[i]=base[i]-eps;
            const float minus=attention_objective(q,k,v,w,2).data()[0];
            x.data()[i]=base[i];
            const float numeric=(plus-minus)/(2.0f*eps);
            CHECK_NEAR(gx.data()[i],numeric,2e-3f);
        }
    };
    check_tensor(q,qv,q.grad());check_tensor(k,kv,k.grad());check_tensor(v,vv,v.grad());
}

OSMIUM_TEST(causal_attention_rejects_invalid_heads) {
    Tensor q=Tensor::zeros({2,3}),k=Tensor::zeros({2,3}),v=Tensor::zeros({2,3});
    bool zero_rejected=false,nondividing_rejected=false;
    try{(void)ops::causal_multihead_attention(q,k,v,0);}catch(const std::runtime_error&){zero_rejected=true;}
    try{(void)ops::causal_multihead_attention(q,k,v,2);}catch(const std::runtime_error&){nondividing_rejected=true;}
    CHECK(zero_rejected);CHECK(nondividing_rejected);
}

int main(){return osmium_test::run_all("test_attention");}
