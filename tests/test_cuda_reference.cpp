#include "test_common.hpp"
#include "../backend/cuda/cuda_reference.hpp"

#include <cmath>
#include <limits>

using namespace osmium::cuda_backend::reference;

OSMIUM_TEST(cuda_attention_cpu_reference_uniform_and_head_layout) {
    const float q[]={0,0,0,0};
    const float k[]={0,0,0,0};
    const float v[]={2,6,10,14};
    auto out=attention_forward(q,k,v,1,2,2,1);
    CHECK(out.size()==4);
    CHECK_NEAR(out[0],4.0f,1e-6f);
    CHECK_NEAR(out[1],4.0f,1e-6f);
    CHECK_NEAR(out[2],12.0f,1e-6f);
    CHECK_NEAR(out[3],12.0f,1e-6f);
}

OSMIUM_TEST(cuda_attention_cpu_reference_stable_softmax_and_noncausal_semantics) {
    const float q[]={1000.0f,1000.0f};
    const float k[]={1000.0f,999.0f};
    const float v[]={3.0f,9.0f};
    auto out=attention_forward(q,k,v,1,1,2,1);
    CHECK(out.size()==2);
    CHECK(std::isfinite(out[0]));CHECK(std::isfinite(out[1]));
    CHECK_NEAR(out[0],3.0f,1e-6f);CHECK_NEAR(out[1],3.0f,1e-6f);
    // With all-zero scores, an earlier query sees both values (unlike causal attention).
    const float q2[]={0,0},k2[]={0,0},v2[]={1,5};
    auto unmasked=attention_forward(q2,k2,v2,1,1,2,1);
    CHECK_NEAR(unmasked[0],3.0f,1e-6f);
}

OSMIUM_TEST(cuda_attention_cpu_reference_rejects_invalid_inputs_and_overflow) {
    const float x[]={0};
    bool zero_rejected=false;
    try{(void)attention_forward(x,x,x,1,1,0,1);}catch(const std::invalid_argument&){zero_rejected=true;}
    CHECK(zero_rejected);
    bool null_rejected=false;
    try{(void)attention_forward(nullptr,x,x,1,1,1,1);}catch(const std::invalid_argument&){null_rejected=true;}
    CHECK(null_rejected);
    bool overflow_rejected=false;
    try{(void)attention_forward(x,x,x,std::numeric_limits<std::size_t>::max(),2,1,1);}catch(const std::overflow_error&){overflow_rejected=true;}
    CHECK(overflow_rejected);
}

int main(){return osmium_test::run_all("test_cuda_reference");}
