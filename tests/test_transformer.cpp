#include "test_common.hpp"
#include "../architecture/arch_compare.hpp"
#include "../core/ops.hpp"
#include "../training/checkpoint.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>

using namespace osmium;

OSMIUM_TEST(transformer_lite_count_and_parameter_shapes) {
    ArchConfig cfg;cfg.vocab_size=12;cfg.dim=8;cfg.hidden_dim=16;cfg.num_layers=2;cfg.seq_len=5;cfg.num_heads=2;
    TransformerLiteModel model(cfg,77);
    std::size_t actual=0;
    for(const auto& p:model.parameters())actual+=p.tensor.numel();
    CHECK(actual==transformer_lite_parameter_count(cfg));
    CHECK(model.name()=="TransformerLiteModel");
    Tensor logits=model.forward_tokens({1,2,3,4,5});
    CHECK(logits.shape()==Shape({5,12}));
    bool length_rejected=false;
    try{(void)model.forward_tokens({1,2,3,4,5,6});}catch(const std::invalid_argument&){length_rejected=true;}
    CHECK(length_rejected);
}

OSMIUM_TEST(transformer_lite_attention_is_causal) {
    ArchConfig cfg;cfg.vocab_size=16;cfg.dim=8;cfg.hidden_dim=16;cfg.num_layers=2;cfg.seq_len=5;cfg.num_heads=2;
    TransformerLiteModel model(cfg,123);
    Tensor a=model.forward_tokens({1,2,3,4,5});
    Tensor b=model.forward_tokens({1,2,3,9,10});
    for(std::size_t i=0;i<3*cfg.vocab_size;++i)CHECK_NEAR(a.data()[i],b.data()[i],0.0f);
    bool later_diff=false;
    for(std::size_t i=3*cfg.vocab_size;i<a.numel();++i)
        if(std::fabs(a.data()[i]-b.data()[i])>1e-6f)later_diff=true;
    CHECK(later_diff);
}

OSMIUM_TEST(transformer_lite_backprop_and_optimizer_step) {
    ArchConfig cfg;cfg.vocab_size=8;cfg.dim=8;cfg.hidden_dim=12;cfg.num_layers=1;cfg.seq_len=4;cfg.num_heads=2;
    TransformerLiteModel model(cfg,5);
    auto params=model.parameters();
    AdamWOptimizer opt(params,1e-3f);
    const std::vector<int> tokens={1,2,3,4};
    Tensor logits=model.forward_tokens(tokens);
    Tensor loss=ops::cross_entropy_indices(logits,{2,3,4,5});
    const float before=loss.data()[0];
    loss.backward();
    for(const auto& p:params) {
        CHECK(p.tensor.has_grad());
        CHECK(std::isfinite(p.tensor.grad().data()[0]));
    }
    opt.step();
    Tensor logits_after=model.forward_tokens(tokens);
    Tensor loss_after=ops::cross_entropy_indices(logits_after,{2,3,4,5});
    CHECK(std::isfinite(loss_after.data()[0]));
    CHECK(std::isfinite(before));
}

OSMIUM_TEST(transformer_lite_activation_checkpointing_matches_gradients) {
    ArchConfig normal_cfg;normal_cfg.vocab_size=9;normal_cfg.dim=8;normal_cfg.hidden_dim=12;
    normal_cfg.num_layers=2;normal_cfg.seq_len=4;normal_cfg.num_heads=2;
    ArchConfig recompute_cfg=normal_cfg;recompute_cfg.activation_checkpointing=true;
    TransformerLiteModel normal(normal_cfg,17),recomputed(recompute_cfg,17);
    const std::vector<int> tokens={1,3,2,4};
    Tensor normal_loss=ops::cross_entropy_indices(normal.forward_tokens(tokens),{3,2,4,5});
    Tensor recomputed_loss=ops::cross_entropy_indices(recomputed.forward_tokens(tokens),{3,2,4,5});
    CHECK_NEAR(normal_loss.data()[0],recomputed_loss.data()[0],0.0f);
    normal_loss.backward();recomputed_loss.backward();
    auto np=normal.parameters(),rp=recomputed.parameters();
    CHECK(np.size()==rp.size());
    float max_grad_diff=0.0f;
    for(std::size_t p=0;p<np.size();++p) {
        CHECK(np[p].name==rp[p].name);
        CHECK(np[p].tensor.has_grad()&&rp[p].tensor.has_grad());
        for(std::size_t i=0;i<np[p].tensor.numel();++i)
            max_grad_diff=std::max(max_grad_diff,std::fabs(np[p].tensor.grad().data()[i]-rp[p].tensor.grad().data()[i]));
    }
    CHECK(max_grad_diff<1e-5f);
}

OSMIUM_TEST(transformer_lite_checkpoint_roundtrip_preserves_logits) {
    ArchConfig cfg;cfg.vocab_size=10;cfg.dim=8;cfg.hidden_dim=16;cfg.num_layers=1;cfg.seq_len=4;cfg.num_heads=2;
    TransformerLiteModel source(cfg,41);
    auto src_params=source.parameters();
    const std::vector<int> tokens={2,3,4,5};
    Tensor expected=source.forward_tokens(tokens);
    const std::string path="/tmp/osmium_transformer_lite_checkpoint.bin";
    CheckpointMeta meta;meta.step=23;meta.loss=0.25f;
    CHECK(save_checkpoint(path,src_params,meta));
    TransformerLiteModel restored(cfg,99);
    auto dst_params=restored.parameters();
    CheckpointMeta loaded;
    CHECK(load_checkpoint(path,dst_params,&loaded));
    CHECK(loaded.step==23);
    Tensor actual=restored.forward_tokens(tokens);
    for(std::size_t i=0;i<expected.numel();++i)CHECK_NEAR(actual.data()[i],expected.data()[i],0.0f);
    std::remove(path.c_str());
}

OSMIUM_TEST(transformer_lite_rejects_invalid_config) {
    ArchConfig cfg;cfg.dim=7;cfg.num_heads=2;
    bool rejected=false;
    try{(void)transformer_lite_parameter_count(cfg);}catch(const std::invalid_argument&){rejected=true;}
    CHECK(rejected);
    cfg.dim=std::numeric_limits<std::size_t>::max();cfg.num_heads=1;cfg.hidden_dim=2;cfg.vocab_size=2;cfg.num_layers=1;
    bool overflow=false;
    try{(void)transformer_lite_parameter_count(cfg);}catch(const std::overflow_error&){overflow=true;}
    CHECK(overflow);
}

int main(){return osmium_test::run_all("test_transformer");}
