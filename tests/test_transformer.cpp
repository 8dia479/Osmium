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

OSMIUM_TEST(transformer_lite_v3_split_run_restores_model_and_adamw_exactly) {
    ArchConfig cfg;cfg.vocab_size=8;cfg.dim=8;cfg.hidden_dim=12;cfg.num_layers=2;
    cfg.seq_len=4;cfg.num_heads=2;cfg.activation_checkpointing=true;
    const std::vector<std::vector<int>> inputs={{1,2,3,4},{2,4,1,5},{3,1,6,2},{4,5,2,1},{1,6,3,5},{2,3,5,7}};
    const std::vector<std::vector<int>> targets={{2,3,4,5},{4,1,5,6},{1,6,2,7},{5,2,1,3},{6,3,5,4},{3,5,7,1}};
    auto train_range=[&](TransformerLiteModel& model,AdamWOptimizer& opt,std::size_t begin,std::size_t end) {
        for(std::size_t step=begin;step<end;++step) {
            opt.zero_grad();
            Tensor loss=ops::cross_entropy_indices(model.forward_tokens(inputs[step]),targets[step]);
            loss.backward();opt.step();
        }
    };
    TransformerLiteModel full(cfg,712);auto full_params=full.parameters();
    AdamWOptimizer full_opt(full_params,0.002f,0.87f,0.993f,1e-8f,0.001f);
    train_range(full,full_opt,0,inputs.size());

    TransformerLiteModel first(cfg,712);auto first_params=first.parameters();
    AdamWOptimizer first_opt(first_params,0.002f,0.87f,0.993f,1e-8f,0.001f);
    train_range(first,first_opt,0,3);
    TrainingResumeState state;state.global_step=3;state.data_cursor=3;
    state.dataset_identity="transformer-fixture-v1";state.data_ordering="fixed-sequence-order";
    state.training_config="TransformerLite,activation_checkpointing=1,AdamW,lr=0.002,steps=6";
    const std::string path="/tmp/osmium_transformer_lite_v3_split.ckpt";
    CHECK(save_training_checkpoint_v3(path,first_params,first_opt,nullptr,state,0.0f));

    TransformerLiteModel resumed(cfg,9999);auto resumed_params=resumed.parameters();
    AdamWOptimizer resumed_opt(resumed_params,0.7f);
    TrainingResumeState restored;CheckpointMeta meta;
    TrainingResumeRequirements req{state.dataset_identity,state.data_ordering,state.training_config};
    CHECK(load_training_checkpoint_v3(path,resumed_params,resumed_opt,nullptr,restored,&meta,&req));
    CHECK(restored.global_step==3);CHECK(restored.data_cursor==3);CHECK(meta.step==3);
    train_range(resumed,resumed_opt,restored.data_cursor,inputs.size());
    CHECK(full_opt.save_state()==resumed_opt.save_state());
    float max_param_diff=0.0f;
    for(std::size_t p=0;p<full_params.size();++p) {
        CHECK(full_params[p].name==resumed_params[p].name);
        for(std::size_t i=0;i<full_params[p].tensor.numel();++i)
            max_param_diff=std::max(max_param_diff,std::fabs(full_params[p].tensor.data()[i]-resumed_params[p].tensor.data()[i]));
    }
    CHECK(max_param_diff==0.0f);
    Tensor full_logits=full.forward_tokens({1,2,3,4});
    Tensor resumed_logits=resumed.forward_tokens({1,2,3,4});
    for(std::size_t i=0;i<full_logits.numel();++i)CHECK_NEAR(full_logits.data()[i],resumed_logits.data()[i],0.0f);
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
