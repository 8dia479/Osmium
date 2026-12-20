#include "test_common.hpp"
#include "../core/tensor.hpp"
#include "../core/ops.hpp"
#include "../architecture/model.hpp"
#include "../training/optimizer.hpp"
#include "../training/checkpoint.hpp"
#include "../training/trainer.hpp"
#include "../runtime/runtime.hpp"

#include <cstdio>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <vector>
#include <random>
#include <sstream>
#include <thread>
#include <atomic>

using namespace osmium;

OSMIUM_TEST(checkpoint_save_load_roundtrip) {
    TinyMLP model(2, 4, 2, 321);
    auto params = model.parameters();
    const std::string path = "/tmp/osmium_test_checkpoint.bin";

    CheckpointMeta meta;
    meta.step = 42;
    meta.loss = 0.123f;
    bool ok = save_checkpoint(path, params, meta);
    CHECK(ok);

    TinyMLP model2(2, 4, 2, 999);
    auto params2 = model2.parameters();
    CheckpointMeta meta2;
    bool ok2 = load_checkpoint(path, params2, &meta2);
    CHECK(ok2);
    CHECK(meta2.step == 42);
    CHECK_NEAR(meta2.loss, 0.123f, 1e-5f);

    CHECK(params.size() == params2.size());
    for (std::size_t i=0;i<params.size();++i) {
        CHECK(params[i].name == params2[i].name);
        CHECK(params[i].tensor.numel() == params2[i].tensor.numel());
        for (std::size_t j=0;j<params[i].tensor.numel();++j) {
            CHECK_NEAR(params[i].tensor.data()[j], params2[i].tensor.data()[j], 1e-6f);
        }
    }
    std::remove(path.c_str());
}

OSMIUM_TEST(checkpoint_restore_preserves_inference) {
    TinyMLP model(2, 8, 2, 1234);
    auto params = model.parameters();
    AdamWOptimizer opt(params, 0.05f, 0.9f, 0.999f, 1e-8f, 0.0f);
    std::vector<float> x_data = {0,0, 1,1, 0,1, 1,0};
    std::vector<int> targets = {0,0,1,1};
    for (int step=0; step<300; ++step) {
        opt.zero_grad();
        Tensor x = Tensor::from_vector(x_data, {4,2});
        Tensor loss = ops::cross_entropy_indices(model.forward(x), targets);
        loss.backward();
        opt.step();
    }
    Tensor x = Tensor::from_vector(x_data, {4,2});
    Tensor logits_before = model.forward(x);

    const std::string path = "/tmp/osmium_test_ckpt2.bin";
    CheckpointMeta meta; meta.step = 300; meta.loss = 0.0f;
    CHECK(save_checkpoint(path, params, meta));

    TinyMLP model2(2, 8, 2, 9999);
    auto params2 = model2.parameters();
    CHECK(load_checkpoint(path, params2, nullptr));

    Tensor logits_after = model2.forward(x);
    for (std::size_t i=0;i<logits_before.numel();++i) {
        CHECK_NEAR(logits_before.data()[i], logits_after.data()[i], 1e-5f);
    }
    std::remove(path.c_str());
}

OSMIUM_TEST(checkpoint_v3_roundtrips_adamw8bit_model_and_optimizer_state) {
    const std::vector<float> initial={-0.4f,-0.1f,0.15f,0.31f,0.8f};
    const std::vector<float> grad={0.3f,-0.2f,0.1f,0.05f,-0.4f};
    Tensor wa=Tensor::from_vector(initial,{initial.size()},DType::F32,Device::cpu(),true);
    std::vector<ParamRef> pa{{"w",wa}};
    AdamW8bitOptimizer oa(pa,0.002f,0.9f,0.99f,1e-8f,0.001f,2);
    auto apply=[&](AdamW8bitOptimizer& opt,Tensor& w){
        opt.zero_grad();
        Tensor loss=ops::sum(ops::mul(w,Tensor::from_vector(grad,{grad.size()})));
        loss.backward();opt.step();
    };
    for(int i=0;i<3;++i)apply(oa,wa);
    const std::string path="/tmp/osmium_checkpoint_adamw8bit_v3.bin";
    TrainingResumeState resume;
    resume.global_step=3;resume.dataset_identity="fixture-v1";resume.data_ordering="fixed-order";
    resume.training_config="adamw8bit-block2";
    CHECK(save_training_checkpoint_v3(path,pa,oa,nullptr,resume,0.5f));

    Tensor wb=Tensor::zeros({initial.size()},DType::F32,Device::cpu(),true);
    std::vector<ParamRef> pb{{"w",wb}};
    AdamW8bitOptimizer ob(pb,0.9f,0.4f,0.6f,1e-5f,0.0f,4);
    TrainingResumeState restored;
    TrainingResumeRequirements req{"fixture-v1","fixed-order","adamw8bit-block2"};
    CheckpointMeta meta;
    CHECK(load_training_checkpoint_v3(path,pb,ob,nullptr,restored,&meta,&req));
    CHECK(restored.global_step==3);
    CHECK(meta.step==3);
    apply(oa,wa);apply(ob,wb);
    CHECK(oa.save_state()==ob.save_state());
    for(std::size_t i=0;i<wa.numel();++i)CHECK_NEAR(wa.data()[i],wb.data()[i],0.0f);
    std::remove(path.c_str());
}

OSMIUM_TEST(checkpoint_resumes_adamw_exactly_across_split_run) {
    const std::vector<float> x_data = {0,0, 1,1, 0,1, 1,0};
    const std::vector<int> targets = {0,0,1,1};
    auto train_steps = [&](TinyMLP& model, AdamWOptimizer& opt, int steps) {
        for (int i=0;i<steps;++i) {
            opt.zero_grad();
            Tensor loss = ops::cross_entropy_indices(model.forward(Tensor::from_vector(x_data,{4,2})), targets);
            loss.backward();
            opt.step();
        }
    };

    TinyMLP uninterrupted(2, 8, 2, 731);
    auto u_params = uninterrupted.parameters();
    AdamWOptimizer u_opt(u_params, 0.013f, 0.87f, 0.992f, 1e-7f, 0.002f);
    train_steps(uninterrupted, u_opt, 20);

    TinyMLP first_half(2, 8, 2, 731);
    auto a_params = first_half.parameters();
    AdamWOptimizer a_opt(a_params, 0.013f, 0.87f, 0.992f, 1e-7f, 0.002f);
    train_steps(first_half, a_opt, 10);
    const std::string path = "/tmp/osmium_training_state_v2.ckpt";
    CheckpointMeta meta; meta.step = 10; meta.loss = 0.25f;
    CHECK(save_training_checkpoint(path, a_params, a_opt, meta));

    TinyMLP resumed(2, 8, 2, 9999);
    auto r_params = resumed.parameters();
    AdamWOptimizer r_opt(r_params, 0.5f); // saved hyperparameters must be restored too
    CheckpointMeta restored_meta;
    CHECK(load_training_checkpoint(path, r_params, r_opt, &restored_meta));
    CHECK(restored_meta.version == 2);
    CHECK(restored_meta.format == "osmium-checkpoint-v2");
    CHECK(restored_meta.step == 10);
    CHECK_NEAR(r_opt.get_lr(), u_opt.get_lr(), 0.0f);

    train_steps(uninterrupted, u_opt, 0); // already trained 20 steps
    // Continue only the interrupted run from its exact optimizer state.
    train_steps(resumed, r_opt, 10);
    auto u_after = uninterrupted.parameters();
    for (std::size_t p=0;p<u_after.size();++p)
        for (std::size_t j=0;j<u_after[p].tensor.numel();++j)
            CHECK_NEAR(u_after[p].tensor.data()[j], r_params[p].tensor.data()[j], 1e-7f);
    std::remove(path.c_str());
}

OSMIUM_TEST(checkpoint_resumes_sgd_momentum_exactly) {
    const std::vector<float> x_data = {0,0, 1,1, 0,1, 1,0};
    const std::vector<int> targets = {0,0,1,1};
    auto train_steps = [&](TinyMLP& model, SGDOptimizer& opt, int steps) {
        for (int i=0;i<steps;++i) {
            opt.zero_grad();
            Tensor loss = ops::cross_entropy_indices(model.forward(Tensor::from_vector(x_data,{4,2})), targets);
            loss.backward(); opt.step();
        }
    };
    TinyMLP full(2, 6, 2, 871);
    auto full_params = full.parameters();
    SGDOptimizer full_opt(full_params, 0.025f, 0.8f, 0.001f);
    train_steps(full, full_opt, 12);

    TinyMLP part(2, 6, 2, 871);
    auto part_params = part.parameters();
    SGDOptimizer part_opt(part_params, 0.025f, 0.8f, 0.001f);
    train_steps(part, part_opt, 4);
    const std::string path = "/tmp/osmium_sgd_state_v2.ckpt";
    CheckpointMeta meta; meta.step=4;
    CHECK(save_training_checkpoint(path, part_params, part_opt, meta));

    TinyMLP resumed(2, 6, 2, 441);
    auto resumed_params = resumed.parameters();
    SGDOptimizer resumed_opt(resumed_params, 0.9f);
    CHECK(load_training_checkpoint(path, resumed_params, resumed_opt));
    train_steps(resumed, resumed_opt, 8);
    for (std::size_t p=0;p<full_params.size();++p)
        for (std::size_t i=0;i<full_params[p].tensor.numel();++i)
            CHECK_NEAR(full_params[p].tensor.data()[i], resumed_params[p].tensor.data()[i], 1e-7f);
    std::remove(path.c_str());
}

OSMIUM_TEST(checkpoint_v3_full_state_roundtrip_and_scheduler_resume) {
    const std::vector<float> x_data = {0,0, 1,1, 0,1, 1,0};
    const std::vector<int> targets = {0,0,1,1};
    auto train = [&](TinyMLP& model, AdamWOptimizer& opt, CosineLRScheduler& sched, int begin, int end) {
        auto params = model.parameters();
        for (int step=begin;step<end;++step) {
            opt.set_lr(sched.lr_at(static_cast<std::size_t>(step)));
            opt.zero_grad();
            Tensor loss = ops::cross_entropy_indices(model.forward(Tensor::from_vector(x_data,{4,2})),targets);
            loss.backward(); opt.step();
        }
    };
    TinyMLP full(2, 7, 2, 712);
    auto full_params=full.parameters();
    AdamWOptimizer full_opt(full_params,0.03f,0.85f,0.99f,1e-7f,0.001f);
    CosineLRScheduler full_sched(0.03f,2,12,0.003f);
    train(full,full_opt,full_sched,0,12);

    TinyMLP part(2,7,2,712); auto part_params=part.parameters();
    AdamWOptimizer part_opt(part_params,0.03f,0.85f,0.99f,1e-7f,0.001f);
    CosineLRScheduler part_sched(0.03f,2,12,0.003f);
    train(part,part_opt,part_sched,0,5);
    TrainingResumeState state;
    state.global_step=5; state.epoch=2; state.data_cursor=91;
    state.data_ordering="seeded-permutation-v7"; state.dataset_identity="sha256:corpus-fixture";
    state.training_config="seq=8,batch=4,accum=2,precision=f32";
    std::mt19937_64 cpu_rng(125); for(int i=0;i<7;++i)(void)cpu_rng();
    std::ostringstream rng_out; rng_out<<cpu_rng; std::string rng_bytes=rng_out.str();
    state.cpu_rng_state.assign(rng_bytes.begin(),rng_bytes.end()); state.gpu_rng_state={9,8,7};
    const uint64_t next_rng_value=cpu_rng();
    state.gradient_accumulation_progress=0;
    state.scaler_enabled=true; state.scaler_scale=128.0f; state.scaler_growth_tracker=11;
    const std::string path="/tmp/osmium_checkpoint_v3_full.bin";
    CHECK(save_training_checkpoint_v3(path,part_params,part_opt,&part_sched,state,0.42f));

    TinyMLP reordered_model(2,7,2,8888); auto reordered_params=reordered_model.parameters();
    std::reverse(reordered_params.begin(),reordered_params.end());
    AdamWOptimizer reordered_opt(reordered_params,0.7f);
    CosineLRScheduler reordered_sched(0.9f,50,70,0.1f);
    TrainingResumeState rejected_state;
    CHECK(!load_training_checkpoint_v3(path,reordered_params,reordered_opt,&reordered_sched,rejected_state));

    TinyMLP resumed(2,7,2,9999); auto resumed_params=resumed.parameters();
    AdamWOptimizer resumed_opt(resumed_params,0.5f);
    CosineLRScheduler resumed_sched(0.8f,99,99,0.2f);
    TrainingResumeState restored;
    CheckpointMeta meta;
    CHECK(load_training_checkpoint_v3(path,resumed_params,resumed_opt,&resumed_sched,restored,&meta));
    CHECK(meta.version==3 && meta.format=="osmium-checkpoint-v3" && meta.step==5);
    CHECK(restored.epoch==2 && restored.data_cursor==91);
    CHECK(restored.data_ordering==state.data_ordering && restored.dataset_identity==state.dataset_identity);
    CHECK(restored.training_config==state.training_config);
    CHECK(restored.cpu_rng_state==state.cpu_rng_state && restored.gpu_rng_state==state.gpu_rng_state);
    std::string restored_rng_text(restored.cpu_rng_state.begin(),restored.cpu_rng_state.end());
    std::mt19937_64 restored_rng; std::istringstream rng_in(restored_rng_text); rng_in>>restored_rng;
    CHECK(static_cast<bool>(rng_in)); CHECK(restored_rng()==next_rng_value);
    CHECK(restored.scaler_enabled && restored.scaler_scale==128.0f && restored.scaler_growth_tracker==11);
    CHECK(resumed_sched.lr_at(7)==part_sched.lr_at(7));
    train(full,full_opt,full_sched,12,12);
    train(resumed,resumed_opt,resumed_sched,5,12);
    auto after=full.parameters();
    for (std::size_t p=0;p<after.size();++p)
        for (std::size_t i=0;i<after[p].tensor.numel();++i)
            CHECK_NEAR(after[p].tensor.data()[i],resumed_params[p].tensor.data()[i],1e-7f);
    std::remove(path.c_str());
}

OSMIUM_TEST(checkpoint_concurrent_writers_leave_one_complete_atomic_file) {
    const std::string path="/tmp/osmium_checkpoint_concurrent.ckpt";
    Tensor one=Tensor::ones({1024});
    Tensor two=Tensor::full({1024},2.0f);
    std::vector<ParamRef> p1{{"weight",one}}, p2{{"weight",two}};
    std::atomic<bool> saves_ok{true};
    auto writer=[&](const std::vector<ParamRef>& params,std::size_t base) {
        for(std::size_t i=0;i<12;++i) {
            CheckpointMeta meta; meta.step=base+i; meta.loss=static_cast<float>(base+i)*0.001f;
            if(!save_checkpoint(path,params,meta)) saves_ok=false;
        }
    };
    std::thread a(writer,std::cref(p1),1000), b(writer,std::cref(p2),2000);
    a.join(); b.join();
    CHECK(saves_ok.load());
    Tensor restored=Tensor::zeros({1024});
    std::vector<ParamRef> target{{"weight",restored}};
    CheckpointMeta meta;
    CHECK(load_checkpoint(path,target,&meta));
    const float expected=meta.step>=2000 ? 2.0f : 1.0f;
    CHECK(meta.step>=1000 && meta.step<2012);
    for(std::size_t i=0;i<restored.numel();++i) CHECK_NEAR(restored.data()[i],expected,0.0f);
    std::remove(path.c_str());
}

OSMIUM_TEST(checkpoint_v3_requirements_reject_before_parameter_mutation) {
    const std::string path="/tmp/osmium_checkpoint_v3_requirements.ckpt";
    TinyMLP source(2,5,2,771); auto source_params=source.parameters();
    AdamWOptimizer source_opt(source_params,0.02f);
    TrainingResumeState saved;
    saved.dataset_identity="dataset:abc";
    saved.data_ordering="sampler:shuffle-seed-3";
    saved.training_config="lr=.02,batch=4";
    saved.global_step=0;
    CHECK(save_training_checkpoint_v3(path,source_params,source_opt,nullptr,saved,0.5f));

    TinyMLP target(2,5,2,772); auto target_params=target.parameters();
    AdamWOptimizer target_opt(target_params,0.9f);
    std::vector<std::vector<float>> before;
    for (const auto& p:target_params) before.emplace_back(p.tensor.data(),p.tensor.data()+p.tensor.numel());
    const auto optimizer_before=target_opt.save_state();
    TrainingResumeState out; out.dataset_identity="sentinel";
    TrainingResumeRequirements wrong;
    wrong.dataset_identity="dataset:different";
    wrong.data_ordering=saved.data_ordering;
    wrong.training_config=saved.training_config;
    CHECK(!load_training_checkpoint_v3(path,target_params,target_opt,nullptr,out,nullptr,&wrong));
    CHECK(out.dataset_identity=="sentinel");
    CHECK(target_opt.save_state()==optimizer_before);
    for (std::size_t p=0;p<target_params.size();++p)
        for (std::size_t i=0;i<target_params[p].tensor.numel();++i)
            CHECK_NEAR(target_params[p].tensor.data()[i],before[p][i],0.0f);

    TrainingResumeRequirements correct{saved.dataset_identity,saved.data_ordering,saved.training_config};
    CHECK(load_training_checkpoint_v3(path,target_params,target_opt,nullptr,out,nullptr,&correct));
    CHECK(out.dataset_identity==saved.dataset_identity);
    std::remove(path.c_str());
}

OSMIUM_TEST(checkpoint_v3_partial_gradient_restore_and_atomic_failure) {
    TinyMLP model(2,4,2,83); auto params=model.parameters();
    for (std::size_t p=0;p<params.size();++p) {
        params[p].tensor.impl().grad=std::make_shared<TensorImpl>(params[p].tensor.shape(),DType::F32,Device::cpu(),false);
        for (std::size_t i=0;i<params[p].tensor.numel();++i) params[p].tensor.grad().data()[i]=float(p+1)*0.01f+float(i);
    }
    AdamWOptimizer opt(params,0.01f);
    TrainingResumeState state; state.global_step=3; state.gradient_accumulation_progress=1;
    for (auto& p:params) state.accumulated_gradients.emplace_back(p.tensor.grad().data(),p.tensor.grad().data()+p.tensor.numel());
    const std::string path="/tmp/osmium_checkpoint_v3_grad.bin";
    CHECK(save_training_checkpoint_v3(path,params,opt,nullptr,state));

    TinyMLP restored_model(2,4,2,99); auto restored_params=restored_model.parameters();
    AdamWOptimizer restored_opt(restored_params,0.5f); TrainingResumeState restored;
    CHECK(load_training_checkpoint_v3(path,restored_params,restored_opt,nullptr,restored));
    CHECK(restored.gradient_accumulation_progress==1);
    for (std::size_t p=0;p<params.size();++p)
        for (std::size_t i=0;i<params[p].tensor.numel();++i)
            CHECK_NEAR(restored_params[p].tensor.grad().data()[i],params[p].tensor.grad().data()[i],0.0f);

    // Failed replacement must preserve the prior target checkpoint byte-for-byte and loadable.
    std::ifstream in(path,std::ios::binary); std::vector<char> original((std::istreambuf_iterator<char>(in)),{}); in.close();
    TrainingResumeState bad=state; bad.accumulated_gradients[0].pop_back();
    CHECK(!save_training_checkpoint_v3(path,params,opt,nullptr,bad));
    std::ifstream after_file(path,std::ios::binary); std::vector<char> after_bytes((std::istreambuf_iterator<char>(after_file)),{}); after_file.close();
    CHECK(original==after_bytes);
    // A leftover partial temp from an interrupted writer must never replace/read as the target.
    { std::ofstream interrupted(path+".tmp",std::ios::binary|std::ios::trunc); interrupted << "partial write"; }
    TrainingResumeState still_loads;
    CHECK(load_training_checkpoint_v3(path,restored_params,restored_opt,nullptr,still_loads));
    std::remove((path+".tmp").c_str());

    // Truncation is rejected before parameter restoration.
    std::vector<char> truncated=original; CHECK(truncated.size()>64); truncated.pop_back();
    std::ofstream trunc_out(path,std::ios::binary|std::ios::trunc); trunc_out.write(truncated.data(),static_cast<std::streamsize>(truncated.size())); trunc_out.close();
    CHECK(!load_training_checkpoint_v3(path,restored_params,restored_opt,nullptr,restored));

    // One flipped byte is detected by the v3 checksum before parameter restoration.
    std::vector<char> corrupt=original; corrupt[40]^=0x20;
    std::ofstream out(path,std::ios::binary|std::ios::trunc); out.write(corrupt.data(),static_cast<std::streamsize>(corrupt.size())); out.close();
    std::vector<float> before;
    for (const auto& p:restored_params) before.insert(before.end(),p.tensor.data(),p.tensor.data()+p.tensor.numel());
    CHECK(!load_training_checkpoint_v3(path,restored_params,restored_opt,nullptr,restored));
    std::size_t off=0; for (const auto& p:restored_params) for (std::size_t i=0;i<p.tensor.numel();++i) CHECK_NEAR(p.tensor.data()[i],before[off++],0.0f);
    std::remove(path.c_str()); std::remove((path+".tmp").c_str());
}

OSMIUM_TEST(checkpoint_save_rejects_unsupported_metadata_version) {
    TinyMLP model(2, 4, 2, 17);
    auto params = model.parameters();
    CheckpointMeta meta;
    meta.version = 2;
    CHECK(!save_checkpoint("/tmp/osmium_invalid_version.ckpt", params, meta));
    std::remove("/tmp/osmium_invalid_version.ckpt");
    std::remove("/tmp/osmium_invalid_version.ckpt.tmp");
}

OSMIUM_TEST(checkpoint_rejects_truncation_without_partial_mutation) {
    TinyMLP source(2, 4, 2, 17);
    auto src_params = source.parameters();
    const std::string path = "/tmp/osmium_test_corrupt_checkpoint.bin";
    CHECK(save_checkpoint(path, src_params));

    TinyMLP target(2, 4, 2, 99);
    auto dst_params = target.parameters();
    std::vector<float> before;
    for (const auto& p : dst_params)
        before.insert(before.end(), p.tensor.data(), p.tensor.data() + p.tensor.numel());

    // Remove payload bytes so the loader must reject the file before applying data.
    std::ifstream in(path, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();
    CHECK(bytes.size() > 1);
    bytes.resize(bytes.size() - 1);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    out.close();

    CHECK(!load_checkpoint(path, dst_params));
    std::size_t offset = 0;
    for (const auto& p : dst_params) {
        for (std::size_t i=0;i<p.tensor.numel();++i) CHECK_NEAR(p.tensor.data()[i], before[offset++], 0.0f);
    }
    std::remove(path.c_str());
}

OSMIUM_TEST(runtime_predict_classes) {
    TinyMLP model(2, 8, 2, 1234);
    auto params = model.parameters();
    AdamWOptimizer opt(params, 0.05f, 0.9f, 0.999f, 1e-8f, 0.0f);
    std::vector<float> x_data = {0,0, 1,1, 0,1, 1,0};
    std::vector<int> targets = {0,0,1,1};
    for (int step=0; step<400; ++step) {
        opt.zero_grad();
        Tensor x = Tensor::from_vector(x_data, {4,2});
        Tensor loss = ops::cross_entropy_indices(model.forward(x), targets);
        loss.backward();
        opt.step();
    }
    Runtime rt;
    auto preds = rt.predict_classes(model, Tensor::from_vector(x_data, {4,2}));
    CHECK(preds.size() == 4);
    CHECK(preds[0] == 0);
    CHECK(preds[1] == 0);
    CHECK(preds[2] == 1);
    CHECK(preds[3] == 1);
}

int main() { return osmium_test::run_all("test_checkpoint"); }
