#include "test_common.hpp"
#include "../core/tensor.hpp"
#include "../core/ops.hpp"
#include "../architecture/model.hpp"
#include "../training/optimizer.hpp"
#include "../training/trainer.hpp"
#include "../training/utils.hpp"
#include "../training/checkpoint.hpp"
#include <cstdio>
#include <cmath>
#include <vector>

using namespace osmium;

OSMIUM_TEST(trainer_fullbatch_loss_decreases) {
    TinyMLP model(2, 8, 2, 1234);
    auto params = model.parameters();
    AdamWOptimizer opt(params, 0.05f, 0.9f, 0.999f, 1e-8f, 0.0f);
    TrainConfig cfg; cfg.steps = 100; cfg.grad_accum_steps = 1; cfg.log_every = 0; cfg.clip_grad = true; cfg.max_grad_norm = 5.0f;
    Trainer trainer(params, opt, cfg);

    std::vector<float> x_data = {0,0, 1,1, 0,1, 1,0};
    std::vector<int> targets = {0,0,1,1};
    float first = 0, last = 0;
    for (std::size_t step=0; step<cfg.steps; ++step) {
        auto m = trainer.train_step({[&]() {
            Tensor x = Tensor::from_vector(x_data, {4,2});
            return ops::cross_entropy_indices(model.forward(x), targets);
        }}, 4, step);
        if (step==0) first = m.loss;
        last = m.loss;
    }
    CHECK(last < first);
    CHECK(last < 0.1f);
}

OSMIUM_TEST(trainer_grad_accum_matches_fullbatch) {
    // same initial weights
    TinyMLP full(2, 8, 2, 777);
    TinyMLP acc(2, 8, 2, 777);
    auto p_full = full.parameters();
    auto p_acc = acc.parameters();
    SGDOptimizer opt_full(p_full, 0.1f);
    SGDOptimizer opt_acc(p_acc, 0.1f);
    TrainConfig cfg; cfg.log_every = 0; cfg.clip_grad = false; cfg.check_finite = true; cfg.grad_accum_steps = 2;
    Trainer t_full(p_full, opt_full, cfg);
    Trainer t_acc(p_acc, opt_acc, cfg);

    std::vector<float> x_all = {0,0, 1,1, 0,1, 1,0};
    std::vector<int> y_all = {0,0,1,1};
    std::vector<float> x0 = {0,0, 1,1}; std::vector<int> y0 = {0,0};
    std::vector<float> x1 = {0,1, 1,0}; std::vector<int> y1 = {1,1};

    // full batch single microbatch
    t_full.train_step({[&]() {
        return ops::cross_entropy_indices(full.forward(Tensor::from_vector(x_all,{4,2})), y_all);
    }}, 4, 0);

    // accumulated 2 microbatches
    t_acc.train_step({
        [&]() { return ops::cross_entropy_indices(acc.forward(Tensor::from_vector(x0,{2,2})), y0); },
        [&]() { return ops::cross_entropy_indices(acc.forward(Tensor::from_vector(x1,{2,2})), y1); }
    }, 4, 0);

    for (std::size_t i=0;i<p_full.size();++i) {
        for (std::size_t j=0;j<p_full[i].tensor.numel();++j) {
            CHECK_NEAR(p_full[i].tensor.data()[j], p_acc[i].tensor.data()[j], 1e-3f);
        }
    }
}

OSMIUM_TEST(trainer_cosine_scheduler_changes_lr) {
    CosineLRScheduler sched(0.1f, 2, 10, 0.01f);
    float lr0 = sched.lr_at(0);
    float lr1 = sched.lr_at(1);
    float lr5 = sched.lr_at(5);
    float lr9 = sched.lr_at(9);
    CHECK(lr0 > 0.0f);
    CHECK(lr1 >= lr0); // warmup
    CHECK(lr5 < 0.1f);
    CHECK(lr9 <= 0.1f);
    CHECK(lr9 >= 0.009f);
}

OSMIUM_TEST(trainer_autosave_checkpoint) {
    const std::string path = "/tmp/osmium_trainer_ckpt.bin";
    std::remove(path.c_str());
    TinyMLP model(2, 4, 2, 55);
    auto params = model.parameters();
    SGDOptimizer opt(params, 0.1f);
    TrainConfig cfg; cfg.log_every = 0; cfg.ckpt_every = 2; cfg.ckpt_path = path; cfg.grad_accum_steps = 1;
    Trainer trainer(params, opt, cfg);
    TrainingResumeState initial_resume;
    initial_resume.dataset_identity = "unit-test-data";
    initial_resume.data_ordering = "fixed-order";
    initial_resume.training_config = "tiny-test-config";
    initial_resume.epoch = 3;
    initial_resume.data_cursor = 12;
    trainer.set_resume_state(initial_resume);
    std::vector<float> x = {0,0,1,1,0,1,1,0}; std::vector<int> y = {0,0,1,1};
    for (std::size_t step=0; step<5; ++step) {
        trainer.train_step({[&]() { return ops::cross_entropy_indices(model.forward(Tensor::from_vector(x,{4,2})), y); }}, 4, step);
    }
    TinyMLP model2(2,4,2,99);
    auto p2 = model2.parameters();
    SGDOptimizer opt2(p2,0.9f);
    TrainingResumeState restored;
    CheckpointMeta meta;
    CHECK(load_training_checkpoint_v3(path,p2,opt2,nullptr,restored,&meta));
    CHECK(meta.version==3 && meta.step==4); // last autosave was after four completed updates
    CHECK(trainer.next_step_index()==5);
    CHECK(restored.global_step==4);
    CHECK(restored.dataset_identity=="unit-test-data");
    CHECK(restored.training_config=="tiny-test-config");
    CHECK(restored.epoch==3 && restored.data_cursor==12);
    std::remove(path.c_str());
}


OSMIUM_TEST(trainer_resume_checks_dataset_before_mutating_model) {
    const std::string path="/tmp/osmium_trainer_requirements.ckpt";
    TinyMLP source(2,4,2,501); auto sp=source.parameters();
    SGDOptimizer so(sp,0.03f);
    TrainConfig cfg; cfg.log_every=0;
    Trainer source_trainer(sp,so,cfg);
    TrainingResumeState source_state;
    source_state.dataset_identity="corpus:training-set-A";
    source_state.data_ordering="shuffle-seed-17";
    source_state.training_config="steps=8,batch=4";
    source_trainer.set_resume_state(source_state);
    CHECK(source_trainer.save_training_state(path,0.25f));

    TinyMLP target(2,4,2,502); auto tp=target.parameters();
    SGDOptimizer to(tp,0.9f);
    Trainer target_trainer(tp,to,cfg);
    const float before=tp[0].tensor.data()[0];
    TrainingResumeRequirements wrong{"corpus:other","shuffle-seed-17","steps=8,batch=4"};
    CHECK(!target_trainer.load_training_state(path,wrong));
    CHECK_NEAR(tp[0].tensor.data()[0],before,0.0f);
    TrainingResumeRequirements expected{"corpus:training-set-A","shuffle-seed-17","steps=8,batch=4"};
    CHECK(target_trainer.load_training_state(path,expected));
    CHECK(target_trainer.resume_state().dataset_identity==expected.dataset_identity);
    CHECK(target_trainer.resume_state().global_step==0);
    std::remove(path.c_str());
}

OSMIUM_TEST(trainer_split_resume_matches_uninterrupted_with_requirements) {
    const std::string path="/tmp/osmium_trainer_split_resume.ckpt";
    const std::vector<float> x={0,0,1,1,0,1,1,0};
    const std::vector<int> y={0,0,1,1};
    TrainConfig cfg; cfg.log_every=0; cfg.clip_grad=false;
    auto run_step=[&](Trainer& trainer, TinyMLP& model, std::size_t step) {
        trainer.train_step({[&]() {
            return ops::cross_entropy_indices(model.forward(Tensor::from_vector(x,{4,2})),y);
        }},4,step);
    };

    TinyMLP uninterrupted(2,6,2,881); auto pu=uninterrupted.parameters();
    AdamWOptimizer ou(pu,0.02f,0.85f,0.97f,1e-7f,0.001f);
    CosineLRScheduler su(0.02f,1,8,0.002f);
    Trainer tu(pu,ou,cfg); tu.set_lr_scheduler(&su);
    TrainingResumeState ru; ru.dataset_identity="toy:resume-test"; ru.data_ordering="fixed-v1"; ru.training_config="adamw-cosine-8";
    tu.set_resume_state(ru);
    for(std::size_t i=0;i<8;++i) run_step(tu,uninterrupted,i);

    TinyMLP first(2,6,2,881); auto p1=first.parameters();
    AdamWOptimizer o1(p1,0.02f,0.85f,0.97f,1e-7f,0.001f);
    CosineLRScheduler s1(0.02f,1,8,0.002f);
    Trainer t1(p1,o1,cfg); t1.set_lr_scheduler(&s1); t1.set_resume_state(ru);
    for(std::size_t i=0;i<4;++i) run_step(t1,first,i);
    CHECK(t1.next_step_index()==4);
    CHECK(t1.save_training_state(path,0.0f));

    TinyMLP resumed(2,6,2,999); auto pr=resumed.parameters();
    AdamWOptimizer orr(pr,0.9f); // must be replaced by checkpoint optimizer config/state
    CosineLRScheduler sr(0.5f,0,2,0.0f); // must restore built-in scheduler config
    Trainer tr(pr,orr,cfg); tr.set_lr_scheduler(&sr);
    TrainingResumeRequirements req{"toy:resume-test","fixed-v1","adamw-cosine-8"};
    CHECK(tr.load_training_state(path,req));
    CHECK(tr.next_step_index()==4);
    for(std::size_t i=tr.next_step_index();i<8;++i) run_step(tr,resumed,i);
    float max_diff=0.0f;
    for(std::size_t p=0;p<pu.size();++p)
        for(std::size_t i=0;i<pu[p].tensor.numel();++i)
            max_diff=std::max(max_diff,std::fabs(pu[p].tensor.data()[i]-pr[p].tensor.data()[i]));
    CHECK(max_diff<1e-7f);
    CHECK(tr.next_step_index()==8);
    std::remove(path.c_str());
}

OSMIUM_TEST(trainer_auto_microbatch_split_matches_fullbatch) {
    TinyMLP model_full(2, 8, 1, 77);
    TinyMLP model_mb(2, 8, 1, 77);
    auto p_full = model_full.parameters();
    auto p_mb = model_mb.parameters();
    SGDOptimizer opt_full(p_full, 0.01f);
    SGDOptimizer opt_mb(p_mb, 0.01f);
    TrainConfig cfg; cfg.log_every = 0; cfg.grad_accum_steps = 2; cfg.clip_grad = false; cfg.check_finite = true;
    Trainer trainer_full(p_full, opt_full, cfg);
    Trainer trainer_mb(p_mb, opt_mb, cfg);

    Tensor x = Tensor::zeros({4,2}); Tensor y = Tensor::zeros({4,1});
    x.data()[0]=0;x.data()[1]=0; y.data()[0]=0;
    x.data()[2]=0;x.data()[3]=1; y.data()[1]=1;
    x.data()[4]=1;x.data()[5]=0; y.data()[2]=1;
    x.data()[6]=1;x.data()[7]=1; y.data()[3]=0;

    auto loss_fn = [](const Tensor& pred, const Tensor& target) -> Tensor {
        Tensor diff = ops::sub(pred, target);
        return ops::mean(ops::mul(diff, diff));
    };
    for (int step=0; step<20; ++step) {
        trainer_full.train_step({[&]() { return loss_fn(model_full.forward(x), y); }}, 4, (std::size_t)step);
        auto mbs = make_microbatches(x, y, 2,
            [&](const Tensor& in){ return model_mb.forward(in); },
            loss_fn);
        CHECK(mbs.size() == 2);
        trainer_mb.train_step(mbs, 4, (std::size_t)step);
    }
    float max_diff = 0.0f;
    for (size_t i=0;i<p_full.size();++i)
        for (size_t j=0;j<p_full[i].tensor.numel();++j)
            max_diff = std::max(max_diff, std::abs(p_full[i].tensor.data()[j] - p_mb[i].tensor.data()[j]));
    std::cout << "  auto-split microbatch max param diff vs fullbatch=" << max_diff << "\n";
    CHECK(max_diff < 1e-3f);
}

int main(){ return osmium_test::run_all("test_trainer"); }

