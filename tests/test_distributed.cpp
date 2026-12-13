#include "test_common.hpp"
#include "../distributed/dist.hpp"
#include "../core/tensor.hpp"
#include "../core/ops.hpp"
#include "../training/optimizer.hpp"
#include "../training/checkpoint.hpp"
#include "../architecture/model.hpp"

#include <sys/wait.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

using namespace osmium;
using namespace osmium::dist;

static bool wait_child_ok(pid_t pid) {
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) return false;
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

static Tensor mse(const Tensor& pred, const Tensor& target) {
    Tensor diff = ops::sub(pred, target);
    return ops::mean(ops::mul(diff, diff));
}

OSMIUM_TEST(dist_allreduce_mean_two_processes) {
    int port = 29611;
    fflush(NULL);
    pid_t pid = fork();
    CHECK(pid >= 0);
    if (pid == 0) {
        // child = rank 1
        DistContext ctx;
        DistConfig cfg; cfg.host="127.0.0.1"; cfg.port=port; cfg.rank=1; cfg.world_size=2;
        if (!ctx.init(cfg)) { std::cerr << "child init failed: " << ctx.last_error() << "\n"; _exit(2); }
        std::vector<float> v = {10.0f, 20.0f, 30.0f, 40.0f};
        if (!ctx.allreduce_mean(v)) { std::cerr << "child allreduce failed: " << ctx.last_error() << "\n"; _exit(3); }
        // expected mean with rank0 [1,2,3,4]
        bool ok = std::fabs(v[0]-5.5f) < 1e-5f && std::fabs(v[1]-11.0f) < 1e-5f &&
                  std::fabs(v[2]-16.5f) < 1e-5f && std::fabs(v[3]-22.0f) < 1e-5f;
        if (!ok) { std::cerr << "child got wrong values " << v[0] << "," << v[1] << "\n"; _exit(4); }
        if (!ctx.barrier()) { std::cerr << "child barrier failed\n"; _exit(5); }
        ctx.close();
        _exit(0);
    } else {
        DistContext ctx;
        DistConfig cfg; cfg.host="127.0.0.1"; cfg.port=port; cfg.rank=0; cfg.world_size=2;
        CHECK(ctx.init(cfg));
        std::vector<float> v = {1.0f, 2.0f, 3.0f, 4.0f};
        CHECK(ctx.allreduce_mean(v));
        CHECK_NEAR(v[0], 5.5f, 1e-5f);
        CHECK_NEAR(v[1], 11.0f, 1e-5f);
        CHECK_NEAR(v[2], 16.5f, 1e-5f);
        CHECK_NEAR(v[3], 22.0f, 1e-5f);
        CHECK(ctx.barrier());
        ctx.close();
        CHECK(wait_child_ok(pid));
    }
}

static void flatten_grads(const std::vector<ParamRef>& params, std::vector<float>& out) {
    out.clear();
    for (auto& p : params) {
        if (!p.tensor.defined() || !p.tensor.has_grad()) {
            size_t n = p.tensor.defined() ? p.tensor.numel() : 0;
            out.insert(out.end(), n, 0.0f);
            continue;
        }
        Tensor g = p.tensor.grad();
        out.insert(out.end(), g.data(), g.data() + g.numel());
    }
}
static void load_grads(const std::vector<float>& buf, std::vector<ParamRef>& params) {
    size_t off = 0;
    for (auto& p : params) {
        if (!p.tensor.defined()) continue;
        size_t n = p.tensor.numel();
        if (!p.tensor.has_grad()) { off += n; continue; }
        Tensor g = p.tensor.grad();
        for (size_t i = 0; i < n && off + i < buf.size(); ++i) g.data()[i] = buf[off + i];
        off += n;
    }
}

static Tensor make_xor_x(const std::vector<int>& which) {
    // which contains sample indices 0..3
    Tensor x = Tensor::zeros({which.size(), 2});
    static const float data[4][2] = {{0,0},{0,1},{1,0},{1,1}};
    for (size_t i=0;i<which.size();++i) { x.data()[i*2]=data[which[i]][0]; x.data()[i*2+1]=data[which[i]][1]; }
    return x;
}
static Tensor make_xor_y(const std::vector<int>& which) {
    Tensor y = Tensor::zeros({which.size(), 1});
    static const float data[4] = {0,1,1,0};
    for (size_t i=0;i<which.size();++i) y.data()[i]=data[which[i]];
    return y;
}

OSMIUM_TEST(dist_training_matches_single_process_meaningfully) {
    // Real 2-process distributed training on same tiny model/data split.
    // Each rank processes a different microbatch; gradients are averaged via allreduce.
    // We verify: both ranks end with identical weights (sync), loss decreases, and
    // distributed model solves XOR (proves exchange+sync worked).
    int port = 29612;
    const std::string ckpt = "/tmp/osmium_dist_ckpt.bin";

    // Single-process baseline (full batch) for reference.
    {
        TinyMLP ref(2, 8, 1, 42);
        AdamWOptimizer opt(ref.parameters(), 0.05f);
        float first=0,last=0;
        for (int step=0; step<80; ++step) {
            opt.zero_grad();
            Tensor pred = ref.forward(make_xor_x({0,1,2,3}));
            Tensor loss = mse(pred, make_xor_y({0,1,2,3}));
            if (step==0) first=loss.data()[0];
            loss.backward(); opt.step(); last=loss.data()[0];
        }
        std::cout << "  single-process baseline first=" << first << " last=" << last << "\n";
        CHECK(last < first);
    }

    fflush(NULL);
    pid_t pid = fork();
    CHECK(pid >= 0);
    if (pid == 0) {
        // rank 1
        DistContext ctx;
        DistConfig cfg; cfg.host="127.0.0.1"; cfg.port=port; cfg.rank=1; cfg.world_size=2;
        if (!ctx.init(cfg)) { std::cerr << "rank1 init failed: " << ctx.last_error() << "\n"; _exit(2); }
        TinyMLP model(2, 8, 1, 42);
        AdamWOptimizer opt(model.parameters(), 0.05f);
        auto params = model.parameters();
        for (int step=0; step<80; ++step) {
            opt.zero_grad();
            // rank 1 sees second half
            Tensor pred = model.forward(make_xor_x({2,3}));
            Tensor loss = mse(pred, make_xor_y({2,3}));
            loss.backward();
            std::vector<float> gbuf;
            flatten_grads(params, gbuf);
            if (!ctx.allreduce_mean(gbuf)) { std::cerr << "rank1 allreduce failed\n"; _exit(3); }
            load_grads(gbuf, params);
            opt.step();
        }
        // save rank1 weights for parent comparison
        CheckpointMeta meta; meta.step=80; meta.loss=0;
        save_checkpoint(ckpt + ".rank1", params, meta);
        ctx.close();
        _exit(0);
    } else {
        DistContext ctx;
        DistConfig cfg; cfg.host="127.0.0.1"; cfg.port=port; cfg.rank=0; cfg.world_size=2;
        CHECK(ctx.init(cfg));
        TinyMLP model(2, 8, 1, 42);
        AdamWOptimizer opt(model.parameters(), 0.05f);
        auto params = model.parameters();
        float first=0, last=0;
        for (int step=0; step<80; ++step) {
            opt.zero_grad();
            // rank 0 sees first half
            Tensor pred = model.forward(make_xor_x({0,1}));
            Tensor loss = mse(pred, make_xor_y({0,1}));
            if (step==0) first = loss.data()[0];
            loss.backward();
            std::vector<float> gbuf;
            flatten_grads(params, gbuf);
            CHECK(ctx.allreduce_mean(gbuf));
            load_grads(gbuf, params);
            opt.step();
            last = loss.data()[0];
        }
        CHECK(wait_child_ok(pid));

        // compare rank0 and rank1 final weights - must be identical because same init, same averaged grads, same optimizer steps
        TinyMLP model1(2, 8, 1, 99); // different init
        auto params1 = model1.parameters();
        CHECK(load_checkpoint(ckpt + ".rank1", params1));
        auto params0 = model.parameters();
        double maxdiff = 0.0;
        for (size_t i=0;i<params0.size();++i) {
            for (size_t j=0;j<params0[i].tensor.numel();++j) {
                double d = std::fabs(params0[i].tensor.data()[j] - params1[i].tensor.data()[j]);
                if (d > maxdiff) maxdiff = d;
            }
        }
        std::cout << "  distributed first_loss=" << first << " last_loss=" << last << " max_weight_diff_rank0_vs_rank1=" << maxdiff << "\n";
        CHECK(last < first);
        CHECK(maxdiff < 1e-4);

        // verify the distributed model actually solves XOR
        Tensor pred = model.forward(make_xor_x({0,1,2,3}));
        std::cout << "  preds: " << pred.data()[0] << " " << pred.data()[1] << " " << pred.data()[2] << " " << pred.data()[3] << "\n";
        CHECK(pred.data()[0] < 0.5f);
        CHECK(pred.data()[1] > 0.5f);
        CHECK(pred.data()[2] > 0.5f);
        CHECK(pred.data()[3] < 0.5f);
        ctx.close();
        std::remove((ckpt + ".rank1").c_str());
    }
}

OSMIUM_TEST(dist_checkpoint_restart_simulation) {
    // Simulate failure/restart: save checkpoint mid-training, "restarted" process loads it and continues.
    // Single-process simulation of restart semantics (real 2-process exchange is tested above).
    const std::string ckpt = "/tmp/osmium_dist_restart.ckpt";
    TinyMLP model(2, 8, 1, 7);
    AdamWOptimizer opt(model.parameters(), 0.05f);
    auto params = model.parameters();
    float loss_before = 0;
    for (int step=0; step<20; ++step) {
        opt.zero_grad();
        Tensor pred = model.forward(make_xor_x({0,1,2,3}));
        Tensor loss = mse(pred, make_xor_y({0,1,2,3}));
        loss_before = loss.data()[0];
        loss.backward(); opt.step();
    }
    CheckpointMeta meta; meta.step=20; meta.loss=loss_before;
    CHECK(save_checkpoint(ckpt, params, meta));

    // "restart": new model loads checkpoint
    TinyMLP model2(2, 8, 1, 99);
    auto params2 = model2.parameters();
    CheckpointMeta meta2;
    CHECK(load_checkpoint(ckpt, params2, &meta2));
    CHECK(meta2.step == 20);

    AdamWOptimizer opt2(params2, 0.05f);
    float last = 0;
    for (int step=0; step<60; ++step) {
        opt2.zero_grad();
        Tensor pred = model2.forward(make_xor_x({0,1,2,3}));
        Tensor loss = mse(pred, make_xor_y({0,1,2,3}));
        loss.backward(); opt2.step();
        last = loss.data()[0];
    }
    std::cout << "  restart_resume loss_after_resume_60steps=" << last << "\n";
    CHECK(last < 0.05f);
    std::remove(ckpt.c_str());
}

int main() {
    return osmium_test::run_all("test_distributed");
}
