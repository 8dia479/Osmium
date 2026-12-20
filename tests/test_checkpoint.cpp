#include "test_common.hpp"
#include "../core/tensor.hpp"
#include "../core/ops.hpp"
#include "../architecture/model.hpp"
#include "../training/optimizer.hpp"
#include "../training/checkpoint.hpp"
#include "../runtime/runtime.hpp"

#include <cstdio>
#include <cmath>
#include <fstream>
#include <vector>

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
