#include "test_common.hpp"
#include "../architecture/model.hpp"
#include "../runtime/layer_stream.hpp"
#include "../memory/allocator.hpp"
#include <cstdio>
#include <iostream>

using namespace osmium;

OSMIUM_TEST(layer_stream_matches_normal_forward) {
    GLRConfig cfg; cfg.vocab_size=16; cfg.dim=16; cfg.hidden_dim=32; cfg.num_layers=2; cfg.seq_len=4;
    OsmiumTinyGLRModel model(cfg);
    std::vector<int> tokens = {1,2,3,4};
    Tensor normal = model.forward_tokens(tokens);

    // save blobs
    std::vector<ParamRef> p0 = {{"embed", model.embed}, {"final_norm", model.final_norm}, {"lm_head", model.lm_head}};
    CHECK(save_layer_blob("/tmp/osmium_embed.ckpt", p0));
    std::vector<std::string> block_paths;
    for (size_t i=0;i<model.blocks.size();++i) {
        auto bp = model.blocks[i]->parameters();
        std::string path = "/tmp/osmium_block_" + std::to_string(i) + ".ckpt";
        CHECK(save_layer_blob(path, bp));
        block_paths.push_back(path);
    }

    Tensor streamed = stream_glr_forward(cfg, tokens, "/tmp/osmium_embed.ckpt", block_paths, "");
    CHECK(streamed.shape() == normal.shape());
    for (size_t i=0;i<normal.numel();++i) {
        CHECK_NEAR(streamed.data()[i], normal.data()[i], 1e-4f);
    }

    std::remove("/tmp/osmium_embed.ckpt");
    for (auto& p : block_paths) std::remove(p.c_str());
}

int main(){ return osmium_test::run_all("test_layer_stream"); }
