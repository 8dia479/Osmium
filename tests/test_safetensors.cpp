#include "test_common.hpp"
#include "../architecture/model.hpp"
#include "../runtime/safetensors.hpp"
#include <cstdio>

using namespace osmium;

OSMIUM_TEST(safetensors_roundtrip) {
    TinyMLP model(2, 8, 2, 1234);
    auto params = model.parameters();
    const std::string path = "/tmp/osmium_test.safetensors";
    CHECK(save_safetensors(path, params));

    TinyMLP model2(2, 8, 2, 9999);
    auto params2 = model2.parameters();
    CHECK(load_safetensors(path, params2));

    for (std::size_t i=0;i<params.size();++i) {
        CHECK(params[i].name == params2[i].name);
        for (std::size_t j=0;j<params[i].tensor.numel();++j) {
            CHECK_NEAR(params[i].tensor.data()[j], params2[i].tensor.data()[j], 1e-6f);
        }
    }

    TinyMLP model3(2, 8, 2, 7777);
    auto params3 = model3.parameters();
    CHECK(load_safetensors_mmap(path, params3));
    for (std::size_t i=0;i<params.size();++i) {
        for (std::size_t j=0;j<params[i].tensor.numel();++j) {
            CHECK_NEAR(params[i].tensor.data()[j], params3[i].tensor.data()[j], 1e-6f);
        }
    }
    std::remove(path.c_str());
}

int main() { return osmium_test::run_all("test_safetensors"); }
