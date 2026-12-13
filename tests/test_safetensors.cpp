#include "test_common.hpp"
#include "../architecture/model.hpp"
#include "../runtime/safetensors.hpp"
#include <cstdio>
#include <fstream>
#include <iostream>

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


OSMIUM_TEST(safetensors_multi_tensor_and_offsets) {
    // Multiple tensors, explicit offset/shape checks by roundtrip
    Tensor a = Tensor::randn({2,3}, 0.0f, 1.0f, 1);
    Tensor b = Tensor::randn({5}, 0.0f, 1.0f, 2);
    Tensor c = Tensor::randn({1,2,2}, 0.0f, 1.0f, 3);
    std::vector<ParamRef> params = {{"a",a},{"b",b},{"c",c}};
    const std::string path = "/tmp/osmium_multi.safetensors";
    std::remove(path.c_str());
    CHECK(save_safetensors(path, params));

    Tensor a2=Tensor::zeros({2,3}); Tensor b2=Tensor::zeros({5}); Tensor c2=Tensor::zeros({1,2,2});
    std::vector<ParamRef> dst = {{"a",a2},{"b",b2},{"c",c2}};
    CHECK(load_safetensors(path, dst));
    for(size_t i=0;i<a.numel();++i) CHECK_NEAR(a2.data()[i], a.data()[i], 1e-6f);
    for(size_t i=0;i<b.numel();++i) CHECK_NEAR(b2.data()[i], b.data()[i], 1e-6f);
    for(size_t i=0;i<c.numel();++i) CHECK_NEAR(c2.data()[i], c.data()[i], 1e-6f);

    // mmap load too
    Tensor a3=Tensor::zeros({2,3}); Tensor b3=Tensor::zeros({5}); Tensor c3=Tensor::zeros({1,2,2});
    std::vector<ParamRef> dst3 = {{"a",a3},{"b",b3},{"c",c3}};
    CHECK(load_safetensors_mmap(path, dst3));
    for(size_t i=0;i<a.numel();++i) CHECK_NEAR(a3.data()[i], a.data()[i], 1e-6f);
    std::remove(path.c_str());
}

OSMIUM_TEST(safetensors_rejects_truncated_header) {
    const std::string path = "/tmp/osmium_trunc_hdr.safetensors";
    {
        std::ofstream f(path, std::ios::binary);
        uint64_t hdr = 999999;
        f.write((char*)&hdr, sizeof(hdr));
        f.write("{}", 2);
    }
    Tensor a = Tensor::zeros({1});
    std::vector<ParamRef> dst = {{"a", a}};
    CHECK(!load_safetensors(path, dst));
    CHECK(!load_safetensors_mmap(path, dst));
    std::remove(path.c_str());
}

OSMIUM_TEST(safetensors_rejects_bad_offsets_out_of_bounds) {
    // Hand-craft a header with out-of-bounds offsets.
    const std::string path = "/tmp/osmium_bad_off.safetensors";
    {
        std::string header = "{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,800]}}";
        while (header.size() % 8 != 0) header.push_back(' ');
        std::ofstream f(path, std::ios::binary);
        uint64_t hdr = header.size();
        f.write((char*)&hdr, sizeof(hdr));
        f.write(header.data(), (std::streamsize)header.size());
        float data[2] = {1.0f, 2.0f};
        f.write((char*)data, sizeof(data)); // only 8 bytes, but header claims 800
    }
    Tensor a = Tensor::zeros({2});
    std::vector<ParamRef> dst = {{"a", a}};
    bool threw_or_failed = false;
    try {
        threw_or_failed = !load_safetensors(path, dst);
    } catch (const std::exception&) {
        threw_or_failed = true;
    }
    CHECK(threw_or_failed);
    // mmap variant
    Tensor a2 = Tensor::zeros({2});
    std::vector<ParamRef> dst2 = {{"a", a2}};
    bool threw_or_failed2 = false;
    try {
        threw_or_failed2 = !load_safetensors_mmap(path, dst2);
    } catch (const std::exception&) {
        threw_or_failed2 = true;
    }
    CHECK(threw_or_failed2);
    std::remove(path.c_str());
}

OSMIUM_TEST(safetensors_rejects_unsupported_dtype) {
    const std::string path = "/tmp/osmium_bad_dtype.safetensors";
    {
        std::string header = "{\"a\":{\"dtype\":\"F16\",\"shape\":[2],\"data_offsets\":[0,4]}}";
        while (header.size() % 8 != 0) header.push_back(' ');
        std::ofstream f(path, std::ios::binary);
        uint64_t hdr = header.size();
        f.write((char*)&hdr, sizeof(hdr));
        f.write(header.data(), (std::streamsize)header.size());
        uint16_t data[2] = {0,0};
        f.write((char*)data, sizeof(data));
    }
    Tensor a = Tensor::zeros({2});
    std::vector<ParamRef> dst = {{"a", a}};
    bool rejected = false;
    try { rejected = !load_safetensors(path, dst); }
    catch (const std::exception& e) { rejected = true; std::cout << "  expected reject: " << e.what() << "\n"; }
    CHECK(rejected);
    std::remove(path.c_str());
}

OSMIUM_TEST(safetensors_name_not_found_leaves_tensor_unchanged) {
    Tensor a = Tensor::randn({2,2}, 0.0f, 1.0f, 1);
    std::vector<ParamRef> params = {{"a", a}};
    const std::string path = "/tmp/osmium_name.safetensors";
    std::remove(path.c_str());
    CHECK(save_safetensors(path, params));
    Tensor b = Tensor::full({2,2}, 7.0f);
    std::vector<ParamRef> dst = {{"missing_name", b}};
    CHECK(load_safetensors(path, dst)); // loader skips missing names
    for (size_t i=0;i<b.numel();++i) CHECK_NEAR(b.data()[i], 7.0f, 1e-6f);
    std::remove(path.c_str());
}

int main() { return osmium_test::run_all("test_safetensors"); }

