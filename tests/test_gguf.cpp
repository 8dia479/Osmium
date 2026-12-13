#include "test_common.hpp"
#include "../core/tensor.hpp"
#include "../runtime/gguf.hpp"
#include "../architecture/model.hpp"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

using namespace osmium;

static void write_u32(std::ofstream& o, uint32_t v){ o.write((char*)&v,4); }
static void write_u64(std::ofstream& o, uint64_t v){ o.write((char*)&v,8); }
static void write_str(std::ofstream& o, const std::string& s){ uint64_t n=s.size(); write_u64(o,n); o.write(s.data(), (std::streamsize)n); }

OSMIUM_TEST(gguf_roundtrip_f32) {
    Tensor a = Tensor::randn({4,3}, 0.0f, 1.0f, 42);
    Tensor b = Tensor::randn({3}, 0.0f, 1.0f, 43);
    std::vector<ParamRef> params = {{"w", a}, {"b", b}};

    std::unordered_map<std::string, GgufMetadataValue> meta;
    GgufMetadataValue v; v.kind = GgufMetadataValue::Kind::Str; v.s = "osmium-test"; meta["general.name"] = v;
    GgufMetadataValue v2; v2.kind = GgufMetadataValue::Kind::U32; v2.u32 = 7; meta["osmium.version"] = v2;

    const std::string path = "/tmp/osmium_test.gguf";
    std::remove(path.c_str());
    CHECK(save_gguf(path, params, meta));

    GgufFile gf;
    std::string err;
    CHECK(load_gguf(path, gf, &err));
    CHECK(gf.version == 3);
    CHECK(gf.tensors.size() == 2);
    CHECK(gf.metadata.count("general.name") == 1);
    CHECK(gf.metadata["general.name"].s == "osmium-test");

    // load into fresh params
    Tensor a2 = Tensor::zeros({4,3});
    Tensor b2 = Tensor::zeros({3});
    std::vector<ParamRef> dst = {{"w", a2}, {"b", b2}};
    err.clear();
    CHECK(load_gguf_into_params(path, dst, &err));
    for (size_t i=0;i<a.numel();++i) CHECK_NEAR(a2.data()[i], a.data()[i], 1e-6f);
    for (size_t i=0;i<b.numel();++i) CHECK_NEAR(b2.data()[i], b.data()[i], 1e-6f);

    std::remove(path.c_str());
}

OSMIUM_TEST(gguf_rejects_bad_magic) {
    const std::string path = "/tmp/osmium_bad_magic.gguf";
    {
        std::ofstream o(path, std::ios::binary);
        write_u32(o, 0x12345678u);
        write_u32(o, 3); write_u64(o,0); write_u64(o,0);
    }
    GgufFile gf; std::string err;
    CHECK(!load_gguf(path, gf, &err));
    CHECK(err.find("magic") != std::string::npos);
    std::remove(path.c_str());
}

OSMIUM_TEST(gguf_rejects_unsupported_version) {
    const std::string path = "/tmp/osmium_bad_ver.gguf";
    {
        std::ofstream o(path, std::ios::binary);
        write_u32(o, 0x46554747u); // GGUF
        write_u32(o, 99); // bad version
        write_u64(o,0); write_u64(o,0);
    }
    GgufFile gf; std::string err;
    CHECK(!load_gguf(path, gf, &err));
    CHECK(err.find("version") != std::string::npos);
    std::remove(path.c_str());
}

OSMIUM_TEST(gguf_rejects_unsupported_tensor_type) {
    // Build a minimal GGUF with a tensor declared as type Q4_0 (2) which we don't support.
    const std::string path = "/tmp/osmium_bad_type.gguf";
    {
        std::ofstream o(path, std::ios::binary);
        write_u32(o, 0x46554747u); // magic
        write_u32(o, 3); // version
        write_u64(o, 1); // tensor_count
        write_u64(o, 1); // kv_count
        // metadata: general.alignment = 32
        write_str(o, "general.alignment");
        write_u32(o, 4); // UINT32
        write_u32(o, 32);
        // tensor info
        write_str(o, "t");
        write_u32(o, 1); // ndims
        write_u64(o, 4); // dim
        write_u32(o, 2); // type Q4_0 (unsupported)
        write_u64(o, 0); // offset
        // pad to alignment 32
        std::streampos pos = o.tellp();
        while (((uint64_t)pos % 32) != 0) { char z=0; o.write(&z,1); pos=o.tellp(); }
        // some fake data
        std::vector<uint8_t> fake(16, 0);
        o.write((char*)fake.data(), fake.size());
    }
    GgufFile gf; std::string err;
    CHECK(!load_gguf(path, gf, &err));
    CHECK(err.find("unsupported") != std::string::npos);
    std::remove(path.c_str());
}

OSMIUM_TEST(gguf_rejects_truncated_data) {
    // Valid header/tensor info but data truncated.
    const std::string path = "/tmp/osmium_trunc.gguf";
    {
        std::ofstream o(path, std::ios::binary);
        write_u32(o, 0x46554747u);
        write_u32(o, 3);
        write_u64(o, 1); // tensor_count
        write_u64(o, 1); // kv_count
        write_str(o, "general.alignment");
        write_u32(o, 4); write_u32(o, 32);
        write_str(o, "t");
        write_u32(o, 1); // ndims
        write_u64(o, 16); // 16 f32 values = 64 bytes
        write_u32(o, 0); // F32
        write_u64(o, 0); // offset
        std::streampos pos = o.tellp();
        while (((uint64_t)pos % 32) != 0) { char z=0; o.write(&z,1); pos=o.tellp(); }
        // write only 8 bytes instead of 64
        std::vector<uint8_t> fake(8, 0);
        o.write((char*)fake.data(), fake.size());
    }
    GgufFile gf; std::string err;
    CHECK(!load_gguf(path, gf, &err));
    CHECK(err.find("out of bounds") != std::string::npos || err.find("cannot read") != std::string::npos);
    std::remove(path.c_str());
}

OSMIUM_TEST(gguf_rejects_shape_mismatch_on_load_into_params) {
    Tensor a = Tensor::randn({4,3}, 0.0f, 1.0f, 1);
    std::vector<ParamRef> params = {{"w", a}};
    const std::string path = "/tmp/osmium_shape.gguf";
    std::remove(path.c_str());
    CHECK(save_gguf(path, params, {}));

    Tensor wrong = Tensor::zeros({3,4});
    std::vector<ParamRef> dst = {{"w", wrong}};
    std::string err;
    CHECK(!load_gguf_into_params(path, dst, &err));
    std::remove(path.c_str());
}

int main() {
    return osmium_test::run_all("test_gguf");
}
