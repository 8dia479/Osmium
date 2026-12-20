#include "test_common.hpp"
#include "../core/obsidian.hpp"
#include "../core/ops.hpp"
#include <cmath>
#include <limits>

using namespace osmium;

OSMIUM_TEST(obsidian_adaptive_groups_roundtrip_and_storage) {
    std::vector<float> vals(257);
    for (std::size_t i=0;i<vals.size();++i) {
        // One high-dynamic-range group, one low-range group, and a final tail.
        float scale = i < 64 ? 1.0f : (i < 128 ? 0.025f : 0.2f);
        vals[i] = scale * std::sin(static_cast<float>(i) * 0.37f);
    }
    Tensor x = Tensor::from_vector(vals, {257});
    obsidian::Config cfg;
    cfg.group_size = 64;
    cfg.max_relative_rmse = 0.07f;
    auto packed = obsidian::compress(x, cfg);
    Tensor restored = obsidian::decompress(packed);

    CHECK(packed.groups.size() == 5);
    CHECK(packed.groups.back().element_count == 1);
    CHECK(packed.original_bytes == vals.size() * sizeof(float));
    CHECK(packed.compressed_bytes() < packed.original_bytes);
    CHECK(packed.average_bits_per_value() >= 2.0f);
    CHECK(packed.average_bits_per_value() <= 8.0f);
    CHECK(obsidian::mse(x, restored) < 0.01f);
    CHECK(obsidian::max_abs_error(x, restored) < 0.25f);
    CHECK(packed.groups[0].bits >= 2 && packed.groups[0].bits <= 8);
    CHECK(packed.groups[1].bits >= 2 && packed.groups[1].bits <= 8);
}

OSMIUM_TEST(obsidian_compact_format_roundtrip_and_corruption_rejection) {
    Tensor x=Tensor::randn({31,17},0.0f,0.4f,667);
    obsidian::Config cfg;cfg.group_size=64;cfg.max_relative_rmse=0.05f;
    auto packed=obsidian::compress(x,cfg);
    auto bytes=packed.serialize();
    CHECK(bytes.size()==packed.serialized_bytes());
    CHECK(bytes.size()<packed.compressed_bytes());
    auto loaded=obsidian::AdaptiveTensor::deserialize(bytes);
    CHECK(loaded.shape==packed.shape);
    CHECK(loaded.groups.size()==packed.groups.size());
    CHECK(loaded.packed==packed.packed);
    CHECK(obsidian::max_abs_error(obsidian::decompress(packed),obsidian::decompress(loaded))==0.0f);
    bytes[bytes.size()/2]^=0x04;
    bool threw=false;try{(void)obsidian::AdaptiveTensor::deserialize(bytes);}catch(const std::invalid_argument&){threw=true;}
    CHECK(threw);
}

OSMIUM_TEST(obsidian_low_error_uses_adaptive_widths) {
    Tensor x = Tensor::from_vector({0.0f,0.1f,-0.1f,0.2f,-0.2f,0.3f,-0.3f,0.4f,
                                    10.0f,-10.0f,9.0f,-9.0f,8.0f,-8.0f,7.0f,-7.0f}, {16});
    obsidian::Config cfg;
    cfg.group_size = 8;
    cfg.max_relative_rmse = 0.20f;
    auto packed = obsidian::compress(x, cfg);
    CHECK(packed.groups.size() == 2);
    CHECK(packed.groups[0].bits <= packed.groups[1].bits);
    CHECK(packed.groups[0].rmse <= 0.20f * 0.3f + 1e-5f || packed.groups[0].bits == 8);
}

OSMIUM_TEST(obsidian_packed_matvec_matches_dequantized_reference) {
    Tensor w = Tensor::randn({7, 13}, 0.0f, 0.5f, 1234);
    Tensor x = Tensor::randn({13}, 0.0f, 1.0f, 5678);
    obsidian::Config cfg;
    cfg.group_size = 11; // crosses row boundaries
    cfg.max_relative_rmse = 0.03f;
    auto q = obsidian::compress(w, cfg);
    Tensor y_packed = obsidian::matvec(q, x);
    Tensor y_ref = ops::matmul(obsidian::decompress(q), x.reshape({13,1})).reshape({7});
    CHECK(obsidian::max_abs_error(y_packed, y_ref) < 1e-5f);
}

OSMIUM_TEST(obsidian_rejects_invalid_input_and_corrupt_metadata) {
    obsidian::Config bad;
    bad.bit_widths = {4, 3};
    bool threw = false;
    try { (void)obsidian::compress(Tensor::ones({4}), bad); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);

    Tensor nonfinite = Tensor::from_vector({1.0f, std::numeric_limits<float>::infinity()}, {2});
    threw = false;
    try { (void)obsidian::compress(nonfinite); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);

    auto q = obsidian::compress(Tensor::ones({4}));
    q.packed.clear();
    threw = false;
    try { (void)obsidian::decompress(q); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

OSMIUM_TEST(shape_numel_detects_overflow) {
    bool threw = false;
    try { (void)numel({static_cast<std::size_t>(-1), 2}); }
    catch (const std::overflow_error&) { threw = true; }
    CHECK(threw);
    CHECK(numel({0, static_cast<std::size_t>(-1), static_cast<std::size_t>(-1)}) == 0);
    Tensor empty = Tensor::zeros({0, static_cast<std::size_t>(-1), static_cast<std::size_t>(-1)});
    CHECK(empty.numel() == 0);
    CHECK(empty.strides()[0] == 0 && empty.strides()[1] == 0 && empty.strides()[2] == 0);
}

int main() { return osmium_test::run_all("test_obsidian"); }
