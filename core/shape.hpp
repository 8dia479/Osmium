#pragma once
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace osmium {

using Shape = std::vector<std::size_t>;

inline std::size_t checked_add_size(std::size_t a, std::size_t b, const char* what) {
    if (a > static_cast<std::size_t>(-1) - b) {
        throw std::overflow_error(std::string(what) + ": size overflow");
    }
    return a + b;
}

inline std::size_t checked_mul_size(std::size_t a, std::size_t b, const char* what) {
    if (b != 0 && a > static_cast<std::size_t>(-1) / b) {
        throw std::overflow_error(std::string(what) + ": size overflow");
    }
    return a * b;
}

inline std::size_t numel(const Shape& s) {
    if (s.empty()) return 1; // scalar
    // A zero extent makes the tensor empty, independent of other extents.
    for (auto d : s) if (d == 0) return 0;
    std::size_t n = 1;
    for (auto d : s) n = checked_mul_size(n, d, "numel");
    return n;
}

inline std::string shape_to_string(const Shape& s) {
    std::string out = "[";
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (i) out += ", ";
        out += std::to_string(s[i]);
    }
    out += "]";
    return out;
}

inline Shape make_strides_contiguous(const Shape& shape) {
    Shape strides(shape.size(), 0);
    // Strides are unobservable for an empty tensor; zero avoids overflow for
    // otherwise-large extents surrounding a zero dimension.
    for (auto d : shape) if (d == 0) return strides;
    std::size_t stride = 1;
    for (std::size_t i = shape.size(); i > 0; --i) {
        strides[i - 1] = stride;
        stride = checked_mul_size(stride, shape[i - 1], "make_strides_contiguous");
    }
    return strides;
}

inline bool same_shape(const Shape& a, const Shape& b) {
    return a == b;
}

} // namespace osmium
