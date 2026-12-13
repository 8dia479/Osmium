#pragma once
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace osmium {

using Shape = std::vector<std::size_t>;

inline std::size_t numel(const Shape& s) {
    if (s.empty()) return 1; // scalar
    std::size_t n = 1;
    for (auto d : s) n *= d;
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
    std::size_t stride = 1;
    for (std::size_t i = shape.size(); i > 0; --i) {
        strides[i - 1] = stride;
        stride *= shape[i - 1];
    }
    return strides;
}

inline bool same_shape(const Shape& a, const Shape& b) {
    return a == b;
}

} // namespace osmium
