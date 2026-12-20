#pragma once
#include "../training/optimizer.hpp"
#include "../core/low_precision.hpp"
#include <string>
#include <vector>

namespace osmium {

// Minimal safetensors writer/reader (Phase 6 groundwork).
// F32 Tensor load/save plus explicit F16/BF16 save and F16/BF16-to-F32 load.
// Tensor storage/compute stays F32; these low-precision paths are file conversion only.
bool save_safetensors(const std::string& path, const std::vector<ParamRef>& params);
bool save_safetensors_low_precision(const std::string& path,
                                    const std::vector<ParamRef>& params,
                                    LowPrecisionFormat format);
bool load_safetensors(const std::string& path, std::vector<ParamRef>& params);
// Loads using mmap (read-only file mapping) then copies into tensor storage.
bool load_safetensors_mmap(const std::string& path, std::vector<ParamRef>& params);

} // namespace osmium
