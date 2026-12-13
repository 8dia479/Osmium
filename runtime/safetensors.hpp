#pragma once
#include "../training/optimizer.hpp"
#include <string>
#include <vector>

namespace osmium {

// Minimal safetensors writer/reader (Phase 6 groundwork).
// Supports: F32 tensors, contiguous, little-endian.
// This is intentionally small and dependency-free.

bool save_safetensors(const std::string& path, const std::vector<ParamRef>& params);
bool load_safetensors(const std::string& path, std::vector<ParamRef>& params);
// Loads using mmap (read-only file mapping) then copies into tensor storage.
bool load_safetensors_mmap(const std::string& path, std::vector<ParamRef>& params);

} // namespace osmium
