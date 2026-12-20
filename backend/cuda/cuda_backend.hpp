#pragma once
#include "../../core/backend.hpp"

namespace osmium {

// Capability registration exists only in builds that explicitly include the
// CUDA backend translation unit. available() queries the CUDA runtime.
class CUDABackend final : public Backend {
public:
    DeviceType device_type() const override { return DeviceType::CUDA; }
    std::string name() const override { return "cuda"; }
    BackendCapabilities capabilities() const override;
    bool available() const override;
};

void register_cuda_backend();

} // namespace osmium
