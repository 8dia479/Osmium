#pragma once
#include "../../core/backend.hpp"

namespace osmium {

// Vulkan compute backend (Phase 1: interface/skeleton only).
// NOT IMPLEMENTED: requires Vulkan SDK/headers/driver and SPIR-V kernel pipeline.
// This file intentionally reports unavailable in this environment.
class VulkanBackend : public Backend {
public:
    DeviceType device_type() const override { return DeviceType::VULKAN; }
    std::string name() const override { return "vulkan"; }
    BackendCapabilities capabilities() const override;
    bool available() const override;
};

void register_vulkan_backend();

} // namespace osmium
