#include "vulkan_backend.hpp"

namespace osmium {

BackendCapabilities VulkanBackend::capabilities() const {
    BackendCapabilities c;
    c.f32 = true;          // target
    c.f16 = true;          // target (device dependent)
    c.bf16 = false;
    c.int8 = false;        // target later
    c.vulkan_compute = true;
    c.cuda = false;
    c.unified_memory = false; // depends on device; mobile may be unified
    c.name = "vulkan";
    c.notes = "Skeleton only. NOT IMPLEMENTED in this environment (no Vulkan SDK/driver).";
    return c;
}

bool VulkanBackend::available() const {
    // Phase 1: no Vulkan runtime initialization in this build.
    return false;
}

void register_vulkan_backend() {
    BackendRegistry::instance().register_backend(std::make_shared<VulkanBackend>());
}

} // namespace osmium
