#include "cpu_backend.hpp"

namespace osmium {

BackendCapabilities CPUBackend::capabilities() const {
    BackendCapabilities c;
    c.f32 = true;
    c.f16 = false; // not implemented in Phase 1
    c.bf16 = false;
    c.int8 = false; // not implemented in Phase 1
    c.vulkan_compute = false;
    c.cuda = false;
    c.unified_memory = true;
    c.name = "cpu";
    c.notes = "Reference CPU backend (f32). Phase 1 baseline.";
    return c;
}

void register_cpu_backend() {
    BackendRegistry::instance().register_backend(std::make_shared<CPUBackend>());
}

} // namespace osmium
