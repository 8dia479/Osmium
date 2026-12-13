#include "backend.hpp"
#include <algorithm>

namespace osmium {

BackendRegistry& BackendRegistry::instance() {
    static BackendRegistry reg;
    return reg;
}

void BackendRegistry::register_backend(std::shared_ptr<Backend> backend) {
    // Replace if same type exists.
    for (auto& b : backends_) {
        if (b->device_type() == backend->device_type()) { b = backend; return; }
    }
    backends_.push_back(std::move(backend));
}

std::shared_ptr<Backend> BackendRegistry::get(DeviceType type) const {
    for (const auto& b : backends_) {
        if (b->device_type() == type) return b;
    }
    return nullptr;
}

std::vector<std::shared_ptr<Backend>> BackendRegistry::all() const { return backends_; }

} // namespace osmium
