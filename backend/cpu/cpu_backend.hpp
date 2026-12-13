#pragma once
#include "../../core/backend.hpp"

namespace osmium {

class CPUBackend : public Backend {
public:
    DeviceType device_type() const override { return DeviceType::CPU; }
    std::string name() const override { return "cpu"; }
    BackendCapabilities capabilities() const override;
    bool available() const override { return true; }
};

void register_cpu_backend();

} // namespace osmium
