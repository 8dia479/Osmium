#pragma once
#include "device.hpp"
#include "tensor.hpp"
#include <memory>
#include <string>
#include <vector>

namespace osmium {

struct BackendCapabilities {
    bool f32 = true;
    bool f16 = false;
    bool bf16 = false;
    bool int8 = false;
    bool vulkan_compute = false;
    bool cuda = false;
    bool unified_memory = true;
    std::string name;
    std::string notes;
};

class Backend {
public:
    virtual ~Backend() = default;
    virtual DeviceType device_type() const = 0;
    virtual std::string name() const = 0;
    virtual BackendCapabilities capabilities() const = 0;
    virtual bool available() const = 0;
};

class BackendRegistry {
public:
    static BackendRegistry& instance();

    void register_backend(std::shared_ptr<Backend> backend);
    std::shared_ptr<Backend> get(DeviceType type) const;
    std::vector<std::shared_ptr<Backend>> all() const;

private:
    std::vector<std::shared_ptr<Backend>> backends_;
};

} // namespace osmium
