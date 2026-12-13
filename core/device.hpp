#pragma once
#include <cstdint>
#include <string>

namespace osmium {

enum class DeviceType : uint8_t {
    CPU = 0,
    VULKAN = 1, // planned
    CUDA = 2,   // planned
    ROCM = 3,   // planned
};

struct Device {
    DeviceType type = DeviceType::CPU;
    int index = 0;

    static Device cpu(int idx = 0) { return Device{DeviceType::CPU, idx}; }

    bool is_cpu() const { return type == DeviceType::CPU; }

    std::string str() const {
        switch (type) {
            case DeviceType::CPU: return "cpu:" + std::to_string(index);
            case DeviceType::VULKAN: return "vulkan:" + std::to_string(index);
            case DeviceType::CUDA: return "cuda:" + std::to_string(index);
            case DeviceType::ROCM: return "rocm:" + std::to_string(index);
        }
        return "unknown";
    }

    bool operator==(const Device& o) const { return type == o.type && index == o.index; }
    bool operator!=(const Device& o) const { return !(*this == o); }
};

} // namespace osmium
