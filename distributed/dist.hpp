#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace osmium {
namespace dist {

// Minimal 2-process synchronous data-parallel helper over TCP localhost.
// Protocol (per allreduce call, both ranks must call in same order):
//   - each side sends its float buffer length (uint32) + bytes
//   - each side receives peer buffer
//   - both compute elementwise mean in-place
// This is intentionally small and auditable; not a production collective library.

struct DistConfig {
    std::string host = "127.0.0.1";
    int port = 29500;
    int rank = 0;      // 0 or 1
    int world_size = 2; // only 2 supported in this prototype
};

class DistContext {
public:
    DistContext() = default;
    ~DistContext();

    DistContext(const DistContext&) = delete;
    DistContext& operator=(const DistContext&) = delete;

    // Rank 0 listens and accepts one connection. Rank 1 connects with retries.
    bool init(const DistConfig& cfg);
    void close();

    bool is_initialized() const { return sock_ >= 0; }
    int rank() const { return cfg_.rank; }
    int world_size() const { return cfg_.world_size; }

    // Allreduce mean for float buffer. Both ranks must call with same count.
    bool allreduce_mean(std::vector<float>& data);

    // Barrier: exchange a small token.
    bool barrier();

    // Broadcast bytes from root to other rank.
    bool broadcast(std::vector<uint8_t>& data, int root);

    const std::string& last_error() const { return last_error_; }

private:
    bool send_all(const void* buf, std::size_t n);
    bool recv_all(void* buf, std::size_t n);

    DistConfig cfg_;
    int listen_sock_ = -1;
    int sock_ = -1;
    std::string last_error_;
};

} // namespace dist
} // namespace osmium
