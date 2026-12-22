#pragma once
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace osmium {

struct MemoryStats {
    std::size_t bytes_allocated = 0; // allocation event bytes since reset_stats()
    std::size_t bytes_freed = 0;     // free event bytes since reset_stats()
    std::size_t live_bytes = 0;      // current tracked storage; survives reset_stats()
    std::size_t peak_bytes = 0;      // peak live_bytes since reset, including reset baseline
    std::size_t live_allocations = 0;
};

// Simple tracking allocator (CPU Phase 1).
// Actual storage is owned by std::vector inside Tensor Storage; this tracks stats.
// reset_stats() clears event counters but preserves live storage as the new baseline.
class MemoryManager {
public:
    static MemoryManager& instance();

    void record_alloc(std::size_t bytes);
    void record_free(std::size_t bytes);
    MemoryStats stats() const;
    void reset_stats();

private:
    mutable std::mutex mu_;
    MemoryStats stats_;
};

} // namespace osmium
