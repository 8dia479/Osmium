#include "allocator.hpp"

namespace osmium {

MemoryManager& MemoryManager::instance() {
    static MemoryManager* mm = new MemoryManager();
    return *mm;
}

void MemoryManager::record_alloc(std::size_t bytes) {
    if (bytes == 0) return;
    std::lock_guard<std::mutex> lock(mu_);
    stats_.bytes_allocated += bytes;
    stats_.live_bytes += bytes;
    ++stats_.live_allocations;
    if (stats_.live_bytes > stats_.peak_bytes) stats_.peak_bytes = stats_.live_bytes;
}

void MemoryManager::record_free(std::size_t bytes) {
    if (bytes == 0) return;
    std::lock_guard<std::mutex> lock(mu_);
    stats_.bytes_freed += bytes;
    // Keep the tracker safe even if reset_stats() happened while storage was live.
    stats_.live_bytes = bytes <= stats_.live_bytes ? stats_.live_bytes - bytes : 0;
    if (stats_.live_allocations > 0) --stats_.live_allocations;
}

MemoryStats MemoryManager::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    return stats_;
}

void MemoryManager::reset_stats() {
    std::lock_guard<std::mutex> lock(mu_);
    const std::size_t live_bytes = stats_.live_bytes;
    const std::size_t live_allocations = stats_.live_allocations;
    stats_ = MemoryStats{};
    stats_.live_bytes = live_bytes;
    stats_.live_allocations = live_allocations;
    stats_.peak_bytes = live_bytes;
}

} // namespace osmium
