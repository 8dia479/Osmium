#include "allocator.hpp"

namespace osmium {

MemoryManager& MemoryManager::instance() {
    static MemoryManager* mm = new MemoryManager();
    return *mm;
}

void MemoryManager::record_alloc(std::size_t bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    stats_.bytes_allocated += bytes;
    stats_.live_allocations += 1;
    std::size_t live = stats_.bytes_allocated - stats_.bytes_freed;
    if (live > stats_.peak_bytes) stats_.peak_bytes = live;
}

void MemoryManager::record_free(std::size_t bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    stats_.bytes_freed += bytes;
    if (stats_.live_allocations > 0) stats_.live_allocations -= 1;
}

MemoryStats MemoryManager::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    return stats_;
}

void MemoryManager::reset_stats() {
    std::lock_guard<std::mutex> lock(mu_);
    stats_ = MemoryStats{};
}

} // namespace osmium
