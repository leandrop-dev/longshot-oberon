// (longshot #2810) SIEVE (NSDI 2024) texture cache eviction rules: pure logic, no Vulkan.
//
// Pure LRU orders every texture solely by last_frame: a stream of one-hit-wonder cutscene or flyby textures pushes hot terrain
// and character textures out of VRAM. SIEVE keeps a single `visited` bit per texture:
//  - newly uploaded textures start with visited = 0;
//  - revisiting a texture on a later frame sets visited = 1 (branch avoids RFO dirtying when already 1);
//  - eviction passes order unvisited textures (visited == 0) ahead of revisited ones (visited == 1), breaking ties by last_frame,
//    and clear visited = 0 on visited textures that survive a pass (second-chance hand).
#pragma once

#include <atomic>
#include <cstdint>

namespace sieve_evict {

/// Hot-path hit update (non-atomic overload for single-threaded tests).
inline void touch(uint8_t& visited, uint64_t& last_frame, uint64_t frame_no) {
    if (last_frame && last_frame != frame_no && !visited) visited = 1;
    last_frame = frame_no;
}

/// Thread-safe hot-path hit update (atomic visited flag for parallel recording threads).
inline void touch(std::atomic<uint8_t>& visited, uint64_t& last_frame, uint64_t frame_no) {
    const uint64_t prev = __atomic_load_n(&last_frame, __ATOMIC_RELAXED);
    if (prev && prev != frame_no && !visited.load(std::memory_order_relaxed))
        visited.store(1, std::memory_order_relaxed);
    __atomic_store_n(&last_frame, frame_no, __ATOMIC_RELAXED);
}

/// Eviction sort comparator: unvisited (one-hit) textures go before revisited textures; ties broken by oldest last_frame.
inline bool evict_before(uint8_t a_visited, uint64_t a_last_frame, uint8_t b_visited, uint64_t b_last_frame) {
    if (a_visited != b_visited) return a_visited < b_visited;
    return a_last_frame < b_last_frame;
}

/// Second-chance decay when a revisited texture survives an eviction pass under budget pressure.
inline void decay_survivor(uint8_t& visited, bool evicted) {
    if (!evicted && visited) visited = 0;
}

inline void decay_survivor(std::atomic<uint8_t>& visited, bool evicted) {
    if (!evicted && visited.load(std::memory_order_relaxed))
        visited.store(0, std::memory_order_relaxed);
}

}  // namespace sieve_evict
