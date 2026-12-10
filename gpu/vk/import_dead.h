// When an import no game pool covers any more goes back to the driver (vk_memory.cpp, imports_dead_give_back; the map-change
// proposal 01's step 1).
//
// A pool's import is made at its first binding and stays in the table for as long as anything binds it. When the game
// finalizes the pool (a map change lets the old area's go), nothing binds there until a new pool is made over it, and the
// import stays pinned: the idle valve (imports_give_back) takes it only past a watermark of the system heap, and the mirror
// trim (mirror_trim.h) only takes mirrored ones, under VRAM pressure. A tour Hyrule Field <-> Market twice on an RTX 3070 Ti
// (32 GB) left 61-82 imports, 428-728 MB, outside every game pool. One goes back once it has been outside every pool and unbound
// for kDeadSubmits submissions, the GPU is past its last binding, and the replay has replayed whole every submission the game
// had queued when it was first seen outside (work queued before the pool was finalized can still bind it; a queue stopped at an
// event wait holds such work back while other queues record on). Under memory pressure (the system heap past its high
// watermark, or the RAM hold short) the wait is kDeadSubmitsPressed.
#pragma once

#include <cstdint>

namespace import_dead {

constexpr uint64_t kDeadSubmits = 600, kDeadSubmitsPressed = 60;

/// Whether an import outside every game pool goes back now. dead_value: the recording being made when it was first seen
/// outside (0: inside one at the last look); dead_pushed: the newest value the game had been handed then; rec_value: the
/// recording being made now; replayed: the newest value every submission up to which is replayed whole (vk_replay.cpp's
/// signaled: not past a queue stopped at a wait); last_value: the newest submission that bound it; completed: the GPU's
/// progress; pressed: the memory pressure that shortens the wait.
constexpr bool due(uint64_t dead_value, uint64_t dead_pushed, uint64_t rec_value, uint64_t replayed, uint64_t last_value,
                   uint64_t completed, bool pressed) {
    if (!dead_value || last_value > completed || replayed < dead_pushed) return false;
    const uint64_t wait = pressed ? kDeadSubmitsPressed : kDeadSubmits;
    return rec_value >= dead_value + wait && rec_value > last_value + wait;
}

}  // namespace import_dead
