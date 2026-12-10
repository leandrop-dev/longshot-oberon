/* Render targets drawn over from another start (vk_texture.cpp's eviction): a frame's transient targets that the game
   makes in a scratch heap whose offsets shift from frame to frame. */
#pragma once

#include <algorithm>
#include <cstdint>

namespace mkwvk::target_overlap {

/// (longshot #943, 453c52c5) What newer render targets drew over of a render target's storage [lo, hi), last used at frame
/// `last_used`, added up. One counts when it starts elsewhere (the same start is drawn_over's own case), is not inside it (a
/// view of a part of it) and was written after its last use; its part inside [lo, hi) is merged with the others', so an overlap
/// counts once. Judged one by one (an eighth each), a target two others had covered between them, one its head and one its
/// tail, was kept (first seen in Hookshot-old's 7bba12ad: its target images grew to 3-4 GB, VRAM at the driver's limit). add()
/// takes them in start order (vk_texture.cpp's by_start): their parts' starts never go back then, and one pass merges them
struct ShiftedOver {
    uint64_t lo, hi, last_used;
    uint64_t done = 0, run_lo = 0, run_hi = 0;   // (the parts merged and closed, and the one being grown)

    void add(uint64_t olo, uint64_t ohi, uint64_t o_written) {
        if (hi <= lo || ohi <= olo || olo == lo || o_written <= last_used) return;
        if (olo >= lo && ohi <= hi) return;
        const uint64_t a = std::max(lo, olo), b = std::min(hi, ohi);
        if (b <= a) return;
        if (a <= run_hi) {
            run_hi = std::max(run_hi, b);
        } else {
            done += run_hi - run_lo;
            run_lo = a, run_hi = b;
        }
    }

    /// Whether they cover an eighth of it or more: its texels there are gone from that memory on the console too
    bool an_eighth() const { return hi > lo && (done + run_hi - run_lo) * 8 >= hi - lo; }

    /// Whether they cover seven eighths of it or more: a target of several layers (the game's 3072 x 3072 x 3 shadow cascades,
    /// made again a few KB along in their heap), one of whose layers drawn over would leave the others' texels where they were
    bool most() const { return hi > lo && (done + run_hi - run_lo) * 8 >= (hi - lo) * 7; }

    /// What lets a target go: an eighth for one of one layer, seven eighths for one of several
    bool gone(bool layered) const { return layered ? most() : an_eighth(); }
};

} // namespace mkwvk::target_overlap
