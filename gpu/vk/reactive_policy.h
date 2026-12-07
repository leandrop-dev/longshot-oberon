/* The reactive mask's rules (vk_reactive.h), as plain functions: which of the scene's draws are its transparent ones, and
   when each run of transparent draws begins and ends. No Vulkan: tests/test_reactive_mask.cpp checks them.

   A temporal upscaler follows a pixel by its depth and its motion. What is blended over the scene without writing depth
   (water, smoke, fire, sparks, glows) has neither: the upscaler takes it for the surface behind, moved as that surface
   moved, and smears or ghosts it. Full-screen non-depth-tested blended passes (volumetric fog, atmospheric haze, bloom)
   DO follow the scene's depth and must NOT be masked, or distant sunlit geometry loses TAA and sizzles. Closing each
   transparent run right before any opaque or non-depth-tested screen-space pass and max-accumulating into one mask captures
   every 3D transparent run (including water) while excluding both opaque geometry and full-screen volumetric fog. */
#pragma once

#include <cstdint>

namespace mkwvk::reactive_policy {

/// What a draw into the scene's target is to the mask
enum Draw {
    kNothing,       ///< writes no colour (depth prepass), or blends with depth writes (leaves/cutouts)
    kOpaque,        ///< writes colour without blending: closes any open transparent run
    kTransparent,   ///< blends over the scene, tested against its depth without writing it: what the mask is for
    kScreenBlend,   ///< blends over the scene WITHOUT depth testing (full-screen fog/haze/bloom): closes any open run
};

/// colour_written: target 0 has a channel written; blend: target 0 blends
inline Draw classify(bool colour_written, bool blend, bool depth_test, bool depth_write) {
    if (!colour_written) return kNothing;
    if (!blend) return kOpaque;
    if (depth_write) return kNothing;   // (blended draws that write depth stay inside an active run without breaking water)
    return depth_test ? kTransparent : kScreenBlend;
}

/// Whether this draw must close an open transparent run before drawing (opaque geometry or screen-space fog/post)
inline bool closes_run(Draw draw) { return draw == kOpaque || draw == kScreenBlend; }

/// Maximum number of per-frame transparent runs accumulated per target (bounded GPU work, zero extra VRAM)
constexpr int kMaxRuns = 16;

} // namespace mkwvk::reactive_policy
