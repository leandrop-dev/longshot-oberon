// (longshot) A reactive mask for the temporal upscalers, NVIDIA DLSS (vk_dlss.cpp) and AMD FSR 3.1 (vk_fsr3.cpp), not yet
// AMD FSR 4 (vk_fsr4.cpp takes none: it runs as it does without RX_VK_REACTIVE): where the scene's 3D transparent draws
// (water, smoke, fire, glows) changed it. They write no depth and have no motion of their own,
// so an upscaler takes them for the surface behind and smears or ghosts them; where the mask is set it leans on this frame
// and not on its history.
//
// Each run of depth-tested non-depth-writing blended draws copies the scene before it starts (begin_run) and max-accumulates
// its diff into the single R8 mask right before any opaque or full-screen non-depth-tested fog/post draw (end_run) or at
// upscale time (mask). That captures every transparent run (including early water runs) while excluding opaque passes and
// full-screen volumetric fog/haze that would otherwise cause distant sunlit geometry to sizzle.
//
// RX_VK_REACTIVE=0/1 overrides the live menu toggle. RX_VK_REACTIVE_THRESH (0.008), RX_VK_REACTIVE_SCALE (1.0),
// RX_VK_REACTIVE_MAX (0.9), RX_VK_REACTIVE_DEBUG=1 (magenta overlay).
#pragma once

#include <cstdint>

#include "vk_internal.h"

namespace mkwvk {

struct Texture;

namespace reactive {

/// A frame's mask: R8_UNORM, of the upscaler's inputs' size, set in its top left width x height
struct Mask {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t image_width = 0, image_height = 0;
};

/// Reactive mask enabled (menu toggle / RX_VK_REACTIVE) and supported on this device
bool wanted();

/// Lock-free check: true when a transparent run is currently open and waiting to be closed
bool run_open();

/// True when a transparent run is currently open on `color` specifically
bool run_open_on(const Texture* color);

/// Begin a new run of 3D transparent draws into `color`: copies `color` aside into `opaque`. Called outside a pass.
bool begin_run(VkCommandBuffer cmd, Texture* color, uint32_t level, uint32_t layer, uint32_t width, uint32_t height);

/// Close the currently open transparent run (before an opaque or full-screen fog/post draw, or target switch):
/// dispatches reactive_mask.comp to write/max-accumulate the run's diff into `mask`. Called outside a pass.
void end_run(VkCommandBuffer cmd);

/// At the upscale: finishes any still-open run and returns this frame's accumulated mask.
/// `color` is the upscaler's RGBA16F colour input, written only when RX_VK_REACTIVE_DEBUG=1.
bool mask(VkCommandBuffer cmd, uint32_t width, uint32_t height, uint32_t image_width, uint32_t image_height,
          VkImageView color, Mask& out);

} // namespace reactive
} // namespace mkwvk
