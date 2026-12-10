// Textures: one VkImage per texture storage (vk_texture.h). After totk-pc-recomp's runtime/vk_texture.c (MIT,
// Copyright (c) 2026 the totk-pc-recomp authors): the cache keyed by storage address plus descriptor, uploads on first
// use and when page write generations show the storage written, the GPU-owned rule (an image the GPU wrote is the
// content), every image in GENERAL layout, deferred destruction. The GPU ASTC decode is Eden's
// (video_core/host_shaders/astc_decoder.comp and renderer_vulkan/vk_compute_pass.cpp ASTCDecoderPass, GPL), the CPU
// unswizzle suyu's (video_core/textures/decoders.cpp, with the NS2 GOB swizzle).
//
// Formats share images by class: an image is made in the format first asked for (sRGB as its UNORM twin), with
// MUTABLE_FORMAT, so that a texture rendered as RGBA8 and sampled as RGBA8_SRGB, or written as R32UI and read as
// RGBA8, is one image. A class is the bytes per block for uncompressed colour, the format family for BC and ASTC,
// the format itself for depth / stencil.
#include <algorithm>
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#if defined(__linux__)
#include <malloc.h>
#endif
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <list>
#include <map>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <tuple>
#include <unordered_set>
#include <vector>

#include "vk_texture.h"
#include "vk_menu.h"
#include "vk_draw.h"
#include "vk_programs.h"
#include "vk_gprof.h"
#include "vk_dump.h"
#include "vk_jobs.h"
#include "texture_budget.h"
#include "texture_tiles.h"   // (longshot #1603)
#include "sieve_evict.h"     // (longshot #2810)

#include <span>

#include "video_core/textures/astc.h"
#include "video_core/textures/decoders.h"

#include "vk_builtin_spv.h"   // (RX_VK_SHADER_DIR)
#include "host_shaders/astc_decoder_comp_spv.h"
#include "host_shaders/astc_decoder_old_comp_spv.h"   // (2026-11-23: RX_VK_ASTC_LDS=0)
#include "host_shaders/astc_decoder_lds_comp_spv.h"   // (2026-11-25: RX_VK_ASTC_EXACT=0, #2194 as it was)
#include "host_shaders/bc_encoder_comp_spv.h"
#include "host_shaders/bc7_encoder_comp_spv.h"
#include "bc_levels.h"
#include "astc_bc_policy.h"
#include "astc_kinds_file.h"   // (longshot #3259)
#include "vk_paths.h"
#include "static_shadow_map.h"   // (issue 1295, Longshot #1367: the static shadow map made smaller)
#include "astc_reuse.h"
#include "drawn_writeback.h"
#include "vram_compact.h"
#include "commit_room.h"
#include "gone_ring.h"   // (2026-11-21: which texture each destroy generation was for)
#include "linux_pressure.h"
#include "evict_reason.h"
#include "gpu_write_history.h"
#include "tex_btree_get_fast.h"
#include "wrote_regions.h"
#include "keep_rendered.h"
#include "target_overlap.h"
#include "target_pool.h"
#include "page_marks.h"   // (vw_ever: invalidate_quick)
#include "dead_targets.h"
#include "host_shaders/block_linear_unswizzle_2d_comp_spv.h"
#include "shaders/block_linear_unswizzle_bc_comp_spv.h"   // (2026-12-02, GPU_UNSWIZZLE_BC)
#ifndef LONGSHOT_ENV_H   // (env_on: the switches' one rule)
#include "longshot_env.h"
#endif
#include "guest_holes.h"
#if defined(__PROSPERO__)
extern "C" int hos_ps5_unit_data(uintptr_t addr);
#endif
#include "vk_work.h"   // (after the others: counts the commands that do GPU work, for full_barrier)

#ifdef __PROSPERO__
extern "C" uint64_t hos_ps5_direct_room(void);   // (host/ps5/win32_ps5.c: the title's free direct memory in all)
extern "C" int hos_ps5_mem_emergency(void);     // (host/ps5/win32_ps5.c: the memory guard's emergency)
extern "C" int hos_oot_menu_open(void);         // (host/oot_menu.c, MN1: the game's pause or panel menu is up)
extern "C" int hos_oot_menu_pages(void);        // (host/oot_menu.c, MC1: that, or a page opened from it: the save files' lists)
#endif

namespace mkwvk {
#ifdef __PROSPERO__
// (PS5) The game's memory, the renderer's and the textures share the title's 13.2 GB, and a request of the game's that fails
// ends the title: it writes to the page it did not get (Hyrule Castle Town on arrival, twice in three runs, and after a while
// of play). So the last HOS_PS5_TEX_RESERVE_MB of free memory (1024) are the game's: below that a decoded ASTC texture, the
// renderer's largest kind and the only one a level may be left out of, is made at 128 texels at most (32 below half of it),
// and evict_textures makes it again at its own size once more than the reserve and a quarter is free.
uint64_t ps5_tex_reserve() {   // (vk_vma.cpp asks too)
    static const uint64_t v = (uint64_t)(getenv("HOS_PS5_TEX_RESERVE_MB") ? atoi(getenv("HOS_PS5_TEX_RESERVE_MB")) : 1024) << 20;
    return v;
}
// (2026-11-29, BE1, after yuzu's collector: a free band kept, the least used let go toward it in the background, gently) The
// band over the reserve: RX_VK_EVICT_BAND_MB (256; 0: off). Under reserve + band, evict_textures lets go of uploaded
// textures unused for a while, a few a pass (BE1), and the cap of new aux maps starts (AC1, astc cap below): so new textures
// rarely meet the reserve itself, where every new one was made at 128 texels (lsfg11.log: 6400 in 8500 presents)
uint64_t ps5_evict_band() {
    static const uint64_t v = (uint64_t)(getenv("RX_VK_EVICT_BAND_MB") ? std::max(0, atoi(getenv("RX_VK_EVICT_BAND_MB"))) : 256) << 20;
    return v;
}
static std::atomic<uint64_t> ps5_pressed_n{0}, ps5_restored_n{0};
// (2026-11-26, TP1) RX_VK_TEX_FIRST_SMALL_MB=<MB a frame> (0, off, by default): a turn's hitch is the textures that come into view at
// once (45/52/53.log's slow submits of 30-300 ms: texture lookups 16-24 ms, uploads 10-17, descriptors 19-30, the GPU's ASTC decodes
// 11-23, against 1.2 / 0.7 / 6 in a calm frame), and the field hitched less while memory was short and they came in at 128 texels.
// So: once the new decoded ASTC textures of a frame pass that many MB at their own size, the rest of that frame's are made at
// RX_VK_TEX_FIRST_SMALL_CAP texels at most (256; 64 at least) and made again at their own size by the eviction pass, most recently
// used first, RX_VK_TEX_FIRST_SMALL_N of them a pass (6; every 10 presents) while more than the reserve is free. A texture made
// again goes through the same budget, so the remakes spread too
uint64_t tp_budget() {
    static const uint64_t v = (uint64_t)(getenv("RX_VK_TEX_FIRST_SMALL_MB") ? std::max(0, atoi(getenv("RX_VK_TEX_FIRST_SMALL_MB"))) : 0) << 20;
    return v;
}
static std::atomic<uint64_t> tp_frame{~0ull}, tp_bytes{0}, tp_small_n{0}, tp_restored_n{0};
// (TP2, 54.log) the textures the eviction pass let go to be made again at their own size, by their game address: made again they
// skip the frame's budget. Before, the six of a pass came back in one frame, the first took the budget and the other five were
// made small again; a big ground or path texture (16-21 MB at its own size) was almost never the first, and stayed small under
// Link. The pass now lets go by bytes instead (the budget's worth a pass, one at least), so the remakes are spread there
static std::atomic<uint64_t> tp_last_small{0};   // (TP5: the frame a texture was last made small: the turn's still going)
static std::mutex tp_mu;
static std::unordered_map<uint64_t, uint64_t> tp_remaking;   // gpu address -> guest size
#endif
// (2026-12-02, ZONE_FULL_LOAD) Behind a zone load's black screen and its immediate fade-in frames (RX_VK_ZONE_FULL_FRAMES,
// default 20; 0 = off): bypass TP1 small-first downscaling (when direct memory is above reserve) and upload_defer so floor
// and world textures finish loading at full resolution behind the black transition instead of popping in blurry 4-5 s later.
static uint64_t zone_full_frames() {
    static const uint64_t v = [] {
        const char* e = getenv("RX_VK_ZONE_FULL_FRAMES");
        const uint64_t n = e ? (uint64_t)std::max(0, atoi(e)) : 20ull;
        if (n) logf("vk: behind a load's black screen (+%llu fade-in frames): new textures load full-size and non-deferred "
                    "(ZONE_FULL_LOAD; RX_VK_ZONE_FULL_FRAMES=0: off)", (unsigned long long)n);
        return n;
    }();
    return v;
}
static std::atomic<bool> zone_dark_active{false};
static std::atomic<uint64_t> zone_full_until{0};
static bool in_zone_full_load() {
    if (!zone_full_frames()) return false;
    return zone_dark_active.load(std::memory_order_relaxed) ||
           texture_frame_no() <= zone_full_until.load(std::memory_order_relaxed);
}
namespace {

uint64_t mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h * 0xff51afd7ed558ccdull;
}

// ---- formats ----
std::mutex fmt_mu;
std::unordered_map<int, VkFormatProperties> fmt_cache;
VkFormatProperties format_props(VkFormat f) {
    std::lock_guard lk(fmt_mu);
    auto it = fmt_cache.find((int)f);
    if (it != fmt_cache.end()) return it->second;
    VkFormatProperties p{};
    vkGetPhysicalDeviceFormatProperties(dev.physical, f, &p);
    fmt_cache[(int)f] = p;
    return p;
}
bool is_bc(VkFormat f) {
    return f >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && f <= VK_FORMAT_BC7_SRGB_BLOCK;
}
bool is_astc(VkFormat f) {
    return f >= VK_FORMAT_ASTC_4x4_UNORM_BLOCK && f <= VK_FORMAT_ASTC_12x12_SRGB_BLOCK;
}
/// The UNORM twin of an sRGB format (the image's format: storage writes and every view format of the class)
VkFormat linear_twin(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R8G8B8A8_SRGB: return VK_FORMAT_R8G8B8A8_UNORM;
    case VK_FORMAT_B8G8R8A8_SRGB: return VK_FORMAT_B8G8R8A8_UNORM;
    case VK_FORMAT_BC1_RGB_SRGB_BLOCK: return VK_FORMAT_BC1_RGB_UNORM_BLOCK;
    case VK_FORMAT_BC1_RGBA_SRGB_BLOCK: return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
    case VK_FORMAT_BC2_SRGB_BLOCK: return VK_FORMAT_BC2_UNORM_BLOCK;
    case VK_FORMAT_BC3_SRGB_BLOCK: return VK_FORMAT_BC3_UNORM_BLOCK;
    case VK_FORMAT_BC7_SRGB_BLOCK: return VK_FORMAT_BC7_UNORM_BLOCK;
    default:
        if (is_astc(f) && ((f - VK_FORMAT_ASTC_4x4_UNORM_BLOCK) & 1)) return (VkFormat)(f - 1);
        return f;
    }
}
/// 3-component formats are not image formats on NVIDIA: the image holds 4 (alpha one), the upload widens them
VkFormat widened(VkFormat f, int* from_bpb) {
    switch (f) {
    case VK_FORMAT_R8G8B8_UNORM: *from_bpb = 3; return VK_FORMAT_R8G8B8A8_UNORM;
    case VK_FORMAT_R8G8B8_SNORM: *from_bpb = 3; return VK_FORMAT_R8G8B8A8_SNORM;
    case VK_FORMAT_R8G8B8_UINT: *from_bpb = 3; return VK_FORMAT_R8G8B8A8_UINT;
    case VK_FORMAT_R8G8B8_SINT: *from_bpb = 3; return VK_FORMAT_R8G8B8A8_SINT;
    case VK_FORMAT_R16G16B16_SFLOAT: *from_bpb = 6; return VK_FORMAT_R16G16B16A16_SFLOAT;
    case VK_FORMAT_R16G16B16_UNORM: *from_bpb = 6; return VK_FORMAT_R16G16B16A16_UNORM;
    case VK_FORMAT_R16G16B16_SNORM: *from_bpb = 6; return VK_FORMAT_R16G16B16A16_SNORM;
    case VK_FORMAT_R16G16B16_UINT: *from_bpb = 6; return VK_FORMAT_R16G16B16A16_UINT;
    case VK_FORMAT_R16G16B16_SINT: *from_bpb = 6; return VK_FORMAT_R16G16B16A16_SINT;
    case VK_FORMAT_R32G32B32_SFLOAT: *from_bpb = 12; return VK_FORMAT_R32G32B32A32_SFLOAT;
    case VK_FORMAT_R32G32B32_UINT: *from_bpb = 12; return VK_FORMAT_R32G32B32A32_UINT;
    case VK_FORMAT_R32G32B32_SINT: *from_bpb = 12; return VK_FORMAT_R32G32B32A32_SINT;
    default: *from_bpb = 0; return f;
    }
}
/// A storage-capable view format of the image's class (sRGB views cannot be storage)
VkFormat storage_view_format(VkFormat f) {
    f = linear_twin(f);
    if (format_props(f).optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) return f;
    switch (f) {   // (same class, a format storage can be)
    case VK_FORMAT_B8G8R8A8_UNORM: case VK_FORMAT_A2B10G10R10_UNORM_PACK32: case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: case VK_FORMAT_R8G8B8A8_SNORM: return VK_FORMAT_R32_UINT;
    case VK_FORMAT_R16G16B16A16_UNORM: case VK_FORMAT_R16G16B16A16_SNORM: return VK_FORMAT_R32G32_UINT;
    case VK_FORMAT_R8G8_SNORM: case VK_FORMAT_R16_SNORM: return VK_FORMAT_R16_UINT;
    case VK_FORMAT_R8_SNORM: return VK_FORMAT_R8_UINT;
    // (compressed: one block a texel, written raw by the game's encoders)
    case VK_FORMAT_BC1_RGB_UNORM_BLOCK: case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: case VK_FORMAT_BC4_UNORM_BLOCK:
    case VK_FORMAT_BC4_SNORM_BLOCK: return VK_FORMAT_R32G32_UINT;
    case VK_FORMAT_BC2_UNORM_BLOCK: case VK_FORMAT_BC3_UNORM_BLOCK: case VK_FORMAT_BC5_UNORM_BLOCK:
    case VK_FORMAT_BC5_SNORM_BLOCK: case VK_FORMAT_BC6H_UFLOAT_BLOCK: case VK_FORMAT_BC6H_SFLOAT_BLOCK:
    case VK_FORMAT_BC7_UNORM_BLOCK: return VK_FORMAT_R32G32B32A32_UINT;
    default: return f;
    }
}
}  // namespace
/// (longshot) The format of the image made for a texture of this Vulkan format (vk_format's, widened): depth as it is, decoded ASTC as
/// RGBA8, the rest as their UNORM twin. create's choice, and the pipeline state list's (attachment_format): one rule for both
VkFormat image_format_of(VkFormat vf, bool astc_decoded) {
    return is_depth_format(vf) ? vf : astc_decoded ? VK_FORMAT_R8G8B8A8_UNORM : linear_twin(vf);
}
/// (longshot) The format a view of an image takes for a use: the view's NVN format as this device has it (widened), the image's own
/// for depth and for a format Vulkan lacks, decoded ASTC as RGBA8, ASTC kept as BC3 as BC3 (sampled only); UNDEFINED: no such view
/// (a compressed format is no target). texture_view's choice, and the pipeline state list's: one rule for both
VkFormat view_format_of(VkFormat image, bool astc_decoded, bool bc, int view_nvn, ViewUse use, VkFormat force_format) {
    int from = 0;
    VkFormat f = widened(vk_format(view_nvn).format, &from);
    if (is_depth_format(image) || f == VK_FORMAT_UNDEFINED) f = image;
    if (astc_decoded) f = (view_nvn >= 0x87 && view_nvn <= 0x94) ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
    if (bc) {
        if (use != ViewUse::Sample) return VK_FORMAT_UNDEFINED;
        const bool srgb = f == VK_FORMAT_R8G8B8A8_SRGB;
        if (linear_twin(image) == VK_FORMAT_BC7_UNORM_BLOCK)
            f = srgb ? VK_FORMAT_BC7_SRGB_BLOCK : VK_FORMAT_BC7_UNORM_BLOCK;
        else if (linear_twin(image) == VK_FORMAT_BC1_RGBA_UNORM_BLOCK)   // (base PS5: ASTC with no alpha kept as BC1)
            f = srgb ? VK_FORMAT_BC1_RGBA_SRGB_BLOCK : VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
        else
            f = srgb ? VK_FORMAT_BC3_SRGB_BLOCK : VK_FORMAT_BC3_UNORM_BLOCK;
    }
    if (use == ViewUse::Storage) f = force_format != VK_FORMAT_UNDEFINED ? force_format : storage_view_format(f);
    if (use == ViewUse::Attachment && (is_astc(f) || is_bc(f))) return VK_FORMAT_UNDEFINED;
    return f;
}
/// (longshot) The format a draw renders in, on this device, into a texture of NVN format tex_nvn through a view of NVN format view_nvn
/// (a depth target: its own). What texture_get and texture_view make of them, without the texture: the pipeline state list's
/// targets are the game's NVN formats, and each GPU builds the pipelines its draws will ask for (vk_draw.cpp state_targets)
VkFormat attachment_format(int tex_nvn, int view_nvn) {
    const VkFormatInfo fi = vk_format(tex_nvn);
    if (fi.format == VK_FORMAT_UNDEFINED) return VK_FORMAT_UNDEFINED;
    int from = 0;
    return view_format_of(image_format_of(widened(fi.format, &from), fi.astc), fi.astc, false, view_nvn, ViewUse::Attachment,
                          VK_FORMAT_UNDEFINED);
}
namespace {
/// The class an image format shares images by (see the top of the file)
uint32_t format_class(VkFormat vf, int nvn_format, int bpb, bool astc_decoded) {
    if (astc_decoded) return 0x30000u | (uint32_t)(nvn_format - 0x79) % 14;
    if (is_depth_format(vf)) return 0x10000u | (uint32_t)vf;
    if (is_bc(vf) || is_astc(vf)) return 0x20000u | (uint32_t)linear_twin(vf);
    int from = 0;
    widened(vf, &from);
    // (RGB10A2 a class of its own (#2038, moosky73): the game's window textures are RGBA8 until it is told its display is HDR10,
    // then RGB10A2 at the same addresses. Shared by class, a window texture first made as RGBA8 stayed RGBA8, the native-HDR present
    // (vk_replay.cpp: the image's format) took it for an SDR picture, and one frame in three was grey)
    return 0x40000u | (uint32_t)bpb | (from ? 0x100u : 0u) | (vf == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ? 0x200u : 0u);
}

VkComponentSwizzle component(unsigned s) {
    switch (s) {
    case NVN_TEXTURE_SWIZZLE_ZERO: return VK_COMPONENT_SWIZZLE_ZERO;
    case NVN_TEXTURE_SWIZZLE_ONE: return VK_COMPONENT_SWIZZLE_ONE;
    case NVN_TEXTURE_SWIZZLE_R: return VK_COMPONENT_SWIZZLE_R;
    case NVN_TEXTURE_SWIZZLE_G: return VK_COMPONENT_SWIZZLE_G;
    case NVN_TEXTURE_SWIZZLE_B: return VK_COMPONENT_SWIZZLE_B;
    case NVN_TEXTURE_SWIZZLE_A: return VK_COMPONENT_SWIZZLE_A;
    default: return VK_COMPONENT_SWIZZLE_IDENTITY;
    }
}

// ---- the cache ----
struct Key {
    uint64_t gpu;
    uint32_t target, width, height, depth, levels, samples, layout, cls;
    bool operator==(const Key& o) const {
        return gpu == o.gpu && target == o.target && width == o.width && height == o.height && depth == o.depth &&
               levels == o.levels && samples == o.samples && layout == o.layout && cls == o.cls;
    }
};
struct KeyHash {
    size_t operator()(const Key& k) const {
        uint64_t h = mix(k.gpu, k.target);
        h = mix(h, (uint64_t)k.width << 32 | k.height);
        h = mix(h, (uint64_t)k.depth << 32 | k.levels);
        h = mix(h, (uint64_t)k.samples << 40 | (uint64_t)k.layout << 20 | k.cls);
        return (size_t)h;
    }
};
std::unordered_map<Key, std::unique_ptr<Texture>, KeyHash> textures;
TexGetMemo tex_get_memo{};
std::unordered_multimap<uint64_t, Texture*> by_gpu;
// (longshot) The textures a pass has rendered into (first_render_frame set: texture_rendered adds one there, once), for the
// dead targets' sweep at every present: a few hundred of the table's thousands (5,000 textures in Castle Town's market, which
// the sweep walked twice a present, 0.33 ms of the render thread, to find the render targets among them). Every erase from
// `textures` takes its textures out first (rendered_forget): a pointer here is always one the table owns
std::vector<Texture*> rendered_targets;
template <class Set> void rendered_forget(const Set& gone) {   // (before the textures in `gone` leave the table)
    if (!gone.empty()) std::erase_if(rendered_targets, [&](Texture* t) { return gone.count(t) != 0; });
}
uint64_t frame_no = 1;
uint64_t total_bytes = 0;

// (RX_VK_LOG_REMADE=1) Textures evicted and made again within 600 frames, and those of them that were then sampled
// empty (storage the GPU rendered, not uploaded): what the eviction's minimum age below is measured by
struct Evicted {
    uint64_t frame;
    bool rendered;
};
std::mutex evicted_mu;
std::unordered_map<uint64_t, Evicted> evicted_at;   // (storage, size and format -> when it went)
std::unordered_map<const Texture*, uint64_t> remade;   // (made again: how many frames after it went)
uint64_t evicted_key(uint64_t gpu, uint32_t w, uint32_t h, uint32_t fmt) {
    return gpu ^ ((uint64_t)w << 48) ^ ((uint64_t)h << 32) ^ ((uint64_t)fmt << 20);
}
bool remade_log_on() {
    static const bool on = getenv("RX_VK_LOG_REMADE") && atoi(getenv("RX_VK_LOG_REMADE")) != 0;
    return on;
}
// (longshot) Textures uploaded from the game's memory (never drawn by the GPU) that the budget evicted: storage, size and format.
// Made again, such a texture is uploaded from that memory whatever ranges render targets once took over it (upload's "storage
// the GPU rendered" skip below). Skipped, its new image was never filled: whatever the VRAM held before, random-colour blocks on
// characters, shop shelves, floors, which spread over play time on 4-8 GB cards (the ones that evict) and changed each time a
// menu was opened and closed (issue 993). RX_VK_REMADE_SKIP=1: as before
std::mutex from_memory_mu;
std::unordered_map<uint64_t, uint64_t> evicted_from_memory;   // (evicted_key -> guest size)
std::atomic<uint64_t> st_remade_uploaded{0};
bool remade_skip_old() {
    static const bool on = getenv("RX_VK_REMADE_SKIP") && atoi(getenv("RX_VK_REMADE_SKIP")) != 0;
    return on;
}

struct Dead {
    uint64_t value;
    VkImage image;
    VmaAllocation allocation;
    std::vector<VkImageView> views;
    std::vector<VkDeviceMemory> memory;   // (a sparse image's)
    VkBuffer buffer = VK_NULL_HANDLE;     // (the BC3 scratch's output buffer: given back with its image)
    VmaAllocation buffer_alloc = nullptr;
    uint64_t pool_key = 0;                // (a render target's image: to the pool below, with its views, not destroyed)
    std::unordered_map<uint64_t, VkImageView> view_map;
    uint64_t bytes = 0;
};
std::deque<Dead> dead;

// ---- (longshot) Render target images, reused. OoT makes a frame's transient targets in a scratch heap whose offsets shift with
// what came before them in the frame (the dead targets, texture_frame): each shifted one was a texture of its own with a new image,
// and every 60 presents the sweep let go of the dead ones, 300-700 at once, destroyed in the next present: 20-50 ms on the thread
// replaying, once a second while the camera moves (RTX 5070, Kokiri Forest: 10,500 images made and destroyed in 4.5 minutes,
// 17 GB). Now a render target's image whose texture is gone waits in a pool by its create info, views and all, and a new texture
// of the same create info takes it; it is put into GENERAL from UNDEFINED and cleared as a new one is (create), so nothing it held
// shows. Only images made for a target (texture_get's !for_sampling) are pooled. The pool is bounded (RX_VK_TARGET_POOL_MB, default
// 256; 0: none, every image destroyed as before; and none while VRAM is near what the driver allows), and an image unused in it for
// 120 presents is destroyed, at most 16 a present ----
struct Pooled {
    VkImage image;
    VmaAllocation allocation;
    std::unordered_map<uint64_t, VkImageView> views;
    uint64_t bytes, since, key;
    uint64_t ring = UINT64_MAX;   // (longshot #3328: the recorder's ring when it came in: rec::Retired)
};
std::mutex pool_mu;
// Global insertion order makes the oldest eligible victim available in constant time.
std::list<Pooled> pool_by_age;
std::unordered_map<uint64_t, std::deque<std::list<Pooled>::iterator>> target_pool;
uint64_t pool_bytes, pool_n, st_pool_reused, st_pool_made, st_pool_destroyed;
uint8_t pool_pressure = 0;   // (longshot #637) 0 normal, 1 pressed (>90%: the target pool halved), 2 critical (>97%: given back)
bool compact_on() {   // (longshot: the textures in a pool of their own, compacted: compact_step. On unless RX_VK_COMPACT=0)
    static const bool v = vram_compact::enabled(getenv("RX_VK_COMPACT"));
    return v;
}
// (longshot) the commit the textures leave free for the rest of the system: texture_frame's commit rule. RX_VK_COMMIT_RESERVE_MB
// (default 2560, 0: off). Windows only: Linux overcommits, and its limit is not one commit can reach
static uint64_t commit_reserve() {
    static const uint64_t v = getenv("RX_VK_COMMIT_RESERVE_MB") ? (uint64_t)std::max(0, atoi(getenv("RX_VK_COMMIT_RESERVE_MB"))) << 20
                                                                : 2560ull << 20;
    return v;
}
#if defined(_WIN32)
// (what Windows' page files can still grow by: commit_room.h. NtQuerySystemInformation's SystemPageFileInformationEx gives each
// file's size and its maximum, which for a file Windows manages is the one Windows chose; read again after a second. 0 where it
// cannot be read: then the room is what is left under the limit now, as before)
static uint64_t page_file_growth() {
    static uint64_t value;
    static ULONGLONG at;
    const ULONGLONG now = GetTickCount64();
    if (at && now - at < 1000) return value;
    at = now ? now : 1, value = 0;
    using Query = LONG(WINAPI*)(int, void*, ULONG, ULONG*);
    static const Query query = (Query)(void*)GetProcAddress(GetModuleHandleA("ntdll.dll"), "NtQuerySystemInformation");
    alignas(16) static unsigned char buf[16384];   // (a record is 40 bytes and its name; Windows has at most 16 page files)
    ULONG len = 0;
    if (!query || query(0x90, buf, sizeof buf, &len) < 0 || len > sizeof buf) return 0;
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    commit_room::PageFile files[16];
    const size_t n = commit_room::page_files(buf, len, si.dwPageSize, files, 16);
    value = commit_room::growth(files, n, [](char drive) -> uint64_t {
        const wchar_t root[] = {(wchar_t)drive, L':', L'\\', 0};
        ULARGE_INTEGER free_bytes{};
        return GetDiskFreeSpaceExW(root, nullptr, nullptr, &free_bytes) ? free_bytes.QuadPart : 0;
    });
    return value;
}
#endif
// (what Windows lets the process commit before its limit, RAM plus the page file: GlobalMemoryStatusEx's ullAvailPageFile, the
// limit as it is now less the whole system's commit, and below the reserve what the page files can still grow by: a page file
// Windows manages grows as the commit nears the limit, and the limit with it. RX_VK_COMMIT_GROWTH=0: the limit as it is now
// alone, as before. false where it cannot be read)
static bool commit_headroom(uint64_t* free_bytes) {
#if defined(_WIN32)
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof m;
    if (!GlobalMemoryStatusEx(&m)) return false;
    static const bool counted = !getenv("RX_VK_COMMIT_GROWTH") || atoi(getenv("RX_VK_COMMIT_GROWTH")) != 0;
    uint64_t grow = 0;
    if (commit_room::wants_growth(m.ullAvailPageFile, commit_reserve(), counted)) {
        grow = page_file_growth();
        static uint64_t said_at;
        if (grow && (!said_at || frame_no - said_at >= 3600)) {
            said_at = frame_no;
            logf("vk: commit: %llu MB left under Windows' limit as it is now, and the page files can grow by %llu MB more: counted "
                 "as room (RX_VK_COMMIT_GROWTH=0: not counted)", (unsigned long long)(m.ullAvailPageFile >> 20),
                 (unsigned long long)(grow >> 20));
        }
    }
    *free_bytes = commit_room::headroom(m.ullAvailPageFile, grow);
    return true;
#else
    (void)free_bytes;
    return false;
#endif
}
static uint64_t linux_avail_reserve() {
    static const uint64_t v = linux_pressure::avail_reserve(getenv("RX_VK_AVAIL_RESERVE_MB"));
    return v;
}
static bool linux_pressed = false;
static bool linux_entered_pressure = false;
static std::atomic<uint64_t> linux_shortfall_bytes{0}, linux_shortfall_seq{0};
uint64_t pool_cap() {
    // (longshot) RX_VK_TARGET_POOL_MB=<MB>, else a twelfth of what the driver allows, 256 to 768 MB (target_pool.h)
    static const uint64_t mb = [] {
        if (const char* e = getenv("RX_VK_TARGET_POOL_MB")) return (uint64_t)std::max(0, atoi(e));
        uint64_t used = 0, allowed = 0;
        const uint64_t v = target_pool::default_mb(vram_usage(&used, &allowed) ? allowed : 0);
        logf("vk: render target pool: up to %llu MB (RX_VK_TARGET_POOL_MB)", (unsigned long long)v);
        return v;
    }();
    return mb << 20;
}
uint64_t pool_key_of(const VkImageCreateInfo& ci) {
    uint64_t k = mix((uint64_t)ci.flags, (uint64_t)ci.imageType << 32 | (uint64_t)ci.format);
    k = mix(k, (uint64_t)ci.extent.width << 32 | ci.extent.height);
    k = mix(k, (uint64_t)ci.extent.depth << 32 | ci.mipLevels);
    k = mix(k, (uint64_t)ci.arrayLayers << 32 | (uint64_t)ci.samples);
    k = mix(k, (uint64_t)ci.usage << 8 | (uint64_t)ci.tiling);
    return k | 1;   // (0: not pooled)
}
// (PH1, upstream #2843) RX_VK_TARGET_POOL_HOLD=<presents>: a shape the game asks for again and again in that window keeps its images
// in the pool (target_pool.h Demand). Off unless set (a memory-raising feature: opt-in on the PS5); 1: 128 presents
/// (under pool_mu) `at` out of its shape's bucket (the bucket gone when empty); pool_by_age itself is the caller's
void pool_unindex_age(uint64_t key, std::list<Pooled>::iterator at) {
    auto bucket = target_pool.find(key);
    if (bucket == target_pool.end()) return;
    if (auto it = std::find(bucket->second.begin(), bucket->second.end(), at); it != bucket->second.end()) bucket->second.erase(it);
    if (bucket->second.empty()) target_pool.erase(bucket);
}
uint64_t pool_hold_window() {
    static const uint64_t v = [] {
        const uint64_t w = target_pool::hold_window(getenv("RX_VK_TARGET_POOL_HOLD"));
        if (w) logf("vk: render target pool: a shape asked for in %llu of the last %llu presents keeps its images while free memory "
                    "allows (PH1, RX_VK_TARGET_POOL_HOLD)",
                    (unsigned long long)target_pool::Demand::kPresents, (unsigned long long)w);
        return w;
    }();
    return v;
}
bool pool_hold_on() { return pool_hold_window() != 0; }
// (under pool_mu) how often each shape was asked for (RX_VK_TARGET_POOL_HOLD)
std::unordered_map<uint64_t, target_pool::Demand> pool_demand;
/// (under pool_mu) Whether the pooled images of `key` are all within its stock: kept for it (RX_VK_TARGET_POOL_HOLD)
bool pool_held(uint64_t key) {
    if (!pool_hold_on()) return false;
    const auto d = pool_demand.find(key);
    const auto bucket = target_pool.find(key);
    return d != pool_demand.end() && bucket != target_pool.end() && bucket->second.size() <= d->second.stock(frame_no, pool_hold_window());
}
bool pool_take(uint64_t key, VkImage& image, VmaAllocation& allocation, std::unordered_map<uint64_t, VkImageView>& views) {
    std::lock_guard lk(pool_mu);
    if (pool_hold_on()) pool_demand[key].asked(frame_no, pool_hold_window());
    auto it = target_pool.find(key);
    if (it == target_pool.end() || it->second.empty()) return false;
    const auto node = it->second.back();
    Pooled& p = *node;
    image = p.image, allocation = p.allocation, views = std::move(p.views);
    pool_bytes -= std::min(pool_bytes, p.bytes), pool_n--;
    it->second.pop_back();
    pool_by_age.erase(node);
    if (it->second.empty()) target_pool.erase(it);
    st_pool_reused++;
    return true;
}
void pool_destroy(Pooled& p) {
    {
        rec::Retired retired(p.ring);   // (longshot #3328: recorder past what named them when pooled: no wait for it)
        for (auto& kv : p.views)
            if (kv.second) vkDestroyImageView(dev.device, kv.second, nullptr);
    }
    destroy_image(p.image, p.allocation);
    st_pool_destroyed++;
}
/// (texture_frame) a dead render target's image the GPU is done with, into the pool
void pool_put(Dead& d) {
    std::lock_guard lk(pool_mu);
    pool_by_age.push_back({d.image, d.allocation, std::move(d.view_map), d.bytes, frame_no, d.pool_key, rec::ring_mark()});
    target_pool[d.pool_key].push_back(std::prev(pool_by_age.end()));
    pool_bytes += d.bytes, pool_n++;
}
/// (texture_frame, each present) the pool over its bound, or all of it while VRAM is short, and what waits in it unused for 120
/// presents: destroyed, at most 16 a present (64 while VRAM is short). Returns how many
size_t pool_trim() {
    // (longshot) RX_VK_POOL_IDLE=<presents>, 8 (120 before): target_pool.h
    static const uint64_t idle =
        getenv("RX_VK_POOL_IDLE") ? (uint64_t)std::max(1, atoi(getenv("RX_VK_POOL_IDLE"))) : target_pool::kIdlePresents;
    std::lock_guard lk(pool_mu);
    // (longshot #637: halved at 90%, given back only at 97%: a pool flushed at 90% made ~98k image creates in the market)
    const uint64_t full_cap = pool_cap();
    const uint64_t cap = pool_pressure >= 2 ? 0 : pool_pressure == 1 ? full_cap / 2 : full_cap;
    const size_t most = pool_pressure > 0 ? 64 : 16;
    size_t n = 0;
    // (PH1: over the bound, the oldest, held or not; then the idle ones from the oldest, but the images held for their shape stay
    // while there is room: no pressure, and on the PS5 free memory above the reserve, the band and 256 MB. Off: the walk never
    // skips, so it always takes the oldest, as before)
    const bool hold = pool_hold_on() && pool_pressure == 0 &&
                      hos_ps5_direct_room() >= ps5_tex_reserve() + ps5_evict_band() + (256ull << 20);
    auto at = pool_by_age.begin();
    while (at != pool_by_age.end() && n < most) {
        Pooled& oldest = *at;
        if (pool_bytes <= cap && !target_pool::idle_out(frame_no, oldest.since, idle)) break;
        if (hold && pool_bytes <= cap && pool_held(oldest.key)) {
            ++at;
            continue;
        }
        pool_unindex_age(oldest.key, at);
        pool_destroy(oldest);
        pool_bytes -= oldest.bytes;
        --pool_n;
        at = pool_by_age.erase(at);
        ++n;
    }
    if (pool_hold_on() && frame_no % pool_hold_window() == 0)   // (shapes not asked for in the window forgotten)
        std::erase_if(pool_demand, [](const auto& entry) { return entry.second.stale(frame_no, pool_hold_window()); });
    return n;
}

// ---- the recording's upload command buffer ----
thread_local VkCommandBuffer up_cmd = VK_NULL_HANDLE;   // (each recording thread's: a parallel replay's segments
std::atomic<uint64_t> next_rec_id{1};   // (DS1: each recording's id, for the depth layouts' upload ordering)
thread_local uint64_t up_rec_id = 0;
uint64_t rec_value = 0;                                   // record their own uploads)
thread_local bool up_used = false;
thread_local uint64_t tl_seg = 0;
uint32_t epoch = 0;
int64_t st_uploads, st_astc, st_bytes;

VkCommandBuffer upload_cmd() {
    if (!up_used) {
        up_used = true;
        full_barrier(up_cmd);   // (after the work submitted before: it may still read what is replaced)
    }
    return up_cmd;
}

// ---- (parallel replay) a new image's first layout change, in queue order ----
// The segments' workers record at once, and the one that makes an image first need not be the first in the queue to use
// it: a later segment's worker made it (its UNDEFINED -> GENERAL change in its own uploads, submitted after the earlier
// segment), the earlier one used it (a copy into it again, the BC3 encoder's dispatch: its uploads, at the start of its
// command buffers), and the queue reached that use with the image UNDEFINED (VUID-vkCmdDraw-None-09600, RX_VK_PARALLEL
// only). The change goes to the init command buffer of the earliest segment still being recorded instead: those before
// it were done before the image was made, so never used it, and each segment's init is submitted before its uploads.
struct SegInit {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    bool used = false, open = false;
};
std::mutex seg_init_mu;
std::vector<SegInit> seg_inits;    // (the submission's segments, in queue order; seg_init_mu)
thread_local int tl_seg_index = -1;   // (the segment this thread records; -1: none)
/// While it lives, upload_cmd() is the earliest open segment's init command buffer (a segment's worker only)
struct InitRedirect {
    std::unique_lock<std::mutex> lk;
    SegInit* to = nullptr;
    VkCommandBuffer saved_cmd = VK_NULL_HANDLE;
    bool saved_used = false;
    explicit InitRedirect(bool want = true) {
        if (!want || tl_seg_index < 0) return;
        lk = std::unique_lock<std::mutex>(seg_init_mu);
        for (int i = 0; i <= tl_seg_index && i < (int)seg_inits.size(); i++)
            if (seg_inits[i].open) { to = &seg_inits[i]; break; }
        if (!to) { lk.unlock(); return; }   // (none open: its own is, while it records)
        saved_cmd = up_cmd, saved_used = up_used;
        up_cmd = to->cmd, up_used = to->used;
    }
    void done() {
        if (to) {
            to->used = up_used;
            up_cmd = saved_cmd, up_used = saved_used;
            to = nullptr;
        }
        if (lk.owns_lock()) lk.unlock();
    }
    ~InitRedirect() { done(); }
    InitRedirect(const InitRedirect&) = delete;
    InitRedirect& operator=(const InitRedirect&) = delete;
};

// ---- staging: host-visible arenas, reused once the submission that filled them completed ----
struct Arena {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    uint8_t* mapped = nullptr;
    uint64_t size = 0, used = 0, value = 0;   // value: the last submission that reads it
    std::chrono::steady_clock::time_point used_at;   // (when it last staged something)
};
std::vector<Arena> arenas;
// (longshot #568: every arena staging() made, and the time making them took: the memory line's "made so far")
std::atomic<uint64_t> st_arena_makes{0};
std::atomic<int64_t> st_arena_make_ns{0};
constexpr uint64_t kArena = 64ull << 20;

struct Staging {
    VkBuffer buffer = VK_NULL_HANDLE;
    uint64_t offset = 0;
    uint8_t* data = nullptr;
    VmaAllocation allocation = nullptr;
};
uint64_t completed_value = 0;
// (GPU writes into guest memory by buffers: GPU address -> (end, the submission that wrote it last))
GpuWriteHistory gpu_wrote;
GpuWriteHistoryBTree gpu_wrote_btree;
int gpu_wrote_synced_mode = 0;   // (protected by gpu_wrote_mu)
std::mutex gpu_wrote_mu;
std::atomic<int> tex_btree_fast_mode{-1};
int tex_btree_fast_last_begin_mode = -1;
std::atomic<uint64_t> chk_checks{0}, chk_hits{0}, chk_tex_get_hits{0}, chk_mismatches{0};

int parse_tex_btree_fast_env() {
    const char* e = getenv("RX_VK_TEX_BTREE_GET_FAST");
    if (!e || !*e) return 1;
    if (std::strcmp(e, "check") == 0 || std::strcmp(e, "2") == 0) return 2;
    return env_value_off(e) ? 0 : 1;
}
int tex_btree_fast_env_default() {
    static const int env = parse_tex_btree_fast_env();
    return env;
}
int tex_btree_fast_cur_mode() {
    int m = tex_btree_fast_mode.load(std::memory_order_relaxed);
    if (m < 0) {
        m = tex_btree_fast_env_default();
        tex_btree_fast_mode.store(m, std::memory_order_relaxed);
    }
    return m;
}
int tex_btree_fast_refresh_mode() {
    const int m = std::clamp(tex_btree_fast_env_default(), 0, 2);
    tex_btree_fast_mode.store(m, std::memory_order_relaxed);
    return m;
}
void sync_gpu_wrote_mode_locked(int mode) {
    if (gpu_wrote_synced_mode == mode) return;
    if (gpu_wrote_synced_mode == 0 && mode != 0) gpu_wrote_btree.sync_from(gpu_wrote);
    else if (gpu_wrote_synced_mode == 1 && mode != 1) gpu_wrote_btree.sync_to(gpu_wrote);
    gpu_wrote_synced_mode = mode;
}
void sync_gpu_wrote_mode(int mode) {
    std::lock_guard lk(gpu_wrote_mu);
    sync_gpu_wrote_mode_locked(mode);
}
}  // namespace
uint64_t gpu_wrote_into(const Texture& tex);
void helper_thread_start() {
#ifndef _WIN32
    GetCurrentThreadId();
#endif
}

namespace {
Staging staging(uint64_t n, uint64_t align = 256) {
    // Separate slices may already be read by submitted parallel segments. A flush must not share their cache atom.
    align = std::max<uint64_t>(align, dev.props.limits.nonCoherentAtomSize);
    for (Arena& a : arenas) {   // the current one first, then any whose readers completed
        if (a.value == rec_value) {
            const uint64_t at = (a.used + align - 1) & ~(align - 1);
            if (at + n <= a.size) {
                a.used = at + n;
                a.used_at = std::chrono::steady_clock::now();
                return {a.buffer, at, a.mapped + at, a.allocation};
            }
        }
    }
    for (Arena& a : arenas) {
        if (a.value != rec_value && a.value <= completed_value && a.size >= n) {
            a.value = rec_value, a.used = n;
            a.used_at = std::chrono::steady_clock::now();
            return {a.buffer, 0, a.mapped, a.allocation};
        }
    }
    Arena a;
    void* m = nullptr;
    const auto make = [&](uint64_t size) {
        a.size = size, m = nullptr;
        if (!create_buffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, a.buffer,
                           a.allocation, &m))
            return false;
        if (m) return true;
        destroy_buffer(a.buffer, a.allocation);   // (made but not mapped: of no use here)
        a.buffer = VK_NULL_HANDLE, a.allocation = nullptr;
        return false;
    };
    const auto t_make = std::chrono::steady_clock::now();
    // (longshot) and one of the size asked for when a 64 MB one cannot be made: without resizable BAR an arena is new system
    // memory the driver must pin. On a 16 GB laptop with the game's pools imported and RAM nearly gone, no 64 MB arena could
    // be made even for a 36 KB upload, the idle ones having been given back (texture_frame), and every upload failed until one
    // was free: BC3 textures drawn as noise (RX 5500M, 2.9 GB of RAM available)
    const uint64_t need = (n + 0xFFFFF) & ~0xFFFFFull;
    if (!make(std::max(kArena, need))) {
        const bool small = need < kArena && make(need);
        static std::atomic<int> told{0};
        if (told++ < 8)
            logf("vk: staging: no %llu MB arena could be made (%zu kept); %s", (unsigned long long)(kArena >> 20), arenas.size(),
                 small ? "one of the size asked for instead" : "the upload waits");
        if (!small) return {};
    }
    {   // (longshot: what making a staging arena costs the replay thread: on a card with resizable BAR it is VRAM the driver hands
        // out, and a scene change made several right after the idle ones were freed)
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_make).count();
        st_arena_makes.fetch_add(1, std::memory_order_relaxed);
        st_arena_make_ns.fetch_add((int64_t)(ms * 1e6), std::memory_order_relaxed);
        static int slow_logged;
        if (ms > 5 && slow_logged++ < 24) logf_at(log_debug, "vk: a staging arena of %llu MB took %.1f ms to make", (unsigned long long)(a.size >> 20), ms);
    }
    a.mapped = (uint8_t*)m;
    a.value = rec_value, a.used = n;
    a.used_at = std::chrono::steady_clock::now();
    arenas.push_back(a);
    static int logged;
    if (logged++ < 4 || arenas.size() % 16 == 0)
        logf("vk: staging arenas: %zu (%llu MB in this one)", arenas.size(), (unsigned long long)(a.size >> 20));
    return {a.buffer, 0, a.mapped, a.allocation};
}

// ---- the GPU ASTC decoder (Eden's) ----
struct AstcPush {
    uint32_t block_dims[2], layer_stride, block_size, x_shift, block_height, block_height_mask, native_tiling;
    uint32_t blocks_x, blocks_y;
    uint32_t srgb;   // (#2314) 1: the sRGB decode mode (an sRGB NVN format), endpoints widened as (v << 8) | 0x80 rather than v * 257
};
/// (Longshot #2314) The NVN ASTC formats' sRGB half (0x87 to 0x94, as view_format_of reads them): decoded in the
/// specification's sRGB mode, which is what their R8G8B8A8_SRGB view samples
bool astc_nvn_srgb(int nvn) {
    return nvn >= 0x87 && nvn <= 0x94;
}
/// (2026-11-25, Longshot #2314, v3.2.0) The decoder that decodes exactly as astcenc does: its bytes stored through an
/// R8G8B8A8_UINT view (the top byte of the 16-bit result, not a rounded float), the sRGB mode for sRGB formats, and four
/// decoding faults fixed (4/5-bit weights, a last partial trit/quint group, illegal blocks, HDR endpoint modes). Upstream:
/// 82 % of texels equal before, 100 % after, no speed cost. Set once in astc_ready, before the decoder runs: the views
/// it writes are UINT with it, UNORM without. RX_VK_ASTC_EXACT=0 turns it off (on by default since
/// 2026-11-26, after 37.log and 38.log); RX_VK_ASTC_LDS=0 runs the decoder before #2194, never exact
bool astc_exact_on = false;
VkDescriptorSetLayout astc_set = VK_NULL_HANDLE;
VkPipelineLayout astc_layout = VK_NULL_HANDLE;
VkPipeline astc_pipe = VK_NULL_HANDLE;
/// (longshot) ASTC decoded on the CPU, not by the GPU decoder: RX_VK_ASTC_CPU by the switches' rule; unset, on Windows
/// with the graphics built into AMD's desktop CPUs: Ryzen 7000 (Raphael, PCI 0x164E) and Ryzen 9000 (Granite Ridge,
/// 0x13C0), the same 2-CU RDNA 2 part; not the APUs' larger iGPUs (680M, 780M, 890M). A Ryzen 9 7900X's (driver
/// 26.10.1, the screen on another card) lost the device within seconds of Kokiri Forest loading in 7 runs of 8: the
/// terrain's two 1365 x 1365 x 90 ASTC arrays, decoded and re-encoded as BC3 in one upload submission (some 2000
/// dispatches), held it for 4-6 s before Windows reset it. Decoded on the CPU, about 6 s an array on the replay thread
/// (a pause as the area loads), it loaded Kokiri Forest 4 times of 4. The textures are then RGBA8 (no BC3), in the
/// system memory an integrated GPU draws from anyway. Ryzen 9000's was not tried
bool astc_on_cpu() {
    static const bool on = [] {
        bool v = false;
#ifdef _WIN32
        v = dev.props.vendorID == 0x1002 && (dev.props.deviceID == 0x164E || dev.props.deviceID == 0x13C0);
#endif
        if (const char* e = getenv("RX_VK_ASTC_CPU")) v = !env_value_off(e);
        if (v) logf("vk: ASTC decoded on the CPU (RX_VK_ASTC_CPU=0: by the GPU; on by default for the graphics in AMD's Ryzen 7000 and 9000 desktop CPUs on Windows)");
        return v;
    }();
    return on;
}
bool astc_ready() {
    static int state = 0;   // 0 untried, 1 ready, -1 unavailable
    if (state) return state > 0;
    state = -1;
    if (!dev.push_descriptor || !vkCmdPushDescriptorSetKHR || astc_on_cpu()) return false;
    const VkDescriptorSetLayoutBinding b[2] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    li.bindingCount = 2;
    li.pBindings = b;
    if (vkCreateDescriptorSetLayout(dev.device, &li, nullptr, &astc_set) != VK_SUCCESS) return false;
    const VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(AstcPush)};
    VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pi.setLayoutCount = 1;
    pi.pSetLayouts = &astc_set;
    pi.pushConstantRangeCount = 1;
    pi.pPushConstantRanges = &pr;
    if (vkCreatePipelineLayout(dev.device, &pi, nullptr, &astc_layout) != VK_SUCCESS) return false;
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    // (2026-11-23, Longshot #2194, nightly-746) the decoder's per-invocation scratch in LDS (4 KB a workgroup) instead of
    // dynamically indexed private arrays, which spill to scratch memory on AMD's GPUs, and its loops hoisted: ASTC decode 5.3x
    // faster on GPUs without native ASTC upstream, the Market's 1% low +95%. The same bindings, push constants and 8x8
    // workgroup as before. RX_VK_ASTC_LDS=0: the decoder as before #2194
    static const bool lds = [] {
        const char* e = getenv("RX_VK_ASTC_LDS");
        const bool v = !e || !env_value_off(e);
        if (!v) logf("vk: ASTC decoder: the one before #2194 (RX_VK_ASTC_LDS=0)");
        return v;
    }();
    static const bool exact = [] {
        if (!lds) return false;
        const char* e = getenv("RX_VK_ASTC_EXACT");
        const bool v = !e || !env_value_off(e);   // (on by default since 2026-11-26: 37.log and 38.log, no texture problem)
        logf("vk: ASTC decoder: %s", v ? "#2314's, exact as astcenc (RX_VK_ASTC_EXACT=0: #2194's)"
                                        : "#2194's (LDS scratch), not exact (RX_VK_ASTC_EXACT=0)");
        return v;
    }();
    astc_exact_on = exact;
    const auto spv = exact ? BUILTIN_SPV(ASTC_DECODER_COMP_SPV)
                     : lds ? BUILTIN_SPV(ASTC_DECODER_LDS_COMP_SPV) : BUILTIN_SPV(ASTC_DECODER_OLD_COMP_SPV);
    mi.codeSize = spv.size;
    mi.pCode = spv.code;
    VkShaderModule m = VK_NULL_HANDLE;
    IntelDriverGate gate;
    if (extern_guarded_shader_module(&mi, &m) != VK_SUCCESS) return false;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = m;
    ci.stage.pName = "main";
    ci.layout = astc_layout;
    const VkResult r = extern_guarded_compute(VK_NULL_HANDLE, &ci, &astc_pipe);
    vkDestroyShaderModule(dev.device, m, nullptr);
    if (r != VK_SUCCESS) return false;
    state = 1;
    logf("vk: ASTC is decoded on the GPU (Eden's decoder, NS2 tiling)");
    return true;
}

VkImageView make_view(Texture* tex, VkImageViewType type, VkFormat f, VkImageAspectFlags aspect, uint32_t level0,
                      uint32_t nlevels, uint32_t layer0, uint32_t nlayers, const VkComponentMapping& cm,
                      VkImageUsageFlags usage, VkResult* result = nullptr) {
    if (result) *result = VK_ERROR_FORMAT_NOT_SUPPORTED;
    if (!usage || (usage & tex->usage) != usage) return VK_NULL_HANDLE;
    // (block-texel views of a compressed image: one level; several layers where the driver takes them)
    const bool block_view = is_bc(tex->format) && !is_bc(f);
    if (block_view && nlevels != 1) return VK_NULL_HANDLE;
    VkImageViewUsageCreateInfo uci{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
    uci.usage = usage & tex->usage;
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.pNext = &uci;
    vi.image = tex->image;
    vi.viewType = type;
    vi.format = f;
    vi.components = cm;
    vi.subresourceRange = {aspect, level0, nlevels, layer0, nlayers};
    VkImageView v = VK_NULL_HANDLE;
    const VkResult first = vkCreateImageView(dev.device, &vi, nullptr, &v);
    if (result) *result = first;
    if (first == VK_SUCCESS) return v;
    if (!block_view || nlayers == 1) return VK_NULL_HANDLE;
    // (Vulkan 1.1 says a block-texel view is of a single layer; some drivers hold to it)
    vi.subresourceRange.layerCount = 1;
    if (vi.viewType == VK_IMAGE_VIEW_TYPE_2D_ARRAY) vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    const VkResult last = vkCreateImageView(dev.device, &vi, nullptr, &v);
    if (result) *result = last == VK_SUCCESS || (first != VK_ERROR_OUT_OF_HOST_MEMORY && first != VK_ERROR_OUT_OF_DEVICE_MEMORY)
                              ? last : first;
    if (last != VK_SUCCESS) return VK_NULL_HANDLE;
    return v;
}

/// A failed allocation is not a permanent negative cache entry. At most one failing attempt per texture/frame.
template<class Make>
VkImageView cached_image_view(Texture* tex, uint64_t key, Make&& make) {
    if (auto it = tex->views.find(key); it != tex->views.end()) return it->second;
    if (tex->view_failed_frame == frame_no) return VK_NULL_HANDLE;
    VkResult result = VK_SUCCESS;
    const VkImageView view = make(&result);
    if (!view && (result == VK_ERROR_OUT_OF_HOST_MEMORY || result == VK_ERROR_OUT_OF_DEVICE_MEMORY)) {
        tex->view_failed_frame = frame_no;
        return VK_NULL_HANDLE;
    }
    try {
        auto [it, inserted] = tex->views.emplace(key, view);
        if (!inserted && view) vkDestroyImageView(dev.device, view, nullptr);
        return it->second;
    } catch (const std::exception&) {
        // The new view has no owner when its cache entry cannot be committed.
        if (view) vkDestroyImageView(dev.device, view, nullptr);
        tex->view_failed_frame = frame_no;
        return VK_NULL_HANDLE;
    }
}

// ---- big ASTC textures kept as BC3 (8 bits a texel, a quarter of RGBA8): decoded into a scratch image a few
// layers at a time, re-encoded by Eden's encoder (host_shaders/bc_encoder.comp: bounding box along the colours'
// covariance, inset; GPL, as the decoder) into a buffer, copied into the image. Decoded RGBA8 took 6 GB of VRAM at
// the title (the terrain's material arrays, 2048 x 2048 x 68, 1.45 GB each): more than the driver allowed, which
// paged VRAM out and evicted textures that were made and uploaded again. ASTC as RGBA8 (the menu's Developer row) or
// RX_VK_ASTC_RGBA8=1: all as RGBA8.
struct BcPush {
    uint32_t blocks_x, blocks_y, width, height, bc3, out_offset;
};
VkDescriptorSetLayout bc_set = VK_NULL_HANDLE;
VkPipelineLayout bc_layout = VK_NULL_HANDLE;
VkPipeline bc_pipe = VK_NULL_HANDLE;
VkPipeline bc7_pipe = VK_NULL_HANDLE;
bool bc7_ok = true;   // (false once BC7 is unsupported or its pipeline could not be made: BC3 from then on)
constexpr uint32_t kBcDim = 2048, kBcLayersMax = 8;
// (Longshot #384: the scratch holds only the layers a run uses (RX_VK_BC_LAYERS, 1 by default), not 8: 16 MB + 4 MB
// instead of 128 MB + 32 MB, for each scratch)
static uint32_t bc_layers() {
    static const uint32_t n = getenv("RX_VK_BC_LAYERS") ? std::clamp<uint32_t>((uint32_t)atoi(getenv("RX_VK_BC_LAYERS")), 1u, kBcLayersMax) : 1u;
    return n;
}   // the scratch: the largest level a BC texture may have
/// (longshot) RX_VK_ASTC_BC7=1: big ASTC textures as BC7 instead of BC3. Both are 8 bits a texel; BC7's mode 6 keeps
/// the colours' gradients and alpha much better (the encoder is host_shaders/bc7_encoder.comp).
bool bc7_enabled() {
    static const bool on = [] {
        const char* e = getenv("RX_VK_ASTC_BC7");
        return e && atoi(e) != 0;
    }();
    return on && bc7_ok;
}

// ---- (base PS5, after HeyListen TICK-031) big ASTC textures whose blocks hold no alpha kept as BC1: 4 bits a texel, half of
// BC7 or BC3. Only for ASTC blocks of 6x6 texels and more (3.6 bits a texel or less), where BC1 loses about as much as the
// source has; finer ones stay BC7/BC3. Whether a texture has alpha is read from its ASTC blocks' colour endpoint modes when
// it is made, not decoded (HeyListen's astc_block_alpha, MIT). A texture the game later rewrites with alpha keeps BC1's
// one-bit alpha (Eden's encoder's punch-through): texels under half alpha transparent, the rest opaque.
// RX_VK_ASTC_BC1=0: off, as before ----
namespace {
uint32_t ise_bits(uint32_t n, uint32_t quant) {   // (an ISE sequence of n values in weight range `quant`, 0..11)
    static const uint8_t bits[12] = {1, 0, 2, 0, 1, 3, 1, 2, 4, 2, 3, 5};
    static const uint8_t kind[12] = {0, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0};   // (1 trits, 2 quints)
    const uint32_t b = bits[quant] * n;
    return kind[quant] == 1 ? b + (8 * n + 4) / 5 : kind[quant] == 2 ? b + (7 * n + 2) / 3 : b;
}
/// -1 reserved / error / empty, else 1 when the block may carry alpha, 0 when it cannot
int astc_block_alpha(const uint8_t* blk) {
    uint64_t lo, hi;
    std::memcpy(&lo, blk, 8), std::memcpy(&hi, blk + 8, 8);
    if (!lo && !hi) return -1;
    const uint32_t mode = (uint32_t)(lo & 0x7FF);
    if ((mode & 0x1FF) == 0x1FC) {   // void extent: one colour, RGBA16 in bits 64..127
        if (mode & 0x200) return 1;  // (HDR)
        return (hi >> 48) != 0xFFFF ? 1 : 0;
    }
    uint32_t xw = 0, yw = 0, qbase = (mode >> 4) & 1, H = (mode >> 9) & 1, D = (mode >> 10) & 1;
    const uint32_t A = (mode >> 5) & 3;
    if (mode & 3) {
        qbase |= (mode & 3) << 1;
        uint32_t B = (mode >> 7) & 3;
        switch ((mode >> 2) & 3) {
        case 0: xw = B + 4, yw = A + 2; break;
        case 1: xw = B + 8, yw = A + 2; break;
        case 2: xw = A + 2, yw = B + 8; break;
        default:
            B &= 1;
            if (mode & 0x100) xw = B + 2, yw = A + 2;
            else xw = A + 2, yw = B + 6;
        }
    } else {
        qbase |= ((mode >> 2) & 3) << 1;
        if (((mode >> 2) & 3) == 0) return -1;
        const uint32_t B = (mode >> 9) & 3;
        switch ((mode >> 7) & 3) {
        case 0: xw = 12, yw = A + 2; break;
        case 1: xw = A + 2, yw = 12; break;
        case 2: xw = A + 6, yw = B + 6, D = 0, H = 0; break;
        default:
            if (((mode >> 5) & 3) == 0) xw = 6, yw = 10;
            else if (((mode >> 5) & 3) == 1) xw = 10, yw = 6;
            else return -1;
        }
    }
    const uint32_t count = xw * yw * (D + 1);
    if (qbase < 2) return -1;
    const uint32_t quant = qbase - 2 + 6 * H;
    if (quant > 11 || count > 64) return -1;
    const uint32_t wbits = ise_bits(count, quant);
    if (wbits < 24 || wbits > 96) return -1;
    const uint32_t parts = (uint32_t)((lo >> 11) & 3) + 1;
    if (parts == 4 && D) return -1;
    auto alpha_cem = [](uint32_t c) { return c == 4 || c == 5 || c >= 10; };   // (10, 11 HDR, 12..15)
    auto bits_at = [&](uint32_t pos, uint32_t n) -> uint32_t {   // (n <= 32 bits from bit pos)
        uint32_t v = 0;
        for (uint32_t i = 0; i < n; i++) {
            const uint32_t b = pos + i;
            v |= (uint32_t)((b < 64 ? lo >> b : hi >> (b - 64)) & 1) << i;
        }
        return v;
    };
    if (parts == 1) return alpha_cem((uint32_t)((lo >> 13) & 15)) ? 1 : 0;
    const uint32_t cem = (uint32_t)((lo >> 23) & 63);
    if ((cem & 3) == 0) return alpha_cem(cem >> 2) ? 1 : 0;
    const uint32_t base = (cem & 3) - 1;
    const uint32_t extra = 3 * parts - 4;
    const uint32_t below = 128 - wbits;
    if (below < extra + 29) return -1;
    const uint32_t enc = (cem >> 2) | (bits_at(below - extra, extra) << 4);
    for (uint32_t i = 0; i < parts; i++) {
        const uint32_t c = (enc >> i) & 1, m = (enc >> (parts + 2 * i)) & 3;
        if (alpha_cem(((base + c) << 2) | m)) return 1;
    }
    return 0;
}
/// (longshot #3259) Shared XXH64 hash of raw ASTC storage bytes [gpu, gpu+total), memoized by (gpu, total) with
/// memory_written_since: shared between astc_storage_alpha()'s persistent kinds cache and reuse_upload() so each
/// texture's blocks are read and hashed at most once per upload. RX_VK_HASH_MEMO=0: unmemoized.
struct RawHashMemo { uint64_t hash; uint32_t gen; };
std::mutex raw_hash_mu;
std::unordered_map<uint64_t, RawHashMemo> raw_hash_memo;   // (raw_hash_mu)
std::atomic<int64_t> hash_memo_hits{0}, hash_memo_hit_bytes{0}, hash_memo_misses{0};
uint64_t storage_raw_hash(uint64_t gpu, uint64_t total) {
    static const bool memo_on = [] { const char* e = getenv("RX_VK_HASH_MEMO"); return !(e && env_value_off(e)); }();
    const uint64_t guest = memo_on && gpu < (1ull << 40) ? gpu : 0;
    uint64_t key = 0;
    uint32_t gen0 = 0;
    if (guest) {
        key = guest * 0x9E3779B97F4A7C15ull ^ total * 0xC2B2AE3D27D4EB4Full;
        gen0 = memory_generation();
        std::lock_guard lk(raw_hash_mu);
        auto it = raw_hash_memo.find(key);
        if (it != raw_hash_memo.end() && !memory_written_since(guest, total, it->second.gen)) {
            hash_memo_hits.fetch_add(1, std::memory_order_relaxed);
            hash_memo_hit_bytes.fetch_add((int64_t)total, std::memory_order_relaxed);
            return it->second.hash;
        }
    }
    static thread_local std::vector<uint8_t> scratch;
    astc_reuse::Hasher h;
    // (Fixed 64 MiB chunk boundaries: astc_reuse::Hasher::add folds chunk length into xxh64, so splitting at variable
    // gpu_ptr() avail boundaries produced different hashes for identical ASTC blocks at different pool alignments!)
    for (uint64_t at = 0; at < total; at += 64ull << 20) {
        const uint64_t n = std::min<uint64_t>(64ull << 20, total - at);
        uint64_t avail = 0;
        const uint8_t* p = host->gpu_ptr ? host->gpu_ptr(gpu + at, &avail) : nullptr;
        if (p && avail >= n) {
            h.add(p, n);
        } else {
            if (scratch.size() < n) scratch.resize((size_t)n);
            if (!host->gpu_read(gpu + at, scratch.data(), n)) std::memset(scratch.data(), 0, (size_t)n);
            h.add(scratch.data(), n);
        }
    }
    const uint64_t v = h.h | 1;
    if (guest) {
        hash_memo_misses.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard lk(raw_hash_mu);
        if (raw_hash_memo.size() > 200000) raw_hash_memo.clear();
        raw_hash_memo[key] = {v, gen0};
    }
    return v;
}
// (longshot #3259) Persistent disk cache of ASTC alpha classifications (cache/longshot_astc_kinds.bin):
// skips scanning ASTC blocks on subsequent runs. RX_VK_ASTC_KINDS_CACHE=0: in-memory only.
std::mutex kinds_mu;
astc_kinds_file::Map kinds_by_content;
bool kinds_loaded = false;
bool kinds_dirty = false;
std::atomic<bool> kinds_saving{false};
std::atomic<uint64_t> kinds_disk_hits{0}, kinds_disk_misses{0};
bool kinds_cache_enabled() {
    static const bool on = [] { const char* e = getenv("RX_VK_ASTC_KINDS_CACHE"); return !(e && env_value_off(e)); }();
    return on;
}
void kinds_file_ensure_loaded() {
    if (kinds_loaded || !kinds_cache_enabled()) return;
    kinds_loaded = true;
    const std::string p = cache_path("longshot_astc_kinds.bin");
    if (astc_kinds_file::load(p.c_str(), &kinds_by_content))
        logf("vk: ASTC kinds cache loaded: %zu entries from %s", kinds_by_content.size(), p.c_str());
}
void kinds_file_frame() {
    if (!kinds_cache_enabled() || kinds_saving.load(std::memory_order_relaxed)) return;
    astc_kinds_file::Map snap;
    {
        std::lock_guard lk(kinds_mu);
        if (!kinds_dirty || kinds_by_content.empty()) return;
        kinds_dirty = false;
        snap = kinds_by_content;
    }
    if (kinds_saving.exchange(true, std::memory_order_acq_rel)) return;
    const std::string p = cache_path("longshot_astc_kinds.bin");
    std::thread([p, snap = std::move(snap)]() mutable {
        astc_kinds_file::save(p.c_str(), snap);
        kinds_saving.store(false, std::memory_order_release);
    }).detach();
}

/// The texture's ASTC storage, read where it is: 1 alpha, 0 none, -1 not readable or no valid block
/// (2026-12-02, ALPHA_CACHE + MT_ALPHA + #3259 astc_kinds_file) Fast 4-sample in-memory lookup first; on miss,
/// check persistent content-hash cache (cache/longshot_astc_kinds.bin, shared with reuse_upload's XXH64 memo)
/// before running the 4-thread parallel block scan.
int astc_storage_alpha(uint64_t gpu, uint64_t size) {
    uint64_t avail0 = 0;
    const uint8_t* p0 = host->gpu_ptr ? host->gpu_ptr(gpu, &avail0) : nullptr;
    uint64_t cache_key = 0;
    static std::mutex alpha_mu;
    static std::unordered_map<uint64_t, int> alpha_cache;
    if (p0 && avail0 >= size && size >= 64) {
        uint64_t h = gpu ^ (size * 0x9e3779b97f4a7c15ull);
        const uint64_t offs[4] = {0, 16, (size / 2) & ~uint64_t(15), (size - 32) & ~uint64_t(15)};
        for (uint64_t off : offs) {
            uint64_t w0, w1;
            std::memcpy(&w0, p0 + off, 8);
            std::memcpy(&w1, p0 + off + 8, 8);
            h = mix(h, w0 ^ (w1 * 0xbf58476d1ce4e5b9ull));
        }
        cache_key = h ? h : 1;
        {
            std::lock_guard lk(alpha_mu);
            if (const auto it = alpha_cache.find(cache_key); it != alpha_cache.end()) return it->second;
        }
    }
    uint64_t content_key = 0;
    if (size >= 16 && kinds_cache_enabled()) {
        content_key = mix(storage_raw_hash(gpu, size), size);
        std::lock_guard lk(kinds_mu);
        kinds_file_ensure_loaded();
        if (const auto it = kinds_by_content.find(content_key); it != kinds_by_content.end()) {
            const int cached = (int)it->second;
            kinds_disk_hits.fetch_add(1, std::memory_order_relaxed);
            if (cache_key) {
                std::lock_guard lk2(alpha_mu);
                if (alpha_cache.size() > 65536) alpha_cache.clear();
                alpha_cache.emplace(cache_key, cached);
            }
            return cached;
        }
        kinds_disk_misses.fetch_add(1, std::memory_order_relaxed);
    }
    int res = -1;
    if (p0 && avail0 >= size && size >= 64) {
        const uint64_t nblk = size / 16;
        if (size >= (2u << 20)) {
            const uint32_t nt = std::clamp(std::thread::hardware_concurrency() / 2, 2u, 4u);
            std::atomic<bool> found{false};
            std::atomic<uint64_t> valid_any{0};
            auto scan = [&](uint32_t t) {
                const uint64_t b0 = (nblk * t) / nt, b1 = (nblk * (t + 1)) / nt;
                uint64_t v = 0;
                for (uint64_t b = b0; b < b1; ++b) {
                    if ((b & 255u) == 0 && found.load(std::memory_order_relaxed)) break;
                    const int a = astc_block_alpha(p0 + b * 16);
                    if (a >= 0) v++;
                    if (a > 0) { found.store(true, std::memory_order_relaxed); break; }
                }
                if (v) valid_any.fetch_add(v, std::memory_order_relaxed);
            };
            std::vector<std::thread> pool;
            for (uint32_t t = 1; t < nt; t++) pool.emplace_back([&scan, t] { scan(t); });
            scan(0);
            for (std::thread& th : pool) th.join();
            res = found.load(std::memory_order_relaxed) ? 1 : valid_any.load(std::memory_order_relaxed) ? 0 : -1;
        } else {
            uint64_t valid = 0;
            for (uint64_t b = 0; b < nblk; ++b) {
                const int a = astc_block_alpha(p0 + b * 16);
                if (a >= 0) valid++;
                if (a > 0) { res = 1; break; }
            }
            if (res < 0) res = valid ? 0 : -1;
        }
    } else {
        uint64_t valid = 0;
        std::vector<uint8_t> tmp;
        for (uint64_t at = 0; at < size;) {
            uint64_t avail = 0;
            const uint8_t* p = host->gpu_ptr ? host->gpu_ptr(gpu + at, &avail) : nullptr;
            uint64_t n = std::min<uint64_t>(size - at, 1ull << 20);
            if (p && avail >= 16) {
                n = std::min(n, avail) & ~15ull;
            } else {
                tmp.resize((size_t)n);
                if (!host->gpu_read(gpu + at, tmp.data(), n)) return -1;
                p = tmp.data();
            }
            if (!n) return -1;
            for (uint64_t k = 0; k + 16 <= n; k += 16) {
                const int a = astc_block_alpha(p + k);
                if (a >= 0) valid++;
                if (a > 0) { res = 1; break; }
            }
            if (res == 1) break;
            at += n;
        }
        if (res < 0) res = valid ? 0 : -1;
    }
    if (res >= 0) {
        if (cache_key) {
            std::lock_guard lk(alpha_mu);
            if (alpha_cache.size() > 65536) alpha_cache.clear();
            alpha_cache.emplace(cache_key, res);
        }
        if (content_key) {
            std::lock_guard lk(kinds_mu);
            if (kinds_by_content.size() < astc_kinds_file::kMax) {
                kinds_by_content[content_key] = (uint16_t)res;
                kinds_dirty = true;
            }
        }
    }
    return res;
}
std::atomic<uint64_t> bc1_made{0}, bc_wide_made{0}, bc1_scan_ns{0};
} // namespace
bool bc1_enabled() {
    static const bool on = [] {
        const char* e = getenv("RX_VK_ASTC_BC1");
        const bool v = !(e && atoi(e) == 0);
        const VkFormatProperties fp = format_props(VK_FORMAT_BC1_RGBA_UNORM_BLOCK);
        const bool sampled = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0;
        logf("vk: big ASTC textures with no alpha in blocks of 6x6 and more kept as BC1 (half of BC7): %s (RX_VK_ASTC_BC1)",
             !v ? "off" : sampled ? "on" : "off, BC1 does not sample here");
        return v && sampled;
    }();
    return on;
}
/// (2026-11-26, after Longshot #521) BC1 for opaque ASTC textures of every block size, not only 6x6 and coarser: with
/// RX_VK_ASTC_BC_ALL the finer ones (4x4, 5x5: characters, UI) are kept as BC too, and the opaque among them need only BC1's
/// 4 bits a texel (#521: 158-240 MB less VRAM). Finer blocks lose some detail as BC1; the 3D is upscaled by FSR and Lanczos.
/// On by default on the base PS5. RX_VK_ASTC_BC1_FINE=0: 6x6 and coarser only, as before
bool bc1_fine() {
    static const bool on = [] {
#ifdef __PROSPERO__
        bool v = true;
#else
        bool v = false;
#endif
        if (const char* e = getenv("RX_VK_ASTC_BC1_FINE")) v = atoi(e) != 0;
        logf("vk: opaque ASTC textures as BC1 for every block size: %s (RX_VK_ASTC_BC1_FINE)", v ? "on" : "off, 6x6 and coarser only");
        return v;
    }();
    return on;
}
/// The BC format a big ASTC texture is kept as: BC1 where its blocks hold no alpha (and are 6x6 or coarser, or any size with
/// bc1_fine), else BC7 or BC3
VkFormat astc_kept_format(const nvn_tex* t, int bw, int bh) {
    if (bc1_enabled() && (bw * bh >= 36 || bc1_fine()) && t && t->gpu && t->L.size) {
        const auto t0 = std::chrono::steady_clock::now();
        const int a = astc_storage_alpha(t->gpu, t->L.size);
        bc1_scan_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
#ifdef __PROSPERO__
        // (2026-11-29, BC2C) BC1 where it does not show. yuzu: BC1 a visible loss, BC3/BC7 "marginally softer". An sRGB ASTC
        // texture is colour (what the eye reads: characters' cloth and faces, the world's albedo); the linear ones are normal,
        // roughness, occlusion and mask maps, where BC1's loss hides. RX_VK_ASTC_COLOR_BC7=1: opaque colour ASTC as BC7 (twice
        // BC1's memory) while more than the reserve and the band are free; else BC1 as before. Off by default (more memory)
        static const bool color_bc7 = getenv("RX_VK_ASTC_COLOR_BC7") && atoi(getenv("RX_VK_ASTC_COLOR_BC7")) != 0;
        // (2026-11-30, BC2S: the choice sticks to the texture. Made by free memory at each creation, a texture first kept as BC7
        // could be made again as BC1 when memory dipped (a restore at its own size, a remake after an eviction): another format
        // for the same game texture mid-play, the moment new textures come in (Link's wet look: white, then see-through, for a
        // flash at the first water, declogs 7 with BC2C on). The first choice for a texture's storage, format and size is kept)
        bool bc7_pick = false;
        if (a == 0 && color_bc7 && bc7_enabled() && t->d.format >= 0x87 && t->d.format <= 0x94) {
            static std::mutex pick_mu;
            static std::unordered_map<uint64_t, bool> picked;   // (storage address, NVN format and size: the first choice)
            const uint64_t key = t->gpu ^ ((uint64_t)t->d.format << 56) ^ ((uint64_t)t->L.size << 20);
            std::lock_guard lk(pick_mu);
            const auto it = picked.find(key);
            if (it != picked.end()) bc7_pick = it->second;
            else {
                // (2026-11-30, BC2U) RX_VK_ASTC_COLOR_BC7=2: BC7 whatever the room (19.log: 834 MB free at the least, under the line
                // of ~1150, so most colour textures still went BC1 and the test said nothing). The memory guard's caps still apply
                static const bool always = atoi(getenv("RX_VK_ASTC_COLOR_BC7")) == 2;
                bc7_pick = always || hos_ps5_direct_room() >= ps5_tex_reserve() + ps5_evict_band() + (128ull << 20);
                if (picked.size() > 200000) picked.clear();   // (bounded: ~200k storages, a few MB)
                picked.emplace(key, bc7_pick);
            }
        }
        if (bc7_pick) {
            static std::atomic<uint64_t> n_color{0};
            const uint64_t n = ++n_color;
            if (n <= 3 || (n & (n - 1)) == 0)
                logf("vk: opaque colour (sRGB) ASTC kept as BC7, not BC1: %llu so far (BC2C, RX_VK_ASTC_COLOR_BC7)", (unsigned long long)n);
            bc_wide_made++;
            return VK_FORMAT_BC7_UNORM_BLOCK;
        }
#endif
        // (2026-11-30, AB1) Aux maps (linear ASTC: normal, roughness, occlusion and mask maps, their channels each a quantity of its
        // own) as BC7, not BC1. BC1 puts a block's colours on one line through RGB, so independent channels bleed into each other;
        // declogs/16.log: with RX_VK_ASTC_BC1=0 (every opaque ASTC as BC7) the building shadows that went missing up close came back,
        // where RX_VK_ASTC_COLOR_BC7=1 (the colour ones alone as BC7) had not brought them. RX_VK_ASTC_AUX_BC7=1 (opt-in): aux maps
        // BC7, colour maps BC1 as before (Link's colour as BC7 went with the first water's flash, declogs 7)
        static const bool aux_bc7 = getenv("RX_VK_ASTC_AUX_BC7") && atoi(getenv("RX_VK_ASTC_AUX_BC7")) != 0;
        if (a == 0 && aux_bc7 && bc7_enabled() && !(t->d.format >= 0x87 && t->d.format <= 0x94)) {
            static std::atomic<uint64_t> n_aux{0};
            const uint64_t n = ++n_aux;
            if (n <= 3 || (n & (n - 1)) == 0)
                logf("vk: opaque aux (linear) ASTC kept as BC7, not BC1: %llu so far (AB1, RX_VK_ASTC_AUX_BC7)", (unsigned long long)n);
            bc_wide_made++;
            return VK_FORMAT_BC7_UNORM_BLOCK;
        }
        if (a == 0) {
            const uint64_t n = ++bc1_made;
            if (n <= 3 || (n & (n - 1)) == 0)
                logf("vk: ASTC kept as BC1: %llu textures so far (%llu as BC7/BC3), their alpha read in %.1f ms in all",
                     (unsigned long long)n, (unsigned long long)bc_wide_made.load(), bc1_scan_ns.load() / 1e6);
            return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
        }
    }
    bc_wide_made++;
    return bc7_enabled() ? VK_FORMAT_BC7_UNORM_BLOCK : VK_FORMAT_BC3_UNORM_BLOCK;
}
VkImage bc_scratch = VK_NULL_HANDLE;
VmaAllocation bc_scratch_alloc = nullptr;
VkImageView bc_scratch_view = VK_NULL_HANDLE;
// (#2314) the scratch view's R8G8B8A8_UINT twin, which the exact ASTC decoder writes (the BC encoders read the UNORM view).
// The scratch image is MUTABLE_FORMAT and has the twin whichever decoder runs (two views; made before astc_ready or after)
VkImageView bc_scratch_uview = VK_NULL_HANDLE;
VkBuffer bc_out = VK_NULL_HANDLE;
VmaAllocation bc_out_alloc = nullptr;
bool bc_scratch_fresh = false;   // (its layout still to be set, in the next upload command buffer)
// (longshot-amd) a second scratch for textures re-encoded at another size (uneven block levels on AMD): the decoded level
// is blitted into it, filtered, at the image's size, and encoded from there. Made when an upload of such a texture first
// needs it, given back with the first scratch.
VkImage bc_scratch2 = VK_NULL_HANDLE;
VmaAllocation bc_scratch2_alloc = nullptr;
VkImageView bc_scratch2_view = VK_NULL_HANDLE;
bool bc_scratch2_fresh = false;
// (the scratch and its buffer, 160 MB, are made when an upload first needs them and given back after RX_VK_BC_IDLE_S seconds
// (20) without one: a title or a load decodes hundreds of textures through them, steady gameplay few (the "given back" line says
// whether it did).
// 0: kept for good once made. They have memory objects of their own, so that freeing gives the VRAM back: VMA keeps the empty
// block of its image pool for the next images. RX_VK_BC_POOL=1: from the pool as before)
std::mutex bc_mu;
std::chrono::steady_clock::time_point bc_used_at;
uint64_t bc_last_value = 0;   // (the recording that last used them: they go once it is done)
std::atomic<bool> bc_have{false};
uint32_t bc_idle_s() {
    // (longshot) 0 by default again, kept once made: given back after 20 s, the garbled/rainbow textures of 4-8 GB cards followed
    // (issue 993): every such log has the "given back" line, an RTX 3050 4 GB player's went away with RX_VK_BC_IDLE_S=0 and not with
    // RX_VK_NO_EVICT=1, and they began with v2.0.3, which brought this give-back. Its cost: 160-288 MB of VRAM held after the first
    // decode. RX_VK_BC_IDLE_S=<seconds>: given back as before
    static const uint32_t v = getenv("RX_VK_BC_IDLE_S") ? (uint32_t)atoi(getenv("RX_VK_BC_IDLE_S")) : 0;
    return v;
}
bool bc_scratch_make() {   // (bc_mu held)
    VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = VK_FORMAT_R8G8B8A8_UNORM;
    ii.extent = {kBcDim, kBcDim, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = bc_layers();
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ii.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;   // (#2314: written through a UINT view, read through a UNORM one)
    static const bool pool = env_on("RX_VK_BC_POOL");
    if (!create_image(ii, bc_scratch, bc_scratch_alloc, !pool)) return false;
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = bc_scratch;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    vi.format = VK_FORMAT_R8G8B8A8_UNORM;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, bc_layers()};
    const uint64_t out = (uint64_t)(kBcDim / 4) * (kBcDim / 4) * bc_layers() * 16;
    const VkBufferUsageFlags out_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    const auto make_out = [&] {
        if (create_device_buffer(out, out_usage, bc_out, bc_out_alloc, !pool)) return true;
        // (longshot) VRAM full, the process at its budget (a 4 GB card, the textures evicted after an alt-tab): in system
        // memory, as create_image puts the scratch image there. Only in VRAM, it could not be made, every BC3 texture made
        // again then failed, and they were drawn as coloured noise
        if (!create_buffer(out, out_usage, false, bc_out, bc_out_alloc, nullptr, !pool)) return false;
        static std::atomic<int> told{0};
        if (told++ < 4) logf("vk: VRAM full: the BC3 scratch's output buffer (%llu MB) in system memory", (unsigned long long)(out >> 20));
        return true;
    };
    // (#2314: the same view as R8G8B8A8_UINT, for the exact decoder)
    const auto uview = [&] {
        VkImageViewCreateInfo u = vi;
        u.format = VK_FORMAT_R8G8B8A8_UINT;
        if (vkCreateImageView(dev.device, &u, nullptr, &bc_scratch_uview) == VK_SUCCESS) return true;
        bc_scratch_uview = VK_NULL_HANDLE;
        return false;
    };
    if (vkCreateImageView(dev.device, &vi, nullptr, &bc_scratch_view) != VK_SUCCESS || !uview() || !make_out()) {
        if (bc_scratch_view) vkDestroyImageView(dev.device, bc_scratch_view, nullptr);
        if (bc_scratch_uview) vkDestroyImageView(dev.device, bc_scratch_uview, nullptr);
        destroy_image(bc_scratch, bc_scratch_alloc);
        bc_scratch = VK_NULL_HANDLE, bc_scratch_view = VK_NULL_HANDLE, bc_scratch_uview = VK_NULL_HANDLE;
        return false;
    }
    bc_scratch_fresh = true;
    bc_have = true;
    return true;
}

bool bc_ready() {
    static int state = 0;
    if (state) return state > 0;
    state = -1;
    // (the Developer section's ASTC as RGBA8 row, or RX_VK_ASTC_RGBA8 for a run: no BC3, the AMD texture workaround)
    const char* rgba8 = getenv("RX_VK_ASTC_RGBA8");
    if (!astc_ready() || (rgba8 ? !env_value_off(rgba8) : opts.astc_rgba8 != 0) || !dev.features.textureCompressionBC) return false;
    bool bc7 = bc7_enabled();
    VkFormat bc_format = bc7 ? VK_FORMAT_BC7_UNORM_BLOCK : VK_FORMAT_BC3_UNORM_BLOCK;
    VkFormatProperties fp{};
    vkGetPhysicalDeviceFormatProperties(dev.physical, bc_format, &fp);
    if (bc7 && !(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) {
        // (this GPU has BC but not BC7: the texture is BC3, not RGBA8)
        bc7 = false, bc7_ok = false;
        bc_format = VK_FORMAT_BC3_UNORM_BLOCK;
        vkGetPhysicalDeviceFormatProperties(dev.physical, bc_format, &fp);
    }
    if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) return false;
    const VkDescriptorSetLayoutBinding b[2] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    li.bindingCount = 2;
    li.pBindings = b;
    if (vkCreateDescriptorSetLayout(dev.device, &li, nullptr, &bc_set) != VK_SUCCESS) return false;
    const VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(BcPush)};
    VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pi.setLayoutCount = 1;
    pi.pSetLayouts = &bc_set;
    pi.pushConstantRangeCount = 1;
    pi.pPushConstantRanges = &pr;
    if (vkCreatePipelineLayout(dev.device, &pi, nullptr, &bc_layout) != VK_SUCCESS) return false;
    auto make_pipe = [&](const uint32_t* code, size_t bytes, VkPipeline& pipe) {
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize = bytes;
        mi.pCode = code;
        VkShaderModule m = VK_NULL_HANDLE;
        IntelDriverGate gate;
        if (extern_guarded_shader_module(&mi, &m) != VK_SUCCESS) return false;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = m;
        ci.stage.pName = "main";
        ci.layout = bc_layout;
        const VkResult r = extern_guarded_compute(VK_NULL_HANDLE, &ci, &pipe);
        vkDestroyShaderModule(dev.device, m, nullptr);
        return r == VK_SUCCESS;
    };
    if (!make_pipe(BUILTIN_SPV_ARGS(BC_ENCODER_COMP_SPV), bc_pipe)) return false;
    if (bc7 && !make_pipe(BUILTIN_SPV_ARGS(BC7_ENCODER_COMP_SPV), bc7_pipe)) {
        // (the BC7 pipeline could not be made: BC3, not RGBA8. The next bc7_enabled() answers false too, so the encoders
        // and the textures made from now on take bc_pipe)
        bc7_ok = false, bc7 = false;
    }
    state = 1;
    logf("vk: big ASTC textures are kept as %s (re-encoded on the GPU; ASTC as RGBA8 or RX_VK_ASTC_RGBA8=1: as RGBA8)", bc7 ? "BC7" : "BC3");
    return true;
}

/// (longshot-amd) the second scratch (see bc_scratch2; bc_mu held)
bool bc_scratch2_make() {
    VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = VK_FORMAT_R8G8B8A8_UNORM;
    ii.extent = {kBcDim, kBcDim, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = bc_layers();
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    static const bool pool = env_on("RX_VK_BC_POOL");
    if (!create_image(ii, bc_scratch2, bc_scratch2_alloc, !pool)) return false;
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = bc_scratch2;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    vi.format = VK_FORMAT_R8G8B8A8_UNORM;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, bc_layers()};
    if (vkCreateImageView(dev.device, &vi, nullptr, &bc_scratch2_view) != VK_SUCCESS) {
        destroy_image(bc_scratch2, bc_scratch2_alloc);
        bc_scratch2 = VK_NULL_HANDLE, bc_scratch2_view = VK_NULL_HANDLE;
        return false;
    }
    bc_scratch2_fresh = true;
    return true;
}

/// (longshot-amd) scratch [0, w) x [0, h), layers [0, n), blitted (linear) into scratch2 at ow x oh, then encoded from there
void bc_encode_resized(VkCommandBuffer cmd, uint32_t w, uint32_t h, uint32_t ow, uint32_t oh, uint32_t n, Texture& dst,
                       uint32_t level, uint32_t layer);

/// Encodes scratch layers [0, n) (a w x h region at its corner) and copies the blocks into dst's level and layers
void bc_encode_into(VkCommandBuffer cmd, uint32_t w, uint32_t h, uint32_t n, Texture& dst, uint32_t level,
                    uint32_t layer, int dx, int dy, VkImageView from = VK_NULL_HANDLE) {
    full_barrier(cmd);
    // (the image's own format says which encoder: BC7 Longshot's, BC3 and BC1 Eden's, bc3 0 for BC1's 8-byte blocks)
    const VkFormat kept = linear_twin(dst.format);
    const bool to_bc1 = kept == VK_FORMAT_BC1_RGBA_UNORM_BLOCK, to_bc7 = kept == VK_FORMAT_BC7_UNORM_BLOCK && bc7_pipe;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, to_bc7 ? bc7_pipe : bc_pipe);
    VkDescriptorImageInfo ii{VK_NULL_HANDLE, from ? from : bc_scratch_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorBufferInfo bi{bc_out, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet wr[2]{{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
    wr[0].dstBinding = 0, wr[0].descriptorCount = 1, wr[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    wr[0].pImageInfo = &ii;
    wr[1].dstBinding = 1, wr[1].descriptorCount = 1, wr[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    wr[1].pBufferInfo = &bi;
    vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bc_layout, 0, 2, wr);
    descriptors_disturbed();
    const BcPush pc{(w + 3) / 4, (h + 3) / 4, w, h, to_bc1 ? 0u : 1u, 0};
    vkCmdPushConstants(cmd, bc_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cmd, (pc.blocks_x + 7) / 8, (pc.blocks_y + 7) / 8, n);
    full_barrier(cmd);
    // (Longshot #2015, ed602b94) the buffer's rows and layers given in whole blocks, as the encoder wrote them: left at 0, the
    // driver worked the layers' pitch out from the extent, and a level not a multiple of 4 (the terrain's 1365 x 1365 material
    // arrays) came out wrong after a run's first layer on AMD's Windows driver: Hyrule Field's ground in a grid of dark lines
    const VkBufferImageCopy c{0, pc.blocks_x * 4, pc.blocks_y * 4, {VK_IMAGE_ASPECT_COLOR_BIT, level, layer, n}, {dx, dy, 0}, {w, h, 1}};
    vkCmdCopyBufferToImage(cmd, bc_out, dst.image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
    full_barrier(cmd);   // (the scratch and the buffer are the next part's)
}

void bc_encode_resized(VkCommandBuffer cmd, uint32_t w, uint32_t h, uint32_t ow, uint32_t oh, uint32_t n, Texture& dst,
                       uint32_t level, uint32_t layer) {
    full_barrier(cmd);
    VkImageBlit bl{};
    bl.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, n};
    bl.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, n};
    bl.srcOffsets[1] = {(int32_t)w, (int32_t)h, 1};
    bl.dstOffsets[1] = {(int32_t)ow, (int32_t)oh, 1};
    vkCmdBlitImage(cmd, bc_scratch, VK_IMAGE_LAYOUT_GENERAL, bc_scratch2, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, VK_FILTER_LINEAR);
    bc_encode_into(cmd, ow, oh, n, dst, level, layer, 0, 0, bc_scratch2_view);
}

/// The scratch for the upload recording now: made if it is not there, and its layout set (false: it could not be made).
/// resized: the second scratch too (longshot-amd)
bool bc_scratch_layout(VkCommandBuffer cmd, bool resized = false) {
    {
        std::lock_guard lk(bc_mu);
        if (!bc_have && !bc_scratch_make()) return false;
        if (resized && !bc_scratch2 && !bc_scratch2_make()) return false;
        bc_used_at = std::chrono::steady_clock::now();
        bc_last_value = rec_value;
    }
    // (a segment's worker: a fresh scratch's layout change in queue order, as a new image's)
    InitRedirect redirect((bc_scratch2_fresh && bc_scratch2) || bc_scratch_fresh);
    if (redirect.to) cmd = upload_cmd();
    if (bc_scratch2_fresh && bc_scratch2) {   // (longshot-amd: the second scratch, once made)
        bc_scratch2_fresh = false;
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.srcStageMask = b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = bc_scratch2;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, bc_layers()};
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.imageMemoryBarrierCount = 1;
        di.pImageMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cmd, &di);
    }
    if (!bc_scratch_fresh) return true;
    bc_scratch_fresh = false;
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = bc_scratch;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, bc_layers()};
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &di);
    return true;
}
/// (every present: the scratch unused for RX_VK_BC_IDLE_S seconds goes with the images the GPU is done with)
void bc_scratch_idle() {
    if (!bc_have.load(std::memory_order_relaxed) || !bc_idle_s()) return;
    std::lock_guard lk(bc_mu);
    if (!bc_have || std::chrono::steady_clock::now() - bc_used_at < std::chrono::seconds(bc_idle_s())) return;
    Dead d{bc_last_value, bc_scratch, bc_scratch_alloc, {bc_scratch_view}, {}};
    if (bc_scratch_uview) d.views.push_back(bc_scratch_uview);
    d.buffer = bc_out, d.buffer_alloc = bc_out_alloc;
    dead.push_back(std::move(d));
    bc_scratch = VK_NULL_HANDLE, bc_scratch_alloc = nullptr, bc_scratch_view = VK_NULL_HANDLE, bc_scratch_uview = VK_NULL_HANDLE,
    bc_out = VK_NULL_HANDLE, bc_out_alloc = nullptr;
    bc_have = false, bc_scratch_fresh = false;
    const bool second = bc_scratch2 != VK_NULL_HANDLE;
    if (second) {   // (longshot-amd: the second scratch, 128 MB, with it)
        dead.push_back(Dead{bc_last_value, bc_scratch2, bc_scratch2_alloc, {bc_scratch2_view}, {}});
        bc_scratch2 = VK_NULL_HANDLE, bc_scratch2_alloc = nullptr, bc_scratch2_view = VK_NULL_HANDLE, bc_scratch2_fresh = false;
    }
    logf("vk: the BC3 scratch (%s) unused for %u s: given back", second ? "288 MB, both" : "160 MB", bc_idle_s());
}

/// The storage view of one level (every layer) the ASTC decoder writes: R8G8B8A8_UINT for the exact decoder (#2314), which
/// stores its bytes as they are (a UNORM store of n / 255 is exact only where the GPU rounds to nearest); UNORM otherwise.
/// The decoded textures are MUTABLE_FORMAT, and storage use of R8G8B8A8_UINT is mandatory
VkImageView astc_target_view(Texture* tex, uint32_t level) {
    const uint64_t key = mix(astc_exact_on ? 0xA57E : 0xA57C, level);
    return cached_image_view(tex, key, [&](VkResult* result) {
        return make_view(tex, VK_IMAGE_VIEW_TYPE_2D_ARRAY, astc_exact_on ? VK_FORMAT_R8G8B8A8_UINT : VK_FORMAT_R8G8B8A8_UNORM,
                         VK_IMAGE_ASPECT_COLOR_BIT,
                         level, 1, 0, tex->layers, {}, VK_IMAGE_USAGE_STORAGE_BIT, result);
    });
}

// ---- uploads ----
struct LevelGeo {
    uint64_t offset;            // from the storage's start
    uint32_t w, h, d;           // texels
    uint32_t tw, th, td;        // blocks
    unsigned tile_h, tile_d;    // block height / depth (log2 GOBs)
    uint64_t swizzled;          // bytes of one layer of it in the storage
};
LevelGeo level_geo(const Texture& tex, uint32_t level) {   // (level: the image's; the storage's is level + skip)
    LevelGeo g{};
    const uint32_t gl = level + tex.skip;
    g.offset = host->tex_level_offset(&tex.d, gl);
    const uint32_t w0 = std::max(1u, tex.d.width);
    const uint32_t h0 = tex.type == VK_IMAGE_TYPE_1D ? 1 : std::max(1u, tex.d.height);
    const uint32_t d0 = tex.type == VK_IMAGE_TYPE_3D ? std::max(1u, tex.d.depth) : 1;
    g.w = std::max(1u, w0 >> gl);
    g.h = std::max(1u, h0 >> gl);
    g.d = std::max(1u, d0 >> gl);
    g.tw = (g.w + tex.block_w - 1) / tex.block_w;
    g.th = (g.h + tex.block_h - 1) / tex.block_h;
    g.td = g.d;
    host->tex_level_tiles(&tex.d, gl, &g.tile_h, &g.tile_d);
    const uint64_t gobs_x = ((uint64_t)g.tw * tex.bpb + 63) / 64;
    const uint64_t rows_y = (g.th + (8ull << g.tile_h) - 1) >> (3 + g.tile_h);
    const uint64_t slices = (g.td + (1ull << g.tile_d) - 1) >> g.tile_d;
    g.swizzled = gobs_x * rows_y * slices * (512ull << (g.tile_h + g.tile_d));
    return g;
}

/// The guest bytes [gpu, gpu + n) in host memory: in place when contiguous, else copied into scratch
const uint8_t* guest_bytes(uint64_t gpu, uint64_t n, std::vector<uint8_t>& scratch) {
    uint64_t avail = 0;
    const uint8_t* p = host->gpu_ptr(gpu, &avail);
    // (below 1 TB the GPU address is the guest's: the storage as it was at the submit being replayed, where the game has
    // rewritten it since (vk_memory.cpp, "texture storage in the capture"))
    if (p && avail >= n) return gpu < (1ull << 40) ? memory_as_submitted(gpu, p, n, scratch) : p;
    if (n >= (32u << 20)) {   // (a big sparse texture's pages, gathered on several threads: the course maps' 349 MB)
        scratch.resize(n);
        const uint32_t nt = std::clamp(std::thread::hardware_concurrency() / 2, 1u, 6u);
        const uint64_t per = ((n + nt - 1) / nt + 0xFFFF) & ~0xFFFFull;
        std::vector<std::thread> pool;
        auto part = [&](uint32_t t) {
            const uint64_t a = (uint64_t)t * per, b = std::min(n, a + per);
            for (uint64_t at = a; at < b; at += 0x10000)
                if (!host->gpu_read(gpu + at, scratch.data() + at, std::min<uint64_t>(0x10000, b - at)))
                    std::memset(scratch.data() + at, 0, std::min<uint64_t>(0x10000, b - at));
        };
        for (uint32_t t = 1; t < nt; t++) pool.emplace_back([&part, t] { helper_thread_start(), part(t); });
        part(0);
        for (std::thread& t : pool) t.join();
        return scratch.data();
    }
    scratch.assign(n, 0);
    if (!host->gpu_read(gpu, scratch.data(), n)) {
        for (uint64_t at = 0; at < n; at += 0x10000) host->gpu_read(gpu + at, scratch.data() + at, std::min<uint64_t>(0x10000, n - at));
    }
    return scratch.data();
}

/// The alpha an RGB format widened to RGBA gets: one in the format's own encoding (by component size alone, SNORM8 read
/// -0.008, UNORM16 0.23 and the integer formats 255, 15360 or 0x3F800000)
uint32_t widen_alpha(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R8G8B8_SNORM: return 0x7F;
    case VK_FORMAT_R8G8B8_UINT: case VK_FORMAT_R8G8B8_SINT: case VK_FORMAT_R16G16B16_UINT:
    case VK_FORMAT_R16G16B16_SINT: case VK_FORMAT_R32G32B32_UINT: case VK_FORMAT_R32G32B32_SINT: return 1;
    case VK_FORMAT_R16G16B16_SFLOAT: return 0x3C00;
    case VK_FORMAT_R16G16B16_UNORM: return 0xFFFF;
    case VK_FORMAT_R16G16B16_SNORM: return 0x7FFF;
    case VK_FORMAT_R32G32B32_SFLOAT: return 0x3F800000;
    default: return 0xFF;
    }
}
void widen_rows(uint8_t* dst, const uint8_t* src, size_t texels, int from, int to, uint32_t alpha) {
    const int n = to - from;
    for (size_t i = 0; i < texels; i++) {
        std::memcpy(dst + i * to, src + i * from, from);
        std::memcpy(dst + i * to + from, &alpha, n);   // (little endian: the low n bytes)
    }
}

/// Byte ranges of a texture's storage, from its start (what the CPU wrote since its last upload)
using Ranges = std::vector<std::pair<uint64_t, uint64_t>>;
bool overlaps(const Ranges* dirty, uint64_t a, uint64_t b) {
    if (!dirty) return true;
    for (const auto& r : *dirty)
        if (r.first < b && a < r.second) return true;
    return false;
}

/// The view of one level the ASTC decoder writes: every layer, or one (layer); its format as astc_target_view's
VkImageView astc_level_view(Texture* tex, uint32_t level, uint32_t layer) {
    if (layer == ~0u) return astc_target_view(tex, level);
    const uint64_t key = mix(mix(astc_exact_on ? 0xA57F : 0xA57D, level), layer);
    return cached_image_view(tex, key, [&](VkResult* result) {
        return make_view(tex, VK_IMAGE_VIEW_TYPE_2D_ARRAY, astc_exact_on ? VK_FORMAT_R8G8B8A8_UINT : VK_FORMAT_R8G8B8A8_UNORM,
                         VK_IMAGE_ASPECT_COLOR_BIT,
                         level, 1, layer, 1, {}, VK_IMAGE_USAGE_STORAGE_BIT, result);
    });
}

/// ASTC decoded on the GPU (Eden's decoder): the layers dirty overlaps (all of them without dirty), each layer's
/// levels from the first one the image keeps (a texture that leaves out its top levels stages only the tail of
/// every layer's chain: Eden's AssembleInto does the same)
/// (longshot) why the last upload_astc_gpu on this thread failed, for the log of a BC3 image left to be tried again
thread_local const char* astc_fail = nullptr;

bool upload_astc_gpu(Texture& tex, uint64_t total, const Ranges* dirty) {
#ifdef TRACY_ENABLE
    HT_SCOPE("texture upload_astc_gpu");
#endif
    astc_fail = nullptr;
    if (tex.type != VK_IMAGE_TYPE_2D || tex.samples != VK_SAMPLE_COUNT_1_BIT || !astc_ready()) {
        astc_fail = "not a 2D image the GPU decoder takes";
        return false;
    }
    const uint64_t layer_size = tex.layers > 1 ? tex.L.layer_size : std::max<uint64_t>(tex.L.layer_size, total);
    const uint64_t tail0 = level_geo(tex, 0).offset;
    if (!layer_size || tail0 >= layer_size || (tail0 & 15) || (layer_size & 15)) {
        astc_fail = "its layout";
        return false;
    }
    const uint64_t tail = layer_size - tail0;
    std::vector<uint32_t> layers;
    for (uint32_t layer = 0; layer < tex.layers; layer++)
        if (overlaps(dirty, (uint64_t)layer * layer_size + tail0, (uint64_t)(layer + 1) * layer_size)) layers.push_back(layer);
    if (layers.empty()) return true;
    const uint64_t alignment = std::max<uint64_t>(256, dev.props.limits.minStorageBufferOffsetAlignment);
    if (tail > UINT32_MAX - alignment || layers.size() > UINT64_MAX / (tail + alignment)) {
        astc_fail = "layer stride too large";
        return false;
    }
    const uint64_t limit = dev.props.limits.maxStorageBufferRange;
    // (2026-11-22, base PS5: the camera-turn hitches) the ASTC blocks read by the decoder where they are, in the texture's imported
    // pool, as the big unswizzles already are (upload_unswizzle_gpu): no copy into staging. klog_82's turns: "ASTC on the GPU 219
    // (96.6 MB, 25 ms)", most of it that memcpy on the replay thread. Only when every layer lies whole inside the storage, one pool
    // holds all of it, no capture keeps a copy of it, and each level's start (and the layer stride) meets the storage alignment;
    // else staged as before. RX_VK_ASTC_DIRECT=0: always staged
    static const bool astc_direct_on = !getenv("RX_VK_ASTC_DIRECT") || env_on("RX_VK_ASTC_DIRECT");
    // (2026-12-02, ASTC_NO_IMPORT) Only read ASTC blocks in place if the pool is ALREADY imported; never trigger a
    // synchronous 3-30.5 ms import_pool() + [ps5] guest commit for a one-time-decoded 80-400 KB ASTC texture (78.log:
    // 5,376 imports = 2,112 ms + pinned direct RAM). Staging memcpy takes ~0.02 ms. RX_VK_ASTC_DIRECT_IMPORT=1: old behavior.
    static const bool astc_direct_import = env_on("RX_VK_ASTC_DIRECT_IMPORT");
    const uint64_t sb_align = std::max<uint64_t>(dev.props.limits.minStorageBufferOffsetAlignment, 4);
    BufferRef direct{};
    if (astc_direct_on && (uint64_t)tex.layers * layer_size <= total && !(tex.gpu < (1ull << 40) && memory_has_shadow(tex.gpu, total)) &&
        layer_size % sb_align == 0 && layer_size <= UINT32_MAX) {
        const uint64_t span_bytes = (uint64_t)tex.layers * layer_size;
        // (ASTC_NO_IMPORT: small < 4 MB ASTC textures skip synchronous pool import; giant >= 4 MB arrays like the 57.8 MB
        // 90-layer terrain array in 82.log L993 import once (~5 ms) instead of 39.4 ms CPU staging memcpy + flush!)
        direct = (astc_direct_import || span_bytes >= (4u << 20)) ? gpu_buffer(tex.gpu, span_bytes)
                                                                  : gpu_buffer_if_imported(tex.gpu, span_bytes);
        for (uint32_t level = 0; direct && level < tex.levels; ++level) {
            const LevelGeo g = level_geo(tex, level);
            const uint64_t off = g.offset - tail0;
            if (off >= tail || !g.swizzled || g.swizzled > tail - off || (direct.offset + tail0 + off) % sb_align) direct = {};
        }
    }
    const uint64_t stride = direct ? layer_size : (tail + alignment - 1) & ~(alignment - 1);
    const uint64_t staged = (layers.size() - 1) * stride + tail;
    Staging s{};
    if (direct) {
        s.buffer = direct.buffer, s.offset = direct.offset + tail0;   // (s.data unused: no repack happens, every level is aligned)
        static std::atomic<int64_t> st_direct{0}, st_direct_mb{0};
        const int64_t k = st_direct.fetch_add(1, std::memory_order_relaxed) + 1;
        st_direct_mb.fetch_add((int64_t)(staged >> 20), std::memory_order_relaxed);
        if (k <= 4 || k % 2000 == 0)
            logf("vk: ASTC blocks read in place by the GPU decoder: %lld textures, %lld MB not copied so far (RX_VK_ASTC_DIRECT)",
                 (long long)k, (long long)st_direct_mb.load());
    } else {
        s = staging(staged, alignment);
        if (!s.buffer) {
            astc_fail = "no staging memory for its ASTC blocks";
            return false;
        }
        std::vector<uint8_t> scratch;
        for (size_t k = 0; k < layers.size(); k++) {
            const uint64_t at = (uint64_t)layers[k] * layer_size + tail0;
            const uint64_t n = at < total ? std::min(tail, total - at) : 0;
            uint8_t* dest = s.data + k * stride;
            if (n) std::memcpy(dest, guest_bytes(tex.gpu + at, n, scratch), n);
            if (n < tail) std::memset(dest + n, 0, tail - n);
        }
        flush_mapped_range(s.allocation, s.offset, staged);   // (encoded blocks read by the GPU decoder, not necessarily coherent)
    }
    st_bytes += (int64_t)staged;
    VkCommandBuffer cmd = upload_cmd();
    if (tex.bc) {
        if (!bc_scratch_layout(cmd, tex.bc_resized)) {
            astc_fail = "no memory for the BC3 scratch";
            return false;
        }
    }
    for (uint32_t level = 0; level < tex.levels; ++level) {
        const LevelGeo g = level_geo(tex, level);
        const uint64_t off = g.offset - tail0;
        if (off >= tail || !g.swizzled) {
            astc_fail = "invalid mip range";
            return false;
        }
        const uint64_t bytes = std::min(g.swizzled, tail - off);
        if (bytes > limit) {
            astc_fail = "mip exceeds storage buffer limit";
            return false;
        }
        const uint64_t max_layers = std::min<uint64_t>(dev.props.limits.maxComputeWorkGroupCount[2],
                                                      1 + (limit - bytes) / stride);
        const bool all = !tex.bc && layers.size() == tex.layers && layers.size() <= max_layers;
        const bool repack = !direct && (off % dev.props.limits.minStorageBufferOffsetAlignment != 0 || bytes < g.swizzled);
        AstcPush pc{};
        pc.block_dims[0] = tex.block_w;
        pc.block_dims[1] = tex.block_h;
        pc.layer_stride = (uint32_t)stride;
        pc.blocks_x = g.tw;
        pc.blocks_y = g.th;
        pc.x_shift = 9 + g.tile_h + g.tile_d;
        pc.block_size = ((g.tw * 16 + 63) >> 6) << pc.x_shift;
        pc.block_height = g.tile_h;
        pc.block_height_mask = (1u << g.tile_h) - 1;
        pc.native_tiling = 1;
        pc.srgb = astc_nvn_srgb(tex.nvn_format) ? 1u : 0u;   // (#2314; the decoders before it don't read it)
        for (size_t k0 = 0; k0 < layers.size();) {
            const uint32_t run = tex.bc ? bc_layers() : all ? tex.layers : 1;
            size_t k1 = k0 + 1;
            while (!repack && k1 < layers.size() && k1 - k0 < run && k1 - k0 < max_layers &&
                   layers[k1] == layers[k1 - 1] + 1) ++k1;
            const uint32_t n = (uint32_t)(k1 - k0);
            const uint64_t from = (direct ? (uint64_t)layers[k0] : (uint64_t)k0) * stride + off;
            VkDescriptorBufferInfo bi{s.buffer, s.offset + from, (n - 1) * stride + bytes};
            if (repack) {
                const Staging mip = staging(bytes, alignment);
                if (!mip.buffer) {
                    astc_fail = "no aligned staging for mip";
                    return false;
                }
                std::memcpy(mip.data, s.data + from, bytes);
                flush_mapped_range(mip.allocation, mip.offset, bytes);
                bi = {mip.buffer, mip.offset, bytes};
            }
            // (a BC texture's scratch: the exact decoder writes its UINT view, the encoder reads its UNORM one)
            const VkImageView view = tex.bc ? (astc_exact_on ? bc_scratch_uview : bc_scratch_view) :
                astc_level_view(&tex, level, n == tex.layers ? ~0u : layers[k0]);
            if (!view) {
                astc_fail = "no view of a level";
                return false;
            }
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, astc_pipe);
            VkDescriptorImageInfo ii{VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet w[2]{{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
            w[0].dstBinding = 0, w[0].descriptorCount = 1, w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[0].pBufferInfo = &bi;
            w[1].dstBinding = 1, w[1].descriptorCount = 1, w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            w[1].pImageInfo = &ii;
            vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, astc_layout, 0, 2, w);
            vkCmdPushConstants(cmd, astc_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            descriptors_disturbed();   // (Longshot #2949 port: the draw path's push-constant cache forgets its last push)
            vkCmdDispatch(cmd, (g.tw + 7) / 8, (g.th + 7) / 8, n);
            if (tex.bc) {
                const uint32_t iw = std::max(1u, tex.width >> level), ih = std::max(1u, tex.height >> level);
                if (tex.bc_resized) bc_encode_resized(cmd, g.w, g.h, iw, ih, n, tex, level, layers[k0]);
                else bc_encode_into(cmd, iw, ih, n, tex, level, layers[k0], 0, 0);
            }
            k0 = k1;
        }
    }
    st_astc++;
    return true;
}

// ---- big block-linear textures unswizzled on the GPU (Eden's block_linear_unswizzle_2d.comp, GPL, with the Switch
// 2 tiling): the shader reads the storage where it is, in its imported pool, and writes the image. The course maps
// the title loads at each scene change (six of 349 MB) were copied into staging and unswizzled on the CPU: ~200 ms
// of the replay thread. RX_VK_GPU_UNSWIZZLE=0: on the CPU. ----
struct UnswizzlePush {
    uint32_t origin[3], pad0;
    int32_t destination[3];
    uint32_t bytes_per_block_log2, layer_stride, block_size, x_shift, block_height, block_height_mask, native_tiling;
};
VkDescriptorSetLayout unsw_set = VK_NULL_HANDLE;
VkPipelineLayout unsw_layout = VK_NULL_HANDLE;
VkPipeline unsw_pipe = VK_NULL_HANDLE;
bool unswizzle_ready() {
    static int state = 0;
    if (state) return state > 0;
    state = -1;
    if (!dev.push_descriptor || !vkCmdPushDescriptorSetKHR) return false;
    if (getenv("RX_VK_GPU_UNSWIZZLE") && !atoi(getenv("RX_VK_GPU_UNSWIZZLE"))) return false;
    const VkDescriptorSetLayoutBinding b[2] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    li.bindingCount = 2;
    li.pBindings = b;
    if (vkCreateDescriptorSetLayout(dev.device, &li, nullptr, &unsw_set) != VK_SUCCESS) return false;
    const VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(UnswizzlePush)};
    VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pi.setLayoutCount = 1;
    pi.pSetLayouts = &unsw_set;
    pi.pushConstantRangeCount = 1;
    pi.pPushConstantRanges = &pr;
    if (vkCreatePipelineLayout(dev.device, &pi, nullptr, &unsw_layout) != VK_SUCCESS) return false;
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    const auto spv = BUILTIN_SPV(BLOCK_LINEAR_UNSWIZZLE_2D_COMP_SPV);
    mi.codeSize = spv.size;
    mi.pCode = spv.code;
    VkShaderModule m = VK_NULL_HANDLE;
    IntelDriverGate gate;
    if (extern_guarded_shader_module(&mi, &m) != VK_SUCCESS) return false;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = m;
    ci.stage.pName = "main";
    ci.layout = unsw_layout;
    const VkResult r = extern_guarded_compute(VK_NULL_HANDLE, &ci, &unsw_pipe);
    vkDestroyShaderModule(dev.device, m, nullptr);
    if (r != VK_SUCCESS) return false;
    state = 1;
    logf("vk: big block-linear textures are unswizzled on the GPU from their pools (RX_VK_GPU_UNSWIZZLE=0: the CPU)");
    return true;
}

namespace {   // (DS1, upstream #2705: the depth/stencil layouts' barriers)
void emit_layout_barrier(VkCommandBuffer cmd, Texture* tex, VkImageLayout old_l, VkImageLayout new_l, bool discard) {
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    switch (old_l) {
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
        b.srcStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        b.srcAccessMask = discard ? 0 : VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        break;
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
        b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b.srcAccessMask = 0;
        break;
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
        b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        b.srcAccessMask = 0;
        break;
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
        b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        b.srcAccessMask = discard ? 0 : VK_ACCESS_2_TRANSFER_WRITE_BIT;
        break;
    case VK_IMAGE_LAYOUT_UNDEFINED:
        b.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
        b.srcAccessMask = 0;
        break;
    default:
        b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.srcAccessMask = discard ? 0 : VK_ACCESS_2_MEMORY_WRITE_BIT;
        break;
    }
    switch (new_l) {
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
        b.dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        b.dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        break;
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
        b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b.dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        break;
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
        b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        b.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        break;
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
        b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        b.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        break;
    default:
        b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        break;
    }
    b.oldLayout = discard ? VK_IMAGE_LAYOUT_UNDEFINED : old_l;
    b.newLayout = new_l;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = tex->image;
    b.subresourceRange = {tex->aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &di);
}

// Brackets layout transitions recorded onto the upload command buffer (which runs before r.cmd on the GPU): if r.cmd already
// recorded transitions for tex in this recording, transition from layout_before_cmd and restore layout_before_cmd on exit
// while leaving tex->layout (r.cmd's tail layout) unchanged. Nothing with the switch off.
struct UploadLayoutGuard {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    Texture* tex = nullptr;
    VkImageLayout restore = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout cur = VK_IMAGE_LAYOUT_UNDEFINED;
    bool active = false;
    bool entered = false;
    UploadLayoutGuard() = default;
    UploadLayoutGuard(VkCommandBuffer c, Texture* t, VkImageLayout want, bool discard) { begin(c, t, want, discard); }
    void begin(VkCommandBuffer c, Texture* t, VkImageLayout want, bool discard) {
        if (!ds_tracked(t) || !t->image) return;
        if (entered) {
            if (active && cur != want) {
                emit_layout_barrier(cmd, tex, cur, want, false);
                cur = want;
            } else if (!active && t->layout != want) {
                emit_layout_barrier(c, t, t->layout, want, false);
                t->layout = want;
            }
            return;
        }
        entered = true;
        cmd = c, tex = t;
        if (t->layout_cmd_rec != up_rec_id) {
            if (t->layout != want || discard) {
                emit_layout_barrier(c, t, t->layout, want, discard);
                t->layout = want;
            }
            return;
        }
        active = true;
        restore = t->layout_before_cmd;
        cur = restore;
        if (cur != want || discard) {
            emit_layout_barrier(c, t, cur, want, discard);
            cur = want;
        }
    }
    ~UploadLayoutGuard() {
        if (active && cur != restore)
            emit_layout_barrier(cmd, tex, cur, restore, false);
    }
    UploadLayoutGuard(const UploadLayoutGuard&) = delete;
    UploadLayoutGuard& operator=(const UploadLayoutGuard&) = delete;
};
}  // namespace (DS1)

/// The whole texture (every level and layer dirty overlaps) unswizzled on the GPU; false: not a texture for it
bool upload_unswizzle_gpu(Texture& tex, uint64_t total, const Ranges* dirty) {
    if (tex.type != VK_IMAGE_TYPE_2D || tex.astc || tex.bc || !(tex.usage & VK_IMAGE_USAGE_STORAGE_BIT) ||
        is_bc(tex.format) || is_astc(tex.format) || is_depth_format(tex.format) || nvn_tex_is_linear(&tex.d))
        return false;
    // (2026-12-02: lowered 8 MB -> 4 MB so 1746x982 NVN 0xa 6.9 MB also runs on GPU instead of 76.6 ms CPU)
    if (total < (4u << 20) || tex.block_w != 1 || tex.block_h != 1) return false;
    int widen_from = 0;
    widened(tex.d.format ? vk_format(tex.nvn_format).format : tex.format, &widen_from);
    if (widen_from) return false;
    VkFormat vf;
    switch (tex.bpb) {
    case 1: vf = VK_FORMAT_R8_UINT; break;
    case 2: vf = VK_FORMAT_R16_UINT; break;
    case 4: vf = VK_FORMAT_R32_UINT; break;
    case 8: vf = VK_FORMAT_R32G32_UINT; break;
    case 16: vf = VK_FORMAT_R32G32B32A32_UINT; break;
    default: return false;
    }
    if (!unswizzle_ready()) return false;
    // (longshot #3259) Below RX_VK_UNSWIZZLE_IMPORT_MB (0 on PS5 because CPU unswizzle of 6.9 MB took 76.6 ms on Zen 2
    // and RX_VK_DEAD_IMPORTS retires idle imports; 64 MB on PC), skip GPU unswizzle when the pool is not yet imported.
    static const uint64_t import_below = [] {
        const char* e = getenv("RX_VK_UNSWIZZLE_IMPORT_MB");
#ifdef __PROSPERO__
        return (uint64_t)(e ? std::max(0, atoi(e)) : 0) << 20;
#else
        return (uint64_t)(e ? std::max(0, atoi(e)) : 64) << 20;
#endif
    }();
    if (total < import_below && tex.gpu < (1ull << 40) && !memory_guest_imported(tex.gpu, tex.gpu + total)) {
        static std::atomic<int> logged{0};
        if (logged++ < 20)
            logf("vk: unswizzle on the CPU, pool not imported: %ux%u x%u NVN %#x, %.1f MB", tex.width, tex.height, tex.layers,
                 tex.nvn_format, total / 1048576.0);
        return false;
    }
    const BufferRef src = gpu_buffer(tex.gpu, total);
    const uint64_t align = std::max<uint64_t>(dev.props.limits.minStorageBufferOffsetAlignment, 16);
    if (!src || (src.offset % align)) return false;
    for (uint32_t level = 0; level < tex.levels; level++) {   // (every level must be possible before any is done)
        const LevelGeo g = level_geo(tex, level);
        if (g.td != 1 || g.tile_d || (g.offset % align) || g.offset >= total) return false;
        // (the shader reads whole GOB-block rows: a level whose last one runs past the storage, which the CPU path
        // reads from a zero-padded copy, would read past the pool and fault the device)
        if (!tex.layers || !g.swizzled || g.swizzled > total - g.offset ||
            (tex.layers > 1 && tex.L.layer_size > (total - g.offset - g.swizzled) / (tex.layers - 1))) return false;
        const uint64_t range = (tex.layers - 1ull) * tex.L.layer_size + g.swizzled;
        if (range > dev.props.limits.maxStorageBufferRange || range > src.size || g.offset > src.size - range ||
            tex.layers > dev.props.limits.maxComputeWorkGroupCount[2]) return false;
    }
    VkCommandBuffer cmd = upload_cmd();
    full_barrier(cmd);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, unsw_pipe);
    for (uint32_t level = 0; level < tex.levels; level++) {
        const LevelGeo g = level_geo(tex, level);
        bool any = false;
        for (uint32_t layer = 0; layer < tex.layers && !any; layer++)
            any = overlaps(dirty, g.offset + (uint64_t)layer * tex.L.layer_size,
                           g.offset + (uint64_t)layer * tex.L.layer_size + g.swizzled);
        if (!any) continue;
        const uint64_t key = mix(0x5B1Cu, mix(level, (uint64_t)vf));
        const VkImageView view = cached_image_view(&tex, key, [&](VkResult* result) {
            return make_view(&tex, VK_IMAGE_VIEW_TYPE_2D_ARRAY, vf, VK_IMAGE_ASPECT_COLOR_BIT, level, 1, 0,
                             tex.layers, {}, VK_IMAGE_USAGE_STORAGE_BIT, result);
        });
        if (!view) return false;
        UnswizzlePush pc{};
        pc.bytes_per_block_log2 = (uint32_t)std::countr_zero((uint32_t)tex.bpb);
        pc.layer_stride = (uint32_t)tex.L.layer_size;
        const uint32_t gobs_x = (uint32_t)(((uint64_t)g.tw * tex.bpb + 63) >> 6);
        pc.x_shift = 9 + g.tile_h;
        pc.block_size = gobs_x << pc.x_shift;
        pc.block_height = g.tile_h;
        pc.block_height_mask = (1u << g.tile_h) - 1;
        pc.native_tiling = 1;
        VkDescriptorBufferInfo bi{src.buffer, src.offset + g.offset, (tex.layers - 1ull) * tex.L.layer_size + g.swizzled};
        VkDescriptorImageInfo ii{VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w[2]{{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
        w[0].dstBinding = 0, w[0].descriptorCount = 1, w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[0].pBufferInfo = &bi;
        w[1].dstBinding = 1, w[1].descriptorCount = 1, w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w[1].pImageInfo = &ii;
        vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, unsw_layout, 0, 2, w);
        vkCmdPushConstants(cmd, unsw_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        checkpoint_mark(cmd, tex.gpu, 'g');
        vkCmdDispatch(cmd, (g.tw + 31) / 32, (g.th + 31) / 32, tex.layers);
        st_bytes += (int64_t)g.swizzled * tex.layers;
    }
    full_barrier(cmd);
    descriptors_disturbed();
    return true;
}

// ---- (2026-12-02, GPU_UNSWIZZLE_BC) Large native BC1-BC7 block-linear textures unswizzled on the GPU into bc_out
// (4 MB VRAM scratch) + vkCmdCopyBufferToImage in <= 4 MB strips. 78.log: 4096x4096 NVN 0x4b (87 ms), 2048x2048x3
// NVN 0x4d/0x50 (46-67 ms) = 633 ms of CPU freezes -> < 1 ms GPU dispatches, 0 extra VRAM. RX_VK_GPU_UNSWIZZLE_BC=0: off ----
struct UnswizzleBcPush {
    uint32_t bw, strip_h, y_start, layer_start, nlayers, bytes_per_block_log2;
    uint32_t layer_stride, block_size, x_shift, block_height, block_height_mask, native_tiling;
};
VkDescriptorSetLayout unsw_bc_set = VK_NULL_HANDLE;
VkPipelineLayout unsw_bc_layout = VK_NULL_HANDLE;
VkPipeline unsw_bc_pipe = VK_NULL_HANDLE;
bool unswizzle_bc_ready() {
    static int state = 0;
    if (state) return state > 0;
    state = -1;
    if (!dev.push_descriptor || !vkCmdPushDescriptorSetKHR) return false;
    if (getenv("RX_VK_GPU_UNSWIZZLE") && !atoi(getenv("RX_VK_GPU_UNSWIZZLE"))) return false;
    if (getenv("RX_VK_GPU_UNSWIZZLE_BC") && !atoi(getenv("RX_VK_GPU_UNSWIZZLE_BC"))) return false;
    const VkDescriptorSetLayoutBinding b[2] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    li.bindingCount = 2;
    li.pBindings = b;
    if (vkCreateDescriptorSetLayout(dev.device, &li, nullptr, &unsw_bc_set) != VK_SUCCESS) return false;
    const VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(UnswizzleBcPush)};
    VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pi.setLayoutCount = 1;
    pi.pSetLayouts = &unsw_bc_set;
    pi.pushConstantRangeCount = 1;
    pi.pPushConstantRanges = &pr;
    if (vkCreatePipelineLayout(dev.device, &pi, nullptr, &unsw_bc_layout) != VK_SUCCESS) return false;
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = sizeof(BLOCK_LINEAR_UNSWIZZLE_BC_COMP_SPV);
    mi.pCode = BLOCK_LINEAR_UNSWIZZLE_BC_COMP_SPV;
    VkShaderModule m = VK_NULL_HANDLE;
    IntelDriverGate gate;
    if (extern_guarded_shader_module(&mi, &m) != VK_SUCCESS) return false;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = m;
    ci.stage.pName = "main";
    ci.layout = unsw_bc_layout;
    const VkResult r = extern_guarded_compute(VK_NULL_HANDLE, &ci, &unsw_bc_pipe);
    vkDestroyShaderModule(dev.device, m, nullptr);
    if (r != VK_SUCCESS) return false;
    state = 1;
    logf("vk: big native BC block-linear textures are unswizzled on the GPU (RX_VK_GPU_UNSWIZZLE_BC=0: the CPU)");
    return true;
}
bool upload_unswizzle_bc_gpu(Texture& tex, uint64_t total, const Ranges* dirty) {
    if (tex.type != VK_IMAGE_TYPE_2D || tex.astc || tex.bc || tex.sparse || !is_bc(tex.format) || nvn_tex_is_linear(&tex.d))
        return false;
    if (total < (2u << 20) || tex.block_w != 4 || tex.block_h != 4 || (tex.bpb != 8 && tex.bpb != 16)) return false;
    if (!unswizzle_bc_ready()) return false;
    const uint64_t bc_out_bytes = (uint64_t)(kBcDim / 4) * (kBcDim / 4) * bc_layers() * 16;
    const uint64_t align = std::max<uint64_t>(dev.props.limits.minStorageBufferOffsetAlignment, 16);
    // (251.log L5956: calling gpu_buffer() on unimported 2-16 MB native BC arrays triggered 10-38 ms synchronous
    // import_pool + [ps5] guest commit stalls on camera turns. Read in place if already imported, else stage ~0.5 ms.)
    BufferRef src = total <= (16ull << 20) ? gpu_buffer_if_imported(tex.gpu, total) : gpu_buffer(tex.gpu, total);
    if (!src && total <= (16ull << 20)) {
        Staging st = staging(total, align);
        if (st.buffer) {
            std::vector<uint8_t> scratch;
            std::memcpy(st.data, guest_bytes(tex.gpu, total, scratch), (size_t)total);
            flush_mapped_range(st.allocation, st.offset, total);
            src = {st.buffer, st.offset, total};
        }
    }
    if (!src || (src.offset % align)) return false;
    for (uint32_t level = 0; level < tex.levels; level++) {
        const LevelGeo g = level_geo(tex, level);
        if (g.td != 1 || g.tile_d || (g.offset % align) || g.offset >= total) return false;
        if (!tex.layers || !g.swizzled || g.swizzled > total - g.offset ||
            (tex.layers > 1 && tex.L.layer_size > (total - g.offset - g.swizzled) / (tex.layers - 1))) return false;
        const uint64_t range = (tex.layers - 1ull) * tex.L.layer_size + g.swizzled;
        if (range > dev.props.limits.maxStorageBufferRange || range > src.size || g.offset > src.size - range ||
            tex.layers > dev.props.limits.maxComputeWorkGroupCount[2]) return false;
        if ((uint64_t)g.tw * (uint64_t)tex.bpb > bc_out_bytes) return false;
    }
    VkCommandBuffer cmd = upload_cmd();
    if (!bc_scratch_layout(cmd, false)) return false;
    const uint32_t bpb_log2 = tex.bpb == 8 ? 3u : 4u;
    for (uint32_t level = 0; level < tex.levels; level++) {
        const LevelGeo g = level_geo(tex, level);
        bool any = false;
        for (uint32_t layer = 0; layer < tex.layers && !any; layer++)
            any = overlaps(dirty, g.offset + (uint64_t)layer * tex.L.layer_size,
                           g.offset + (uint64_t)layer * tex.L.layer_size + g.swizzled);
        if (!any) continue;
        const uint64_t row_bytes = (uint64_t)g.tw * (uint64_t)tex.bpb;
        const uint64_t layer_bytes = row_bytes * g.th;
        const uint32_t gobs_x = (uint32_t)(((uint64_t)g.tw * tex.bpb + 63) >> 6);
        const uint32_t x_shift = 9 + g.tile_h;
        const uint32_t block_size = gobs_x << x_shift;
        VkDescriptorBufferInfo bi_in{src.buffer, src.offset + g.offset, (tex.layers - 1ull) * tex.L.layer_size + g.swizzled};
        VkDescriptorBufferInfo bi_out{bc_out, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w[2]{{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
        w[0].dstBinding = 0, w[0].descriptorCount = 1, w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, w[0].pBufferInfo = &bi_in;
        w[1].dstBinding = 1, w[1].descriptorCount = 1, w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, w[1].pBufferInfo = &bi_out;
        auto run_strip = [&](uint32_t y0, uint32_t sh, uint32_t l0, uint32_t nl) {
            full_barrier(cmd);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, unsw_bc_pipe);
            vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, unsw_bc_layout, 0, 2, w);
            UnswizzleBcPush pc{g.tw, sh, y0, l0, nl, bpb_log2, (uint32_t)tex.L.layer_size, block_size, x_shift,
                               g.tile_h, (1u << g.tile_h) - 1, 1u};
            vkCmdPushConstants(cmd, unsw_bc_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            checkpoint_mark(cmd, tex.gpu, 'b');
            vkCmdDispatch(cmd, (g.tw + 15) / 16, (sh + 15) / 16, nl);
            full_barrier(cmd);
            const uint32_t ext_h = std::min(g.h - y0 * 4, sh * 4);
            const VkBufferImageCopy c{0, g.tw * 4, sh * 4, {VK_IMAGE_ASPECT_COLOR_BIT, level, l0, nl},
                                      {0, (int32_t)(y0 * 4), 0}, {g.w, ext_h, 1}};
            vkCmdCopyBufferToImage(cmd, bc_out, tex.image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
        };
        if (layer_bytes <= bc_out_bytes) {
            const uint32_t max_l = (uint32_t)std::max<uint64_t>(1, bc_out_bytes / layer_bytes);
            for (uint32_t l0 = 0; l0 < tex.layers; l0 += max_l)
                run_strip(0, g.th, l0, std::min(max_l, tex.layers - l0));
        } else {
            const uint32_t strip_h = (uint32_t)std::max<uint64_t>(1, bc_out_bytes / row_bytes);
            for (uint32_t layer = 0; layer < tex.layers; layer++)
                for (uint32_t y0 = 0; y0 < g.th; y0 += strip_h)
                    run_strip(y0, std::min(strip_h, g.th - y0), layer, 1);
        }
        st_bytes += (int64_t)g.swizzled * tex.layers;
    }
    full_barrier(cmd);
    descriptors_disturbed();
    return true;
}

/// The texture from guest memory into its image: all of it, or (dirty) the layers, levels and block rows the CPU
/// wrote. Block-linear levels are rows of blocks a GOB-block high, each self-contained: a written page re-uploads
/// the block rows it falls in.
uint64_t st_made;          // (textures made)
int64_t st_unswizzle_bytes, st_unswizzle_ns;   // (the CPU's unswizzling)
std::map<uint64_t, std::pair<uint64_t, uint32_t>> gpu_owned;   // GPU address -> (end, memory generation then)
GpuOwnedBTree gpu_owned_btree;
int gpu_owned_synced_mode = 0;
void sync_gpu_owned_mode(int mode) {
    if (gpu_owned_synced_mode == mode) return;
    if (gpu_owned_synced_mode == 0 && mode != 0) gpu_owned_btree.sync_from(gpu_owned);
    else if (gpu_owned_synced_mode == 1 && mode != 1) gpu_owned_btree.sync_to(gpu_owned);
    gpu_owned_synced_mode = mode;
}
thread_local uint64_t tl_watch_prog;
/// (RX_VK_VERIFY_DIM=WxH: the guest memory of textures that size, hashed when uploaded and every 300 frames: a change
/// the write tracking did not report is logged as a missed write)
std::pair<uint32_t, uint32_t> verify_dim() {
    static const std::pair<uint32_t, uint32_t> d = [] {
        unsigned w = 0, h = 0;
        if (const char* e = getenv("RX_VK_VERIFY_DIM")) sscanf(e, "%ux%u", &w, &h);
        return std::pair<uint32_t, uint32_t>{w, h};
    }();
    return d;
}
std::unordered_map<uint32_t, std::vector<uint8_t>> verify_snap;   // (each verified texture's memory when uploaded)
uint64_t guest_hash(const Texture& tex, bool snapshot = false) {
    std::vector<uint8_t> b(tex.guest_size);
    if (!host->gpu_read(tex.gpu, b.data(), b.size())) return 0;
    uint64_t h = 1469598103934665603ull;
    for (uint8_t c : b) h = (h ^ c) * 1099511628211ull;
    if (snapshot) verify_snap[tex.id] = std::move(b);
    return h;
}
/// (a missed write: which 4 KB pages changed since the upload, and the CPU's next writes to them watched)
void verify_report(const Texture& tex) {
    const auto it = verify_snap.find(tex.id);
    if (it == verify_snap.end()) return;
    std::vector<uint8_t> now(tex.guest_size);
    if (!host->gpu_read(tex.gpu, now.data(), now.size())) return;
    std::string runs;
    int nruns = 0, watched = 0;
    uint64_t changed = 0;
    for (uint64_t off = 0; off < tex.guest_size; off += 4096) {
        const uint64_t n = std::min<uint64_t>(4096, tex.guest_size - off);
        if (!std::memcmp(now.data() + off, it->second.data() + off, n)) continue;
        changed++;
        if (nruns < 12) {
            char b[48];
            snprintf(b, sizeof b, " +%#llx", (unsigned long long)off);
            runs += b, nruns++;
        }
        static int watches;
        if (host->watch_guest_writes && watches < 4 && watched < 2) {
            const uint64_t g = host->gpu_guest(tex.gpu + off);
            if (g) host->watch_guest_writes(g, 4096), watches++, watched++;
        }
    }
    logf("vk: verify: texture %#llx: %llu pages changed since the upload:%s%s", (unsigned long long)tex.gpu,
         (unsigned long long)changed, runs.c_str(), watched ? " (the next CPU writes to two of them watched)" : "");
    {   // (the first changed page as the write tracking has it: ever written, written since the upload, and when)
        for (uint64_t off = 0; off < tex.guest_size; off += 4096) {
            const uint64_t n = std::min<uint64_t>(4096, tex.guest_size - off);
            if (!std::memcmp(now.data() + off, it->second.data() + off, n)) continue;
            const uint64_t g = host->gpu_guest(tex.gpu + off);
            std::vector<std::pair<uint64_t, uint64_t>> ever, since;
            memory_written_runs(g, 4096, 0, ever);
            memory_written_runs(g, 4096, tex.upload_gen, since);
            logf("vk: verify: its page +%#llx (guest %#llx): stamped ever %d, since the upload (gen %u) %d; generation now %u",
                 (unsigned long long)off, (unsigned long long)g, (int)!ever.empty(), tex.upload_gen, (int)!since.empty(),
                 memory_generation());
            break;
        }
    }
    it->second = std::move(now);
}   // (the draw or dispatch the replay is at, for watch_tex)
/// (RX_VK_WATCH_TEX=addr[,addr...]: what happens to the textures over those GPU addresses, 600 lines)
void watch_tex(const Texture* tex, const char* what) {
    static std::vector<uint64_t> addrs = [] {
        std::vector<uint64_t> v;
        if (const char* e = getenv("RX_VK_WATCH_TEX"))
            for (const char* p = e; *p;) {
                char* end;
                const uint64_t a = strtoull(p, &end, 16);
                if (end == p) break;
                v.push_back(a);
                p = *end ? end + 1 : end;
            }
        return v;
    }();
    static const std::pair<uint32_t, uint32_t> dim = [] {
        unsigned w = 0, h = 0;
        if (const char* e = getenv("RX_VK_WATCH_DIM")) sscanf(e, "%ux%u", &w, &h);
        return std::pair<uint32_t, uint32_t>{w, h};
    }();
    static const std::pair<uint64_t, uint64_t> range = [] {   // (RX_VK_WATCH_RANGE=<lo>:<hi>: textures overlapping it)
        unsigned long long a = 0, b = 0;
        if (const char* e = getenv("RX_VK_WATCH_RANGE")) sscanf(e, "%llx:%llx", &a, &b);
        return std::pair<uint64_t, uint64_t>{a, b};
    }();
    if (tex && range.second && tex->gpu < range.second && tex->gpu + std::max<uint64_t>(tex->guest_size, 1) > range.first) {
        static int rlogged;
        if (rlogged++ < 600)
            logf("vk: watch range frame %llu prog %016llx %s #%u %#llx %ux%ux%u x%u levels %u NVN %#x target %d size %llu%s%s",
                 (unsigned long long)frame_no, (unsigned long long)tl_watch_prog, what, tex->id, (unsigned long long)tex->gpu,
                 tex->width, tex->height, tex->depth, tex->layers, tex->levels, tex->nvn_format, tex->d.target,
                 (unsigned long long)tex->guest_size, tex->gpu_written ? " rendered" : "", tex->uploaded ? " uploaded" : "");
    }
    if ((addrs.empty() && !dim.first) || !tex) return;
    {   // (RX_VK_DUMP_ON_WATCH=<frames>: a watched texture made after boot dumps the frames after it, once)
        static const int on_watch = getenv("RX_VK_DUMP_ON_WATCH") ? atoi(getenv("RX_VK_DUMP_ON_WATCH")) : 0;
        static bool requested = false;
        if (on_watch && !requested && frame_no > 1000 && !strcmp(what, "made")) {
            for (const uint64_t a : addrs)
                if (a == tex->gpu) {
                    requested = true;
                    dump_request((int64_t)frame_no + 1, on_watch);
                    logf("vk: watch: texture %#llx made at frame %llu: the next %d frames dumped", (unsigned long long)a,
                         (unsigned long long)frame_no, on_watch);
                }
        }
    }
    static int logged;
    static std::unordered_map<uint32_t, uint64_t> told;   // (a texture's events once a frame)
    const bool by_dim = dim.first && tex->width == dim.first && tex->height == dim.second;
    if (by_dim && !strcmp(what, "written")) {   // ("written" once a frame; the rest each time)
        uint64_t& f = told[tex->id];
        if (f == frame_no || logged >= 20000) return;
        f = frame_no;
    }
    const uint64_t hi = tex->gpu + std::max<uint64_t>(tex->guest_size, 1);
    for (const uint64_t a : by_dim ? std::vector<uint64_t>{tex->gpu} : addrs) {
        if (a < tex->gpu || a >= hi || logged >= (by_dim ? 20000 : 600)) continue;
        logged++;
        logf("vk: watch tex frame %llu prog %016llx %s #%u %#llx %ux%ux%u x%u levels %u NVN %#x layout %#x class %#x target %d "
             "size %llu%s%s", (unsigned long long)frame_no, (unsigned long long)tl_watch_prog, what, tex->id, (unsigned long long)tex->gpu, tex->width,
             tex->height, tex->depth, tex->layers, tex->levels, tex->nvn_format, tex->key_layout, tex->key_cls,
             tex->d.target, (unsigned long long)tex->guest_size, tex->gpu_written ? " rendered" : "",
             tex->uploaded ? " uploaded" : "");
        return;
    }
}
/// Whether [gpu, gpu + n) is storage the GPU's images rendered last (covered by ranges render targets took), and the
/// generation from which the CPU's writes would count (0: not the GPU's)
/// (longshot) The ranges can overlap (texture_rendered drops only the ones inside a new range), so the bytes they cover are
/// counted once each: summed, two overlapping ranges counted their overlap twice and a range with a gap the GPU never drew
/// read as covered, and a texture over it was never uploaded
uint32_t gpu_owned_since(uint64_t gpu, uint64_t n) {
    uint64_t covered = 0, reach = gpu;   // (reach: the end of what is counted so far; the ranges come in address order)
    uint32_t since = UINT32_MAX;
    auto it = gpu_owned.upper_bound(gpu);
    if (it != gpu_owned.begin()) --it;
    for (; it != gpu_owned.end() && it->first < gpu + n; ++it) {
        const uint64_t a = std::max(it->first, gpu), b = std::min(it->second.first, gpu + n);
        if (b <= a) continue;
        since = std::min(since, it->second.second);
        if (b > std::max(a, reach)) covered += b - std::max(a, reach), reach = b;
    }
    return covered >= n && since != UINT32_MAX ? std::max(since, 1u) : 0;
}

uint32_t gpu_owned_since_active(uint64_t gpu, uint64_t n) {
    const int mode = tex_btree_fast_cur_mode();
    sync_gpu_owned_mode(mode);
    if (mode == 0) return gpu_owned_since(gpu, n);
    if (mode == 1) return static_cast<uint32_t>(gpu_owned_btree.owned_since(gpu, n));
    const uint32_t leg = gpu_owned_since(gpu, n);
    const uint32_t fst = static_cast<uint32_t>(gpu_owned_btree.owned_since(gpu, n));
    chk_checks.fetch_add(1, std::memory_order_relaxed);
    if (fst) chk_hits.fetch_add(1, std::memory_order_relaxed);
    if (fst != leg) {
        chk_mismatches.fetch_add(1, std::memory_order_relaxed);
        static int logged;
        if (logged++ < 20)
            logf("vk: tex_btree_get_fast gpu_owned_since mismatch [%#llx, +%#llx): fast=%u legacy=%u",
                 (unsigned long long)gpu, (unsigned long long)n, fst, leg);
    }
    return leg;
}

// (longshot, smoothness) What a frame's uploads cost by the way they went: when a frame's uploads take over 50 ms (the stutters at
// area loads and in walking, 180-360 ms frames of 250-450 MB: Discord and the frame trace, 2026-11-09), one log line of the routes
// (ASTC on the GPU, unswizzled on the GPU, on the CPU), their count, MB and ms, and the slowest textures
enum UpRoute { UP_ASTC, UP_GPU, UP_CPU, UP_COUNT };
thread_local int up_route = UP_CPU;
struct UpStat { int64_t n = 0, bytes = 0, ns = 0; };
UpStat up_frame[UP_COUNT];
struct UpSlow { int64_t ns; uint32_t w, h, layers, nvn; int route; uint64_t bytes; };
std::vector<UpSlow> up_slowest;
std::mutex up_mu;   // (uploads may come from a parallel replay's threads)
std::atomic<int64_t> frame_upload_ns{0};   // (this frame's time in upload(), every thread's)
std::atomic<int64_t> frame_astc_uploads{0}, frame_astc_bytes{0};   // (2026-12-02, UPLOAD_GPU_CAP: GPU ASTC work queued this frame)
std::atomic<int64_t> st_deferred{0}, st_deferred_frame{0};
void upload_frame_report() {
    std::lock_guard lk(up_mu);
    int64_t ns = 0;
    for (const UpStat& u : up_frame) ns += u.ns;
    static int logged;
    // (RX_VK_UPLOAD_REPORT_MS=<n>: the line for frames whose uploads took n ms or more; 50 by default)
    static const int64_t report_ns = (int64_t)(getenv("RX_VK_UPLOAD_REPORT_MS") ? atof(getenv("RX_VK_UPLOAD_REPORT_MS")) : 50.0) * 1000000;
    if (ns >= report_ns && logged < 300) {
        logged++;
        static const char* names[UP_COUNT] = {"ASTC on the GPU", "unswizzled on the GPU", "on the CPU"};
        char line[900];
        int k = snprintf(line, sizeof line, "vk: a frame's uploads took %.0f ms:", ns / 1e6);
        for (int r = 0; r < UP_COUNT; r++)
            if (up_frame[r].n)
                k += snprintf(line + k, sizeof line - k, " %s %lld (%.1f MB, %.0f ms);", names[r], (long long)up_frame[r].n,
                              up_frame[r].bytes / 1048576.0, up_frame[r].ns / 1e6);
        std::sort(up_slowest.begin(), up_slowest.end(), [](const UpSlow& a, const UpSlow& b) { return a.ns > b.ns; });
        for (size_t i = 0; i < up_slowest.size() && i < 3 && k < (int)sizeof line - 80; i++)
            k += snprintf(line + k, sizeof line - k, " [%ux%u x%u NVN %#x %s %.1f MB %.0f ms]", up_slowest[i].w, up_slowest[i].h,
                          up_slowest[i].layers, up_slowest[i].nvn, names[up_slowest[i].route], up_slowest[i].bytes / 1048576.0,
                          up_slowest[i].ns / 1e6);
        logf("%s", line);
    }
    for (UpStat& u : up_frame) u = {};
    up_slowest.clear();
}
bool upload_inner(Texture& tex, const Ranges* dirty);
bool upload(Texture& tex, const Ranges* dirty) {
    const auto t0 = std::chrono::steady_clock::now();
    up_route = UP_CPU;
    const bool ok = upload_inner(tex, dirty);
    const int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    frame_upload_ns.fetch_add(ns, std::memory_order_relaxed);
    if (up_route == UP_ASTC) {
        frame_astc_uploads.fetch_add(1, std::memory_order_relaxed);
        frame_astc_bytes.fetch_add((int64_t)tex.guest_size, std::memory_order_relaxed);
    }
    std::lock_guard lk(up_mu);
    UpStat& u = up_frame[up_route];
    u.n++, u.bytes += (int64_t)tex.guest_size, u.ns += ns;
    if (ns > 2000000) {
        up_slowest.push_back({ns, tex.width, tex.height, tex.layers, tex.nvn_format, up_route, tex.guest_size});
        if (up_slowest.size() > 64) {
            std::sort(up_slowest.begin(), up_slowest.end(), [](const UpSlow& a, const UpSlow& b) { return a.ns > b.ns; });
            up_slowest.resize(8);
        }
    }
    return ok;
}
// ---- (longshot) decoded ASTC used again (astc_reuse.h): a new texture whose blocks and image are those of one the game
// finalized takes that one's image by a GPU copy, and the old one goes at the next texture_frame. RX_VK_ASTC_REUSE=0: every
// new texture decoded, as before ----
bool reuse_on() {
    static const bool v = !getenv("RX_VK_ASTC_REUSE") || atoi(getenv("RX_VK_ASTC_REUSE")) != 0;
    return v;
}
std::mutex reuse_mu;
astc_reuse::Freed<Texture> freed;   // (reuse_mu)
std::vector<Texture*> reuse_gone;   // (reuse_mu: the images that served one, for texture_frame)
std::atomic<int64_t> st_reused{0}, st_reused_bytes{0}, st_reuse_retired{0}, st_reuse_hash_ns{0}, st_reuse_hash_bytes{0};
astc_reuse::Shape reuse_shape(const Texture& t) {
    return {(uint32_t)t.format, t.width, t.height, t.depth, t.levels, t.layers, t.skip, (uint32_t)t.nvn_format, t.key_layout,
            t.bc, t.bc_resized};
}
/// (used again by its own address, or going: no longer one to copy from)
void reuse_drop(Texture& t) {
    if (!t.freed_listed && !t.reuse_retire) return;
    std::lock_guard lk(reuse_mu);
    if (t.freed_listed) freed.unlist(t.blocks_hash, &t), t.freed_listed = false;
    t.reuse_retire = false;
}
/// The game finalized `t`: its decoded ASTC from memory, of the same shape, listed to serve the same blocks made again elsewhere
void reuse_released(const nvn_tex* t) {
    if (!reuse_on()) return;
    auto [a, b] = by_gpu.equal_range(t->gpu);
    for (auto it = a; it != b; ++it) {
        Texture* x = it->second;
        if (!x->astc || !x->blocks_hash || !x->uploaded || x->gpu_written || x->freed_listed || x->reuse_retire) continue;
        if (x->d.format != t->d.format || x->d.width != t->d.width || x->d.height != t->d.height ||
            x->d.depth != t->d.depth || x->d.levels != t->d.levels || x->d.target != t->d.target)
            continue;
        std::lock_guard lk(reuse_mu);
        freed.list(x->blocks_hash, x);
        x->freed_listed = true;
    }
}
// (HM1, 2026-11-24: Longshot #2343's RX_VK_HASH_MEMO, nightly-786) The hash remembered by the storage and the shape, with the
// memory generation it was taken at: the same texture made again over storage no page of which was written since takes it
// without reading the storage again (upstream: a turn in Kokiri hashed ~1.8 ms of it a frame; on the PS5 every byte read is
// GDDR6 latency on the replay thread, and the texture budget makes the same ASTC textures again after each eviction). The
// generation is taken before the hash, so a write during it makes the memo older than the bytes, never newer: the guard the
// texture dirty checks already trust (memory_written_since). Bounded: cleared past 200,000 entries (~10 MB at most).
// RX_VK_HASH_MEMO=0: off
uint64_t blocks_hash_memoized(const Texture& tex, uint64_t total) {   // (the storage the CPU route reads, as submitted)
    return storage_raw_hash(tex.gpu, total);
}
/// A new decoded ASTC texture's blocks hashed (its first upload, whole), and the image of a finalized one with the same blocks
/// and shape copied into it: true when it was. One uploaded again keeps no hash, and is not listed when finalized
bool reuse_upload(Texture& tex, uint64_t total) {
    const auto t0 = std::chrono::steady_clock::now();
    tex.blocks_hash = blocks_hash_memoized(tex, total);   // (the same bytes, the same Hasher, | 1: from the memo when it holds)
    st_reuse_hash_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    st_reuse_hash_bytes += (int64_t)total;
    if (tex.sparse || tex.type != VK_IMAGE_TYPE_2D || !tex.image) return false;
    Texture* from;
    if (ds_tracked(&tex)) return false;   // (DS1: a depth image's copy would need its layouts; made as before)
    {
        std::lock_guard lk(reuse_mu);
        if (!freed.size()) return false;
        from = freed.find(tex.blocks_hash, reuse_shape(tex), [](const Texture* t) { return reuse_shape(*t); });
        if (!from || from == &tex || !from->image || !from->uploaded || from->gpu_written) return false;
        freed.unlist(from->blocks_hash, from);
        from->freed_listed = false, from->reuse_retire = true;
        reuse_gone.push_back(from);
    }
    VkCommandBuffer cmd = upload_cmd();
    full_barrier(cmd);
    std::vector<VkImageCopy> regions(tex.levels);
    for (uint32_t l = 0; l < tex.levels; l++) {
        VkImageCopy& r = regions[l];
        r.srcSubresource = r.dstSubresource = {tex.aspect, l, 0, tex.layers};
        r.extent = {std::max(1u, tex.width >> l), std::max(1u, tex.height >> l), 1};
    }
    vkCmdCopyImage(cmd, from->image, VK_IMAGE_LAYOUT_GENERAL, tex.image, VK_IMAGE_LAYOUT_GENERAL, tex.levels, regions.data());
    full_barrier(cmd);
    from->last_value = std::max(from->last_value, rec_value);   // (its image goes once this submission is done with it)
    const int64_t n = ++st_reused;
    st_reused_bytes += (int64_t)tex.bytes;
    if (n <= 8 || n % 500 == 0)
        logf("vk: ASTC texture #%u %#llx %ux%u x%u levels %u: the image of #%u %#llx (the same blocks, finalized by the game) "
             "copied, not decoded again (%lld so far, %lld MB)", tex.id, (unsigned long long)tex.gpu, tex.width, tex.height,
             tex.layers, tex.levels, from->id, (unsigned long long)from->gpu, (long long)n,
             (long long)(st_reused_bytes.load() >> 20));
    return true;
}

/// (longshot) A big texture whose whole storage is zero: the image cleared to zero on the GPU, not unswizzled on the CPU. All-zero
/// bits are 0 in every format this path takes (not ASTC or BC, not one widened on the way), so the clear is what the unswizzle
/// would have made. The game's shadow map (12288 x 12288 D16, 288 MB, its storage fresh and zero) took 73 ms of the replay
/// thread at a scene change; the check reads the storage once, on several threads, and stops at the first byte that is not 0.
/// RX_VK_ZERO_UPLOAD=0: off
/// (longshot) The whole image cleared to zero on the upload command buffer: all-zero bits, in every format the uploads that
/// clear take (upload_all_zero; the static shadow map made smaller, issue 1295)
void clear_to_zero(Texture& tex) {
    texture_resident_flush(&tex);
    checkpoint_mark(upload_cmd(), tex.gpu, 'u');
    const VkImageSubresourceRange range{tex.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    if (tex.aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) {
        const VkImageLayout zl = ds_layout(&tex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        UploadLayoutGuard lg(upload_cmd(), &tex, zl, true);
        const VkClearDepthStencilValue z{0.0f, 0};
        vkCmdClearDepthStencilImage(upload_cmd(), tex.image, zl, &z, 1, &range);
    } else {
        const VkClearColorValue z{};
        vkCmdClearColorImage(upload_cmd(), tex.image, VK_IMAGE_LAYOUT_GENERAL, &z, 1, &range);
    }
}
bool upload_all_zero(Texture& tex, uint64_t total, const Ranges* dirty, bool widened_format, bool& checked) {
    checked = false;   // (DZ1: whether the storage was read here, so the depth check below need not read it again)
    static const bool off = getenv("RX_VK_ZERO_UPLOAD") && atoi(getenv("RX_VK_ZERO_UPLOAD")) == 0;
    if (off || total < (32ull << 20) || tex.astc || tex.bc || tex.sparse || widened_format || !tex.image ||
        tex.type == VK_IMAGE_TYPE_3D || is_bc(tex.format) || is_astc(tex.format))
        return false;
    if (dirty) {   // (only an upload of the whole storage: a part of it says nothing of the rest)
        uint64_t covered = 0;
        for (const auto& r : *dirty) covered += std::min(r.second, total) - std::min(r.first, total);
        if (covered < total) return false;
    }
    // (live memory, as the GPU unswizzle reads it: not a storage the capture kept as it was at its submit, which the CPU path reads)
    if (tex.gpu >= (1ull << 40) || memory_has_shadow(tex.gpu, total)) return false;
    uint64_t avail = 0;
    const uint8_t* p = host->gpu_ptr(tex.gpu, &avail);
    if (!p || avail < total) return false;
    checked = true;
    const auto t0 = std::chrono::steady_clock::now();
    std::atomic<bool> found{false};
    const uint32_t nthreads = std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u);
    // (longshot #790) only the parts of the storage that hold data. On the console a guest unit nothing touched (or that the
    // zero reclaim gave back) is zero, and reading it backed it with 64 KiB of direct memory: the 12288 x 12288 D16 shadow map,
    // 284 of its 288 MB never written, became guest memory at each Hyrule Field load. RX_VK_ZERO_HOLES=0: the whole storage read
    guest_holes::Extents scan;
    bool holes_used = false;
#if defined(__PROSPERO__)
    {
        static const bool holes = !(getenv("RX_VK_ZERO_HOLES") && atoi(getenv("RX_VK_ZERO_HOLES")) == 0);
        if (holes) {
            const uintptr_t a0 = (uintptr_t)p;
            holes_used = true;
            for (uint64_t pos = 0; pos < total;) {
                const uint64_t next = std::min<uint64_t>(total, ((a0 + pos) & ~(uintptr_t)0xFFFF) + 0x10000 - a0);
                const int d = hos_ps5_unit_data(a0 + pos);
                if (d < 0) { holes_used = false; break; }
                if (d) {
                    if (!scan.empty() && scan.back().second == pos) scan.back().second = next;
                    else scan.push_back({pos, next});
                }
                pos = next;
            }
            if (!holes_used) scan.clear();
        }
    }
#endif
    if (!holes_used) scan.assign(1, {0, total});
    uint64_t scanned = 0;
    for (const auto& [a, b] : scan) scanned += b - a;
    std::atomic<uint64_t> nread{0};
    auto part = [&](uint32_t t) {   // (the threads share the data, not the storage: guest_holes::share)
        uint64_t mine = 0;
        for (const auto& [lo, hi] : guest_holes::share(scan, t, nthreads)) {
            for (uint64_t at = lo; at < hi && !found.load(std::memory_order_relaxed); at += 65536) {
                const uint64_t end = std::min<uint64_t>(hi, at + 65536);
                uint64_t acc = 0;
                uint64_t k = at;
                for (; k + 8 <= end; k += 8) {
                    uint64_t w;
                    std::memcpy(&w, p + k, 8);
                    acc |= w;
                }
                for (; k < end; k++) acc |= p[k];
                mine += end - at;
                if (acc) found.store(true, std::memory_order_relaxed);
            }
        }
        nread.fetch_add(mine, std::memory_order_relaxed);
    };
    if (nthreads > 1 && scanned) {
        std::vector<std::thread> th;
        for (uint32_t t = 1; t < nthreads; t++) th.emplace_back([&part, t] { helper_thread_start(), part(t); });
        part(0);
        for (auto& x : th) x.join();
    } else {
        part(0);
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    static std::atomic<int> told{0};
    char what[64];   // (what the check read: "4 MB read, the rest holes", "512 KB read", "nothing read, all holes")
    if (const uint64_t n = nread.load(); !n && holes_used) {
        snprintf(what, sizeof what, "nothing read, all holes");
    } else {
        const bool mb = n >= (1ull << 20);
        snprintf(what, sizeof what, "%llu %s read%s", (unsigned long long)(mb ? n >> 20 : n >> 10), mb ? "MB" : "KB",
                 holes_used && scanned < total ? ", the rest holes" : "");
    }
    if (found.load()) {
        if (told.fetch_add(1) < 4)
            logf("vk: upload: %ux%u NVN %#x (%llu MB) is not all zero (checked in %.1f ms, %s): unswizzled as before", tex.width,
                 tex.height, tex.nvn_format, (unsigned long long)(total >> 20), ms, what);
        return false;
    }
    clear_to_zero(tex);
    if (told.fetch_add(1) < 4)
        logf("vk: upload: %ux%u NVN %#x (%llu MB) is all zero: cleared on the GPU (checked in %.1f ms, %s)", tex.width, tex.height,
             tex.nvn_format, (unsigned long long)(total >> 20), ms, what);
    return true;
}
// (longshot #1603, 09a20cd6) complete GOB rows converted eight rows at a time (texture_tiles.h); the rest by suyu's decoder.
// The stride alignment is 0 now in every call (it was 1): level_geo counts GOB columns from width * bpb, odd-width RGB textures
// included, and an alignment of 1 rounded the width up to even before counting them
void unswizzle_upload(std::span<uint8_t> dest, std::span<const uint8_t> src, uint32_t bpb,
                      uint32_t width, uint32_t height, uint32_t depth, uint32_t tile_h, uint32_t tile_d) {
    if (depth == 1 && !tile_d && texture_tiles::unswizzle(dest, src, uint64_t(width) * bpb, height, tile_h)) return;
    // level_geo counts GOB columns from width * bpb, including for odd-width RGB textures.
    Tegra::Texture::UnswizzleTexture(dest, src, bpb, width, height, depth, tile_h, tile_d, 0);
}

/// (longshot #1162, f45ebb6f) An image no upload takes, whatever memory there is: its upload fails every time, and it is not tried again
// (2026-11-21, base PS5: the camera-turn hitches, klog_72) a depth-only image (a shadow map, a depth target) is not filled
// from guest memory either: the GPU renders it, and its memory holds none of the GPU's depth. klog_72's turns: a 2400 x 2400
// D32 shadow map made at a new address was unswizzled from memory on the CPU, 22.8 MB in 36 ms, for nothing.
// RX_VK_DEPTH_UPLOAD=1: uploaded as before
bool depth_never_uploaded(const Texture& tex) {
    static const bool upload = env_on("RX_VK_DEPTH_UPLOAD");
    return !upload && tex.aspect == VK_IMAGE_ASPECT_DEPTH_BIT;
}
bool upload_never(const Texture& tex) {
    return !tex.gpu || tex.samples != VK_SAMPLE_COUNT_1_BIT || !tex.guest_size ||
           (tex.guest_size > (1ull << 31) && !tex.sparse) ||   // (a sparse image: only what holds texels)
           // (depth-stencil: the depth aspect only; packed D24S8 storage is not copied into it as is: such targets are
           // rendered, not uploaded)
           tex.aspect == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) || depth_never_uploaded(tex);
}
bool upload_inner(Texture& tex, const Ranges* dirty) {
    PROF(PROF_UPLOAD);
    if (upload_never(tex)) return false;
    if (tex.rt_pct != 100) {   // (longshot, issue 1295: an image smaller than the game's, whose texels are not the storage's)
        // its first upload, with nothing in it yet: cleared to zero (the game's one upload of it is its fresh, all-zero
        // storage), not left undefined until it is drawn. Any later one is left out, so what the GPU cleared or drew stays
        st_uploads++;
        if (!tex.uploaded && !tex.gpu_written) {
            clear_to_zero(tex);
            return true;
        }
        static int logged;
        if (logged++ < 8)
            logf("vk: upload into %#llx %ux%u, made at %u%% of the game's side: left out (its texels cannot be placed in "
                 "it; what the GPU put there stays)", (unsigned long long)tex.gpu, tex.width, tex.height, tex.rt_pct);
        return true;
    }
    const uint64_t total = tex.guest_size;
    st_uploads++;
    {   // RX_VK_LOG_UPLOADS=<present>: the uploads from that present on (200 of them; what churns)
        static const int64_t from = getenv("RX_VK_LOG_UPLOADS") ? atoll(getenv("RX_VK_LOG_UPLOADS")) : -1;
        static int logged;
        if (from >= 0 && (int64_t)frame_no >= from && logged < 200) {
            logged++;
            uint64_t part = 0;
            if (dirty)
                for (const auto& r : *dirty) part += r.second - r.first;
            logf("vk: upload #%u %#llx %ux%ux%u x%u levels %u NVN %#x%s: %llu KB of %llu KB (%s), made at present %llu",
                 tex.id, (unsigned long long)tex.gpu, tex.width, tex.height, tex.depth, tex.layers, tex.levels,
                 tex.nvn_format, tex.astc ? " ASTC" : "", (unsigned long long)((dirty ? part : total) >> 10),
                 (unsigned long long)(total >> 10), !tex.uploaded ? "new" : dirty ? "written" : "whole",
                 (unsigned long long)tex.first_seen);
        }
    }
    if (tex.astc) {
        tex.blocks_hash = 0;
        // (252.log: temporary TP1 first_small 128px turn thumbnails only decode their small tail and are replaced seconds
        // later; skip full-storage reuse_upload hashing on them so 180-degree turns don't hash/fault skipped top mips.)
        if (!dirty && !tex.uploaded && !tex.first_small && reuse_on() && reuse_upload(tex, total)) return up_route = UP_ASTC, true;
    }
    if (tex.astc && (up_route = UP_ASTC, upload_astc_gpu(tex, total, dirty))) return true;
    up_route = UP_CPU;
    if (tex.bc) return false;   // (no CPU path into BC3)
    // (the GPU's unswizzle reads guest memory as it is: not where the capture kept the storage as it was at its submit)
    if (!(tex.gpu < (1ull << 40) && memory_has_shadow(tex.gpu, total)) &&
        (upload_unswizzle_gpu(tex, total, dirty) || upload_unswizzle_bc_gpu(tex, total, dirty)))
        return up_route = UP_GPU, true;
    const bool linear = nvn_tex_is_linear(&tex.d);
    int widen_from = 0;
    const VkFormat src_vf = tex.d.format ? vk_format(tex.nvn_format).format : tex.format;
    widened(src_vf, &widen_from);
    bool large_zero_checked = false;
    if (upload_all_zero(tex, total, dirty, widen_from != 0, large_zero_checked)) return true;
    {   // (DZ1, 2026-11-24: Longshot #2343's RX_VK_DEPTH_ZERO, nightly-786) a depth buffer read before the GPU drew it, its
        // storage all zero: cleared on the GPU, not unswizzled on the CPU (upload_all_zero takes only storage 32 MB and more;
        // these are 1-9 MB). Upstream, Kokiri: 15 of 25 such reads were of zero storage, the shadow maps the game draws at one
        // size (816 x 816) and samples at another (812, 813) over the same memory; 469 in a Castle Town arm on a Steam Deck.
        // Depth formats never take the GPU unswizzle (upload_unswizzle_gpu), so each was a CPU unswizzle on the replay thread.
        // The bytes checked are guest_bytes', exactly those the CPU route reads next if they are not zero (no extra memory
        // touched); a depth image cleared to 0 is what unswizzling zero storage makes. RX_VK_DEPTH_ZERO=0: off
        static const bool dz_on = [] { const char* e = getenv("RX_VK_DEPTH_ZERO"); return !(e && env_value_off(e)); }();
        static std::atomic<int64_t> dz_n{0}, dz_bytes{0}, dz_not{0};
        if (dz_on && !large_zero_checked && !dirty && (tex.aspect & VK_IMAGE_ASPECT_DEPTH_BIT) && tex.image && !tex.sparse &&
            tex.type != VK_IMAGE_TYPE_3D) {
            static thread_local std::vector<uint8_t> zs;
            bool zero = true;
            for (uint64_t at = 0; at < total && zero; at += 16ull << 20) {
                const uint64_t n = std::min<uint64_t>(16ull << 20, total - at);
                const uint8_t* q = guest_bytes(tex.gpu + at, n, zs);
                uint64_t acc = 0, i = 0;
                for (; i + 8 <= n && !acc; i += 8) {
                    uint64_t w;
                    std::memcpy(&w, q + i, 8);
                    acc |= w;
                }
                for (; i < n && !acc; i++) acc |= q[i];
                zero = !acc;
            }
            if (zero) {
                texture_resident_flush(&tex);
                checkpoint_mark(upload_cmd(), tex.gpu, 'u');
                const VkImageSubresourceRange range{tex.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
                const VkImageLayout zl = ds_layout(&tex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                UploadLayoutGuard lg(upload_cmd(), &tex, zl, true);
                const VkClearDepthStencilValue z{0.0f, 0};
                vkCmdClearDepthStencilImage(upload_cmd(), tex.image, zl, &z, 1, &range);
                const int64_t k = ++dz_n;
                dz_bytes += (int64_t)total;
                if (k <= 4 || k % 200 == 0)
                    logf("vk: depth buffer %ux%u NVN %#x (%.1f MB) all zero: cleared on the GPU (%lld so far, %.0f MB; %lld were "
                         "not zero; RX_VK_DEPTH_ZERO=0: off)", tex.width, tex.height, tex.nvn_format, total / 1048576.0,
                         (long long)k, dz_bytes.load() / 1048576.0, (long long)dz_not.load());
                return true;
            }
            dz_not++;
        }
    }
    const int src_bpb = tex.bpb;
    const int out_bpb = tex.astc ? 4 : widen_from ? (widen_from == 3 ? 4 : widen_from == 6 ? 8 : 16) : src_bpb;
    const uint32_t copy_layers = tex.type == VK_IMAGE_TYPE_3D ? 1 : tex.layers;
    const VkImageAspectFlags aspect = tex.aspect;
    std::vector<VkBufferImageCopy> copies;
    std::vector<uint8_t> scratch, lin;
    VkBuffer buffer = VK_NULL_HANDLE;
    UploadLayoutGuard up_guard;   // (DS1: a depth image's copies in TRANSFER_DST_OPTIMAL; nothing with the switch off)
    // (2026-11-21, base PS5: the camera-turn hitches) an array of many small layers (the 128x128 material arrays of 200-400 layers,
    // 9 MB each, 17-24 ms each on the replay thread, two or three in one frame: "a frame's uploads took 60-150 ms") was unswizzled
    // layer by layer, level by level, on this thread alone: thousands of small pieces. Now each piece read straight from guest
    // memory is noted and they are all unswizzled on several threads at the end, before the staging is flushed and long before the
    // copies are submitted. The same conversion, the same bytes. RX_VK_UNSWIZZLE_LAYERS=0: one by one as before
    struct UnswJob {
        uint8_t* dst;
        uint64_t dst_n;
        const uint8_t* src;
        uint64_t src_n;
        uint32_t bpb, w, h, d, tile_h, tile_d;
    };
    struct FlushJob {
        VmaAllocation a;
        uint64_t off, n;
    };
    std::vector<UnswJob> unsw_jobs;
    std::vector<FlushJob> unsw_flush;
    uint64_t unsw_bytes = 0;
    static const bool layers_parallel = !getenv("RX_VK_UNSWIZZLE_LAYERS") || env_on("RX_VK_UNSWIZZLE_LAYERS");
    const bool defer_unsw = layers_parallel && !tex.astc && !widen_from && !linear && !tex.sparse && copy_layers >= 8 &&
                            tex.type != VK_IMAGE_TYPE_3D;
    // (2026-11-22, base PS5: the camera-turn hitches, klog_74/82) the many-layer arrays' whole uploads, one staging slice and ONE copy a
    // level for all its layers: a 128x128 x396 BC3 array of 8 levels was 3,168 staging slices, 3,168 flushes and a copy of 3,168
    // regions, which RADV runs as a meta operation each (CPU and GPU). Its unswizzle on 6 threads took 2.5 ms of the upload's 16-18 ms
    // ("slow upload 18.4 ms: #230 ... 128x128x1 x396 levels 8 NVN 0x48"): the rest was that per-piece overhead. The same bytes, the
    // same conversion (the layers packed as Vulkan reads an array copy: rowLength x imageHeight blocks apart). Only for a whole upload
    // (no dirty ranges) of a non-sparse 2D array whose every layer of the level is in guest memory as one direct span; any level that is
    // not so goes piece by piece as before. RX_VK_UPLOAD_LAYER_BATCH=0: piece by piece always
    static const bool layer_batch = !getenv("RX_VK_UPLOAD_LAYER_BATCH") || env_on("RX_VK_UPLOAD_LAYER_BATCH");
    static std::atomic<int64_t> st_batched_levels{0}, st_batched_layers{0};
    for (uint32_t level = 0; level < tex.levels; level++) {
        const LevelGeo g = level_geo(tex, level);
        if (layer_batch && defer_unsw && !dirty && g.td == 1 && !g.tile_d && g.swizzled &&
            !(tex.gpu < (1ull << 40) && memory_has_shadow(tex.gpu, total))) {   // (a capture's copy: piece by piece, guest_bytes reads it)
            const uint64_t layer_out = (uint64_t)g.tw * g.th * src_bpb;   // (out_bpb == src_bpb here: no ASTC, no widening)
            static thread_local std::vector<const uint8_t*> srcs;
            srcs.assign(copy_layers, nullptr);
            bool ok = layer_out && layer_out * copy_layers <= (256ull << 20);
            for (uint32_t layer = 0; layer < copy_layers && ok; layer++) {
                const uint64_t src_off = g.offset + (uint64_t)layer * tex.L.layer_size;
                uint64_t avail = 0;
                const uint8_t* direct = src_off < total && total - src_off >= g.swizzled ? host->gpu_ptr(tex.gpu + src_off, &avail) : nullptr;
                if (!direct || avail < g.swizzled) ok = false;
                else srcs[layer] = direct;
            }
            const Staging st = ok ? staging((layer_out * copy_layers + 15) & ~15ull, 16) : Staging{};
            if (ok && st.buffer) {
                if (buffer && st.buffer != buffer && !copies.empty()) {   // (a new arena: copy what the last one holds, as below)
                    texture_resident_flush(&tex);
                    checkpoint_mark(upload_cmd(), tex.gpu, 'u');
                    const VkImageLayout up_layout = ds_layout(&tex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                    up_guard.begin(upload_cmd(), &tex, up_layout, false);   // (DS1: never discarded here: what a partial upload leaves stays)
                    vkCmdCopyBufferToImage(upload_cmd(), buffer, tex.image, up_layout, (uint32_t)copies.size(), copies.data());
                    copies.clear();
                }
                buffer = st.buffer;
                for (uint32_t layer = 0; layer < copy_layers; layer++) {
                    unsw_jobs.push_back({st.data + layer * layer_out, layer_out, srcs[layer], g.swizzled, (uint32_t)src_bpb, g.tw, g.th,
                                         g.td, g.tile_h, g.tile_d});
                }
                unsw_bytes += layer_out * copy_layers;
                unsw_flush.push_back({st.allocation, st.offset, layer_out * copy_layers});
                st_bytes += (int64_t)(layer_out * copy_layers);
                VkBufferImageCopy c{};
                c.bufferOffset = st.offset;
                c.bufferRowLength = g.tw * tex.block_w;
                c.bufferImageHeight = g.th * tex.block_h;
                c.imageSubresource = {aspect, level, 0, copy_layers};
                c.imageOffset = {0, 0, 0};
                c.imageExtent = {g.w, std::min(g.h, g.th * (uint32_t)tex.block_h), g.d};
                copies.push_back(c);
                st_batched_levels.fetch_add(1, std::memory_order_relaxed);
                const int64_t nl = st_batched_layers.fetch_add(copy_layers, std::memory_order_relaxed) + copy_layers;
                static std::atomic<int> told{0};
                if (told.fetch_add(1, std::memory_order_relaxed) < 6)
                    logf("vk: texture #%u %#llx %ux%u x%u level %u: its %u layers in one staging slice and one copy (RX_VK_UPLOAD_LAYER_BATCH; "
                         "%lld levels, %lld layers so far)", tex.id, (unsigned long long)tex.gpu, tex.width, tex.height, tex.layers, level,
                         copy_layers, (long long)st_batched_levels.load(), (long long)nl);
                continue;
            }
        }
        for (uint32_t layer = 0; layer < copy_layers; layer++) {
            const uint64_t src_off = g.offset + (uint64_t)layer * tex.L.layer_size;
            if (src_off >= total) continue;
            const uint32_t stride = linear ? (tex.d.stride ? tex.d.stride : host->tex_linear_stride(&tex.d)) : 0;
            const uint64_t span = linear ? (uint64_t)stride * g.th : std::max<uint64_t>(g.swizzled, 1);
            if (!overlaps(dirty, src_off, src_off + span)) continue;
            // the block rows to upload: all of them, or those a written page falls in (2D block-linear levels)
            const uint32_t rows_per = 8u << g.tile_h;   // (block rows of a GOB block)
            const uint32_t nrows = (g.th + rows_per - 1) / rows_per;
            const uint64_t gobs_x = ((uint64_t)g.tw * src_bpb + 63) / 64;
            const uint64_t row_bytes = gobs_x * (512ull << (g.tile_h + g.tile_d));
            std::vector<std::pair<uint32_t, uint32_t>> runs;   // (first row, rows)
            if (!dirty || linear || tex.astc || widen_from || g.td > 1 || g.tile_d) {
                runs.push_back({0, nrows});
            } else {
                std::vector<uint8_t> mark(nrows, 0);
                for (const auto& r : *dirty) {
                    const uint64_t lo = std::max(r.first, src_off), hi = std::min(r.second, src_off + span);
                    if (lo >= hi) continue;
                    const uint64_t r0 = (lo - src_off) / row_bytes, r1 = std::min<uint64_t>((hi - 1 - src_off) / row_bytes, nrows - 1);
                    for (uint64_t k = r0; k <= r1; k++) mark[k] = 1;
                }
                for (uint32_t k = 0; k < nrows;) {
                    if (!mark[k]) { k++; continue; }
                    uint32_t e = k;
                    while (e < nrows && mark[e]) e++;
                    runs.push_back({k, e - k});
                    k = e;
                }
            }
            for (const auto& [row0, nrow] : runs) {
                const uint32_t y0 = row0 * rows_per;                       // (blocks)
                const uint32_t th = std::min(g.th - y0, nrow * rows_per);   // (blocks)
                const uint64_t block_bytes = (uint64_t)g.tw * th * g.td * src_bpb;
                const uint32_t px_h = std::min(g.h - y0 * (uint32_t)tex.block_h, th * (uint32_t)tex.block_h);
                const uint64_t out_bytes = tex.astc ? (uint64_t)g.w * px_h * g.d * 4 : (uint64_t)g.tw * th * g.td * out_bpb;
                const Staging st = staging((out_bytes + 15) & ~15ull, 16);
                if (!st.buffer) {
                    // (the pieces noted so far are done first: copies of them may be recorded already)
                    for (const UnswJob& j : unsw_jobs)
                        unswizzle_upload(std::span<uint8_t>(j.dst, j.dst_n), std::span<const uint8_t>(j.src, j.src_n), j.bpb, j.w,
                                         j.h, j.d, j.tile_h, j.tile_d);
                    for (const FlushJob& f : unsw_flush) flush_mapped_range(f.a, f.off, f.n);
                    // (the sparse binds queued by the rows before are this image's: bound now, not left in sparse_binds
                    // for the next flush, which binds them into another texture's image)
                    texture_resident_flush(&tex);
                    return false;
                }
                if (buffer && st.buffer != buffer && !copies.empty()) {   // (a new arena: copy what the last one holds)
                    texture_resident_flush(&tex);
                    checkpoint_mark(upload_cmd(), tex.gpu, 'u');
                    const VkImageLayout up_layout = ds_layout(&tex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                    up_guard.begin(upload_cmd(), &tex, up_layout, false);   // (DS1: never discarded here: what a partial upload leaves stays)
                    vkCmdCopyBufferToImage(upload_cmd(), buffer, tex.image, up_layout,
                                           (uint32_t)copies.size(), copies.data());
                    copies.clear();
                }
                buffer = st.buffer;
                uint8_t* out = st.data;
                uint8_t* blocks = (tex.astc || widen_from) ? (lin.resize(block_bytes), lin.data()) : out;
                if (linear) {
                    const uint64_t row = (uint64_t)g.tw * src_bpb;
                    const uint8_t* src = guest_bytes(tex.gpu + src_off, (uint64_t)stride * (g.th - 1) + row, scratch);
                    for (uint32_t y = 0; y < g.th; y++) std::memcpy(blocks + y * row, src + (uint64_t)y * stride, row);
                } else {
                    // (suyu's unswizzle reads the whole swizzled span without bounds checks: a span the storage
                    // ends in is read from a zero-padded copy)
                    const uint64_t from = src_off + (uint64_t)row0 * row_bytes;
                    const uint64_t need = runs.size() == 1 && row0 == 0 && nrow == nrows ? span : (uint64_t)nrow * row_bytes;
                    // (a big 2D level: its GOB-block rows unswizzled on several threads, each row on its own. The
                    // course maps the title loads at each scene change, 6 of 349 MB, took ~100 ms each on one. Their
                    // storage is sparse: each thread gathers its own rows, 8 MB at a time, rather than all of it
                    // being copied first (a 349 MB scratch beside the 349 MB staged))
                    const uint32_t nthreads = block_bytes >= (16u << 20) && g.td == 1 && !g.tile_d
                                                  ? std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u) : 1u;
                    uint64_t avail = 0;
                    const uint8_t* direct = host->gpu_ptr(tex.gpu + from, &avail);
                    const bool gather_parts = nthreads > 1 && !(direct && avail >= need) && from < total;
                    const uint8_t* src = nullptr;
                    if (gather_parts) {
                    } else if (from < total && total - from >= need) {
                        src = guest_bytes(tex.gpu + from, need, scratch);
                    } else {
                        scratch.assign(need, 0);
                        if (from < total) host->gpu_read(tex.gpu + from, scratch.data(), total - from);
                        src = scratch.data();
                    }
                    const auto u0 = std::chrono::steady_clock::now();
                    if (nthreads > 1) {
                        const uint64_t out_row = (uint64_t)g.tw * rows_per * src_bpb;   // (bytes per GOB-block row)
                        const uint32_t per = (nrow + nthreads - 1) / nthreads;
                        const uint32_t chunk = (uint32_t)std::max<uint64_t>(1, (8u << 20) / row_bytes);
                        auto part = [&](uint32_t t) {
                            const uint32_t a0 = t * per, b0 = std::min(nrow, a0 + per);
                            std::vector<uint8_t> mine;
                            for (uint32_t a = a0; a < b0; a += chunk) {
                                const uint32_t b = std::min(b0, a + chunk);
                                const uint32_t h = std::min(th - a * rows_per, (b - a) * rows_per);
                                const uint8_t* rows;
                                uint64_t rows_n;
                                if (gather_parts) {   // (its rows, zero past the storage's end)
                                    rows_n = (uint64_t)(b - a) * row_bytes;
                                    mine.assign(rows_n, 0);
                                    const uint64_t at = from + (uint64_t)a * row_bytes;
                                    for (uint64_t o = 0; o < rows_n && at + o < total; o += 0x10000) {
                                        const uint64_t k = std::min<uint64_t>({0x10000, rows_n - o, total - at - o});
                                        host->gpu_read(tex.gpu + at + o, mine.data() + o, k);
                                    }
                                    rows = mine.data();
                                } else {
                                    rows = src + (uint64_t)a * row_bytes, rows_n = need - (uint64_t)a * row_bytes;
                                }
                                unswizzle_upload(
                                    std::span<uint8_t>(blocks + a * out_row, (uint64_t)g.tw * h * src_bpb),
                                    std::span<const uint8_t>(rows, rows_n), (u32)src_bpb, g.tw, h, 1, g.tile_h, 0);
                            }
                        };
                        std::vector<std::thread> pool;
                        for (uint32_t t = 1; t < nthreads; t++) pool.emplace_back([&part, t] { helper_thread_start(), part(t); });
                        part(0);
                        for (std::thread& t : pool) t.join();
                        static const bool check = env_on("RX_VK_UNSWIZZLE_CHECK");   // (against one thread)
                        if (check && src) {
                            std::vector<uint8_t> ref(block_bytes);
                            Tegra::Texture::UnswizzleTexture(std::span<uint8_t>(ref.data(), block_bytes),
                                                             std::span<const uint8_t>(src, need), (u32)src_bpb, g.tw,
                                                             th, g.td, g.tile_h, g.tile_d, 0);
                            const bool same = !std::memcmp(ref.data(), blocks, block_bytes);
                            logf("vk: unswizzle check %#llx level %u rows %u+%u: %s", (unsigned long long)tex.gpu,
                                 level, row0, nrow, same ? "same" : "DIFFERENT");
                        }
                    } else if (defer_unsw && src && src != scratch.data() && blocks == out) {
                        unsw_jobs.push_back({blocks, block_bytes, src, need, (uint32_t)src_bpb, g.tw, th, g.td, g.tile_h, g.tile_d});
                        unsw_bytes += block_bytes;
                    } else {
                        unswizzle_upload(std::span<uint8_t>(blocks, block_bytes), std::span<const uint8_t>(src, need),
                                         (u32)src_bpb, g.tw, th, g.td, g.tile_h, g.tile_d);
                    }
                    st_unswizzle_bytes += (int64_t)block_bytes;
                    st_unswizzle_ns +=
                        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - u0).count();
                }
                if (tex.astc) {
                    Tegra::Texture::ASTC::DecompressSerial(std::span<const uint8_t>(blocks, block_bytes), g.w, px_h, g.d,
                                                           (u32)tex.block_w, (u32)tex.block_h,
                                                           std::span<uint8_t>(out, (size_t)g.w * px_h * g.d * 4));
                } else if (widen_from) {
                    widen_rows(out, blocks, (size_t)g.tw * th * g.td, src_bpb, out_bpb, widen_alpha(src_vf));
                }
                st_bytes += (int64_t)out_bytes;
                // (a sparse image: only its blocks this holds texels other than zero get memory; the others read
                // zero unbound, and what the copy writes into them is dropped)
                if (tex.sparse) {
                    const VkExtent3D gr = tex.sparse_req.formatProperties.imageGranularity;
                    const uint32_t bw = (uint32_t)tex.block_w, bh = (uint32_t)tex.block_h;
                    const uint64_t row = (uint64_t)g.tw * out_bpb;   // (bytes of a row of blocks)
                    const uint32_t tbw = std::max(1u, gr.width / bw);   // (blocks across a sparse block)
                    const uint32_t ntx = (g.tw + tbw - 1) / tbw;
                    std::vector<uint8_t> hit;   // (sparse block rows x columns this reaches)
                    const uint32_t ty0 = y0 * bh / gr.height, ty1 = ((y0 + th) * bh - 1) / gr.height;
                    hit.assign((size_t)(ty1 - ty0 + 1) * ntx, 0);
                    if (level < tex.sparse_req.imageMipTailFirstLod) {
                        for (uint32_t br = 0; br < th; br++) {
                            const uint8_t* p = out + br * row;
                            const uint32_t ty = (y0 + br) * bh / gr.height - ty0;
                            for (uint32_t tx = 0; tx < ntx; tx++) {
                                uint8_t& h = hit[(size_t)ty * ntx + tx];
                                if (h) continue;
                                const uint64_t a = (uint64_t)tx * tbw * out_bpb, e = std::min<uint64_t>(row, a + (uint64_t)tbw * out_bpb);
                                uint64_t any = 0;
                                for (uint64_t i = a; i + 8 <= e; i += 8) {
                                    uint64_t v;
                                    std::memcpy(&v, p + i, 8);
                                    any |= v;
                                }
                                h = any != 0;
                            }
                        }
                    } else {
                        uint64_t any = 0;
                        for (uint64_t i = 0; i + 8 <= out_bytes && !any; i += 8) {
                            uint64_t v;
                            std::memcpy(&v, out + i, 8);
                            any |= v;
                        }
                        if (any) hit.assign(hit.size(), 1);
                    }
                    bool some = false;
                    for (uint32_t ty = 0; ty < ty1 - ty0 + 1; ty++)
                        for (uint32_t tx = 0; tx < ntx; tx++)
                            if (hit[(size_t)ty * ntx + tx]) {
                                some = true;
                                texture_resident_queue(&tex, level, layer, tx * gr.width, (ty0 + ty) * gr.height,
                                                       gr.width, gr.height);
                            }
                    if (!some) continue;
                }
                if (!unsw_jobs.empty() && unsw_jobs.back().dst == out) unsw_flush.push_back({st.allocation, st.offset, out_bytes});
                else flush_mapped_range(st.allocation, st.offset, out_bytes);   // (all CPU conversion workers joined before publication)
                VkBufferImageCopy c{};
                c.bufferOffset = st.offset;
                c.bufferRowLength = tex.astc ? g.w : g.tw * tex.block_w;
                c.bufferImageHeight = tex.astc ? px_h : th * tex.block_h;
                c.imageSubresource = {aspect, level, tex.type == VK_IMAGE_TYPE_3D ? 0 : layer, 1};
                c.imageOffset = {0, (int32_t)(y0 * (uint32_t)tex.block_h), 0};
                c.imageExtent = {g.w, px_h, g.d};
                copies.push_back(c);
            }
        }
    }
    if (!unsw_jobs.empty()) {   // (the pieces noted above: on several threads, then their staging flushed)
        const auto u0 = std::chrono::steady_clock::now();
        const auto run = [&](size_t i) {
            const UnswJob& j = unsw_jobs[i];
            unswizzle_upload(std::span<uint8_t>(j.dst, j.dst_n), std::span<const uint8_t>(j.src, j.src_n), j.bpb, j.w, j.h, j.d,
                             j.tile_h, j.tile_d);
        };
        const uint32_t nthreads = unsw_bytes >= (512u << 10) && unsw_jobs.size() >= 8
                                      ? std::clamp(std::thread::hardware_concurrency() / 2, 1u, 6u) : 1u;
        if (nthreads > 1) {
            std::atomic<size_t> next{0};
            const auto worker = [&] {
                for (size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < unsw_jobs.size();) run(i);
            };
            std::vector<std::thread> pool;
            for (uint32_t t = 1; t < nthreads; t++) pool.emplace_back([&worker] { helper_thread_start(), worker(); });
            worker();
            for (std::thread& t : pool) t.join();
        } else {
            for (size_t i = 0; i < unsw_jobs.size(); i++) run(i);
        }
        for (const FlushJob& f : unsw_flush) flush_mapped_range(f.a, f.off, f.n);
        const int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - u0).count();
        st_unswizzle_bytes += (int64_t)unsw_bytes;
        st_unswizzle_ns += ns;
        static std::atomic<int> told{0};
        if (told.fetch_add(1, std::memory_order_relaxed) < 12)
            logf("vk: texture #%u %#llx %ux%u x%u: %zu pieces (%llu KB) unswizzled on %u threads in %.1f ms (RX_VK_UNSWIZZLE_LAYERS)",
                 tex.id, (unsigned long long)tex.gpu, tex.width, tex.height, tex.layers, unsw_jobs.size(),
                 (unsigned long long)(unsw_bytes >> 10), nthreads, ns / 1e6);
    }
    if (!copies.empty()) {
        texture_resident_flush(&tex);
        checkpoint_mark(upload_cmd(), tex.gpu, 'u');
        const VkImageLayout up_layout = ds_layout(&tex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        up_guard.begin(upload_cmd(), &tex, up_layout, false);   // (DS1: never discarded here: what a partial upload leaves stays)
        vkCmdCopyBufferToImage(upload_cmd(), buffer, tex.image, up_layout, (uint32_t)copies.size(),
                               copies.data());
    }
    return true;
}

/// What the CPU wrote of a texture's storage since gen, as byte ranges from its start. A texture in a virtual
/// (sparse) pool is looked at page by page through its mapping, and is all dirty when its mapping changed.
// (2026-11-21) whether texture_dirty's last answer on this thread was only pages of a virtual pool mapped anew, none the CPU wrote
static thread_local bool tl_dirty_remap_only = false;
bool texture_dirty(Texture& tex, uint32_t gen, Ranges& out) {
    out.clear();
    tl_dirty_remap_only = false;
    constexpr uint64_t kVirtual = 1ull << 40, kVPage = 1ull << 16;
    if (tex.gpu < kVirtual) {
        memory_written_runs(tex.guest, tex.guest_size, gen, out);
        return !out.empty();
    }
    // (the page walk only when the GPU mappings changed: the terrain's sparse arrays span over 1 GB, 64 KB pages,
    // and were walked every recording; between changes, runs of contiguous guest memory are checked)
    const uint32_t maps_gen = host->maps_generation() + host->vmap_generation();
    if (tex.runs_maps_gen != maps_gen) {
        tex.runs_maps_gen = maps_gen;
        tex.runs.clear();
        uint64_t sig = 0x5157;
        // (the pages whose mapping changed: only those are dirty. The course maps' sparse pools are remapped every
        // ~15 s at the title, a few pages at a time, and each remap re-uploaded all of six 349 MB maps)
        const size_t npages = (size_t)((tex.guest_size + kVPage - 1) / kVPage);
        const bool had_map = tex.page_map.size() == npages;
        if (!had_map) tex.page_map.assign(npages, 0);
        Ranges remapped;
        for (uint64_t off = 0; off < tex.guest_size; off += kVPage) {
            const uint64_t n = std::min(kVPage, tex.guest_size - off);
            const uint64_t g = host->gpu_guest(tex.gpu + off);
            sig = mix(sig, g);
            uint64_t& was = tex.page_map[(size_t)(off / kVPage)];
            if (had_map && was != g) {
                if (!remapped.empty() && remapped.back().second == off) remapped.back().second = off + n;
                else remapped.push_back({off, off + n});
            }
            was = g;
            if (!g) continue;
            Texture::Run& last = tex.runs.empty() ? tex.runs.emplace_back(Texture::Run{off, g, 0}) : tex.runs.back();
            if (last.off + last.n == off && last.guest + last.n == g) last.n += n;
            else tex.runs.push_back({off, g, n});
        }
        std::erase_if(tex.runs, [](const Texture::Run& r) { return r.n == 0; });
        {   // (RX_VK_LOG_REMAP=1: a big texture's pages mapped anew: to which guest memory, and what images are there)
            static const bool log_remap = env_on("RX_VK_LOG_REMAP");
            static int logged;
            if (log_remap && had_map && !remapped.empty() && tex.guest_size >= (32ull << 20) && logged < 120) {
                for (size_t i = 0; i < remapped.size() && i < 4 && logged < 120; i++, logged++) {
                    const uint64_t g = host->gpu_guest(tex.gpu + remapped[i].first);
                    std::string there;
                    for (const auto& kv : textures) {   // (images over that guest memory, by their storage)
                        const Texture* o = kv.second.get();
                        if (o == &tex || !g || o->gpu >= (1ull << 40) || g < o->gpu || g >= o->gpu + o->guest_size) continue;
                        char b[160];
                        snprintf(b, sizeof b, " #%u %#llx %ux%u x%u NVN %#x%s%s;", o->id, (unsigned long long)o->gpu, o->width,
                                 o->height, o->layers, o->nvn_format, o->gpu_written ? " rendered" : "",
                                 o->uploaded ? " uploaded" : "");
                        if (there.size() < 400) there += b;
                    }
                    logf("vk: remap of #%u %#llx %ux%u NVN %#x: +%#llx..+%#llx now at guest %#llx%s%s", tex.id,
                         (unsigned long long)tex.gpu, tex.width, tex.height, tex.nvn_format,
                         (unsigned long long)remapped[i].first, (unsigned long long)remapped[i].second, (unsigned long long)g,
                         g ? "" : " (unmapped)", there.empty() ? " (no image there)" : there.c_str());
                }
            }
        }
        if (sig != tex.map_sig) {   // (pages mapped or unmapped since; gen 0 asks what was ever written)
            tex.map_sig = sig;
            if (gen && !had_map) {
                out.assign(1, {0, tex.guest_size});
                return true;
            }
            if (gen) out = remapped;   // (and below, what the CPU wrote in the pages mapped all along)
        }
    }
    static thread_local Ranges in_run;
    const size_t remaps = out.size();
    for (const Texture::Run& r : tex.runs) {
        in_run.clear();
        memory_written_runs(r.guest, r.n, gen, in_run);
        for (const auto& [lo, hi] : in_run) {
            if (out.size() > remaps && out.back().second == r.off + lo) out.back().second = r.off + hi;
            else out.push_back({r.off + lo, r.off + hi});
        }
    }
    tl_dirty_remap_only = remaps && out.size() == remaps;
    if (remaps && out.size() > remaps) {   // (the two lists in order, overlaps merged)
        std::sort(out.begin(), out.end());
        Ranges merged;
        for (const auto& r : out) {
            if (!merged.empty() && r.first <= merged.back().second) merged.back().second = std::max(merged.back().second, r.second);
            else merged.push_back(r);
        }
        out.swap(merged);
    }
    return !out.empty();
}

// (bumped when textures go: what was resolved to them goes stale. 2026-11-21, base PS5: with which texture each bump was for
// (gone_ring.h), so that a cached view or a kept descriptor set whose own textures did not go stands through the evictions and
// render-target turnover of nearly every frame. RX_VK_GONE_RING=0: every bump for all of them, as before)
bool gone_ring_on() {
    static const bool on = [] {
        const char* e = getenv("RX_VK_GONE_RING");
        const bool v = !(e && atoi(e) == 0);
        logf("vk: texture destroy generations %s (RX_VK_GONE_RING%s)", v ? "remember their texture: caches of other textures stand"
                                                                        : "are for every texture, as before", v ? "=0: as before" : "");
        return v;
    }();
    return on;
}
gone_ring::Ring<Texture> destroy_gens(1);
const int kPlaceholderTag = 0;   // (a bump for the views resolved to the upload placeholder: only those, which hold no texture)
void destroy_bump(const void* what) { destroy_gens.bump(gone_ring_on() ? what : nullptr); }
// (CN1, 2026-11-24: Longshot #2343's compaction half, nightly-786) A compaction pass names each texture it moves (destroy_bump
// of that texture, before its image changes) instead of one bump for all at the pass's end: with RX_VK_COMPACT=1 every pass
// made every recording thread's handle hits and every kept descriptor set stale, so the next frame looked every texture up
// again and built its descriptors again (upstream: 11 ms of lookups and 12 ms of descriptors in the frame after). A pass that
// moves more than the ring's window (256) leaves the older ones stale, as before (gone_ring.h kept). Needs RX_VK_GONE_RING
// (on); RX_VK_COMPACT_NAMED=0: one bump for all, as before
bool compact_names_moved() {
    static const bool on = [] { const char* e = getenv("RX_VK_COMPACT_NAMED"); return gone_ring_on() && !(e && env_value_off(e)); }();
    return on;
}

/// (longshot #943: `completed`, the newest submission the GPU has finished. A render target's image it is done with goes to the
/// pool now, not at the next present: the next frame is recorded between the two, and its target of the same shape made a new
/// image while this one waited, to be destroyed unused later. One the GPU may still read waits in the dead list as before)
void destroy_later(Texture& tex, uint64_t completed) {
    destroy_bump(&tex);
    Dead d{tex.last_value, tex.image, tex.allocation, {}, {}};
    if (tex.pool_key && tex.allocation && tex.sparse_chunks.empty() && pool_cap()) {   // (a render target's: to the pool, its views too)
        d.pool_key = tex.pool_key, d.view_map = std::move(tex.views), d.bytes = tex.bytes + tex.pad;
        tex.views.clear();
    } else {
        for (auto& kv : tex.views)
            if (kv.second) d.views.push_back(kv.second);
    }
    d.memory = tex.sparse_chunks;
    if (d.pool_key && d.value <= completed) pool_put(d);
    else dead.push_back(std::move(d));
    for (const auto& attachment : tex.block_attachments)
        dead.push_back(Dead{tex.last_value, attachment.image, attachment.allocation, {}, {}});
    total_bytes -= std::min(total_bytes, tex.bytes + tex.pad);
}

void vw_forget(const Texture& t);   // (below: a destroyed texture leaves the list of GPU-written ones)
void forget_gpu(Texture* tex) {
    {
        std::lock_guard lk(gpu_wrote_mu);
        const int mode = tex_btree_fast_cur_mode();
        sync_gpu_wrote_mode_locked(mode);
        if (mode != 1) gpu_wrote.forget(tex->id, tex->gpu, tex->gpu + tex->guest_size);
        if (mode != 0) gpu_wrote_btree.forget(tex->id, tex->gpu, tex->gpu + tex->guest_size);
    }
    vw_forget(*tex);
    reuse_drop(*tex);
    auto [a, b] = by_gpu.equal_range(tex->gpu);
    for (auto it = a; it != b; ++it)
        if (it->second == tex) {
            by_gpu.erase(it);
            break;
        }
}

/// (as_target: texture_get's for a render target or a copy's destination, not for sampling: its image goes to the render targets'
/// blocks, and to the target pool when its texture goes)
/// (longshot) a size and sample count Vulkan can make on this GPU: they come from the game's texture (its width a u32 it
/// reads from a file), and past the device's limits vkCreateImage is undefined, and the uploads' buffers grew with them
bool texture_size_ok(VkImageType type, uint32_t w, uint32_t h, uint32_t z, uint32_t layers, int samples) {
    const VkPhysicalDeviceLimits& lim = dev.props.limits;
    const uint32_t most = type == VK_IMAGE_TYPE_1D ? lim.maxImageDimension1D
                        : type == VK_IMAGE_TYPE_3D ? lim.maxImageDimension3D : lim.maxImageDimension2D;
    return w <= most && h <= most && z <= lim.maxImageDimension3D && layers <= lim.maxImageArrayLayers &&
           (samples <= 1 || samples == 2 || samples == 4 || samples == 8 || samples == 16);
}
/// One mip level in texels (bw = bh = 1), or whole blocks for a compressed image.
/// Round each mip extent up separately: even a 1x1 BC/ASTC level occupies one block.
/// (Counted as texels, an ASTC image the GPU samples itself was 16 bytes a texel, 16 to 144 times its size, and
/// BC1/BC4 twice theirs: tests/test_native_astc_texture_count.py)
uint64_t texture_level_units(uint32_t w, uint32_t h, uint32_t d, uint32_t bw, uint32_t bh) {
    w = std::max(1u, w), h = std::max(1u, h), d = std::max(1u, d), bw = std::max(1u, bw), bh = std::max(1u, bh);
    return (uint64_t)((w + bw - 1) / bw) * ((h + bh - 1) / bh) * d;
}
/// (longshot) the PC's RAM in bytes, read once; 0 when it cannot be read
uint64_t system_ram_bytes() {
    static const uint64_t v = [] {
        uint64_t ram = 0;
#if defined(_WIN32)
        MEMORYSTATUSEX m{};
        m.dwLength = sizeof m;
        if (GlobalMemoryStatusEx(&m)) ram = m.ullTotalPhys;
#else
        if (FILE* f = fopen("/proc/meminfo", "r")) {
            char line[256];
            unsigned long long kb = 0;
            while (fgets(line, sizeof line, f))
                if (sscanf(line, "MemTotal: %llu kB", &kb) == 1) {
                    ram = (uint64_t)kb << 10;
                    break;
                }
            fclose(f);
        }
#endif
        return ram;
    }();
    return v;
}
bool low_vram_texture_mips() {
    static const bool disabled = [] {
        const char* e = getenv("RX_VK_LOW_VRAM_MIPS");
        return e && env_value_off(e);
    }();
    // A driver budget, sampled once, not the card's physical capacity. The
    // preset is checked for each texture so changing it in the menu still works.
    static const bool small = [] {
        uint64_t used = 0, allowed = 0;
        return vram_usage(&used, &allowed) && allowed && allowed <= (4ull << 30) + (512ull << 20);
    }();
    // (longshot) An integrated GPU's budget is a share of the system's RAM, which the game shares: an i3-1115G4's UHD Graphics
    // with 16 GB was allowed 7.4 GB, past the 4.5 GiB, while the game, 2 GB of textures and the driver held 12-13 GB and
    // Windows paged the game out (3-6 fps). With 16 GB of RAM or less it counts as small whatever the driver allows
    static const bool shared = dev.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU && system_ram_bytes() &&
                               system_ram_bytes() <= (16ull << 30);
    // (Minimum's settings, opts.budget 1: Minimum, Auto (this PC) at Minimum's tier, or Custom after either, which keeps them: the
    // Debug tab's Set up for a weak laptop leaves the preset on Custom)
    return !disabled && (small || shared) && (opts.preset == 1 || opts.budget == 1);
}

/// (2026-11-26, Longshot #1367) The static shadow map's side in % of the game's: 75 on the base PS5 (9216 x 9216, 126 MB less;
/// the console's memory is the textures' and the game's at once), 100 elsewhere. RX_VK_SHADOW_MAP_SIZE=100, 75 or 50 (50: 216 MB
/// less, the grass's and branches' shadows on the ground visibly coarser and stepped upstream); any other value is ignored
uint32_t shadow_map_pct() {
    static const uint32_t pct = [] {
#ifdef __PROSPERO__
        uint32_t v = 75;
#else
        uint32_t v = 100;
#endif
        if (const char* e = getenv("RX_VK_SHADOW_MAP_SIZE"); e && *e) {
            const int n = atoi(e);
            if (n == 50 || n == 75 || n == 100) v = (uint32_t)n;
            else logf("vk: RX_VK_SHADOW_MAP_SIZE=%s ignored (not 100, 75 or 50)", e);
        }
        logf("vk: the static shadow map at %u%% of its side (RX_VK_SHADOW_MAP_SIZE)", v);
        return v;
    }();
    return pct;
}
Texture* create(const Key& key, const nvn_tex* t, VkFormat vf, bool astc, int bw, int bh, int bpb, bool as_target) {
    PROF_EXACT();   // (texture_get's slow path: PROF_TEXGET samples the rest)
    auto tex = std::make_unique<Texture>();
    Texture& x = *tex;
    x.gpu = t->gpu, x.d = t->d, x.L = t->L, x.nvn_format = t->d.format;
    x.guest = host->gpu_guest(t->gpu);
    x.guest_size = t->L.size;
    x.astc = astc, x.block_w = bw, x.block_h = bh, x.bpb = bpb;
    int from = 0;
    vf = widened(vf, &from);
    const bool depth = is_depth_format(vf);
    x.format = image_format_of(vf, astc);
    x.aspect = !depth ? VK_IMAGE_ASPECT_COLOR_BIT
             : vf == VK_FORMAT_S8_UINT ? VK_IMAGE_ASPECT_STENCIL_BIT
             : has_stencil(vf) ? VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT
                               : VK_IMAGE_ASPECT_DEPTH_BIT;
    const nvn_texdesc& d = t->d;
    x.width = std::max(1u, d.width);
    x.height = std::max(1u, d.height);
    switch (d.target) {
    case NVN_TEXTURE_TARGET_1D: x.type = VK_IMAGE_TYPE_1D, x.height = 1; break;
    case NVN_TEXTURE_TARGET_1D_ARRAY: x.type = VK_IMAGE_TYPE_1D, x.layers = std::max(1u, d.height), x.height = 1; break;
    case NVN_TEXTURE_TARGET_2D_ARRAY: case NVN_TEXTURE_TARGET_2D_MULTISAMPLE_ARRAY: x.layers = std::max(1u, d.depth); break;
    case NVN_TEXTURE_TARGET_CUBEMAP: x.layers = 6; break;
    case NVN_TEXTURE_TARGET_CUBEMAP_ARRAY: x.layers = std::max(6u, d.depth); break;
    case NVN_TEXTURE_TARGET_3D: x.type = VK_IMAGE_TYPE_3D, x.depth = std::max(1u, d.depth); break;
    default: break;
    }
    const uint32_t max_dim = std::max({x.width, x.height, x.depth});
    const uint32_t max_levels = 1 + (uint32_t)std::floor(std::log2((double)max_dim));
    x.levels = nvn_tex_is_linear(&d) ? 1 : std::clamp<uint32_t>(d.levels, 1, max_levels);
    {   // huge textures leave out their top levels: wider than RX_VK_TEX_MAX_DIM (default 2048) once they would take
        // 64 MB, and down to RX_VK_TEX_MAX_MB (default 512) whatever their size (MKW's terrain material arrays are
        // 8192 x 8192 x 68 ASTC: 24 GB as RGBA8)
        const bool small_mips = low_vram_texture_mips();
        static const char* dim_env = getenv("RX_VK_TEX_MAX_DIM");
#ifdef __PROSPERO__
        // (base PS5) at most 1536: RX_VK_TEX_MAX_DIM=2048 took the whole console down (2026-11-18). With BC1/BC7,
        // SIEVE, and RX_VK_DEAD_IMPORTS (250.log: 869-2205 MB free), 1536 safely unlocks the two 1365x1365x90 terrain
        // material arrays (+237 MB total, loaded once and resident) while still blocking 2048+. Default remains 1024
        // when unset; title/longshot_env.txt opts into 1536.
        static const uint32_t max_dim = [] {
            const uint32_t want = dim_env ? (uint32_t)atoi(dim_env) : 1024u;
            if (want > 1536u) logf("vk: RX_VK_TEX_MAX_DIM=%u is over the console's 1536: 1536 used", want);
            return std::min(want ? want : 1024u, 1536u);
        }();
#else
        const uint32_t max_dim = dim_env ? (uint32_t)atoi(dim_env) : small_mips ? 1024 : 2048;
#endif
        static const uint64_t max_bytes = (uint64_t)(getenv("RX_VK_TEX_MAX_MB") ? atoi(getenv("RX_VK_TEX_MAX_MB")) : 1536) << 20;
        const bool blocks = !astc && (is_bc(x.format) || is_astc(x.format));
        const uint32_t texel = astc ? 4 : blocks ? bpb : std::max(1, bpb / std::max(1, bw * bh));
        auto bytes_at = [&](uint32_t skip) {
            uint64_t px = 0;
            for (uint32_t l = skip; l < x.levels; l++)
                px += texture_level_units(x.width >> l, x.height >> l, x.depth >> l,
                                          blocks ? (uint32_t)bw : 1u, blocks ? (uint32_t)bh : 1u);
            return px * x.layers * texel * std::max(1, d.samples);
        };
        // (decoded ASTC only by size: uncompressed maps may be read at exact texel coordinates, and the GPU may
        // render into them, where a level left out is wrong)
        // (a 2D array too big to keep whole, in a format with sparse residency: kept whole, as a sparse image)
        if (!astc && !depth && dev.sparse_images && x.type == VK_IMAGE_TYPE_2D && x.layers > 1 && d.samples <= 1 &&
            bytes_at(0) > max_bytes) {
            VkImageUsageFlags u = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
            if (!is_bc(x.format)) u |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
            uint32_t np = 0;
            vkGetPhysicalDeviceSparseImageFormatProperties(dev.physical, x.format, VK_IMAGE_TYPE_2D, VK_SAMPLE_COUNT_1_BIT,
                                                           u, VK_IMAGE_TILING_OPTIMAL, &np, nullptr);
            x.sparse = np > 0;
        }
        // (RX_VK_TEX_SKIP_MB: from how many MB as RGBA8 a decoded ASTC texture wider than max_dim loses its top levels;
        // 8 on Minimum with a small driver budget, otherwise 64. A 3072-square image is about 48 MB decoded:
        // below 64, and too wide for the BC3 scratch. Explicit overrides keep main's existing parsing.)
        static const char* skip_env = getenv("RX_VK_TEX_SKIP_MB");
        const uint64_t skip_from = (uint64_t)(skip_env ? atoi(skip_env) : small_mips ? 8 : 64) << 20;
        while (!x.sparse && astc && x.skip + 1 < x.levels && bytes_at(x.skip) > skip_from &&
               (std::max(x.width, x.height) >> x.skip) > max_dim)
            x.skip++;
#ifdef __PROSPERO__
        if (astc && !x.sparse) {   // (memory short: small for now, ps5_tex_reserve)
            const uint64_t room = hos_ps5_direct_room(), reserve = ps5_tex_reserve();
            // (2026-11-23, T1) tiers, not 128 at once under the reserve: Castle Town sits at 900-1000 MB free of the 1024 kept,
            // and 2000 new textures made at 128 texels (the rock path as mush, newlogs5.log) stayed so, for they are made again
            // at their own size only over 1280 MB free. Now 512 while over 7/8 of the reserve free (896 MB, about where the town
            // already sat: a 1024 texture takes a quarter of its memory, the top level left out), 128 while over half (512 MB),
            // 32 under that, as before. The 512s stop at 896 MB free, so the textures settle no lower than the runs so far did.
            // The guard is the room, looked at for every texture: as it falls the cap falls with it. RX_VK_PRESS_TIERS=0: 128
            // under the reserve and 32 under half of it, as before
            static const bool tiers = !getenv("RX_VK_PRESS_TIERS") || atoi(getenv("RX_VK_PRESS_TIERS")) != 0;
            uint32_t cap = room < reserve / 2 ? 32 : (tiers && room >= reserve / 8 * 7) ? 512 : 128;
            // (2026-11-29, AC1, after VIctory's own cap for aux maps) Normal, roughness, occlusion and mask maps (linear ASTC; the
            // colour ones are sRGB) lose detail first: a level less on them shows far less than on the colour. Under the reserve
            // they take a quarter of the colour's cap (32 at least); in the band over it (BE1) they are made at 512 already, while
            // the colour is made whole. RX_VK_PRESS_AUX=0: one cap for all, as before
            // (UI1) and not a texture of the interface's kind: uneven sides or fewer than four levels (fonts, icons, menus,
            // the HUD), which the caps turned to mush. RX_VK_PRESS_UI=0: those capped too, as before
            static const bool aux_first = !getenv("RX_VK_PRESS_AUX") || atoi(getenv("RX_VK_PRESS_AUX")) != 0;
            static const bool ui_spared = !getenv("RX_VK_PRESS_UI") || atoi(getenv("RX_VK_PRESS_UI")) != 0;
            const bool color = x.nvn_format >= 0x87 && x.nvn_format <= 0x94;
            {   // (AC1's check: how many of the game's ASTC textures are colour (sRGB) and how many aux (linear), by count and MB)
                static std::atomic<uint64_t> n_c{0}, n_a{0}, b_c{0}, b_a{0};
                (color ? n_c : n_a)++, (color ? b_c : b_a) += bytes_at(0);
                const uint64_t n = n_c + n_a;
                if (n == 64 || ((n & (n - 1)) == 0 && n >= 256))
                    logf("vk: ASTC textures so far: %llu colour (sRGB, %llu MB as RGBA8) and %llu aux (linear: normal, roughness, masks; "
                         "%llu MB) (AC1)", (unsigned long long)n_c.load(), (unsigned long long)(b_c.load() >> 20),
                         (unsigned long long)n_a.load(), (unsigned long long)(b_a.load() >> 20));
            }
            // (UI1b, lsfg12.log: uneven sides alone took 768x768 and 576x576 world textures with 10 levels, 1800 of them spared
            // while memory was short; the interface's have few levels, so that is the test now)
            const bool ui_like = ui_spared && x.levels < 4;
            bool short_now = room < reserve;
            if (aux_first && !color) {
                if (short_now) cap = std::max(32u, cap / 4);
                else if (room < reserve + ps5_evict_band()) cap = 512, short_now = true;
            }
            if (ui_like) {
                if (short_now) {
                    static std::atomic<uint64_t> n_ui{0};
                    const uint64_t n = ++n_ui;
                    if (n <= 3 || n % 200 == 0)
                        logf("vk: memory short, an interface-like texture %ux%u x%u levels kept whole (%llu so far, UI1)", x.width,
                             x.height, x.levels, (unsigned long long)n);
                }
                short_now = false;
            }
            while (short_now && x.skip + 1 < x.levels && (std::max(x.width, x.height) >> x.skip) > cap) x.skip++, x.pressed = true;
            bool tp_remake = false;   // (TP2)
            if (tp_budget() && !as_target) {
                std::lock_guard lk(tp_mu);
                if (const auto it = tp_remaking.find(t->gpu); it != tp_remaking.end()) tp_remake = true, tp_remaking.erase(it);
            }
            if (!x.pressed && tp_budget() && !as_target && !tp_remake && !ui_like && !in_zone_full_load()) {   // (TP1; UI1; ZONE_FULL_LOAD)
                static const uint32_t tp_cap = getenv("RX_VK_TEX_FIRST_SMALL_CAP") ? std::max(64, atoi(getenv("RX_VK_TEX_FIRST_SMALL_CAP"))) : 256;
                const uint64_t f = texture_frame_no();
                if (tp_frame.exchange(f, std::memory_order_relaxed) != f) tp_bytes.store(0, std::memory_order_relaxed);
                if (tp_bytes.load(std::memory_order_relaxed) + bytes_at(x.skip) > tp_budget()) {
                    while (x.skip + 1 < x.levels && (std::max(x.width, x.height) >> x.skip) > tp_cap) x.skip++, x.first_small = true;
                    if (x.first_small) {
                        x.pressed = true;
                        x.small_frame = f;   // (FT1)
                        tp_last_small.store(f, std::memory_order_relaxed);   // (TP5)
                        const uint64_t n = ++tp_small_n;
                        if (n <= 5 || n % 500 == 0)
                            logf("vk: a frame's new textures past %llu MB: the rest made at %u texels at most first, at their own size a "
                                 "few frames later (%llu so far, %llu made again; RX_VK_TEX_FIRST_SMALL_MB)",
                                 (unsigned long long)(tp_budget() >> 20), tp_cap, (unsigned long long)n,
                                 (unsigned long long)tp_restored_n.load());
                    }
                }
                tp_bytes.fetch_add(bytes_at(x.skip), std::memory_order_relaxed);
            }
            if (x.pressed && !x.first_small) {
                const uint64_t n = ++ps5_pressed_n;
                if (n <= 5 || n % 200 == 0)
                    logf("vk: memory short (%llu MB free, %llu kept for the game): ASTC textures made at %u texels at most for now "
                         "(%llu so far, %llu made again at their own size)", (unsigned long long)(room >> 20),
                         (unsigned long long)(reserve >> 20), cap, (unsigned long long)n, (unsigned long long)ps5_restored_n.load());
            }
        }
#endif
        while (!x.sparse && x.skip + 1 < x.levels && bytes_at(x.skip) > max_bytes) x.skip++;
        if (x.skip) {
            static int logged;
            if (logged++ < 40)
                logf("vk: texture %#llx %ux%ux%u x%u (NVN %#x, %llu MB): its %u top level(s) left out (%llu MB)",
                     (unsigned long long)t->gpu, x.width, x.height, x.depth, x.layers, d.format,
                     (unsigned long long)(bytes_at(0) >> 20), x.skip, (unsigned long long)(bytes_at(x.skip) >> 20));
            x.width = std::max(1u, x.width >> x.skip), x.height = std::max(1u, x.height >> x.skip);
            x.depth = std::max(1u, x.depth >> x.skip);
            x.levels -= x.skip;
        }
    }
    {   // (longshot, issue 1295; Longshot #1367) the static shadow map (12288 x 12288 D16, 288 MB) smaller: static_shadow_map.h,
        // shadow_map_pct
        const bool cand = static_shadow_map::candidate(x.type == VK_IMAGE_TYPE_2D, d.format, x.levels, x.layers,
                                                       d.samples, x.width, x.height);
        x.rt_pct = cand ? shadow_map_pct() : 100u;
#ifdef __PROSPERO__
        // (2026-11-30, SM1: the guard for RX_VK_SHADOW_MAP_SIZE=100 on the base PS5, the test of whether the 75 % map loses the
        // shadows near the camera (a building's facade lit up close, shadowed from afar: the user's video). The whole map is 126 MB
        // more: made whole only while free memory is over the reserve, the band and 640 MB; else at 75 % as before, said once)
        if (cand && x.rt_pct == 100 && hos_ps5_direct_room() < ps5_tex_reserve() + ps5_evict_band() + (640ull << 20)) {
            static int told;
            if (told++ < 4)
                logf("vk: the static shadow map asked whole (RX_VK_SHADOW_MAP_SIZE=100) but %llu MB free: made at 75 %% (SM1)",
                     (unsigned long long)(hos_ps5_direct_room() >> 20));
            x.rt_pct = 75;
        }
#endif
        if (x.rt_pct != 100) {
            const uint32_t w = static_shadow_map::side(x.width, x.rt_pct), h = static_shadow_map::side(x.height, x.rt_pct);
            static int logged;
            if (logged++ < 8)
                logf("vk: texture %#llx %ux%u D16 (NVN %#x), the static shadow map: made at %ux%u, %u%% (%llu MB less; "
                     "RX_VK_SHADOW_MAP_SIZE=100: whole)", (unsigned long long)t->gpu, x.width, x.height, d.format, w, h,
                     x.rt_pct, (unsigned long long)(((uint64_t)x.width * x.height * 2 - (uint64_t)w * h * 2) >> 20));
            x.width = w, x.height = h;
        }
    }
    if (!texture_size_ok(x.type, x.width, x.height, x.depth, x.layers, d.samples)) {
        static int logged;
        if (logged++ < 16)
            logf("vk: texture %#llx %ux%ux%u x%u samples %d (NVN %#x): larger than this GPU's images, not made",
                 (unsigned long long)t->gpu, x.width, x.height, x.depth, x.layers, d.samples, d.format);
        return nullptr;
    }
    x.samples = d.samples > 1 ? (VkSampleCountFlagBits)d.samples : VK_SAMPLE_COUNT_1_BIT;
    {   // (decoded ASTC as BC1/BC3/BC7: 2D, at most the scratch's size; #3259: 1 MB default on PS5 so 512x512+ ASTC
        // textures compress to BC1/BC7 while tiny 64x64-256x256 textures avoid 8-mip BC7 encode + 24-barrier storms
        // that caused 40-107 ms GPU slot-wait hitches in 250.log; 0 MB on PC)
#ifdef __PROSPERO__
        constexpr int kDefaultAstcBcMb = 1;
#else
        constexpr int kDefaultAstcBcMb = 0;
#endif
        static const uint64_t low = (uint64_t)(getenv("RX_VK_ASTC_BC_MB") ? std::max(0, atoi(getenv("RX_VK_ASTC_BC_MB"))) : kDefaultAstcBcMb) << 20;
        // (issue 519: on a card the driver gives under 6 GB, the finer ones too. An RTX 3050 Laptop (4 GB, 3.3 allowed)
        // held 1.75 GB of decoded ASTC in Goron City, drawn every frame: 5.6 GB used of 3.3, paged, 4 fps. As BC3, a
        // quarter. Now 8 GB cards and integrated GPUs too: astc_bc_policy.h. RX_VK_ASTC_BC_ALL=1 or 0 says so on any card)
        static const bool all = [] {
            if (const char* e = getenv("RX_VK_ASTC_BC_ALL")) return e[0] == '1';
            uint64_t used = 0, allowed = 0;
            if (!vram_usage(&used, &allowed)) allowed = 0;
            const bool integrated = dev.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
            const bool small = astc_bc_policy::all(allowed, integrated);
            if (small)
                logf("vk: %llu MB of VRAM allowed%s: all large ASTC textures kept as BC3", (unsigned long long)(allowed >> 20),
                     integrated ? ", an integrated GPU" : "");
            return small;
        }();
        const uint64_t min_bytes = (bw * bh >= 36 || all) ? low : 64ull << 20;
        uint64_t px = 0;
        for (uint32_t l = 0; l < x.levels; l++)
            px += (uint64_t)std::max(1u, x.width >> l) * std::max(1u, x.height >> l);
        // (not one with its top levels left out and a single layer: copies into those levels are blitted into its
        // first, which BC3 cannot take; trimmed, it is small)
        // (longshot-amd) AMD's drivers sample BC levels wrong when a level's block grid is not level 0's halved: 1365 texels
        // are 342 blocks, but level 2 (341 texels) is 86 blocks, not 342 >> 2 = 85. Ocarina's terrain material arrays
        // (1365 x 1365 x 90) then draw a grid of dark lines along the terrain's seams, worse in the distance (Lichii #448 found
        // it on an RX 6600 XT; an RX 6700 XT here). On AMD such a texture is encoded at the nearest size whose blocks halve
        // evenly down to its 16-texel levels (1365 -> 1536, 683 -> 768; 768 and 1536 stay) and keeps only the levels that
        // halve evenly: the game samples with normalized coordinates, so a resized level covers the same area. Where that
        // would grow it by more than a quarter, or past the scratch, it stays RGBA8. RX_VK_UNEVEN_RGBA8=1: RGBA8 instead of resizing.
        // OFF by default since v2.0.6: in v2.0.5 an RX 6700 XT's GPU time went from 10-13 ms to 70-100 ms a frame in play
        // with it (issue 823, logs of both versions), and AMD players saw rainbow ground (Discord). RX_VK_UNEVEN_BC=0: on
        // (every card); unset or 1: BC3 as in v2.0.4.
        using bc_levels::first_uneven;
        using bc_levels::even_size;
        const bool uneven = first_uneven(x.width, x.height, x.levels) < x.levels;
        static const bool amd_fix = [] {
            if (const char* e = getenv("RX_VK_UNEVEN_BC")) return e[0] == '0';
            return false;
        }();
        static const bool rgba8_instead = env_on("RX_VK_UNEVEN_RGBA8");
        // (longshot #3259, RX_VK_ASTC_BC_TRIMMED=1 default) Keep single-layer mip-trimmed ASTC textures as BC1/BC3/BC7
        // instead of blowing them up 4x-8x as uncompressed RGBA8 (especially impactful on PS5 under memory-pressure trim).
        static const bool bc_trimmed = [] { const char* e = getenv("RX_VK_ASTC_BC_TRIMMED"); return !(e && env_value_off(e)); }();
        // (251.log L1139: temporary TP1 first_small 128px turn thumbnails are ~85 KB as RGBA8 and replaced seconds later;
        // skipping BC encode on them avoids 8-mip BC7/BC1 encode + 24-barrier GPU stalls during sudden 180-degree turns.)
        const bool bc_candidate = astc && !x.first_small && (bc_trimmed || !(x.skip && x.layers == 1)) && x.type == VK_IMAGE_TYPE_2D &&
                                  x.samples == VK_SAMPLE_COUNT_1_BIT && x.width <= kBcDim && x.height <= kBcDim &&
                                  px * x.layers * 4 >= min_bytes;
        if (bc_candidate && uneven && amd_fix) {
            const uint32_t ew = even_size(x.width, x.levels), eh = even_size(x.height, x.levels);
            const uint32_t el = first_uneven(ew, eh, x.levels);
            const bool resize = ew != x.width || eh != x.height;
            static int n_resized, n_trimmed, n_rgba8;
            static uint64_t mb_saved;
            if (!rgba8_instead && ew <= kBcDim && eh <= kBcDim && ew * 4 <= x.width * 5 && eh * 4 <= x.height * 5 &&
                el >= 1 && bc_ready()) {
                uint64_t epx = 0;
                for (uint32_t l = 0; l < el; l++) epx += (uint64_t)std::max(1u, ew >> l) * std::max(1u, eh >> l);
                mb_saved += (px * x.layers * 4 - epx * x.layers) >> 20;
                int& n = resize ? n_resized : n_trimmed;
                n++;
                if (n <= 4 || (n & (n - 1)) == 0)
                    logf("vk: texture %#llx %ux%u x%u, %u levels: uneven BC block levels on AMD, as BC3 at %ux%u, %u levels "
                         "(%d resized, %d with fewer levels, %d as RGBA8; %llu MB less than RGBA8 so far)",
                         (unsigned long long)t->gpu, x.width, x.height, x.layers, x.levels, ew, eh, el, n_resized, n_trimmed,
                         n_rgba8, (unsigned long long)mb_saved);
                x.width = ew, x.height = eh, x.levels = el;
                x.bc = true, x.bc_resized = resize;
                x.format = astc_kept_format(t, bw, bh);
            } else {
                n_rgba8++;
                if (n_rgba8 <= 4 || (n_rgba8 & (n_rgba8 - 1)) == 0)
                    logf("vk: texture %#llx %ux%u x%u, %u levels: uneven BC block levels on AMD, kept as RGBA8 (%d so far)",
                         (unsigned long long)t->gpu, x.width, x.height, x.layers, x.levels, n_rgba8);
            }
        } else if (bc_candidate && bc_ready()) {
            x.bc = true;
            x.format = astc_kept_format(t, bw, bh);
        }
    }
    const VkFormatProperties fp = format_props(x.format);
    x.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) x.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    VkImageCreateFlags flags = 0;
    if (depth) {
        x.usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    } else if (!is_bc(x.format) && !is_astc(x.format)) {
        // (any format of the class may be a view: attachments and storage where one of them can)
        flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
        x.usage |= VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        if (x.samples == VK_SAMPLE_COUNT_1_BIT) x.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    } else {
        // Raw storage views address one compressed block per texel (8 or 16 bytes).
        flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT |
                 VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
        // (a re-encoded ASTC image's blocks are its own format's: BC1 8 bytes, BC7/BC3 16, whatever the ASTC source's)
        const int block_bytes_now = x.bc ? (linear_twin(x.format) == VK_FORMAT_BC1_RGBA_UNORM_BLOCK ? 8 : 16) : bpb;
        const VkFormat raw = block_bytes_now == 8 ? VK_FORMAT_R32G32_UINT : VK_FORMAT_R32G32B32A32_UINT;
        VkImageFormatProperties limits{};
        // (asked without STORAGE: AMD's driver checks that against the compressed format and says no, though it makes
        // the image and its raw views (RX 6600 XT, amdvlk); without them the game's BC encoders wrote nowhere and
        // Link's clothes showed stale blocks. If the image is then refused, it is made again without)
        // (RX_VK_BC_STORAGE=0: compressed images without it, as before v2.0.8 on AMD: issue 1278, an RX 6700 XT's GPU time 6-12 ms
        // a frame on v2.0.6 and 60-100 ms on v2.0.11, the game's BC encoders running there since 04675cf being the lead)
        static const bool bc_storage = !getenv("RX_VK_BC_STORAGE") || atoi(getenv("RX_VK_BC_STORAGE")) != 0;
        if (bc_storage && (format_props(raw).optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) &&
            vkGetPhysicalDeviceImageFormatProperties(dev.physical, x.format, x.type, VK_IMAGE_TILING_OPTIMAL,
                x.usage, flags, &limits) == VK_SUCCESS)
            x.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
        // Render to raw block views of 2D images. A 3D image's attachments use a separate uncompressed mip
        if (x.type != VK_IMAGE_TYPE_3D && (format_props(raw).optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)) {
            const VkResult r = vkGetPhysicalDeviceImageFormatProperties(dev.physical, x.format, x.type, VK_IMAGE_TILING_OPTIMAL,
                x.usage | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, flags, &limits);
            if (r == VK_SUCCESS) x.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            static int told;
            if (r != VK_SUCCESS && told++ < 4)
                logf("vk: BC image %ux%u (vk %d) as a raw colour attachment: the driver says %d", x.width, x.height,
                     (int)x.format, (int)r);
        }
    }
    if (x.type == VK_IMAGE_TYPE_2D && x.layers >= 6 && x.width == x.height && x.samples == VK_SAMPLE_COUNT_1_BIT)
        flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, x.cube = true;
    if (x.type == VK_IMAGE_TYPE_3D) {
        flags |= VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT;
        if (dev.view_2d_of_3d) flags |= VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT;
    }
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.flags = flags;
    ci.imageType = x.type;
    ci.format = x.format;
    ci.extent = {x.width, x.height, x.depth};
    ci.mipLevels = x.levels;
    ci.arrayLayers = x.layers;
    ci.samples = x.samples;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = x.usage;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    // (a render target's image, not compressed: from the pool when one of this create info waits there, above)
    const uint64_t pool_key = as_target && !x.sparse && pool_cap() && !is_bc(x.format) && !is_astc(x.format) &&
                                      (x.usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
                                  ? pool_key_of(ci)
                                  : 0;
    x.pool_key = pool_key;
    x.create_flags = ci.flags;
    // (longshot, RX_VK_COMPACT) an image that is not a render target's: from the textures' own pool, the one compacted
    const bool in_textures = compact_on() && !x.sparse && !(as_target && !is_bc(x.format) && !is_astc(x.format));
    if (x.sparse) {
        ci.flags |= VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT;
        bool ok = vkCreateImage(dev.device, &ci, nullptr, &x.image) == VK_SUCCESS;
        if (ok) {
            VkMemoryRequirements mr{};
            vkGetImageMemoryRequirements(dev.device, x.image, &mr);
            uint32_t n = 0;
            vkGetImageSparseMemoryRequirements(dev.device, x.image, &n, nullptr);
            std::vector<VkSparseImageMemoryRequirements> reqs(n);
            vkGetImageSparseMemoryRequirements(dev.device, x.image, &n, reqs.data());
            ok = false;
            for (const auto& r : reqs)
                if (r.formatProperties.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) x.sparse_req = r, ok = true;
            x.sparse_align = mr.alignment;
            x.sparse_type = UINT32_MAX;
            for (uint32_t i = 0; i < dev.memory.memoryTypeCount && x.sparse_type == UINT32_MAX; i++)
                if ((mr.memoryTypeBits >> i & 1) && (dev.memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
                    x.sparse_type = i;
            ok = ok && x.sparse_type != UINT32_MAX && x.sparse_align;
            if (!ok) vkDestroyImage(dev.device, x.image, nullptr), x.image = VK_NULL_HANDLE;
        }
        if (!ok) {
            logf("vk: sparse image %ux%u x%u levels %u format %d not made", x.width, x.height, x.layers, x.levels,
                 (int)x.format);
            return nullptr;
        }
        x.tiles.resize((size_t)x.layers * x.levels);
        x.tail_bound.assign(x.layers, 0);
        logf("vk: texture %#llx %ux%u x%u levels %u (NVN %#x): sparse, layers made resident as they are written "
             "(blocks %ux%u, mip tail from level %u, %llu KB%s)",
             (unsigned long long)t->gpu, x.width, x.height, x.layers, x.levels, d.format,
             x.sparse_req.formatProperties.imageGranularity.width, x.sparse_req.formatProperties.imageGranularity.height,
             x.sparse_req.imageMipTailFirstLod, (unsigned long long)(x.sparse_req.imageMipTailSize >> 10),
             x.sparse_req.formatProperties.flags & VK_SPARSE_IMAGE_FORMAT_SINGLE_MIPTAIL_BIT ? ", one for all layers" : " a layer");
    } else if (in_textures && create_image(ci, x.image, x.allocation, false, false, true)) {
        // (made in the textures' pool; one refused there is made as any other, below)
    } else if (!(pool_key && pool_take(pool_key, x.image, x.allocation, x.views)) && (st_pool_made += pool_key != 0, true) &&
               !create_image(ci, x.image, x.allocation, false, as_target && !is_bc(x.format) && !is_astc(x.format)) &&
               // (a compressed image refused: made again without its raw attachment usage, then without its raw storage
               // usage, as #1332 does; its raw views are then not made, as before)
               !((ci.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) && is_bc(x.format) &&
                 (ci.usage &= ~VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, x.usage = ci.usage, create_image(ci, x.image, x.allocation))) &&
               !((ci.usage & VK_IMAGE_USAGE_STORAGE_BIT) && (is_bc(x.format) || is_astc(x.format)) &&
                 (ci.usage &= ~VK_IMAGE_USAGE_STORAGE_BIT, x.usage = ci.usage, create_image(ci, x.image, x.allocation)))) {
        static int logged;
        if (logged++ < 16)
            logf("vk: image %ux%ux%u x%u levels %u format %d (NVN %#x) not made", x.width, x.height, x.depth, x.layers,
                 x.levels, (int)x.format, d.format);
        return nullptr;
    }
    // what it costs: whole blocks for native BC/ASTC and re-encoded BC3, texels for other images.
    // Re-encoded BC3 has 4x4, 16-byte blocks, not the source ASTC's block dimensions.
    const bool blocks = is_bc(x.format) || is_astc(x.format);
    const uint32_t unit_w = x.bc ? 4u : blocks ? (uint32_t)bw : 1u;
    const uint32_t unit_h = x.bc ? 4u : blocks ? (uint32_t)bh : 1u;
    uint64_t px = 0;
    for (uint32_t l = 0; l < x.levels; l++)
        px += texture_level_units(x.width >> l, x.height >> l, x.depth >> l, unit_w, unit_h);
    const uint32_t texel = x.bc ? (linear_twin(x.format) == VK_FORMAT_BC1_RGBA_UNORM_BLOCK ? 8 : 16) : astc ? 4 : std::max(1, from ? (from == 3 ? 4 : from == 6 ? 8 : 16) : bpb);
    x.bytes = x.sparse ? 0 : px * x.layers * texel * x.samples;   // (a sparse image's: as its layers are bound)
    // (the budget counts what the allocator gave it: the texels' 8% short of that over a scene's 2000 textures, 3228 MB counted for 3504
    // MB held, and a budget of 4035 MB took 4300. RX_VK_COUNT_BY_ESTIMATE=1: the texels)
    static const bool by_estimate = env_on("RX_VK_COUNT_BY_ESTIMATE");
    if (!x.sparse && !by_estimate) x.pad = std::max(x.bytes, allocation_size(x.allocation)) - x.bytes;
    total_bytes += x.bytes + x.pad;
    InitRedirect redirect;   // (a parallel replay's worker: into the earliest open segment's init command buffer)
    // into GENERAL, and cleared (a target the game renders into before writing it all reads zeros, not garbage)
    VkCommandBuffer cmd = upload_cmd();
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    const bool ds_new = depth && texture_ds_layouts();   // (DS1: TRANSFER_DST_OPTIMAL -> clear -> DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = ds_new ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = x.image;
    b.subresourceRange = {x.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &di);
    if (depth) {
        // (2026-11-22, the sky flash) a new depth image starts at the far plane (1.0), not at 0.0. OoT's depth is near 0 / far 1
        // (its clears are to 1.0). Its half-size depth (873x491 here) is a transient target the game clears only when it asks for it:
        // the depth copy (ddd080229f785e4d) writes all of it but the sky, and the clouds (1b1b8588d429cfed) test LEQUAL against the sky
        // part. On the console that memory still holds the last frame's far plane; here an image made again there started at 0.0 (the
        // nearest), every cloud fragment failed, and the clouds dropped out for the frame (sky-test-1..12: forcing their depth test, or
        // a clear before them, stopped it; a depth bias of any size did not). RX_VK_NEW_DEPTH=<value>: the value (0: as before)
        // (sky-test-13: every new depth image at 1.0 fixed the sky but washed the whole world white for single frames, a fog that
        // reads another depth image made again as all-far. So by default only the half-size ones (half the largest depth image made
        // so far, rounded either way, not square: the 873x491 of 1746x982 here) start at 1.0, the rest at 0.0 as before.
        // RX_VK_NEW_DEPTH=<value>: every new depth image at that value instead)
        static const char* nd = getenv("RX_VK_NEW_DEPTH");
        // (the sizes of the depth images made so far, not square ones: the shadow maps are square, the screen's are not)
        // (sky-test-14: half of ANY earlier one also took 436x245, a quarter-size depth, and the world still washed white for single
        // frames: only half of the LARGEST non-square one now, the screen's own depth: 873x491 of 1746x982)
        // (sky-test-23: "half of the LARGEST" broke after the Temple of Time: a larger depth image made there moved the mark, and back
        // in the field the 873x491 one started at 0.0 again, the clouds flashing. Now: half of ANY screen-sized one (non-square, 1024
        // wide or more) seen so far. 436x245 (half of 873x491, not screen-sized) stays out: at 1.0 it washed the world white)
        static std::mutex sizes_mu;
        static std::vector<std::pair<uint32_t, uint32_t>> screens;
        bool half = false;
        if (x.width != x.height && x.width >= 32 && x.height >= 32) {
            std::lock_guard lk(sizes_mu);
            if (x.width >= 1024 && screens.size() < 32 &&
                std::find(screens.begin(), screens.end(), std::make_pair(x.width, x.height)) == screens.end())
                screens.push_back({x.width, x.height});
            for (const auto& [w, h] : screens)
                half |= (x.width == w / 2 || x.width == (w + 1) / 2) && (x.height == h / 2 || x.height == (h + 1) / 2);
        }
        const float new_depth = nd ? (float)atof(nd) : half ? 1.0f : 0.0f;
        const VkClearDepthStencilValue z{new_depth, 0};
        vkCmdClearDepthStencilImage(cmd, x.image, ds_new ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL, &z, 1,
                                    &b.subresourceRange);
        static std::atomic<int> told{0};
        if (new_depth != 0.0f && told.fetch_add(1, std::memory_order_relaxed) < 40)
            logf("vk: new depth image %ux%u starts at depth %g (%s; RX_VK_NEW_DEPTH)", x.width, x.height, new_depth,
                 nd ? "RX_VK_NEW_DEPTH" : "half the size of the largest depth image, the far plane");
    } else if (!is_bc(x.format) && !is_astc(x.format)) {
        const VkClearColorValue z{};
        vkCmdClearColorImage(cmd, x.image, VK_IMAGE_LAYOUT_GENERAL, &z, 1, &b.subresourceRange);
    }
    if (!is_bc(x.format) && !is_astc(x.format)) {
        // (the clear finished before anything after it in this command buffer writes the image: the upload of its contents
        // comes right after, a copy into the same image. Two transfer writes with no barrier between them may run in either
        // order; NVIDIA's ran in order, AMD's (a fast clear) landed last, so a texture uploaded in the recording that made it
        // read zeros there. The menus' text is that case: the CPU writes each string's letters into a new R8 texture, which is
        // drawn once into the string's label, so every menu and title text was blank on AMD cards)
        b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        b.oldLayout = ds_new ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;
        b.newLayout = ds_new ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;
        vkCmdPipelineBarrier2(cmd, &di);
    }
    x.layout = ds_new ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;
    Texture* p = tex.get();
    redirect.done();
    static uint32_t ids;
    p->id = ++ids;
    p->first_seen = frame_no;
    st_made++;
    p->key_layout = key.layout, p->key_cls = key.cls;
    {   // (another image at this storage: what tells them apart; content one renders the other does not see)
        static int told;
        auto [a, e] = by_gpu.equal_range(p->gpu);
        for (auto it = a; it != e && told < 80; ++it) {
            const Texture* o = it->second;
            told++;
            logf("vk: texture #%u at %#llx beside #%u: %ux%ux%u x%u levels %u layout %#x class %#x NVN %#x target %d, "
                 "the other %ux%ux%u x%u levels %u layout %#x class %#x NVN %#x target %d%s",
                 p->id, (unsigned long long)p->gpu, o->id, p->width, p->height, p->depth, p->layers, p->levels,
                 key.layout, key.cls, d.format, d.target, o->width, o->height, o->depth, o->layers, o->levels,
                 o->key_layout, o->key_cls, o->nvn_format, o->d.target, o->gpu_written ? " (rendered)" : "");
        }
    }
    textures.emplace(key, std::move(tex));
    by_gpu.emplace(p->gpu, p);
    {
        std::lock_guard lk(gpu_wrote_mu);
        const int mode = tex_btree_fast_cur_mode();
        sync_gpu_wrote_mode_locked(mode);
        if (mode != 1) gpu_wrote.watch(p->id, p->gpu, p->gpu + p->guest_size);
        if (mode != 0) gpu_wrote_btree.watch(p->id, p->gpu, p->gpu + p->guest_size);
    }
    watch_tex(p, "made");
    if (remade_log_on()) {   // (one evicted not long ago, made again)
        std::lock_guard lk(evicted_mu);
        auto ev = evicted_at.find(evicted_key(p->gpu, p->width, p->height, p->nvn_format));
        if (ev != evicted_at.end()) {
            const uint64_t ago = frame_no - ev->second.frame;
            if (ago < 600) {
                remade[p] = ago;
                static int told;
                if (told++ < 300)
                    logf("vk: texture #%u %#llx %ux%u NVN %#x made again %llu frames after it was evicted (%s then)", p->id,
                         (unsigned long long)p->gpu, p->width, p->height, p->nvn_format, (unsigned long long)ago,
                         ev->second.rendered ? "rendered" : "not rendered");
            }
            evicted_at.erase(ev);
        }
    }
    static int logged;
    if (logged++ < 40 || textures.size() % 500 == 0 || p->bytes > (64ull << 20))
        logf("vk: texture %#llx %ux%ux%u x%u levels %u NVN %#x -> vk %d%s (%zu textures, %llu MB)",
             (unsigned long long)p->gpu, p->width, p->height, p->depth, p->layers, p->levels, d.format, (int)p->format,
             astc ? " (ASTC decoded)" : "", textures.size(), (unsigned long long)(total_bytes >> 20));
    return p;
}

} // namespace

std::atomic<uint64_t> work_epoch{0};
namespace {
// (each thread's own: the display thread's present records barriers too)
thread_local VkCommandBuffer last_barrier_cmd = VK_NULL_HANDLE;   // (the command buffer this thread's last full barrier went into, and the work count then)
thread_local uint64_t last_barrier_epoch = 0;
std::atomic<int64_t> st_barriers_made{0}, st_barriers_left_out{0};
} // namespace
void barrier_stats(int64_t* made, int64_t* left_out) {
    *made = st_barriers_made.load(std::memory_order_relaxed), *left_out = st_barriers_left_out.load(std::memory_order_relaxed);
}

// (longshot) A full barrier right after another one on the same command buffer, no command that does or orders GPU work in between
// (vk_work.h counts them), orders nothing the first did not: left out. The game's own barrier (end of a pass), then the next pass's
// start barrier, then a dispatch's, were two or three in a row. RX_VK_BARRIER_DEDUPE_OFF=1: all recorded, as before.
void full_barrier(VkCommandBuffer cmd, const char* why) {
    static const bool off = env_on("RX_VK_BARRIER_DEDUPE_OFF");
    const bool dedupe = !off && !par_active.load(std::memory_order_relaxed);   // (a parallel replay's threads share command buffers and the count)
    if (dedupe && cmd == last_barrier_cmd && work_epoch.load(std::memory_order_relaxed) == last_barrier_epoch) {
        st_barriers_left_out.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    st_barriers_made.fetch_add(1, std::memory_order_relaxed);
    GprofSpan gp(cmd, why);   // (RX_VK_PASS_TIMING: what a barrier costs the GPU that has nothing left to wait for)
    VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    b.srcStageMask = b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    d.memoryBarrierCount = 1;
    d.pMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &d);
    last_barrier_cmd = cmd, last_barrier_epoch = work_epoch.load(std::memory_order_relaxed);
}

namespace {
thread_local VkCommandBuffer last_pass_end_cmd = VK_NULL_HANDLE;   // (the command buffer this thread's last draw pass ended on, and the work count then)
thread_local uint64_t last_pass_end_epoch = 0;
std::atomic<int64_t> st_pass_relaxed{0};
} // namespace
void note_pass_end(VkCommandBuffer cmd) {
    last_pass_end_cmd = cmd, last_pass_end_epoch = work_epoch.load(std::memory_order_relaxed);
}
int64_t pass_barriers_relaxed() { return st_pass_relaxed.load(std::memory_order_relaxed); }
void pass_start_barrier(VkCommandBuffer cmd) {
    static const bool game = [] {
        const char* e = getenv("RX_VK_PASS_BARRIER");
        const bool on = e && !strcmp(e, "game");
        if (on) logf("vk: RX_VK_PASS_BARRIER=game: a draw pass right after another, no barrier of the game's between, waits in its fragment stages only");
        return on;
    }();
    if (!game || par_active.load(std::memory_order_relaxed) || cmd != last_pass_end_cmd ||
        work_epoch.load(std::memory_order_relaxed) != last_pass_end_epoch) {
        full_barrier(cmd, "barrier (pass start)");
        return;
    }
    // (the previous pass's writes, all stages, made visible to this pass's fragment-side stages; its vertex, task and mesh stages run
    // as soon as they can, as on the console's GPU)
    st_pass_relaxed.fetch_add(1, std::memory_order_relaxed);
    GprofSpan gp(cmd, "barrier (pass start, fragments)");
    VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                     VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    d.memoryBarrierCount = 1;
    d.pMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &d);
    last_barrier_cmd = VK_NULL_HANDLE;   // (not a full one: the next full barrier is not left out after it)
}

void texture_begin_recording(VkCommandBuffer upload, uint64_t value) {
    last_barrier_cmd = VK_NULL_HANDLE;
    last_pass_end_cmd = VK_NULL_HANDLE;   // (a new recording: its command buffers start afresh, whatever their handles held)
    up_cmd = upload;
    up_rec_id = next_rec_id.fetch_add(1, std::memory_order_relaxed);   // (DS1)
    if (value != rec_value) epoch++;   // (a submission's parts check a texture's memory once: nothing is collected between)
    rec_value = value;
    up_used = false;
    const int fast_mode = tex_btree_fast_refresh_mode();
    if (fast_mode != tex_btree_fast_last_begin_mode) {
        sync_gpu_wrote_mode(fast_mode);
        sync_gpu_owned_mode(fast_mode);
        tex_btree_fast_last_begin_mode = fast_mode;
    }
    memory_table_begin();
    memory_rb_recording_begun();   // (which readback pages its uploads may refresh: memory_rb_refresh)
}
VkCommandBuffer upload_command_buffer() {
    return upload_cmd();
}
bool texture_uploads_recorded() {
    if (memory_rb_refresh(up_cmd)) up_used = true;   // (PR 430: readback pages from guest memory, last of the uploads)
    memory_table_flush();   // (vk_memory.cpp: the page table's changes, after this recording's mirror copies)
    if (up_used) full_barrier(up_cmd);   // (before the recording that reads them)
    return up_used;
}

// (DS1, upstream #2705) RX_VK_DS_LAYOUTS=1: depth/stencil targets in DEPTH_STENCIL_ATTACHMENT_OPTIMAL / READ_ONLY_OPTIMAL /
// TRANSFER_*_OPTIMAL instead of GENERAL always, so the GPU keeps their HTILE (Hi-Z) compression and clears them fast. Off by
// default until a console run confirms it; off with the parallel replay (its segments record at once: one layout a texture
// cannot follow them). Read once: a texture's layout is tracked from its first recording on
bool texture_ds_layouts() {
    static const bool v = [] {
        const char* e = getenv("RX_VK_DS_LAYOUTS");
        bool on = e && atoi(e) != 0;
        const char* par = getenv("RX_VK_PARALLEL");
        if (on && par && atoi(par) > 1) {
            logf("vk: depth/stencil optimal layouts (RX_VK_DS_LAYOUTS) left off: the parallel replay (RX_VK_PARALLEL) is on");
            on = false;
        }
        if (on) logf("vk: depth/stencil targets in their optimal layouts, with fast clears %s (DS1, RX_VK_DS_LAYOUTS=1; "
                     "RX_VK_DS_FASTCLEAR=0: no LOAD_OP_CLEAR)", texture_ds_fastclear() ? "on" : "off");
        return on;
    }();
    return v;
}
bool texture_ds_fastclear() {
    static const bool v = !getenv("RX_VK_DS_FASTCLEAR") || atoi(getenv("RX_VK_DS_FASTCLEAR")) != 0;
    return v;
}
void texture_transition_layout(VkCommandBuffer cmd, Texture* tex, VkImageLayout target, bool discard) {
    if (!ds_tracked(tex) || !tex->image || !cmd) return;
    if (cmd != up_cmd && tex->layout_cmd_rec != up_rec_id) {
        tex->layout_cmd_rec = up_rec_id;
        tex->layout_before_cmd = tex->layout;
    }
    if (tex->layout == target && !discard) return;
    emit_layout_barrier(cmd, tex, tex->layout, target, discard);
    tex->layout = target;
}

int view_nvn_format(const nvn_tex* t, const nvn_view* v) {
    return v && v->set_format ? v->format : t->d.format;
}
unsigned view_level(const nvn_view* v) {
    return v && v->set_levels ? v->base_level : 0;
}
unsigned image_level(const Texture* tex, unsigned level) {
    return level > tex->skip ? std::min(level - tex->skip, tex->levels - 1) : 0;
}
unsigned view_layer(const nvn_view* v) {
    return v && v->set_layers ? v->min_layer : 0;
}

/// (2026-11-21, vk_draw.cpp twin_carry) the live texture of that storage and id, or null (gone, or another one there now)
Texture* texture_live(uint64_t gpu, uint32_t id) {
    auto [a, b] = by_gpu.equal_range(gpu);
    for (auto it = a; it != b; ++it)
        if (it->second && it->second->id == id) return it->second;
    return nullptr;
}
namespace {
inline bool texture_touch_quick_inline(Texture* tex, bool for_sampling) {
    if (tex->freed_listed || tex->reuse_retire) return false;   // (texture_touch takes it out of the reuse list)
    sieve_evict::touch(tex->sieve_visited, tex->last_frame, frame_no);   // (the same values whichever thread stores them)
    tex->last_value = rec_value;
    if (!for_sampling) return true;
    if (tex->gpu_written && !tex->released && !tex->only_cleared) return true;
    if (tex->upload_value == rec_value && tex->upload_seg > tl_seg) return false;
    return tex->uploaded && tex->checked_epoch == epoch;
}
}  // namespace

Texture* texture_get(const nvn_tex* t, bool for_sampling) {
    PROF_HOT(PROF_TEXGET);
    if (!t || !t->gpu || t->d.target == NVN_TEXTURE_TARGET_BUFFER) return nullptr;
    const int mode = tex_btree_fast_cur_mode();
    TexGetKey mk{};
    bool can_memo = false;
    if (mode != 0) {
        const bool linear = nvn_tex_is_linear(&t->d);
        const int clamped_samples = std::max(1, t->d.samples);
        can_memo = static_cast<uint32_t>(t->d.format) <= 0xFFFFu &&
                   static_cast<uint32_t>(t->d.target) <= 0xFFFFu &&
                   clamped_samples <= 0xFF &&
                   (linear || (t->L.tileH <= 0xFFu && t->L.tileD <= 0xFFu));
        if (can_memo) {
            mk.gpu = t->gpu;
            mk.width = t->d.width;
            mk.height = t->d.height;
            mk.depth = t->d.depth;
            mk.levels = t->d.levels;
            mk.stride = linear ? t->d.stride : 0;
            mk.format = static_cast<uint16_t>(t->d.format);
            mk.target = static_cast<uint16_t>(t->d.target);
            mk.samples = static_cast<uint8_t>(clamped_samples);
            mk.tile_h = linear ? 0 : static_cast<uint8_t>(t->L.tileH);
            mk.tile_d = linear ? 0 : static_cast<uint8_t>(t->L.tileD);
            mk.is_linear = linear ? ((t->d.flags & 0x40) ? 2 : 1) : 0;
        }
        if (mode == 1 && can_memo) {
            if (Texture* hit = tex_get_memo.lookup(mk, destroy_gens.generation())) {
                static const bool cpu_over_gpu = env_on("RX_VK_CPU_OVER_GPU");
                static const bool reupload_dim = [] {
                    unsigned rw = 0, rh = 0;
                    const char* e = getenv("RX_VK_REUPLOAD_DIM");
                    return e && sscanf(e, "%ux%u", &rw, &rh) == 2 && rw > 0;
                }();
                if (!cpu_over_gpu && !reupload_dim && texture_touch_quick_inline(hit, for_sampling)) return hit;
                return texture_touch(hit, for_sampling);
            }
        }
    }
    const VkFormatInfo fi = vk_format(t->d.format);
    if (fi.format == VK_FORMAT_UNDEFINED) {
        static int seen[256];
        if (t->d.format >= 0 && t->d.format < 256 && seen[t->d.format]++ < 2)
            logf("vk: NVN format %#x has no Vulkan format: its textures are left out", t->d.format);
        return nullptr;
    }
    int bw = 1, bh = 1;
    const int bpb = nvn_block_size(t->d.format, &bw, &bh);
    if (bpb <= 0) return nullptr;
    Key k{};
    k.gpu = t->gpu;
    k.target = (uint32_t)t->d.target;
    // (a cube map and a 2D array of 6 layers over the same storage are one image; MS targets stay apart)
    if (k.target == NVN_TEXTURE_TARGET_CUBEMAP) k.target = NVN_TEXTURE_TARGET_2D_ARRAY;
    if (k.target == NVN_TEXTURE_TARGET_CUBEMAP_ARRAY) k.target = NVN_TEXTURE_TARGET_2D_ARRAY;
    if (k.target == NVN_TEXTURE_TARGET_RECTANGLE) k.target = NVN_TEXTURE_TARGET_2D;
    k.width = t->d.width, k.height = t->d.height;
    k.depth = t->d.target == NVN_TEXTURE_TARGET_CUBEMAP ? 6 : t->d.depth;
    if (k.target == NVN_TEXTURE_TARGET_2D) k.depth = 1;
    k.levels = std::max(1u, t->d.levels);
    k.samples = std::max(1, t->d.samples);
    k.layout = nvn_tex_is_linear(&t->d) ? 0x80000000u | (t->d.stride ? t->d.stride : host->tex_linear_stride(&t->d))
                                        : t->L.tileH | t->L.tileD << 4;
    k.cls = format_class(fi.format, t->d.format, bpb, fi.astc);
    Texture* tex;
    auto it = textures.find(k);
    if (it == textures.end()) {
        tex = create(k, t, fi.format, fi.astc, bw, bh, bpb, !for_sampling);
        if (!tex) return nullptr;
        static const int64_t log_from = getenv("RX_VK_LOG_MADE") ? atoll(getenv("RX_VK_LOG_MADE")) : -1;
        static int made_logged;
        if (log_from >= 0 && (int64_t)frame_no >= log_from && made_logged++ < 300) {
            auto [a, e] = by_gpu.equal_range(tex->gpu);
            int others = 0;
            for (auto it = a; it != e; ++it) others += it->second != tex;
            logf("vk: made #%u %#llx %ux%ux%u x%u levels %u NVN %#x target %d tileH %u, first %s; %d other images at it",
                 tex->id, (unsigned long long)tex->gpu, t->d.width, t->d.height, t->d.depth, tex->layers, t->d.levels,
                 t->d.format, t->d.target, t->L.tileH, for_sampling ? "sampled" : "rendered", others);
        }
    } else {
        tex = it->second.get();
    }
    if (mode != 0 && can_memo) {
        const uint64_t dgen = destroy_gens.generation();
        if (mode == 2) {
            Texture* memo_tex = tex_get_memo.lookup(mk, dgen);
            chk_checks.fetch_add(1, std::memory_order_relaxed);
            if (memo_tex) {
                chk_hits.fetch_add(1, std::memory_order_relaxed);
                chk_tex_get_hits.fetch_add(1, std::memory_order_relaxed);
                if (memo_tex != tex) {
                    chk_mismatches.fetch_add(1, std::memory_order_relaxed);
                    static int logged;
                    if (logged++ < 20)
                        logf("vk: tex_btree_get_fast TexGetMemo mismatch gpu=%#llx: memo=%p actual=%p",
                             (unsigned long long)t->gpu, (const void*)memo_tex, (const void*)tex);
                }
            }
        }
        tex_get_memo.store(mk, tex, dgen);
    }
    return texture_touch(tex, for_sampling);
}

uint64_t texture_destroy_generation() {
    return destroy_gens.generation();
}
bool texture_kept_since(const Texture* tex, uint64_t from, uint64_t to) {
    if (from == to) return true;
    return gone_ring_on() && destroy_gens.kept(tex, from, to);
}

bool texture_alive(uint64_t gpu, const Texture* t, VkImage image) {   // (HUD1, upstream #1464)
    auto [a, b] = by_gpu.equal_range(gpu);
    for (auto it = a; it != b; ++it)
        if (it->second == t) return t->image == image;
    return false;
}

uint32_t texture_epoch() {
    return epoch;
}

thread_local bool upload_defer_ok = false;
namespace {
/// (longshot) A new ASTC texture a draw samples, met after this frame's uploads took their budget: not uploaded now, the draw
/// samples the placeholder, and the next frame's first look at it uploads it. An area's load made 300-800 ASTC uploads in one
/// frame, 200-600 ms of the replay thread (the "a frame's uploads took" lines); now that is spread over several frames, the
/// textures coming in a few frames late. ASTC only: those are the materials' colour, normal and mask textures; uncompressed
/// ones can be data (height maps, look-up tables) that a frame without would get wrong. RX_VK_UPLOAD_BUDGET_MS=<n>: the
/// budget (40: only an area load's burst; at 8 the ground's streamed textures waited a frame in ordinary play and the ground
/// flickered, Discord 2026-11-09), 0: no deferral, as before
bool upload_defer(const Texture& tex) {
    static const int64_t budget_ns = (int64_t)(getenv("RX_VK_UPLOAD_BUDGET_MS") ? atof(getenv("RX_VK_UPLOAD_BUDGET_MS")) : 40.0) * 1000000;
    // (2026-11-21, RX_VK_UPLOAD_DEFER_BC=1, off by default: block-compressed textures the game ships as BC (the 128x128 material
    // arrays among them) can wait a frame too, as the ASTC ones: materials, not data. Off: a frame without them could show as a
    // one-frame flicker of the ground where they stream)
    static const bool defer_bc = env_on("RX_VK_UPLOAD_DEFER_BC");
    // (2026-11-26, TH2: the 180-degree turn's reload, NEXT-CHANGES-2026-11-25 §6b) RX_VK_REMADE_BUDGET_MS=<ms> (0, off, by default):
    // a texture the budget evicted and a draw now asks for again (evicted_from_memory: turning back to what was behind the camera)
    // waits for a later frame once this frame's uploads took that much, not only the 40 above. The 180-degree turn made hundreds
    // again in one frame (uploads up to 80 ms, then the GPU's decodes held the next frames up to 100 ms); spread, they come in
    // over a few frames, the draws sampling the placeholder meanwhile (a texture may pop in late). Textures new to the session
    // keep the 40 ms: at 8 the ground's streamed ones waited a frame in ordinary play and it flickered (Discord 2026-11-09)
    static const int64_t remade_ns = (int64_t)(getenv("RX_VK_REMADE_BUDGET_MS") ? atof(getenv("RX_VK_REMADE_BUDGET_MS")) : 0.0) * 1000000;
    static std::atomic<int64_t> st_remade_deferred{0};
    if (!budget_ns || !upload_defer_ok || tex.uploaded || tex.gpu_written || in_zone_full_load()) return false;
    if (!tex.astc && !(defer_bc && is_bc(tex.format))) return false;
    const int64_t used = frame_upload_ns.load(std::memory_order_relaxed);
    // (2026-12-02, UPLOAD_GPU_CAP: opt-in only, 0 = off by default. At 12/4 in 79.log it deferred 28,001 ordinary
    // streamed ASTC floor/world textures, flashing them black for 1-2 frames and thrashing destroy_bump(&kPlaceholderTag).)
    static const int64_t max_gpu_n = getenv("RX_VK_UPLOAD_GPU_N") ? std::max(0, atoi(getenv("RX_VK_UPLOAD_GPU_N"))) : 0;
    static const int64_t max_gpu_b = (int64_t)(getenv("RX_VK_UPLOAD_GPU_MB") ? std::max(0, atoi(getenv("RX_VK_UPLOAD_GPU_MB"))) : 0) << 20;
    const bool gpu_full = (max_gpu_n > 0 && frame_astc_uploads.load(std::memory_order_relaxed) >= max_gpu_n) ||
                          (max_gpu_b > 0 && frame_astc_bytes.load(std::memory_order_relaxed) >= max_gpu_b);
    if (used < budget_ns && !gpu_full) {
        if (!remade_ns || used < remade_ns) return false;
        {
            std::lock_guard lk(from_memory_mu);
            const auto e = evicted_from_memory.find(evicted_key(tex.gpu, tex.width, tex.height, tex.nvn_format));
            if (e == evicted_from_memory.end() || e->second != tex.guest_size) return false;
        }
        const int64_t n = ++st_remade_deferred;
        if (n <= 3 || n % 200 == 0)
            logf("vk: textures made again after an eviction, left for a later frame past %.0f ms of uploads: %lld so far "
                 "(RX_VK_REMADE_BUDGET_MS)", remade_ns / 1e6, (long long)n);
    }
    st_deferred.fetch_add(1, std::memory_order_relaxed), st_deferred_frame.fetch_add(1, std::memory_order_relaxed);
    return true;
}
}  // namespace
#define gpu_owned_since gpu_owned_since_active
Texture* texture_touch(Texture* tex, bool for_sampling) {
    sieve_evict::touch(tex->sieve_visited, tex->last_frame, frame_no);
    tex->last_value = rec_value;
    if (tex->freed_listed || tex->reuse_retire) reuse_drop(*tex);
    if (!for_sampling) return tex;
    if (upload_defer(*tex)) return nullptr;
    // contents: from guest memory unless the GPU wrote the image (then it is the content, unless the texture was
    // finalized since and the CPU writes its memory again). What the CPU writes into it after the GPU's write is taken
    // all the same, those ranges alone, the rest staying the GPU's: Eden's texture cache takes a CPU write over the
    // GPU's contents, and MKW's font cache is cleared on the GPU with its glyphs written by the CPU as text appears
    // (the menus were missing every letter added later). Only whole pages of its storage: a write to another variable
    // sharing an edge page once re-uploaded garbage over a drawn LUT (the rainbow sky). Opt-in (RX_VK_CPU_OVER_GPU=1): transient render targets share memory the CPU writes for other things, and took that over their texels, and the menus' letters stayed missing with it.
    if (tex->gpu_written && !tex->released) {
        // (longshot) and a texture the GPU only cleared: the game's font cache, whose letters the CPU writes as text appears. Its menu text
        // went missing at random (Longshot issues 40 and 44), whenever the clear reached the image first
        static const bool take = env_on("RX_VK_CPU_OVER_GPU");
        if ((!take && !tex->only_cleared) || tex->checked_epoch == epoch) return tex;
        tex->checked_epoch = epoch;
        static thread_local Ranges cpu, inner;
        if (!texture_dirty(*tex, std::max(tex->upload_gen, tex->gpu_gen), cpu)) return tex;
        const uint64_t first = (0x1000 - (tex->gpu & 0xFFF)) & 0xFFF;
        const uint64_t last = ((tex->gpu + tex->guest_size) & ~0xFFFull) - tex->gpu;
        inner.clear();
        uint64_t bytes = 0;
        for (const auto& r : cpu) {
            const uint64_t a = std::max<uint64_t>(r.first, first), b = std::min<uint64_t>(r.second, last);
            if (a < b) inner.push_back({a, b}), bytes += b - a;
        }
        const uint32_t gen = memory_generation();
        if (!inner.empty() && upload(*tex, &inner)) {
            tex->upload_value = rec_value, tex->upload_seg = tl_seg;
            static int logged;
            if (logged++ < 20)
                logf("vk: texture %#llx %ux%u x%u NVN %#x: %llu KB the CPU wrote after the GPU taken", (unsigned long long)tex->gpu,
                     tex->width, tex->height, tex->layers, tex->nvn_format, (unsigned long long)(bytes >> 10));
        }
        tex->upload_gen = gen;
        return tex;
    }
    {   // (RX_VK_REUPLOAD_DIM=<w>x<h> (debugging): textures that size uploaded whole again every frame: is what a
        // sampled texture misses in guest memory, unseen by the write tracking, or not there at all?)
        static uint32_t rw = 0, rh = 0;
        static const bool parsed = [] {
            if (const char* e = getenv("RX_VK_REUPLOAD_DIM")) sscanf(e, "%ux%u", &rw, &rh);
            return true;
        }();
        (void)parsed;
        static thread_local uint64_t last;
        if (rw && tex->width == rw && tex->height == rh && tex->uploaded && tex->checked_epoch != epoch &&
            last != frame_no) {
            last = frame_no;
            tex->checked_epoch = epoch;
            upload(*tex, nullptr);
            return tex;
        }
    }
    if (tex->uploaded && tex->upload_value == rec_value && tex->upload_seg > tl_seg) {
        // (a parallel replay: uploaded in this submission by a segment after this one, which reads it first in stream
        // order: uploaded again, the same data, in this segment's uploads)
        upload(*tex, nullptr);
        tex->upload_seg = tl_seg;
        return tex;
    }
    if (tex->uploaded && tex->checked_epoch == epoch) return tex;
    tex->checked_epoch = epoch;
    // (longshot #1162) an image whose last upload failed waits before the next try, before anything is checked or taken as seen:
    // a BC3 image's upload stages the whole ASTC source (some 200 MB for a terrain array), not to be repeated every
    // submission while the memory it needs is not there
    if (tex->retry_frame > frame_no) return tex;
    static thread_local Ranges dirty;
    static const bool no_partial = env_on("RX_VK_NO_PARTIAL");   // (A/B: whole re-uploads)
    // (a buffer the GPU wrote over its storage, done since: all of it again; the tiles of MKW's terrain are filled so
    // and stayed the flat placeholder they were made with)
    const uint64_t seen_before = tex->gpu_wrote_seen;   // (#1162: put back if the upload fails: the write is still to be taken)
    const uint64_t gpu_dirty = tex->uploaded ? gpu_wrote_into(*tex) : 0;
    const bool partial = !no_partial && !gpu_dirty && tex->uploaded && !tex->gpu_written && !tex->released;
    // (a texture the GPU drew and the game finalized: only what the CPU wrote since then. Its memory never got the
    // GPU's texels, and a write before (another variable in the same page) re-uploaded garbage over a drawn LUT:
    // the rainbow sky)
    const uint32_t since = tex->gpu_written && tex->released ? std::max(tex->upload_gen, tex->release_gen) : tex->upload_gen;
    if (tex->gpu_written && tex->released && frame_no > tex->last_written + 60) {
        // (longshot: one the game finalized, sampled again well after it was drawn: what the eviction keeps them for)
        static std::unordered_set<uint32_t> told;
        if (told.size() < 200 && told.insert(tex->id).second)
            logf("vk: texture #%u %#llx %ux%u x%u NVN %#x the GPU drew, finalized by the game, sampled again at frame %llu (drawn at "
                 "%llu)", tex->id, (unsigned long long)tex->gpu, tex->width, tex->height, tex->layers, tex->nvn_format,
                 (unsigned long long)frame_no, (unsigned long long)tex->last_written);
    }
    if (tex->uploaded && !gpu_dirty && !texture_dirty(*tex, since, dirty)) return tex;
    // (2026-11-21, base PS5: the sky's clouds and the Temple of Time's light shafts gone for a frame) an image the GPU drew and
    // the game finalized, of whose storage only a part changed since (pages of its virtual pool mapped anew, or a part the CPU
    // wrote): its memory never had the drawn texels, and that part holds another use of the game's transient memory, not this
    // image's texels, so it keeps what the GPU drew. klog_60/61: the quarter-res RGBA16F target (437x246 at 0x10000ea0800)
    // uploaded over its texels every 20-70 frames, "finalized, 390 KB dirty in 1 ranges" of its 840 KB, in klog_61 a part the
    // CPU wrote, not a remap. A change over all of its storage (a texture of the same shape filled there anew) is uploaded
    // as before. RX_VK_DRAWN_PARTIAL_UPLOAD=1: such parts uploaded over it too, as before
    if (tex->uploaded && !gpu_dirty && tex->gpu_written && tex->released && !dirty.empty()) {
        static const bool part_uploads = env_on("RX_VK_DRAWN_PARTIAL_UPLOAD") || env_on("RX_VK_DRAWN_REMAP_UPLOAD");
        uint64_t bytes = 0;
        for (const auto& r : dirty) bytes += r.second - r.first;
        if (!part_uploads && bytes < tex->guest_size) {
            static std::atomic<int64_t> kept{0};
            const int64_t n = ++kept;
            if (n <= 20 || n % 200 == 0)
                logf("vk: drawn image #%u %#llx %ux%u NVN %#x kept its texels: %llu of its %llu KB changed (%s), not all of it "
                     "(%lld so far; RX_VK_DRAWN_PARTIAL_UPLOAD=1 uploads them)", tex->id, (unsigned long long)tex->gpu,
                     tex->width, tex->height, tex->nvn_format, (unsigned long long)(bytes >> 10),
                     (unsigned long long)(tex->guest_size >> 10), tl_dirty_remap_only ? "pages mapped anew" : "written",
                     (long long)n);
            tex->upload_gen = memory_generation();   // (that part is taken as seen: not asked again at the next sampling)
            return tex;
        }
    }
    const uint32_t gen = memory_generation();
    // (storage render targets took last, which the CPU has not written since: nothing to upload, the memory holds
    // nothing the GPU's images did not replace. The game's transient heaps move with the dynamic resolution, and a
    // render target sampled before it is rendered at its new address (the culling reads last frame's shadow map)
    // was unswizzled from that memory: 55 MB for the 3072 x 3072 x 3 shadow map, frame after frame. Not "storage
    // the write watch never saw written": the game fills memory before it makes a pool of it.)
    static const bool upload_all = env_on("RX_VK_UPLOAD_ALL");   // (A/B: such storage uploaded too)
    // (from Shakoquo/Mako ff479e988d) never for a block-compressed texture (ASTC, BC, ETC): the GPU cannot render into one, so
    // its texels come from memory whatever render targets used that storage before. Skipped, a boss or a new enemy met for
    // the first time (its textures loaded into the transient heaps' memory) was drawn with an empty texture, all blue, for
    // the whole cutscene. RX_VK_SKIP_COMPRESSED_OVER_RT=1: as before
    static const bool skip_compressed = env_on("RX_VK_SKIP_COMPRESSED_OVER_RT");
    const bool compressed = tex->astc || tex->bc ||
                            (tex->format >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && tex->format <= VK_FORMAT_ASTC_12x12_SRGB_BLOCK);
    uint32_t owned = !tex->uploaded && !upload_all && (skip_compressed || !compressed) ? gpu_owned_since(tex->gpu, tex->guest_size) : 0;
    if (!tex->uploaded && !upload_all && !skip_compressed && compressed) {
        static std::atomic<int> told{0};
        if (told.load(std::memory_order_relaxed) < 30 && gpu_owned_since(tex->gpu, tex->guest_size) && told++ < 30)
            logf("vk: texture #%u %#llx %ux%u x%u NVN %#x (compressed) over storage render targets took: uploaded from the game's "
                 "memory all the same", tex->id, (unsigned long long)tex->gpu, tex->width, tex->height, tex->layers,
                 tex->nvn_format);
    }
    bool from_memory_taken = false;   // (#1162: put back if the upload fails)
    if (owned && !remade_skip_old()) {   // (one evicted that came from memory: uploaded from it again. Above)
        std::lock_guard lk(from_memory_mu);
        auto e = evicted_from_memory.find(evicted_key(tex->gpu, tex->width, tex->height, tex->nvn_format));
        if (e != evicted_from_memory.end() && e->second == tex->guest_size) {
            evicted_from_memory.erase(e);
            from_memory_taken = true;
            owned = 0;
            const uint64_t n = ++st_remade_uploaded;
            if (n <= 20 || n % 100 == 0)
                logf("vk: texture #%u %#llx %ux%u NVN %#x evicted, made again over storage render targets took: uploaded from "
                     "the game's memory (%llu so far)", tex->id, (unsigned long long)tex->gpu, tex->width, tex->height,
                     tex->nvn_format, (unsigned long long)n);
        }
    }
    watch_tex(tex, owned ? "sampled, over rendered storage" : "sampled, uploaded");
    if (owned && !texture_dirty(*tex, owned, dirty)) {
        tex->uploaded = true;
        tex->upload_gen = gen;
        watch_tex(tex, "NOT uploaded (over storage the GPU rendered)");
        if (remade_log_on()) {   // (made again after its eviction, and sampled empty)
            std::lock_guard lk(evicted_mu);
            auto r = remade.find(tex);
            if (r != remade.end()) {
                static int told;
                if (told++ < 300)
                    logf("vk: texture #%u %#llx %ux%u NVN %#x, made again %llu frames after its eviction, sampled EMPTY "
                         "(storage the GPU rendered, not uploaded) at frame %llu", tex->id, (unsigned long long)tex->gpu,
                         tex->width, tex->height, tex->nvn_format, (unsigned long long)r->second,
                         (unsigned long long)frame_no);
                remade.erase(r);
            }
        }
        return tex;
    }
    if (partial && env_on("RX_VK_LOG_PARTIAL")) {
        static int logged;
        if (logged++ < 200) {
            char line[512];
            int n = snprintf(line, sizeof line, "vk: partial upload %#llx %ux%ux%u x%u levels %u NVN %#x size %llu flags %#x:",
                             (unsigned long long)tex->gpu, tex->width, tex->height, tex->depth, tex->layers, tex->levels,
                             tex->nvn_format, (unsigned long long)tex->guest_size, tex->d.flags);
            for (size_t i = 0; i < dirty.size() && i < 8 && n < 480; i++)
                n += snprintf(line + n, sizeof line - n, " [%#llx,%#llx)", (unsigned long long)dirty[i].first,
                              (unsigned long long)dirty[i].second);
            logf("%s", line);
        }
    }
    if (!tex->uploaded && tex->gpu >= (1ull << 40) && tex->page_map.empty()) {
        // (a sparse texture's mapping as it is uploaded first: its first check after does not take every page for
        // remapped, which uploaded the course maps twice)
        static thread_local Ranges first;
        texture_dirty(*tex, 0, first);
    }
    // (a sparse image, first or whole: only the storage ever written, not all of its gigabytes)
    const bool sparse_written = tex->sparse && !partial;
    if (sparse_written) texture_dirty(*tex, 0, dirty);
    if (tex->gpu_written) {   // (an image the GPU drew, finalized and sampled again: from guest memory, 400 lines)
        static int logged;
        uint64_t kb = 0;
        for (const auto& r : dirty) kb += (r.second - r.first) >> 10;
        if (logged++ < 400)
            logf("vk: upload over a drawn image: #%u %#llx %ux%ux%u x%u NVN %#x at present %llu (texture frame %llu), %s, "
                 "%llu KB dirty in %zu ranges%s", tex->id, (unsigned long long)tex->gpu, tex->width, tex->height, tex->depth,
                 tex->layers, tex->nvn_format, (unsigned long long)(frame_no - 1), (unsigned long long)frame_no,
                 tex->released ? "finalized" : "live", (unsigned long long)kb, dirty.size(), gpu_dirty ? ", a GPU buffer wrote it" : "");
    }
    const auto up0 = std::chrono::steady_clock::now();
    const bool up_ok = upload(*tex, partial || sparse_written ? &dirty : nullptr);
    {   // (an upload over 15 ms: what it was, 60 of them)
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - up0).count();
        static int slow_logged;
        if (ms > 15.0) programs_slow_upload(ms, tex->width, tex->height, tex->nvn_format);   // (RX_VK_LOG_PROGRAM_LIFE=1)
        if (ms > 15.0 && slow_logged++ < 60) {
            uint64_t part = 0;
            if (partial) for (const auto& r : dirty) part += r.second - r.first;
            logf("vk: slow upload %.1f ms: #%u %#llx %ux%ux%u x%u levels %u NVN %#x%s%s, %llu of %llu KB%s", ms, tex->id,
                 (unsigned long long)tex->gpu, tex->width, tex->height, tex->depth, tex->layers, tex->levels,
                 tex->nvn_format, tex->astc ? " ASTC" : "",
                 tex->bc ? (linear_twin(tex->format) == VK_FORMAT_BC7_UNORM_BLOCK ? " (BC7)" : linear_twin(tex->format) == VK_FORMAT_BC1_RGBA_UNORM_BLOCK ? " (BC1)" : " (BC3)") : "",
                 (unsigned long long)((partial ? part : tex->guest_size) >> 10), (unsigned long long)(tex->guest_size >> 10),
                 tex->uploaded ? " again" : "");
        }
    }
    if (up_ok) {
        if (gpu_dirty) tex->gpu_wrote_seen = gpu_dirty;
        tex->upload_value = rec_value, tex->upload_seg = tl_seg;
        // (its storage joins the submit-time capture: what the game writes into it after a submit is not taken for it)
        // (any size: the capture copies only the pages the CPU wrote, and the big CPU-streamed textures were read as the
        // game had rewritten them a frame or two later. RX_VK_TEX_CAPTURE_MAX_MB=<n>: only up to that, 8 before)
        static const uint64_t cap_max = getenv("RX_VK_TEX_CAPTURE_MAX_MB") ? (uint64_t)atoi(getenv("RX_VK_TEX_CAPTURE_MAX_MB")) << 20 : (2ull << 30);
        if (tex->gpu < (1ull << 40) && tex->guest_size < cap_max) memory_note_texture_upload(tex->gpu, tex->guest_size);
        if (tex->gpu < (1ull << 40)) {   // (IC1, vk_memory.cpp: the blocks read as a texture's source)
            void memory_census_texture(uint64_t guest, uint64_t size);
            memory_census_texture(tex->gpu, tex->guest_size);
        }
        if (verify_dim().first && tex->width == verify_dim().first && tex->height == verify_dim().second)
            tex->verify_hash = guest_hash(*tex, true);
        if (tex->uploaded) {
            static int logged;
            static std::unordered_map<uint64_t, int> big;
            if (logged++ < 20 || (tex->guest_size > (4u << 20) && big[tex->gpu]++ < 3)) {
                uint64_t part = 0, nz = 0, readable = 0;
                for (const auto& r : dirty) part += r.second - r.first;
                if (partial) {   // (what the CPU wrote: how much of it is not zero, and in which levels)
                    std::vector<uint8_t> b;
                    char lv[96] = "";
                    int lvn = 0;
                    for (const auto& r : dirty) {
                        b.resize((size_t)(r.second - r.first));
                        if (!host->gpu_read(tex->gpu + r.first, b.data(), b.size())) continue;
                        readable += b.size();
                        for (uint8_t c : b) nz += c != 0;
                        for (uint32_t l = 0; l < tex->levels && lvn < 90; l++) {
                            const uint64_t lo = host->tex_level_offset(&tex->d, l);
                            const uint64_t hi = l + 1 < tex->levels ? host->tex_level_offset(&tex->d, l + 1) : tex->guest_size;
                            if (r.first < hi && r.second > lo) lvn += snprintf(lv + lvn, sizeof lv - lvn, " L%u", l);
                        }
                    }
                    logf("vk:   (its written part: %llu of %llu KB readable, %llu bytes not zero; levels%s)",
                         (unsigned long long)(readable >> 10), (unsigned long long)(part >> 10), (unsigned long long)nz, lv);
                }
                logf("vk: texture %#llx %ux%ux%u x%u levels %u NVN %#x (%llu KB of storage) re-uploaded (its memory was "
                     "written; flags %#x): %s, %llu KB of it%s%s", (unsigned long long)tex->gpu, tex->width, tex->height,
                     tex->depth, tex->layers, tex->levels, tex->nvn_format, (unsigned long long)(tex->guest_size >> 10),
                     tex->d.flags, gpu_dirty ? "a GPU write into its storage" : partial ? "what the CPU wrote" : "whole",
                     (unsigned long long)((partial || sparse_written ? part : tex->guest_size) >> 10),
                     tex->gpu_written ? ", over what the GPU wrote" : "", tex->released ? " (finalized since)" : "");
            }
        }
        tex->uploaded = true;
        tex->upload_gen = gen;
        tex->gpu_written = false;
        tex->released = false;
        tex->retry_frame = 0;
        tex->upload_fails = 0;
    } else if (upload_never(*tex) || (!tex->bc && tex->upload_fails >= 4)) {
        // (base PS5: a non-BC image whose upload failed 4 times in a row is taken as uploaded, as before #1162, so one that
        // can never be uploaded on the console does not stage its source again every 30 frames while memory is short)
        tex->uploaded = true;   // (nothing to try again; a write to its memory tries again)
        tex->upload_gen = gen;
        tex->retry_frame = 0;
        tex->upload_fails = 0;
    } else {
        // (longshot #1162) a BC3 image holds nothing until its encode has run. Marked uploaded, its blocks as the memory had them
        // were drawn as coloured noise, and never made again unless the game wrote its memory: the path, the trees and Saria
        // after an alt-tab on a 4 GB RX 5500M, its VRAM full and the textures evicted and made again. The other kinds the same
        // way: a first upload that failed (no staging memory, the VRAM or RAM full) left an empty image, and one that failed
        // again dropped what the CPU or a GPU buffer had written since. Nothing is marked done: uploaded, what it was
        // uploaded after and the GPU write it found stay as they were, and it is tried again 30 frames on
        tex->retry_frame = frame_no + 30;
        if (tex->upload_fails < 255) tex->upload_fails++;
        tex->gpu_wrote_seen = seen_before;
        if (from_memory_taken) {   // (still one that came from memory: the next try has to find it so again)
            std::lock_guard lk(from_memory_mu);
            evicted_from_memory[evicted_key(tex->gpu, tex->width, tex->height, tex->nvn_format)] = tex->guest_size;
        }
        static std::atomic<int> told{0};
        if (told++ < 40) {
            if (tex->bc)
                logf("vk: BC3 texture #%u %#llx %ux%u x%u: its upload failed (%s): tried again in 30 frames", tex->id,
                     (unsigned long long)tex->gpu, tex->width, tex->height, tex->layers, astc_fail ? astc_fail : "unknown");
            else
                logf("vk: texture #%u %#llx %ux%u x%u NVN %#x: its upload failed (%u in a row): tried again in 30 frames", tex->id,
                     (unsigned long long)tex->gpu, tex->width, tex->height, tex->layers, tex->nvn_format, tex->upload_fails);
        }
    }
    return tex;
}

#undef gpu_owned_since

VkImageView texture_view(Texture* tex, const nvn_tex* t, const nvn_view* v, VkImageViewType type, ViewUse use,
                         VkFormat* format_out, VkFormat force_format) {
    if (!tex) return VK_NULL_HANDLE;
    const int nf = view_nvn_format(t, v);
    const VkFormat f = view_format_of(tex->format, tex->astc, tex->bc, nf, use, force_format);
    if (f == VK_FORMAT_UNDEFINED) return VK_NULL_HANDLE;
    const bool depth = is_depth_format(tex->format);

    const uint32_t vl = view_level(v);
    uint32_t level0 = image_level(tex, vl);
    uint32_t nlevels = v && v->set_levels && v->nlevels ? (vl + v->nlevels > tex->skip ? vl + v->nlevels - tex->skip - level0 : 1)
                                                       : tex->levels - level0;
    nlevels = std::clamp<uint32_t>(nlevels, 1, tex->levels - level0);
    const uint32_t total_layers = tex->type == VK_IMAGE_TYPE_3D ? 1 : tex->layers;
    uint32_t layer0 = std::min(view_layer(v), total_layers - 1);
    uint32_t nlayers = v && v->set_layers && v->nlayers ? v->nlayers : total_layers - layer0;
    nlayers = std::clamp<uint32_t>(nlayers, 1, total_layers - layer0);
    VkImageAspectFlags aspect = tex->aspect;
    if (use != ViewUse::Attachment && aspect == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT))
        aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
    if (use == ViewUse::Attachment) {
        nlevels = 1, nlayers = 1;
        type = tex->type == VK_IMAGE_TYPE_1D ? VK_IMAGE_VIEW_TYPE_1D : VK_IMAGE_VIEW_TYPE_2D;
        // (a slice of a 3D target: a 2D view of it, 2D_ARRAY_COMPATIBLE, the slice as its layer)
        if (tex->type == VK_IMAGE_TYPE_3D) layer0 = std::min(view_layer(v), std::max(1u, tex->depth >> level0) - 1);
    } else if (use == ViewUse::Storage) {
        nlevels = 1;
        if (tex->type == VK_IMAGE_TYPE_3D) type = VK_IMAGE_VIEW_TYPE_3D, layer0 = 0, nlayers = 1;
        else if (type == VK_IMAGE_VIEW_TYPE_2D && nlayers > 1) nlayers = 1;
        else if (type == VK_IMAGE_VIEW_TYPE_1D && nlayers > 1) nlayers = 1;
    }
    // the shader's type over the image's: what Vulkan allows of them
    switch (type) {
    case VK_IMAGE_VIEW_TYPE_1D: case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
        if (tex->type != VK_IMAGE_TYPE_1D) return VK_NULL_HANDLE;
        if (type == VK_IMAGE_VIEW_TYPE_1D) nlayers = 1;
        break;
    case VK_IMAGE_VIEW_TYPE_2D: case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
        if (tex->type == VK_IMAGE_TYPE_1D) return VK_NULL_HANDLE;
        if (tex->type == VK_IMAGE_TYPE_3D) {
            // (a 2D sample instruction over a 3D texture, as Eden's recompiler keeps the instruction's type: its first
            // slice, one level (VK_EXT_image_2d_view_of_3d). MKW reads a 64 x 64 x 64 texture so, which was sampled
            // as the dummy)
            if (use == ViewUse::Sample && dev.view_2d_of_3d) {
                type = VK_IMAGE_VIEW_TYPE_2D, nlevels = 1, layer0 = 0, nlayers = 1;
                break;
            }
            if (use != ViewUse::Attachment) return VK_NULL_HANDLE;
        }
        if (type == VK_IMAGE_VIEW_TYPE_2D) nlayers = 1;
        break;
    case VK_IMAGE_VIEW_TYPE_3D:
        if (tex->type != VK_IMAGE_TYPE_3D) return VK_NULL_HANDLE;
        layer0 = 0, nlayers = 1;
        break;
    case VK_IMAGE_VIEW_TYPE_CUBE: case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY:
        if (!tex->cube) return VK_NULL_HANDLE;
        if (type == VK_IMAGE_VIEW_TYPE_CUBE) nlayers = 6;
        else nlayers = std::max(6u, nlayers / 6 * 6);
        if (layer0 + nlayers > tex->layers) return VK_NULL_HANDLE;
        break;
    default: break;
    }
    if (tex->type == VK_IMAGE_TYPE_3D && use == ViewUse::Attachment) type = VK_IMAGE_VIEW_TYPE_2D;
    VkComponentMapping cm{};
    if (use == ViewUse::Sample) {
        const nvn_texdesc& d = t->d;
        unsigned sw[4] = {d.swizzle_r, d.swizzle_g, d.swizzle_b, d.swizzle_a};
        if (v && v->set_swizzle)
            for (int i = 0; i < 4; i++) sw[i] = v->swz[i];
        // (X formats read alpha as one)
        switch (nf) {
        case NVN_FORMAT_RGBX8: case NVN_FORMAT_RGBX8SN: case NVN_FORMAT_RGBX8UI: case NVN_FORMAT_RGBX8I:
        case NVN_FORMAT_RGBX16F: case NVN_FORMAT_RGBX16: case NVN_FORMAT_RGBX16SN: case NVN_FORMAT_RGBX16UI:
        case NVN_FORMAT_RGBX16I: case NVN_FORMAT_RGBX32F: case NVN_FORMAT_RGBX32UI: case NVN_FORMAT_RGBX32I:
        case NVN_FORMAT_RGBX8_SRGB: case NVN_FORMAT_BGRX8: case NVN_FORMAT_BGRX8_SRGB: case NVN_FORMAT_BGR5:
        case NVN_FORMAT_RGB5:
            for (unsigned& s : sw)
                if (s == NVN_TEXTURE_SWIZZLE_A) s = NVN_TEXTURE_SWIZZLE_ONE;
            break;
        default: break;
        }
        // (RGB5A1 and RGB5 have R in the low bits, their A1R5G5B5 image B)
        if (nf == NVN_FORMAT_RGB5A1 || nf == NVN_FORMAT_RGB5)
            for (unsigned& s : sw)
                s = s == NVN_TEXTURE_SWIZZLE_R ? NVN_TEXTURE_SWIZZLE_B : s == NVN_TEXTURE_SWIZZLE_B ? NVN_TEXTURE_SWIZZLE_R : s;
        static const bool swap_9e5 = env_on("RX_VK_9E5_SWAP");   // (longshot, diagnosis: R and B swapped)
        if (swap_9e5 && nf == NVN_FORMAT_RGB9E5F) std::swap(sw[0], sw[2]);
        cm = {component(sw[0]), component(sw[1]), component(sw[2]), component(sw[3])};
        static const bool log_swizzle = env_on("RX_VK_LOG_SWIZZLE");   // (longshot: RGB9E5 and R11G11B10 views)
        static int swizzle_logged;
        if (log_swizzle && nf == NVN_FORMAT_RGB9E5F && swizzle_logged++ < 12)
            logf("vk: sampled view of #%u NVN %#x as vk %d: swizzle %u %u %u %u (descriptor %u %u %u %u, view %d)", tex->id,
                 nf, (int)f, sw[0], sw[1], sw[2], sw[3], d.swizzle_r, d.swizzle_g, d.swizzle_b, d.swizzle_a,
                 v && v->set_swizzle ? 1 : 0);
    }
    uint64_t key = mix((uint64_t)use, (uint64_t)type);
    key = mix(key, (uint64_t)f << 32 | aspect);
    key = mix(key, (uint64_t)level0 << 48 | (uint64_t)nlevels << 32 | (uint64_t)layer0 << 16 | nlayers);
    key = mix(key, (uint64_t)cm.r << 24 | (uint64_t)cm.g << 16 | (uint64_t)cm.b << 8 | cm.a);
    if (format_out) *format_out = f;
    const VkImageUsageFlags usage = use == ViewUse::Sample ? VK_IMAGE_USAGE_SAMPLED_BIT
                                  : use == ViewUse::Storage ? VK_IMAGE_USAGE_STORAGE_BIT
                                  : depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                                          : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    return cached_image_view(tex, key, [&](VkResult* result) {
        const VkImageView view = make_view(tex, type, f, aspect, level0, nlevels, layer0, nlayers, cm, usage, result);
        if (!view) {
            static int logged;
            if (logged++ < 16)
                logf("vk: view of texture %#llx (%ux%u, vk %d, usage %#x) as vk %d type %d usage %#x "
                     "levels %u+%u layers %u+%u not made",
                     (unsigned long long)tex->gpu, tex->width, tex->height, (int)tex->format, tex->usage,
                     (int)f, (int)type, usage, level0, nlevels, layer0, nlayers);
        }
        return view;
    });
}

TextureAttachment texture_attachment(Texture* tex, const nvn_tex* t, const nvn_view* v) {
    TextureAttachment out;
    if (tex->type != VK_IMAGE_TYPE_3D || !is_bc(tex->format)) {
        out.view = texture_view(tex, t, v, VK_IMAGE_VIEW_TYPE_2D, ViewUse::Attachment, &out.format);
        return out;
    }

    // NVIDIA's Pascal driver reports support for attaching a 2D raw view of a BC volume, then loses the device
    // even on a clear. Render the encoded blocks into an uncompressed mip and copy them to the sampled volume.
    const int nf = view_nvn_format(t, v);
    const VkFormat format = view_format_of(tex->format, tex->astc, tex->bc, nf, ViewUse::Attachment, VK_FORMAT_UNDEFINED);
    int bw, bh, widened_from;
    int bytes = nvn_block_size(nf, &bw, &bh);
    widened(vk_format(nf).format, &widened_from);
    if (widened_from) bytes = widened_from * 4 / 3;
    if (format == VK_FORMAT_UNDEFINED || bw != 1 || bh != 1 || bytes != tex->bpb ||
        !(format_props(format).optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT))
        return out;

    const uint32_t level = image_level(tex, view_level(v));
    const uint32_t depth = std::max(1u, tex->depth >> level);
    const uint32_t slice = std::min(view_layer(v), depth - 1);
    const uint64_t key = mix(mix(0xbc3d, format), (uint64_t)level << 32 | slice);
    auto attachment = std::find_if(tex->block_attachments.begin(), tex->block_attachments.end(), [&](const auto& a) {
        return a.level == level && a.format == format;
    });
    if (attachment == tex->block_attachments.end()) {
        if (tex->view_failed_frame == frame_no) return out;
        // Each compressed mip can round up to a different block extent, so it has its own uncompressed image
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.flags = VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT;
        ci.imageType = VK_IMAGE_TYPE_3D;
        ci.format = format;
        ci.extent = {(std::max(1u, tex->width >> level) + 3) / 4, (std::max(1u, tex->height >> level) + 3) / 4, depth};
        ci.mipLevels = ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        Texture::BlockAttachment made{VK_NULL_HANDLE, nullptr, format, level};
        if (!create_image(ci, made.image, made.allocation)) {
            tex->view_failed_frame = frame_no;
            return out;
        }
        try {
            tex->block_attachments.push_back(made);
        } catch (const std::exception&) {
            destroy_image(made.image, made.allocation);
            tex->view_failed_frame = frame_no;
            return out;
        }
        attachment = std::prev(tex->block_attachments.end());
        const uint64_t bytes = allocation_size(made.allocation);
        tex->pad += bytes;
        total_bytes += bytes;

        InitRedirect redirect;
        VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = made.image;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, VK_REMAINING_ARRAY_LAYERS};
        VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.imageMemoryBarrierCount = 1;
        dependency.pImageMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(upload_cmd(), &dependency);
    }

    out.view = cached_image_view(tex, key, [&](VkResult* result) {
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = attachment->image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = format;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, slice, 1};
        VkImageView view = VK_NULL_HANDLE;
        *result = vkCreateImageView(dev.device, &vi, nullptr, &view);
        return *result == VK_SUCCESS ? view : VK_NULL_HANDLE;
    });
    out.format = format;
    out.blocks = attachment->image;
    return out;
}

void copy_block_attachment(VkCommandBuffer cmd, const Texture& tex, VkImage blocks, uint32_t level, uint32_t slice,
                           bool to_attachment) {
    const uint32_t width = std::max(1u, tex.width >> level), height = std::max(1u, tex.height >> level);
    const VkImageSubresourceLayers compressed{VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1};
    const VkImageSubresourceLayers raw{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    const VkOffset3D offset{0, 0, (int32_t)std::min(slice, std::max(1u, tex.depth >> level) - 1)};
    // Vulkan takes the extent in source texels, which are blocks in the uncompressed attachment
    const VkImageCopy region{to_attachment ? compressed : raw, offset, to_attachment ? raw : compressed, offset,
                             to_attachment ? VkExtent3D{width, height, 1} : VkExtent3D{(width + 3) / 4, (height + 3) / 4, 1}};
    vkCmdCopyImage(cmd, to_attachment ? tex.image : blocks, VK_IMAGE_LAYOUT_GENERAL,
                   to_attachment ? blocks : tex.image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
}

bool texture_copy_into_bc(VkCommandBuffer cmd, Texture* src, uint32_t src_level, uint32_t src_layer, int sx, int sy,
                          Texture* dst, uint32_t dst_level, uint32_t dst_layer, int dx, int dy, uint32_t w, uint32_t h,
                          uint32_t layers) {
    if (!src || !dst || !dst->bc || !src->astc || !bc_ready() || w > kBcDim || h > kBcDim || (dx & 3) || (dy & 3))
        return false;
    if (src->bc && !(format_props(src->format).optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT))
        return false;
    // (longshot-amd) into a resized BC3 image only whole levels, resized as their upload is
    const uint32_t ow = std::max(1u, dst->width >> dst_level), oh = std::max(1u, dst->height >> dst_level);
    if (dst->bc_resized) {
        const uint32_t gl = dst_level + dst->skip;
        const uint32_t gw = std::max(1u, dst->d.width >> gl), gh = std::max(1u, dst->d.height >> gl);
        if (dx || dy || w != gw || h != gh) {
            static int logged;
            if (logged++ < 8)
                logf("vk: a copy into part of resized BC3 texture %#llx (level %u, %d,%d %ux%u of %ux%u) left out",
                     (unsigned long long)dst->gpu, dst_level, dx, dy, w, h, gw, gh);
            return false;
        }
    }
    // (the blocks are copied in with the region's extent: whole 4x4 blocks, or reaching the level's edge. A region of
    // another size, from an ASTC 6x6 or 10x10 source, is left to the copy's other paths)
    if (!dst->bc_resized && (((w & 3) && dx + w != ow) || ((h & 3) && dy + h != oh))) return false;
    if (!bc_scratch_layout(cmd, dst->bc_resized)) return false;
    for (uint32_t l0 = 0; l0 < layers; l0 += bc_layers()) {
        const uint32_t n = std::min(bc_layers(), layers - l0);
        full_barrier(cmd);
        if (src->bc) {   // (BC1 <-> BC3/BC7 copy: decompress source blocks into RGBA8 scratch via blit, then re-encode)
            VkImageBlit bl{};
            bl.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, src_level, src_layer + l0, n};
            bl.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, n};
            bl.srcOffsets[0] = {sx, sy, 0};
            bl.srcOffsets[1] = {sx + (int32_t)w, sy + (int32_t)h, 1};
            bl.dstOffsets[0] = {0, 0, 0};
            bl.dstOffsets[1] = {(int32_t)w, (int32_t)h, 1};
            vkCmdBlitImage(cmd, src->image, VK_IMAGE_LAYOUT_GENERAL, bc_scratch, VK_IMAGE_LAYOUT_GENERAL, 1, &bl,
                           VK_FILTER_NEAREST);
        } else {
            const VkImageCopy cp{{VK_IMAGE_ASPECT_COLOR_BIT, src_level, src_layer + l0, n}, {sx, sy, 0},
                                 {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, n}, {0, 0, 0}, {w, h, 1}};
            vkCmdCopyImage(cmd, src->image, VK_IMAGE_LAYOUT_GENERAL, bc_scratch, VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
        }
        if (dst->bc_resized)
            bc_encode_resized(cmd, w, h, ow, oh, n, *dst, dst_level, dst_layer + l0);
        else
            bc_encode_into(cmd, w, h, n, *dst, dst_level, dst_layer + l0, dx, dy);
    }
    return true;
}

// ---- what the GPU wrote into textures of virtual pools, back into their memory ----
// MK World draws its course maps' tiles (the terrain's height and material maps, 16384 x 16384 R8, 8192 x 8192 R16
// and RG16, sparse in virtual pools) into small 512 x 512 render targets in virtual pools of their own, finalizes
// those, unmaps their pools and maps the physical pages into the course map: on the console the texels are in that
// memory. Here they were only in the small targets' images, the course maps read zeros, and the terrain they shape
// was missing in places (ground drawn nowhere, the sky through it, snow left floating). Before virtual pages are
// unmapped or remapped (nvnMemoryPoolMapVirtual, nvnMemoryPoolFinalize: host/nvn_native.c), the textures the GPU
// wrote there are read back and written into their memory, block linear: the course maps then upload the tiles as
// they are mapped. The same when the CPU is about to read memory the GPU may have written (nvnMemoryPoolInvalidate-
// MappedRange, nvnBufferInvalidateMappedRange): MK World reads back a 1 x 1 RGBA32F texture its GPU computes (the
// scene's luminance), which was never in memory. RX_VK_NO_VMAP_FLUSH=1: off.
namespace {
constexpr uint64_t kFlushMax = 16ull << 20;   // (the small ones: render targets that size and more are not)
std::mutex vw_mu;
std::map<uint64_t, uint64_t> vw;   // (storage start -> end of the GPU-written textures of virtual pools that may be flushed)
// (longshot) and the 4 KB pages (GPU addresses below 512 GB) of every texture ever listed there, read without vw_mu: for
// invalidate_quick (vk_replay.cpp), on the game's thread with its virtual core held. Marked under vw_mu as a texture is listed,
// never taken off (page_marks.h: the order)
PageMarks<(1ull << 39 >> 12), (1ull << 16)> vw_ever;
bool flushable(const Texture& t) {
    if (!t.guest_size || t.guest_size > kFlushMax || t.astc || t.bc || t.sparse || t.skip ||
        t.samples != VK_SAMPLE_COUNT_1_BIT || t.aspect != VK_IMAGE_ASPECT_COLOR_BIT || t.bpb <= 0 || !t.image ||
        (nvn_tex_is_linear(&t.d) && (t.levels != 1 || t.type == VK_IMAGE_TYPE_3D)))   // (linear: one level, rows)
        return false;
    int from = 0;
    widened(t.d.format ? vk_format(t.nvn_format).format : t.format, &from);
    return !from;   // (the image's texels as the storage's: no 3-byte formats kept as four)
}
void vw_note(Texture& t) {
    static const bool off = env_on("RX_VK_NO_VMAP_FLUSH");
    if (off || t.vw_listed || !flushable(t)) return;
    std::lock_guard lk(vw_mu);
    vw_ever.mark(t.gpu >> 12, (t.gpu + t.guest_size - 1) >> 12);
    uint64_t& end = vw[t.gpu];
    end = std::max(end, t.gpu + t.guest_size);
    t.vw_listed = true;
}
void vw_forget(const Texture& t) {   // (the entry goes; other listed textures at that start stay listed)
    if (!t.vw_listed) return;
    std::lock_guard lk(vw_mu);
    vw.erase(t.gpu);
    auto [a, b] = by_gpu.equal_range(t.gpu);
    for (auto it = a; it != b; ++it)
        if (it->second != &t && it->second->vw_listed) {
            uint64_t& end = vw[t.gpu];
            end = std::max(end, t.gpu + it->second->guest_size);
        }
}
// (a command buffer of its own for the read-backs, submitted and waited for at once)
VkCommandPool rb_pool = VK_NULL_HANDLE;
VkCommandBuffer rb_cmd = VK_NULL_HANDLE;
VkFence rb_fence = VK_NULL_HANDLE;
// (a read-back whose wait timed out: still on the GPU, its command buffer and fence in use until rb_fence signals. rb_lost:
// a wait failed otherwise, the device lost: no read-back from then on, and none waited for)
bool rb_pending = false, rb_lost = false;
bool readback_begin() {
    if (rb_lost) return false;
    if (rb_pending) {
        const VkResult r = vkWaitForFences(dev.device, 1, &rb_fence, VK_TRUE, 0);
        if (r == VK_TIMEOUT) return false;
        rb_pending = false, rb_lost = r != VK_SUCCESS;
        if (rb_lost) return false;
    }
    if (!rb_pool) {
        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pi.queueFamilyIndex = dev.queue_family;
        pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        if (vkCreateCommandPool(dev.device, &pi, nullptr, &rb_pool) != VK_SUCCESS) return rb_pool = VK_NULL_HANDLE, false;
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = rb_pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if (vkAllocateCommandBuffers(dev.device, &ai, &rb_cmd) != VK_SUCCESS ||
            vkCreateFence(dev.device, &fi, nullptr, &rb_fence) != VK_SUCCESS) {
            // (made again next time, not used half made: a null rb_cmd or rb_fence with rb_pool set)
            vkDestroyCommandPool(dev.device, rb_pool, nullptr);
            rb_pool = VK_NULL_HANDLE, rb_cmd = VK_NULL_HANDLE, rb_fence = VK_NULL_HANDLE;
            return false;
        }
    }
    vkResetCommandPool(dev.device, rb_pool, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    return vkBeginCommandBuffer(rb_cmd, &bi) == VK_SUCCESS;
}
/// (longshot, RX_VK_FRAME_TRACE) The time spent in a read-back's submit and wait for the GPU (the write-backs before an
/// eviction, a flush to guest memory), and in texture_frame as a whole: neither was in any of the trace's columns. An area
/// change had frames of 344 and 528 ms with every column near zero, the replay inside the driver in this wait for 317 ms
std::atomic<int64_t> st_readback_wait_ns{0}, st_texture_frame_ns{0};
struct TraceTimer {
    std::atomic<int64_t>& into;
    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    ~TraceTimer() {
        into.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count(),
                       std::memory_order_relaxed);
    }
};
bool readback_submit_wait() {
    const TraceTimer timed{st_readback_wait_ns};
    VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};   // (the copies' writes, for the host)
    b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    b.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    d.memoryBarrierCount = 1;
    d.pMemoryBarriers = &b;
    vkCmdPipelineBarrier2(rb_cmd, &d);
    if (vkEndCommandBuffer(rb_cmd) != VK_SUCCESS) return false;
    VkCommandBufferSubmitInfo cb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cb.commandBuffer = rb_cmd;
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cb;
    vkResetFences(dev.device, 1, &rb_fence);
    {
        std::lock_guard qk(dev.present_mu);   // (one queue: submits and presents take turns)
        queue_flush_locked();
        if (vkQueueSubmit2(dev.queue, 1, &si, rb_fence) != VK_SUCCESS) return false;
    }
    const VkResult r = vkWaitForFences(dev.device, 1, &rb_fence, VK_TRUE, 5000000000ull);
    rb_pending = r == VK_TIMEOUT, rb_lost = r != VK_SUCCESS && r != VK_TIMEOUT;
    return r == VK_SUCCESS;
}
/// A texture's write-back: its image's levels and layers read back, swizzled as the storage lays them out, and written into
/// its memory within [clip_lo, clip_hi). The GPU half (flush_record) goes into rb_cmd, the CPU half (flush_finish) runs once
/// the read-back completed: flush_textures does a batch of them with one submission and one wait. Each wait drains the
/// queue, and the retirement sweep wrote back hundreds one by one at a scene load (seconds of stall)
struct Flush {
    Texture* t;
    uint64_t clip_lo, clip_hi;
    struct Part { uint32_t level, layer; uint64_t at, n; LevelGeo g; };
    std::vector<Part> parts;
    uint64_t total = 0;
    VkBuffer buf = VK_NULL_HANDLE;
    VmaAllocation alloc = nullptr;
    void* map = nullptr;
    bool ok = false;
    bool busy = false;             // (not written back: a read-back is still on the GPU (rb_pending), to be tried again later)
    bool only_untouched = false;   // (drawn_writeback.h: only into memory still all zero, or holding its own last write-back)
    bool touched = false;          // (and it was neither, or a guest thread wrote it during the write: the CPU's, nothing written)
    uint64_t written_hash = 0;     // (and when written: the hash of its memory as the write left it)
};
// (cached host memory, which the CPU reads: the sequential-write kind is write-combined, or VRAM behind the BAR, and every read
// of it by the unswizzle goes over PCIe uncached. RX_VK_FLUSH_UNCACHED=1: as before)
bool flush_uncached() {
    static const bool uncached = env_on("RX_VK_FLUSH_UNCACHED");
    return uncached;
}
/// The copies of f's image into a staging buffer of its own, recorded into cmd (rb_cmd, begun by the caller, when none is
/// given); false: nothing recorded
bool flush_record(Flush& f, VkCommandBuffer cmd = VK_NULL_HANDLE) {
    if (!cmd) cmd = rb_cmd;
    Texture& t = *f.t;
    const uint32_t layers = t.type == VK_IMAGE_TYPE_3D ? 1 : t.layers;
    for (uint32_t level = 0; level < t.levels; level++) {
        const LevelGeo g = level_geo(t, level);
        for (uint32_t layer = 0; layer < layers; layer++) {
            const uint64_t n = (uint64_t)g.tw * g.th * g.td * (uint64_t)t.bpb;
            f.parts.push_back({level, layer, f.total, n, g});
            f.total += (n + 15) & ~15ull;
        }
    }
    if (!f.total) return f.ok = false;
    if (!(flush_uncached() ? create_buffer(f.total, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, f.buf, f.alloc, &f.map)
                           : create_buffer_cached(f.total, VK_BUFFER_USAGE_TRANSFER_DST_BIT, f.buf, f.alloc, &f.map)) || !f.map) {
        if (f.buf) destroy_buffer(f.buf, f.alloc);
        f.buf = VK_NULL_HANDLE, f.alloc = nullptr, f.map = nullptr;
        return f.ok = false;
    }
    std::vector<VkBufferImageCopy> c;
    for (const Flush::Part& p : f.parts) {
        VkBufferImageCopy r{};
        r.bufferOffset = p.at;
        r.bufferRowLength = p.g.tw * (uint32_t)t.block_w;
        r.bufferImageHeight = p.g.th * (uint32_t)t.block_h;
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, p.level, t.type == VK_IMAGE_TYPE_3D ? 0 : p.layer, 1};
        r.imageExtent = {p.g.w, p.g.h, p.g.d};
        c.push_back(r);
    }
    vkCmdCopyImageToBuffer(cmd, t.image, VK_IMAGE_LAYOUT_GENERAL, f.buf, (uint32_t)c.size(), c.data());
    return f.ok = true;
}
/// [gpu, gpu + n) of guest memory from `from` to `to`, only where it still holds `from` (drawn_writeback::swap_words; went
/// and only as there, n bytes each): false when a guest thread wrote some of it meanwhile, or it is not mapped
bool guest_swap(uint64_t gpu, const uint8_t* from, const uint8_t* to, uint64_t n, uint8_t* went = nullptr,
                const uint8_t* only = nullptr) {
    bool all = true;
    for (uint64_t at = 0; at < n;) {
        uint64_t avail = 0;
        uint8_t* p = host->gpu_ptr(gpu + at, &avail);
        if (!p || !avail) {
            all = false;
            break;
        }
        const uint64_t k = std::min(avail, n - at);
        all &= drawn_writeback::swap_words(p, from + at, to + at, (size_t)k, went ? went + at : nullptr, only ? only + at : nullptr) == 0;
        host->mark_written(p, k);   // (as host->gpu_write does: the soft write watch)
        at += k;
    }
    guest_cpu_wrote(gpu, n);
    return all;
}
/// The CPU half, once the batch's read-back completed (gpu_ok) or failed: the texels into the texture's memory, the buffer freed
bool flush_finish(Flush& f, bool gpu_ok) {
    using Part = Flush::Part;
    Texture& t = *f.t;
    const uint64_t clip_lo = f.clip_lo, clip_hi = f.clip_hi, total = f.total;
    const std::vector<Part>& parts = f.parts;
    void* map = f.map;
    bool ok = f.ok && gpu_ok;
    if (ok && !flush_uncached()) invalidate_mapped(f.alloc, total);
    // (only_untouched: the memory as it is now, whatever the page generations know of it yet. The texels are staged
    // against this snapshot and go in at the end, compared with it word by word: publish below)
    std::vector<uint8_t> was, staged;
    struct Piece { uint64_t gpu, at, n; };   // (staged[at, at + n) for guest memory at gpu)
    std::vector<Piece> pieces;
    if (ok && f.only_untouched) {
        was.resize((size_t)t.guest_size);
        if (!host->gpu_read(t.gpu, was.data(), was.size()) || !drawn_writeback::may_write(was.data(), was.size(), t.written_back_hash))
            ok = false, f.touched = true;
    }
    if (ok && total <= 64) {   // (RX_VK_LOG_TINY_FLUSH=1: the values of tiny ones, 400 lines: a 1 x 1 luminance)
        static const bool log_tiny = env_on("RX_VK_LOG_TINY_FLUSH");
        static int logged;
        if (log_tiny && logged++ < 400) {
            const float* f = (const float*)map;
            const uint32_t* u = (const uint32_t*)map;
            logf("vk: tiny write-back #%u %#llx NVN %#x: %g %g %g %g (%08x %08x %08x %08x)", t.id, (unsigned long long)t.gpu,
                 t.nvn_format, f[0], f[1], f[2], f[3], u[0], u[1], u[2], u[3]);
        }
    }
    // (longshot) pages the CPU wrote after the GPU last wrote the texture keep the CPU's bytes: on the console the GPU's
    // writes are in memory as it renders, and a later CPU write is what is there. OoT reuses a render target's memory
    // for scene data and then invalidates a range of it: this wrote the whole texture back over that data, and its
    // SceneLowPriority thread read texels as pointers (an access violation at 0xffffffffffffffff)
    std::vector<std::pair<uint64_t, uint64_t>> cpu_runs;   // (offsets from t.gpu)
    if (ok && t.gpu < (1ull << 40)) memory_written_runs(t.gpu, t.guest_size, t.gpu_gen, cpu_runs);
    uint64_t kept_cpu = 0;
    // (and only into the pages being remapped: those are what the texture's content would be lost from. The rest of it stays where
    // the game may have put other things since. The watch above does not catch all of those: OoT's SceneLowPriority crash, walking
    // in Kokiri Forest, was texels landing right beside the remapped pages, on scene data)
    const auto write_back = [&](uint64_t whole_gpu, const uint8_t* whole_src, uint64_t whole_n) {
        const uint64_t from = std::max(whole_gpu, clip_lo), to = std::min(whole_gpu + whole_n, clip_hi);
        if (from >= to) return true;
        const uint64_t gpu = from, n = to - from;
        const uint8_t* src = whole_src + (from - whole_gpu);
        const uint64_t lo = gpu - t.gpu, hi = lo + n;
        bool w = true;
        const auto put = [&](uint64_t off, const uint8_t* bytes, uint64_t len) {
            if (!f.only_untouched) return guest_cpu_write(t.gpu + off, bytes, len) != 0;
            pieces.push_back({t.gpu + off, staged.size(), len});
            staged.insert(staged.end(), bytes, bytes + len);
            return true;
        };
        uint64_t at = lo;
        for (const auto& [a, b] : cpu_runs) {
            if (b <= at) continue;
            if (a >= hi) break;
            if (a > at) w &= put(at, src + (at - lo), a - at);
            kept_cpu += std::min(b, hi) - std::max(a, at);
            at = std::max(at, b);
            if (at >= hi) break;
        }
        if (at < hi) w &= put(at, src + (at - lo), hi - at);
        return w;
    };
    // (only_untouched) the staged texels into memory: the snapshot once more, since the unswizzle took its time, then
    // each word only where it still is as the snapshot has it. A word a guest thread wrote meanwhile stays, and then
    // the words that did go in (those only) come out again: either all of the texture's texels are in its memory, or
    // the memory is as the guest has it
    const auto publish = [&] {
        if (!ok || !f.only_untouched) return;
        std::vector<uint8_t> again(was.size());
        bool same = host->gpu_read(t.gpu, again.data(), again.size()) && again == was;
        if (same) {
            std::vector<uint8_t> went(staged.size());   // (the bytes that went in: the undo takes out those only)
            for (const Piece& p : pieces)
                same &= guest_swap(p.gpu, was.data() + (p.gpu - t.gpu), staged.data() + p.at, p.n, went.data() + p.at);
            if (!same)
                for (const Piece& p : pieces)
                    guest_swap(p.gpu, staged.data() + p.at, was.data() + (p.gpu - t.gpu), p.n, nullptr, went.data() + p.at);
        }
        if (!same) {
            ok = false, f.touched = true;
            return;
        }
        for (const Piece& p : pieces) std::memcpy(again.data() + (p.gpu - t.gpu), staged.data() + p.at, (size_t)p.n);
        f.written_hash = drawn_writeback::hash(again.data(), again.size());
    };
    const auto log_kept = [&] {
        static int logged;
        if (kept_cpu && logged++ < 20)
            logf("vk: write-back of #%u %#llx: %llu KB the CPU wrote since the GPU kept", t.id, (unsigned long long)t.gpu,
                 (unsigned long long)(kept_cpu >> 10));
    };
    if (ok && nvn_tex_is_linear(&t.d)) {   // (a linear texture: its rows at the stride, one level)
        const uint64_t stride = t.d.stride ? t.d.stride : host->tex_linear_stride(&t.d);
        for (const Part& p : parts) {
            const uint64_t row = (uint64_t)p.g.tw * (uint64_t)t.bpb;
            const uint64_t base = (uint64_t)p.layer * t.L.layer_size;
            for (uint32_t y = 0; y < p.g.th; y++) {
                const uint64_t off = base + (uint64_t)y * stride;
                if (off + row > t.guest_size) break;
                if (!write_back(t.gpu + off, (const uint8_t*)map + p.at + (uint64_t)y * row, row)) ok = false;
            }
        }
        publish();
        log_kept();
        if (f.buf) destroy_buffer(f.buf, f.alloc);
        return ok;
    }
    if (ok) {
        std::vector<uint8_t> sw;
        for (const Part& p : parts) {
            const uint64_t at = t.gpu + p.g.offset + (uint64_t)p.layer * t.L.layer_size;
            if (p.g.offset + (uint64_t)p.layer * t.L.layer_size >= t.guest_size) continue;
            const uint64_t span = std::min<uint64_t>(p.g.swizzled, t.guest_size - p.g.offset - (uint64_t)p.layer * t.L.layer_size);
            sw.assign(std::max<uint64_t>(p.g.swizzled, span), 0);
            // (what is there: the padding between texels kept)
            if (f.only_untouched) std::memcpy(sw.data(), was.data() + (at - t.gpu), (size_t)span);
            else host->gpu_read(at, sw.data(), span);
            Tegra::Texture::SwizzleTexture(std::span<uint8_t>(sw.data(), sw.size()),
                                           std::span<const uint8_t>((const uint8_t*)map + p.at, p.n), (u32)t.bpb, p.g.tw,
                                           p.g.th, p.g.td, p.g.tile_h, p.g.tile_d, 1);
            if (!write_back(at, sw.data(), span)) ok = false;   // (marks the pages written: textures over them upload)
        }
        publish();
        log_kept();
    }
    if (f.buf) destroy_buffer(f.buf, f.alloc);
    return ok;
}
/// A batch of write-backs: one submission and one wait for all of them
void flush_textures(std::vector<Flush>& fs) {
    bool any = false;
    const bool begun = readback_begin();
    if (begun) {
        full_barrier(rb_cmd);   // (after what the submissions before wrote)
        for (Flush& f : fs) any |= flush_record(f);
    } else {
        for (Flush& f : fs) f.ok = false;
    }
    const bool gpu_ok = any && readback_submit_wait();
    if (any && !gpu_ok) {
        // (the read-back did not complete: its 5 s wait, which also covers what queue_flush_locked just submitted, or a submit
        // that failed. The copies may still be writing into the staging buffers, so they are not freed here: they go the way a
        // destroyed image does, once a submission made after this one is done. The batch's write-backs are lost, as a single
        // one's was before)
        static int logged;
        if (logged++ < 8)
            logf("vk: a batch of %zu texture write-backs did not complete in time: not written back, its staging buffers kept "
                 "until the GPU is past them", fs.size());
        for (Flush& f : fs) {
            // (and the images they copy from, by the same rule: evicted now, their end waits for the copy too)
            f.t->last_value = std::max(f.t->last_value, rec_value + 1);
            if (f.buf) {
                Dead d{rec_value + 1, VK_NULL_HANDLE, nullptr, {}, {}};
                d.buffer = f.buf, d.buffer_alloc = f.alloc;
                dead.push_back(std::move(d));
                f.buf = VK_NULL_HANDLE, f.alloc = nullptr, f.map = nullptr;
            }
        }
    }
    const bool busy = rb_pending && (!begun || (any && !gpu_ok));   // (this batch's wait timed out, or one before it is still running)
    for (Flush& f : fs) f.ok = flush_finish(f, gpu_ok), f.busy = busy && !f.ok;
}
bool flush_texture(Texture& t, uint64_t clip_lo, uint64_t clip_hi) {
    std::vector<Flush> one;
    one.push_back(Flush{&t, clip_lo, clip_hi});
    flush_textures(one);
    return one[0].ok;
}
// (longshot) Small mip-chained textures the GPU drew in one frame: their texels into their memory, from two frames later
// (drawn_writeback.h has the rule and why: OoT copies a drawn terrain tile's memory on the CPU, and the copy was all
// zero). Nothing waits for the GPU: a frame's batch has its copies recorded with the present's uploads, and a later
// frame writes the texels once the GPU is past that recording (a wait here took the frame 3 to 8 ms, and 232 ms behind
// an area load's uploads). RX_VK_NO_DRAWN_WRITEBACK=1: as before
std::mutex drawn_mu;
std::vector<std::pair<uint64_t, Texture*>> drawn_noted;   // (storage, texture: drawn_mu)
struct DrawnBatch {
    uint64_t value;   // (the recording its copies are in)
    uint64_t frame;
    std::vector<Flush> fs;
    struct Was { uint32_t id; uint64_t last_written; };   // (each texture as it was then: the same one, not drawn since)
    std::vector<Was> was;
};
std::deque<DrawnBatch> drawn_batches;
constexpr size_t kDrawnBatches = 4;   // (open at once: with the GPU that far behind, the textures due wait)
bool drawn_writeback_on() {
    static const bool on = !env_on("RX_VK_NO_DRAWN_WRITEBACK");
    return on;
}
void drawn_writeback_note(Texture* tex) {
    // (an image smaller than the game's, issue 1295: its texels are not the storage's; a depth image is never flushable anyway)
    if (tex->writeback_noted || tex->rt_pct != 100 || !drawn_writeback_on() ||
        !drawn_writeback::noted(tex->gpu, tex->guest_size, tex->levels)) return;
    tex->writeback_noted = true;
    std::lock_guard lk(drawn_mu);
    drawn_noted.push_back({tex->gpu, tex});
}
bool drawn_alive(uint64_t gpu, const Texture* t) {   // (not destroyed since it was listed)
    auto [a, b] = by_gpu.equal_range(gpu);
    for (auto it = a; it != b; ++it)
        if (it->second == t) return true;
    return false;
}
/// For each texture (nullptr: skipped), the newest drawing into another image whose storage overlaps its own; 0 for none
std::vector<uint64_t> drawn_others(const std::vector<const Texture*>& ts) {
    std::vector<uint64_t> other(ts.size(), 0);
    for (const auto& kv : textures) {   // (from any start: a scratch heap's targets overlap at other offsets)
        const Texture* o = kv.second.get();
        if (!o->gpu_written || !o->guest_size) continue;
        for (size_t i = 0; i < ts.size(); i++) {
            const Texture* t = ts[i];
            if (t && o != t && o->gpu < t->gpu + t->guest_size && o->gpu + o->guest_size > t->gpu)
                other[i] = std::max(other[i], o->last_written);
        }
    }
    return other;
}
/// The batches the GPU is done copying: their texels into memory, where the texture is still as it was copied
void drawn_writeback_finish() {
    static int64_t batches, done, failed, left_cpu, dropped, bytes;
    static double all_ms;
    while (!drawn_batches.empty() && drawn_batches.front().value <= completed_value) {
        DrawnBatch batch = std::move(drawn_batches.front());
        drawn_batches.pop_front();
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<const Texture*> ts;
        for (size_t i = 0; i < batch.fs.size(); i++) {
            const Texture* t = batch.fs[i].t;   // (clip_lo is its storage: the pointer is looked at only once found there)
            ts.push_back(drawn_alive(batch.fs[i].clip_lo, t) && t->id == batch.was[i].id ? t : nullptr);
        }
        const std::vector<uint64_t> other = drawn_others(ts);
        int64_t wrote = 0;
        const Texture* first = nullptr;
        for (size_t i = 0; i < batch.fs.size(); i++) {
            Flush& f = batch.fs[i];
            // (drawn or uploaded over since the copy, or another image drawn over its storage: the copy is not its content)
            if (!ts[i] || !f.t->gpu_written || f.t->only_cleared || f.t->last_written != batch.was[i].last_written ||
                (other[i] && other[i] >= f.t->last_written)) {
                if (f.buf) destroy_buffer(f.buf, f.alloc);
                dropped++;
                continue;
            }
            f.ok = flush_finish(f, true);
            f.t->written_back_for = f.t->last_written;   // (written, or the CPU's memory now: not tried again for this drawing)
            if (!f.ok) {
                (f.touched ? left_cpu : failed)++;
                continue;
            }
            done++, wrote++, bytes += (int64_t)f.t->guest_size;
            f.t->written_back_hash = f.written_hash;   // (its own texels there, for the next drawing's write-back)
            if (!first) first = f.t;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        all_ms += ms;
        if (batches++ < 12 || batches % 200 == 0)
            logf("vk: %lld of %zu small textures the GPU drew written into their memory in %.1f ms, %llu frames after their copies "
                 "were recorded, the first #%u %#llx %ux%u levels %u NVN %#x (%lld so far, %lld KB, %.0f ms; %lld left, the CPU wrote "
                 "their memory since; %lld dropped, drawn over or gone; %lld failed)", (long long)wrote, batch.fs.size(), ms,
                 (unsigned long long)(frame_no - batch.frame), first ? first->id : 0, (unsigned long long)(first ? first->gpu : 0),
                 first ? first->width : 0, first ? first->height : 0, first ? first->levels : 0, first ? first->nvn_format : 0,
                 (long long)done, (long long)(bytes >> 10), all_ms, (long long)left_cpu, (long long)dropped, (long long)failed);
    }
}
void drawn_writeback_frame() {
    drawn_writeback_finish();
    if (drawn_batches.size() >= kDrawnBatches) return;
    std::vector<std::pair<uint64_t, Texture*>> noted;
    {
        std::lock_guard lk(drawn_mu);
        noted.swap(drawn_noted);
    }
    if (noted.empty()) return;
    std::vector<std::pair<uint64_t, Texture*>> wait, cands;
    std::vector<const Texture*> ts;
    for (const auto& e : noted)
        if (drawn_alive(e.first, e.second)) cands.push_back(e), ts.push_back(e.second);
    const std::vector<uint64_t> other = drawn_others(ts);
    DrawnBatch batch{rec_value, frame_no, {}, {}};
    for (size_t i = 0; i < cands.size(); i++) {
        Texture* t = cands[i].second;
        const drawn_writeback::When when = drawn_writeback::due(frame_no, t->first_written, t->last_written, t->written_back_for,
                                                                t->gpu_written, t->only_cleared, other[i]);
        if (when == drawn_writeback::When::Wait) {
            wait.push_back(cands[i]);
            continue;
        }
        t->writeback_noted = false;
        if (when == drawn_writeback::When::Now && flushable(*t)) {
            Flush f{t, t->gpu, t->gpu + t->guest_size};
            f.only_untouched = true;
            batch.fs.push_back(std::move(f));
        }
    }
    if (!wait.empty()) {
        std::lock_guard lk(drawn_mu);
        drawn_noted.insert(drawn_noted.end(), wait.begin(), wait.end());
    }
    if (batch.fs.empty()) return;
    // (the copies, in this present's recording with its uploads, as the compaction's are: the drawings are two frames
    // back, in recordings before it)
    VkCommandBuffer cmd = upload_cmd();
    full_barrier(cmd, "drawn write-back: before the copies");
    std::vector<Flush> recorded;
    for (Flush& f : batch.fs) {
        if (!flush_record(f, cmd)) continue;   // (no staging memory: its texels stay out of memory, as before this)
        f.t->last_value = std::max(f.t->last_value, rec_value);   // (its end, if it goes now, waits for the copy too)
        batch.was.push_back({f.t->id, f.t->last_written});
        recorded.push_back(std::move(f));
    }
    batch.fs = std::move(recorded);
    if (batch.fs.empty()) return;
    VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};   // (the copies' writes, for the host)
    b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    b.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    d.memoryBarrierCount = 1;
    d.pMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &d);
    drawn_batches.push_back(std::move(batch));
}
} // namespace

void texture_describe_written(uint64_t lo, uint64_t size, std::string& out) {
    const uint64_t hi = lo + size;
    int n = 0;
    for (auto& kv : textures) {
        const Texture* t = kv.second.get();
        if (t->gpu >= hi || t->gpu + t->guest_size <= lo || !t->gpu_written) continue;
        if (n++ < 6) {
            char b[160];
            snprintf(b, sizeof b, " #%u %#llx %ux%ux%u x%u NVN %#x %llu KB%s%s;", t->id, (unsigned long long)t->gpu, t->width,
                     t->height, t->depth, t->layers, t->nvn_format, (unsigned long long)(t->guest_size >> 10),
                     t->released ? " finalized" : "", flushable(*t) ? "" : " (not flushable)");
            out += b;
        }
    }
    if (n > 6) out += " (" + std::to_string(n) + " in all)";
}

bool texture_gpu_written_in(uint64_t lo, uint64_t size) {
    const uint64_t hi = lo + size;
    std::lock_guard lk(vw_mu);
    for (auto it = vw.lower_bound(lo > kFlushMax ? lo - kFlushMax : 0); it != vw.end() && it->first < hi; ++it)
        if (it->second > lo) return true;
    return false;
}

/// (longshot) Whether a texture the GPU wrote was ever listed in [lo, lo + size), texture_gpu_written_in's list, without its lock
/// (invalidate_quick): false only where texture_gpu_written_in is false. Ranges reaching past 512 GB are not followed: true
bool texture_gpu_written_ever(uint64_t lo, uint64_t size) {
    if (!size) return false;
    if (lo >= (1ull << 39) || size > (1ull << 39) - lo) return true;
    return vw_ever.any(lo >> 12, (lo + size - 1) >> 12);
}

int texture_flush_to_guest(uint64_t lo, uint64_t size) {
    const uint64_t hi = lo + size;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<Texture*> todo;
    for (auto& kv : textures) {
        Texture* t = kv.second.get();
        if (t->gpu >= hi || t->gpu + t->guest_size <= lo) continue;
        t->vw_listed = false;
        if (t->gpu_written && flushable(*t)) todo.push_back(t);
    }
    {
        std::lock_guard lk(vw_mu);
        for (auto it = vw.lower_bound(lo > kFlushMax ? lo - kFlushMax : 0); it != vw.end() && it->first < hi;)
            it = it->second > lo ? vw.erase(it) : std::next(it);
    }
    int done = 0;
    uint64_t bytes = 0;
    for (Texture* t : todo) {
        if (!flush_texture(*t, lo, hi)) continue;
        done++, bytes += t->guest_size;
        if (t->gpu < lo || t->gpu + t->guest_size > hi) continue;   // (a part of it: the rest is still only in the image)
        // (its memory is its content now: CPU writes to it count again, and an image made over it uploads it)
        t->gpu_written = false;
        t->uploaded = true;
        t->upload_gen = memory_generation();
        watch_tex(t, "written back into its memory");
    }
    static int64_t flushes, all_bytes;
    static double all_ms;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    flushes += done, all_bytes += (int64_t)bytes, all_ms += ms;
    static int logged;
    if (done && (logged++ < 12 || logged % 200 == 0))
        logf("vk: virtual pages %#llx..%#llx remapped: %d texture(s) the GPU wrote there written back into their memory "
             "(%llu KB, %.1f ms; %lld in all, %lld MB, %.0f ms)", (unsigned long long)lo, (unsigned long long)hi, done,
             (unsigned long long)(bytes >> 10), ms, (long long)flushes, (long long)(all_bytes >> 20), all_ms);
    return done;
}

static void note_drawn_storage(Texture* tex) {
    if (!tex->id || !tex->guest_size) return;
    const uint64_t end = tex->gpu + tex->guest_size;
    if (tex->gpu_written && !tex->released && tex->gpu_draw_value == rec_value &&
        tex->gpu_draw_segment == tl_seg && !wrote_regions::any(tex->gpu, end)) return;
    std::lock_guard lk(gpu_wrote_mu);
    const int mode = tex_btree_fast_cur_mode();
    sync_gpu_wrote_mode_locked(mode);
    if (mode != 1) gpu_wrote.drew(tex->id, tex->gpu, end, rec_value, tl_seg);
    if (mode != 0) gpu_wrote_btree.drew(tex->id, tex->gpu, end, rec_value, tl_seg);
    tex->gpu_draw_value = rec_value;
    tex->gpu_draw_segment = tl_seg;
}
void texture_written(Texture* tex, const char* why) {
    if (!tex) return;
    if (tex->upload_value == rec_value && tex->upload_seg > tl_seg) {   // (a parallel replay's order broken: see dry_mark_written)
        static int64_t n;
        if (n++ < 40 || n % 500 == 0)
            logf("vk: parallel: #%u %#llx %ux%u x%u NVN %#x written in segment %llu, uploaded by the later segment %llu (%lld so); "
                 "written by: %s; before this the GPU had %s it%s%s, first seen at frame %llu, now %llu",
                 tex->id, (unsigned long long)tex->gpu, tex->width, tex->height, tex->layers, tex->nvn_format,
                 (unsigned long long)tl_seg, (unsigned long long)tex->upload_seg, (long long)n, why,
                 tex->gpu_written ? "written" : "not written", tex->only_cleared ? " (only cleared)" : "",
                 tex->released ? " (released)" : "", (unsigned long long)tex->first_seen, (unsigned long long)frame_no);
    }
    vw_note(*tex);
    tex->only_cleared = false;
    if (tex->sparse && !tex->gpu_written) {
        static int logged;
        if (logged++ < 20) logf_at(log_debug, "vk: sparse texture %#llx written by the GPU (#%u)", (unsigned long long)tex->gpu, tex->id);
    }
    watch_tex(tex, "written");
    note_drawn_storage(tex);
    if (!tex->gpu_written || tex->released) tex->first_written = frame_no, drawn_writeback_note(tex);
    // (longshot) A texture in a virtual pool that the GPU writes first is marked uploaded below without the first upload,
    // which notes its pages' mapping (texture_touch): its first check after the game finalized it took all of its storage
    // for remapped, and the whole image was uploaded from guest memory over the GPU's texels (OoT's HUD button labels blank
    // after a zone change). Noted here instead, by the writers that give a reason: each holds the ParLock a change to the
    // map needs, or is the dry pass (tests/test_drawn_page_map.py lists them). The upscaler's stand-ins give none and run
    // without that lock. A texture clear gives none: resolve() samples its texture first, which notes the map, unless
    // only writers that give none wrote it before (then as before). RX_VK_NO_DRAWN_PAGE_MAP=1: as before
    static const bool note_map = !env_on("RX_VK_NO_DRAWN_PAGE_MAP");
    if (why && strcmp(why, "?") != 0 && note_map && tex->gpu >= (1ull << 40) && tex->page_map.empty() && tex->guest_size) {
        static thread_local Ranges mapped;
        texture_dirty(*tex, 0, mapped);
    }
    tex->last_written = frame_no;
    tex->gpu_written = true;
    tex->gpu_gen = memory_generation();
    tex->released = false;
    tex->uploaded = true;
}


bool texture_touch_quick(Texture* tex, bool for_sampling) {
    return texture_touch_quick_inline(tex, for_sampling);
}
void texture_gpu_wrote(uint64_t gpu, uint64_t size) {
    if (!gpu || !size) return;
    const uint64_t lo = gpu, hi = gpu + size;
    {   // (RX_VK_WATCH_GPU_WRITE=<lo hex>[:<hi hex>]: the GPU buffer writes reaching that range, by program, 60 lines)
        static uint64_t wlo = 0, whi = 0;
        static const bool parsed = [] {
            if (const char* e = getenv("RX_VK_WATCH_GPU_WRITE")) {
                unsigned long long a = 0, b = 0;
                if (sscanf(e, "%llx:%llx", &a, &b) < 2) b = a + 1;
                wlo = a, whi = b;
            }
            return true;
        }();
        (void)parsed;
        static int logged;
        if (wlo < hi && lo < whi && logged++ < 60)
            logf("vk: watch: GPU buffer write [%#llx, +%#llx) into [%#llx, %#llx), frame %llu, program %016llx",
                 (unsigned long long)lo, (unsigned long long)size, (unsigned long long)wlo, (unsigned long long)whi,
                 (unsigned long long)frame_no, (unsigned long long)tl_watch_prog);
    }
    wrote_regions::mark(lo, hi);   // (before the map has it: gpu_wrote_into asks the regions first, without the lock)
    std::lock_guard lk(gpu_wrote_mu);
    const int mode = tex_btree_fast_cur_mode();
    sync_gpu_wrote_mode_locked(mode);
    if (mode != 1) gpu_wrote.record(lo, hi, rec_value, tl_seg);
    if (mode != 0) gpu_wrote_btree.record(lo, hi, rec_value, tl_seg);
}
/// A completed buffer write into the texture's storage since its last successful upload.
uint64_t gpu_wrote_into(const Texture& tex) {
    const uint64_t lo = tex.gpu, hi = tex.gpu + std::max<uint64_t>(tex.guest_size, 1);
    // (longshot: nearly every texture is in memory no GPU buffer write ever reached, and each one a submission samples asked
    // here: the lock and the walk were 0.6 % of the replay thread on a Steam Deck. wrote_regions.h)
    if (!wrote_regions::any(lo, hi)) return 0;
    std::lock_guard lk(gpu_wrote_mu);
    const int mode = tex_btree_fast_cur_mode();
    sync_gpu_wrote_mode_locked(mode);
    const uint32_t drawn_id = tex.gpu_written ? tex.id : 0;
    uint64_t newest = 0;
    if (mode == 0) {
        newest = gpu_wrote.newest(lo, hi, drawn_id);
    } else if (mode == 1) {
        newest = gpu_wrote_btree.newest(lo, hi, drawn_id);
    } else {
        const uint64_t leg = gpu_wrote.newest(lo, hi, drawn_id);
        const uint64_t fst = gpu_wrote_btree.newest(lo, hi, drawn_id);
        chk_checks.fetch_add(1, std::memory_order_relaxed);
        if (fst) chk_hits.fetch_add(1, std::memory_order_relaxed);
        if (fst != leg) {
            chk_mismatches.fetch_add(1, std::memory_order_relaxed);
            static int logged;
            if (logged++ < 20)
                logf("vk: tex_btree_get_fast gpu_wrote.newest mismatch [%#llx, %#llx) id=%u: fast=%llu legacy=%llu",
                     (unsigned long long)lo, (unsigned long long)hi, drawn_id,
                     (unsigned long long)fst, (unsigned long long)leg);
        }
        newest = leg;
    }
    if (newest <= tex.gpu_wrote_seen) return 0;
    static int logged;
    if (logged++ < 40)
        logf("vk: texture #%u %#llx %ux%u NVN %#x: the GPU wrote its storage (submission %llu): uploaded again", tex.id,
             (unsigned long long)tex.gpu, tex.width, tex.height, tex.nvn_format, (unsigned long long)newest);
    return newest;
}
void texture_watch_prog(uint64_t prog) {
    tl_watch_prog = prog;
}
void texture_set_segment(uint64_t seg) {
    tl_seg = seg;
}
uint64_t texture_segment() {
    return tl_seg;
}
void texture_segments_begin(const VkCommandBuffer* init_cmds, size_t n) {
    std::lock_guard lk(seg_init_mu);
    seg_inits.assign(n, SegInit{});
    for (size_t i = 0; i < n; i++) seg_inits[i].cmd = init_cmds[i], seg_inits[i].open = true;
}
void texture_segment_worker(int index) {
    tl_seg_index = index;
}
int texture_segment_end(int index) {
    std::lock_guard lk(seg_init_mu);
    if (index < 0 || index >= (int)seg_inits.size()) return 0;
    SegInit& s = seg_inits[index];
    s.open = false;   // (no new image's change goes to it from here: it is ended)
    if (s.used) full_barrier(s.cmd);   // (before its uploads and its commands)
    if (vkEndCommandBuffer(s.cmd) != VK_SUCCESS) return s.used ? -1 : 0;
    return s.used ? 1 : 0;
}
bool texture_marked(const Texture* tex) {
    return !tex || (tex->gpu_written && !tex->released && tex->uploaded && tex->owned_frame == frame_no &&
                    tex->first_render_frame);
}

namespace {
std::mutex sparse_mu;
std::vector<VkSparseImageMemoryBind> sparse_binds;   // (what the next flush binds, under sparse_mu)
std::vector<VkSparseMemoryBind> sparse_opaque;
VkDeviceSize sparse_added = 0;

/// One sparse block's memory (or n bytes) from the texture's chunks; false when none can be had
bool sparse_take(Texture* tex, VkDeviceSize n, VkDeviceMemory& mem, VkDeviceSize& off) {
    constexpr VkDeviceSize kChunk = 64ull << 20;
    n = (n + tex->sparse_align - 1) / tex->sparse_align * tex->sparse_align;
    for (size_t i = 0; i < tex->sparse_free.size(); i++) {   // (a failed bind's memory first: a bind that keeps failing takes no more)
        if (tex->sparse_free[i].size < n) continue;
        mem = tex->sparse_free[i].memory, off = tex->sparse_free[i].offset;
        tex->sparse_free.erase(tex->sparse_free.begin() + (std::ptrdiff_t)i);
        return true;
    }
    if (tex->sparse_chunks.empty() || tex->chunk_used + n > kChunk) {
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = std::max(kChunk, n);
        ai.memoryTypeIndex = tex->sparse_type;
        VkDeviceMemory m = VK_NULL_HANDLE;
        if (vkAllocateMemory(dev.device, &ai, nullptr, &m) != VK_SUCCESS) {
            static int logged;
            if (logged++ < 8) logf("vk: sparse texture %#llx: no device memory for its blocks", (unsigned long long)tex->gpu);
            return false;
        }
        tex->sparse_chunks.push_back(m);
        tex->chunk_used = 0;
        tex->bytes += ai.allocationSize;
        sparse_added += ai.allocationSize;
    }
    mem = tex->sparse_chunks.back();
    off = tex->chunk_used;
    tex->chunk_used += n;
    return true;
}

/// The queued binds that were not made: their blocks and mip tails marked unbound again, so the next write to them
/// queues them anew rather than writing into unbacked memory (their memory goes to the texture's free list, for the retry)
void sparse_unqueue(Texture* tex) {
    const VkSparseImageMemoryRequirements& r = tex->sparse_req;
    const VkExtent3D g = r.formatProperties.imageGranularity;
    for (const VkSparseImageMemoryBind& b : sparse_binds) {
        const uint32_t level = b.subresource.mipLevel, layer = b.subresource.arrayLayer;
        if (level >= tex->levels || layer >= tex->layers || !g.width || !g.height) continue;
        std::vector<uint8_t>& map = tex->tiles[(size_t)layer * tex->levels + level];
        const uint32_t lw = std::max(1u, tex->width >> level);
        const size_t i = (size_t)(b.offset.y / g.height) * ((lw + g.width - 1) / g.width) + b.offset.x / g.width;
        if (i < map.size()) map[i] = 0;
        tex->sparse_free.push_back({b.memory, b.memoryOffset, tex->sparse_align});
    }
    const bool single = r.formatProperties.flags & VK_SPARSE_IMAGE_FORMAT_SINGLE_MIPTAIL_BIT;
    for (const VkSparseMemoryBind& b : sparse_opaque) {
        const VkDeviceSize layer = single || !r.imageMipTailStride ? 0 : (b.resourceOffset - r.imageMipTailOffset) / r.imageMipTailStride;
        if (layer < tex->tail_bound.size()) tex->tail_bound[layer] = 0;
        const VkDeviceSize a = tex->sparse_align ? tex->sparse_align : 1;
        tex->sparse_free.push_back({b.memory, b.memoryOffset, (b.size + a - 1) / a * a});
    }
    total_bytes += sparse_added;
    sparse_added = 0;
    sparse_binds.clear();
    sparse_opaque.clear();
}

bool sparse_flush(Texture* tex) {
    if (sparse_binds.empty() && sparse_opaque.empty()) return true;
    VkSparseImageMemoryBindInfo ib{tex->image, (uint32_t)sparse_binds.size(), sparse_binds.data()};
    VkSparseImageOpaqueMemoryBindInfo ob{tex->image, (uint32_t)sparse_opaque.size(), sparse_opaque.data()};
    VkBindSparseInfo bi{VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
    bi.imageBindCount = sparse_binds.empty() ? 0 : 1;
    bi.pImageBinds = &ib;
    bi.imageOpaqueBindCount = sparse_opaque.empty() ? 0 : 1;
    bi.pImageOpaqueBinds = &ob;
    static VkFence fence = VK_NULL_HANDLE;
    if (!fence) {
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if (vkCreateFence(dev.device, &fi, nullptr, &fence) != VK_SUCCESS) {   // (never a bind waited on through a null fence)
            fence = VK_NULL_HANDLE;
            static int logged;   // (retried on the next write: capped like the other sparse messages)
            if (logged++ < 8) logf("vk: sparse texture %#llx: no fence for its binds", (unsigned long long)tex->gpu);
            sparse_unqueue(tex);
            return false;
        }
    }
    VkResult res;
    {   // (bound before any work that writes the blocks is submitted: waited for here, on the recording thread. And
        // after the work submitted before is done: a sparse bind is not ordered with command buffers by their
        // barriers, and one that landed while a pass sampled the image changed what the pass read part-way through
        // its tiles. Opt-in, RX_VK_SPARSE_IDLE=1: MKW binds hundreds of blocks a race, and the replay's stalls at
        // each made its other races worse)
        static const bool no_idle = !env_on("RX_VK_SPARSE_IDLE");
        static int64_t binds;
        std::lock_guard qk(dev.present_mu);
        queue_flush_locked();
        if (!no_idle) vkQueueWaitIdle(dev.queue);
        res = vkQueueBindSparse(dev.queue, 1, &bi, fence);
        if (++binds % 200 == 0) logf("vk: %lld sparse binds", (long long)binds);
    }
    if (res == VK_SUCCESS) {
        vkWaitForFences(dev.device, 1, &fence, VK_TRUE, UINT64_MAX);
        vkResetFences(dev.device, 1, &fence);
    } else {
        static int failed;   // (retried on the next write: capped like the other sparse messages)
        if (failed++ < 8) logf("vk: sparse texture %#llx: binding failed (%d)", (unsigned long long)tex->gpu, (int)res);
        sparse_unqueue(tex);
        return false;
    }
    static int logged;
    static uint64_t next_mb = 0;
    if (logged < 20 || (tex->bytes >> 20) >= next_mb) {
        logged++;
        next_mb = (tex->bytes >> 20) + 256;
        logf("vk: sparse texture %#llx: %zu blocks bound (%llu MB of device memory)", (unsigned long long)tex->gpu,
             sparse_binds.size() + sparse_opaque.size(), (unsigned long long)(tex->bytes >> 20));
    }
    total_bytes += sparse_added;
    sparse_added = 0;
    sparse_binds.clear();
    sparse_opaque.clear();
    return res == VK_SUCCESS;
}

/// Queues the binds of what a rectangle reaches that is not bound yet (sparse_mu held)
bool sparse_queue(Texture* tex, uint32_t level, uint32_t layer, uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    const VkSparseImageMemoryRequirements& r = tex->sparse_req;
    if (level >= tex->levels || layer >= tex->layers) return true;
    if (level >= r.imageMipTailFirstLod) {   // (the mip tail: bound whole)
        const bool single = r.formatProperties.flags & VK_SPARSE_IMAGE_FORMAT_SINGLE_MIPTAIL_BIT;
        uint8_t& bound = tex->tail_bound[single ? 0 : layer];
        if (bound || !r.imageMipTailSize) return true;
        VkDeviceMemory m;
        VkDeviceSize off;
        if (!sparse_take(tex, r.imageMipTailSize, m, off)) return false;
        sparse_opaque.push_back({r.imageMipTailOffset + (single ? 0 : layer * r.imageMipTailStride), r.imageMipTailSize,
                                 m, off, 0});
        bound = 1;
        return true;
    }
    const VkExtent3D g = r.formatProperties.imageGranularity;
    const uint32_t lw = std::max(1u, tex->width >> level), lh = std::max(1u, tex->height >> level);
    if (x >= lw || y >= lh || !w || !h) return true;
    w = std::min(w, lw - x), h = std::min(h, lh - y);
    const uint32_t ntx = (lw + g.width - 1) / g.width, nty = (lh + g.height - 1) / g.height;
    std::vector<uint8_t>& map = tex->tiles[(size_t)layer * tex->levels + level];
    if (map.empty()) map.assign((size_t)ntx * nty, 0);
    bool ok = true;
    for (uint32_t ty = y / g.height; ty <= (y + h - 1) / g.height; ty++)
        for (uint32_t tx = x / g.width; tx <= (x + w - 1) / g.width; tx++) {
            uint8_t& bound = map[(size_t)ty * ntx + tx];
            if (bound) continue;
            VkDeviceMemory m;
            VkDeviceSize off;
            if (!sparse_take(tex, tex->sparse_align, m, off)) {
                ok = false;
                continue;
            }
            VkSparseImageMemoryBind b{};
            b.subresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, layer};
            b.offset = {(int32_t)(tx * g.width), (int32_t)(ty * g.height), 0};
            b.extent = {std::min(g.width, lw - tx * g.width), std::min(g.height, lh - ty * g.height), 1};
            b.memory = m;
            b.memoryOffset = off;
            sparse_binds.push_back(b);
            bound = 1;
        }
    return ok;
}
} // namespace

/// (the upload's: queued, and bound together before its copies are recorded)
void texture_resident_queue(Texture* tex, uint32_t level, uint32_t layer, uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    std::lock_guard lk(sparse_mu);
    sparse_queue(tex, level, layer, x, y, w, h);
}
void texture_resident_flush(Texture* tex) {
    if (!tex || !tex->sparse) return;
    std::lock_guard lk(sparse_mu);
    sparse_flush(tex);
}

bool texture_resident(Texture* tex, uint32_t level, uint32_t first, uint32_t count, uint32_t x, uint32_t y, uint32_t w,
                      uint32_t h) {
    if (!tex || !tex->sparse) return true;
    std::lock_guard lk(sparse_mu);
    bool ok = true;
    for (uint32_t layer = first; layer < std::min(tex->layers, first + std::max(1u, count)); layer++)
        ok &= sparse_queue(tex, level, layer, x, y, w, h);
    return sparse_flush(tex) && ok;
}

bool texture_resident(Texture* tex, uint32_t first, uint32_t count) {
    if (!tex || !tex->sparse) return true;
    std::lock_guard lk(sparse_mu);
    bool ok = true;
    for (uint32_t layer = first; layer < std::min(tex->layers, first + std::max(1u, count)); layer++)
        for (uint32_t level = 0; level < tex->levels; level++)
            ok &= sparse_queue(tex, level, layer, 0, 0, ~0u, ~0u);
    return sparse_flush(tex) && ok;
}

void texture_rendered(Texture* tex) {
    if (!tex) return;
    if (tex->sparse && !tex->first_render_frame) texture_resident(tex, 0, tex->layers);   // (rendered into: all of it)
    if (!tex->first_render_frame) tex->first_render_frame = frame_no, rendered_targets.push_back(tex);
    // (its storage's range as the GPU's, once a frame: render targets only. Copies and storage writes registered it
    // too, and a texture made later over such storage (MKW's terrain tiles reuse the slots of a pool) was not uploaded
    // and kept the placeholder it was made with)
    if (tex->owned_frame != frame_no) {
        tex->owned_frame = frame_no;
        const uint64_t lo = tex->gpu, hi = tex->gpu + std::max<uint64_t>(tex->guest_size, 1);
        const uint32_t mem_gen = memory_generation();
        const int mode = tex_btree_fast_cur_mode();
        sync_gpu_owned_mode(mode);
        if (mode != 1) {
            for (auto it = gpu_owned.lower_bound(lo); it != gpu_owned.end() && it->first < hi;)
                it = it->second.first <= hi ? gpu_owned.erase(it) : std::next(it);
            gpu_owned[lo] = {hi, mem_gen};
            if (gpu_owned.size() > 65536) gpu_owned.erase(gpu_owned.begin());   // (bounded; the oldest addresses go)
        }
        if (mode != 0) gpu_owned_btree.insert(lo, hi, mem_gen);
    }
}
uint64_t texture_frame_no() {
    return frame_no;
}

namespace {
// A guest GPU address may resolve to another imported buffer later. Keep the views with the actual backing,
// and release them only where memory.cpp already destroys that backing after its recorded users complete.
using TexelViewKey = std::tuple<VkFormat, uint64_t, uint64_t>;   // (format, offset, range)
struct TexelViews {
    std::map<TexelViewKey, VkBufferView> views;
    uint64_t failed_frame = UINT64_MAX;
};
std::mutex texel_views_mu;
std::map<VkBuffer, TexelViews> texel_views;
uint64_t texel_registry_failed_frame = UINT64_MAX;

int texel_kind(VkFormat f) {   // 0 float, 1 unsigned integer, 2 signed integer (the numeric type a shader reads it as)
    switch (f) {
    case VK_FORMAT_R8_UINT: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8B8_UINT: case VK_FORMAT_R8G8B8A8_UINT:
    case VK_FORMAT_A8B8G8R8_UINT_PACK32: case VK_FORMAT_A2B10G10R10_UINT_PACK32: case VK_FORMAT_R16_UINT:
    case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16B16_UINT: case VK_FORMAT_R16G16B16A16_UINT: case VK_FORMAT_R32_UINT:
    case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32B32_UINT: case VK_FORMAT_R32G32B32A32_UINT: return 1;
    case VK_FORMAT_R8_SINT: case VK_FORMAT_R8G8_SINT: case VK_FORMAT_R8G8B8_SINT: case VK_FORMAT_R8G8B8A8_SINT:
    case VK_FORMAT_A8B8G8R8_SINT_PACK32: case VK_FORMAT_A2B10G10R10_SINT_PACK32: case VK_FORMAT_R16_SINT:
    case VK_FORMAT_R16G16_SINT: case VK_FORMAT_R16G16B16_SINT: case VK_FORMAT_R16G16B16A16_SINT: case VK_FORMAT_R32_SINT:
    case VK_FORMAT_R32G32_SINT: case VK_FORMAT_R32G32B32_SINT: case VK_FORMAT_R32G32B32A32_SINT: return 2;
    default: return 0;
    }
}

/// Without robustness2's nullDescriptor a texel buffer descriptor must not be VK_NULL_HANDLE
/// (VUID-VkWriteDescriptorSet-descriptorType-02995): a view of 16 zero bytes in R32_SFLOAT, R32_UINT or R32_SINT (the
/// numeric type of the format it stands for; uniform and storage texel buffers of all three are mandatory), made once
VkBufferView dummy_texel_view(VkFormat f) {
    static std::mutex mu;
    static VkBuffer buffer = VK_NULL_HANDLE;
    static VmaAllocation alloc = nullptr;
    static VkBufferView views[3]{};
    static bool tried = false;
    std::lock_guard lk(mu);
    if (!tried) {
        tried = true;
        void* mapped = nullptr;
        if (create_buffer(16, VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT, true, buffer,
                          alloc, &mapped)) {
            if (mapped) std::memset(mapped, 0, 16);
            const VkFormat formats[3] = {VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32_UINT, VK_FORMAT_R32_SINT};
            for (int i = 0; i < 3; i++) {
                VkBufferViewCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO};
                ci.buffer = buffer, ci.format = formats[i], ci.offset = 0, ci.range = 16;
                if (vkCreateBufferView(dev.device, &ci, nullptr, &views[i]) != VK_SUCCESS) views[i] = VK_NULL_HANDLE;
            }
        } else {
            buffer = VK_NULL_HANDLE, alloc = nullptr;
        }
    }
    return views[texel_kind(f)];
}
} // namespace

void release_texel_buffer_views(VkBuffer buffer) {
    // Unpublished imports may also be dropped by the import worker. Never take pools_mu under this lock:
    // the callers that retire a published buffer already hold pools_mu, and gpu_buffer takes it first.
    std::lock_guard lk(texel_views_mu);
    auto it = texel_views.find(buffer);
    if (it == texel_views.end()) return;
    for (const auto& [key, view] : it->second.views)
        if (view) vkDestroyBufferView(dev.device, view, nullptr);
    texel_views.erase(it);   // (a later import may receive the same numerical VkBuffer handle)
}

VkBufferView texel_buffer_view(const nvn_tex* t, const nvn_view* v, bool storage) {
    if (!t || !t->gpu) return VK_NULL_HANDLE;
    const int nf = view_nvn_format(t, v);
    VkFormat f = vk_format(nf).format;
    if (f == VK_FORMAT_UNDEFINED) return VK_NULL_HANDLE;
    {   // (a format the device has no texel buffers of, e.g. some 3-component ones: no view rather than an invalid one; a
        // dummy view where the device has no null descriptor)
        if (!(format_props(f).bufferFeatures & (storage ? VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT : VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT))) {
            static std::atomic<int> logged{0};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 8)
                logf("vk: texel buffer of format %d (%s) not supported by the device: unbound", (int)f, storage ? "storage" : "uniform");
            return dev.null_descriptor ? VK_NULL_HANDLE : dummy_texel_view(f);
        }
    }
    int bw = 1, bh = 1;
    const int bpb = nvn_block_size(nf, &bw, &bh);
    if (bpb <= 0) return VK_NULL_HANDLE;
    const uint64_t size = (uint64_t)std::max(1u, t->d.width) * bpb;
    // (a formatted store into it: textures over that memory are uploaded again once the GPU is done)
    if (storage) texture_gpu_wrote(t->gpu, size);
    // Resolve and stamp even a cache hit: the address can be remapped, and cached-only bindings are not idle.
    BufferRef b = gpu_buffer(t->gpu, size);
    if (!b || b.offset % std::max<uint64_t>(dev.props.limits.minTexelBufferOffsetAlignment, 1)) return VK_NULL_HANDLE;
    const uint64_t range = std::min<uint64_t>(size, (uint64_t)dev.props.limits.maxTexelBufferElements * bpb);
    if (!range) return VK_NULL_HANDLE;
    const TexelViewKey key{f, b.offset, range};
    std::lock_guard lk(texel_views_mu);
    auto owner = texel_views.find(b.buffer);
    if (owner == texel_views.end()) {
        if (texel_registry_failed_frame == frame_no) return VK_NULL_HANDLE;
        try {
            owner = texel_views.try_emplace(b.buffer).first;
        } catch (const std::exception&) {
            texel_registry_failed_frame = frame_no;
            return VK_NULL_HANDLE;
        }
    }
    TexelViews& cache = owner->second;
    auto it = cache.views.find(key);
    if (it != cache.views.end()) return it->second;
    if (cache.failed_frame == frame_no) return VK_NULL_HANDLE;   // (one failed allocation per backing and present)
    VkBufferViewCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO};
    ci.buffer = b.buffer;
    ci.format = f;
    ci.offset = b.offset;
    ci.range = range;
    VkBufferView view = VK_NULL_HANDLE;
    if (vkCreateBufferView(dev.device, &ci, nullptr, &view) != VK_SUCCESS) {
        cache.failed_frame = frame_no;   // (an error's output handle is undefined; never cache or destroy it)
        return VK_NULL_HANDLE;
    }
    try {
        cache.views.emplace(key, view);
    } catch (const std::exception&) {
        vkDestroyBufferView(dev.device, view, nullptr);   // (only the new, uncommitted view)
        cache.failed_frame = frame_no;
        return VK_NULL_HANDLE;
    }
    return view;
}

// ---- (longshot) VRAM compacted (on by default since the hold lets go of the dead render targets first and of long-unused
// textures only; RX_VK_COMPACT=0: off, as before) ----
// An evicted texture's memory stays inside its 128 MB block, and the driver counts the block whole: after some play 0.6 to
// 1.6 GB of what the driver counts is such free space (3 to 4 GB after the cache was emptied), and evicting more gives
// none of it back. Compacted, the textures that are not render targets have a pool of their own (vk_vma.cpp; the targets have theirs) and, when RX_VK_COMPACT_MB (512)
// or more of it is free space, VMA's defragmentation moves textures out of the sparsely used blocks, a few a pass: a new
// image at the new place, the texels copied on the GPU in the present's upload commands (every draw of the frame is in an
// earlier recording), the texture's views made again when next asked for, and the old image destroyed once the GPU is past
// the copy; then VMA frees the blocks that emptied. While a pass is open nothing of the pool is freed (the images the GPU
// is done with wait a frame or two): VMA holds the allocations it listed.
struct Compact {
    bool in_pass = false;
    uint64_t value = 0;                    // (the recording the open pass's copies are in)
    std::vector<VkImage> old_images;       // (of the open pass: destroyed when the GPU is past them)
    std::vector<VkImageView> old_views;
    uint64_t next_check = 0;               // (the present from which another compaction may start)
    uint64_t moved = 0, moved_bytes = 0, ignored = 0, passes = 0;   // (of the compaction under way)
    uint64_t runs = 0, all_moved = 0, all_freed = 0;
    uint32_t stalls = 0;
    // (the driver's count over 90% of what it allows, texture_frame's look every 10 presents: vram_compact.h)
    bool pressed = false;
} compact;
#ifdef __PROSPERO__
// (2026-12-07, PS5_COMPACT_PRESS) After ZP4/ZP2 purges an old area's textures, wake compaction once the evicted dead list
// has drained (~15 presents) instead of waiting out the idle cooldown while 16 MB blocks sit half-empty (241.log).
static void compact_wake_after_purge() {
    if (!compact.stalls && compact.next_check > frame_no + 15) compact.next_check = frame_no + 15;
}
#endif
const Texture* present_source = nullptr;   // (what the present shows this frame: do_present holds its image and view)
void compact_step(uint64_t completed) {
    if (!compact_on()) return;
    if (compact.in_pass) {
        if (compact.value > completed) return;   // (the GPU has not run the copies yet)
        for (VkImageView v : compact.old_views) vkDestroyImageView(dev.device, v, nullptr);
        for (VkImage i : compact.old_images) vkDestroyImage(dev.device, i, nullptr);   // (their memory is VMA's: the pass's end frees it)
        compact.old_views.clear(), compact.old_images.clear();
        compact.in_pass = false;
        uint64_t freed = 0;
        uint32_t blocks = 0;
        // (ProjectReLink 4decf67, issue 136, adapted: a pass end of 50 ms or more, where VMA gives the emptied blocks back,
        // ends this compaction at once, and the next one waits four times longer each time it happens again, up to hours:
        // whatever the driver is slow at there is not paid in a row. The frees themselves go to vk_vma.cpp's free thread)
        const auto end_t0 = std::chrono::steady_clock::now();
        bool more = image_compact_pass_end(&freed, &blocks);
        const double end_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - end_t0).count();
        if (end_ms >= 50.0) {
            if (more) more = image_compact_pass_end_now(&freed, &blocks);
            compact.stalls = std::min<uint32_t>(compact.stalls + 1, 6);
            logf("vk: the VRAM compaction stopped after a pass end of %.0f ms: the next one in %llu presents at the soonest",
                 end_ms, (unsigned long long)(120ull << (2 * compact.stalls)));
        } else if (!more) {
            compact.stalls = 0;
        }
        if (!more) {
            compact.all_moved += compact.moved, compact.all_freed += freed;
            logf("vk: VRAM compacted: %llu textures moved (%llu MB) in %llu passes, %llu left where they were; %u blocks (%llu MB) "
                 "given back to the driver; %llu MB in all so far", (unsigned long long)compact.moved,
                 (unsigned long long)(compact.moved_bytes >> 20), (unsigned long long)compact.passes,
                 (unsigned long long)compact.ignored, blocks, (unsigned long long)(freed >> 20),
                 (unsigned long long)(compact.all_freed >> 20));
            compact.next_check = frame_no + std::max<uint64_t>(vram_compact::rest(compact.pressed),
                                                               compact.stalls ? 120ull << (2 * compact.stalls) : 0);
        }
        return;   // (the images the GPU is done with are freed now, before the next pass opens)
    }
    if (!image_compact_active()) {
        if (frame_no < compact.next_check) return;
        compact.next_check = frame_no + 120;
        static const uint64_t min_free =
            getenv("RX_VK_COMPACT_MB") ? ((uint64_t)std::max(1, atoi(getenv("RX_VK_COMPACT_MB"))) << 20) : vram_compact::default_min_free();
        uint64_t block_bytes = 0, free_bytes = 0, kept = 0;   // (kept: the blocks made at the start, which no run gives back)
        if (!textures_pool_usage(&block_bytes, &free_bytes, &kept) ||
            vram_compact::returnable(block_bytes, free_bytes, kept) < vram_compact::run_from(min_free, compact.pressed))
            return;
        if (!image_compact_begin(64ull << 20, 12)) return;
        compact.runs++, compact.moved = compact.moved_bytes = compact.ignored = compact.passes = 0;
        logf("vk: VRAM compaction %llu begins: the textures' blocks hold %llu MB, %llu MB of it free space",
             (unsigned long long)compact.runs, (unsigned long long)(block_bytes >> 20), (unsigned long long)(free_bytes >> 20));
    }
    static thread_local std::vector<ImageMove> moves;
    uint64_t freed_now = 0;
    uint32_t blocks_now = 0;
    if (!image_compact_pass(moves, &freed_now, &blocks_now)) {   // (nothing left to move)
        compact.all_moved += compact.moved, compact.all_freed += freed_now;
        logf("vk: VRAM compaction %llu over: %llu textures moved (%llu MB) in %llu passes, %llu left where they were; %u blocks "
             "(%llu MB) given back to the driver, %llu MB in all so far", (unsigned long long)compact.runs,
             (unsigned long long)compact.moved, (unsigned long long)(compact.moved_bytes >> 20), (unsigned long long)compact.passes,
             (unsigned long long)compact.ignored, blocks_now, (unsigned long long)(freed_now >> 20),
             (unsigned long long)(compact.all_freed >> 20));
        compact.next_check = frame_no + vram_compact::rest(compact.pressed);
        return;
    }
    std::unordered_map<VmaAllocation, Texture*> by_allocation;
    by_allocation.reserve(textures.size());
    for (auto& kv : textures)
        if (kv.second->allocation) by_allocation[kv.second->allocation] = kv.second.get();
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    for (size_t i = 0; i < moves.size(); i++) {
        const auto f = by_allocation.find(moves[i].src);
        Texture* t = f == by_allocation.end() ? nullptr : f->second;   // (none: an image the GPU is not done with)
        const VkImageUsageFlags both = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        bool ok = t && t->image && !t->sparse && t != present_source && t->samples == VK_SAMPLE_COUNT_1_BIT &&
                  (t->usage & both) == both && !ds_tracked(t);   // (DS1: a tracked depth image stays where it is)
        VkImage image = VK_NULL_HANDLE;
        if (ok) {
            VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};   // (as create() made it)
            ci.flags = t->create_flags;
            ci.imageType = t->type;
            ci.format = t->format;
            ci.extent = {t->width, t->height, t->depth};
            ci.mipLevels = t->levels;
            ci.arrayLayers = t->layers;
            ci.samples = t->samples;
            ci.tiling = VK_IMAGE_TILING_OPTIMAL;
            ci.usage = t->usage;
            ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            ok = vkCreateImage(dev.device, &ci, nullptr, &image) == VK_SUCCESS;
            if (ok && !image_compact_bind(i, image)) {
                vkDestroyImage(dev.device, image, nullptr);
                ok = false;
            }
        }
        if (!ok) {
            image_compact_ignore(i);
            compact.ignored++;
            continue;
        }
        if (!cmd) {
            cmd = upload_cmd();
            full_barrier(cmd, "compaction: before the copies");
        }
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.srcStageMask = b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = image;
        b.subresourceRange = {t->aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.imageMemoryBarrierCount = 1;
        di.pImageMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cmd, &di);
        static thread_local std::vector<VkImageCopy> regions;
        regions.clear();
        for (uint32_t l = 0; l < t->levels; l++) {
            VkImageCopy r{};
            r.srcSubresource = r.dstSubresource = {t->aspect, l, 0, t->layers};
            r.extent = {std::max(1u, t->width >> l), std::max(1u, t->height >> l), std::max(1u, t->depth >> l)};
            regions.push_back(r);
        }
        vkCmdCopyImage(cmd, t->image, VK_IMAGE_LAYOUT_GENERAL, image, VK_IMAGE_LAYOUT_GENERAL, (uint32_t)regions.size(), regions.data());
        compact.old_images.push_back(t->image);
        for (auto& kv : t->views)
            if (kv.second) compact.old_views.push_back(kv.second);
        t->views.clear();   // (made again when next asked for)
        if (compact_names_moved()) destroy_bump(t);   // (CN1: what was resolved to this texture's views is stale, only that)
        t->image = image;
        t->last_value = std::max(t->last_value, rec_value);   // (its end, if it goes now, waits for the copy too)
        compact.moved++, compact.moved_bytes += t->bytes + t->pad;
    }
    compact.passes++;
    if (!cmd) {   // (nothing of this pass could be moved: ended at once)
        uint64_t freed = 0;
        uint32_t blocks = 0;
        if (!image_compact_pass_end(&freed, &blocks)) {
            compact.all_moved += compact.moved, compact.all_freed += freed;
            logf("vk: VRAM compacted: %llu textures moved (%llu MB) in %llu passes, %llu left where they were; %u blocks (%llu MB) "
                 "given back to the driver; %llu MB in all so far", (unsigned long long)compact.moved,
                 (unsigned long long)(compact.moved_bytes >> 20), (unsigned long long)compact.passes,
                 (unsigned long long)compact.ignored, blocks, (unsigned long long)(freed >> 20),
                 (unsigned long long)(compact.all_freed >> 20));
            compact.next_check = frame_no + vram_compact::rest(compact.pressed);
        }
        return;
    }
    full_barrier(cmd, "compaction: after the copies");
    if (!compact_names_moved()) destroy_bump(nullptr);   // (what was resolved to the moved textures' views is stale: all of them)
    compact.in_pass = true, compact.value = rec_value;
}


Texture* texture_for_present(const nvn_tex* t) {
    Texture* tex = texture_get(t, false);
    if (tex && tex->gpu_written) return present_source = tex, tex;
    Texture* best = nullptr;   // (one rendered at its storage in another description)
    auto [a, b] = by_gpu.equal_range(t ? t->gpu : 0);
    for (auto it = a; it != b; ++it)
        if (it->second->gpu_written && (it->second->aspect & VK_IMAGE_ASPECT_COLOR_BIT) &&
            (!best || it->second->last_frame > best->last_frame))
            best = it->second;
    present_source = best ? best : tex;
    return best ? best : tex;
}

int64_t texture_readback_wait_ns() { return st_readback_wait_ns.load(std::memory_order_relaxed); }
int64_t texture_frame_ns() { return st_texture_frame_ns.load(std::memory_order_relaxed); }
uint64_t linux_pressure_shortfall(uint64_t* seq) {
    if (seq) *seq = linux_shortfall_seq.load(std::memory_order_acquire);
    return linux_shortfall_bytes.load(std::memory_order_acquire);
}

// (longshot) The dead transient targets' switches (texture_frame's eviction reads them too). RX_VK_DEAD_TARGETS=0: none let go
// before the sweep of every 600 presents; RX_VK_DEAD_EVERY=<presents>: how often they are looked for; RX_VK_DEAD_MIN_UNUSED
bool dead_targets_on() {
    static const bool on = !getenv("RX_VK_DEAD_TARGETS") || atoi(getenv("RX_VK_DEAD_TARGETS")) != 0;
    return on;
}
uint64_t dead_every_presents() {
    static const uint64_t n = getenv("RX_VK_DEAD_EVERY") ? (uint64_t)std::max(1, atoi(getenv("RX_VK_DEAD_EVERY"))) : 1;
    return n;
}
uint64_t dead_min_unused_presents() {
    static const uint64_t n = getenv("RX_VK_DEAD_MIN_UNUSED") ? (uint64_t)std::max(1, atoi(getenv("RX_VK_DEAD_MIN_UNUSED"))) : 1;
    return n;
}
uint64_t st_dead_swept, st_dead_swept_bytes;   // (let go by dead_targets_sweep so far)
/// (longshot) Between the eviction's passes (dead_targets.h): the render targets another target was drawn over from another start
/// since their last use (target_overlap.h), unused for RX_VK_DEAD_MIN_UNUSED presents and done with by the GPU, let go as that
/// pass lets them go: nothing written back (their storage is another target's now), their images to the target pool
// (longshot #3259, RX_VK_TARGET_LAYERS_OVER=1) A multi-layer render target (the game's 3072x3072x3 shadow cascades,
// 54 MB each) goes once newer targets drew over 7/8 of it. On unless =0.
// (longshot #3259, RX_VK_STALE_ALIAS=1) A texture the GPU never drew, whose storage a render target from the same start
// drew over after its last use (e.g. the 64 MB 4096x4096 R32F view of the D32F shadow target), goes as drawn-over. On unless =0.
bool stale_alias_on() {
    static const bool on = [] { const char* e = getenv("RX_VK_STALE_ALIAS"); return !(e && atoi(e) == 0); }();
    return on;
}
bool target_layers_over_on() {
    static const bool on = [] { const char* e = getenv("RX_VK_TARGET_LAYERS_OVER"); return !(e && atoi(e) == 0); }();
    return on;
}
void dead_targets_sweep(uint64_t completed) {
    const uint64_t need = dead_min_unused_presents();
    const int mode = tex_btree_fast_cur_mode();
    // (the rendered textures only, rendered_targets, not the whole table; the list kept from one present to the next; and
    // nothing sorted at a present where no target is a candidate)
    struct DeadSpan {
        uint64_t gpu, end, last_written;
        const Texture* tex;
    };
    static thread_local std::vector<DeadSpan> spans;
    static thread_local std::vector<const Texture*> by_start;
    static thread_local std::vector<Texture*> gone_vec, gone_legacy;
    spans.clear();
    by_start.clear();
    gone_vec.clear();
    gone_legacy.clear();
    uint64_t longest = 0;
    bool any = false;
    const auto candidate = [&](const Texture* tex) {
        return tex->gpu_written && tex->first_render_frame && tex->guest_size &&
               dead_targets::candidate(frame_no, tex->last_frame, need, tex->last_value, completed,
                                       tex->levels == 1 && (tex->layers == 1 || target_layers_over_on()) && tex->depth <= 1);
    };
    for (const Texture* t : rendered_targets) {
        if (!t->gpu_written || !t->first_render_frame || !t->guest_size) continue;
        if (mode != 0) spans.push_back(DeadSpan{t->gpu, t->gpu + t->guest_size, t->last_written, t});
        if (mode != 1) by_start.push_back(t);
        longest = std::max(longest, t->guest_size);
        any = any || candidate(t);
    }
    if (!any) return;
    if (mode != 0) {
        std::sort(spans.begin(), spans.end(), [](const DeadSpan& a, const DeadSpan& b) { return a.gpu < b.gpu; });
        for (Texture* tex : rendered_targets) {
            if (!candidate(tex)) continue;
            const uint64_t lo = tex->gpu, hi = tex->gpu + tex->guest_size;
            auto it = std::lower_bound(spans.begin(), spans.end(), lo > longest ? lo - longest : 0,
                                       [](const DeadSpan& s, uint64_t g) { return s.gpu < g; });
            target_overlap::ShiftedOver over{lo, hi, tex->last_frame};
            for (; it != spans.end() && it->gpu < hi; ++it) {
                if (it->tex == tex) continue;
                over.add(it->gpu, it->end, it->last_written);
                if (over.gone(tex->layers > 1)) {
                    gone_vec.push_back(tex);
                    break;
                }
            }
        }
    }
    if (mode != 1) {
        std::vector<Texture*>& out_vec = (mode == 0) ? gone_vec : gone_legacy;
        std::sort(by_start.begin(), by_start.end(), [](const Texture* a, const Texture* b) { return a->gpu < b->gpu; });
        for (Texture* tex : rendered_targets) {
            if (!candidate(tex)) continue;
            const uint64_t lo = tex->gpu, hi = tex->gpu + tex->guest_size;
            auto it = std::lower_bound(by_start.begin(), by_start.end(), lo > longest ? lo - longest : 0,
                                       [](const Texture* t, uint64_t g) { return t->gpu < g; });
            target_overlap::ShiftedOver over{lo, hi, tex->last_frame};
            for (; it != by_start.end() && (*it)->gpu < hi; ++it) {
                if (*it == tex) continue;
                over.add((*it)->gpu, (*it)->gpu + (*it)->guest_size, (*it)->last_written);
                if (over.gone(tex->layers > 1)) {
                    out_vec.push_back(tex);
                    break;
                }
            }
        }
    }
    if (mode == 2) {
        std::sort(gone_vec.begin(), gone_vec.end());
        std::sort(gone_legacy.begin(), gone_legacy.end());
        chk_checks.fetch_add(1, std::memory_order_relaxed);
        if (!gone_vec.empty()) chk_hits.fetch_add(1, std::memory_order_relaxed);
        if (gone_vec != gone_legacy) {
            chk_mismatches.fetch_add(1, std::memory_order_relaxed);
            static int logged;
            if (logged++ < 20)
                logf("vk: tex_btree_get_fast dead_targets_sweep mismatch: fast=%zu legacy=%zu",
                     gone_vec.size(), gone_legacy.size());
        }
        gone_vec.swap(gone_legacy);
    }
    if (gone_vec.empty()) return;
    std::sort(gone_vec.begin(), gone_vec.end());
    gone_vec.erase(std::unique(gone_vec.begin(), gone_vec.end()), gone_vec.end());
    for (Texture* tex : gone_vec) {   // (each one's end as the eviction's)
        st_dead_swept++, st_dead_swept_bytes += tex->bytes;
        watch_tex(tex, "evicted");
        if (remade_log_on()) {
            std::lock_guard lk(evicted_mu);
            if (evicted_at.size() > 20000) evicted_at.clear();   // (a bound: only the recent ones matter)
            evicted_at[evicted_key(tex->gpu, tex->width, tex->height, tex->nvn_format)] = {frame_no, tex->gpu_written};
            remade.erase(tex);
        }
        destroy_later(*tex, completed);
        forget_gpu(tex);
    }
    struct GoneSet {
        std::vector<Texture*>& v;
        size_t rem;
        bool empty() const { return rem == 0; }
        size_t count(const Texture* p) const {
            return std::binary_search(v.begin(), v.end(), const_cast<Texture*>(p)) ? 1 : 0;
        }
        size_t erase(const Texture* p) {
            if (!count(p)) return 0;
            --rem;
            return 1;
        }
    } gone{gone_vec, gone_vec.size()};
    rendered_forget(gone);
    for (auto it = textures.begin(); it != textures.end() && !gone.empty();) {
        if (gone.erase(it->second.get())) it = textures.erase(it);
        else ++it;
    }
}

/// (longshot) the images that served a new texture's blocks (astc_reuse.h): gone, unless their own texture was used since
void reuse_retire_frame() {
    std::vector<Texture*> went;
    {
        std::lock_guard lk(reuse_mu);
        went.swap(reuse_gone);
    }
    std::unordered_set<const Texture*> gone;
    for (Texture* t : went) {
        if (!t->reuse_retire) continue;
        t->reuse_retire = false;
        watch_tex(t, "its image served a new texture: retired");
        if (!t->gpu_written && t->uploaded && !remade_skip_old()) {   // (made again here, it is uploaded from memory: evict's)
            std::lock_guard lk(from_memory_mu);
            if (evicted_from_memory.size() > 50000) evicted_from_memory.clear();
            evicted_from_memory[evicted_key(t->gpu, t->width, t->height, t->nvn_format)] = t->guest_size;
        }
        destroy_later(*t, completed_value);   // (#943: the newest the GPU finished, as texture_frame last read it)
        forget_gpu(t);
        gone.insert(t);
    }
    st_reuse_retired += (int64_t)gone.size();
    rendered_forget(gone);
    for (auto it = textures.begin(); it != textures.end() && !gone.empty();) {
        if (gone.erase(it->second.get())) it = textures.erase(it);
        else ++it;
    }
}
/// (longshot) A finalized texture the GPU drew whose storage the game has since written over (the CPU wrote three quarters of it or more
/// since it was finalized): its image holds nothing that memory holds on the console, and a draw that sampled it would take the
/// memory's contents over its texels (texture_touch). Only a texture of 32 KB or more: a small one shares its pages with what the game
/// keeps beside it, and a write there says nothing of it. The eviction pass lets such a texture go whatever the budget says
bool finalized_obsolete(const Texture& t) {
    if (!t.released || !t.gpu_written || t.gpu >= (1ull << 40) || t.guest_size < (32ull << 10)) return false;
    static thread_local Ranges written;
    written.clear();
    memory_written_runs(t.guest, t.guest_size, t.release_gen, written);
    uint64_t sum = 0;
    for (const auto& r : written) sum += r.second - r.first;
    return sum * 4 >= t.guest_size * 3;
}
void texture_complete_writes(uint64_t completed) {
    std::lock_guard lk(gpu_wrote_mu);
    const int mode = tex_btree_fast_cur_mode();
    sync_gpu_wrote_mode_locked(mode);
    if (mode != 1) gpu_wrote.complete(completed);
    if (mode != 0) gpu_wrote_btree.complete(completed);
}
// (base PS5, NEXT-STEPS item 1b; RX_VK_EVICT_PAUSE_AGE=1: every frame ages, as before) A texture's age for the over-budget
// eviction counts only the presents that drew the scene: one with fewer than RX_VK_EVICT_PAUSE_DRAWS (250) draws is a pause,
// inventory or map frame (klog_52: 113-219 draws paused in the Market, 1,000-3,500 in play) and does not age the world's
// textures. Paused for 10 s, the Market's 382 textures went "over the budget" after 2 s, and on unpause they were all made
// again in the same frames (an 876 ms frame, "made again over this storage, it starts empty"). The memory guard's paths
// (its emergency, the "memory short" pass, the reserve) still go by real frames: this keeps nothing they would let go
namespace {
constexpr uint64_t kQuietRing = 16384;   // (presents: ~9 minutes at 30 fps; older than that, the plain age)
uint64_t quiet_total = 0;                // (pause presents so far)
uint64_t zone_event_at = 0;              // (ZP: the present a load's dark run ended at; 0 none yet)
uint64_t zone_event_run = 0;             // (and how many presents it was)
uint64_t zone_dark_now = 0;              // (ZP4: the dark run so far, 0 outside one)
uint64_t quiet_at[kQuietRing];           // (quiet_total as it was at each present, by frame_no)
}   // namespace
static uint64_t play_age(uint64_t last) {   // (presents since `last` that drew the scene)
    const uint64_t raw = frame_no > last ? frame_no - last : 0;
    if (raw >= kQuietRing) return raw;
    const uint64_t q = quiet_total - quiet_at[last & (kQuietRing - 1)];
    return q < raw ? raw - q : 0;
}
void texture_frame(uint64_t completed) {
    const TraceTimer timed{st_texture_frame_ns};   // (longshot: the frame trace's tex_frame_ms)
    upload_frame_report();
    frame_upload_ns.store(0, std::memory_order_relaxed);
    frame_astc_uploads.store(0, std::memory_order_relaxed);
    frame_astc_bytes.store(0, std::memory_order_relaxed);
    if (const int64_t d = st_deferred_frame.exchange(0, std::memory_order_relaxed)) {
        // (the views and descriptor sets resolved to the placeholder this frame go stale, as when textures go: the next frame
        // looks those textures up again, and uploads them. With the ring: a bump for the placeholder alone, which only lookups that
        // resolved to no texture see (those never stand across a bump), not every cached view)
        destroy_bump(&kPlaceholderTag);
        static int told;
        if (told++ < 40 || st_deferred.load(std::memory_order_relaxed) % 2000 < d)
            logf("vk: %lld new ASTC textures left for a later frame (this frame's uploads took their budget; %lld so far)", (long long)d,
                 (long long)st_deferred.load(std::memory_order_relaxed));
    }
    completed_value = completed;
    texture_complete_writes(completed);
    frame_no++;
    if (frame_no % 300 == 0) kinds_file_frame();   // (longshot #3259: flush persistent ASTC kinds cache async)
    {   // (item 1b: this present a pause frame? play_age above)
        static const bool age_always = env_on("RX_VK_EVICT_PAUSE_AGE");
        static const int64_t quiet_draws = getenv("RX_VK_EVICT_PAUSE_DRAWS") ? std::max(0, atoi(getenv("RX_VK_EVICT_PAUSE_DRAWS"))) : 250;
        static int64_t l_draws = 0;
        static uint64_t quiet_run = 0, quiet_logged = 0;
        int64_t now_d = 0, skipped_ = 0, dispatches_ = 0, pipes_ = 0;
        draw_stats(&now_d, &skipped_, &dispatches_, &pipes_);   // (vk_draw.cpp: every draw recorded so far)
        const int64_t dd = now_d - l_draws;
        l_draws = now_d;
        // (MN1, 2026-11-24: the menu-close hitch) The game's pause and panel menus (items, equipment, map, quest log) cover the
        // screen and the game draws no world behind them, but the item page's 3D Link takes them to 300-500 draws, past the
        // draw-count rule, and RX_VK_EVICT_PAUSE_AGE=1 (in the shipped env since 11-21) turns that rule off. newest-logs/4.log:
        // "641 textures retired ... budget 632" as the menu opened, then on its close a 52 ms upload frame, 218 textures left for
        // later frames and more upload frames. Here a present while those screens update (host/oot_menu.c, the same hook as
        // Sprint's) is a quiet one whatever the draws or that switch. The memory guard's paths still go by real frames.
        // RX_VK_EVICT_MENU_AGE=1: menu frames age the textures, as before
        static const bool menu_age = env_on("RX_VK_EVICT_MENU_AGE");
        static uint64_t menu_run = 0, menu_logged = 0;
        // (2026-12-03, MC1: and the pages opened from the pause menu, the save files' lists: 106.log took the Load list for a load)
        const bool in_menu = !menu_age && hos_oot_menu_pages();
        if (in_menu) menu_run++;
        else {
            if (menu_run >= 30 && menu_logged++ < 50)
                logf("vk: %llu presents in the game's pause or panel menu did not age the textures (RX_VK_EVICT_MENU_AGE=1: they did)",
                     (unsigned long long)menu_run);
            menu_run = 0;
        }
        {   // (ZP, 2026-11-28) a load: a run of presents with fewer than RX_VK_ZONE_DARK_DRAWS draws (250), no menu up, at least
            // RX_VK_ZONE_DARK_RUN long (15: half a second at 30), ended by one that draws the scene again. The map's name is not
            // read on the console (host/hos_main.c builds its readers for the PC's debug tools only), and the pause and panel
            // menus are told apart by hos_oot_menu_open
            static const int64_t dark_draws = getenv("RX_VK_ZONE_DARK_DRAWS") ? std::max(1, atoi(getenv("RX_VK_ZONE_DARK_DRAWS"))) : 250;
            static const uint64_t dark_min = getenv("RX_VK_ZONE_DARK_RUN") ? (uint64_t)std::max(2, atoi(getenv("RX_VK_ZONE_DARK_RUN"))) : 15;
            static uint64_t dark_run = 0;
            if (!in_menu && dd >= 0 && dd < dark_draws) {
                dark_run++;
            } else {
                if (!in_menu && dark_run >= dark_min) zone_event_at = frame_no, zone_event_run = dark_run;
                if (in_menu || dd >= dark_draws) dark_run = 0;
            }
            zone_dark_now = dark_run >= dark_min ? dark_run : 0;   // (ZP4: a load under way)
            zone_dark_active.store(zone_dark_now != 0, std::memory_order_relaxed);
            if (zone_dark_now || (!in_menu && zone_event_at == frame_no)) {
                const uint64_t grace = zone_full_frames();
                if (grace) zone_full_until.store(frame_no + grace, std::memory_order_relaxed);
            }
        }
        if (in_menu || (!age_always && dd >= 0 && dd < quiet_draws)) {
            quiet_total++, quiet_run++;
        } else {
            if (quiet_run >= 300 && quiet_logged++ < 50)
                logf("vk: %llu presents with fewer than %lld draws (a pause or menu) did not age the textures (RX_VK_EVICT_PAUSE_AGE=1: "
                     "they did)", (unsigned long long)quiet_run, (long long)quiet_draws);
            quiet_run = 0;
        }
        quiet_at[frame_no & (kQuietRing - 1)] = quiet_total;
    }
    drawn_writeback_frame();
    reuse_retire_frame();
    {   // (staging arenas the GPU is done with, beyond 256 MB of them, and any over 64 MB: freed. A scene change stages
        // hundreds of MB to over a GB (the course maps, the terrain's ASTC arrays), and that host memory was kept)
        // (longshot: 64 on a card of 6 GB or less. On one with resizable BAR the arenas are VRAM: VMA puts a host-visible buffer the GPU
        // reads (STORAGE: the ASTC decoder) in DEVICE_LOCAL | HOST_VISIBLE. The RTX 4050 Laptop held 4 idle ones, 256 MB of 5.7 GB, through
        // all of Kokiri gameplay, which stages ~nothing. A scene change makes the ones it needs again. RX_VK_STAGING_KEEP_MB=256: as before)
        static const uint64_t keep = []() -> uint64_t {
            if (const char* e = getenv("RX_VK_STAGING_KEEP_MB")) return (uint64_t)atoi(e) << 20;
            uint64_t used = 0, allowed = 0;
            return (vram_usage(&used, &allowed) && allowed <= (6ull << 30) + (512ull << 20) ? 64ull : 256ull) << 20;
        }();
        uint64_t kept = 0;
        const int arena_mode = tex_btree_fast_cur_mode();
        const auto arena_now = (arena_mode != 0 && !arenas.empty()) ? std::chrono::steady_clock::now()
                                                                    : std::chrono::steady_clock::time_point{};
        for (auto it = arenas.begin(); it != arenas.end();) {
            const bool idle = it->value <= completed && it->value != rec_value;
            // (and one nothing has staged into for 30 s, or 5 s while Linux memory pressure is on: Kokiri Forest's gameplay stages
            // next to nothing, and the 64 MB it kept are VRAM behind the BAR. A load makes one again. RX_VK_STAGING_IDLE_S=<n>:
            // that long, 0: kept)
            static const int64_t idle_s = getenv("RX_VK_STAGING_IDLE_S") ? atoll(getenv("RX_VK_STAGING_IDLE_S")) : 30;
            const int64_t wait_s = linux_pressed && idle_s > 5 ? 5 : idle_s;
            const auto now_t = arena_mode != 0 ? arena_now : std::chrono::steady_clock::now();
            const bool stale = wait_s && now_t - it->used_at > std::chrono::seconds(wait_s);
            // (longshot #568: up to 256 MB of the ones staged into in the last N s stay whatever `keep` is: frames that stage in a
            // row need two arenas taking turns, and with 64 MB kept the idle one went at every second present and was made again,
            // 9 to 41 ms each on a Steam Deck. Off by default on the console (direct memory is short): RX_VK_STAGING_BURST_S=<n>)
#if defined(__PROSPERO__)
            static const int64_t burst_s = getenv("RX_VK_STAGING_BURST_S") ? atoll(getenv("RX_VK_STAGING_BURST_S")) : 0;
#else
            static const int64_t burst_s = getenv("RX_VK_STAGING_BURST_S") ? atoll(getenv("RX_VK_STAGING_BURST_S")) : 2;
#endif
            const bool recent = burst_s && !pool_pressure && now_t - it->used_at < std::chrono::seconds(burst_s);
            const uint64_t allowed = recent ? std::max<uint64_t>(keep, 256ull << 20) : keep;
            if (idle && (it->size > kArena || kept + it->size > allowed || stale || linux_entered_pressure)) {
                destroy_buffer(it->buffer, it->allocation);
                it = arenas.erase(it);
                continue;
            }
            kept += it->size;
            ++it;
        }
        linux_entered_pressure = false;
        if (frame_no % 600 == 0) {   // (the process's memory now and then: what the host side holds)
            PROCESS_MEMORY_COUNTERS_EX pm{};
            pm.cb = sizeof pm;
            if (K32GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*)&pm, sizeof pm))
                logf("vk: memory: working set %llu MB (peak %llu), private %llu MB, staging %llu MB in %zu arenas, %llu made "
                     "so far (%.0f ms)",
                     (unsigned long long)(pm.WorkingSetSize >> 20), (unsigned long long)(pm.PeakWorkingSetSize >> 20),
                     (unsigned long long)(pm.PrivateUsage >> 20), (unsigned long long)(kept >> 20), arenas.size(),
                     (unsigned long long)st_arena_makes.load(), st_arena_make_ns.load() / 1e6);
        }
#if defined(__linux__) && defined(__GLIBC__)
        // (glibc's heap: what its arenas hold free. The shader translation and the loads' decoding leave their garbage spread through
        // the threads' arenas (26 of them, 1.2 GB resident in Kokiri Forest, the heap's growth in a scene change never going back),
        // and a free chunk's pages are the process's till malloc_trim gives them to the system. Asked on a worker, when 192 MB or
        // more are free (64 MB while Linux memory pressure is on): RX_VK_MALLOC_TRIM_MB=<n>: that many, 0: never; the "vk: malloc:"
        // line says what the arenas hold)
        // (every 1800 presents, or every 600 while Linux memory pressure is on so long as the last trim gave at least 16 MB back
        // or free arena bytes grew by 64 MB since it: mallinfo2 walks every free chunk of every arena with its lock held)
        {
            static std::atomic<bool> busy{false};
            static std::atomic<uint64_t> last_unreturned_mb{0};
            const bool log_malloc = frame_no % 1800 == 0;
            const bool check_malloc = log_malloc || (linux_pressed && frame_no % 600 == 0);
            if (check_malloc && !busy.exchange(true)) {
                const bool pressed_now = linux_pressed;
                jobs_push([log_malloc, pressed_now] {
                    static const uint64_t trim_mb = getenv("RX_VK_MALLOC_TRIM_MB") ? (uint64_t)atoll(getenv("RX_VK_MALLOC_TRIM_MB")) : 192;
                    const uint64_t threshold_mb = pressed_now && trim_mb > 64 ? 64 : trim_mb;
                    const struct mallinfo2 a = mallinfo2();
                    const uint64_t free_mb = (uint64_t)(a.fordblks >> 20);
                    const uint64_t prev_unreturned = last_unreturned_mb.load(std::memory_order_relaxed);
                    PROCESS_MEMORY_COUNTERS_EX pm0{};
                    pm0.cb = sizeof pm0;
                    K32GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*)&pm0, sizeof pm0);
                    if (log_malloc)
                        logf("vk: malloc: %llu MB in arenas (%llu MB in use, %llu MB free, %llu MB of it at the tops), %llu MB mapped",
                             (unsigned long long)(a.arena >> 20), (unsigned long long)(a.uordblks >> 20), (unsigned long long)free_mb,
                             (unsigned long long)(a.keepcost >> 20), (unsigned long long)(a.hblkhd >> 20));
                    if (threshold_mb && free_mb >= threshold_mb && (log_malloc || !prev_unreturned || free_mb >= prev_unreturned + 64)) {
                        uint64_t avail0 = 0, swap0 = 0, avail1 = 0, swap1 = 0;
                        linux_pressure::read_meminfo(&avail0, &swap0);
                        const auto t0 = std::chrono::steady_clock::now();
                        malloc_trim(0);
                        PROCESS_MEMORY_COUNTERS_EX pm1{};
                        pm1.cb = sizeof pm1;
                        K32GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*)&pm1, sizeof pm1);
                        linux_pressure::read_meminfo(&avail1, &swap1);
                        const uint64_t now_free_mb = (uint64_t)(mallinfo2().fordblks >> 20);
                        const uint64_t before_mb = (uint64_t)(pm0.PrivateUsage >> 20), after_mb = (uint64_t)(pm1.PrivateUsage >> 20);
                        const uint64_t priv_saved_mb = before_mb > after_mb ? before_mb - after_mb : 0;
                        const uint64_t sys_saved_mb = (avail1 + swap1) > (avail0 + swap0) ? ((avail1 + swap1) - (avail0 + swap0)) >> 20 : 0;
                        const uint64_t saved_mb = std::max(priv_saved_mb, sys_saved_mb);
                        last_unreturned_mb.store(saved_mb < 16 ? now_free_mb : 0, std::memory_order_relaxed);
                        logf("vk: malloc_trim: %llu MB free in the arenas now, the process's private memory %llu -> %llu MB (%.0f ms)",
                             (unsigned long long)now_free_mb, (unsigned long long)before_mb, (unsigned long long)after_mb,
                             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                    }
                    busy = false;
                });
            }
        }
#endif
    }
    bc_scratch_idle();
    compact_step(completed);   // (longshot, RX_VK_COMPACT: while its pass is open nothing of the textures' pool is freed)
    // (2026-12-02, DEAD_SAFE_PACE) Pace GPU-completed dead texture frees per present (8 normally, 32 under pressure)
    // and skip the unnecessary recorder-thread drain (rec::DeadSafe) for entries with value > 0 && value <= completed
    // (already finished on the GPU frames ago; 78.log showed 15-49 ms vkDestroyImageView boundary stalls on turns).
    static const int dead_cap_base = getenv("RX_VK_DEAD_PER_FRAME") ? std::max(0, atoi(getenv("RX_VK_DEAD_PER_FRAME"))) : 8;
    int dead_cap = dead_cap_base;
#ifdef __PROSPERO__
    if (dead_cap > 0 && (dead.size() > 256 || hos_ps5_direct_room() < (512ull << 20))) dead_cap = std::max(dead_cap, 32);
#else
    if (dead_cap > 0 && dead.size() > 256) dead_cap = std::max(dead_cap, 32);
#endif
    int dead_freed = 0;
    for (auto it = dead.begin(); it != dead.end();) {
        if (compact.in_pass) break;   // (longshot, RX_VK_COMPACT: nothing is freed while a pass is open; a frame or two)
        if (it->value > completed) {
            ++it;
            continue;
        }
        if (it->pool_key) {   // (a render target's image: kept for the next of its shape, above)
            pool_put(*it);
            it = dead.erase(it);
            continue;
        }
        if (dead_cap > 0 && dead_freed >= dead_cap) break;
        if (it->value > 0) {
            rec::DeadSafe safe;
            for (VkImageView v : it->views) vkDestroyImageView(dev.device, v, nullptr);
            destroy_image(it->image, it->allocation);
            if (it->buffer) destroy_buffer(it->buffer, it->buffer_alloc);
            for (VkDeviceMemory m : it->memory) vkFreeMemory(dev.device, m, nullptr);
        } else {
            for (VkImageView v : it->views) vkDestroyImageView(dev.device, v, nullptr);
            destroy_image(it->image, it->allocation);
            if (it->buffer) destroy_buffer(it->buffer, it->buffer_alloc);
            for (VkDeviceMemory m : it->memory) vkFreeMemory(dev.device, m, nullptr);
        }
        dead_freed++;
        it = dead.erase(it);
    }
    pool_trim();
    // A budget: RX_VK_VRAM_MB of textures (default 4096), and less when the driver says the process is near what it
    // may have (other programs use the GPU too). The least recently used go first, down to 7/8 of it; nothing the
    // last 8 presents used, nothing recorded work may still read.
    static uint64_t own = 0;
    if (!dead_targets::pass_due(frame_no)) {
        // (longshot) the dead transient targets on the presents between the passes (dead_targets.h)
        static const bool evicting = !env_on("RX_VK_NO_EVICT");
        if (dead_targets::sweep_due(frame_no, dead_every_presents(), evicting && dead_targets_on())) dead_targets_sweep(completed);
        return;
    }
    uint64_t used = 0, allowed = 0, block_free = 0;
    const bool known = vram_usage(&used, &allowed, &block_free);
    // (longshot) RX_VK_VRAM_MB=<MB> for a test, else the one rule by what the driver allows at the first look: texture_budget.h.
    // No menu row or Quality preset sets it
    if (!own) {
        const bool igpu = dev.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
        const uint64_t a = known ? allowed : 0;
        own = getenv("RX_VK_VRAM_MB") ? (uint64_t)atoi(getenv("RX_VK_VRAM_MB")) << 20
              : igpu                 ? texture_rule::integrated_bytes(a, device_vram_bytes())
                                     : texture_rule::dedicated_bytes(a, device_vram_bytes(), system_ram_bytes());
        if (!igpu)   // (the integrated GPUs' own line follows, with their caps by the system's RAM)
            logf("vk: texture budget: %llu MB (driver allows %llu MB, the card has %llu MB, RAM %llu MB%s)",
                 (unsigned long long)(own >> 20), (unsigned long long)(a >> 20), (unsigned long long)(device_vram_bytes() >> 20),
                 (unsigned long long)(system_ram_bytes() >> 20), getenv("RX_VK_VRAM_MB") ? ", RX_VK_VRAM_MB" : "");
    }
    {   // (longshot) an integrated GPU's "VRAM" is the system's RAM, dynamically calculated based on system RAM
        static bool told;
        if (!getenv("RX_VK_VRAM_MB") && dev.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
            // Get system RAM
            uint64_t system_ram = 0;
#if defined(_WIN32)
            MEMORYSTATUSEX mem_info{sizeof(MEMORYSTATUSEX)};
            if (GlobalMemoryStatusEx(&mem_info)) {
                system_ram = mem_info.ullTotalPhys;
            }
#else
            // Linux: read from /proc/meminfo
            FILE* f = fopen("/proc/meminfo", "r");
            if (f) {
                char line[256];
                while (fgets(line, sizeof(line), f)) {
                    if (sscanf(line, "MemTotal: %llu kB", (unsigned long long*)&system_ram) == 1) {
                        system_ram *= 1024;
                        break;
                    }
                }
                fclose(f);
            }
#endif
            if (system_ram == 0) system_ram = 8ull << 30;  // 8 GB fallback

            // Reserve memory for non-texture usage:
            // - Game's own allocations (~10 GB for NS2 games)
            // - Render targets, buffers, pipelines (~3-4 GB)
            // - OS and other apps (~2-4 GB)
            // - Driver overhead
            uint64_t reserved = std::min<uint64_t>(system_ram / 3, 16ull << 30);
            if (reserved < 8ull << 30) reserved = 8ull << 30;

            uint64_t available = system_ram > reserved ? system_ram - reserved : 0;
            uint64_t driver_budget = own;  // (its share of the allowance: texture_budget.h integrated_bytes)
            uint64_t budget = std::min(available, driver_budget);

            // Hard caps based on system RAM
            if (system_ram <= 8ull << 30) {
                budget = std::min<uint64_t>(budget, 1536ull << 20);   // 1.5 GB
            } else if (system_ram <= 12ull << 30) {
                budget = std::min<uint64_t>(budget, 2048ull << 20);   // 2 GB
            } else if (system_ram <= 16ull << 30) {
                budget = std::min<uint64_t>(budget, 2560ull << 20);   // 2.5 GB (previous default)
            } else if (system_ram <= 24ull << 30) {
                budget = std::min<uint64_t>(budget, 3584ull << 20);   // 3.5 GB
            } else if (system_ram <= 32ull << 30) {
                budget = std::min<uint64_t>(budget, 4096ull << 20);   // 4 GB
            } else {
                budget = std::min<uint64_t>(budget, 6144ull << 20);   // 6 GB (dGPU max)
            }

            budget = std::max<uint64_t>(budget, 1024ull << 20);  // Minimum 1 GB
            budget = std::min(budget, driver_budget);  // Don't exceed driver's limit
            own = budget;

            if (!told) {
                told = true;
                // (the allowance itself, not the share: "driver allows 3331 MB" was read as the limit on a UHD Graphics allowed 7402)
                logf("vk: integrated GPU texture budget: %llu MB (system RAM %llu GB, driver allows %llu MB, its share for textures "
                     "%llu MB, reserved %llu GB)",
                     (unsigned long long)(own >> 20),
                     (unsigned long long)(system_ram >> 30),
                     (unsigned long long)((known ? allowed : 0) >> 20),
                     (unsigned long long)(driver_budget >> 20),
                     (unsigned long long)(reserved >> 30));
            }
        }
    }
    uint64_t budget = own;
    // (near what the driver allows, the budget shrinks by the excess. The excess of what the process holds less the
    // free space in VMA's blocks, which new images take before VMA makes a block: measured by the blocks alone, the
    // textures evicted freed space inside them that the driver still counted, so 10 frames later the budget shrank
    // again. A race kept ~3 GB free in the blocks and evicted and made again ~100 textures every 10 frames (1300 at
    // once), mostly the same ones: their uploads and decodes, and images made empty in the frame that drew them.
    // The driver's own count near its limit (97%) still squeezes, whatever the blocks hold free: then it pages VRAM
    // out. RX_VK_BUDGET_BY_BLOCKS=1: as before)
    static const bool by_blocks = env_on("RX_VK_BUDGET_BY_BLOCKS");
    uint64_t evict_to = 0;   // (longshot, RX_VK_COMPACT: what an eviction goes down to when the compaction's hold set the budget)
    uint64_t hold_to = 0;    // (and what the hold's own line asks for, when the reserve's lower line set evict_to)
    // (longshot, RX_VK_COMPACT) compacted, only the textures' pool's free space comes off the count: vram_compact.h
    uint64_t reclaim = block_free;
    bool kept_only = false;   // (the textures' pool is down to its blocks made at the start: the 97% rule, below)
    if (compact_on()) {
        uint64_t pool_blocks = 0, pool_free = 0, pool_kept = 0;
        if (textures_pool_usage(&pool_blocks, &pool_free, &pool_kept)) reclaim = vram_compact::reclaimable(block_free, pool_free);
        kept_only = vram_compact::kept_only(pool_blocks, pool_kept);
    }
    const uint64_t pressure = by_blocks ? used : used - std::min(used, reclaim);
    pool_pressure = !known ? 0 : (used > allowed / 100 * 97) ? 2 : (pressure > allowed / 10 * 9) ? 1 : 0;   // (longshot #637)
#ifdef __PROSPERO__
    // (2026-12-07, PS5_COMPACT_PRESS) On PS5's unified memory RADV's `used > 90% of allowed` (~7.2 GB) is never reached
    // because guest pages + CPU heap hold the other ~8 GB outside RADV's count. Drive compact.pressed from actual PS5
    // direct-memory room (< reserve + band = 1,024 MiB) so compaction uses its 120-present (4 s) rest instead of 600 (20 s).
    compact.pressed = (known && vram_compact::pressed(used, allowed)) ||
                      hos_ps5_direct_room() < ps5_tex_reserve() + ps5_evict_band();
#else
    compact.pressed = known && vram_compact::pressed(used, allowed);   // (longshot, RX_VK_COMPACT: by the driver's own count)
#endif
    const uint64_t size_budget = budget;   // (the budget as a size, before the rules that take an excess off it: rule_target)
    if (known && pressure > allowed / 10 * 9) {
        const uint64_t over = pressure - allowed / 10 * 9;
        budget = std::min(budget, total_bytes > over ? total_bytes - over : 0);
    }
    // (longshot, RX_VK_COMPACT: what the budget's size and the 90% rule ask on their own, before the hold's lines; the 97%
    // rule's joins it below. The hold's pass lets a texture unused for the eviction's own time go for that part, as a pass
    // does with the compaction off: vram_compact::hold_target)
    uint64_t rule_budget = budget;
    // (longshot, RX_VK_COMPACT) and the count is held at RX_VK_COMPACT_PCT% of the allowance (85; 50 to 90), as it will be once a
    // run has given the textures' free space back: within ~0.8 GB of what the driver allows the GPU's frame went from ~10 ms
    // to 13-20 ms with the shadows in place, the driver itself short. At 85 a five-minute walk across Hyrule Field at DLAA
    // 2560 x 1440 had 11-12 frames over 33 ms against 34-49 uncompacted, and a 1% low of 37 fps against 26-29
    if (compact_on() && known && !by_blocks) {
        static const uint64_t pct = getenv("RX_VK_COMPACT_PCT") ? (uint64_t)std::clamp(atoi(getenv("RX_VK_COMPACT_PCT")), 50, 90) : 85;
        const uint64_t held = vram_compact::held_budget(budget, total_bytes, used, reclaim, allowed, pct);
        // (and what goes is the excess alone. Over its budget the cache is cut to 7/8 of it, below: right for a budget that
        // is a size, but this one is "what the textures hold less the excess", crossed again whenever anything else grows.
        // A recorder started beside the game took 0.8 GB of the allowance as play came back from 14 s in the menu: the line
        // was crossed on five passes in a row and the cache went from 4,589 to 2,312 MB (0.875^5) in two seconds, the
        // textures made again at 65-90 ms a frame)
        if (held < budget) budget = evict_to = held;
        hold_to = evict_to;
        // (and a reserve under that line, for the textures long unused: vram_compact.h. The pass below takes the others only
        // for the hold's own line)
        const uint64_t reserve = vram_compact::held_budget(budget, total_bytes, used, reclaim, allowed, vram_compact::reserve_pct(pct));
        if (reserve < budget) budget = evict_to = reserve;
    }
    // (longshot) not while VMA's blocks hold an eighth of the allowance free: new images take that space, the driver's count does
    // not grow, and what this evicts frees space inside the blocks that the count keeps. Ten frames later it squeezed again: a
    // ratchet. On a 4 GB RX 5500M (3337 MB used of 3337, 1224 MB free in the blocks) a paused game, whose scene draws nothing,
    // lost 1700 MB of textures in seconds, made again on unpausing (the long wait), and the HUD's drawn textures went with them.
    // But only while the count is within the allowance: past it the driver pages VRAM out to system memory, whatever room the
    // blocks hold (#2156: an RTX 5050 8 GB at 7602 MB used of 6982 allowed, 1649 MB free in the blocks, paged 4.5 GB and ran at
    // 14-25 fps; v2.0.14, without this wait, squeezed there. Ported from Revens2's a4c7cb3). RX_VK_SQUEEZE_ALWAYS=1: as before
    static const bool squeeze_always = env_on("RX_VK_SQUEEZE_ALWAYS");
    // (longshot) an integrated GPU's line is lower: vram_compact::count_line_pct
    static const bool integrated = dev.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    static const uint64_t line_pct = vram_compact::count_line_pct(integrated);
    const uint64_t count_line = allowed / 100 * line_pct;
    // (longshot) and on an integrated GPU no room in the blocks spares it: vram_compact::room_in_blocks
    const bool room_in_blocks = !squeeze_always && vram_compact::room_in_blocks(used, allowed, block_free, integrated);
    // (nor while the textures' pool is down to its blocks made at the start, which VMA keeps: what this evicts would leave the
    // count as it is, the same ratchet, past the allowance too: there no eviction can bring the count down (#2711).
    // RX_VK_SQUEEZE_ALWAYS=1 squeezes there too)
    if (known && !by_blocks && !(kept_only && !squeeze_always) && used > count_line && !room_in_blocks) {
        const uint64_t over = used - count_line;
        budget = std::min(budget, total_bytes > over ? total_bytes - over : 0);
        rule_budget = std::min(rule_budget, total_bytes > over ? total_bytes - over : 0);
    }
#ifdef __PROSPERO__
    // (PS5) the game's pages come from the same pool as the textures: with less than the reserve free, every texture unused
    // for a second goes, not only what is over the renderer's own share. Leaving Hyrule Castle Town the town's 1.25 GB of
    // textures waited their turn under a loading screen while the game's next page found no memory
    static std::atomic<uint64_t> ps5_shed_frames{0};
    if (hos_ps5_direct_room() < ps5_tex_reserve()) {
        budget = 0;
        // (the render target pool, #637's tiers by the console's own memory: halved under the reserve, given back in the
        // memory guard's emergency. The driver's count rarely nears its allowance here, so the 90/97% rule alone never pressed it)
        pool_pressure = std::max<uint8_t>(pool_pressure, hos_ps5_mem_emergency() ? 2 : 1);
        const uint64_t n = ++ps5_shed_frames;
        if (n == 1 || n % 600 == 0)
            logf("vk: memory short (%llu MB free): textures unused for a second go (%llu frames of it so far)",
                 (unsigned long long)(hos_ps5_direct_room() >> 20), (unsigned long long)n);
    }
#endif
    // (longshot) and pipelines the driver refused for want of memory since the last look: what vram_compact::short_excess asks,
    // whatever the count said
    static int64_t refusals_seen = 0;
    const int64_t refusals = st_driver_out_of_memory.load(std::memory_order_relaxed);
    if (refusals != refusals_seen && known && !by_blocks && !(kept_only && !squeeze_always)) {
        const uint64_t over = vram_compact::short_excess(used, count_line);
        budget = std::min(budget, total_bytes > over ? total_bytes - over : 0);
        rule_budget = std::min(rule_budget, total_bytes > over ? total_bytes - over : 0);
        static int told;
        if (told++ < 8)
            logf("vk: the driver refused %lld pipeline(s) for want of memory (%llu MB used of %llu allowed): the textures give up %llu MB",
                 (long long)(refusals - refusals_seen), (unsigned long long)(used >> 20), (unsigned long long)(allowed >> 20),
                 (unsigned long long)(over >> 20));
    }
    refusals_seen = refusals;
    // (longshot) and Windows' commit limit (RAM plus the page file): every VRAM block is charged to the process's commit, as the
    // guest's memory is. A run on an RTX 4060 Ti held private commit at the VRAM blocks plus ~21 GB the whole way (19.3 GB at the
    // start, 35.4 GB in Hyrule Field with 13.3 GB of blocks); a 16 GB PC with a fixed 32 GB page file reached its 47.9 GB limit at
    // 33.9 GB of its own, a guest commit failed while an area loaded, and the game's next write there crashed it. Below the reserve
    // the shortfall comes off the textures' budget, as the driver's limit's excess does above; the eviction and the compaction
    // then give blocks back. RX_VK_COMMIT_RESERVE_MB=<MB> (default 2560; 0: off)
    {
        uint64_t commit_free = 0;
        const uint64_t reserve = commit_reserve();
        if (reserve && commit_headroom(&commit_free) && commit_free < reserve) {
            const uint64_t over = reserve - commit_free;
            budget = std::min(budget, total_bytes > over ? total_bytes - over : 0);
            rule_budget = std::min(rule_budget, total_bytes > over ? total_bytes - over : 0);
            static uint64_t said_at;
            if (!said_at || frame_no - said_at >= 600) {
                said_at = frame_no;
                logf("vk: commit limit near: %llu MB of commit left (reserve %llu MB); the textures' budget down to %llu MB of "
                     "their %llu MB (RX_VK_COMMIT_RESERVE_MB)", (unsigned long long)(commit_free >> 20),
                     (unsigned long long)(reserve >> 20), (unsigned long long)(budget >> 20),
                     (unsigned long long)(total_bytes >> 20));
            }
        }
    }
    // (longshot) and Linux's memory pressure (MemAvailable and SwapFree in /proc/meminfo, linux_pressure.h): on a 16 GB Steam
    // Deck OLED, guest shmem (5.6-6.0 GB), renderer anon (~3.9 GB) and VMA blocks share the same RAM while RADV's device-heap
    // budget (~7.5 GB) says VRAM is under 50% used. Every VMA block is kernel-pinned in physical RAM and cannot be swapped out,
    // so MemAvailable dipped to 180-440 MB with 4-7 GB in swap and earlyoom killed the game. Sampled every 30 presents (and shared
    // with imports_give_back through linux_shortfall_bytes so no file is read under pools_mu): below RX_VK_AVAIL_RESERVE_MB
    // (1536 MB) of MemAvailable or RX_VK_COMMIT_RESERVE_MB (2560 MB) of MemAvailable + SwapFree, PressureHold cuts the texture
    // budget on an integrated GPU (where VRAM is system RAM) from the texture total at entry (with a 512 MB floor) and steps it
    // back up once both reserves clear by 256 MB (kClearMargin), while the RAM-side valves (staging arenas, capture spares,
    // idle imports, malloc_trim) run on every GPU
    {
        static linux_pressure::PressureHold hold;
        static uint64_t cached_avail = 0, cached_swap = 0, held_cached = UINT64_MAX;
        static bool cached_has_swap = true, have_meminfo = false;
        const uint64_t avail_res = linux_avail_reserve(), commit_res = commit_reserve();
        if (!avail_res && !commit_res) {
            hold = {};
            held_cached = UINT64_MAX;
            linux_pressed = false;
            linux_shortfall_bytes.store(0, std::memory_order_release);
        } else {
            const bool sampled_now = !have_meminfo || frame_no % 30 == 0;
            if (sampled_now)
                have_meminfo = linux_pressure::read_meminfo(&cached_avail, &cached_swap, nullptr, nullptr, &cached_has_swap);
            if (have_meminfo) {
                const bool was_active = hold.active;
                const uint64_t over = linux_pressure::shortfall(cached_avail, cached_swap, avail_res, commit_res, cached_has_swap);
                if (sampled_now) {
                    linux_shortfall_bytes.store(over, std::memory_order_relaxed);
                    linux_shortfall_seq.fetch_add(1, std::memory_order_release);
                    held_cached = hold.step(total_bytes, cached_avail, cached_swap, avail_res, commit_res,
                                            linux_pressure::kClearMargin, linux_pressure::kBudgetFloor, cached_has_swap);
                }
                const uint64_t held = held_cached;
                linux_pressed = hold.active;
                if (hold.active && !was_active) linux_entered_pressure = true;
                if (hold.active) {
                    const bool igpu = dev.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
                    if (igpu) {
                        budget = std::min(budget, held);
                        rule_budget = std::min(rule_budget, held);
                        pool_pressure = 2;   // (the hold on an iGPU: the pool given back, as before)
                        compact.pressed = true;
                        if (compact.next_check > frame_no + vram_compact::rest(true))
                            compact.next_check = frame_no + vram_compact::rest(true);
                    }
                    static uint64_t said_at;
                    if (!said_at || frame_no - said_at >= 600) {
                        said_at = frame_no;
                        if (igpu)
                            logf("vk: memory pressure on Linux: %llu MB available, %llu MB swap free (reserves %llu / %llu MB); the "
                                 "textures' budget %s %llu MB of their %llu MB (RX_VK_AVAIL_RESERVE_MB, RX_VK_COMMIT_RESERVE_MB)",
                                 (unsigned long long)(cached_avail >> 20), (unsigned long long)(cached_swap >> 20),
                                 (unsigned long long)(avail_res >> 20), (unsigned long long)(commit_res >> 20),
                                 budget < total_bytes ? "down to" : "held at",
                                 (unsigned long long)(budget >> 20), (unsigned long long)(total_bytes >> 20));
                        else
                            logf("vk: memory pressure on Linux: %llu MB available, %llu MB swap free (reserves %llu / %llu MB); the "
                                 "textures' budget is not cut on a discrete GPU (%llu MB, %llu MB in use) (RX_VK_AVAIL_RESERVE_MB, "
                                 "RX_VK_COMMIT_RESERVE_MB)",
                                 (unsigned long long)(cached_avail >> 20), (unsigned long long)(cached_swap >> 20),
                                 (unsigned long long)(avail_res >> 20), (unsigned long long)(commit_res >> 20),
                                 (unsigned long long)(budget >> 20), (unsigned long long)(total_bytes >> 20));
                    }
                }
            }
        }
    }
    // (longshot) the 90% rule and the driver's limit let go of their excess, not of an eighth of the cache: vram_compact.h.
    // RX_VK_EVICT_EXCESS=0: to 7/8 of their budget, as before
    static const bool excess_only = !getenv("RX_VK_EVICT_EXCESS") || atoi(getenv("RX_VK_EVICT_EXCESS")) != 0;
    const uint64_t rule_to = excess_only ? vram_compact::rule_target(total_bytes, size_budget, rule_budget)
                                         : vram_compact::rule_target(total_bytes, rule_budget);
    // (longshot, RX_VK_COMPACT: the driver's limit asks for more than the reserve does: a pass over the budget, to 7/8 of it, as
    // before. Rare once the reserve is set: its line is 17 points under the limit's and counts the textures' free space out, so
    // this takes more than that share of the allowance free in their pool. Otherwise the pass is the hold's, and what the
    // limit and the 90% rule ask for goes by rule_to)
    if (budget < evict_to) evict_to = hold_to = 0;
    if (frame_no % 600 == 0) {
        vma_log_heaps();
        vma_log_image_blocks();
        {
            std::lock_guard lk(pool_mu);
            logf("vk: render target images: %llu reused from the pool, %llu made new, %llu destroyed from it; it holds %llu "
                 "(%llu MB)%s", (unsigned long long)st_pool_reused, (unsigned long long)st_pool_made,
                 (unsigned long long)st_pool_destroyed, (unsigned long long)pool_n, (unsigned long long)(pool_bytes >> 20),
                 pool_cap() ? (pool_pressure >= 2 ? ", VRAM critical: given back" : pool_pressure == 1 ? ", VRAM short: halved" : "") : " (RX_VK_TARGET_POOL_MB=0)");
        }
        logf("vk: VRAM: %llu MB used of %llu MB allowed (%llu MB of it free in the blocks); textures %llu MB (budget %llu "
             "MB), %zu textures%s", (unsigned long long)(used >> 20), (unsigned long long)(allowed >> 20),
             (unsigned long long)(block_free >> 20), (unsigned long long)(total_bytes >> 20),
             (unsigned long long)(budget >> 20), textures.size(),
             known && used > count_line && room_in_blocks ? " (at the driver's limit, room in the blocks: not squeezed)" : "");
        // (what takes it: decoded ASTC, the GPU's images, the rest; the largest)
        uint64_t astc_b = 0, rt_b = 0, other_b = 0, recent_b = 0, baked_b = 0;
        size_t baked_n = 0;
        std::vector<const Texture*> big, baked;
        size_t bucket_n[4]{}, bucket_rel[4]{};
        uint64_t bucket_b[4]{};
        for (auto& kv : textures) {
            const Texture* t = kv.second.get();
            (t->astc ? astc_b : t->gpu_written ? rt_b : other_b) += t->bytes;
            if (frame_no - t->last_frame < 8) recent_b += t->bytes;
            if (t->gpu_written && t->first_written && t->first_written == t->last_written && t->bytes <= (4ull << 20)) {
                if (!t->released) baked_n++, baked_b += t->bytes;
                const int k = t->bytes <= (64u << 10) ? 0 : t->bytes <= (256u << 10) ? 1 : t->bytes <= (1u << 20) ? 2 : 3;
                bucket_n[k]++, bucket_b[k] += t->bytes, bucket_rel[k] += t->released;
                baked.push_back(t);
            }
            big.push_back(t);
        }
        if (env_on("RX_VK_LOG_BAKED")) {   // (what the textures drawn in one frame are: by size, finalized or not)
            logf("vk: drawn in one frame: <=64 KB %zu (%llu KB, %zu finalized), <=256 KB %zu (%llu KB, %zu), <=1 MB %zu "
                 "(%llu KB, %zu), <=4 MB %zu (%llu KB, %zu)", bucket_n[0], (unsigned long long)(bucket_b[0] >> 10),
                 bucket_rel[0], bucket_n[1], (unsigned long long)(bucket_b[1] >> 10), bucket_rel[1], bucket_n[2],
                 (unsigned long long)(bucket_b[2] >> 10), bucket_rel[2], bucket_n[3], (unsigned long long)(bucket_b[3] >> 10),
                 bucket_rel[3]);
            std::sort(baked.begin(), baked.end(), [](const Texture* a, const Texture* b) { return a->bytes > b->bytes; });
            for (size_t i = 0; i < baked.size() && i < 10; i++) {
                const Texture* t = baked[i];
                logf("vk:   one frame: #%u %#llx %ux%ux%u x%u levels %u NVN %#x %llu KB, written at %llu, made at %llu, last "
                     "used %llu%s%s", t->id, (unsigned long long)t->gpu, t->width, t->height, t->depth, t->layers, t->levels,
                     t->nvn_format, (unsigned long long)(t->bytes >> 10), (unsigned long long)t->first_written,
                     (unsigned long long)t->first_seen, (unsigned long long)t->last_frame, t->released ? " finalized" : "",
                     t->first_render_frame ? " rendered" : " copied or stored");
            }
        }
        std::sort(big.begin(), big.end(), [](const Texture* a, const Texture* b) { return a->bytes > b->bytes; });
        logf("vk: textures: decoded ASTC %llu MB, rendered %llu MB (%zu drawn in one frame, kept: %llu KB), other %llu MB; "
             "used in the last 8 presents %llu MB", (unsigned long long)(astc_b >> 20), (unsigned long long)(rt_b >> 20),
             baked_n, (unsigned long long)(baked_b >> 10), (unsigned long long)(other_b >> 20),
             (unsigned long long)(recent_b >> 20));
        if (reuse_on())
            logf("vk: decoded ASTC used again: %lld textures (%lld MB) copied from ones the game finalized, not decoded; %lld of "
                 "those retired, %zu listed; %lld MB of blocks hashed in %lld ms; %lld MB of it not read again (%lld textures, "
                 "RX_VK_HASH_MEMO), %lld hashed", (long long)st_reused.load(),
                 (long long)(st_reused_bytes.load() >> 20), (long long)st_reuse_retired.load(), freed.size(),
                 (long long)(st_reuse_hash_bytes.load() >> 20), (long long)(st_reuse_hash_ns.load() / 1000000),
                 (long long)(hash_memo_hit_bytes.load() >> 20), (long long)hash_memo_hits.load(), (long long)hash_memo_misses.load());
        for (size_t i = 0; i < big.size() && i < 8; i++)
            logf("vk:   %llu MB: %#llx %ux%ux%u x%u levels %u NVN %#x%s%s, last used %llu presents ago",
                 (unsigned long long)(big[i]->bytes >> 20), (unsigned long long)big[i]->gpu, big[i]->width, big[i]->height,
                 big[i]->depth, big[i]->layers, big[i]->levels, big[i]->nvn_format, big[i]->astc ? " ASTC" : "",
                 big[i]->gpu_written ? " rendered" : "", (unsigned long long)(frame_no - big[i]->last_frame));
    }
    if (verify_dim().first && frame_no % 300 == 0) {
        int checked = 0, changed = 0, missed = 0;
        for (auto& kv : textures) {
            Texture* t = kv.second.get();
            if (t->width != verify_dim().first || t->height != verify_dim().second || !t->verify_hash || t->gpu_written) continue;
            checked++;
            const uint64_t h = guest_hash(*t);
            if (h == t->verify_hash) continue;
            changed++;
            static thread_local Ranges d;
            if (!texture_dirty(*t, t->upload_gen, d)) {
                missed++;
                static int logged;
                if (logged++ < 40) {
                    logf("vk: MISSED WRITE: texture #%u %#llx %ux%u NVN %#x: its memory changed since its upload, the write "
                         "tracking saw nothing", t->id, (unsigned long long)t->gpu, t->width, t->height, t->nvn_format);
                    verify_report(*t);
                }
            }
        }
        logf("vk: verify %ux%u: %d textures, %d changed since uploaded, %d of them unnoticed", verify_dim().first,
             verify_dim().second, checked, changed, missed);
    }
    static const bool no_evict = env_on("RX_VK_NO_EVICT");   // (an experiment: nothing evicted)
    // (longshot) under the budget, every 600 presents: the render targets drawn over since (below), unused for 120
    const bool sweep = total_bytes <= budget;
    // (longshot-amd) and every 60 presents for the render targets drawn over by one at another start (below): OoT makes a frame's
    // transient targets (768 x 432 RGBA16F, 1536 x 864) in a scratch heap whose offsets shift with what came before them in the
    // frame, so turning the camera made new ones each frame ~1.2 MB from the last, each a new image. Left for the 600-present
    // sweep or the budget, ~200 dead ones (1.2 GB) filled an 8 GB card's VRAM in Hyrule Field, the driver paged it out and the
    // GPU's frame went from 15 to 35 ms. RX_VK_DEAD_TARGETS=0: as before
    static const bool dead_targets = dead_targets_on();
    // (longshot) every present (RX_VK_DEAD_EVERY; 10 before, 60 before that): the target pool gets the dead ones as the game makes
    // new ones. Every 10 presents a burst of ten frames' dead targets came back at once, went over the pool's bound and were
    // destroyed, and the next frames made new ones (target_pool.h). The choice is cheap: 1930 textures ordered in 0.3 ms, 251
    // chosen in 0.2 (RTX 5070, Ryzen 7 9800X3D). This pass itself runs at every tenth present only (dead_targets.h): on the
    // presents between, dead_targets_sweep above lets them go
    static const uint64_t dead_every = dead_every_presents();
#ifdef __PROSPERO__
    // (2026-11-28, ZP1) A map change lets go of the map left behind. A texture went only over the budget, once unused for
    // 60-300 presents that drew the scene (the load's black ones do not count), and 64 a pass: the last map's textures stayed
    // well into the next one, free memory fell under the reserve there (lsfg7.log: the Market at 350-560 MB free) and 4,200
    // of the new map's ASTC textures were made at 128 texels. Now: once a load is over (texture_frame's dark run, above: the
    // map's name is not read on the console), the new map draws for RX_VK_ZONE_PURGE_AFTER presents (60), touching what it uses; then every texture not
    // used since it began goes, whatever the budget, RX_VK_ZONE_PURGE_N (256) a pass for the next ~10 s. Only ones made from
    // the game's memory (uploaded): nothing the GPU drew, which would need writing back. Made again from the game's memory if
    // it is ever drawn again. RX_VK_ZONE_PURGE=0: off
    static const bool zp_on = !getenv("RX_VK_ZONE_PURGE") || atoi(getenv("RX_VK_ZONE_PURGE")) != 0;
    static const uint64_t zp_after =
        getenv("RX_VK_ZONE_PURGE_AFTER") ? (uint64_t)std::max(10, atoi(getenv("RX_VK_ZONE_PURGE_AFTER"))) : 60;
    static const size_t zp_n = getenv("RX_VK_ZONE_PURGE_N") ? (size_t)std::max(16, atoi(getenv("RX_VK_ZONE_PURGE_N"))) : 256;
    // (ZP2, the same day) And the whole map left behind at once, when the load's dark run ends: the new map's first frames,
    // still black or fading in. Every texture made from
    // the game's memory and unused for RX_VK_ZONE_FULL_AGE presents (10) goes then, with no cap: the load's own and the new
    // map's first frames' were all used since, and the last map's not for the whole load. The cost of it (the frees, and any
    // of them the new map draws later made again) falls where the screen hides it. RX_VK_ZONE_FULL=0: ZP1's pass alone
    static const bool zp_full_on = !getenv("RX_VK_ZONE_FULL") || atoi(getenv("RX_VK_ZONE_FULL")) != 0;
    static const uint64_t zp_full_age =
        getenv("RX_VK_ZONE_FULL_AGE") ? (uint64_t)std::max(3, atoi(getenv("RX_VK_ZONE_FULL_AGE"))) : 10;
    // (ZP3, lsfg8.log: 340-650 MB let go at each load, the restore at 24 % of the 128-texel ones against 6 %; but a texture or two
    // the new map shares with the last one and draws a moment later was let go, made again and flashed in. Now the full pass waits
    // RX_VK_ZONE_FULL_DELAY presents (30: a second) after the load and lets go of what was not used since it ended)
    static const uint64_t zp_full_delay =
        getenv("RX_VK_ZONE_FULL_DELAY") ? (uint64_t)std::max(0, atoi(getenv("RX_VK_ZONE_FULL_DELAY"))) : 30;
    static uint64_t zp_full_at = 0;
    bool zp_full_now = false;
    static uint64_t zp_start = 0, zp_from = 0, zp_until = 0, zp_n_done = 0, zp_b_done = 0, zp_room_before = 0;
    bool zp_now = false;
    static uint64_t zp_seen = 0;
    if (zp_on && zone_event_at && zone_event_at != zp_seen) {   // (a load just ended: both passes from here)
        zp_seen = zone_event_at;
        if (zp_full_on) zp_full_at = zone_event_at + zp_full_delay;
        zp_start = zone_event_at, zp_from = zone_event_at + zp_after, zp_until = zp_from + 300;
        zp_n_done = zp_b_done = 0;
    }
    if (zp_on) {
        if (zp_full_at && frame_no >= zp_full_at) zp_full_now = true, zp_full_at = 0;
        zp_now = zp_start && frame_no >= zp_from && frame_no < zp_until;
        if (zp_now && frame_no - zp_from < 10) zp_room_before = hos_ps5_direct_room();
        if (zp_start && frame_no >= zp_until) {
            if (zp_n_done)
                logf("vk: after a load: %llu more textures from before it let go (%llu MB); free memory %llu MB before, %llu "
                     "now (ZP1)", (unsigned long long)zp_n_done, (unsigned long long)(zp_b_done >> 20),
                     (unsigned long long)(zp_room_before >> 20), (unsigned long long)(hos_ps5_direct_room() >> 20));
            zp_start = 0;
        }
    }
    // (2026-11-29, BE1) the band (ps5_evict_band): while free memory is under reserve + band, every pass (BE1b) lets go of
    // RX_VK_EVICT_BAND_N (12) uploaded textures unused for RX_VK_EVICT_BAND_AGE presents (90: three seconds), oldest first,
    // 48 MB a pass at most: spread, so no pass is a hitch (yuzu's lesson: collecting at the edge stutters)
    static const uint64_t be_age = getenv("RX_VK_EVICT_BAND_AGE") ? (uint64_t)std::max(15, atoi(getenv("RX_VK_EVICT_BAND_AGE"))) : 90;
    static const size_t be_n = getenv("RX_VK_EVICT_BAND_N") ? (size_t)std::clamp(atoi(getenv("RX_VK_EVICT_BAND_N")), 1, 256) : 12;
    static uint64_t be_n_done = 0, be_b_done = 0, be_passes = 0;
    const uint64_t be_room = hos_ps5_direct_room();
    // (BE1b, lsfg12.log: no BE1 pass logged in 9,240 presents, though free memory sat at 850-1020 MB for minutes. This pass runs
    // at every tenth present only (dead_targets::pass_due, above), so "every third" was every thirtieth; now every pass, and
    // when it is due and finds nothing a line says why: what the old textures were (BE1b))
    const bool be_now = ps5_evict_band() && be_room < ps5_tex_reserve() + ps5_evict_band() && !hos_ps5_mem_emergency();
    {
        static uint64_t be_armed;
        if (be_now && be_armed++ == 0)
            logf("vk: free memory %llu MB, under the reserve and the band (%llu): background eviction armed (BE1b)",
                 (unsigned long long)(be_room >> 20), (unsigned long long)((ps5_tex_reserve() + ps5_evict_band()) >> 20));
    }
    // (2026-11-29, ZP4, after Rekarina 2.0's "room for the next map": a map adds 1.3-1.45 GiB, and the left one's textures went only
    // after the load (ZP2/ZP3): lsfg12.log arrived at 568 MB free and fell to 419, where new textures are made small. Now, during
    // the load's dark run, while free memory is under RX_VK_ZONE_LOAD_ROOM_MB (1536), uploaded textures last used at least
    // RX_VK_ZONE_LOAD_KEEP presents (90) before the load began go, RX_VK_ZONE_LOAD_N (512) a pass: behind the loading screen. The
    // ones used just before it stay (what the next map may share: ZP3's flashes). RX_VK_ZONE_LOAD=0: off)
    static const bool zp4_on = !getenv("RX_VK_ZONE_LOAD") || atoi(getenv("RX_VK_ZONE_LOAD")) != 0;
    static const uint64_t zp4_room =
        (uint64_t)(getenv("RX_VK_ZONE_LOAD_ROOM_MB") ? std::max(0, atoi(getenv("RX_VK_ZONE_LOAD_ROOM_MB"))) : 3072) << 20;
    static const uint64_t zp4_keep = getenv("RX_VK_ZONE_LOAD_KEEP") ? (uint64_t)std::max(0, atoi(getenv("RX_VK_ZONE_LOAD_KEEP"))) : 30;
    static const size_t zp4_n = getenv("RX_VK_ZONE_LOAD_N") ? (size_t)std::clamp(atoi(getenv("RX_VK_ZONE_LOAD_N")), 16, 4096) : 512;
    const bool zp4_now = zp4_on && zone_dark_now && be_room < zp4_room && !hos_ps5_mem_emergency();
#else
    const bool zp_now = false, zp_full_now = false, be_now = false, zp4_now = false;
#endif
    if (no_evict || (sweep && !zp_now && !zp_full_now && !be_now && !zp4_now && frame_no % (dead_targets ? dead_every : 600))) return;
    std::vector<std::pair<uint64_t, Texture*>> order;
    order.reserve(textures.size());
    for (auto& kv : textures) order.push_back({kv.second->last_frame, kv.second.get()});
    // (longshot #2810) SIEVE eviction order: unvisited (one-hit) textures ahead of revisited ones, breaking ties by oldest
    // last_frame, so hot world/terrain/character textures survive transient streaming bursts. RX_VK_EVICT_SIEVE=0: pure LRU
    static const bool use_sieve = [] { const char* e = getenv("RX_VK_EVICT_SIEVE"); return !(e && env_value_off(e)); }();
    if (use_sieve)
        std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) {
            return sieve_evict::evict_before(a.second->sieve_visited.load(std::memory_order_relaxed), a.first,
                                             b.second->sieve_visited.load(std::memory_order_relaxed), b.first);
        });
    else
        std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    // (the rendered textures by where their storage starts, for drawn_over_shifted)
    std::vector<const Texture*> by_start;
    if (dead_targets) {
        for (auto& [last, tex] : order)
            if (tex->gpu_written && tex->first_render_frame && tex->guest_size) by_start.push_back(tex);
        std::sort(by_start.begin(), by_start.end(), [](const Texture* a, const Texture* b) { return a->gpu < b->gpu; });
    }
    uint64_t longest = 0;
    for (const Texture* t : by_start) longest = std::max(longest, t->guest_size);
    std::unordered_set<Texture*> gone;
    // (over the budget, what goes has gone unused for RX_VK_EVICT_MIN_UNUSED frames, 60 by default; it was 8. On an
    // 8 GB laptop card the VRAM sits at the driver's limit, the budget shrinks and this runs every 10 frames: with 8,
    // ~300 textures in a few minutes of Kokiri Forest were evicted and made again, all of them within 60 frames (200
    // within 10), uploaded and decoded again each time; and a 260 x 260 one the GPU renders and the game samples every
    // 40 frames came back empty each time (22 times; the lit ground black for a frame, a tiled pattern over the ground).
    // With 60: 2. The textures that are really done with still go, 52 frames later)
    static const uint64_t min_unused =
        getenv("RX_VK_EVICT_MIN_UNUSED") ? (uint64_t)std::max(1, atoi(getenv("RX_VK_EVICT_MIN_UNUSED"))) : 60;
    // (longshot) a render target another image has since been drawn over (same storage, another size or format:
    // OoT's dynamic resolution makes a new set at each size in the same pool memory) holds nothing any more: it
    // goes like any other. Kept, they were 3.6 GB of 4.5 GB rendered, VRAM near the driver's limit, and the
    // driver's paging made submissions of seconds (5-9 fps for a minute)
    const auto drawn_over = [&](const Texture* tex) {
        if (!tex->gpu_written && !stale_alias_on()) return false;
        auto [a, e] = by_gpu.equal_range(tex->gpu);
        for (auto o = a; o != e; ++o)   // (one never drawn: by a target over all of its storage, RX_VK_STALE_ALIAS above)
            if (o->second != tex && o->second->last_written > tex->last_frame &&
                (tex->gpu_written || (o->second->gpu_written && o->second->guest_size >= tex->guest_size)))
                return true;
        return false;
    };
    // (longshot-amd) a render target of one level and layer whose storage another render target drew over from another start
    // after its last use (target_overlap.h): the transient targets above. Its texels are gone from that memory on the console too
    const auto drawn_over_shifted = [&](const Texture* tex) {
        if (!dead_targets || !tex->gpu_written || !tex->first_render_frame || !tex->guest_size || tex->levels != 1 ||
            (tex->layers != 1 && !target_layers_over_on()) || tex->depth > 1)
            return false;
        const uint64_t lo = tex->gpu, hi = tex->gpu + tex->guest_size;
        auto it = std::lower_bound(by_start.begin(), by_start.end(), lo > longest ? lo - longest : 0,
                                   [](const Texture* t, uint64_t g) { return t->gpu < g; });
        // (longshot #943: their parts are added up: several may each cover less than an eighth of it and together more)
        target_overlap::ShiftedOver over{lo, hi, tex->last_frame};
        for (; it != by_start.end() && (*it)->gpu < hi; ++it) {
            if (*it == tex) continue;
            over.add((*it)->gpu, (*it)->gpu + (*it)->guest_size, (*it)->last_written);
            if (over.gone(tex->layers > 1)) return true;
        }
        return false;
    };
    // (the transient targets: a frame's own, not sampled again, their storage drawn over by another since. 16 frames left
    // ~500 MB of them in Hyrule Castle Town's market at 20 fps (59 768 x 432 RGBA16F, 135 384 x 384, 41 1536 x 864 at a
    // time), VRAM at the driver's limit; the GPU's own use is checked below (last_value). RX_VK_DEAD_MIN_UNUSED=<frames>, 1 (3
    // before: with the GPU's own wait on top, a dead target came back to the pool four or five frames late, and the game had made
    // a new one of its shape every frame meanwhile; 80 % of the images made new had last frame's one of their shape alive and unused)
    static const uint64_t dead_min_unused = dead_min_unused_presents();
    // (longshot) a small texture the GPU drew in one frame that the game has finalized, with nothing drawn over its storage
    // since: the game may make a texture over that storage again and sample it without drawing it. OoT's terrain does that with its
    // tiles' 260 x 260 RG8 normal maps: drawn when a chunk comes in, finalized when it goes out of range, made again and sampled as
    // they are when it comes back. On the console the texels are still in that memory; here they were only in the image, and one
    // evicted came back empty (made again over storage the GPU rendered, not uploaded): streaks over the ground in square patches
    // after a while of play (issues 107 and 386). Kept, up to RX_VK_KEEP_FINALIZED_MB (512 by default; 0:
    // evicted as before), the least recently used beyond that going as before. (Not written back into the memory instead: the game
    // may have put other things there since, and a write-back over scene data once crashed it)
    static const uint64_t keep_finalized_max =
        (uint64_t)(getenv("RX_VK_KEEP_FINALIZED_MB") ? std::max(0, atoi(getenv("RX_VK_KEEP_FINALIZED_MB"))) : 512) << 20;
#ifdef __PROSPERO__
    // (PS5, the memory guard's emergency: under 512 MiB free or memory ran out) every texture unused for 4 frames goes, the
    // finalized ones kept for being made again too: a streak over the ground for a moment is better than the title's end
    const bool ps5_emergency = hos_ps5_mem_emergency() != 0;
#else
    const bool ps5_emergency = false;
#endif
    const auto keep_finalized = [&](const Texture* tex) {
        if (!keep_finalized_max || ps5_emergency || !tex->gpu_written || !tex->released || !tex->first_written ||
            tex->first_written != tex->last_written || tex->bytes > (4ull << 20) || finalized_obsolete(*tex))
            return false;
        const uint64_t end = tex->gpu + std::max<uint64_t>(tex->guest_size, 1);
        const int mode = tex_btree_fast_cur_mode();
        sync_gpu_owned_mode(mode);
        bool owned_exact = false;
        if (mode == 0) {
            const auto g = gpu_owned.find(tex->gpu);   // (its storage's range still the one the GPU drew it in)
            owned_exact = (g != gpu_owned.end() && g->second.first == end);
        } else if (mode == 1) {
            owned_exact = gpu_owned_btree.has_exact(tex->gpu, end);
        } else {
            const auto g = gpu_owned.find(tex->gpu);
            const bool leg = (g != gpu_owned.end() && g->second.first == end);
            const bool fst = gpu_owned_btree.has_exact(tex->gpu, end);
            chk_checks.fetch_add(1, std::memory_order_relaxed);
            if (fst) chk_hits.fetch_add(1, std::memory_order_relaxed);
            if (fst != leg) {
                chk_mismatches.fetch_add(1, std::memory_order_relaxed);
                static int logged;
                if (logged++ < 20)
                    logf("vk: tex_btree_get_fast keep_finalized mismatch gpu=%#llx end=%#llx: fast=%d legacy=%d",
                         (unsigned long long)tex->gpu, (unsigned long long)end, (int)fst, (int)leg);
            }
            owned_exact = leg;
        }
        if (!owned_exact) return false;
        return !drawn_over(tex) && !drawn_over_shifted(tex);
    };
    uint64_t finalized_kept = 0;
    size_t finalized_kept_n = 0;
    if (keep_finalized_max)
        for (auto& [last, tex] : order)
            if (keep_finalized(tex)) finalized_kept += tex->bytes, finalized_kept_n++;
    if (finalized_kept && frame_no % 600 == 0) {
        std::map<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>, std::pair<size_t, uint64_t>> kinds;   // (w, h, layers, NVN format)
        for (auto& [last, tex] : order)
            if (keep_finalized(tex)) {
                auto& k = kinds[{tex->width, tex->height, tex->layers, tex->nvn_format}];
                k.first++, k.second += tex->bytes;
            }
        char line[512];
        int n = 0;
        for (const auto& [k, v] : kinds)
            if (n < 440)
                n += snprintf(line + n, sizeof line - n, " %ux%ux%u NVN %#x: %zu (%llu KB);", std::get<0>(k), std::get<1>(k),
                              std::get<2>(k), std::get<3>(k), v.first, (unsigned long long)(v.second >> 10));
        logf("vk: finalized textures the GPU drew once, kept for being made again: %zu (%llu KB):%s", finalized_kept_n,
             (unsigned long long)(finalized_kept >> 10), n ? line : "");
    }
    // (2026-11-23, K1: the 180-degree turn's hitch) over the budget a texture unused for 60 presents (2 s at 30 fps) went: the
    // budget is 1280 MB and the textures the last 8 presents drew were 1000-1500 MB in the field, Kokiri and the town, so what
    // was behind the camera went and turning back made it again (21726 budget retirements in a 20-minute run, newlogs1.log;
    // the frames after: "texture lookups" 20-130 ms, then a slot wait of 20-200 ms for the GPU's decodes). On the PS5, while
    // the console has more than RX_VK_EVICT_KEEP_ROOM_MB free (default: the textures' reserve + 512 MB = 1536), one has to go
    // unused for RX_VK_EVICT_KEEP_PRESENTS (300, ~10 s) first. The guard: the room is looked at on every pass, so under that
    // line it is 60 again at once, the reserve's own shedding (budget 0) and the emergency (4 presents) as before; the
    // memory short line (1024) sits 512 MB under it. RX_VK_EVICT_KEEP=0: 60 always, as before
    uint64_t keep_unused = min_unused;
    // (2026-11-26, TH1: the 180-degree turn's hitch, NEXT-CHANGES-2026-11-25 §6a) K1's step from 300 presents to 60 at the room line
    // made each dip under it retire a turn's worth at once (528, 546, 1003 textures in 18.log), and turning back made them all again
    // in one frame. RX_VK_EVICT_SLIDE=1: the age slides with free memory instead, 300 presents at the keep room (1536 MB) and more,
    // 60 at the reserve (1024) and less, linear between; and a budget pass lets go of at most RX_VK_EVICT_CAP_N live textures
    // (64) or RX_VK_EVICT_CAP_MB (64) of them, oldest first. Not capped: the render targets drawn over (they hold nothing and
    // are not made again), the reserve's shedding (budget 0), the emergency, a sweep, the compaction's hold. Off: K1 as before
    bool th1_cap = false;
    uint64_t th1_cap_n = 0, th1_cap_b = 0;
#ifdef __PROSPERO__
    // (on by default since 2026-11-26: 38.log, frames over 40 ms halved. RX_VK_EVICT_SLIDE=0: K1's step as before)
    static const bool th1_on = !getenv("RX_VK_EVICT_SLIDE") || atoi(getenv("RX_VK_EVICT_SLIDE")) != 0;
    static uint64_t th1_passes, th1_capped_passes, th1_held, th1_max_live, th1_age_sum;
    {
        static const bool keep_on = !getenv("RX_VK_EVICT_KEEP") || atoi(getenv("RX_VK_EVICT_KEEP")) != 0;
        static const uint64_t keep_presents =
            getenv("RX_VK_EVICT_KEEP_PRESENTS") ? (uint64_t)std::max(1, atoi(getenv("RX_VK_EVICT_KEEP_PRESENTS"))) : 300;
        static const uint64_t keep_room = getenv("RX_VK_EVICT_KEEP_ROOM_MB")
                                              ? (uint64_t)std::max(0, atoi(getenv("RX_VK_EVICT_KEEP_ROOM_MB"))) << 20
                                              : ps5_tex_reserve() + (512ull << 20);
        static uint64_t kept_passes, short_passes;
        if (th1_on && !ps5_emergency && !sweep) {   // (TH1: the slide; whatever RX_VK_EVICT_KEEP says, which the profiles set to 0)
            const uint64_t room = hos_ps5_direct_room();
            const uint64_t lo = ps5_tex_reserve(), hi = std::max<uint64_t>(keep_room, lo + (256ull << 20));
            const uint64_t top = std::max(min_unused, keep_presents);
            keep_unused = room >= hi ? top : room <= lo ? min_unused
                          : min_unused + (uint64_t)((double)(top - min_unused) * (double)(room - lo) / (double)(hi - lo));
            if (keep_unused > min_unused) kept_passes++;
            else short_passes++;
            th1_passes++, th1_age_sum += keep_unused;
            static uint64_t told_at;
            if (frame_no - told_at >= 600) {
                told_at = frame_no;
                logf("vk: over the budget, textures kept until unused for %llu presents now (%llu MB free; %llu at %llu MB and more, "
                     "%llu at %llu MB and less; mean %llu over %llu passes); at most %d textures or %d MB a pass: %llu passes capped, "
                     "%llu textures held back, most in one pass %llu (RX_VK_EVICT_SLIDE)",
                     (unsigned long long)keep_unused, (unsigned long long)(room >> 20), (unsigned long long)top,
                     (unsigned long long)(hi >> 20), (unsigned long long)min_unused, (unsigned long long)(lo >> 20),
                     (unsigned long long)(th1_age_sum / std::max<uint64_t>(1, th1_passes)), (unsigned long long)th1_passes,
                     getenv("RX_VK_EVICT_CAP_N") ? std::max(1, atoi(getenv("RX_VK_EVICT_CAP_N"))) : 64,
                     getenv("RX_VK_EVICT_CAP_MB") ? std::max(1, atoi(getenv("RX_VK_EVICT_CAP_MB"))) : 64,
                     (unsigned long long)th1_capped_passes, (unsigned long long)th1_held, (unsigned long long)th1_max_live);
            }
        } else if (keep_on && !ps5_emergency && !sweep) {
            const uint64_t room = hos_ps5_direct_room();
            const bool roomy = room > keep_room && room > ps5_tex_reserve() + (256ull << 20);   // (never under the reserve + 256)
            if (roomy) keep_unused = std::max(min_unused, keep_presents), kept_passes++;
            else short_passes++;
            static uint64_t told_at;
            if (frame_no - told_at >= 600) {
                told_at = frame_no;
                logf("vk: over the budget, textures kept until unused for %llu presents while over %llu MB free (%llu passes), %llu "
                     "presents under it (%llu passes); %llu MB free now (RX_VK_EVICT_KEEP=0: %llu always)",
                     (unsigned long long)keep_presents, (unsigned long long)(keep_room >> 20), (unsigned long long)kept_passes,
                     (unsigned long long)min_unused, (unsigned long long)short_passes, (unsigned long long)(room >> 20),
                     (unsigned long long)min_unused);
            }
        }
    }
#endif
    const uint64_t need_unused = ps5_emergency ? 4 : sweep ? std::max<uint64_t>(120, min_unused) : keep_unused;
#ifdef __PROSPERO__
    if (th1_on && !ps5_emergency && !sweep && budget != 0) {   // (TH1: the cap; budget 0 is the reserve's shedding)
        th1_cap = true;
        static const uint64_t cap_n = getenv("RX_VK_EVICT_CAP_N") ? (uint64_t)std::max(1, atoi(getenv("RX_VK_EVICT_CAP_N"))) : 64;
        static const uint64_t cap_b =
            (uint64_t)(getenv("RX_VK_EVICT_CAP_MB") ? std::max(1, atoi(getenv("RX_VK_EVICT_CAP_MB"))) : 64) << 20;
        th1_cap_n = cap_n, th1_cap_b = cap_b;
    }
#endif
    uint64_t th1_live_n = 0, th1_live_b = 0, th1_held_now = 0;   // (TH1: live ones chosen this pass, and held back by the cap)
    const uint64_t need_dead = dead_targets ? std::min(need_unused, dead_min_unused) : need_unused;
    static uint64_t n_dead, b_dead, dead_logged_at;
    // (longshot) the textures to go are chosen first and destroyed after; the write-backs among them go to the GPU in a few
    // batches (flush_textures), not one submission and one wait each: a sweep of 500 at a scene load stalled for seconds
    struct Evict { Texture* tex; bool flush, shifted, overwritten; };
    std::vector<Evict> evict;
    uint64_t pending_bytes = 0;   // (chosen below, their bytes not yet off total_bytes)
    // (longshot, RX_VK_COMPACT) a pass the compaction's hold asked for (evict_to) lets go of the dead render targets as a sweep
    // does, all of them, and of live textures only for the excess left after those, and only of ones long unused: vram_compact.h's
    // hold_met and hold_target. So it does not stop at the first texture past the excess: what the dead targets hold is counted first
    const bool by_hold = evict_to != 0 && !sweep;
    uint64_t hold_dead = 0, hold_live = 0;   // (what the dead targets hold; the live textures chosen so far)
    if (by_hold)
        for (auto& [last, tex] : order) {
            if (frame_no - last < need_dead) { if (use_sieve) continue; break; }
            if (tex->last_value > completed) continue;
            const bool shifted = drawn_over_shifted(tex);
            if ((ps5_emergency ? frame_no - last : play_age(last)) < need_unused && !shifted) continue;   // (item 1b)
            if (shifted || drawn_over(tex)) hold_dead += tex->bytes + tex->pad;
        }
    for (auto& [last, tex] : order) {
        // (total_bytes can have drifted below the textures' sum (destroy_later clamps it): the chosen ones' bytes past it mean the
        // budget is met, not a wrapped difference that never is)
        if (!sweep && !by_hold && (pending_bytes >= total_bytes || total_bytes - pending_bytes <= budget / 8 * 7))
            break;
        if (frame_no - last < need_dead) { if (use_sieve) continue; break; }
        const bool shifted = drawn_over_shifted(tex);
        // (younger: only a dead transient target goes. Item 1b: the age counts the presents that drew the scene, outside the emergency)
        const uint64_t age = ps5_emergency ? frame_no - last : play_age(last);
        if (age < need_unused && !shifted) continue;
        if (tex->last_value > completed) continue;
        // (nor what the GPU wrote and the game still has: the image is its only copy, and one made again over that
        // storage started empty or from stale memory: a sky or course texture drawn once, garbage from then on.
        // RX_VK_EVICT_RENDERED=1: as before)
        static const bool evict_rendered = env_on("RX_VK_EVICT_RENDERED");
        // (one unused for 3600 presents (a minute) goes: a course left behind; the game draws it again when it comes
        // back to that course. Without it a course change kept 1.4 GB arrays and VRAM ran over)
        // (600 presents near what the driver allows, at the budget's 97%: past it the driver pages VRAM to system memory.
        // AMD's driver reports the use at most at what it allows, so "over it" never held there: keep_rendered.h.
        // RX_VK_KEEP_RENDERED_OVER=1: only past what it allows, as before)
        static const bool keep_over_only = env_on("RX_VK_KEEP_RENDERED_OVER");
        const uint64_t keep_rendered = keep_rendered::presents(known, used, allowed, keep_over_only);
        const bool overwritten = shifted || drawn_over(tex);   // (above)
        // (longshot, RX_VK_COMPACT: the hold's pass, above. A live texture stays once the excess over its line is covered: the
        // reserve's line for one long unused, the hold's own for one unused ten seconds, and what the other rules ask (the 90%
        // rule, the budget's size, the driver's limit) for one unused as long as an eviction asks with the compaction off)
        // (longshot) a finalized texture whose storage the game has written over since goes, whatever the budget says: what its image
        // held is gone from that memory on the console too, and a draw that sampled it would take the memory's contents over its
        // texels (texture_touch). Within the budget the pass is a sweep that lets go of nothing the GPU did not draw over, and these
        // were never drawn over by a target: the game's own writes to the memory they stood in kept every one for good (issue 1443)
        const bool obsolete = !overwritten && finalized_obsolete(*tex);
        if (by_hold && !overwritten && !obsolete) {
            const uint64_t to = vram_compact::hold_target(age, need_unused, rule_to, hold_to, evict_to);
            if (to == UINT64_MAX || vram_compact::hold_met(total_bytes, hold_live, hold_dead, to)) continue;
        }
        if (!obsolete && finalized_kept && keep_finalized(tex)) {   // (above. Oldest first: beyond the cap the least recently used go)
            if (finalized_kept <= keep_finalized_max) continue;
            finalized_kept -= tex->bytes;
            static int logged;
            if (logged++ < 100)
                logf("vk: kept finalized textures over %llu MB: #%u %#llx %ux%u NVN %#x goes (unused for %llu frames)",
                     (unsigned long long)(keep_finalized_max >> 20), tex->id, (unsigned long long)tex->gpu, tex->width,
                     tex->height, tex->nvn_format, (unsigned long long)(frame_no - last));
        }
        if (!overwritten && tex->gpu_written && !tex->released && !evict_rendered && age < keep_rendered) continue;
        if (sweep && !overwritten && !obsolete) continue;
        // (longshot) nor a live texture the GPU drew whose texels cannot be written back into its memory (ASTC kept as BC3, sparse,
        // past the write-back's size, ...): its image is the only copy, and one made again over that storage is not uploaded (the
        // memory counts as the GPU's), so it showed whatever its new memory held: the rainbow/garbled textures that spread over play
        // time on 4-8 GB cards (issue 993)? Up to 256 MB of such textures each stay; bigger ones (a whole area left behind) go as
        // before. On by default since 2026-11-09 (8 GB RTX 3070s still showed rainbow textures once VRAM filled, Discord): the VRAM it
        // costs is bounded (256 MB a texture) and a wrong texture is worse than a fuller budget. RX_VK_EVICT_UNFLUSHABLE=1: evicted, as before
        static const bool evict_unflushable = getenv("RX_VK_EVICT_UNFLUSHABLE") && atoi(getenv("RX_VK_EVICT_UNFLUSHABLE")) != 0;
        if (!overwritten && tex->gpu_written && !tex->released && !evict_unflushable && tex->bytes < (256ull << 20) && !flushable(*tex)) {
            static std::atomic<int> kept_logged{0};
            if (kept_logged.fetch_add(1) < 40)
                logf("vk: texture #%u %#llx %ux%u x%u NVN %#x the GPU drew kept, not evicted: its texels cannot be written back",
                     tex->id, (unsigned long long)tex->gpu, tex->width, tex->height, tex->layers, tex->nvn_format);
            continue;
        }
        // (and a small one never: its texels exist nowhere else, and it is made once and kept by the game. The sky's
        // 256 x 256 lookup table, unused while a menu was up, went and came back from memory as garbage: the rainbow
        // sky. The big ones that may go are a course left behind)
        // (a render target, drawn in the frames it was used in, goes: the dynamic resolution makes a new set of ~20 at
        // each size, and the old ones are not used again)
        const bool drawn_once = tex->last_written + 8 < tex->last_frame;
        if (!overwritten && tex->gpu_written && !tex->released && !evict_rendered && tex->bytes < (64ull << 20) && drawn_once) continue;
        // (nor a small one the GPU wrote in one frame alone: a table the game bakes once and samples now and then. The
        // pause screen's colour grading, 8 x 8 x 8, its slices drawn at boot and sampled next when the game is paused,
        // went after a minute unused, and the one made again over storage only the GPU had written stayed empty: the
        // pause blur black. Not a finalized one: the transient targets the game makes and finalizes every frame are
        // each "written in one frame", and kept so they added up, ~20 MB a minute)
        const bool baked = tex->first_written && tex->first_written == tex->last_written && tex->bytes <= (4ull << 20);
        if (!overwritten && tex->gpu_written && !tex->released && !evict_rendered && baked) continue;
        // (a texture the GPU drew that still holds the game's content goes into the game's memory first: made again later, it is
        // uploaded from there with what the GPU drew. Evicted without it, it came back empty or stale: a terrain chunk dark, a
        // tiled pattern over the Deku Tree's planks and Hyrule Field's path, with a 16 GB card's textures at the 6 GB budget
        // (issue 386). RX_VK_EVICT_NO_FLUSH=1: not written back, as before)
        static const bool no_flush = env_on("RX_VK_EVICT_NO_FLUSH");
        if (th1_cap && !by_hold && !overwritten && !obsolete) {   // (TH1: a live one, past the pass's cap, waits for the next pass)
            if (th1_live_n >= th1_cap_n || th1_live_b >= th1_cap_b) {
                th1_held_now++;
                continue;
            }
            th1_live_n++, th1_live_b += tex->bytes + tex->pad;
        }
        evict.push_back({tex, !no_flush && !overwritten && tex->gpu_written && !tex->released && flushable(*tex), shifted,
                         overwritten || obsolete});   // (longshot #1462: an obsolete one's storage is the game's now, not written back)
        pending_bytes += tex->bytes + tex->pad;
        if (by_hold && !overwritten && !obsolete) hold_live += tex->bytes + tex->pad;
    }
#ifdef __PROSPERO__
    // (2026-12-07, PS5_COMPACT_PRESS) A large budget purge while pressed or behind a load's dark screen (e.g. 242.log L7821:
    // 1,478 textures retired under budget=0 before ZP2 ran) empties 16 MB texture blocks inside VMA; wake compaction once the
    // dead list drains (~15 presents) so those blocks return to PS5 direct memory instead of stalling the new area below reserve.
    if ((evict.size() >= 64 || pending_bytes >= (64ull << 20)) &&
        (zone_dark_now || hos_ps5_direct_room() < ps5_tex_reserve() + ps5_evict_band()))
        compact_wake_after_purge();
    if (zp_full_now) {   // (ZP2: every uploaded texture unused for zp_full_age presents, at once)
        std::unordered_set<Texture*> chosen;
        for (const Evict& e : evict) chosen.insert(e.tex);
        uint64_t n = 0, b = 0;
        for (auto& [last, tex] : order) {
            if (frame_no - last < zp_full_age || last >= zp_start) { if (use_sieve) continue; break; }   // (ZP3: used since the load ended: kept)
            if (tex->gpu_written || tex->released || tex->last_value > completed || chosen.count(tex)) continue;
            evict.push_back({tex, false, false, false});
            n++, b += tex->bytes + tex->pad;
        }
        logf("vk: a load ended (%llu dark presents): %llu textures from before it let go at once (%llu MB), %llu MB free before (ZP2)",
             (unsigned long long)zone_event_run, (unsigned long long)n, (unsigned long long)(b >> 20), (unsigned long long)(hos_ps5_direct_room() >> 20));
        if (n >= 16 || b >= (32ull << 20)) compact_wake_after_purge();
    }
    if (zp_now) {   // (ZP1: the last map's uploaded textures, unused since the new one began; oldest first)
        std::unordered_set<Texture*> chosen;
        for (const Evict& e : evict) chosen.insert(e.tex);
        size_t n = 0;
        for (auto& [last, tex] : order) {
            if (n >= zp_n) break;
            if (last >= zp_start) { if (use_sieve) continue; break; }
            if (tex->gpu_written || tex->released || tex->last_value > completed || chosen.count(tex)) continue;
            evict.push_back({tex, false, false, false});
            zp_n_done++, zp_b_done += tex->bytes + tex->pad;
            n++;
        }
    }
    if (be_now) {   // (BE1: the least used, a few a pass, while under the band)
        std::unordered_set<Texture*> chosen;
        for (const Evict& e : evict) chosen.insert(e.tex);
        size_t n = 0;
        uint64_t b = 0;
        for (auto& [last, tex] : order) {
            if (n >= be_n || b >= (48ull << 20)) break;
            if (frame_no - last < be_age) { if (use_sieve) continue; break; }
            if (tex->gpu_written || tex->released || tex->last_value > completed || chosen.count(tex)) continue;
            evict.push_back({tex, false, false, false});
            n++, b += tex->bytes + tex->pad;
        }
        be_n_done += n, be_b_done += b;
        static uint64_t be_empty;
        if (!n && (++be_empty <= 8 || be_empty % 200 == 0)) {   // (BE1b: why nothing went)
            uint64_t old_n = 0, gw = 0, rel = 0, busy = 0, taken = 0, free_n = 0, old_b = 0;
            for (auto& [last, tex] : order) {
                if (frame_no - last < be_age) { if (use_sieve) continue; break; }
                old_n++, old_b += tex->bytes + tex->pad;
                if (tex->gpu_written) gw++;
                else if (tex->released) rel++;
                else if (tex->last_value > completed) busy++;
                else if (chosen.count(tex)) taken++;
                else free_n++;
            }
            logf("vk: BE1 due, nothing let go (%llu times): free %llu MB; %zu textures, %llu unused for %llu presents (%llu MB): "
                 "%llu drawn by the GPU, %llu finalized, %llu in flight, %llu chosen already this pass, %llu left (BE1b)",
                 (unsigned long long)be_empty, (unsigned long long)(be_room >> 20), order.size(), (unsigned long long)old_n,
                 (unsigned long long)be_age, (unsigned long long)(old_b >> 20), (unsigned long long)gw, (unsigned long long)rel,
                 (unsigned long long)busy, (unsigned long long)taken, (unsigned long long)free_n);
        }
        if (n && (++be_passes == 1 || be_passes % 100 == 0))
            logf("vk: free memory %llu MB, under the reserve and the band (%llu): %llu textures unused for %llu presents let go in "
                 "the background so far (%llu MB, %llu passes; BE1)", (unsigned long long)(be_room >> 20),
                 (unsigned long long)((ps5_tex_reserve() + ps5_evict_band()) >> 20), (unsigned long long)be_n_done,
                 (unsigned long long)be_age, (unsigned long long)(be_b_done >> 20), (unsigned long long)be_passes);
    }
    {   // (ZP4: the left map's textures during the load, above)
        static uint64_t zp4_load = 0, zp4_n_done = 0, zp4_b_done = 0, zp4_room0 = 0;
        const uint64_t began = zone_dark_now ? frame_no - zone_dark_now : 0;
        if (zp4_load && (!zone_dark_now || began != zp4_load)) {   // (the load it worked in is over: its line)
            if (zp4_n_done) {
                logf("vk: during a load: %llu textures unused since %llu presents before it let go (%llu MB); free memory %llu MB "
                     "then, %llu now (ZP4)", (unsigned long long)zp4_n_done, (unsigned long long)zp4_keep,
                     (unsigned long long)(zp4_b_done >> 20), (unsigned long long)(zp4_room0 >> 20),
                     (unsigned long long)(hos_ps5_direct_room() >> 20));
                if (zp4_n_done >= 16 || zp4_b_done >= (32ull << 20)) compact_wake_after_purge();
            }
            zp4_load = 0, zp4_n_done = zp4_b_done = 0;
        }
        if (zp4_now) {
            if (!zp4_load) zp4_load = began, zp4_room0 = be_room;
            const uint64_t cutoff = began > zp4_keep ? began - zp4_keep : 0;
            std::unordered_set<Texture*> chosen;
            for (const Evict& e : evict) chosen.insert(e.tex);
            size_t n = 0;
            for (auto& [last, tex] : order) {
                if (n >= zp4_n) break;
                if (last >= cutoff) { if (use_sieve) continue; break; }
                if (tex->gpu_written || tex->released || tex->last_value > completed || chosen.count(tex)) continue;
                evict.push_back({tex, false, false, false});
                zp4_n_done++, zp4_b_done += tex->bytes + tex->pad;
                n++;
            }
            if (n >= 16) compact_wake_after_purge();
        }
    }
#endif
#ifdef __PROSPERO__
    if (th1_cap) {   // (TH1's counts, for its log line)
        th1_held += th1_held_now;
        if (th1_held_now) th1_capped_passes++;
        th1_max_live = std::max(th1_max_live, th1_live_n);
    }
    // (PS5) the textures made small while memory was short, made again at their own size while more than the reserve and a
    // quarter is free (ps5_tex_reserve): the most recently used first, two every ten presents. Not one the game has finalized
    // (its memory may hold something else by now), one the GPU wrote, or one recorded work may still read
    // (2026-11-26, RS1) RX_VK_RESTORE_ROOM_MB=<MB> (default the reserve and a quarter: 1280) and RX_VK_RESTORE_N=<n> (2): where and
    // how fast. Kokiri after a load dip (40.log: 591 MB free, 400 textures made at 128 texels, the rocks) stayed under 1280 for the
    // rest of the session, so none came back. A texture is made at its own size again only above the reserve (1024), so the line
    // must stay over it; 1152 with 4 at a time brings them back once the dip is over
    static const uint64_t restore_room = getenv("RX_VK_RESTORE_ROOM_MB")
        ? std::max<uint64_t>((uint64_t)std::max(0, atoi(getenv("RX_VK_RESTORE_ROOM_MB"))) << 20, ps5_tex_reserve() + (64ull << 20))
        : ps5_tex_reserve() / 4 * 5;
    static const int restore_n = getenv("RX_VK_RESTORE_N") ? std::clamp(atoi(getenv("RX_VK_RESTORE_N")), 1, 32) : 2;
    // (TP5, 58.log: with TP4 the ones on screen came back during the turn itself, at their own size and past the budget, on top of
    // the turn's new ones: slow submits 1.66 every 10 s against 0.43 in 56. RX_VK_TEX_FIRST_SMALL_CALM=<presents> (15): none made
    // again until that many presents went by with no texture made small, so a turn stays light and its textures sharpen as the
    // camera settles)
    // (2026-11-26, TP6: the restore redone from 54-61.log. 58/60/61 (TP4: on-screen ones let go, up to 96 MB a pass) hitched 1.5-2.2
    // times every 10 s against 0.43-0.51 in 54-56: a pass let go up to 96 MB that all came back the next frame, past the budget, and
    // the idle ones it let go came back, past the budget too, at the next turn towards them. And TP5's calm (no texture made small
    // for 15 presents) never came while walking, so the floor waited ~5 s. Now: only textures drawn in the last 2 presents (on
    // screen now: the floor, the walls in view), the largest first, up to RX_VK_TEX_FIRST_SMALL_BACK_MB a pass (the frame budget by
    // default; one at least), so a restore frame costs no more than a busy turn frame; nothing off screen (it stays small until it
    // is drawn again, then comes back here); and calm is no texture made small in the last RX_VK_TEX_FIRST_SMALL_CALM presents (3).
    // The made-again ones skip the budget (tp_remaking). The memory-short restore below leaves first_small ones to this)
    static const uint64_t tp_calm = getenv("RX_VK_TEX_FIRST_SMALL_CALM") ? (uint64_t)std::max(0, atoi(getenv("RX_VK_TEX_FIRST_SMALL_CALM"))) : 3;
    const bool tp_settled = texture_frame_no() >= tp_last_small.load(std::memory_order_relaxed) + tp_calm;
    // (2026-11-30, FT1) The calm never came while walking through a town: 15.log, 500 textures made at 256 texels first and 7-10
    // of them made again at their own size, so the floor and the walls under Link stayed at a quarter or less of their size
    // ("low-res floor textures even at full size"). RX_VK_TEX_FIRST_SMALL_PATIENCE=<presents> (opt-in; 30 suggested): a texture on
    // screen that was made small at least that many presents ago comes back at its own size even while new ones are still being
    // made small, at most RX_VK_TEX_FIRST_SMALL_BACK_MB a pass as before, and only with more than the reserve free (the memory
    // guard as before; at its own size an ASTC texture is kept as BC1/BC7, an eighth to a quarter of the decoded size the budget
    // counts)
    static const uint64_t tp_patience = getenv("RX_VK_TEX_FIRST_SMALL_PATIENCE") ? (uint64_t)std::max(0, atoi(getenv("RX_VK_TEX_FIRST_SMALL_PATIENCE"))) : 0;
    if (tp_patience) {
        static bool said;
        if (!said) said = true, logf("vk: textures made small first come back at their own size %llu presents later on screen, calm or not "
                                     "(FT1, RX_VK_TEX_FIRST_SMALL_PATIENCE)", (unsigned long long)tp_patience);
    }
    auto own_of = [](const Texture* tex) {   // (its own size, decoded)
        return (uint64_t)tex->width * tex->height * 4 * 4 / 3 << (2 * std::min<uint32_t>(tex->skip, 8));
    };
    uint64_t tp_restored_bytes = 0;
    if (tp_budget() && (tp_settled || tp_patience) && hos_ps5_direct_room() > ps5_tex_reserve()) {
        static const uint64_t back = getenv("RX_VK_TEX_FIRST_SMALL_BACK_MB")
                                         ? (uint64_t)std::max(1, atoi(getenv("RX_VK_TEX_FIRST_SMALL_BACK_MB"))) << 20
                                         : tp_budget();
        std::vector<Texture*> seen;
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            if (frame_no - it->first > 2) { if (use_sieve) continue; break; }
            Texture* tex = it->second;
            if (!tex->first_small || tex->gpu_written || tex->released) continue;
            if (!tp_settled && frame_no < tex->small_frame + tp_patience) continue;   // (FT1: not calm, and not small long enough)
            if (std::any_of(evict.begin(), evict.end(), [&](const Evict& e) { return e.tex == tex; })) continue;
            seen.push_back(tex);
        }
        std::sort(seen.begin(), seen.end(), [&](const Texture* x, const Texture* y) { return own_of(x) > own_of(y); });
        int n = 0;
        uint64_t bytes = 0;
        for (Texture* tex : seen) {
            const uint64_t own = own_of(tex);
            if (n && bytes + own > back) continue;
            {
                std::lock_guard lk(tp_mu);
                tp_remaking[tex->gpu] = tex->guest_size;
                if (tp_remaking.size() > 4096) tp_remaking.clear();   // (never made again: not kept for ever)
            }
            evict.push_back({tex, false, false, false});
            n++, bytes += own, tp_restored_n++;
            if (bytes >= back) break;
        }
        tp_restored_bytes = bytes;
    }
    // (2026-12-07, PS5_RESTORE_VISIBLE) Restore pressed textures on screen first (drawn in the last 2 presents), largest
    // original size first, paced by a shared decoded byte cap (8 MB in the band, 12 MB above it, subtracting TP6's bytes
    // this pass) and registered in tp_remaking so remakes don't bounce back into TP1's 128 px first_small cap (242.log:
    // fixed restore_n=4 off-screen walk only restored 128/6,400 textures). Also allow 32/128 px aux maps to upgrade once
    // to 512 px between restore_room and reserve+band (only skipping aux maps already >= 512 px to avoid AC1's loop).
    const uint64_t restore_now = hos_ps5_direct_room();
    if (restore_now > restore_room) {
        const uint64_t band_top = ps5_tex_reserve() + ps5_evict_band();
        auto can_restore = [&](const Texture* tex) {
            if (!tex->pressed || tex->first_small || tex->gpu_written || tex->released || tex->last_value > completed)
                return false;   // (TP6: first_small ones are TP's)
            // (AC1: aux maps cap at 512 below reserve+band; skip only ones already >= 512 so crushed 32/128 px aux maps still upgrade to 512)
            const bool color = tex->nvn_format >= 0x87 && tex->nvn_format <= 0x94;
            if (!color && restore_now < band_top && std::max(tex->width, tex->height) >= 512u) return false;
            if (std::any_of(evict.begin(), evict.end(), [&](const Evict& e) { return e.tex == tex; })) return false;
            return true;
        };
        auto mark_remaking = [&](const Texture* tex) {
            if (!tp_budget()) return;
            std::lock_guard lk(tp_mu);
            tp_remaking[tex->gpu] = tex->guest_size;
            if (tp_remaking.size() > 4096) tp_remaking.clear();
        };
        std::vector<Texture*> on_screen;
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            if (frame_no - it->first > 2) { if (use_sieve) continue; break; }
            if (can_restore(it->second)) on_screen.push_back(it->second);
        }
        std::sort(on_screen.begin(), on_screen.end(), [&](const Texture* x, const Texture* y) { return own_of(x) > own_of(y); });
        const uint64_t back_cap = restore_now >= band_top ? (12ull << 20) : (8ull << 20);
        const uint64_t avail_cap = back_cap > tp_restored_bytes ? back_cap - tp_restored_bytes : 0;
        const int max_vis = std::max(restore_n, restore_now >= band_top ? 24 : 16);
        int n = 0;
        uint64_t bytes = 0;
        if (avail_cap) {
            for (Texture* tex : on_screen) {
                if (n >= max_vis) break;
                const uint64_t own = own_of(tex);
                if (n && bytes + own > avail_cap) continue;
                mark_remaking(tex);
                evict.push_back({tex, false, false, false});
                n++, bytes += own, ps5_restored_n++;
                if (bytes >= avail_cap) break;
            }
        }
        if (!n) {
            for (auto it = order.rbegin(); it != order.rend() && n < restore_n; ++it) {
                Texture* tex = it->second;
                if (!can_restore(tex)) continue;
                mark_remaking(tex);
                evict.push_back({tex, false, false, false});
                n++, ps5_restored_n++;
            }
        }
    }
#endif
    // (longshot #2810) SIEVE second-chance decay: cold revisited textures that survived an eviction pass have visited cleared
    // so they become eligible on a subsequent pass if they stay unused.
    if (use_sieve && (!sweep || be_now) && !evict.empty()) {
        std::unordered_set<Texture*> chosen;
        chosen.reserve(evict.size());
        for (const Evict& e : evict) chosen.insert(e.tex);
        const uint64_t decay_age = (sweep && be_now) ?
#ifdef __PROSPERO__
            be_age
#else
            need_unused
#endif
            : need_unused;
        for (auto& [last, tex] : order)
            if (frame_no - last >= decay_age)
                sieve_evict::decay_survivor(tex->sieve_visited, chosen.count(tex) != 0);
    }
    {   // (longshot) nor one whose storage another image was drawn into after its own last drawing (evict_reason.h's
        // write_back_stale): its write-back puts old texels over memory that is the other image's now, and marks those pages
        // written. OoT draws its HUD's labels inside the storage of a 1920 x 1080 target it has stopped using; that target's
        // eviction, ~600 frames later at a 6 GB budget, made the finalized labels upload from memory that never held their
        // texels: the d-pad and item prompts as noise until the pause menu redrew them
        std::vector<const Texture*> ts;
        for (const Evict& e : evict)
            if (e.flush) ts.push_back(e.tex);
        if (!ts.empty()) {
            const std::vector<uint64_t> other = drawn_others(ts);
            size_t i = 0;
            for (Evict& e : evict)
                if (e.flush) e.flush = !evict_reason::write_back_stale(e.tex->last_written, other[i++]);
        }
    }
    evict_reason::Tally tally;                     // (why each one goes: the retired line below)
    std::unordered_set<const Texture*> flushed_ok;   // (the write-backs that worked)
    // (and those that wait: a read-back still on the GPU, its wait timed out. They stay, their texels in their images, for a
    // later pass once rb_fence signals; evicted now, they went with no copy and were made again empty)
    std::unordered_set<const Texture*> flush_later;
    {   // (the write-backs: batches of up to 64 textures or ~512 MB of staging memory, each one submission and one wait)
        std::vector<Flush> batch;
        uint64_t batch_bytes = 0;
        const auto run = [&] {
            if (batch.empty()) return;
            flush_textures(batch);
            for (const Flush& f : batch)
                if (f.busy) flush_later.insert(f.t);
                else if (f.ok) {
                    flushed_ok.insert(f.t);
                    static std::atomic<int64_t> flushed{0};
                    if (++flushed % 50 == 1) logf("vk: textures the GPU drew, written back into their memory before eviction: %lld so far", (long long)flushed.load());
                }
            batch.clear();
            batch_bytes = 0;
        };
        for (const Evict& e : evict) {
            if (!e.flush) continue;
            batch.push_back(Flush{e.tex, e.tex->gpu, e.tex->gpu + e.tex->guest_size});
            batch_bytes += e.tex->guest_size;   // (what its staging buffer holds: the texels as the storage lays them out)
            if (batch.size() >= 64 || batch_bytes >= (512ull << 20)) run();
        }
        run();
    }
    for (const Evict& e : evict) {   // (and each one's bookkeeping and its end, as before)
        Texture* tex = e.tex;
        if (flush_later.count(tex)) continue;
        if (e.shifted) n_dead++, b_dead += tex->bytes;
        {   // (longshot) why it goes, and whether its texels go with it (evict_reason.h). The flush above can fail: then they did
            const bool lost = evict_reason::texels_lost(tex->gpu_written, e.overwritten, e.flush && flushed_ok.count(tex));
            tally.add(evict_reason::classify(e.shifted, e.overwritten), lost, tex->bytes, tex->released);
            static int lost_logged;
            if (lost && lost_logged++ < 100)
                // (always over the budget: a sweep lets only drawn-over textures go, and those lose nothing)
                logf("vk: texture #%u %#llx %ux%ux%u x%u NVN %#x the GPU drew goes with no copy of its texels (%s, unused for %llu "
                     "frames, over the budget): made again over this storage, it starts empty", tex->id, (unsigned long long)tex->gpu,
                     tex->width, tex->height, tex->depth, tex->layers, tex->nvn_format, tex->released ? "finalized" : "live",
                     (unsigned long long)(frame_no - tex->last_frame));
        }
        watch_tex(tex, "evicted");
        if (!tex->gpu_written && tex->uploaded && !remade_skip_old()) {   // (above: made again, it is uploaded from memory)
            std::lock_guard lk(from_memory_mu);
            if (evicted_from_memory.size() > 50000) evicted_from_memory.clear();   // (a bound)
            evicted_from_memory[evicted_key(tex->gpu, tex->width, tex->height, tex->nvn_format)] = tex->guest_size;
        }
        if (remade_log_on()) {
            std::lock_guard lk(evicted_mu);
            if (evicted_at.size() > 20000) evicted_at.clear();   // (a bound: only the recent ones matter)
            evicted_at[evicted_key(tex->gpu, tex->width, tex->height, tex->nvn_format)] = {frame_no, tex->gpu_written};
            remade.erase(tex);
        }
        destroy_later(*tex, completed);
        forget_gpu(tex);
        gone.insert(tex);
    }
    rendered_forget(gone);
    for (auto it = textures.begin(); it != textures.end() && !gone.empty();) {
        if (gone.erase(it->second.get())) it = textures.erase(it);
        else ++it;
    }
    if (n_dead && frame_no >= dead_logged_at + 600) {   // (the dead transient targets let go so far, every 600 presents)
        dead_logged_at = frame_no;
        logf("vk: render targets drawn over from another start, let go: %llu so far (%llu MB), %llu of them (%llu MB) between the "
             "passes", (unsigned long long)(n_dead + st_dead_swept), (unsigned long long)((b_dead + st_dead_swept_bytes) >> 20),
             (unsigned long long)st_dead_swept, (unsigned long long)(st_dead_swept_bytes >> 20));
    }
    const size_t n = order.size() - textures.size();
    if (n) {
        char why[160];
        evict_reason::describe(tally, why, sizeof why);
        logf("vk: %zu textures retired (%zu left, %llu MB): %s", n, textures.size(), (unsigned long long)(total_bytes >> 20), why);
    }
}

void texture_log_guest(const Texture* t) {
    if (!t || !t->guest_size) return;
    std::vector<uint8_t> b(65536);
    char lv[512] = "";
    int k = 0;
    uint64_t all_nz = 0, all_unmapped = 0;
    for (uint32_t l = 0; l < std::max(1u, t->d.levels) && l < 16; l++) {
        const uint64_t lo = host->tex_level_offset(&t->d, l);
        const uint64_t hi = l + 1 < std::max(1u, t->d.levels) ? host->tex_level_offset(&t->d, l + 1) : t->guest_size;
        uint64_t nz = 0, unmapped = 0, pages = 0, empty_pages = 0;
        for (uint64_t off = lo; off < hi; off += 65536) {
            const uint64_t n = std::min<uint64_t>(65536, hi - off);
            if (!host->gpu_read(t->gpu + off, b.data(), n)) { unmapped += n; continue; }
            uint64_t page_nz = 0;
            for (uint64_t i = 0; i < n; i++) page_nz += b[i] != 0;
            nz += page_nz, pages++, empty_pages += !page_nz;
        }
        all_nz += nz, all_unmapped += unmapped;
        if (k < 480)
            k += snprintf(lv + k, sizeof lv - k, " L%u: %llu KB, %llu not zero, %llu of %llu mapped pages empty%s;", l,
                          (unsigned long long)((hi - lo) >> 10), (unsigned long long)nz, (unsigned long long)empty_pages,
                          (unsigned long long)pages, unmapped ? " (part unmapped)" : "");
    }
    const uint64_t g0 = host->gpu_guest(t->gpu);
    logf("vk: dump guest memory of #%u %#llx %ux%u NVN %#x (guest %#llx%s): %llu bytes not zero, %llu KB unmapped;%s", t->id,
         (unsigned long long)t->gpu, t->width, t->height, t->nvn_format, (unsigned long long)g0,
         t->gpu >= (1ull << 40) ? ", a virtual pool's" : "", (unsigned long long)all_nz,
         (unsigned long long)(all_unmapped >> 10), lv);
}

void texture_released(const nvn_tex* t) {
    if (!t) return;
    auto [a, b] = by_gpu.equal_range(t->gpu);
    for (auto it = a; it != b; ++it)
        if (it->second->gpu_written && !it->second->released) {
            it->second->released = true, it->second->release_gen = memory_generation();
            watch_tex(it->second, "finalized");
            static int logged;   // (a big one: the course maps' kind)
            if (it->second->bytes >= (32ull << 20) && logged++ < 40)
                logf("vk: texture #%u %#llx %ux%u x%u NVN %#x (%llu MB, rendered or copied into) finalized by the game",
                     it->second->id, (unsigned long long)it->second->gpu, it->second->width, it->second->height,
                     it->second->layers, it->second->nvn_format, (unsigned long long)(it->second->bytes >> 20));
        }
    reuse_released(t);
}

uint64_t texture_made() {
    return st_made;
}
void texture_unswizzle_stats(int64_t* bytes, int64_t* ns) {
    *bytes = st_unswizzle_bytes, *ns = st_unswizzle_ns;
}
size_t texture_count() {
    return textures.size();
}
uint64_t texture_bytes() {
    return total_bytes;
}
void texture_stats(int64_t* uploads, int64_t* astc_gpu, int64_t* bytes_uploaded) {
    *uploads = st_uploads, *astc_gpu = st_astc, *bytes_uploaded = st_bytes;
}

bool texels_fit(const nvn_tex* t, const NVNcopyRegion* r, uint64_t row, uint64_t avail) {
    if (!t || !r) return false;
    int bw = 1, bh = 1;
    const int bpb = nvn_block_size(t->d.format, &bw, &bh);
    if (bpb <= 0) return true;   // (texture_read_texels copies nothing)
    const uint64_t w = (uint64_t)((std::max(0, r->width) + bw - 1) / bw), h = (uint64_t)((std::max(0, r->height) + bh - 1) / bh);
    const uint64_t dd = (uint64_t)std::max(1, r->depth);
    if (!w || !h) return true;
    const uint64_t pitch = row ? row : w * bpb;
    uint64_t image = 0, a = 0, b = 0, n = 0;
    return !__builtin_mul_overflow(pitch, h, &image) && !__builtin_mul_overflow(dd - 1, image, &a) &&
           !__builtin_mul_overflow(h - 1, pitch, &b) && !__builtin_add_overflow(a, b, &n) &&
           !__builtin_add_overflow(n, w * bpb, &n) && n <= avail;
}

/// ReadTexels / WriteTexels: the CPU's copy of a region in guest memory (block linear, the NS2 GOB swizzle).
/// A write also stamps the pages, so the image is uploaded again; a texture the GPU wrote is read from guest memory
/// as it is (its newest texels are in the image: not yet read back).
void texture_read_texels(const nvn_tex* t, unsigned level, unsigned layer0, const NVNcopyRegion* r, uint8_t* data,
                         uint64_t row, uint64_t img, bool write) {
    if (!t || !t->gpu || !r) return;
    {   // (RX_VK_WATCH_RANGE: ReadTexels / WriteTexels of textures overlapping it, 400 lines)
        static const std::pair<uint64_t, uint64_t> range = [] {
            unsigned long long a = 0, b = 0;
            if (const char* e = getenv("RX_VK_WATCH_RANGE")) sscanf(e, "%llx:%llx", &a, &b);
            return std::pair<uint64_t, uint64_t>{a, b};
        }();
        static int logged;
        if (range.second && t->gpu < range.second && t->gpu + std::max<uint64_t>(t->L.size, 1) > range.first && logged++ < 400)
            logf("vk: watch range %s %#llx %ux%u NVN %#x level %u layer %u region (%d,%d %dx%d) mapped %s", write ? "WriteTexels" : "ReadTexels",
                 (unsigned long long)t->gpu, t->d.width, t->d.height, t->d.format, level, layer0, r->xoffset, r->yoffset,
                 r->width, r->height, host->gpu_guest(t->gpu + host->tex_level_offset(&t->d, level)) ? "(level start yes)" : "(level start no)");
    }
    int bw = 1, bh = 1;
    const int bpb = nvn_block_size(t->d.format, &bw, &bh);
    if (bpb <= 0) return;
    const nvn_texdesc& d = t->d;
    const uint32_t lw = (std::max(1u, d.width >> level) + bw - 1) / bw;
    const uint32_t lh = d.target == NVN_TEXTURE_TARGET_1D || d.target == NVN_TEXTURE_TARGET_1D_ARRAY
                            ? 1 : (std::max(1u, d.height >> level) + bh - 1) / bh;
    const bool vol = d.target == NVN_TEXTURE_TARGET_3D;
    const uint64_t base = t->gpu + host->tex_level_offset(&d, level);
    unsigned th = 0, td = 0;
    host->tex_level_tiles(&d, level, &th, &td);
    const uint32_t x0 = (uint32_t)std::max(0, r->xoffset) / bw, y0 = (uint32_t)std::max(0, r->yoffset) / bh;
    const uint32_t w = (uint32_t)(std::max(0, r->width) + bw - 1) / bw, h = (uint32_t)(std::max(0, r->height) + bh - 1) / bh;
    const uint32_t z0 = (uint32_t)std::max(0, r->zoffset), dd = (uint32_t)std::max(1, r->depth);
    const uint64_t pitch = row ? row : (uint64_t)w * bpb, image = img ? img : pitch * h;
    const bool linear = nvn_tex_is_linear(&d);
    const uint32_t stride = linear ? (d.stride ? d.stride : host->tex_linear_stride(&d)) : 0;
    const uint64_t gobs_x = ((uint64_t)lw * bpb + 63) >> 6;
    const uint64_t rows_y = (lh + (8u << th) - 1) >> (3 + th);
    const uint64_t block = 512ull << (th + td);
    for (uint32_t k = 0; k < dd; k++) {
        const uint32_t z = vol ? z0 + k : 0;
        const uint64_t layer_base = base + (vol ? 0 : (uint64_t)(layer0 + z0 + k) * t->L.layer_size);
        for (uint32_t y = 0; y < h && y0 + y < lh; y++) {
            uint8_t* line = data + k * image + y * pitch;
            const uint32_t yy = y0 + y;
            for (uint32_t xb = 0; xb < (uint64_t)w * bpb;) {
                const uint32_t xbyte = x0 * bpb + xb;
                uint64_t off;
                uint32_t run;
                if (linear) {
                    off = (uint64_t)yy * stride + xbyte;
                    run = w * bpb - xb;
                } else {   // (16 bytes of a GOB row are contiguous)
                    const uint64_t gob = ((xbyte & 63) >> 5) << 8 | ((yy & 7) >> 2) << 7 | ((xbyte & 31) >> 4) << 6 |
                                         ((yy >> 1) & 1) << 5 | (yy & 1) << 4 | (xbyte & 15);
                    off = (uint64_t)(z >> td) * gobs_x * rows_y * block + (uint64_t)(yy >> (3 + th)) * gobs_x * block +
                          (uint64_t)(xbyte >> 6) * block + ((uint64_t)(z & ((1u << td) - 1)) << (9 + th)) +
                          ((uint64_t)((yy >> 3) & ((1u << th) - 1)) << 9) + gob;
                    run = std::min<uint32_t>(16 - (xbyte & 15), w * bpb - xb);
                }
                if (write) host->gpu_write(layer_base + off, line + xb, run);   // (the shadows hear of the whole: guest_cpu_wrote below)
                else host->gpu_read(layer_base + off, line + xb, run);
                xb += run;
            }
        }
    }
    if (write) {
        guest_cpu_wrote(t->gpu, t->L.size);   // (the write-back diff's shadows: one report for the 16-byte runs above)
        const uint64_t guest = host->gpu_guest(t->gpu);
        if (guest) memory_stamp(guest, t->L.size);
        auto [a, b] = by_gpu.equal_range(t->gpu);
        for (auto it = a; it != b; ++it) it->second->gpu_written = false, it->second->checked_epoch = 0;
    }
}

void texture_btree_fast_close() {
    const uint64_t checks = chk_checks.load(std::memory_order_relaxed);
    if (tex_btree_fast_cur_mode() != 2 && checks == 0) return;
    logf("vk: tex_btree_get_fast check: checks=%llu hits=%llu tex_get_hits=%llu mismatches=%llu",
         (unsigned long long)checks,
         (unsigned long long)chk_hits.load(std::memory_order_relaxed),
         (unsigned long long)chk_tex_get_hits.load(std::memory_order_relaxed),
         (unsigned long long)chk_mismatches.load(std::memory_order_relaxed));
}

} // namespace mkwvk
