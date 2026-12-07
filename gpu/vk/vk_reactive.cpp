// (longshot) The temporal upscalers' reactive mask: each run of 3D transparent draws (blended, depth-tested, no depth write)
// copies the scene colour right before it starts and max-accumulates its diff into a single R8 mask right before any opaque
// or full-screen non-depth-tested fog/post draw (or at upscale time). Zero extra VRAM over a single snapshot, captures all
// transparent runs (including early water runs), and excludes opaque geometry and full-screen volumetric fog/haze.
#include "vk_reactive.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <vector>

#include "reactive_policy.h"
#include "vk_draw.h"   // (descriptors_disturbed)
#include "vk_menu.h"   // (opts.reactive live toggle)
#include "vk_texture.h"
#include "vk_temporal.h"

#include "vk_builtin_spv.h"   // (RX_VK_SHADER_DIR)
#include "shaders/reactive_mask_comp_spv.h"
#include "vk_work.h"   // (after the others: counts the commands that do GPU work, for full_barrier)

namespace mkwvk::reactive {
namespace {

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation memory = nullptr;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0, height = 0;
};

struct State {
    std::mutex mu;
    Image opaque;             // (the scene's colour right before the current transparent run, in the scene's format)
    Image mask;               // (accumulated R8_UNORM reactive mask for the current scene target this frame)
    Image dummy_color;        // (1x1 RGBA16F storage image bound to binding 3 when not running debug overlay)
    // (the scene target currently tracked this frame)
    Texture* scene = nullptr;
    uint32_t level = 0, layer = 0, width = 0, height = 0;
    uint64_t scene_gen = 0;   // (texture_destroy_generation when copied: a target destroyed since is not read)
    uint64_t frame = 0;       // (texture_frame_no of the current mask / run)
    int runs = 0;             // (transparent runs begun on `scene` this frame)
    bool open = false;        // (a transparent run is open: `opaque` holds the before-run snapshot)
    bool has_mask = false;    // (at least one run has been accumulated into `mask` for `scene` this frame)
    std::atomic<bool> open_fast{false};
    std::atomic<const Texture*> open_scene{nullptr};
    Image scene_view;         // (a view of the target's level for the mask's pass: .image is the target's, not ours)
    uint32_t view_level = 0, view_layer = 0;
    uint64_t view_gen = 0;
    VkDescriptorSetLayout set = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkSampler point = VK_NULL_HANDLE;
    bool tried = false;
    struct Dead { uint64_t frame; uint64_t value; std::function<void()> free; };
    std::vector<Dead> dead;   // (what work in flight may still use: freed a few frames on)
    const char* reason = nullptr;
    bool told = false;
    uint64_t masks = 0;
};
State& st() {
    static State s;
    return s;
}

bool fail(const char* why) {   // (why, when it changes)
    State& s = st();
    if (why != s.reason) logf("vk: reactive mask: none (%s)", why), s.reason = why;
    return false;
}

float env_float(const char* name, float otherwise, float lo, float hi) {
    const char* e = getenv(name);
    if (!e || !*e) return otherwise;
    const float v = (float)atof(e);
    return v >= lo && v <= hi ? v : otherwise;   // (and a NaN is neither)
}

void later(std::function<void()> f) { st().dead.push_back({texture_frame_no(), vk_retirement_value(), std::move(f)}); }
void free_dead() {
    State& s = st();
    const uint64_t now = texture_frame_no(), done = vk_timeline_completed();
    for (size_t i = 0; i < s.dead.size();) {
        if (now - s.dead[i].frame > 4 && s.dead[i].value && done >= s.dead[i].value) {
            s.dead[i].free();
            s.dead[i] = std::move(s.dead.back());
            s.dead.pop_back();
        } else {
            i++;
        }
    }
}

bool make_image(VkCommandBuffer cmd, Image& im, VkFormat format, uint32_t w, uint32_t h, VkImageUsageFlags usage) {
    if (im.image && im.format == format && im.width == w && im.height == h) return true;
    if (im.image) {
        const Image old = im;
        later([old] {
            vkDestroyImageView(dev.device, old.view, nullptr);
            destroy_image(old.image, old.memory);
        });
        im = {};
    }
    VkImageCreateInfo ic{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ic.imageType = VK_IMAGE_TYPE_2D, ic.format = format, ic.extent = {w, h, 1}, ic.mipLevels = 1, ic.arrayLayers = 1;
    ic.samples = VK_SAMPLE_COUNT_1_BIT, ic.tiling = VK_IMAGE_TILING_OPTIMAL;
    ic.usage = usage | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!create_image(ic, im.image, im.memory)) return im = {}, false;
    VkImageViewCreateInfo vc{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vc.image = im.image, vc.viewType = VK_IMAGE_VIEW_TYPE_2D, vc.format = format;
    vc.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(dev.device, &vc, nullptr, &im.view) != VK_SUCCESS) {
        destroy_image(im.image, im.memory);
        return im = {}, false;
    }
    im.format = format, im.width = w, im.height = h;
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};   // (UNDEFINED -> GENERAL, once)
    b.srcStageMask = VK_PIPELINE_STAGE_2_NONE, b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = im.image, b.subresourceRange = vc.subresourceRange;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1, di.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &di);
    const VkClearColorValue zero{};
    vkCmdClearColorImage(cmd, im.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &vc.subresourceRange);
    return true;
}

bool make_pipeline() {
    State& s = st();
    if (s.pipe) return true;
    if (s.tried || !dev.push_descriptor || !vkCmdPushDescriptorSetKHR) return false;
    s.tried = true;
    VkDescriptorSetLayoutBinding b[4]{};
    for (uint32_t i = 0; i < 4; i++)
        b[i] = {i, i < 2 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
                VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    li.bindingCount = 4, li.pBindings = b;
    if (vkCreateDescriptorSetLayout(dev.device, &li, nullptr, &s.set) != VK_SUCCESS) return false;
    const VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 24};
    VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pi.setLayoutCount = 1, pi.pSetLayouts = &s.set, pi.pushConstantRangeCount = 1, pi.pPushConstantRanges = &pr;
    if (vkCreatePipelineLayout(dev.device, &pi, nullptr, &s.layout) != VK_SUCCESS) return false;
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    const auto spv = BUILTIN_SPV(REACTIVE_MASK_COMP_SPV);
    mi.codeSize = spv.size, mi.pCode = spv.code;
    VkShaderModule m = VK_NULL_HANDLE;
    VkResult r;
    {
        IntelDriverGate gate;
        if (extern_guarded_shader_module(&mi, &m) != VK_SUCCESS) return false;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, m, "main",
                    nullptr};
        ci.layout = s.layout;
        r = extern_guarded_compute(VK_NULL_HANDLE, &ci, &s.pipe);
    }
    vkDestroyShaderModule(dev.device, m, nullptr);
    if (r != VK_SUCCESS) {
        logf("vk: reactive mask: its pipeline was not made (%d)", (int)r);
        return s.pipe = VK_NULL_HANDLE, false;
    }
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = VK_FILTER_NEAREST;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(dev.device, &si, nullptr, &s.point) != VK_SUCCESS) {
        vkDestroyPipeline(dev.device, s.pipe, nullptr);
        return s.pipe = VK_NULL_HANDLE, false;
    }
    return true;
}

VkImageView scene_view(const Texture* t, uint32_t level, uint32_t layer) {
    State& s = st();
    const uint64_t gen = texture_destroy_generation();
    Image& v = s.scene_view;
    if (v.view && v.image == t->image && s.view_level == level && s.view_layer == layer && s.view_gen == gen) return v.view;
    if (v.view) {
        const VkImageView old = v.view;
        later([old] { vkDestroyImageView(dev.device, old, nullptr); });
        v = {};
    }
    VkImageViewCreateInfo vc{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vc.image = t->image, vc.viewType = VK_IMAGE_VIEW_TYPE_2D, vc.format = t->format;
    vc.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, level, 1, layer, 1};
    if (vkCreateImageView(dev.device, &vc, nullptr, &v.view) != VK_SUCCESS) return v = {}, VK_NULL_HANDLE;
    v.image = t->image, s.view_level = level, s.view_layer = layer, s.view_gen = gen;
    return v.view;
}

void dispatch_mask_locked(VkCommandBuffer cmd, State& s, VkImageView now_view, VkImageView color_view, int32_t flags) {
    static const float scale = env_float("RX_VK_REACTIVE_SCALE", 1.0f, 0.0f, 64.0f);
    static const float limit = env_float("RX_VK_REACTIVE_MAX", 0.9f, 0.0f, 1.0f);
    static const float threshold = env_float("RX_VK_REACTIVE_THRESH", 0.008f, 0.0f, 0.5f);
    struct {
        int32_t size[2];
        float scale, limit;
        int32_t flags;
        float threshold;
    } pc{{(int32_t)s.width, (int32_t)s.height}, scale, limit, flags, threshold};
    static_assert(sizeof pc == 24, "reactive_mask.comp's push constants");
    struct Disturbed {
        ~Disturbed() { descriptors_disturbed(); }
    } disturbed;
    full_barrier(cmd);
    const VkDescriptorImageInfo info[4] = {{s.point, s.opaque.view, VK_IMAGE_LAYOUT_GENERAL},
                                           {s.point, now_view, VK_IMAGE_LAYOUT_GENERAL},
                                           {VK_NULL_HANDLE, s.mask.view, VK_IMAGE_LAYOUT_GENERAL},
                                           {VK_NULL_HANDLE, color_view, VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet w[4]{};
    for (uint32_t i = 0; i < 4; i++) {
        w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w[i].dstBinding = i, w[i].descriptorCount = 1, w[i].pImageInfo = &info[i];
        w[i].descriptorType = i < 2 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipe);
    vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.layout, 0, 4, w);
    vkCmdPushConstants(cmd, s.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cmd, (s.width + 7) / 8, (s.height + 7) / 8, 1);
    full_barrier(cmd);
}

void end_run_locked(VkCommandBuffer cmd, State& s) {
    if (!s.open) return;
    s.open = false;
    s.open_fast.store(false, std::memory_order_release);
    s.open_scene.store(nullptr, std::memory_order_release);
    if (!s.scene || !s.opaque.view || !s.width || !s.height) return;
    if (s.scene_gen != texture_destroy_generation()) return;
    if (!make_pipeline()) return;
    const VkImageView now = scene_view(s.scene, s.level, s.layer);
    if (!now) return;
    const uint32_t mw = std::max(s.width, s.mask.width);
    const uint32_t mh = std::max(s.height, s.mask.height);
    // Re-create mask only if missing or smaller than needed (keeps exact width x height on PS5)
    if (!make_image(cmd, s.mask, VK_FORMAT_R8_UNORM, s.mask.image && mw == s.mask.width && mh == s.mask.height ? mw : s.width,
                    s.mask.image && mw == s.mask.width && mh == s.mask.height ? mh : s.height, VK_IMAGE_USAGE_STORAGE_BIT))
        return;
    if (!make_image(cmd, s.dummy_color, VK_FORMAT_R16G16B16A16_SFLOAT, 1, 1, VK_IMAGE_USAGE_STORAGE_BIT)) return;
    const int32_t flags = s.has_mask ? 2 : 0;   // (first run writes full mask; subsequent runs max-accumulate)
    dispatch_mask_locked(cmd, s, now, s.dummy_color.view, flags);
    s.has_mask = true;
}

} // namespace

bool wanted() {
    static const bool cap = [] {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(dev.physical, VK_FORMAT_R8_UNORM, &fp);
        const bool ok = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) && dev.push_descriptor;
        if (!ok && (opts.reactive || (getenv("RX_VK_REACTIVE") && atoi(getenv("RX_VK_REACTIVE")) > 0)))
            logf("vk: reactive mask: RX_VK_REACTIVE is set, but this device cannot make one (%s)",
                 dev.push_descriptor ? "no R8 storage images" : "no push descriptors");
        return ok;
    }();
    if (!cap || !opts.reactive) return false;
    static std::atomic<bool> said{false};
    if (!said.exchange(true, std::memory_order_relaxed))
        logf("vk: reactive mask: on (per-run accumulate: masks 3D transparent runs while excluding opaque & screen-space fog)");
    return true;
}

bool run_open() { return st().open_fast.load(std::memory_order_acquire); }

bool run_open_on(const Texture* color) {
    State& s = st();
    return s.open_fast.load(std::memory_order_acquire) && s.open_scene.load(std::memory_order_relaxed) == color;
}

bool begin_run(VkCommandBuffer cmd, Texture* color, uint32_t level, uint32_t layer, uint32_t width, uint32_t height) {
    State& s = st();
    std::lock_guard lk(s.mu);
    if (!color || !color->image || !width || !height) return false;
    if (!temporal_scene_format(color->format) || color->type != VK_IMAGE_TYPE_2D ||
        color->samples != VK_SAMPLE_COUNT_1_BIT || level >= color->levels || layer >= color->layers ||
        std::max(1u, color->width >> level) != width || std::max(1u, color->height >> level) != height)
        return fail("the scene's target is not a supported plain scene image");
    if (!(color->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) || !(color->usage & VK_IMAGE_USAGE_SAMPLED_BIT))
        return fail("the scene's target cannot be copied and sampled");
    free_dead();
    const uint64_t now = texture_frame_no();
    const uint64_t gen = texture_destroy_generation();
    if (s.open) {
        if (s.scene == color && s.level == level && s.layer == layer && s.frame == now && s.scene_gen == gen)
            return true;   // (already open on this target)
        end_run_locked(cmd, s);
    }
    const bool same_target = (s.frame == now && s.scene == color && s.level == level && s.layer == layer &&
                              s.width == width && s.height == height && s.scene_gen == gen);
    if (!same_target) {
        s.scene = color, s.level = level, s.layer = layer, s.width = width, s.height = height;
        s.scene_gen = gen, s.frame = now, s.runs = 0, s.has_mask = false;
    }
    if (s.runs >= reactive_policy::kMaxRuns) return false;
    if (!make_image(cmd, s.opaque, color->format, width, height, 0)) return fail("its copy of the scene was not made");
    full_barrier(cmd);
    VkImageCopy r{};
    r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, layer, 1};
    r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.extent = {width, height, 1};
    vkCmdCopyImage(cmd, color->image, VK_IMAGE_LAYOUT_GENERAL, s.opaque.image, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    full_barrier(cmd);
    s.runs++;
    s.open = true;
    s.open_scene.store(color, std::memory_order_relaxed);
    s.open_fast.store(true, std::memory_order_release);
    return true;
}

void end_run(VkCommandBuffer cmd) {
    State& s = st();
    if (!s.open_fast.load(std::memory_order_acquire)) return;
    std::lock_guard lk(s.mu);
    end_run_locked(cmd, s);
}

bool mask(VkCommandBuffer cmd, uint32_t width, uint32_t height, uint32_t image_width, uint32_t image_height,
          VkImageView color, Mask& out) {
    if (!wanted()) return false;
    State& s = st();
    std::lock_guard lk(s.mu);
    free_dead();
    if (s.open) end_run_locked(cmd, s);
    const bool ready = s.has_mask;
    s.has_mask = false;   // (each frame's own mask)
    if (!ready || texture_frame_no() - s.frame > 1) return false;
    if (!color || !width || !height || image_width < width || image_height < height) return fail("no colour input");
    if (s.scene_gen != texture_destroy_generation()) return fail("the scene's target may be gone");
    if (s.width != width || s.height != height) return fail("the copy is not the upscaler's input's size");
    if (!s.mask.image || s.mask.width < image_width || s.mask.height < image_height) {
        // (DLSS inputs can exceed render size on PC; resize mask storage for next frame)
        make_image(cmd, s.mask, VK_FORMAT_R8_UNORM, image_width, image_height, VK_IMAGE_USAGE_STORAGE_BIT);
        return false;
    }
    static const bool show = getenv("RX_VK_REACTIVE_DEBUG") && atoi(getenv("RX_VK_REACTIVE_DEBUG")) > 0;
    if (show && make_pipeline() && s.opaque.view) {
        const VkImageView now = scene_view(s.scene, s.level, s.layer);
        if (now) dispatch_mask_locked(cmd, s, now, color, 4 | 1);
    }
    out.image = s.mask.image, out.view = s.mask.view, out.format = s.mask.format;
    out.image_width = s.mask.width, out.image_height = s.mask.height;
    if (s.reason) logf("vk: reactive mask: made again (frame %llu)", (unsigned long long)texture_frame_no());
    s.reason = nullptr;
    s.masks++;
    if (!s.told) {
        s.told = true;
        static const float scale = env_float("RX_VK_REACTIVE_SCALE", 1.0f, 0.0f, 64.0f);
        static const float limit = env_float("RX_VK_REACTIVE_MAX", 0.9f, 0.0f, 1.0f);
        static const float threshold = env_float("RX_VK_REACTIVE_THRESH", 0.008f, 0.0f, 0.5f);
        logf("vk: reactive mask: %ux%u from target #%u level %u (%d runs, thresh %g, scale %g, max %g%s)", width, height,
             s.scene->id, s.level, s.runs, threshold, scale, limit,
             show ? ", shown in the picture (RX_VK_REACTIVE_DEBUG)" : "");
    }
    return true;
}

} // namespace mkwvk::reactive
