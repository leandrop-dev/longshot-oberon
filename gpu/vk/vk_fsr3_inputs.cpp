// (longshot) AMD FSR 3.1's inputs: the scene's camera and depth, made into colour, depth and motion at the render size by
// one pass (shaders/fsr3_prep.comp); see vk_fsr3_inputs.h for what comes from #841 and what does not yet.
//
// The camera is taken exactly as vk_temporal.cpp's temporal_note_scene_draw takes it, from the draws into the scene's
// colour target: their vertex stage's uniform buffer 3 holds the target's size at 0x120, this frame's view-projection at 0x30 (row major,
// clip = M * position) and the projection at 0x70, its w row (0, 0, -1, 0) at 0xa0. The jitter the host put on the
// projection (nx2/oot_jitter.py: P[0][2] and P[1][2]) is read back from it, given to FSR in render pixels and taken off the
// motion, with dlss_math.h's functions: the same jitter, read the same way, as DLSS's.
#include "vk_fsr3_inputs.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "dlss_math.h"
#include "temporal_jitter.h"
#include "upscaler_rows.h"
#include "vk_draw.h"   // (descriptors_disturbed)
#include "vk_fsr3.h"
#include "vk_fsr3fi.h"
#include "vk_menu.h"
#include "vk_temporal.h"
#include "vk_texture.h"

#include "vk_builtin_spv.h"   // (RX_VK_SHADER_DIR)
#include "shaders/fsr3_prep_comp_spv.h"
#include "vk_work.h"   // (after the others: counts the commands that do GPU work, for full_barrier)

namespace mkwvk::fsr3_inputs {
namespace {

int env_switch(const char* name) {   // (-1: unset)
    const char* e = getenv(name);
    return e && *e ? atoi(e) : -1;
}

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation memory = nullptr;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0, height = 0;
};

struct Camera {
    float current[16]{};      // (its view-projection, jittered)
    float projection[16]{};   // (its projection, jittered: the near plane and the field of view come from it)
    float jitter[2]{};        // (the projection's offset of the picture's centre, in clip space: nx2/oot_jitter.py)
    uint32_t width = 0, height = 0;
    Texture* depth = nullptr;
    uint64_t depth_gen = 0;   // (texture_destroy_generation when taken: a depth texture destroyed since is not used)
    uint64_t frame = 0;       // (texture_frame_no when taken)
    bool valid = false;
};

struct State {
    std::mutex mu;
    Camera cam;               // (this frame's, since the last prepare)
    Image color;
    // (AC1: two of the depth and motion, a frame each, with frame generation on the compute queue: the next frame's are made in its
    // scene while the compute queue may still read this frame's. One otherwise: slot stays 0)
    Image depth_slots[2], motion_slots[2];
    int slot = 0;
    VkDescriptorSetLayout set = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkSampler point = VK_NULL_HANDLE;
    bool tried = false;
    std::unordered_map<VkImage, VkImageView> depth_views;
    uint64_t depth_views_gen = 0;
    float last_vp[16]{};      // (the frame before's view-projection, and its jitter)
    float last_proj[16]{};    // (CAM_CUT1: the frame before's unjittered projection, for FOV/cut detection)
    float last_jitter[2]{};
    dlss_math::SmartCamState smart_cam{};   // (CAM_CUT2: RX_VK_CAM_CUT_SMART=1)
    uint64_t last_frame = 0;  // (the frame prepare last ran, 0: none)
    VkFormat last_format = VK_FORMAT_UNDEFINED;
    bool last_psycho = false;
    std::chrono::steady_clock::time_point last_time{};
    Frame frame;              // (the last one prepared: take())
    bool have_frame = false;
    const char* last_no_input = "none";   // (FG_HOLD_LOG)
    TemporalJitter jitter;
    // (value: vk_retirement_value when let go. The frames counted are the replay's: with no window (HOS_HEADLESS, as test runs
    // use) nothing waits for the present ring, and only the 48-slot recording ring bounds how far behind the GPU is, many frames
    // when a frame has few recordings, so 4 frames on did not prove the GPU done with it. Freed once both have passed; never at 0)
    struct Dead { uint64_t frame; uint64_t value; std::function<void()> free; };
    std::vector<Dead> dead;   // (what work in flight may still use: freed a few frames on)
    const char* reason = nullptr;
    int reason_repeats = 0;
    bool told = false;
    bool told_chain = false;            // (GM2: take_motion's line, once)
    bool told_async_copy = false;       // (AC1+INP1: RX_VK_FSR3_ASYNC_COPY=1)
    bool told_cutscene = false;         // (G3: RX_VK_FSR3_CUTSCENE_INPUTS=1)
    std::atomic<uint64_t> taken{0};     // (take_motion's copies: motions_taken)
};
State& st() {
    static State s;
    return s;
}

bool fail(const char* why) {   // (why, when it changes and every 600th time)
    State& s = st();
    if (why != s.reason || ++s.reason_repeats % 600 == 0) logf("vk: fsr3 inputs: not made this frame (%s)", why);
    if (why != s.reason) s.reason = why, s.reason_repeats = 0;
    return false;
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

bool make_image(VkCommandBuffer cmd, Image& im, VkFormat format, uint32_t w, uint32_t h) {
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
    // (GM2: TRANSFER_DST, the chain's motion copied over this one's: take_motion; TRANSFER_SRC: frame generation's dumps)
    ic.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    fg_async_share(ic);   // (AC1: read by frame generation on the compute queue)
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
    return true;
}

/// fsr3_prep.comp's pipeline, once: two sampled inputs, three storage outputs, dlss_prep.comp's push constants
bool make_pipeline() {
    State& s = st();
    if (s.pipe) return true;
    if (s.tried || !dev.push_descriptor || !vkCmdPushDescriptorSetKHR) return false;
    s.tried = true;
    VkDescriptorSetLayoutBinding b[5]{};
    for (uint32_t i = 0; i < 5; i++)
        b[i] = {i, i < 2 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
                VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    li.bindingCount = 5, li.pBindings = b;
    if (vkCreateDescriptorSetLayout(dev.device, &li, nullptr, &s.set) != VK_SUCCESS) return false;
    const VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 84};
    VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pi.setLayoutCount = 1, pi.pSetLayouts = &s.set, pi.pushConstantRangeCount = 1, pi.pPushConstantRanges = &pr;
    if (vkCreatePipelineLayout(dev.device, &pi, nullptr, &s.layout) != VK_SUCCESS) return false;
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    const auto spv = BUILTIN_SPV(FSR3_PREP_COMP_SPV);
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
        logf("vk: fsr3 inputs: their pipeline was not made (%d)", (int)r);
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

/// A view of a depth texture's depth alone, for sampling (made once per image: vk_temporal.cpp's depth_view)
VkImageView depth_view(Texture* t) {
    State& s = st();
    const uint64_t gen = texture_destroy_generation();
    if (gen != s.depth_views_gen) {   // (a texture was destroyed: its image's view may be stale)
        auto old = std::move(s.depth_views);
        s.depth_views.clear();
        later([old] {
            for (const auto& [image, view] : old) vkDestroyImageView(dev.device, view, nullptr);
        });
        s.depth_views_gen = gen;
    }
    if (auto it = s.depth_views.find(t->image); it != s.depth_views.end()) return it->second;
    VkImageViewCreateInfo vc{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vc.image = t->image, vc.viewType = VK_IMAGE_VIEW_TYPE_2D, vc.format = t->format;
    vc.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    VkImageView v = VK_NULL_HANDLE;
    if (vkCreateImageView(dev.device, &vc, nullptr, &v) != VK_SUCCESS) v = VK_NULL_HANDLE;
    s.depth_views[t->image] = v;
    return v;
}

} // namespace

bool fg_wanted() {
    // (GM1: the renderer's own frame interpolation's use of the scene's motion: its inputs alone, as for FSR's frame
    // interpolation while another upscaler draws; nothing of the picture changes, the host's jitter stays FSR's upscaler's)
    static const bool fg_motion = env_switch("RX_VK_FG_GAMEMV") > 0 || env_switch("RX_VK_FG_DUMP") > 0;
    return fg_motion && opts.framegen != 0;
}

bool fg_chain_wanted() {
    static const bool on = env_switch("RX_VK_FG_CHAINMV") > 0;
    return on && fg_wanted();
}

bool wanted() { return fsr3_wanted() || fsr3fi::frames_wanted() != 0 || fg_wanted(); }

bool scene_format(VkFormat format) {
    if (format == VK_FORMAT_B10G11R11_UFLOAT_PACK32) return true;
    static const bool enabled = upscaler_rows::psychov35_compatibility(env_switch("RX_VK_PSYCHOV35_DLSS"));
    return enabled && format == VK_FORMAT_R16G16B16A16_SFLOAT && scene_tonemap_on() && opts.framegen == 2 &&
           fsr3fi::frames_wanted() != 0;
}

bool colour_pair(VkFormat input, VkFormat output) {
    return input == output && scene_format(input);
}

void note_scene_draw(const Texture* color0, uint32_t width, uint32_t height, Texture* depth, uint64_t camera,
                     uint64_t camera_size) {
    if (!color0 || !depth || !camera || camera_size < 0x230 || width < 640 || height < 360) return;
    if (!scene_format(color0->format) || !wanted()) return;
    State& s = st();
    std::lock_guard lk(s.mu);
    const uint64_t now = texture_frame_no();
    if (s.cam.valid && s.cam.frame == now && (uint64_t)width * height <= (uint64_t)s.cam.width * s.cam.height)
        return;   // (the largest one of the frame wins)
    float c[0x230 / 4];
    if (!memory_read_as_submitted(camera, c, sizeof c)) return;
    // (the target's size at 0x120; the projection at 0x70, its w row (0, 0, -1, 0) at 0xa0)
    if (c[0x120 / 4] != (float)width || c[0x124 / 4] != (float)height || c[0xa0 / 4] != 0.0f || c[0xa4 / 4] != 0.0f ||
        c[0xa8 / 4] != -1.0f || c[0xac / 4] != 0.0f)
        return;
    Camera& k = s.cam;
    std::memcpy(k.current, c + 0x30 / 4, sizeof k.current);
    std::memcpy(k.projection, c + 0x70 / 4, sizeof k.projection);
    // (the offset sead's projection gave the frustum, in its third column: 2 * offset, which moves the picture by -that)
    k.jitter[0] = -c[0x78 / 4], k.jitter[1] = -c[0x88 / 4];
    k.width = width, k.height = height, k.depth = depth, k.depth_gen = texture_destroy_generation(), k.frame = now;
    k.valid = true;
}

bool is_scene(const Texture* in) {
    State& s = st();
    std::lock_guard lk(s.mu);
    return in && s.cam.valid && texture_frame_no() - s.cam.frame <= 1 && in->width == s.cam.width &&
           in->height == s.cam.height;
}

bool prepare(VkCommandBuffer cmd, Texture* in, VkImageView in_view, Frame& out) {
    State& s = st();
    std::lock_guard lk(s.mu);
    free_dead();
    const Camera cam = s.cam;
    s.cam.valid = false;   // (each frame's own camera)
    if (!in || !in_view) return fail("no input view");
    if (!scene_format(in->format)) return fail("unexpected scene colour format");
    const uint64_t now = texture_frame_no();
    if (!cam.valid || now - cam.frame > 1) return fail("no scene camera this frame");
    if (cam.depth_gen != texture_destroy_generation()) return fail("the scene depth may be gone");
    const uint32_t rw = in->width, rh = in->height;
    if (rw != cam.width || rh != cam.height) return fail("the input is not the scene's size");
    if (cam.depth->width != rw || cam.depth->height != rh || !(cam.depth->usage & VK_IMAGE_USAGE_SAMPLED_BIT) ||
        cam.depth->samples != VK_SAMPLE_COUNT_1_BIT || !(cam.depth->aspect & VK_IMAGE_ASPECT_DEPTH_BIT))
        return fail("unexpected scene depth");
    // (the projection without this frame's jitter: the field of view and the depth range do not move with it)
    float projection[16];
    std::memcpy(projection, cam.projection, sizeof projection);
    dlss_math::unjitter(projection, cam.jitter);
    fsr3_math::Camera camera;
    if (!fsr3_math::camera_from_projection(projection, camera)) return fail("the scene's projection is not one FSR takes");
    if (!make_pipeline()) return fail("its pipeline was not made");
    const VkImageView dview = depth_view(cam.depth);
    if (!dview) return fail("no view of the scene depth");
    struct Disturbed {   // (from here commands are recorded: the program's descriptor pushes are pushed again after)
        ~Disturbed() { descriptors_disturbed(); }
    } disturbed;
    if (fg_async_wanted()) s.slot ^= 1;   // (AC1)
    Image& depth_im = s.depth_slots[s.slot];
    Image& motion_im = s.motion_slots[s.slot];
    if (!make_image(cmd, s.color, VK_FORMAT_R16G16B16A16_SFLOAT, rw, rh) || !make_image(cmd, depth_im, VK_FORMAT_R32_SFLOAT, rw, rh) ||
        !make_image(cmd, motion_im, VK_FORMAT_R16G16_SFLOAT, rw, rh))
        return fail("its images were not made");

    const bool psycho = scene_tonemap_on();
    uint8_t reset_reason = 0;
    float cut_val = 0.0f;
    const bool gap_reset = !s.last_frame || now - s.last_frame > 2;
    const bool size_reset = s.frame.width != rw || s.frame.height != rh || s.last_format != in->format || s.last_psycho != psycho;
    bool reset = gap_reset || size_reset;
    if (gap_reset) reset_reason = 1;
    else if (size_reset) reset_reason = 2;
    struct {
        float reproject[16];
        float jitter[2];
        int32_t size[2];
        int32_t flags;
    } pc{};
    static_assert(sizeof pc == 84, "fsr3_prep.comp's push constants");
    // (the motion without the jitter: from this frame's jittered clip space to the frame before's without its jitter. A jitter
    // moves clip x by jitter * w: taken off the previous matrix's first two rows)
    float previous[16];
    std::memcpy(previous, s.last_vp, sizeof previous);
    dlss_math::unjitter(previous, s.last_jitter);
    bool motion = !reset && dlss_math::reprojection(cam.current, previous, pc.reproject);
    if (!reset && !motion) reset_reason = 3;
    // (2026-12-03, CAM_CUT1 / 2026-12-07, CAM_CUT2) Catch camera cuts, position teleports, and sudden FOV snaps directly from camera matrices.
    static const bool cam_cut_on = env_switch("RX_VK_CAM_CUT_RESET") != 0;
    static const bool cam_cut_smart = env_switch("RX_VK_CAM_CUT_SMART") != 0;
    if (motion && cam_cut_on) {
        dlss_math::CutDetail cd{};
        bool is_cut = false;
        if (cam_cut_smart) {
            float cur_unjit[16];
            std::memcpy(cur_unjit, cam.current, sizeof cur_unjit);
            dlss_math::unjitter(cur_unjit, cam.jitter);
            is_cut = dlss_math::is_camera_cut_smart(cur_unjit, projection, previous, s.last_proj, pc.reproject, s.smart_cam, &cd);
        } else {
            is_cut = dlss_math::is_camera_cut_detail(pc.reproject, projection, s.last_proj, &cd);
        }
        if (is_cut) {
            motion = false;
            reset = true;
            reset_reason = (uint8_t)(3 + cd.kind);   // 4=fov, 5=rot, 6=pos, 7=singular
            cut_val = cd.kind == 1 ? cd.fov_ratio : cd.kind == 2 ? cd.rot_val : cd.pos_val;
        }
    } else if (reset) {
        s.smart_cam.reset();
    }
    if (!motion) reset = true;   // (without a valid reprojection, prior history has no mapping to this camera)
    pc.jitter[0] = cam.jitter[0], pc.jitter[1] = cam.jitter[1];
    pc.size[0] = (int32_t)rw, pc.size[1] = (int32_t)rh;
    pc.flags = (motion ? 1 : 0) | (camera.flip_depth ? 2 : 0);

    full_barrier(cmd);   // (the scene's colour and depth, written before)
    texture_transition_layout(cmd, cam.depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);   // (DS1: none with the switch off)
    {
        const VkDescriptorImageInfo info[5] = {{s.point, in_view, VK_IMAGE_LAYOUT_GENERAL},
                                               {s.point, dview, ds_layout(cam.depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL)},
                                               {VK_NULL_HANDLE, s.color.view, VK_IMAGE_LAYOUT_GENERAL},
                                               {VK_NULL_HANDLE, depth_im.view, VK_IMAGE_LAYOUT_GENERAL},
                                               {VK_NULL_HANDLE, motion_im.view, VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet w[5]{};
        for (uint32_t i = 0; i < 5; i++) {
            w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w[i].dstBinding = i, w[i].descriptorCount = 1, w[i].pImageInfo = &info[i];
            w[i].descriptorType = i < 2 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipe);
        vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.layout, 0, 5, w);
        vkCmdPushConstants(cmd, s.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        vkCmdDispatch(cmd, (rw + 7) / 8, (rh + 7) / 8, 1);
    }
    full_barrier(cmd);

    const auto t = std::chrono::steady_clock::now();
    Frame f;
    f.color = s.color.view, f.depth = depth_im.view, f.motion = motion_im.view;
    f.depth_image = depth_im.image, f.motion_image = motion_im.image;   // (GM1)
    f.width = rw, f.height = rh;
    dlss_math::jitter_to_pixels(cam.jitter, rw, rh, f.jitter);   // (in render pixels, x right and y down: FSR's, as DLSS's)
    f.camera = camera;
    f.reset = reset;
    f.reset_reason = reset_reason;
    f.cut_val = cut_val;
    f.frame_ms = s.last_time.time_since_epoch().count() && !reset
                     ? (float)std::min(250.0, std::chrono::duration<double, std::milli>(t - s.last_time).count())
                     : 16.667f;
    f.frame = now;
    s.frame = f, s.have_frame = true;
    s.last_time = t;
    s.last_frame = now;
    s.last_format = in->format, s.last_psycho = psycho;
    std::memcpy(s.last_vp, cam.current, sizeof s.last_vp);
    std::memcpy(s.last_proj, projection, sizeof s.last_proj);
    s.last_jitter[0] = cam.jitter[0], s.last_jitter[1] = cam.jitter[1];
    if (s.reason) logf("vk: fsr3 inputs: made again (frame %llu)", (unsigned long long)now);
    s.reason = nullptr;
    if (!s.told) {
        s.told = true;
        // (what the projection says, once: the planes and the field of view FSR's depth factors are made of)
        logf("vk: fsr3 inputs: %ux%u, from the scene's projection: near %.4f far %.6g fov %.2f deg, depth %s (p22 %.6g p23 "
             "%.6g); camera motion from the depth, jitter %+.3f %+.3f px",
             rw, rh, camera.near_plane, camera.far_plane, camera.fov_y * 57.2957795, camera.flip_depth ? "0 at the near plane: "
             "reversed for FSR" : "reversed already", projection[10], projection[11], f.jitter[0], f.jitter[1]);
    }
    out = f;
    return true;
}

bool take(Frame& out) {
    State& s = st();
    std::lock_guard lk(s.mu);
    const uint64_t now = texture_frame_no();
    const bool have = s.have_frame && now - s.frame.frame <= 1;
    if (!have) {
        if (!s.have_frame) s.last_no_input = s.reason ? s.reason : (s.cam.valid && now - s.cam.frame <= 1 ? "no_upscale_dispatch" : "no_scene_cam");
        else s.last_no_input = "stale_frame";
    } else {
        s.last_no_input = "none";
    }
    s.have_frame = false;
    if (have) out = s.frame;
    return have;
}

const char* last_no_input_reason() {
    State& s = st();
    std::lock_guard lk(s.mu);
    return s.last_no_input ? s.last_no_input : "none";
}

bool has_frame_now() {
    State& s = st();
    std::lock_guard lk(s.mu);
    return s.have_frame && texture_frame_no() - s.frame.frame <= 1;
}

bool prepare_from_cam(VkCommandBuffer cmd) {
    State& s = st();
    std::lock_guard lk(s.mu);
    free_dead();
    const uint64_t now = texture_frame_no();
    if (s.have_frame && now - s.frame.frame <= 1) return true;
    const Camera cam = s.cam;
    if (!cam.valid || now - cam.frame > 1) return false;
    if (cam.depth_gen != texture_destroy_generation() || !cam.depth) return false;
    const uint32_t rw = cam.width, rh = cam.height;
    if (cam.depth->width != rw || cam.depth->height != rh || !(cam.depth->usage & VK_IMAGE_USAGE_SAMPLED_BIT) ||
        cam.depth->samples != VK_SAMPLE_COUNT_1_BIT || !(cam.depth->aspect & VK_IMAGE_ASPECT_DEPTH_BIT))
        return false;
    float projection[16];
    std::memcpy(projection, cam.projection, sizeof projection);
    dlss_math::unjitter(projection, cam.jitter);
    fsr3_math::Camera camera;
    if (!fsr3_math::camera_from_projection(projection, camera)) return false;
    if (!make_pipeline()) return false;
    const VkImageView dview = depth_view(cam.depth);
    if (!dview) return false;
    s.cam.valid = false;
    struct Disturbed {
        ~Disturbed() { descriptors_disturbed(); }
    } disturbed;
    if (fg_async_wanted()) s.slot ^= 1;
    Image& depth_im = s.depth_slots[s.slot];
    Image& motion_im = s.motion_slots[s.slot];
    if (!make_image(cmd, s.color, VK_FORMAT_R16G16B16A16_SFLOAT, rw, rh) ||
        !make_image(cmd, depth_im, VK_FORMAT_R32_SFLOAT, rw, rh) ||
        !make_image(cmd, motion_im, VK_FORMAT_R16G16_SFLOAT, rw, rh))
        return false;
    uint8_t reset_reason = 0;
    float cut_val = 0.0f;
    const bool gap_reset = !s.last_frame || now - s.last_frame > 2;
    const bool size_reset = s.frame.width != rw || s.frame.height != rh;
    bool reset = gap_reset || size_reset;
    if (gap_reset) reset_reason = 1;
    else if (size_reset) reset_reason = 2;
    struct {
        float reproject[16];
        float jitter[2];
        int32_t size[2];
        int32_t flags;
    } pc{};
    float previous[16];
    std::memcpy(previous, s.last_vp, sizeof previous);
    dlss_math::unjitter(previous, s.last_jitter);
    bool motion = !reset && dlss_math::reprojection(cam.current, previous, pc.reproject);
    if (!reset && !motion) reset_reason = 3;
    static const bool cam_cut_on = env_switch("RX_VK_CAM_CUT_RESET") != 0;
    static const bool cam_cut_smart = env_switch("RX_VK_CAM_CUT_SMART") != 0;
    if (motion && cam_cut_on) {
        dlss_math::CutDetail cd{};
        bool is_cut = false;
        if (cam_cut_smart) {
            float cur_unjit[16];
            std::memcpy(cur_unjit, cam.current, sizeof cur_unjit);
            dlss_math::unjitter(cur_unjit, cam.jitter);
            is_cut = dlss_math::is_camera_cut_smart(cur_unjit, projection, previous, s.last_proj, pc.reproject, s.smart_cam, &cd);
        } else {
            is_cut = dlss_math::is_camera_cut_detail(pc.reproject, projection, s.last_proj, &cd);
        }
        if (is_cut) {
            motion = false;
            reset = true;
            reset_reason = (uint8_t)(3 + cd.kind);
            cut_val = cd.kind == 1 ? cd.fov_ratio : cd.kind == 2 ? cd.rot_val : cd.pos_val;
        }
    } else if (reset) {
        s.smart_cam.reset();
    }
    if (!motion) reset = true;
    pc.jitter[0] = cam.jitter[0], pc.jitter[1] = cam.jitter[1];
    pc.size[0] = (int32_t)rw, pc.size[1] = (int32_t)rh;
    pc.flags = (motion ? 1 : 0) | (camera.flip_depth ? 2 : 0);
    full_barrier(cmd);
    texture_transition_layout(cmd, cam.depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
    const VkImageLayout dlay = ds_layout(cam.depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
    {
        const VkDescriptorImageInfo info[5] = {{s.point, dview, dlay},
                                               {s.point, dview, dlay},
                                               {VK_NULL_HANDLE, s.color.view, VK_IMAGE_LAYOUT_GENERAL},
                                               {VK_NULL_HANDLE, depth_im.view, VK_IMAGE_LAYOUT_GENERAL},
                                               {VK_NULL_HANDLE, motion_im.view, VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet w[5]{};
        for (uint32_t i = 0; i < 5; i++) {
            w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w[i].dstBinding = i, w[i].descriptorCount = 1, w[i].pImageInfo = &info[i];
            w[i].descriptorType = i < 2 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipe);
        vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.layout, 0, 5, w);
        vkCmdPushConstants(cmd, s.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        vkCmdDispatch(cmd, (rw + 7) / 8, (rh + 7) / 8, 1);
    }
    full_barrier(cmd);
    const auto t = std::chrono::steady_clock::now();
    Frame f;
    f.color = s.color.view, f.depth = depth_im.view, f.motion = motion_im.view;
    f.depth_image = depth_im.image, f.motion_image = motion_im.image;
    f.width = rw, f.height = rh;
    dlss_math::jitter_to_pixels(cam.jitter, rw, rh, f.jitter);
    f.camera = camera;
    f.reset = reset;
    f.reset_reason = reset_reason;
    f.cut_val = cut_val;
    f.frame_ms = s.last_time.time_since_epoch().count() && !reset
                     ? (float)std::min(250.0, std::chrono::duration<double, std::milli>(t - s.last_time).count())
                     : 16.667f;
    f.frame = now;
    s.frame = f, s.have_frame = true;
    s.last_time = t;
    s.last_frame = now;
    std::memcpy(s.last_vp, cam.current, sizeof s.last_vp);
    std::memcpy(s.last_proj, projection, sizeof s.last_proj);
    s.last_jitter[0] = cam.jitter[0], s.last_jitter[1] = cam.jitter[1];
    if (!s.told_cutscene) {
        s.told_cutscene = true;
        logf("vk: fsr3 inputs: prepared cutscene/no-upscale 3D depth+camera motion %ux%u directly from scene camera (G3, RX_VK_FSR3_CUTSCENE_INPUTS=1)",
             rw, rh);
    }
    return true;
}

bool take_motion(VkCommandBuffer cmd, VkImage motion, uint32_t width, uint32_t height) {   // (GM2, from upstream)
    State& s = st();
    std::lock_guard lk(s.mu);
    // (this frame's inputs, made at this dispatch, at the chain's size, with a frame before: the chain's then has one too)
    if (!motion || !s.have_frame || s.frame.frame != texture_frame_no() || s.frame.reset || s.frame.width != width ||
        s.frame.height != height || !s.motion_slots[s.slot].image)
        return false;
    const auto barrier = [cmd](VkPipelineStageFlags2 src, VkAccessFlags2 src_access, VkPipelineStageFlags2 dst,
                               VkAccessFlags2 dst_access) {
        VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        b.srcStageMask = src, b.srcAccessMask = src_access, b.dstStageMask = dst, b.dstAccessMask = dst_access;
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.memoryBarrierCount = 1, di.pMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cmd, &di);
    };
    // (the chain's motion written by its prep pass and its actor draws; this one's by fsr3_prep.comp)
    barrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
    const VkImageCopy c{{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0},
                        {width, height, 1}};
    vkCmdCopyImage(cmd, motion, VK_IMAGE_LAYOUT_GENERAL, s.motion_slots[s.slot].image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
    barrier(VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);
    s.taken.fetch_add(1, std::memory_order_relaxed);
    if (!s.told_chain) {
        s.told_chain = true;
        logf("vk: fsr3 inputs: the temporal chain's motion (the skinned draws' own in it) in place of the camera's alone, "
             "%ux%u (frame %llu)", width, height, (unsigned long long)s.frame.frame);
    }
    return true;
}

bool share_with_temporal() {
    static const bool on = env_switch("RX_VK_FSR3_SHARE_INPUTS") != 0;
    return on && !fsr3_wanted() && fsr3_on_chain() && temporal_wanted() && temporal_mode() == upscaler_rows::FSR3;
}

bool async_safe() {
    static const bool async_copy = env_switch("RX_VK_FSR3_ASYNC_COPY") != 0;
    return !share_with_temporal() || async_copy;
}

void publish_temporal(VkImageView color, VkImageView depth, VkImage depth_image, VkImageView motion, VkImage motion_image,
                      uint32_t width, uint32_t height, const float jitter[2], const fsr3_math::Camera& camera, bool reset,
                      uint64_t frame, VkCommandBuffer cmd, uint8_t reset_reason, float cut_val, bool faded_near_actor) {
    State& s = st();
    std::lock_guard lk(s.mu);
    free_dead();
    const auto t = std::chrono::steady_clock::now();
    VkImageView out_depth = depth, out_motion = motion;
    VkImage out_depth_im = depth_image, out_motion_im = motion_image;
    static const bool async_copy = env_switch("RX_VK_FSR3_ASYNC_COPY") != 0;
    if (async_copy && fg_async_wanted() && cmd && depth_image && motion_image && width && height) {
        s.slot ^= 1;
        Image& dslot = s.depth_slots[s.slot];
        Image& mslot = s.motion_slots[s.slot];
        if (make_image(cmd, dslot, VK_FORMAT_R32_SFLOAT, width, height) &&
            make_image(cmd, mslot, VK_FORMAT_R16G16_SFLOAT, width, height)) {
            VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            b.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            b.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            b.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            b.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
            VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            di.memoryBarrierCount = 1, di.pMemoryBarriers = &b;
            vkCmdPipelineBarrier2(cmd, &di);
            const VkImageCopy c{{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0},
                                {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {width, height, 1}};
            vkCmdCopyImage(cmd, depth_image, VK_IMAGE_LAYOUT_GENERAL, dslot.image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
            vkCmdCopyImage(cmd, motion_image, VK_IMAGE_LAYOUT_GENERAL, mslot.image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
            b.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            b.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            b.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier2(cmd, &di);
            out_depth = dslot.view, out_depth_im = dslot.image;
            out_motion = mslot.view, out_motion_im = mslot.image;
            if (!s.told_async_copy) {
                s.told_async_copy = true;
                logf("vk: fsr3 inputs: copying temporal chain depth+motion into double-buffered async slots %ux%u "
                     "(AC1+INP1, RX_VK_FSR3_ASYNC_COPY=1; skips duplicate fsr3_prep)", width, height);
            }
        }
    }
    Frame f;
    f.color = color, f.depth = out_depth, f.motion = out_motion;
    f.depth_image = out_depth_im, f.motion_image = out_motion_im;
    f.width = width, f.height = height;
    f.jitter[0] = jitter[0], f.jitter[1] = jitter[1];
    f.camera = camera;
    f.reset = reset;
    f.faded_near_actor = faded_near_actor;
    f.reset_reason = reset_reason;
    f.cut_val = cut_val;
    f.frame_ms = s.last_time.time_since_epoch().count() && !reset
                     ? (float)std::min(250.0, std::chrono::duration<double, std::milli>(t - s.last_time).count())
                     : 16.667f;
    f.frame = frame;
    s.frame = f, s.have_frame = true;
    s.last_time = t;
    s.last_frame = frame;
    if (!reset) s.taken.fetch_add(1, std::memory_order_relaxed);
    if (!s.told_chain) {
        s.told_chain = true;
        logf("vk: fsr3 inputs: sharing the temporal chain's reversed depth and actor-tracked motion directly, %ux%u "
             "(FSR3_INP1; RX_VK_FSR3_SHARE_INPUTS=0: separate prep+copy)", width, height);
    }
}

uint64_t motions_taken() { return st().taken.load(std::memory_order_relaxed); }

void upscaled(uint32_t rw, uint32_t rh, uint32_t dw, uint32_t dh) {
    State& s = st();
    s.jitter.publish(rw, rh, (uint32_t)dlss_jitter_phases(rw, rh, dw, dh), texture_frame_no());
}

MkwVkJitter jitter_sample() {
    // (RX_VK_FSR_JITTER=0: none. 0 too once FSR has not drawn for a while: the camera as the game has it)
    static const bool off = env_switch("RX_VK_FSR_JITTER") == 0;
    State& s = st();
    if (off || !fsr3_wanted()) return {};
    return s.jitter.read(texture_frame_no());
}

uint32_t jitter_size(int axis) {
    const MkwVkJitter sample = jitter_sample();
    return axis == 2 ? sample.phases : axis ? sample.height : sample.width;
}

} // namespace mkwvk::fsr3_inputs
