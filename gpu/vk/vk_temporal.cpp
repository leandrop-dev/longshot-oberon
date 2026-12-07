// (longshot) A temporal upscaler in place of OoT's gameplay upscale network: the frame chain (vk_temporal.h), shared by the
// engines that draw with it, NVIDIA DLSS (vk_dlss.cpp), AMD FSR 4 (vk_fsr4.cpp) and Intel XeSS (vk_xess.cpp).
// The chain is hckrman101's, from their NVIDIA DLSS (#841): the camera, the inputs pass, the actor motion and the jitter's
// state, moved here from vk_dlss.cpp unchanged in what they do, so that DLSS and FSR share them.
//
// OoT has no temporal upscaler of its own: its scene is drawn at a lower size and a network of its own (the program
// fd029a317a9a4b94 at 3/4, another for each other share; one dispatch, cooperative matrices) scales it up, from the
// square root of the scene's tonemapped colour, into the frame's B10G11R11 picture (before the HUD). Here that dispatch is replaced:
//  - the scene's camera is taken from the draws into the scene's colour target: their vertex stage's uniform buffer 3
//    holds the target's size at 0x120, this frame's view-projection at 0x30 (row major, clip = M * position; the projection's w row ends -1, 0 at 0xa8). The largest such target in a frame is
//    the scene (reflections and half-size passes have the same layout). The scene's depth is that draw's depth target.
//  - shaders/dlss_prep.comp makes the engine's inputs at the render size: the colour as the network samples it (LDR; with
//    the game's native HDR linear light past 1, for an engine made for that: TemporalEngine::hdr), the depth, and motion
//    vectors from the depth reprojected through the two cameras. The game has no motion vectors of its own (no velocity
//    target: the scene pass draws into one B10G11R11 target, and its upscale network samples the colour alone),
//    so that is the camera's motion, and what moves by itself would ghost. The scene camera's sub-pixel jitter
//    (nx2/oot_jitter.py, while an engine draws) is read back from its projection, given to the engine and taken off the motion.
//  - actor motion (actor_motion, shaders/dlss_actor.vert): the skinned draws into the scene (vk_draw.cpp's skin_check:
//    Link, the other characters, the animals, what the game animates with bones) are drawn again over that motion, each
//    vertex skinned with this frame's bones and the frame before's, so their pixels get their own motion. Their poses are
//    copied on the GPU from where the game has them into two buffers that take turns; a pixel is the draw's where its depth is
//    the scene's (within RX_VK_DLSS_ACTOR_TOL steps, default 64). What moves without bones (particles, water, foliage moved in
//    its vertex shader, mesh-shader draws) keeps the camera's motion. RX_VK_DLSS_ACTORS=0: camera motion alone.
//  - the engine scales them to the output's size; shaders/dlss_out.comp squares that back to linear colour into the
//    network's output.
// Anything unexpected (no camera this frame, other sizes, the engine not there or failing) leaves the network to run, the
// reason in the log when it changes.
// Unless RX_VK_PSYCHOV35_DLSS=0, also takes Native PsychoV35's RGBA16F input/output with the supported HDR engines
// (upscaler_rows.h takes_psychov35: the engines given linear light in an HDR context). The network's perceptual
// encoding is unchanged: the HDR prep still squares it to linear, and a typed RGBA16F output pass writes it back as is.
//
// The Insert menu's Upscaler row (opts.dlss, upscaler_rows.h) chooses the engine; RX_VK_DLSS=1 / 2 (DLSS, DLAA) or
// RX_VK_FSR4=1 / 2 (FSR 4, its native anti-aliasing) or RX_VK_XESS=1 / 2 (Intel XeSS, its Native AA) over it, and =0 takes
// that engine out for the run. AMD FSR 3.1
// (vk_fsr3.cpp, the row's value 3 or RX_VK_FSR=1) is an engine of this chain too (fsr3_engine, slot 2); with
// RX_VK_FSR3_CHAIN=0 it has inputs of its own (vk_fsr3_inputs.cpp), and while it upscales so, this chain stands aside.
// The row's Off (temporal_off) takes the same dispatches with no engine: the network's input, stretched to its output with
// a linear filter and squared back to linear colour (shaders/dlss_out.comp, at the same size a copy). No camera, depth, motion
// or jitter, nothing kept from frame to frame: the network's cost and its anti-aliasing both gone, the cheapest picture there is.
// RX_VK_DLSS_DEBUG=motion: the motion vectors shown instead of the picture (|x|, |y| over 16 px as red and green, the actors'
// in it); =alternate: every other frame the game's own upscale (a test's reference beside the engine's). (The names are
// DLSS's from before FSR came: they apply to every engine of the chain, FSR 3.1 on it too.)
#include "vk_temporal.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "dlss_actor.h"
#include "dlss_checks.h"
#include "dlss_math.h"
#include "temporal_jitter.h"
#include "upscaler_rows.h"
#include "vk_dlss.h"
#include "vk_draw.h"
#include "fsr3_math.h"   // (longshot: FSR 3.1's depth constants from the projection)
#include "vk_fsr3.h"   // (fsr3_wanted: AMD FSR 3.1 upscales with inputs of its own; fsr3_engine: on this chain)
#include "vk_fsr3_inputs.h"   // (GM2: take_motion, this chain's motion for frame interpolation)
#include "vk_fsr3fi.h"        // (frames_wanted: FSR 3.1's frame interpolation is asked for)
#include "vk_fsr4.h"
#include "vk_xess.h"
#include "xess_rules.h"
#include "vk_menu.h"
#include "vk_texture.h"

#include "vk_builtin_spv.h"   // (RX_VK_SHADER_DIR)
#include "shaders/dlss_actor_frag_spv.h"
#include "shaders/dlss_actor_vert_spv.h"
#include "shaders/dlss_out_comp_spv.h"
#include "shaders/dlss_out_rgba_comp_spv.h"
#if __has_include("shaders/up_sharpen_comp_spv.h")   // (2026-11-23, up_sharpen: made from shaders/up_sharpen.comp by glslangValidator)
#include "shaders/up_sharpen_comp_spv.h"
#define HAVE_UP_SHARPEN 1
#endif
#include "shaders/dlss_prep_comp_spv.h"
#include "shaders/lens_mask_comp_spv.h"
#if __has_include("shaders/fx_mask_comp_spv.h")   // (2026-12-03, FX1: made from shaders/fx_mask.comp by glslangValidator -V)
#include "shaders/fx_mask_comp_spv.h"
#define HAVE_FX_MASK 1
#endif
#if __has_include("shaders/mblur_comp_spv.h")   // (2026-12-03, MB1: made from shaders/mblur.comp by glslangValidator -V)
#include "shaders/mblur_comp_spv.h"
#define HAVE_MBLUR 1
#endif
#if __has_include("shaders/ptcl_motion_comp_spv.h")   // (2026-12-07, G1/G11: made from shaders/ptcl_motion.comp by glslangValidator -V)
#include "shaders/ptcl_motion_comp_spv.h"
#define HAVE_PTCL_MOTION 1
#endif
#ifdef __PROSPERO__
extern "C" uint64_t hos_ps5_direct_room(void);   // (MB1's memory guard: host/ps5/win32_ps5.c, the title's free direct memory)
#endif
#include "vk_work.h"   // (after the others: counts the commands that do GPU work, for full_barrier)

namespace mkwvk {

namespace ur = upscaler_rows;
bool framegen_on();           // (MB1: vk_framegen.cpp, read only: frame generation makes frames, so no blur by default)
uint64_t ps5_tex_reserve();   // (MB1's memory guard: vk_texture.cpp, what is kept free for the game)
uint64_t ps5_evict_band();    // (vk_texture.cpp: the band over it)

namespace {
int env_switch(const char* name) {   // (-1: unset)
    const char* e = getenv(name);
    return e && *e ? atoi(e) : -1;
}
}  // namespace

namespace {
int env_dlss() { static const int v = env_switch("RX_VK_DLSS"); return v; }   // (read at the first ask, as the others)
int env_fsr4() { static const int v = env_switch("RX_VK_FSR4"); return v; }
int env_xess() { static const int v = xess_rules::env_mode(getenv("RX_VK_XESS")); return v; }
}  // namespace

bool temporal_env_chosen() {
    // (only where the engine asked for runs: else a saved FSR 3.1 stays, not the game's own. DLSS before FSR 4 before XeSS,
    // as below)
    if (env_dlss() > 0) return dlss_why() == DLSS_OK;
    if (env_fsr4() > 0) return fsr4_why() == FSR_OK;
    return env_xess() > 0 && xess_why() == XESS_OK;
}

int temporal_mode() {
    const int dlss = env_dlss(), fsr4 = env_fsr4(), xess = env_xess();
    int v = opts.dlss;
    if (dlss > 0) v = dlss >= 2 ? ur::DLAA : ur::DLSS;   // (2 and up: DLAA, as RX_VK_DLSS was clamped before)
    else if (fsr4 > 0) v = fsr4 >= 2 ? ur::FSR4_AA : ur::FSR4;
    else if (xess > 0) v = xess >= 2 ? ur::XESS_AA : ur::XESS;
    // (longshot) FSR 3.1, the row's 3 or RX_VK_FSR=1, is an engine of this chain (vk_fsr3.h fsr3_on_chain): its inputs are the
    // chain's, the skinned draws' motion in them. A switch above goes over the row's FSR 3.1 (fsr3_chosen asks
    // temporal_env_chosen); RX_VK_FSR=1 goes over them
    if (fsr3_on_chain() && fsr3_chosen()) return ur::FSR3;
    // (with RX_VK_FSR3_CHAIN=0 FSR 3.1 upscales with its own inputs, vk_fsr3_inputs.cpp: the game's own as far as this chain is
    // concerned. Nor anything while it upscales: one upscaler at a time, and one camera jitter)
    if (!ur::is_dlss(v) && !ur::is_fsr4(v) && !ur::is_xess(v)) return ur::GAME;
    if (fsr3_wanted()) return ur::GAME;
    if (ur::is_dlss(v) && dlss_why() != DLSS_OK) return ur::GAME;
    if (ur::is_fsr4(v) && fsr4_why() != FSR_OK) return ur::GAME;
    if (ur::is_xess(v) && xess_why() != XESS_OK) return ur::GAME;
    return v;
}
bool temporal_wanted() { return temporal_mode() != ur::GAME; }
bool temporal_off() { return opts.dlss == ur::OFF && temporal_mode() == ur::GAME; }
bool temporal_full_scale() { return ur::full_scale(temporal_mode()); }
void samplers_changed();   // (vk_bank.cpp)
static std::atomic<int> temporal_share{0};
int temporal_render_share() { return temporal_share.load(std::memory_order_acquire); }

namespace {

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation memory = nullptr;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0, height = 0;
    TemporalImage shown() const { return {image, view, format, width, height}; }
};

struct Camera {
    float current[16]{};      // (its view-projection)
    float projection[16]{};   // (its projection, jittered: FSR 3.1's depth constants, and DLSS Frame Generation's camera, vk_dlss.cpp dlss_fg_inputs)
    float jitter[2]{};        // (the projection's offset of the picture's centre, in clip space: nx2/oot_jitter.py)
    float near_z = 0, far_z = 0, fov_y = 0;   // (its projection's, 0 when it is not a plain perspective one)
    uint32_t width = 0, height = 0;
    Texture* depth = nullptr;
    uint64_t depth_gen = 0;   // (texture_destroy_generation when taken: a depth texture destroyed since is not used)
    uint64_t frame = 0;       // (texture_frame_no when taken)
    VkFormat scene_format = VK_FORMAT_UNDEFINED;
    bool valid = false;
};

/// An engine as the chain keeps it: started once, failed for good once
struct Engine {
    const TemporalEngine* e = nullptr;
    bool started = false, ok = false;
    std::atomic<bool> failed{false};   // (atomic: temporal_jitter_size reads it on the game's thread, without the lock)
};

struct State {
    std::mutex mu;
    Engine engines[4];               // (DLSS, FSR 4, FSR 3.1, XeSS: engine_of)
    const TemporalEngine* drawing = nullptr;   // (the engine that drew last: another one starts a new history)
    int drawn_mode = ur::GAME;
    bool dlaa_waiting = false;
    uint64_t dlaa_wait_frame = 0;
    Image color, depth, motion, output;
    // (2026-12-03, LENS_FG1) Lazy before/after snapshots of OoT's Lens of Truth eye pass (0xd547af983903a518).
    Image lens_before, lens_after;
    VkDescriptorSetLayout lens_set = VK_NULL_HANDLE;
    VkPipelineLayout lens_layout = VK_NULL_HANDLE;
    VkPipeline lens_pipe = VK_NULL_HANDLE;
    bool lens_pipe_tried = false, lens_told = false;
    uint64_t lens_before_frame = 0, lens_after_frame = 0;
    VkDescriptorSetLayout prep_set = VK_NULL_HANDLE, out_set = VK_NULL_HANDLE;
    VkPipelineLayout prep_layout = VK_NULL_HANDLE, out_layout = VK_NULL_HANDLE;
    VkPipeline prep = VK_NULL_HANDLE, out = VK_NULL_HANDLE;
    // (dlss_prep.comp and dlss_out.comp again for an engine that takes HDR colour (TemporalEngine::hdr): linear light in,
    // not clamped to 1, and its linear picture out as it is)
    VkDescriptorSetLayout prep_hdr_set = VK_NULL_HANDLE, out_hdr_set = VK_NULL_HANDLE;
    VkPipelineLayout prep_hdr_layout = VK_NULL_HANDLE, out_hdr_layout = VK_NULL_HANDLE;
    VkPipeline prep_hdr = VK_NULL_HANDLE, out_hdr = VK_NULL_HANDLE;
    VkDescriptorSetLayout out_rgba_set = VK_NULL_HANDLE;
    VkPipelineLayout out_rgba_layout = VK_NULL_HANDLE;
    VkPipeline out_rgba = VK_NULL_HANDLE;
    // (2026-11-23, up_sharpen: the plain picture's pass with the 3D sharpened first; tried once)
    VkDescriptorSetLayout out_sharp_set = VK_NULL_HANDLE;
    VkPipelineLayout out_sharp_layout = VK_NULL_HANDLE;
    VkPipeline out_sharp = VK_NULL_HANDLE;
    bool out_sharp_tried = false;
    // (2026-12-03, MB1) motion blur: its pipeline (tried once), its picture (the engine's size, RGBA16F) and when it was used
    VkDescriptorSetLayout mblur_set = VK_NULL_HANDLE;
    VkPipelineLayout mblur_layout = VK_NULL_HANDLE;
    VkPipeline mblur = VK_NULL_HANDLE;
    bool mblur_tried = false;
    Image blur;
    uint64_t blur_used = 0, blur_retry_at = 0;
    // (2026-12-03, FX1) the frame's additive effects: the scene before the first of them and at the upscale, the mask, its pipeline
    Image fx_before, fx_after, fx_mask;
    VkDescriptorSetLayout fx_set = VK_NULL_HANDLE;
    VkPipelineLayout fx_layout = VK_NULL_HANDLE;
    VkPipeline fx_pipe = VK_NULL_HANDLE;
    bool fx_tried = false, fx_told = false;
    uint64_t fx_before_frame = 0, fx_mask_frame = 0, fx_retry_at = 0, fx_gpu = 0;
    Texture* fx_tex = nullptr;
    VkImage fx_image = VK_NULL_HANDLE;
    uint32_t fx_level = 0, fx_layer = 0;
    // (FX1b) the mask's pixel count (GPU: cleared, counted, the mask dropped past the share), and the draw that began the run
    VkBuffer fx_cnt = VK_NULL_HANDLE;
    VmaAllocation fx_cnt_mem = nullptr;
    void* fx_cnt_map = nullptr;
    uint64_t fx_log_at = 0, fx_frame_seen = 0, fx_mask_ok = 0;
    int fx_runs = 0;
    VkCommandBuffer fx_cmd = VK_NULL_HANDLE;   // (FX1c: the open run's)
    VkDescriptorSetLayout stretch_rgba_set = VK_NULL_HANDLE;
    VkPipelineLayout stretch_rgba_layout = VK_NULL_HANDLE;
    VkPipeline stretch_rgba = VK_NULL_HANDLE;
    VkSampler point = VK_NULL_HANDLE, linear = VK_NULL_HANDLE;
    bool psycho_last = false; // A tone mapper or input encoding change discards temporal history.
    VkFormat history_input = VK_FORMAT_UNDEFINED;
    Camera cam;               // (this frame's, since the last upscale)
    // (the gameplay upscale's output, as last seen: the scene sizes the upscaler can take follow from it,
    // temporal_scene_size. Read on the game's draws without the lock)
    std::atomic<uint32_t> out_w{0}, out_h{0};
    std::atomic<uint64_t> last_frame{0};   // (the frame an engine last drew: read on the game's thread too)
    float last_jitter[2]{};   // (its camera's jitter: the frame before's, for the next one)
    float last_vp[16]{};      // (its camera's view-projection: the frame before's)
    float last_proj[16]{};    // (2026-12-03, CAM_CUT1: the frame before's unjittered projection, for cut/FOV detection)
    dlss_math::SmartCamState smart_cam{};   // (2026-12-07, CAM_CUT2: RX_VK_CAM_CUT_SMART=1)
    bool faded_near_actor = false;          // (2026-12-07, G10: RX_VK_DLSS_FADED_LINK=1)
    bool faded_near_told = false;
    TemporalJitter jitter;    // (one completed scene size, sequence and frame)
    std::unordered_map<VkImage, VkImageView> depth_views;
    uint64_t depth_views_gen = 0;
    const char* reason = nullptr;
    int reason_repeats = 0;
    const TemporalEngine* told_first = nullptr;
    bool told_camera = false;
    // (actor motion: the skinned draws into the scene since the last upscale; the poses the engine last drew, by draw: the
    // frame before's, where they were copied to in one of the two pose buffers (each frame's poses go to the other one))
    struct Skin {
        SkinnedDraw k;
        uint64_t key = 0;
        uint64_t frame = 0;   // (ACT2: texture_frame_no when noted, for same-frame multi-pass dedup)
        uint32_t nbones = 0;
        // (its pose as the draw saw it, read at the draw with ub_read: at this byte of pose_bytes, the origin (12 bytes, then
        // 4 of padding), then the nbones bones. kNoPose: not read, and the pose is copied from the game's memory at the upscale
        // as before)
        static constexpr uint32_t kNoPose = UINT32_MAX;
        uint32_t pose = kNoPose;
    };
    std::vector<Skin> skins;
    // (the poses of skins read at their draws, one after another: one buffer kept from frame to frame, its room reused, in
    // place of an allocation of up to 13 KB a draw. Emptied when the first of a frame's skins is noted)
    std::vector<uint8_t> pose_bytes;
    std::vector<uint8_t> prev_pose_bytes;   // (ACT5: last frame's pose bytes swapped in at actor_motion end, for still-actor skip)
    std::chrono::steady_clock::time_point poses_time{};   // (when poses (the frame before's, for the next) were taken)
    struct Pose {
        uint32_t at = 0, nbones = 0;   // (bytes into its buffer: the origin, then the bones from at + 16)
        uint32_t pose_off = Skin::kNoPose;   // (ACT5: byte offset in prev_pose_bytes when placed)
        uint64_t frame = 0;
        bool placed = false;           // (read at the draw: its place is known here, and the next frame pairs by place)
        float place[3]{};              // (dlss_actor::place_of)
    };
    std::unordered_map<uint64_t, Pose> poses, prev_poses;   // (ACT5: swapped each frame to keep bucket capacity)
    // (ACT5: reusable per-frame scratch buffers + O(1) generation-stamped dedup & model-count tables; eliminates ~400 heap allocs
    // and O(N^2) linear scans per frame in actor_motion / temporal_note_skinned_draw)
    struct ActorCopies {
        std::vector<dlss_actor::Placed> now, then;
        std::vector<size_t> skin;
        std::vector<uint64_t> key;
    };
    std::unordered_map<uint64_t, ActorCopies> scratch_models;
    std::vector<dlss_actor::Push> scratch_draws;
    std::vector<uint32_t> scratch_counts;
    std::vector<VkBufferCopy> scratch_staged;
    std::vector<float> scratch_places;
    std::vector<uint64_t> scratch_pair_key;
    std::vector<char> scratch_paired;
    std::unordered_set<uint64_t> scratch_taken;
    static constexpr uint32_t kFrameTab = 1024;   // (power of two, load <= 0.5 since skins.size() < 512)
    uint32_t frame_tab_gen = 1;
    uint32_t dedup_gen[kFrameTab]{};
    uint64_t dedup_hash[kFrameTab]{};
    uint16_t dedup_idx[kFrameTab]{};
    uint32_t nth_gen[kFrameTab]{};
    uint64_t nth_model[kFrameTab]{};
    uint16_t nth_cnt[kFrameTab]{};
    void reset_frame_tabs() {
        if (++frame_tab_gen == 0) {
            std::memset(dedup_gen, 0, sizeof dedup_gen);
            std::memset(nth_gen, 0, sizeof nth_gen);
            frame_tab_gen = 1;
        }
    }
    // (2026-12-02, ACT6) 0-bone rigid draws (held rocks/pots/crates, doors, moving platforms), kept completely separate
    // from s.skins (so 500-1500 static scenery draws never trigger s.skins's 512-entry overflow clear). Stationary
    // scenery matches bit-for-bit in O(1) via rigid_prev_* and is skipped with 0 staging bytes and 0 GPU draws.
    struct Rigid {
        SkinnedDraw k;
        uint64_t model = 0;
        uint64_t pose_hash = 0;
        uint64_t frame = 0;
        uint8_t pose[64]{};   // (0..11: origin, 12..15: 0 pad, 16..63: 3x4 row-major transform)
        float place[3]{};     // (origin + translation, for pair_by_place)
        bool moving = false;  // (ACT6b: passed strict rigid motion match on this frame; gates multi-copy models to 2+ frames)
    };
    std::vector<Rigid> rigids, prev_rigids;
    uint64_t prev_rigids_frame = 0;
    std::unordered_map<uint64_t, ActorCopies> scratch_rigid_models;
    std::vector<char> scratch_rigid_done, scratch_rigid_used;
    static constexpr uint32_t kRigidTab = 8192;   // (power of two; load <= 0.5 even at 4,500 draws incl. skipped identity draws)
    uint32_t rigid_dedup_gen_val = 1;
    uint32_t rigid_dedup_entries = 0;
    uint64_t rigid_tab_frame = 0;
    uint32_t rigid_dedup_gen[kRigidTab]{};
    uint64_t rigid_dedup_hash[kRigidTab]{};
    uint16_t rigid_dedup_idx[kRigidTab]{};
    uint32_t rigid_prev_gen_val = 1;
    uint32_t rigid_prev_gen[kRigidTab]{};
    uint64_t rigid_prev_hash[kRigidTab]{};
    uint16_t rigid_prev_idx[kRigidTab]{};
    void reset_rigid_tab() {
        rigid_dedup_entries = 0;
        if (++rigid_dedup_gen_val == 0) {
            std::memset(rigid_dedup_gen, 0, sizeof rigid_dedup_gen);
            rigid_dedup_gen_val = 1;
        }
    }
    void reset_rigid_prev_tab() {
        if (++rigid_prev_gen_val == 0) {
            std::memset(rigid_prev_gen, 0, sizeof rigid_prev_gen);
            rigid_prev_gen_val = 1;
        }
    }
    struct ModelInfo {
        uint32_t nbones = 0;
        uint32_t extra_fmt = 0;   // (2026-12-02, ACT4: kTriple/kPair/kNormWeight inferred from padded RGBA8 weights)
    };
    std::unordered_map<uint64_t, ModelInfo> model_bones;   // (by model: bones used + weight-padding format bits)
    struct PoseBuffer {
        VkBuffer buffer = VK_NULL_HANDLE;
        VmaAllocation memory = nullptr;
        uint64_t address = 0;
    } pose_buffers[2];
    int pose_at = 0;            // (this frame's)
    VkPipelineLayout actor_layout = VK_NULL_HANDLE;
    VkPipeline actor = VK_NULL_HANDLE;
    bool actor_tried = false;
    struct Upload {
        VkBuffer buffer = VK_NULL_HANDLE;
        VmaAllocation memory = nullptr;
        void* map = nullptr;
    } uploads[6];               // (the cameras: a ring, one in use stays so for a few frames, as what later() frees)
    int upload_at = 0;
    Upload pose_stages[6];      // (the poses read at the draws, staged for their copy into the pose buffer: a ring as the cameras')
    int pose_stage_at = 0;
    // (2026-12-07, G1/G11, RX_VK_DLSS_PARTICLES=1) nn::vfx particle tracking and tile-culled GPU motion+depth pass.
    struct Ptcl {
        const Texture* depth = nullptr;
        uint64_t uid = 0;
        float pos[3]{};
        float rx = 0.0f, ry = 0.0f;
        bool additive = false;
    };
    std::vector<Ptcl> ptcls, prev_ptcls;
    uint64_t ptcls_frame = 0, prev_ptcls_frame = 0;
    VkDescriptorSetLayout ptcl_set = VK_NULL_HANDLE;
    VkPipelineLayout ptcl_layout = VK_NULL_HANDLE;
    VkPipeline ptcl_pipe = VK_NULL_HANDLE;
    bool ptcl_tried = false, ptcl_told = false;
    Image ptcl_pre;
    const Texture* ptcl_pre_tex = nullptr;
    uint64_t ptcl_pre_frame = 0;
    Upload ptcl_bufs[6];
    int ptcl_buf_at = 0;
    uint64_t ptcl_retry_at = 0;
    uint64_t actor_draws = 0, actor_frames = 0, actor_skipped = 0, actor_still_skipped = 0;
    uint64_t actor_rigid_draws = 0, actor_rigid_still = 0;
    // (since the last status line: the poses taken as their draws read them, and those copied from the game's memory at the
    // upscale instead (not read at the draw, or RX_VK_DLSS_ACTOR_LIVE=1))
    uint64_t poses_read = 0, poses_copied = 0;
    int64_t actor_ns = 0;       // (the CPU's time in it, since the last status line)
    uint64_t status_draws = 0, status_frames = 0;   // (actor_draws and _frames at the last status line: temporal_status)
    uint64_t status_drawn = 0, status_passed = 0;   // (since the last status line: frames an engine drew, and frames a network
                                                    // of the upscale's shape ran without it (its scene not this frame's))
    uint64_t engines_made = 0;  // (prepare's new histories: a feature or context made again, each a stall in play)
    float status_jitter[2]{};   // (the last evaluation's jitter, in render pixels, and whether it had motion)
    bool status_motion = false;
    // (value: vk_retirement_value when let go. The frames counted are the replay's: with no window (HOS_HEADLESS, as test runs
    // use) nothing waits for the present ring, and only the 48-slot recording ring bounds how far behind the GPU is, many frames
    // when a frame has few recordings, so 4 frames on did not prove the GPU done with it. Freed once both have passed; never at 0)
    struct Dead { uint64_t frame; uint64_t value; std::function<void()> free; };
    std::vector<Dead> dead;   // (what work in flight may still use: freed a few frames on)
    uint64_t asked = 0;       // (the frame an upscale last asked for an engine: temporal_idle)
    std::atomic<bool> holding{false};   // (an engine's state, images or frees still to do: temporal_idle has something to let go)
};
State& st() {
    // (never destroyed: Longshot leaves through ExitProcess / exit() with the device alive, and `dead` may still hold an
    // engine's state then (an FSR context), whose destructor would call into a library already gone)
    static State& s = *new State;
    return s;
}

/// The gameplay upscale's output size, as it is seen: the scene sizes the upscaler can take (temporal_scene_size). Until the
/// first one, none: that frame keeps the game's upscale
void note_output(const Texture* out, uint32_t level) {
    State& s = st();
    s.out_w.store(std::max(1u, out->width >> level), std::memory_order_relaxed);
    s.out_h.store(std::max(1u, out->height >> level), std::memory_order_relaxed);
}

/// The chain's slot of an Upscaler value's engine (DLSS and DLAA: DLSS's, 0; FSR 4 and its native AA: FSR 4's, 1; FSR 3.1, 2;
/// Intel XeSS and its Native AA: XeSS's, 3), which temporal_jitter_sample reads too
int slot_of(int mode) { return ur::is_fsr4(mode) ? 1 : mode == ur::FSR3 ? 2 : ur::is_xess(mode) ? 3 : 0; }
Engine& engine_of(int mode) {
    State& s = st();
    const int slot = slot_of(mode);
    Engine& k = s.engines[slot];
    if (!k.e) k.e = slot == 1 ? fsr4_engine() : slot == 2 ? fsr3_engine() : slot == 3 ? xess_engine() : dlss_engine();
    return k;
}
const char* name_of(int mode) {
    switch (mode) {
    case ur::DLSS: return "NVIDIA DLSS";
    case ur::DLAA: return "NVIDIA DLAA";
    case ur::FSR4: return "AMD FSR 4";
    case ur::FSR4_AA: return "AMD FSR 4 Native AA";
    case ur::FSR3: return "AMD FSR 3.1";
    case ur::XESS: return "Intel XeSS";
    case ur::XESS_AA: return "Intel XeSS Native AA";
    default: return "the game's own";
    }
}

bool fail(const char* why) {   // (the network runs: why, when it changes and every 600th time)
    State& s = st();
    if (why != s.reason || ++s.reason_repeats % 600 == 0)
        logf("vk: %s: the game's upscale runs (%s)", name_of(temporal_mode()), why);
    if (why != s.reason) s.reason = why, s.reason_repeats = 0;
    return false;
}

void later(std::function<void()> f) { st().dead.push_back({texture_frame_no(), vk_retirement_value(), std::move(f)}); }
void free_dead(bool all) {
    State& s = st();
    const uint64_t now = texture_frame_no(), done = vk_timeline_completed();
    for (size_t i = 0; i < s.dead.size();) {
        if (all || (now - s.dead[i].frame > 4 && s.dead[i].value && done >= s.dead[i].value)) {
            s.dead[i].free();
            s.dead[i] = std::move(s.dead.back());
            s.dead.pop_back();
        } else {
            i++;
        }
    }
}

void drop_image(Image& im) {
    if (!im.image) return;
    const Image old = im;
    later([old] {
        vkDestroyImageView(dev.device, old.view, nullptr);
        destroy_image(old.image, old.memory);
    });
    im = {};
}

bool make_image(VkCommandBuffer cmd, Image& im, VkFormat format, uint32_t w, uint32_t h, VkImageUsageFlags extra = 0) {
    if (im.image && im.format == format && im.width == w && im.height == h) return true;
    drop_image(im);
    VkImageCreateInfo ic{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ic.imageType = VK_IMAGE_TYPE_2D, ic.format = format, ic.extent = {w, h, 1}, ic.mipLevels = 1, ic.arrayLayers = 1;
    ic.samples = VK_SAMPLE_COUNT_1_BIT, ic.tiling = VK_IMAGE_TILING_OPTIMAL;
    ic.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | extra;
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

/// (2026-12-03, LENS_FG1) Sampled + transfer-dst snapshot image (no STORAGE_BIT required, works for any color format).
bool make_lens_image(VkCommandBuffer cmd, Image& im, VkFormat format, uint32_t w, uint32_t h) {
    if (im.image && im.format == format && im.width == w && im.height == h) return true;
    drop_image(im);
    VkImageCreateInfo ic{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ic.imageType = VK_IMAGE_TYPE_2D, ic.format = format, ic.extent = {w, h, 1}, ic.mipLevels = 1, ic.arrayLayers = 1;
    ic.samples = VK_SAMPLE_COUNT_1_BIT, ic.tiling = VK_IMAGE_TILING_OPTIMAL;
    ic.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!create_image(ic, im.image, im.memory)) return im = {}, false;
    VkImageViewCreateInfo vc{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vc.image = im.image, vc.viewType = VK_IMAGE_VIEW_TYPE_2D, vc.format = format;
    vc.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(dev.device, &vc, nullptr, &im.view) != VK_SUCCESS) {
        destroy_image(im.image, im.memory);
        return im = {}, false;
    }
    im.format = format, im.width = w, im.height = h;
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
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

/// One compute pipeline with push descriptors (spec: its specialization constants, or none); what it made is destroyed
/// again when a step fails
bool make_pipeline(const uint32_t* code, size_t size, const VkDescriptorType* types, uint32_t n, uint32_t push,
                   VkDescriptorSetLayout& set, VkPipelineLayout& layout, VkPipeline& pipe,
                   const VkSpecializationInfo* spec = nullptr) {
    const auto undo = [&] {
        if (layout) vkDestroyPipelineLayout(dev.device, layout, nullptr);
        if (set) vkDestroyDescriptorSetLayout(dev.device, set, nullptr);
        set = VK_NULL_HANDLE, layout = VK_NULL_HANDLE, pipe = VK_NULL_HANDLE;
        return false;
    };
    VkDescriptorSetLayoutBinding b[8]{};
    for (uint32_t i = 0; i < n; i++) b[i] = {i, types[i], 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    li.bindingCount = n, li.pBindings = b;
    if (vkCreateDescriptorSetLayout(dev.device, &li, nullptr, &set) != VK_SUCCESS) return set = VK_NULL_HANDLE, undo();
    const VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push};
    VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pi.setLayoutCount = 1, pi.pSetLayouts = &set, pi.pushConstantRangeCount = 1, pi.pPushConstantRanges = &pr;
    if (vkCreatePipelineLayout(dev.device, &pi, nullptr, &layout) != VK_SUCCESS) return layout = VK_NULL_HANDLE, undo();
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = size, mi.pCode = code;
    VkShaderModule m{};
    IntelDriverGate gate;
    if (extern_guarded_shader_module(&mi, &m) != VK_SUCCESS) return undo();
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, m, "main", spec};
    ci.layout = layout;
    const bool ok = extern_guarded_compute(VK_NULL_HANDLE, &ci, &pipe) == VK_SUCCESS;
    vkDestroyShaderModule(dev.device, m, nullptr);
    return ok || undo();
}

bool make_lens_pipeline() {
    State& s = st();
    if (s.lens_pipe) return true;
    if (s.lens_pipe_tried) return false;
    s.lens_pipe_tried = true;
    if (!dev.push_descriptor || !vkCmdPushDescriptorSetKHR) return false;
    const VkDescriptorType S = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, I = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    const VkDescriptorType types[4] = {S, S, I, I};
    return make_pipeline(BUILTIN_SPV_ARGS(LENS_MASK_COMP_SPV), types, 4, 16, s.lens_set, s.lens_layout, s.lens_pipe);
}

bool make_ptcl_pipeline() {
#ifdef HAVE_PTCL_MOTION
    State& s = st();
    if (s.ptcl_pipe) return true;
    if (s.ptcl_tried) return false;
    s.ptcl_tried = true;
    if (!dev.push_descriptor || !vkCmdPushDescriptorSetKHR) return false;
    const VkDescriptorType types[5] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                       VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                       VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER};
    return make_pipeline(BUILTIN_SPV_ARGS(PTCL_MOTION_COMP_SPV), types, 5, 16, s.ptcl_set, s.ptcl_layout, s.ptcl_pipe);
#else
    return false;
#endif
}

/// (2026-11-23, after ProjectReLink 0.7.9.3) The upscaler's sharpening, on the 3D alone: shaders/up_sharpen.comp writes the
/// picture into the game's output as dlss_out.comp does, sharpened first, before the game draws its HUD over it. FSR 3.1's and
/// DLSS's pictures are softer than the game's own network's, and the Sharpness row sharpened after the HUD, its text and icons
/// with it (halos on the letters). RX_VK_UP_SHARPEN=<0-100>: its strength in percent (40 by default, as ReLink's; 0: off, the
/// plain pass as before). RX_VK_UP_SHARPEN_GAIN (2.0) and RX_VK_UP_SHARPEN_OVER (0.5): how far a pixel is pushed and how far
/// past its neighbours' range it may go (ReLink's kSharpenGain and kSharpenOver). The plain picture only: the game's native HDR
/// pair and the RGBA16F picture keep their passes
int up_sharpen_pct() {
    static const int env_v = [] {
        const char* e = getenv("RX_VK_UP_SHARPEN");
        return e && *e ? std::clamp(atoi(e), 0, 100) : -1;
    }();
    // (2026-12-07) When RX_VK_UP_SHARPEN is unset, follow opts.sharpness live from longshot_options.ini / the in-game
    // Sharpness slider so pre-HUD 3D sharpening is controlled cleanly by the menu/ini without HUD halos.
    return env_v >= 0 ? env_v : std::clamp(opts.sharpness, 0, 100);
}
std::atomic<uint64_t> up_sharpened_at{0};   // (texture_frame_no + 1 of the last frame sharpened here; 0: none yet)
bool make_sharp_pipeline() {
#ifdef HAVE_UP_SHARPEN
    State& s = st();
    if (s.out_sharp) return true;
    if (s.out_sharp_tried) return false;
    s.out_sharp_tried = true;
    const VkDescriptorType types[2] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    const bool ok = make_pipeline(BUILTIN_SPV_ARGS(UP_SHARPEN_COMP_SPV), types, 2, 16, s.out_sharp_set, s.out_sharp_layout,
                                  s.out_sharp);
    logf("vk: upscaler sharpening: %s (RX_VK_UP_SHARPEN=%d%%; the window's Sharpness leaves the 3D alone meanwhile)",
         ok ? "the 3D sharpened before the HUD" : "its pipeline was not made: the plain pass", up_sharpen_pct());
    return ok;
#else
    static bool told;
    if (!told) told = true, logf("vk: upscaler sharpening: shaders/up_sharpen_comp_spv.h was not built in (make it with "
                                 "glslangValidator): the plain pass");
    return false;
#endif
}

/// (2026-12-03, MB1) Motion blur for a steady 30, the roadmap's Phase 4 (shaders/mblur.comp says how): the engine's picture
/// smeared along the chain's own motion before the output pass writes it into the game's output, so before the HUD. Every
/// frame shown is one the game drew. RX_VK_MBLUR=<0-100>: the shutter in percent of a frame (0 or unset: off; 50 is a film
/// camera's 180 degrees). Off while frame generation makes frames (it would blur what FG interpolates; RX_VK_MBLUR_FG=1 blurs
/// anyway). RX_VK_MBLUR_MAX (48): the longest smear in output pixels; RX_VK_MBLUR_SAMPLES (12, 2-32). Its 16 MB picture
/// (1080p) is made only while 64 MB over the game's reserve and the eviction band is free (asked again 600 frames after a
/// refusal) and let go 300 frames after the blur stops. Not on a reset or camera cut (no motion then). Best with
/// HOS_PERF_30=1 (each frame shown for two vblanks)
int mblur_pct() {
    static const int v = [] {
        const char* e = getenv("RX_VK_MBLUR");
        return e && *e ? std::clamp(atoi(e), 0, 100) : 0;
    }();
    return v;
}
bool make_mblur_pipeline() {
#ifdef HAVE_MBLUR
    State& s = st();
    if (s.mblur) return true;
    if (s.mblur_tried) return false;
    s.mblur_tried = true;
    if (!dev.push_descriptor || !vkCmdPushDescriptorSetKHR) return false;
    const VkDescriptorType S = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, I = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    const VkDescriptorType types[4] = {S, S, S, I};
    const bool ok = make_pipeline(BUILTIN_SPV_ARGS(MBLUR_COMP_SPV), types, 4, 40, s.mblur_set, s.mblur_layout, s.mblur);
    if (!ok) logf("vk: motion blur: its pipeline was not made: no blur (MB1)");
    return ok;
#else
    static bool told;
    if (!told) told = true, logf("vk: motion blur: shaders/mblur_comp_spv.h was not built in: no blur (MB1)");
    return false;
#endif
}
bool mblur_room() {
#ifdef __PROSPERO__
    return hos_ps5_direct_room() >= ps5_tex_reserve() + ps5_evict_band() + (64ull << 20);
#else
    return true;
#endif
}
/// true: s.blur holds this frame's picture, blurred (the output pass reads it in place of s.output)
bool mblur_apply(VkCommandBuffer cmd, const float projection[16], bool flipped, bool reset, bool motion, uint32_t rw,
                 uint32_t rh) {
    State& s = st();
    const int pct = mblur_pct();
    if (pct <= 0) return false;
    static const bool with_fg = getenv("RX_VK_MBLUR_FG") && atoi(getenv("RX_VK_MBLUR_FG")) != 0;
    static const float max_px = getenv("RX_VK_MBLUR_MAX") ? std::clamp((float)atof(getenv("RX_VK_MBLUR_MAX")), 1.0f, 256.0f) : 48.0f;
    static const int samples = getenv("RX_VK_MBLUR_SAMPLES") ? std::clamp(atoi(getenv("RX_VK_MBLUR_SAMPLES")), 2, 32) : 12;
    const uint64_t now = texture_frame_no();
    if (!with_fg && framegen_on()) {
        if (s.blur.image && now - s.blur_used > 300) {
            drop_image(s.blur);
            logf("vk: motion blur: frame generation makes frames: its picture let go (MB1; RX_VK_MBLUR_FG=1 blurs anyway)");
        }
        return false;
    }
    if (reset || !motion || !s.output.image || !s.depth.image || !s.motion.image || !rw || !rh) return false;
    if (!make_mblur_pipeline()) return false;
    if (!s.blur.image || s.blur.width != s.output.width || s.blur.height != s.output.height) {
        if (now < s.blur_retry_at) return false;
        if (!mblur_room()) {
            s.blur_retry_at = now + 600;
            logf("vk: motion blur: not 64 MB over the game's reserve free: no blur, asked again in 600 frames (MB1)");
            return false;
        }
        if (!make_image(cmd, s.blur, VK_FORMAT_R16G16B16A16_SFLOAT, s.output.width, s.output.height)) {
            s.blur_retry_at = now + 600;
            logf("vk: motion blur: its %ux%u picture was not made: no blur, asked again in 600 frames (MB1)", s.output.width,
                 s.output.height);
            return false;
        }
        static bool told = false;
        if (!told) {
            told = true;
            logf("vk: motion blur: the 3D smeared along its own motion before the HUD, shutter %d%% of a frame, at most %.0f px, "
                 "%d samples (MB1; RX_VK_MBLUR=0: off)", pct, max_px, samples);
        }
    }
    s.blur_used = now;
    // (the game's depth d = da + db / view, from its projection: (1 - p22) / 2 and p23 / 2, as fsr3_math.h reads them)
    const struct {
        int32_t size[2];
        float mv_scale[2];
        float shutter, max_px, da, db;
        int32_t flags, samples;
    } pc{{(int32_t)s.output.width, (int32_t)s.output.height},
         {(float)s.output.width / (float)rw, (float)s.output.height / (float)rh},
         pct / 100.0f, max_px, (1.0f - projection[10]) * 0.5f, projection[11] * 0.5f, flipped ? 1 : 0, samples};
    static_assert(sizeof pc == 40, "mblur.comp's push constants");
    const VkDescriptorImageInfo info[4] = {{s.linear, s.output.view, VK_IMAGE_LAYOUT_GENERAL},
                                           {s.point, s.depth.view, VK_IMAGE_LAYOUT_GENERAL},
                                           {s.point, s.motion.view, VK_IMAGE_LAYOUT_GENERAL},
                                           {VK_NULL_HANDLE, s.blur.view, VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet w[4]{};
    for (uint32_t i = 0; i < 4; i++) {
        w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w[i].dstBinding = i, w[i].descriptorCount = 1, w[i].pImageInfo = &info[i];
        w[i].descriptorType = i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.mblur);
    vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.mblur_layout, 0, 4, w);
    vkCmdPushConstants(cmd, s.mblur_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cmd, (s.output.width + 7) / 8, (s.output.height + 7) / 8, 1);
    full_barrier(cmd);
    return true;
}

/// The two passes' pipelines and the samplers, once (temporal_upscale stops trying when this fails)
bool make_pipelines() {
    State& s = st();
    if (s.prep && s.prep_hdr && s.out && s.out_hdr && s.point && s.linear) return true;
    if (!dev.push_descriptor || !vkCmdPushDescriptorSetKHR) return false;
    const VkDescriptorType S = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, I = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    const VkDescriptorType prep_types[5] = {S, S, I, I, I}, out_types[2] = {S, I};
    if (!s.prep && !make_pipeline(BUILTIN_SPV_ARGS(DLSS_PREP_COMP_SPV), prep_types, 5, 84, s.prep_set, s.prep_layout, s.prep))
        return false;
    // (the HDR ones, for an engine that takes HDR colour. dlss_prep.comp squares the square-root encoded scene into linear
    // light (kSquare, its constant 1), what an HDR feature and its auto exposure are made for, and its ceiling (kColorMax,
    // constant 0) is 16384 in place of 1: the game's native HDR keeps its highlights, and a stray value stays well inside the
    // colour image's RGBA16F. dlss_out.comp then writes the engine's linear picture as it is (kSquare, its constant 0, off):
    // the same output as the LDR pair's)
    struct PrepSpec { float color_max; VkBool32 square; };
    static const PrepSpec prep_hdr_data{16384.0f, VK_TRUE};
    static const VkSpecializationMapEntry prep_hdr_entries[2] = {{0, 0, sizeof(float)}, {1, sizeof(float), sizeof(VkBool32)}};
    static const VkSpecializationInfo prep_hdr_spec{2, prep_hdr_entries, sizeof prep_hdr_data, &prep_hdr_data};
    static const VkBool32 out_hdr_square = VK_FALSE;
    static const VkSpecializationMapEntry out_hdr_entry{0, 0, sizeof(VkBool32)};
    static const VkSpecializationInfo out_hdr_spec{1, &out_hdr_entry, sizeof out_hdr_square, &out_hdr_square};
    static_assert(sizeof(PrepSpec) == sizeof(float) + sizeof(VkBool32), "dlss_prep.comp's constants, packed");
    if (!s.prep_hdr && !make_pipeline(BUILTIN_SPV_ARGS(DLSS_PREP_COMP_SPV), prep_types, 5, 84, s.prep_hdr_set,
                                      s.prep_hdr_layout, s.prep_hdr, &prep_hdr_spec))
        return false;
    if (!s.out && !make_pipeline(BUILTIN_SPV_ARGS(DLSS_OUT_COMP_SPV), out_types, 2, 8, s.out_set, s.out_layout, s.out))
        return false;
    if (!s.out_hdr && !make_pipeline(BUILTIN_SPV_ARGS(DLSS_OUT_COMP_SPV), out_types, 2, 8, s.out_hdr_set,
                                     s.out_hdr_layout, s.out_hdr, &out_hdr_spec))
        return false;
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = VK_FILTER_NEAREST;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (!s.point && vkCreateSampler(dev.device, &si, nullptr, &s.point) != VK_SUCCESS) return s.point = VK_NULL_HANDLE, false;
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    if (!s.linear && vkCreateSampler(dev.device, &si, nullptr, &s.linear) != VK_SUCCESS) return s.linear = VK_NULL_HANDLE, false;
    return true;
}

// Made only when the compatible RGBA16F route actually draws; no extra pipeline for SDR or Vanilla.
bool make_rgba_output() {
    State& s = st();
    if (s.out_rgba) return true;
    const VkDescriptorType types[2] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    static const VkBool32 square = VK_FALSE; // HDR prep already decoded the network colour to linear.
    static const VkSpecializationMapEntry entry{0, 0, sizeof square};
    static const VkSpecializationInfo spec{1, &entry, sizeof square, &square};
    return make_pipeline(BUILTIN_SPV_ARGS(DLSS_OUT_RGBA_COMP_SPV), types, 2, 8,
                         s.out_rgba_set, s.out_rgba_layout, s.out_rgba, &spec);
}

// Off samples the network input directly, before HDR prep. Keep the shader's default square
// to decode that perceptual colour, unlike out_rgba, which receives an engine's linear output.
bool make_rgba_stretch() {
    State& s = st();
    if (s.stretch_rgba) return true;
    const VkDescriptorType types[2] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    return make_pipeline(BUILTIN_SPV_ARGS(DLSS_OUT_RGBA_COMP_SPV), types, 2, 8,
                         s.stretch_rgba_set, s.stretch_rgba_layout, s.stretch_rgba);
}

/// A view of a depth texture's depth alone, for sampling (made once per image)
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

// ---- actor motion: the skinned draws drawn again into the motion, each pixel they show moved by its own bones ----

using ActorPush = dlss_actor::Push;

/// Its pipeline, once (false: none, the motion stays the camera's)
bool make_actor_pipeline() {
    State& s = st();
    if (s.actor) return true;
    if (s.actor_tried) return false;
    s.actor_tried = true;
    VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    vkGetPhysicalDeviceFeatures2(dev.physical, &f);
    if (!dev.vk12.bufferDeviceAddress || !f.features.shaderInt64) {   // (its shaders read the game's buffers by their addresses)
        logf("vk: upscaler: no buffer device addresses or 64-bit integers in shaders: camera motion alone");
        return false;
    }
    VkDescriptorSetLayoutBinding b[2]{};
    b[0] = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    b[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    li.bindingCount = 2, li.pBindings = b;
    VkDescriptorSetLayout set{};
    if (vkCreateDescriptorSetLayout(dev.device, &li, nullptr, &set) != VK_SUCCESS) return false;
    const VkPushConstantRange pr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(ActorPush)};
    VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pi.setLayoutCount = 1, pi.pSetLayouts = &set, pi.pushConstantRangeCount = 1, pi.pPushConstantRanges = &pr;
    if (vkCreatePipelineLayout(dev.device, &pi, nullptr, &s.actor_layout) != VK_SUCCESS) return false;
    IntelDriverGate gate;
    VkShaderModule m[2]{};
    const auto vert = BUILTIN_SPV(DLSS_ACTOR_VERT_SPV), frag = BUILTIN_SPV(DLSS_ACTOR_FRAG_SPV);
    const uint32_t* code[2] = {vert.code, frag.code};
    const size_t size[2] = {vert.size, frag.size};
    for (int i = 0; i < 2; i++) {
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize = size[i], mi.pCode = code[i];
        if (extern_guarded_shader_module(&mi, &m[i]) != VK_SUCCESS) return false;
    }
    VkPipelineShaderStageCreateInfo stages[2]{};
    for (int i = 0; i < 2; i++) {
        stages[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stages[i].stage = i ? VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_VERTEX_BIT;
        stages[i].module = m[i], stages[i].pName = "main";
    }
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL, rs.cullMode = VK_CULL_MODE_NONE, rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState ba{};
    ba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1, cb.pAttachments = &ba;
    const VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    ds.dynamicStateCount = 2, ds.pDynamicStates = dyn;
    const VkFormat format = VK_FORMAT_R16G16_SFLOAT;
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = 1, ri.pColorAttachmentFormats = &format;
    VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gi.pNext = &ri;
    gi.stageCount = 2, gi.pStages = stages;
    gi.pVertexInputState = &vi, gi.pInputAssemblyState = &ia, gi.pViewportState = &vp, gi.pRasterizationState = &rs;
    gi.pMultisampleState = &ms, gi.pColorBlendState = &cb, gi.pDynamicState = &ds, gi.layout = s.actor_layout;
    const bool ok = extern_guarded_graphics(VK_NULL_HANDLE, &gi, &s.actor) == VK_SUCCESS;
    for (VkShaderModule x : m) vkDestroyShaderModule(dev.device, x, nullptr);
    if (!ok) s.actor = VK_NULL_HANDLE, logf("vk: upscaler: the actor motion's pipeline was not made: camera motion alone");
    return ok;
}

/// A range of guest memory as this recording binds it, by its device address (the pools and their mirrors have them)
uint64_t device_address(const BufferRef& r) {
    if (!r) return 0;
    if (r.address) return r.address;   // (2026-12-02, BDA1: cached on Pool, skips vkGetBufferDeviceAddress)
    VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    da.buffer = r.buffer;
    const VkDeviceAddress base = vkGetBufferDeviceAddress(dev.device, &da);
    return base ? base + r.offset : 0;
}

constexpr uint64_t kPoseBytes = 4 << 20;   // (a pose buffer: 280 bones of 48 bytes are 13 KB a draw, 300 of them)

/// The skinned draws into the scene (cam's depth) with a pose of the frame before (the engine's last), drawn into the motion
/// image over the camera's motion. Each one's pose (bones and origin), as its draw read it (temporal_note_skinned_draw),
/// else copied on the GPU from where the game has it, goes into this frame's pose buffer, for this frame and the next.
/// before: the frame before's camera without its jitter. history:
/// the engine has the frame before. Returns the draws drawn
int actor_motion(VkCommandBuffer cmd, const Camera& cam, const float* projection, const float* before, uint32_t rw, uint32_t rh,
                 VkImageView dview, bool history) {
    State& s = st();
    s.faded_near_actor = false;
    struct Timed {
        State& s;
        int64_t t0 = prof_now();
        ~Timed() { s.actor_ns += prof_now() - t0; }
    } timed{s};
    std::vector<State::Skin> skins = std::move(s.skins);
    s.skins.clear();
    std::vector<State::Rigid> rigids = std::move(s.rigids);
    s.rigids.clear();
    s.reset_rigid_tab();
    const uint64_t rigid_now = texture_frame_no();
    // (2026-11-26, HK2, RX_VK_HEAP_KEEP2=1) the frame's list given back to s.skins once done with it (s.mu held, by
    // temporal_upscale, from here to then), so the next frame's draws fill the room it has: not a list grown again from nothing
    // by doubling, to ~260 KB, every frame (49.log: ~1.1 GB a run made and freed)
    struct GiveBack {
        State& s;
        std::vector<State::Skin>& v;
        ~GiveBack() {
            static const bool keep = [] { const char* e = getenv("RX_VK_HEAP_KEEP2"); return !e || atoi(e) != 0; }();   // (on since 50.log)
            if (keep && s.skins.empty() && s.skins.capacity() < v.capacity()) v.clear(), s.skins.swap(v);
        }
    } give_back{s, skins};
    struct RigidKeep {
        State& s;
        std::vector<State::Rigid>& v;
        uint64_t frame;
        ~RigidKeep() {
            s.prev_rigids.swap(v);
            s.prev_rigids_frame = frame;
            static const bool keep = [] { const char* e = getenv("RX_VK_HEAP_KEEP2"); return !e || atoi(e) != 0; }();
            if (keep && s.rigids.empty() && s.rigids.capacity() < v.capacity()) v.clear(), s.rigids.swap(v);
        }
    } rigid_keep{s, rigids, rigid_now};
    s.prev_poses.swap(s.poses);
    s.poses.clear();
    auto& old = s.prev_poses;
    static const bool off = env_switch("RX_VK_DLSS_ACTORS") == 0;
    if (off || (skins.empty() && rigids.empty()) || !make_actor_pipeline()) {
        s.prev_pose_bytes.swap(s.pose_bytes);
        return 0;
    }
    for (auto& b : s.pose_buffers)
        if (!b.buffer) {
            if (!create_device_buffer(kPoseBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                      b.buffer, b.memory))
                return b = {}, 0;
            b.address = device_address({b.buffer, 0, kPoseBytes, 0});
        }
    const uint64_t now = texture_frame_no();
    const State::PoseBuffer& here = s.pose_buffers[s.pose_at];
    const State::PoseBuffer& there = s.pose_buffers[s.pose_at ^ 1];
    static const uint32_t tolerance = env_switch("RX_VK_DLSS_ACTOR_TOL") >= 0 ? (uint32_t)env_switch("RX_VK_DLSS_ACTOR_TOL") : 64;
    static const bool skip_still = env_switch("RX_VK_DLSS_ACTOR_SKIP_STILL") != 0;   // (ACT5: skip GPU draw when pose bytes are bit-identical)
    auto& draws = s.scratch_draws;
    auto& counts = s.scratch_counts;
    auto& staged = s.scratch_staged;
    draws.clear(), counts.clear(), staged.clear();
    // (the poses read at the draws go through a host-visible stage, copied into the pose buffer in one go after the loop: the
    // GPU's order as the copies from the game's memory had it, and no write into a buffer a frame in flight still reads)
    State::Upload& stage = s.pose_stages[s.pose_stage_at];
    s.pose_stage_at = (s.pose_stage_at + 1) % (int)(sizeof s.pose_stages / sizeof s.pose_stages[0]);
    const bool any_read = !rigids.empty() ||
        std::any_of(skins.begin(), skins.end(), [](const State::Skin& k) { return k.pose != State::Skin::kNoPose; });
    if (any_read && !stage.buffer &&
        !create_buffer_cached(kPoseBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, stage.buffer, stage.memory, &stage.map))
        stage = {};
    // (which of the frame before's draws each of this frame's is. A draw with its pose read at the draw pairs by place (its
    // origin plus its bones' mean translation: dlss_actor::place_of): all copies of its model at once, the nearest pairs
    // first, or by draw order where that is as good, never further apart than the reach: dlss_actor::pair_by_place. Else
    // the same n-th draw of the model as before.
    // The reach is a speed, RX_VK_DLSS_ACTOR_REACH world units a second (default 60), times the time between the two poses,
    // that time taken as 1/60 s at the least and 1/30 s at the most. It holds for a model drawn once (Link, Epona, a boss) too,
    // since a lone copy can be another one (a Gossip Stone drawn by the other model the frame before: this model's only
    // copy then is the next stone, 2.3 away), so it must not refuse an actor that really moved: as a distance a frame, a
    // hitch or a low base frame rate (frame generation from 30 fps) took actors past it and they lost their motion for that
    // frame, ghosting the ones that move most. 60 a second is 1 a frame at 60 fps, and some ten times a running Link (about
    // 6 a second). The 1/30 s keeps the reach (2 at the default) under the stones' 2.3 after any gap: past it, draw order,
    // which wins whenever it pairs more copies, pairs a whole row with its neighbours (each stone's frame before the next
    // one's, once a stone changes model), and a lone stone takes its neighbour. The cost: across a gap longer than 1/30 s (a
    // hitch, a base under 30 fps) an actor that moved more than 2 units keeps only the camera's motion for that frame)
    static const float speed = [] {
        const char* e = getenv("RX_VK_DLSS_ACTOR_REACH");
        if (!e || !*e) return 60.0f;
        char* end = nullptr;
        const float v = strtof(e, &end);
        const bool ok = end != e && !*end && std::isfinite(v) && v >= 0.0f;
        logf("vk: actor motion: copies of a model pair within %g world units a second (RX_VK_DLSS_ACTOR_REACH=%s%s)",
             ok ? (double)v : 60.0, e, ok ? "" : ": not a number of 0 or more, so the default");
        return ok ? v : 60.0f;
    }();
    const std::chrono::steady_clock::time_point taken = std::chrono::steady_clock::now();
    const double between = s.poses_time == std::chrono::steady_clock::time_point{}
                               ? 1.0 / 60.0
                               : std::chrono::duration<double>(taken - s.poses_time).count();
    s.poses_time = taken;
    const float reach = speed * (float)std::clamp(between, 1.0 / 60.0, 1.0 / 30.0);
    const auto read_at_draw = [&](const State::Skin& k) {
        return k.pose != State::Skin::kNoPose && stage.map && (size_t)k.pose + 16 + (size_t)k.nbones * 48 <= s.pose_bytes.size();
    };
    auto& models = s.scratch_models;
    if (models.size() > 256) models.clear();
    else
        for (auto& [mk, c] : models) c.now.clear(), c.then.clear(), c.skin.clear(), c.key.clear();
    for (const auto& [key, p] : old)
        if (p.placed) {
            State::ActorCopies& c = models[key >> 8];
            c.then.push_back({{p.place[0], p.place[1], p.place[2]}, (int)(key & 0xff)});
            c.key.push_back(key);
        }
    auto& places = s.scratch_places;
    places.assign(skins.size() * 3, 0.0f);
    // (2026-12-07, G10, RX_VK_DLSS_FADED_LINK=1) Detect near-camera alpha-blended skinned actors (faded Link in crawlspaces)
    // so FSR 3.1 FI engages full FI_NEAR_GUARD / FI_OF_GUARD only on faded crawlspace frames while keeping G9 crisp on opaque Link.
    static const bool faded_link_on = env_switch("RX_VK_DLSS_FADED_LINK") != 0;
    float cam_pos[3]{}, cam_fwd[3]{};
    bool have_cam_pos = false;
    if (faded_link_on && projection) {
        float cur_unjit[16];
        std::memcpy(cur_unjit, cam.current, sizeof cur_unjit);
        dlss_math::unjitter(cur_unjit, cam.jitter);
        have_cam_pos = dlss_math::extract_camera_pose(cur_unjit, projection, cam_pos, cam_fwd);
    }
    for (size_t i = 0; i < skins.size(); i++) {
        const State::Skin& k = skins[i];
        if (k.k.depth != cam.depth || !read_at_draw(k)) continue;
        float* place = &places[i * 3];
        dlss_actor::place_of(s.pose_bytes.data() + k.pose, k.nbones, place);
        if (have_cam_pos && k.k.blended) {
            const float dx = place[0] - cam_pos[0], dy = place[1] - cam_pos[1], dz = place[2] - cam_pos[2];
            if (dx * dx + dy * dy + dz * dz < 1.8f * 1.8f) {
                s.faded_near_actor = true;
                if (!s.faded_near_told) {
                    s.faded_near_told = true;
                    logf("vk: actor motion: detected near-camera blended skinned actor (dist %.2f m, prog %016llx; G10, RX_VK_DLSS_FADED_LINK=1)",
                         std::sqrt(dx * dx + dy * dy + dz * dz), (unsigned long long)k.k.program);
                }
            }
        }
        State::ActorCopies& c = models[k.key >> 8];
        c.now.push_back({{place[0], place[1], place[2]}, (int)(k.key & 0xff)});
        c.skin.push_back(i);
    }
    auto& pair_key = s.scratch_pair_key;
    auto& paired = s.scratch_paired;
    auto& taken_by_place = s.scratch_taken;
    pair_key.assign(skins.size(), 0);
    paired.assign(skins.size(), 0);
    taken_by_place.clear();
    for (const auto& [model, c] : models) {
        if (c.now.empty() || c.then.empty()) continue;
        const std::vector<int> pairs = dlss_actor::pair_by_place(c.now, c.then, reach);
        for (size_t a = 0; a < pairs.size(); a++)
            if (pairs[a] >= 0)
                pair_key[c.skin[a]] = c.key[pairs[a]], paired[c.skin[a]] = 1, taken_by_place.insert(c.key[pairs[a]]);
    }
    const bool diag = [] { static const bool on = env_switch("RX_VK_DLSS_ACTOR_DIAG") > 0; return on; }();
    static bool diag_done = false;
    bool diag_frame = false;
    if (diag && !diag_done && history && s.actor_frames >= 30 && !skins.empty()) {
        diag_frame = true;
        diag_done = true;
        logf("vk: actor-diag f%llu BEGIN skins=%zu reach=%.3f tol=%u", (unsigned long long)now, skins.size(),
             (double)reach, tolerance);
    }
    uint32_t at = 0;
    for (size_t i = 0; i < skins.size(); i++) {
        const State::Skin& k = skins[i];
        if (k.k.depth != cam.depth) continue;
        const uint32_t bytes = 16 + k.nbones * 48;
        if (at + bytes > kPoseBytes) {
            if (diag_frame)
                logf("vk: actor-diag f%llu prog=%016llx n=%d bsz=%llu SKIP pose_buf_full (at=%u bytes=%u)",
                     (unsigned long long)now, (unsigned long long)k.k.program, k.k.count,
                     (unsigned long long)k.k.bones_size, at, bytes);
            break;
        }
        const bool placed = read_at_draw(k);
        const float* place = &places[i * 3];
        if (placed) {
            std::memcpy((uint8_t*)stage.map + at, s.pose_bytes.data() + k.pose, bytes);
            if (!staged.empty() && staged.back().srcOffset + staged.back().size == at &&
                staged.back().dstOffset + staged.back().size == at)
                staged.back().size += bytes;
            else
                staged.push_back({at, at, bytes});
            s.poses_read++;
        } else {
            // (this frame's pose, from where the game has it now: its bones, then its origin at the object's 0x40)
            const BufferRef bones = gpu_buffer_bind(k.k.bones, (uint64_t)k.nbones * 48, false);
            const BufferRef origin = gpu_buffer_bind(k.k.object + 0x40, 12, false);
            if (!bones || !origin) {
                if (diag_frame)
                    logf("vk: actor-diag f%llu prog=%016llx n=%d bsz=%llu SKIP bind_bones_origin",
                         (unsigned long long)now, (unsigned long long)k.k.program, k.k.count,
                         (unsigned long long)k.k.bones_size);
                s.actor_skipped++;
                continue;
            }
            const VkBufferCopy c0{origin.offset, at, 12}, c1{bones.offset, at + 16, (uint64_t)k.nbones * 48};
            vkCmdCopyBuffer(cmd, origin.buffer, here.buffer, 1, &c0);
            vkCmdCopyBuffer(cmd, bones.buffer, here.buffer, 1, &c1);
            s.poses_copied++;
        }
        State::Pose& kept = s.poses[k.key];
        kept = {at, k.nbones, placed ? k.pose : State::Skin::kNoPose, now, placed, {place[0], place[1], place[2]}};
        const uint32_t mine = at;
        at += (bytes + 15) & ~15u;
        // (the frame before's draw it pairs with: by place (above) when that frame's copies of its model were read at their
        // draws too, else its n-th, as before, unless that one is already another draw's by place)
        auto it = old.end();
        const auto m = placed ? models.find(k.key >> 8) : models.end();
        if (m == models.end() || m->second.then.empty()) {
            if (!taken_by_place.count(k.key)) it = old.find(k.key);
        } else if (paired[i]) {
            it = old.find(pair_key[i]);
        }
        if (!history || it == old.end() || it->second.frame != s.last_frame || it->second.nbones != k.nbones) {
            if (diag_frame)
                logf("vk: actor-diag f%llu prog=%016llx n=%d bv=%d bsz=%llu SKIP pair(hist=%d found=%d lf=%llu nb=%u/%u)",
                     (unsigned long long)now, (unsigned long long)k.k.program, k.k.count, k.k.base_vertex,
                     (unsigned long long)k.k.bones_size, history ? 1 : 0, it != old.end() ? 1 : 0,
                     (unsigned long long)(it != old.end() ? it->second.frame : 0), k.nbones,
                     it != old.end() ? it->second.nbones : 0);
            s.actor_skipped++;
            continue;
        }
        // (2026-12-02, ACT5) When an actor's origin and every bone matrix are bit-for-bit identical to last frame's paired pose,
        // its world position did not change, so its screen-space motion vector is mathematically identical to the camera pass's
        // already in s.motion. Pose is still stored in `here` + `s.poses` so motion resumes on the exact frame it moves.
        if (skip_still && !diag_frame && placed && it->second.placed && it->second.pose_off != State::Skin::kNoPose &&
            (size_t)it->second.pose_off + bytes <= s.prev_pose_bytes.size() &&
            std::memcmp(s.pose_bytes.data() + k.pose, s.prev_pose_bytes.data() + it->second.pose_off, bytes) == 0) {
            s.actor_still_skipped++;
            continue;
        }
        // (the vertices and indices where the game has them: its buffers as this recording binds them)
        const uint64_t va = device_address(gpu_buffer_bind(k.k.vbuf, k.k.vsize, false));
        const uint64_t ia = device_address(gpu_buffer_bind(k.k.ibuf, (uint64_t)k.k.count << k.k.itype, false));
        if (!va || !ia || va % 4 || k.k.count <= 0 || k.k.itype < 0 || k.k.itype > 2) {
            if (diag_frame)
                logf("vk: actor-diag f%llu prog=%016llx n=%d bv=%d bsz=%llu SKIP va_ia(va=%llx ia=%llx it=%d)",
                     (unsigned long long)now, (unsigned long long)k.k.program, k.k.count, k.k.base_vertex,
                     (unsigned long long)k.k.bones_size, (unsigned long long)va, (unsigned long long)ia, k.k.itype);
            s.actor_skipped++;
            continue;
        }
        if (diag_frame) {
            float o0[3]{};
            if (placed) std::memcpy(o0, s.pose_bytes.data() + k.pose, 12);
            // CPU-skin 32 sampled vertices using the exact dlss_actor.vert math to see where this draw lands on screen
            int vis = 0, bad_vi = 0, samp_n = 0;
            float nx_lo = 1e9f, nx_hi = -1e9f, ny_lo = 1e9f, ny_hi = -1e9f, z_lo = 1e9f, z_hi = -1e9f;
            float ws_lo = 1e9f, ws_hi = -1e9f;
            double mvx_sum = 0.0, mvy_sum = 0.0;
            int mv_cnt = 0;
            const bool detail = (k.k.program == 0xe56b2a466be24f0full || k.k.program == 0x22412f4b555c8582ull ||
                                 k.k.count >= 20000);
            auto f16_to_f32 = [](uint16_t h) -> float {
                const uint32_t sign = (uint32_t)(h >> 15) << 31;
                const uint32_t exp = (h >> 10) & 0x1fu, mant = h & 0x3ffu;
                uint32_t bits = 0;
                if (exp == 0) {
                    if (mant) {
                        float v = std::ldexp((float)mant, -24);
                        return sign ? -v : v;
                    }
                    bits = sign;
                } else if (exp == 31) {
                    bits = sign | 0x7f800000u | (mant << 13);
                } else {
                    bits = sign | ((exp + 112u) << 23) | (mant << 13);
                }
                float r;
                std::memcpy(&r, &bits, 4);
                return r;
            };
            auto mul4 = [](const float m[16], const float p[4], float out[4]) {
                for (int r = 0; r < 4; r++)
                    out[r] = m[r * 4 + 0] * p[0] + m[r * 4 + 1] * p[1] + m[r * 4 + 2] * p[2] + m[r * 4 + 3] * p[3];
            };
            const uint32_t vcnt = (uint32_t)std::min<uint64_t>(k.k.vsize / k.k.stride, UINT32_MAX);
            const int isz = 1 << k.k.itype;
            const int step = std::max(1, k.k.count / 32);
            const uint8_t* pbytes = placed ? (s.pose_bytes.data() + k.pose) : nullptr;
            uint8_t vraw[256]{};
            for (int si = 0; si < k.k.count && samp_n < 32; si += step, samp_n++) {
                uint32_t idx_val = 0;
                if (!memory_read_as_submitted(k.k.ibuf + (uint64_t)si * isz, &idx_val, isz)) continue;
                const int vi = k.k.base_vertex + (int)idx_val;
                if (vi < 0 || (uint32_t)vi >= vcnt || k.k.stride > sizeof vraw) { bad_vi++; continue; }
                if (!memory_read_as_submitted(k.k.vbuf + (uint64_t)(uint32_t)vi * k.k.stride, vraw, k.k.stride)) continue;
                float lp[4] = {0, 0, 0, 1};
                if (k.k.formats & dlss_actor::kHalfPosition) {
                    uint16_t h[3];
                    std::memcpy(h, vraw + k.k.pos, 6);
                    lp[0] = f16_to_f32(h[0]), lp[1] = f16_to_f32(h[1]), lp[2] = f16_to_f32(h[2]);
                } else {
                    std::memcpy(lp, vraw + k.k.pos, 12);
                }
                float wpos[3] = {0, 0, 0}, wsum = 0.0f;
                uint32_t jj[8]{};
                float ww[8]{};
                int inf = 0;
                for (int set = 0; set < k.k.sets; set++) {
                    const int ninf = (k.k.formats & (dlss_actor::kSingle << set)) ? 1
                                   : (k.k.formats & (dlss_actor::kPair << set))   ? 2
                                   : (k.k.formats & (dlss_actor::kTriple << set)) ? 3
                                                                                  : 4;
                    const bool bj = (k.k.formats & (dlss_actor::kByteJoints << set)) != 0;
                    const bool nw = (k.k.formats & (dlss_actor::kNoWeight << set)) != 0;
                    for (int j = 0; j < ninf; j++) {
                        uint32_t joint = 0;
                        if (bj) joint = vraw[k.k.joints[set] + j];
                        else std::memcpy(&joint, vraw + k.k.joints[set] + 2 * j, 2);
                        const float wt = nw ? 1.0f : (float)vraw[k.k.weights[set] + j] / 255.0f;
                        if (inf < 8) jj[inf] = joint, ww[inf] = wt, inf++;
                        wsum += wt;
                        if (pbytes && wt > 0.0f && joint < k.nbones) {
                            float bm[12];
                            std::memcpy(bm, pbytes + 16 + (size_t)joint * 48, 48);
                            wpos[0] += wt * (bm[0] * lp[0] + bm[1] * lp[1] + bm[2] * lp[2] + bm[3]);
                            wpos[1] += wt * (bm[4] * lp[0] + bm[5] * lp[1] + bm[6] * lp[2] + bm[7]);
                            wpos[2] += wt * (bm[8] * lp[0] + bm[9] * lp[1] + bm[10] * lp[2] + bm[11]);
                        }
                    }
                }
                if ((k.k.formats & dlss_actor::kNormWeight) && wsum > 1e-4f) {
                    wpos[0] /= wsum, wpos[1] /= wsum, wpos[2] /= wsum;
                    wsum = 1.0f;
                }
                ws_lo = std::min(ws_lo, wsum), ws_hi = std::max(ws_hi, wsum);
                const float wp4[4] = {wpos[0] + o0[0], wpos[1] + o0[1], wpos[2] + o0[2], 1.0f};
                float clip[4]{}, bclip[4]{};
                mul4(cam.current, wp4, clip);
                mul4(before, wp4, bclip);
                if (clip[3] > 1e-6f) {
                    const float nx = clip[0] / clip[3], ny = -clip[1] / clip[3];
                    const float nz = (clip[2] + clip[3]) * 0.5f / clip[3];
                    nx_lo = std::min(nx_lo, nx), nx_hi = std::max(nx_hi, nx);
                    ny_lo = std::min(ny_lo, ny), ny_hi = std::max(ny_hi, ny);
                    z_lo = std::min(z_lo, nz), z_hi = std::max(z_hi, nz);
                    if (nx >= -1.0f && nx <= 1.0f && ny >= -1.0f && ny <= 1.0f && nz >= 0.0f && nz <= 1.0f) vis++;
                    if (bclip[3] > 1e-6f) {
                        const float nowx = clip[0] / clip[3] - cam.jitter[0], nowy = clip[1] / clip[3] - cam.jitter[1];
                        const float thx = bclip[0] / bclip[3], thy = bclip[1] / bclip[3];
                        mvx_sum += (thx - nowx) * 0.5 * rw, mvy_sum += (nowy - thy) * 0.5 * rh, mv_cnt++;
                    }
                }
                if (detail && samp_n < 3) {
                    float va12[4]{};
                    if (k.k.stride >= 20) {
                        uint16_t h12[4];
                        std::memcpy(h12, vraw + 12, 8);
                        for (int c = 0; c < 4; c++) va12[c] = f16_to_f32(h12[c]);
                    }
                    logf("vk: actor-diag   v[%d] vi=%d lp=(%.3f,%.3f,%.3f) va12=(%.3f,%.3f,%.3f,%.3f) j=(%u,%u,%u,%u,%u) w=(%.2f,%.2f,%.2f,%.2f,%.2f) wp=(%.2f,%.2f,%.2f) clip=(%.2f,%.2f,%.2f,%.2f)",
                         samp_n, vi, lp[0], lp[1], lp[2], va12[0], va12[1], va12[2], va12[3],
                         jj[0], jj[1], jj[2], jj[3], jj[4], ww[0], ww[1], ww[2], ww[3], ww[4],
                         wp4[0], wp4[1], wp4[2], clip[0], clip[1], clip[2], clip[3]);
                }
            }
            if (detail) {
                float u1f[24]{};
                if (memory_read_as_submitted(k.k.object, u1f, sizeof u1f))
                    logf("vk: actor-diag   u1=%llx f0..15: (%.2f,%.2f,%.2f,%.2f) (%.2f,%.2f,%.2f,%.2f) (%.2f,%.2f,%.2f,%.2f) (%.2f,%.2f,%.2f,%.2f) o=(%.2f,%.2f,%.2f,%.2f)",
                         (unsigned long long)k.k.object, u1f[0], u1f[1], u1f[2], u1f[3], u1f[4], u1f[5], u1f[6], u1f[7],
                         u1f[8], u1f[9], u1f[10], u1f[11], u1f[12], u1f[13], u1f[14], u1f[15],
                         u1f[16], u1f[17], u1f[18], u1f[19]);
            }
            logf("vk: actor-diag f%llu DRAW prog=%016llx n=%d bv=%d bsz=%llu nb=%u vis=%d/%d bad=%d ndcX=[%.2f..%.2f] ndcY=[%.2f..%.2f] z=[%.4f..%.4f] ws=[%.2f..%.2f] mv=(%.1f,%.1f) plc=(%.2f,%.2f,%.2f)",
                 (unsigned long long)now, (unsigned long long)k.k.program, k.k.count, k.k.base_vertex,
                 (unsigned long long)k.k.bones_size, k.nbones, vis, samp_n, bad_vi,
                 nx_lo < 1e8f ? nx_lo : 0.0f, nx_hi > -1e8f ? nx_hi : 0.0f,
                 ny_lo < 1e8f ? ny_lo : 0.0f, ny_hi > -1e8f ? ny_hi : 0.0f,
                 z_lo < 1e8f ? z_lo : 0.0f, z_hi > -1e8f ? z_hi : 0.0f,
                 ws_lo < 1e8f ? ws_lo : 0.0f, ws_hi > -1e8f ? ws_hi : 0.0f,
                 mv_cnt ? mvx_sum / mv_cnt : 0.0, mv_cnt ? mvy_sum / mv_cnt : 0.0,
                 place[0], place[1], place[2]);
        }
        ActorPush a{};
        a.vertices = va, a.count = (uint32_t)std::min<uint64_t>(k.k.vsize / k.k.stride, UINT32_MAX);
        dlss_actor::index_start(ia, k.k.itype, &a.indices, &a.first);
        a.origins[0] = here.address + mine, a.origins[1] = there.address + it->second.at;
        a.bones[0] = a.origins[0] + 16, a.bones[1] = a.origins[1] + 16;
        a.nbones = k.nbones;
        a.itype = (uint32_t)k.k.itype, a.base_vertex = k.k.base_vertex;
        a.stride = k.k.stride / 4, a.pos = k.k.pos, a.sets = (uint32_t)k.k.sets;
        for (int n = 0; n < 2; n++) a.joints[n] = k.k.joints[n], a.weights[n] = k.k.weights[n];
        a.formats = k.k.formats;
        a.tolerance = tolerance;
        draws.push_back(a);
        counts.push_back((uint32_t)k.k.count);
    }
    // (2026-12-02, ACT6) Moving 0-bone rigid props (held rocks/pots, thrown props, crates, doors, platforms):
    // Pass 1 filters out stationary scenery bit-for-bit in O(1) via s.rigid_prev_* (0 staging bytes, 0 GPU draws).
    // Pass 2 pairs only the ~1-20 rigids that moved against unmatched prev_rigids of the same model via pair_by_place,
    // stages both now (64 B) and then (64 B) into here.buffer, and emits kRigid actor motion draws.
    if (history && s.prev_rigids_frame == s.last_frame && !rigids.empty() && !s.prev_rigids.empty() && stage.map) {
        s.reset_rigid_prev_tab();
        const uint32_t rmask = State::kRigidTab - 1, rgen = s.rigid_prev_gen_val;
        const size_t nprev = std::min<size_t>(s.prev_rigids.size(), 2048);
        for (size_t j = 0; j < nprev; j++) {
            uint32_t slot = (uint32_t)s.prev_rigids[j].pose_hash & rmask;
            for (uint32_t probe = 0; probe < State::kRigidTab; probe++, slot = (slot + 1) & rmask) {
                if (s.rigid_prev_gen[slot] != rgen) {
                    s.rigid_prev_gen[slot] = rgen;
                    s.rigid_prev_hash[slot] = s.prev_rigids[j].pose_hash;
                    s.rigid_prev_idx[slot] = (uint16_t)j;
                    break;
                }
            }
        }
        auto& now_done = s.scratch_rigid_done;
        auto& prev_used = s.scratch_rigid_used;
        now_done.assign(rigids.size(), 0);
        prev_used.assign(nprev, 0);
        size_t r_still = 0, r_moving = 0, r_drawn = 0;
        for (size_t i = 0; i < rigids.size(); i++) {
            const State::Rigid& rn = rigids[i];
            if (rn.k.depth != cam.depth) {
                now_done[i] = 1;
                continue;
            }
            uint32_t slot = (uint32_t)rn.pose_hash & rmask;
            for (uint32_t probe = 0; probe < State::kRigidTab; probe++, slot = (slot + 1) & rmask) {
                if (s.rigid_prev_gen[slot] != rgen) break;
                if (s.rigid_prev_hash[slot] != rn.pose_hash) continue;
                const size_t j = s.rigid_prev_idx[slot];
                if (prev_used[j]) continue;
                const State::Rigid& rp = s.prev_rigids[j];
                if (rp.model == rn.model && std::memcmp(rp.pose, rn.pose, 64) == 0) {
                    now_done[i] = 1;
                    prev_used[j] = 1;
                    r_still++;
                    break;
                }
            }
        }
        s.actor_rigid_still += r_still;
        auto& rmodels = s.scratch_rigid_models;
        if (rmodels.size() > 128) rmodels.clear();
        else
            for (auto& [mk, c] : rmodels) c.now.clear(), c.then.clear(), c.skin.clear(), c.key.clear();
        for (size_t i = 0; i < rigids.size(); i++) {
            if (now_done[i]) continue;
            r_moving++;
            State::ActorCopies& c = rmodels[rigids[i].model];
            const int nth = (int)c.now.size();
            c.now.push_back({{rigids[i].place[0], rigids[i].place[1], rigids[i].place[2]}, nth});
            c.skin.push_back(i);
        }
        if (r_moving > 0) {
            for (size_t j = 0; j < nprev; j++) {
                if (prev_used[j]) continue;
                auto it = rmodels.find(s.prev_rigids[j].model);
                if (it == rmodels.end()) continue;
                State::ActorCopies& c = it->second;
                const int nth = (int)c.then.size();
                c.then.push_back({{s.prev_rigids[j].place[0], s.prev_rigids[j].place[1], s.prev_rigids[j].place[2]}, nth});
                c.key.push_back((uint64_t)j);
            }
            // (2026-12-02, ACT6b) Guard against false cross-pairing between adjacent static scenery copies (e.g. Kokiri
            // boulder clusters where RX_VK_OCC_QUERIES=1 / frustum / LOD drops one rock for 1 frame and pairs it with
            // its neighbor 1.2 m away -> 40-px tear across the static boulder in rocks.log / 22-51-41.mp4 frame 344):
            // 1) Tight rigid reach (default 0.85 world units/frame = 25.5 u/s at 30 fps; ~4x Link's run speed, below boulder spacing).
            // 2) Scale invariance (<=1% multi-copy, <=2% lone) + rotation continuity (dot >= 0.90 multi-copy / 0.85 lone on all 3 axes).
            // 3) 2-frame continuous motion gate for multi-copy models (blocks every 1-frame culling/LOD swap even between identical clones).
            static const float rigid_reach_cap = [] {
                const char* e = getenv("RX_VK_DLSS_ACTOR_RIGID_REACH");
                if (!e || !*e) return 0.85f;
                const float v = (float)atof(e);
                return (std::isfinite(v) && v > 0.0f) ? v : 0.85f;
            }();
            const float rigid_reach = std::min(reach, rigid_reach_cap);
            for (const auto& [mk, c] : rmodels) {
                if (c.now.empty() || c.then.empty() || c.now.size() > 64 || c.then.size() > 64) continue;
                size_t total_copies = 0;
                for (size_t i = 0; i < rigids.size(); i++)
                    if (rigids[i].model == mk && rigids[i].k.depth == cam.depth) total_copies++;
                const bool multi = total_copies > 1;
                const float max_scale_diff = multi ? 0.01f : 0.02f;
                const float min_axis_dot = multi ? 0.90f : 0.85f;
                const std::vector<int> pairs = dlss_actor::pair_by_place(c.now, c.then, rigid_reach);
                for (size_t a = 0; a < pairs.size(); a++) {
                    if (pairs[a] < 0) continue;
                    State::Rigid& rn = rigids[c.skin[a]];
                    const State::Rigid& rp = s.prev_rigids[(size_t)c.key[(size_t)pairs[a]]];
                    if (std::memcmp(rn.pose, rp.pose, 64) == 0) continue;
                    float mn[12], mp[12];
                    std::memcpy(mn, rn.pose + 16, sizeof mn);
                    std::memcpy(mp, rp.pose + 16, sizeof mp);
                    bool rigid_ok = true;
                    float min_dot = 1.0f;
                    for (int row = 0; row < 3; row++) {
                        const float* a3 = mn + row * 4;
                        const float* b3 = mp + row * 4;
                        const float ln = std::sqrt(a3[0] * a3[0] + a3[1] * a3[1] + a3[2] * a3[2]);
                        const float lp = std::sqrt(b3[0] * b3[0] + b3[1] * b3[1] + b3[2] * b3[2]);
                        const float hi = std::max(ln, lp);
                        if (!(hi > 1e-4f) || std::fabs(ln - lp) > max_scale_diff * hi) {
                            rigid_ok = false;
                            break;
                        }
                        const float dot = (a3[0] * b3[0] + a3[1] * b3[1] + a3[2] * b3[2]) / (ln * lp);
                        if (!(dot >= min_axis_dot)) {
                            rigid_ok = false;
                            break;
                        }
                        min_dot = std::min(min_dot, dot);
                    }
                    if (!rigid_ok) continue;
                    const float dx = rn.place[0] - rp.place[0], dy = rn.place[1] - rp.place[1], dz = rn.place[2] - rp.place[2];
                    const float dist2 = dx * dx + dy * dy + dz * dz;
                    if (dist2 < 1e-6f && (1.0f - min_dot) < 1e-5f) continue;   // (ignore 1-ULP static float jitter)
                    rn.moving = true;
                    if (multi && !rp.moving) continue;   // (multi-copy model: require 2 consecutive frames of motion)
                    if (at + 128 > kPoseBytes) break;
                    const uint64_t va = device_address(gpu_buffer_bind(rn.k.vbuf, rn.k.vsize, false));
                    const uint64_t ia = device_address(gpu_buffer_bind(rn.k.ibuf, (uint64_t)rn.k.count << rn.k.itype, false));
                    if (!va || !ia || va % 4 || rn.k.count <= 0 || rn.k.itype < 0 || rn.k.itype > 2) continue;
                    std::memcpy((uint8_t*)stage.map + at, rn.pose, 64);
                    std::memcpy((uint8_t*)stage.map + at + 64, rp.pose, 64);
                    if (!staged.empty() && staged.back().srcOffset + staged.back().size == at &&
                        staged.back().dstOffset + staged.back().size == at)
                        staged.back().size += 128;
                    else
                        staged.push_back({at, at, 128});
                    ActorPush ap{};
                    ap.vertices = va;
                    ap.count = (uint32_t)std::min<uint64_t>(rn.k.vsize / rn.k.stride, UINT32_MAX);
                    dlss_actor::index_start(ia, rn.k.itype, &ap.indices, &ap.first);
                    ap.origins[0] = here.address + at;
                    ap.bones[0] = here.address + at + 16;
                    ap.origins[1] = here.address + at + 64;
                    ap.bones[1] = here.address + at + 80;
                    ap.nbones = 1;
                    ap.itype = (uint32_t)rn.k.itype;
                    ap.base_vertex = rn.k.base_vertex;
                    ap.stride = rn.k.stride / 4;
                    ap.pos = rn.k.pos;
                    ap.sets = 0;
                    ap.formats = rn.k.formats;
                    ap.tolerance = tolerance;
                    draws.push_back(ap);
                    counts.push_back((uint32_t)rn.k.count);
                    at += 128;
                    r_drawn++;
                    s.actor_rigid_draws++;
                }
            }
        }
        if (diag_frame)
            logf("vk: actor-diag f%llu RIGID total=%zu still=%zu moving=%zu drawn=%zu",
                 (unsigned long long)now, rigids.size(), r_still, r_moving, r_drawn);
    }
    if (!staged.empty()) {
        flush_mapped(stage.memory, at);
        vkCmdCopyBuffer(cmd, stage.buffer, here.buffer, (uint32_t)staged.size(), staged.data());
    }
    s.prev_pose_bytes.swap(s.pose_bytes);   // (ACT5: retain this frame's pose bytes for next frame's still-actor check)
    s.pose_at ^= 1;
    if (draws.empty()) {
        s.actor_frames++;
        return 0;
    }
    // (the cameras: this frame's as drawn, the frame before's without its jitter, the jitter, the render size)
    State::Upload& u = s.uploads[s.upload_at];
    s.upload_at = (s.upload_at + 1) % (int)(sizeof s.uploads / sizeof s.uploads[0]);
    if (!u.buffer && !create_buffer_cached(dlss_actor::kHeadWords * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, u.buffer, u.memory, &u.map))
        return u = {}, 0;
    float* head = (float*)u.map;
    std::memcpy(head, cam.current, 64);
    std::memcpy(head + 16, before, 64);
    head[32] = cam.jitter[0], head[33] = cam.jitter[1], head[34] = (float)rw, head[35] = (float)rh;
    flush_mapped(u.memory, dlss_actor::kHeadWords * 4);
    {   // (ACT2: targeted pose-copy barrier; temporal_upscale already flushed s.motion before calling actor_motion)
        VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        b.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        b.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.memoryBarrierCount = 1, di.pMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cmd, &di);
    }
    texture_transition_layout(cmd, cam.depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);   // (DS1: none with the switch off)
    VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    ca.imageView = s.motion.view, ca.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, {rw, rh}}, ri.layerCount = 1, ri.colorAttachmentCount = 1, ri.pColorAttachments = &ca;
    vkCmdBeginRendering(cmd, &ri);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s.actor);
    const VkViewport viewport{0, 0, (float)rw, (float)rh, 0.0f, 1.0f};
    const VkRect2D scissor{{0, 0}, {rw, rh}};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    const VkDescriptorBufferInfo bi{u.buffer, 0, dlss_actor::kHeadWords * 4};
    const VkDescriptorImageInfo ii{s.point, dview, ds_layout(cam.depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL)};
    VkWriteDescriptorSet w[2]{{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
    w[0].dstBinding = 0, w[0].descriptorCount = 1, w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, w[0].pBufferInfo = &bi;
    w[1].dstBinding = 1, w[1].descriptorCount = 1, w[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w[1].pImageInfo = &ii;
    vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s.actor_layout, 0, 2, w);
    for (size_t i = 0; i < draws.size(); i++) {   // (vertex i of a draw is its i-th index)
        vkCmdPushConstants(cmd, s.actor_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof draws[i], &draws[i]);
        vkCmdDraw(cmd, counts[i], 1, 0, 0);
    }
    vkCmdEndRendering(cmd);
    s.actor_draws += draws.size(), s.actor_frames++;
    return (int)draws.size();
}

/// (2026-12-07, G1/G11, RX_VK_DLSS_PARTICLES=1) Pairs this frame's nn::vfx (c13+c14) scene particles against the previous
/// frame's by persistent (program, pidx, spawn_time) ID + world proximity, projects screen ellipses + motion vectors + raw
/// depths, and dispatches tile-culled ptcl_motion.comp to stamp true 60 fps particle motion & depth.
int ptcl_motion(VkCommandBuffer cmd, const Camera& cam, const float* projection, const float* before, uint32_t rw, uint32_t rh,
                const Texture* in, VkImageView in_view, bool history, bool fsr_flip) {
    static const bool on = env_switch("RX_VK_DLSS_PARTICLES") > 0;
    if (!on) return 0;
    State& s = st();
    const uint64_t now = texture_frame_no();
    std::vector<State::Ptcl> cur = std::move(s.ptcls);
    s.ptcls.clear();
    struct PtclKeep {
        State& s;
        std::vector<State::Ptcl>& v;
        uint64_t frame;
        ~PtclKeep() {
            s.prev_ptcls.swap(v);
            s.prev_ptcls_frame = frame;
            if (s.ptcls.empty() && s.ptcls.capacity() < v.capacity()) v.clear(), s.ptcls.swap(v);
        }
    } keep{s, cur, now};
    if (!history || cur.empty() || !projection || !in || !in_view) return 0;
    if (s.ptcl_pre_frame != now || s.ptcl_pre_tex != in || !s.ptcl_pre.view || s.ptcl_pre.width != rw || s.ptcl_pre.height != rh) {
        static bool mismatch_told = false;
        if (!mismatch_told && env_switch("RX_VK_FG_FX_LOG") > 0) {
            mismatch_told = true;
            logf("vk: ptcl-diag pre-snapshot skip (pre_frame=%llu now=%llu same_tex=%d pre=%ux%u rw=%ux%u)",
                 (unsigned long long)s.ptcl_pre_frame, (unsigned long long)now, s.ptcl_pre_tex == in ? 1 : 0,
                 s.ptcl_pre.width, s.ptcl_pre.height, rw, rh);
        }
        return 0;
    }
    if (now < s.ptcl_retry_at || !make_ptcl_pipeline()) return 0;
    struct PtclGpu {
        float cx, cy, inv_rx, inv_ry;
        float x0, y0, x1, y1;
        float mvx, mvy, z_raw, flags;
    };
    static_assert(sizeof(PtclGpu) == 48, "ptcl_motion.comp PtclItem size");
    constexpr uint32_t kMaxGpuPtcls = 128;
    const auto mul4 = [](const float m[16], const float p[3], float out[4]) {
        for (int r = 0; r < 4; r++)
            out[r] = m[r * 4 + 0] * p[0] + m[r * 4 + 1] * p[1] + m[r * 4 + 2] * p[2] + m[r * 4 + 3];
    };
    const bool have_prev = !s.prev_ptcls.empty() && s.prev_ptcls_frame == s.last_frame;
    std::vector<char> prev_used(have_prev ? s.prev_ptcls.size() : 0, 0);
    std::vector<PtclGpu> items;
    items.reserve(std::min<size_t>(cur.size(), kMaxGpuPtcls));
    // Pixel-exact delta = |post - pre| masks out all unmodified background/Link pixels, so a 12% height bounding ellipse
    // cleanly encloses Poe souls, Navi wings, and Kokiri sprites without ever smearing non-particle pixels.
    const float max_rad = 0.12f * (float)rh;
    const float proj_x = std::fabs(projection[0]), proj_y = std::fabs(projection[5]);
    size_t matched = 0;
    for (const State::Ptcl& p : cur) {
        if (items.size() >= kMaxGpuPtcls) break;
        if (p.depth != cam.depth) continue;
        // Match nearest previous particle with identical persistent (program, pidx, spawn_time) ID within 2.0 world units.
        // Newly-spawned / unmatched particles fall back to static-world reprojection at their true 3D depth so spinning the
        // camera around short-lived flames/Poes/sprites still uses exact foreground depth parallax instead of background depth.
        int best_j = -1;
        float best_d2 = 4.0f;
        if (have_prev) {
            for (size_t j = 0; j < s.prev_ptcls.size(); j++) {
                if (prev_used[j] || s.prev_ptcls[j].uid != p.uid) continue;
                const float dx = p.pos[0] - s.prev_ptcls[j].pos[0];
                const float dy = p.pos[1] - s.prev_ptcls[j].pos[1];
                const float dz = p.pos[2] - s.prev_ptcls[j].pos[2];
                const float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 <= best_d2) best_d2 = d2, best_j = (int)j;
            }
        }
        const float* prev_pos = p.pos;
        if (best_j >= 0) {
            prev_used[(size_t)best_j] = 1;
            prev_pos = s.prev_ptcls[(size_t)best_j].pos;
            matched++;
        }
        float c_now[4], c_prev[4];
        mul4(cam.current, p.pos, c_now);
        mul4(before, prev_pos, c_prev);
        if (!(c_now[3] > 0.1f) || !(c_prev[3] > 0.1f)) continue;
        const float nx = c_now[0] / c_now[3], ny = c_now[1] / c_now[3], nz = c_now[2] / c_now[3];
        if (!std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(nz) || std::fabs(nx) > 1.25f || std::fabs(ny) > 1.25f)
            continue;
        const float z_raw = nz * 0.5f + 0.5f;
        if (!(z_raw >= 0.0f && z_raw <= 1.0f)) continue;
        const float cx = (nx * 0.5f + 0.5f) * (float)rw;
        const float cy = (0.5f - ny * 0.5f) * (float)rh;
        const float rx_px = std::clamp(p.rx * proj_x / c_now[3] * 0.5f * (float)rw, 2.0f, max_rad);
        const float ry_px = std::clamp(p.ry * proj_y / c_now[3] * 0.5f * (float)rh, 2.0f, max_rad);
        const float now_x = nx - cam.jitter[0], now_y = ny - cam.jitter[1];
        const float then_x = c_prev[0] / c_prev[3], then_y = c_prev[1] / c_prev[3];
        const float mvx = (then_x - now_x) * 0.5f * (float)rw;
        const float mvy = (now_y - then_y) * 0.5f * (float)rh;
        if (!std::isfinite(mvx) || !std::isfinite(mvy) || std::fabs(mvx) >= 16384.0f || std::fabs(mvy) >= 16384.0f) continue;
        PtclGpu g{};
        g.cx = cx, g.cy = cy, g.inv_rx = 1.0f / rx_px, g.inv_ry = 1.0f / ry_px;
        g.x0 = cx - rx_px, g.y0 = cy - ry_px, g.x1 = cx + rx_px, g.y1 = cy + ry_px;
        g.mvx = mvx, g.mvy = mvy, g.z_raw = z_raw, g.flags = p.additive ? 1.0f : 0.0f;
        items.push_back(g);
    }
    if (items.empty()) return 0;
    State::Upload& u = s.ptcl_bufs[s.ptcl_buf_at];
    s.ptcl_buf_at = (s.ptcl_buf_at + 1) % (int)(sizeof s.ptcl_bufs / sizeof s.ptcl_bufs[0]);
    const VkDeviceSize bytes = (VkDeviceSize)kMaxGpuPtcls * sizeof(PtclGpu);
    if (!u.buffer) {
        if (!mblur_room()) {
            s.ptcl_retry_at = now + 600;
            return 0;
        }
        if (!create_buffer_cached(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, u.buffer, u.memory, &u.map)) return u = {}, 0;
    }
    const size_t copy_bytes = items.size() * sizeof(PtclGpu);
    std::memcpy(u.map, items.data(), copy_bytes);
    flush_mapped(u.memory, copy_bytes);
    const struct { int32_t size[2]; uint32_t count; int32_t flip; } ppc{
        {(int32_t)rw, (int32_t)rh}, (uint32_t)items.size(), fsr_flip ? 1 : 0};
    const VkDescriptorBufferInfo bi{u.buffer, 0, bytes};
    const VkDescriptorImageInfo ii[4] = {
        {s.point, s.ptcl_pre.view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, s.depth.view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, s.motion.view, VK_IMAGE_LAYOUT_GENERAL},
        {s.point, in_view, VK_IMAGE_LAYOUT_GENERAL},
    };
    VkWriteDescriptorSet w[5]{};
    w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            nullptr, &bi, nullptr};
    for (uint32_t i = 0; i < 4; i++) {
        w[i + 1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w[i + 1].dstBinding = i + 1, w[i + 1].descriptorCount = 1, w[i + 1].pImageInfo = &ii[i];
        w[i + 1].descriptorType = (i == 0 || i == 3) ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.ptcl_pipe);
    vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.ptcl_layout, 0, 5, w);
    vkCmdPushConstants(cmd, s.ptcl_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof ppc, &ppc);
    vkCmdDispatch(cmd, (rw + 7) / 8, (rh + 7) / 8, 1);
    if (!s.ptcl_told) {
        s.ptcl_told = true;
        logf("vk: ptcl motion: nn::vfx pixel-exact silhouette motion+depth active (%zu stamped, %zu paired of %zu active particles; G1/G11, RX_VK_DLSS_PARTICLES=1)",
             items.size(), matched, cur.size());
    }
    return (int)items.size();
}

/// The bones a skinned draw's vertices use (the largest joint with a weight, plus one), read once a model; 0 when its
/// buffers cannot be read. (2026-12-02, ACT4) Also detects 3-bone / 7-bone (and 2/6-bone) OoT meshes whose RGBA8 weight
/// attribute pads unused trailing channel(s) with 0xFF (making raw weight sum = 2.00 and launching vertices +10 m off-screen),
/// returning the matching kTriple / kPair / kNormWeight bits in *extra_fmt.
uint32_t bones_used(const SkinnedDraw& k, uint32_t* extra_fmt = nullptr, const char** fail_why = nullptr) {
    if (extra_fmt) *extra_fmt = 0;
    const auto fail = [&](const char* w) -> uint32_t {
        if (fail_why) *fail_why = w;
        return 0;
    };
    if (k.count <= 0 || k.count > (1 << 20) || k.itype < 0 || k.itype > 2 || !k.stride) return fail("args");
    std::vector<uint8_t> idx((size_t)k.count << k.itype);
    if (!memory_read_as_submitted(k.ibuf, idx.data(), idx.size())) return fail("ibuf_read");
    const uint32_t restart = k.itype == 0 ? 0xffu : k.itype == 1 ? 0xffffu : 0xffffffffu;
    uint32_t lo = UINT32_MAX, hi = 0;
    for (int i = 0; i < k.count; i++) {
        uint32_t v = 0;
        std::memcpy(&v, idx.data() + ((size_t)i << k.itype), (size_t)1 << k.itype);
        if (v == restart) continue;
        lo = std::min(lo, v), hi = std::max(hi, v);
    }
    if (lo > hi) return fail("empty_idx");
    const int64_t first = (int64_t)k.base_vertex + lo, n = (int64_t)hi - lo + 1;
    if (first < 0 || n > (1 << 20) || (k.vsize && (uint64_t)(first + n) * k.stride > k.vsize)) return fail("vbuf_bounds");
    std::vector<uint8_t> v((size_t)n * k.stride);
    if (!memory_read_as_submitted(k.vbuf + (uint64_t)first * k.stride, v.data(), v.size())) return fail("vbuf_read");
    uint32_t pad_fmt = 0;
    static const bool pad_fix = env_switch("RX_VK_DLSS_ACTOR_PAD_FIX") != 0;
    if (pad_fix && k.sets >= 1) {
        const int last = k.sets - 1;
        const bool last_rgba8 =
            !(k.formats & ((dlss_actor::kSingle | dlss_actor::kPair | dlss_actor::kTriple | dlss_actor::kNoWeight) << last));
        if (last_rgba8) {
            uint64_t nz = 0, w3_ff = 0, w23_ff = 0;
            uint64_t sum_all = 0, sum_no3 = 0, sum_no23 = 0;
            for (int64_t i = 0; i < n; i++) {
                const uint8_t* q = v.data() + (size_t)i * k.stride;
                uint32_t wall = 0;
                for (int set = 0; set < k.sets; set++) {
                    const int ninf = (k.formats & (dlss_actor::kSingle << set)) ? 1
                                   : (k.formats & (dlss_actor::kPair << set))   ? 2
                                                                                : 4;
                    if (k.formats & (dlss_actor::kNoWeight << set)) wall += 255u * (uint32_t)ninf;
                    else
                        for (int j = 0; j < ninf; j++) wall += q[k.weights[set] + j];
                }
                if (!wall) continue;
                const uint32_t w2 = q[k.weights[last] + 2], w3 = q[k.weights[last] + 3];
                nz++;
                if (w3 == 255u) w3_ff++;
                if (w2 == 255u && w3 == 255u) w23_ff++;
                sum_all += wall;
                sum_no3 += wall - w3;
                sum_no23 += wall - w2 - w3;
            }
            if (nz > 0) {
                const double avg_all = (double)sum_all / (double)nz;
                const double avg_no3 = (double)sum_no3 / (double)nz;
                const double avg_no23 = (double)sum_no23 / (double)nz;
                const uint64_t thresh = (nz * 98u) / 100u;
                if (w3_ff >= thresh && avg_all >= 480.0 && avg_no3 >= 240.0 && avg_no3 <= 270.0) {
                    pad_fmt = dlss_actor::kTriple << last;
                } else if (w23_ff >= thresh && avg_all >= 720.0 && avg_no23 >= 240.0 && avg_no23 <= 270.0) {
                    pad_fmt = dlss_actor::kPair << last;
                } else if (avg_all >= 320.0) {
                    pad_fmt = dlss_actor::kNormWeight;
                }
                if (pad_fmt) {
                    static const bool diag = env_switch("RX_VK_DLSS_ACTOR_DIAG") > 0;
                    static int pad_logged = 0;
                    if (diag && pad_logged < 24) {
                        pad_logged++;
                        const uint8_t* q0 = v.data();
                        logf("vk: actor-diag ACT4 pad-fix prog=%016llx n=%d sets=%d avg_all=%.1f avg_no3=%.1f w3ff=%llu/%llu "
                             "v0_w=(%u,%u,%u,%u) v0_j=(%u,%u,%u,%u) -> fmt+=%#x",
                             (unsigned long long)k.program, k.count, k.sets, avg_all, avg_no3,
                             (unsigned long long)w3_ff, (unsigned long long)nz,
                             (unsigned)q0[k.weights[last]], (unsigned)q0[k.weights[last] + 1],
                             (unsigned)q0[k.weights[last] + 2], (unsigned)q0[k.weights[last] + 3],
                             (unsigned)q0[k.joints[last]], (unsigned)q0[k.joints[last] + 1],
                             (unsigned)q0[k.joints[last] + 2], (unsigned)q0[k.joints[last] + 3], pad_fmt);
                    }
                }
            }
        }
    }
    if (extra_fmt) *extra_fmt = pad_fmt;
    const uint32_t eff = k.formats | pad_fmt;
    uint32_t most = 0;
    for (int64_t i = 0; i < n; i++) {
        const uint8_t* q = v.data() + (size_t)i * k.stride;
        for (int set = 0; set < k.sets; set++) {
            const int ninf = (eff & (dlss_actor::kSingle << set)) ? 1
                           : (eff & (dlss_actor::kPair << set))   ? 2
                           : (eff & (dlss_actor::kTriple << set)) ? 3
                                                                  : 4;
            for (int j = 0; j < ninf; j++) {   // (one in a single set, two in a pair, three in a triple; no weight weighs 1)
                if (!(eff & (dlss_actor::kNoWeight << set)) && !q[k.weights[set] + j]) continue;
                uint32_t joint = 0;
                if (eff & (dlss_actor::kByteJoints << set)) joint = q[k.joints[set] + j];
                else std::memcpy(&joint, q + k.joints[set] + 2 * j, 2);
                most = std::max(most, joint + 1);
            }
        }
    }
    if (!most) return fail("most0");
    return most;
}

/// The chain's images and buffers let go (the engine's own: its release)
void drop_all() {
    State& s = st();
    for (Image* im : {&s.color, &s.depth, &s.motion, &s.output, &s.lens_before, &s.lens_after, &s.blur, &s.fx_before,
                      &s.fx_after, &s.fx_mask, &s.ptcl_pre})
        drop_image(*im);
    s.lens_before_frame = s.lens_after_frame = s.ptcl_pre_frame = 0;
    s.ptcl_pre_tex = nullptr;
    for (auto& pb : s.pose_buffers)   // (the actor motion's poses and cameras)
        if (pb.buffer) {
            const State::PoseBuffer gone = pb;
            later([gone] { destroy_buffer(gone.buffer, gone.memory); });
            pb = {};
        }
    for (auto* ring : {&s.uploads, &s.pose_stages})
        for (auto& u : *ring)
            if (u.buffer) {
                const State::Upload gone = u;
                later([gone] { destroy_buffer(gone.buffer, gone.memory); });
                u = {};
            }
    s.poses.clear(), s.prev_poses.clear(), s.skins.clear(), s.model_bones.clear();
    s.rigids.clear(), s.prev_rigids.clear(), s.prev_rigids_frame = 0;
    s.pose_bytes = {}, s.prev_pose_bytes = {}, s.poses_time = {};
    s.reset_frame_tabs();
    s.reset_rigid_tab();
    s.reset_rigid_prev_tab();
    if (!s.depth_views.empty()) {
        auto old = std::move(s.depth_views);
        s.depth_views.clear();
        later([old] {
            for (const auto& [image, view] : old) vkDestroyImageView(dev.device, view, nullptr);
        });
    }
}

}  // namespace

void temporal_later(std::function<void()> f) { later(std::move(f)); }

bool temporal_scene_format(VkFormat format) {
    if (format == VK_FORMAT_B10G11R11_UFLOAT_PACK32) return true;
    static const bool enabled = ur::psychov35_compatibility(env_switch("RX_VK_PSYCHOV35_DLSS"));
    return format == VK_FORMAT_R16G16B16A16_SFLOAT && scene_tonemap_on() &&
           (temporal_off() || (enabled && ur::takes_psychov35(temporal_mode())));
}

bool temporal_colour_pair(VkFormat input, VkFormat output) {
    if (input == VK_FORMAT_B10G11R11_UFLOAT_PACK32 && output == VK_FORMAT_B10G11R11_UFLOAT_PACK32) return true;
    return input == VK_FORMAT_R16G16B16A16_SFLOAT && output == VK_FORMAT_R16G16B16A16_SFLOAT &&
           temporal_scene_format(input);
}

/// (2026-12-03, FX1, RX_VK_FG_FX=1, off by default) Frame generation's additive effects (shaders/fx_mask.comp says how). Only
/// while frame generation makes frames and this chain upscales. vk_draw.cpp calls temporal_fx_draw for each draw into the scene
/// that is an additive effect, and for the next other draw while a run of them is open: a run's first draw copies the scene
/// (fx_before), the draw that ends it copies it again (fx_after) and runs the mask's two passes, its pixels added to the
/// frame's mask only if the run took no more than RX_VK_FG_FX_MAX % (8) of the picture. 4 runs a frame at most; a run still
/// open at the upscale ends there. Its images (two of the scene's size and format, one R8: ~15 MB at 1746x982) are made only
/// while 64 MB over the game's reserve and the eviction band is free (asked again 600 frames after a refusal)
bool temporal_fx_wanted() {
    static const bool on = env_switch("RX_VK_FG_FX") > 0;
    return on && temporal_wanted() && framegen_on();
}
namespace {
std::atomic<bool> fx_open{false};
constexpr int kFxRuns = 4;
struct FxRunLog { uint64_t prog = 0; int count = 0, inst = 0; bool indexed = false; };
}  // namespace
bool temporal_fx_run_open() { return fx_open.load(std::memory_order_relaxed); }
/// (FX1c) the open run ended on cmd: the scene again, the run's pixels counted and, if few enough, added to the frame's mask
void fx_close_run(VkCommandBuffer cmd) {
#ifdef HAVE_FX_MASK
    State& s = st();
    const uint64_t now = texture_frame_no();
    fx_open.store(false, std::memory_order_relaxed);
    if (!s.fx_tex || !texture_alive(s.fx_gpu, s.fx_tex, s.fx_image) || !s.fx_before.image) return;
    const uint32_t w = s.fx_before.width, h = s.fx_before.height;
    if (!s.fx_pipe) {
        if (s.fx_tried) return;
        s.fx_tried = true;
        const VkDescriptorType types[4] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                           VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
        if (!dev.push_descriptor || !vkCmdPushDescriptorSetKHR ||
            !create_buffer_cached(64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, s.fx_cnt,
                                  s.fx_cnt_mem, &s.fx_cnt_map) ||
            !make_pipeline(BUILTIN_SPV_ARGS(FX_MASK_COMP_SPV), types, 4, 28, s.fx_set, s.fx_layout, s.fx_pipe)) {
            logf("vk: fg effects: the mask's pipeline was not made: no effect mask (FX1)");
            return;
        }
    }
    if (!make_image(cmd, s.fx_mask, VK_FORMAT_R8_UNORM, w, h, VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
        s.fx_retry_at = now + 600;
        return;
    }
    const int slot = s.fx_runs - 1;
    if (slot < 0 || slot >= kFxRuns) return;
    full_barrier(cmd);
    const VkImageCopy c{{VK_IMAGE_ASPECT_COLOR_BIT, s.fx_level, s.fx_layer, 1}, {0, 0, 0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                        {0, 0, 0}, {w, h, 1}};
    vkCmdCopyImage(cmd, s.fx_image, VK_IMAGE_LAYOUT_GENERAL, s.fx_after.image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
    if (s.fx_mask_frame != now) {   // (the frame's first run: its mask and counts start empty)
        const VkClearColorValue zero{};
        const VkImageSubresourceRange all{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd, s.fx_mask.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &all);
        vkCmdFillBuffer(cmd, s.fx_cnt, 0, 4 * kFxRuns, 0);
        s.fx_mask_frame = now;
    }
    full_barrier(cmd);
    static const float rel = getenv("RX_VK_FG_FX_REL") ? std::clamp((float)atof(getenv("RX_VK_FG_FX_REL")), 0.0f, 2.0f) : 0.03f;
    static const float abs_ = getenv("RX_VK_FG_FX_ABS") ? std::clamp((float)atof(getenv("RX_VK_FG_FX_ABS")), 0.001f, 2.0f) : 0.03f;
    static const float max_share =
        getenv("RX_VK_FG_FX_MAX") ? std::clamp((float)atof(getenv("RX_VK_FG_FX_MAX")), 0.1f, 100.0f) / 100.0f : 0.08f;
    struct { int32_t size[2]; float rel, abs_, max_share; int32_t mode, slot; } pc{{(int32_t)w, (int32_t)h}, rel, abs_, max_share, 0,
                                                                                  slot};
    static_assert(sizeof pc == 28, "fx_mask.comp's push constants");
    const VkDescriptorImageInfo info[3] = {{s.point, s.fx_before.view, VK_IMAGE_LAYOUT_GENERAL},
                                           {s.point, s.fx_after.view, VK_IMAGE_LAYOUT_GENERAL},
                                           {VK_NULL_HANDLE, s.fx_mask.view, VK_IMAGE_LAYOUT_GENERAL}};
    const VkDescriptorBufferInfo binfo{s.fx_cnt, 0, 64};
    VkWriteDescriptorSet wr[4]{};
    for (uint32_t i = 0; i < 4; i++) {
        wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wr[i].dstBinding = i, wr[i].descriptorCount = 1;
        if (i < 3) wr[i].pImageInfo = &info[i];
        else wr[i].pBufferInfo = &binfo;
        wr[i].descriptorType = i < 2 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                     : i == 2 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.fx_pipe);
    vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.fx_layout, 0, 4, wr);
    vkCmdPushConstants(cmd, s.fx_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cmd, (w + 7) / 8, (h + 7) / 8, 1);   // (mode 0: the run's pixels counted)
    full_barrier(cmd);
    pc.mode = 1;
    vkCmdPushConstants(cmd, s.fx_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cmd, (w + 7) / 8, (h + 7) / 8, 1);   // (mode 1: added to the frame's mask if few enough)
    full_barrier(cmd);
    s.fx_mask_ok = now;
#else
    (void)cmd;
#endif
}
void temporal_fx_draw(VkCommandBuffer cmd, Texture* color0, uint32_t level, uint32_t layer, bool effect, uint64_t prog, int count,
                      int instances, bool indexed, void (*end_pass_fn)(VkCommandBuffer)) {
    static FxRunLog runs_log[kFxRuns];
    State& s = st();
    std::lock_guard lk(s.mu);
    const uint64_t now = texture_frame_no();
    if (s.fx_frame_seen != now) {   // (a new frame: the last one's open run, if any, is let go)
        if (s.fx_frame_seen && now >= s.fx_log_at && s.fx_cnt_map) {   // (every 600 frames: what the runs were)
            s.fx_log_at = now + 600;
            invalidate_mapped(s.fx_cnt_mem, 64);
            const volatile uint32_t* n = (const volatile uint32_t*)s.fx_cnt_map;
            const float px = s.fx_before.width ? (float)s.fx_before.width * (float)s.fx_before.height : 1.0f;
            static const float max_share =
                getenv("RX_VK_FG_FX_MAX") ? std::clamp((float)atof(getenv("RX_VK_FG_FX_MAX")), 0.1f, 100.0f) : 8.0f;
            char line[640];
            int at = snprintf(line, sizeof line, "vk: fg effects: %d run(s) a recent frame:", s.fx_runs);
            for (int i = 0; i < std::min(s.fx_runs, kFxRuns) && at < (int)sizeof line - 120; i++)
                at += snprintf(line + at, sizeof line - at, " [%016llx %d %s x%d: %.1f%%%s]", (unsigned long long)runs_log[i].prog,
                               runs_log[i].count, runs_log[i].indexed ? "idx" : "vtx", runs_log[i].inst, 100.0f * n[i] / px,
                               100.0f * n[i] / px > max_share ? " dropped" : "");
            logf("%s (FX1c)", line);
        }
        s.fx_frame_seen = now, s.fx_runs = 0;
        fx_open.store(false, std::memory_order_relaxed);
    }
    if (!effect) {   // (the draw after a run: it ends there, on the same command buffer and target)
        if (fx_open.load(std::memory_order_relaxed)) {
            if (cmd == s.fx_cmd && color0 == s.fx_tex) end_pass_fn(cmd), fx_close_run(cmd);
            else fx_open.store(false, std::memory_order_relaxed);
        }
        return;
    }
    if (fx_open.load(std::memory_order_relaxed) || s.fx_runs >= kFxRuns || now < s.fx_retry_at) return;
    if (!color0 || !color0->image || !(color0->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ||
        color0->samples != VK_SAMPLE_COUNT_1_BIT || color0->type != VK_IMAGE_TYPE_2D)
        return;
    const uint32_t w = std::max(1u, color0->width >> level), h = std::max(1u, color0->height >> level);
    if (!s.fx_before.image || s.fx_before.width != w || s.fx_before.height != h || s.fx_before.format != color0->format) {
        if (!mblur_room()) {
            s.fx_retry_at = now + 600;
            logf("vk: fg effects: not 64 MB over the game's reserve free: no effect mask, asked again in 600 frames (FX1)");
            return;
        }
    }
    end_pass_fn(cmd);
    if (!make_lens_image(cmd, s.fx_before, color0->format, w, h) || !make_lens_image(cmd, s.fx_after, color0->format, w, h)) {
        s.fx_retry_at = now + 600;
        return;
    }
    full_barrier(cmd);
    const VkImageCopy c{{VK_IMAGE_ASPECT_COLOR_BIT, level, layer, 1}, {0, 0, 0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0},
                        {w, h, 1}};
    vkCmdCopyImage(cmd, color0->image, VK_IMAGE_LAYOUT_GENERAL, s.fx_before.image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
    full_barrier(cmd);
    runs_log[s.fx_runs] = {prog, count, instances, indexed};
    s.fx_runs++;
    s.fx_cmd = cmd, s.fx_tex = color0, s.fx_image = color0->image, s.fx_gpu = color0->gpu, s.fx_level = level, s.fx_layer = layer;
    fx_open.store(true, std::memory_order_relaxed);
    if (!s.fx_told) {
        s.fx_told = true;
        logf("vk: fg effects: the frame's additive effects (glows, flames, sparkles) shown from the new frame in the made frames, "
             "never doubled; each run of them judged alone (FX1c, RX_VK_FG_FX; %ux%u)", w, h);
    }
}
/// (FX1c) at the upscale: a run still open ends here (temporal_upscale holds s.mu already)
void fx_finish_frame(VkCommandBuffer cmd) {
    State& s = st();
    if (fx_open.load(std::memory_order_relaxed) && s.fx_frame_seen == texture_frame_no()) fx_close_run(cmd);
    fx_open.store(false, std::memory_order_relaxed);
}
VkImage temporal_fx_mask(uint32_t* w, uint32_t* h) {
    State& s = st();
    if (s.fx_mask_ok != texture_frame_no() || !s.fx_mask.image) return VK_NULL_HANDLE;
    if (w) *w = s.fx_mask.width;
    if (h) *h = s.fx_mask.height;
    return s.fx_mask.image;
}

bool temporal_lens_wanted() {
    static const bool on = env_switch("RX_VK_LENS_FG") != 0;
    return on && temporal_wanted();
}

bool temporal_lens_before(VkCommandBuffer cmd, Texture* color0, uint32_t level, uint32_t layer) {
    if (!color0 || !color0->image || !(color0->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ||
        color0->samples != VK_SAMPLE_COUNT_1_BIT || color0->type != VK_IMAGE_TYPE_2D || !temporal_lens_wanted())
        return false;
    const uint32_t w = std::max(1u, color0->width >> level), h = std::max(1u, color0->height >> level);
    State& s = st();
    std::lock_guard lk(s.mu);
    const uint64_t now = texture_frame_no();
    if (!make_lens_image(cmd, s.lens_before, color0->format, w, h) ||
        !make_lens_image(cmd, s.lens_after, color0->format, w, h))
        return false;
    if (s.lens_before_frame != now) {
        full_barrier(cmd);
        const VkImageCopy c{{VK_IMAGE_ASPECT_COLOR_BIT, level, layer, 1}, {0, 0, 0},
                            {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {w, h, 1}};
        vkCmdCopyImage(cmd, color0->image, VK_IMAGE_LAYOUT_GENERAL, s.lens_before.image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
        full_barrier(cmd);
        s.lens_before_frame = now;
    }
    return true;
}

void temporal_lens_after(VkCommandBuffer cmd, Texture* color0, uint32_t level, uint32_t layer) {
    if (!color0 || !color0->image) return;
    const uint32_t w = std::max(1u, color0->width >> level), h = std::max(1u, color0->height >> level);
    State& s = st();
    std::lock_guard lk(s.mu);
    if (!s.lens_after.image || s.lens_after.width != w || s.lens_after.height != h ||
        s.lens_after.format != color0->format)
        return;
    full_barrier(cmd);
    const VkImageCopy c{{VK_IMAGE_ASPECT_COLOR_BIT, level, layer, 1}, {0, 0, 0},
                        {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {w, h, 1}};
    vkCmdCopyImage(cmd, color0->image, VK_IMAGE_LAYOUT_GENERAL, s.lens_after.image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
    full_barrier(cmd);
    s.lens_after_frame = texture_frame_no();
    if (!s.lens_told) {
        s.lens_told = true;
        logf("vk: lens fg: Lens of Truth eye pass (%ux%u, fmt %d) masked as stationary overlay for upscaler & FSR 3.1 FG "
             "(LENS_FG1; RX_VK_LENS_FG=0: off)", w, h, (int)color0->format);
    }
}

void temporal_note_scene_draw(const Texture* color0, uint32_t width, uint32_t height, Texture* depth, uint64_t camera,
                              uint64_t camera_size) {
    // (only a size the gameplay upscale's output can come from: 1 to 3 times smaller. A smaller target with a camera (the
    // pause screen's model views, a reflection) is never the scene; one this size that is not either is left by the checks
    // below: the format, the camera's own size and perspective, the largest in the frame, and the upscale's input)
    if (!color0 || !depth || !camera || camera_size < 0x230 || !temporal_scene_size(width, height)) return;
    // (with the Upscaler Off too: its stretch takes the fixed shares' networks only with the frame's scene as their input)
    if (!temporal_scene_format(color0->format) || (!temporal_wanted() && !temporal_off())) return;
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
    std::memcpy(k.projection, c + 0x70 / 4, sizeof k.projection);   // (the block's projection, after the view-projection)
    // (the offset sead's projection gave the frustum, in its third column: 2 * offset, which moves the picture by -that)
    k.jitter[0] = -c[0x78 / 4], k.jitter[1] = -c[0x88 / 4];
    // (its planes and field of view, for an engine that wants them (FSR's depth heuristics): an OpenGL-style projection, depth
    // -1 to 1, P[2][2] = -(f + n) / (f - n) and P[2][3] = -2fn / (f - n); 0 when they do not read as one)
    const float p11 = c[0x84 / 4], p22 = c[0x98 / 4], p23 = c[0x9c / 4];
    const float n = p23 / (p22 - 1.0f), f = p23 / (p22 + 1.0f);
    const bool plain = std::isfinite(n) && n > 0.0f && p11 > 0.0f && (!std::isfinite(f) || f > n);
    k.near_z = plain ? n : 0.0f, k.far_z = plain ? (std::isfinite(f) ? f : 1e9f) : 0.0f;
    k.fov_y = plain ? 2.0f * std::atan(1.0f / p11) : 0.0f;
    k.width = width, k.height = height, k.depth = depth, k.depth_gen = texture_destroy_generation(), k.frame = now;
    k.scene_format = color0->format;
    k.valid = true;
}

bool temporal_scene_size(uint32_t width, uint32_t height) {
    const State& s = st();
    return dlss_checks::scene_size_fits(width, height, s.out_w.load(std::memory_order_relaxed),
                                        s.out_h.load(std::memory_order_relaxed));
}

MkwVkJitter temporal_jitter_sample() {
    static const bool off = env_switch("RX_VK_DLSS_JITTER") == 0;
    static const bool fsr3_off = env_switch("RX_VK_FSR_JITTER") == 0;   // (longshot: FSR 3.1's own switch, on the chain too)
    State& s = st();
    const int mode = temporal_mode();
    if (off || mode == ur::GAME || (mode == ur::FSR3 && fsr3_off)) return {};
    const uint64_t last = s.last_frame.load(std::memory_order_relaxed);
    if (s.engines[slot_of(mode)].failed.load(std::memory_order_relaxed) || !last) return {};
    return s.jitter.read(texture_frame_no());
}

uint32_t temporal_jitter_size(int axis) {
    const MkwVkJitter sample = temporal_jitter_sample();
    return axis == 2 ? sample.phases : axis ? sample.height : sample.width;
}

int temporal_status(char* b, size_t n) {
    State& s = st();
    const uint64_t last = s.last_frame.load(std::memory_order_relaxed);
    const int mode = temporal_mode();
    if (mode == ur::GAME || !last || texture_frame_no() - last > 30) return 0;
    std::lock_guard lk(s.mu);
    const Engine& k = engine_of(mode);
    if (k.failed || !k.e) return 0;
    // (the chain's own video memory: the images and buffers it made here, and what the engine says it holds, when it says)
    uint64_t own = 0;
    for (const Image* im : {&s.color, &s.depth, &s.motion, &s.output})
        if (im->image) own += allocation_size(im->memory);
    for (const auto& pb : s.pose_buffers)
        if (pb.buffer) own += allocation_size(pb.memory);
    for (const auto& u : s.uploads)
        if (u.buffer) own += allocation_size(u.memory);
    const uint64_t engine = k.e->memory();
    const uint64_t draws = s.actor_draws - s.status_draws, frames = s.actor_frames - s.status_frames;
    char feature[48] = "";
    if (engine) snprintf(feature, sizeof feature, ", its own %llu MB", (unsigned long long)(engine >> 20));
    char passed[64] = "";
    if (s.status_passed) snprintf(passed, sizeof passed, ", %llu left to the game's network", (unsigned long long)s.status_passed);
    snprintf(b, n, "; %s: %llu frames drawn%s, %llu made, jitter %+.3f %+.3f px%s, actor motion %llu draws in %llu "
             "frames (%.3f ms CPU a frame; poses %llu read at the draw, %llu copied later, %llu still skipped, %llu rigid), its images %llu MB%s",
             name_of(mode), (unsigned long long)s.status_drawn, passed, (unsigned long long)s.engines_made,
             s.status_jitter[0], s.status_jitter[1], s.status_motion ? "" : " (no motion)",
             (unsigned long long)draws, (unsigned long long)frames, frames ? s.actor_ns / 1e6 / (double)frames : 0.0,
             (unsigned long long)s.poses_read, (unsigned long long)s.poses_copied, (unsigned long long)s.actor_still_skipped,
             (unsigned long long)s.actor_rigid_draws,
             (unsigned long long)(own >> 20), feature);
    s.status_draws = s.actor_draws, s.status_frames = s.actor_frames, s.actor_ns = 0, s.status_drawn = s.status_passed = 0;
    s.poses_read = s.poses_copied = s.actor_still_skipped = s.actor_rigid_draws = s.actor_rigid_still = 0;
    return mode;
}

void temporal_reset_failure() {
    State& s = st();
    std::lock_guard lk(s.mu);
    for (auto& k : s.engines) {
        k.failed.store(false, std::memory_order_relaxed);
    }
    s.reason = nullptr;
    s.reason_repeats = 0;
    s.last_frame = 0;
    dlss_retry();   // (and a DLSS feature that was not made, which is held off there, not by `failed`)
}

void temporal_idle() {
    State& s = st();
    if (!s.holding.load(std::memory_order_relaxed)) return;
    std::lock_guard lk(s.mu);
    const uint64_t now = texture_frame_no();
    // (LENS_FG1) Release Lens of Truth snapshot images once unequipped for > 300 frames (~5-10 s) so VRAM stays zero.
    if ((s.lens_before.image || s.lens_after.image) && now > s.lens_after_frame + 300) {
        drop_image(s.lens_before);
        drop_image(s.lens_after);
        s.lens_before_frame = s.lens_after_frame = 0;
    }
    if (now - s.asked <= 120) return;   // (in use, or off for under 120 frames (2 s): kept, a row stepped through comes back at once)
    // (longshot, a stutter: kept too while DLSS or FSR 4 is still the Upscaler's choice. Each area change's loading screen has no
    // gameplay upscale for 2 s and more, and DLSS's feature let go then was made again at the next area's first frame: 44-78 ms
    // of the replay thread at every area entry (12 times in a 15-minute walk, 2026-11-10, #1520). Let go once the row leaves them.
    // RX_VK_DLSS_IDLE_RELEASE=1: let go after 120 frames unused, as before)
    static const bool release_idle = getenv("RX_VK_DLSS_IDLE_RELEASE") && atoi(getenv("RX_VK_DLSS_IDLE_RELEASE")) != 0;
    if (!release_idle && temporal_wanted()) return;
    if (s.drawing) {
        logf("vk: %s: not used for 120 frames (the last at frame %llu, now %llu): what it made and its images let go; "
             "the next upscale with it makes them again", s.drawing->name, (unsigned long long)s.asked, (unsigned long long)now);
        s.drawing->release();
        s.drawing = nullptr;
    }
    drop_all();
    s.last_frame = 0;   // (a new history when it comes back)
    free_dead(false);
    s.holding = !s.dead.empty();
}

void temporal_note_skinned_draw(const SkinnedDraw& k) {
    static const bool off = env_switch("RX_VK_DLSS_ACTORS") == 0;
    if (off || !temporal_wanted() || !k.depth || !k.bones || k.bones_size < 48 || !k.object || k.object_size < 0x4c) return;
    State& s = st();
    const int64_t t0 = prof_now();   // (ACT6c: invariant RDTSC, 0 syscalls vs clock_gettime)
    // (the time this draw's actor motion costs, less the time it waited for the lock: another thread's work there is counted
    // by that thread, and the wait would count it twice. Added under the lock)
    int64_t waited = 0;
    const auto take = [&] {
        if (s.mu.try_lock()) return;
        const int64_t w = prof_now();
        s.mu.lock();
        waited += prof_now() - w;
    };
    const auto spent = [&] { s.actor_ns += prof_now() - t0 - waited; };
    // (2026-12-02, ACT2: OoT draws every skinned actor mesh twice per frame into 1746x982 c[122] d126 — prepass + main
    // forward pass — with identical vbuf/ibuf/count/base_vertex/object/bones and only a different program hash (50.5-50.8%
    // duplicate draws & skinned triangles in 61.log/62.log). Deduplicate multi-pass redraws before ub_read() and omit program
    // from the model key so meshes also stay paired across material shader switches. RX_VK_DLSS_ACTOR_DEDUP=0 reverts.)
    static const bool dedup = env_switch("RX_VK_DLSS_ACTOR_DEDUP") != 0;
    const uint64_t now = texture_frame_no();
    const uint64_t model = dlss_actor::key(k.vbuf, k.ibuf, k.count, k.base_vertex, dedup ? 0ull : k.program, 0);
    // (ACT5: O(1) dedup hash over the exact 7 identity fields; exact field match verified on s.skins[idx])
    const auto dedup_key = [&]() -> uint64_t {
        uint64_t h = (uint64_t)(uintptr_t)k.depth ^ (k.vbuf * 0x9e3779b97f4a7c15ull) ^ (k.ibuf * 0xbf58476d1ce4e5b9ull) ^
                     (k.object * 0x94d049bb133111ebull) ^ (k.bones * 0x517cc1b727220a95ull) ^
                     ((uint64_t)(uint32_t)k.count << 32) ^ (uint32_t)k.base_vertex ^ (now * 0x2545f4914f6cdd1dull);
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ull;
        return h ^ (h >> 27);
    };
    const uint64_t dh = dedup ? dedup_key() : 0ull;
    const auto is_dup_locked = [&]() -> bool {
        const uint32_t mask = State::kFrameTab - 1, gen = s.frame_tab_gen;
        uint32_t slot = (uint32_t)dh & mask;
        for (uint32_t probe = 0; probe < State::kFrameTab; probe++, slot = (slot + 1) & mask) {
            if (s.dedup_gen[slot] != gen) return false;
            if (s.dedup_hash[slot] != dh) continue;
            const size_t idx = s.dedup_idx[slot];
            if (idx >= s.skins.size()) continue;
            auto& o = s.skins[idx];
            if (o.frame == now && o.k.depth == k.depth && o.k.vbuf == k.vbuf && o.k.ibuf == k.ibuf &&
                o.k.count == k.count && o.k.base_vertex == k.base_vertex && o.k.object == k.object &&
                o.k.bones == k.bones && o.k.program != k.program) {
                if (k.blended) o.k.blended = true;   // (G10: preserve alpha-blended flag across prepass+main dedup)
                return true;
            }
        }
        return false;
    };
    uint32_t nbones = 0, extra_fmt = 0;
    {
        take();
        std::lock_guard lk(s.mu, std::adopt_lock);
        if (dedup && !s.skins.empty() && is_dup_locked()) return spent();
        // (only the bones its vertices use are taken; 2026-12-02, ACT1: raised cap 280 -> 512 because Adult Link's
        // bone palette is 13488 bytes = 281 bones and three of his sub-meshes use R16UI joint indices > 255.
        // 2026-12-02, ACT3: never permanently cache bones_used()==0 in model_bones, and fall back to the full palette
        // size when bones_used() fails so a streaming/bounds glitch never drops an actor mesh for the whole session.
        // 2026-12-02, ACT4: cache extra_fmt (kTriple/kPair/kNormWeight) from bones_used() to strip 0xFF padding in
        // 3-bone/7-bone RGBA8 weight attributes. RX_VK_DLSS_ACTOR_PAD_FIX=0 reverts.)
        static const bool bones_fb = env_switch("RX_VK_DLSS_ACTOR_BONES_FALLBACK") != 0;
        static const bool diag = env_switch("RX_VK_DLSS_ACTOR_DIAG") > 0;
        const uint32_t pal_cap = (uint32_t)std::min<uint64_t>(k.bones_size / 48, 512);
        auto mb = s.model_bones.find(model);
        uint32_t used = 0;
        if (mb != s.model_bones.end()) {
            used = mb->second.nbones;
            extra_fmt = mb->second.extra_fmt;
        } else {
            const char* fail_why = nullptr;
            used = bones_used(k, &extra_fmt, diag ? &fail_why : nullptr);
            if (used > 0) {
                if (s.model_bones.size() > 4096) s.model_bones.clear();
                s.model_bones.emplace(model, State::ModelInfo{used, extra_fmt});
            } else {
                static int fb_logged = 0;
                if (diag && fb_logged < 24) {
                    fb_logged++;
                    logf("vk: actor-diag bones_used=0 (%s) prog=%016llx n=%d it=%d bv=%d vb=%llx/%llu/s%u ib=%llx bones=%llx/%llu -> %s(%u)",
                         fail_why ? fail_why : "?", (unsigned long long)k.program, k.count, k.itype, k.base_vertex,
                         (unsigned long long)k.vbuf, (unsigned long long)k.vsize, k.stride, (unsigned long long)k.ibuf,
                         (unsigned long long)k.bones, (unsigned long long)k.bones_size,
                         bones_fb ? "fallback" : "drop", bones_fb ? pal_cap : 0u);
                }
                if (bones_fb) used = pal_cap;
            }
        }
        nbones = std::min(used, pal_cap);
        if (!nbones) return spent();
    }
    // (its pose as this draw sees it: the origin and bones at the stream's place (ub_read: the submission's memory with the
    // uniform updates before here over it). Copied from the game's memory at the upscale instead, a draw's pose could be another
    // frame's or another draw's (the place pair_by_place needs, too). RX_VK_DLSS_ACTOR_LIVE=1: as before, for an A/B.
    // Read without the lock, into this thread's own buffer (its room kept from draw to draw); the lock is taken only to add it
    // to the frame's poses. ub_read is this recording thread's view of the stream, as the draw's own reads of its uniforms.
    // A limit: this reads what the CPU wrote, the submission's memory and the stream's inline uniform updates, so it holds for
    // bone palettes and object blocks the game writes on the CPU. Nothing here checks that no palette is written on the GPU
    // (a buffer copy or a compute pass earlier in the stream): one that is would read stale and still count as read at the
    // draw, where the copy at the upscale, from the GPU's buffer, has it right. RX_VK_DLSS_ACTOR_LIVE=1 takes that copy for
    // every draw)
    static const bool live = env_switch("RX_VK_DLSS_ACTOR_LIVE") == 1;
    thread_local std::vector<uint8_t> pose;
    bool read = false;
    if (!live) {
        pose.resize(16 + (size_t)nbones * 48);
        read = ub_read(k.object + 0x40, pose.data(), 12) && ub_read(k.bones, pose.data() + 16, (uint64_t)nbones * 48);
    }
    take();
    std::lock_guard lk(s.mu, std::adopt_lock);
    if (s.skins.size() >= 512) s.skins.clear();   // (no upscale for a while: what was kept is stale)
    if (s.skins.empty()) {
        s.pose_bytes.clear();    // (a frame's first: the poses read before are gone with their skins)
        s.reset_frame_tabs();
    }
    if (dedup && !s.skins.empty() && is_dup_locked()) return spent();
    State::Skin d;
    d.k = k;
    d.k.formats |= extra_fmt;   // (ACT4: strip 0xFF padding on 3/7-bone RGBA8 weight sets)
    d.frame = now;
    d.nbones = nbones;
    if (read) {
        d.pose = (uint32_t)s.pose_bytes.size();
        s.pose_bytes.insert(s.pose_bytes.end(), pose.begin(), pose.end());
    }
    // (ACT5: O(1) model copy count via generation-stamped table)
    const uint64_t mtag = model >> 8;
    int nth = 0;
    {
        const uint32_t mask = State::kFrameTab - 1, gen = s.frame_tab_gen;
        uint32_t slot = (uint32_t)(mtag ^ (mtag >> 17)) & mask;
        for (uint32_t probe = 0; probe < State::kFrameTab; probe++, slot = (slot + 1) & mask) {
            if (s.nth_gen[slot] != gen) {
                s.nth_gen[slot] = gen, s.nth_model[slot] = mtag, s.nth_cnt[slot] = 1;
                nth = 0;
                break;
            }
            if (s.nth_model[slot] == mtag) {
                nth = (int)s.nth_cnt[slot]++;
                break;
            }
        }
    }
    d.key = dlss_actor::key(k.vbuf, k.ibuf, k.count, k.base_vertex, dedup ? 0ull : k.program, nth);
    const uint16_t new_idx = (uint16_t)s.skins.size();
    s.skins.push_back(std::move(d));
    if (dedup) {
        const uint32_t mask = State::kFrameTab - 1, gen = s.frame_tab_gen;
        uint32_t slot = (uint32_t)dh & mask;
        for (uint32_t probe = 0; probe < State::kFrameTab; probe++, slot = (slot + 1) & mask) {
            if (s.dedup_gen[slot] != gen) {
                s.dedup_gen[slot] = gen, s.dedup_hash[slot] = dh, s.dedup_idx[slot] = new_idx;
                break;
            }
        }
    }
    spent();
}

void temporal_note_rigid_draw(const SkinnedDraw& k) {
    static const bool off = env_switch("RX_VK_DLSS_ACTORS") == 0 || env_switch("RX_VK_DLSS_ACTOR_RIGID") == 0;
    if (off || !temporal_wanted() || !k.depth || !k.object || k.object_size < 0x4c) return;
    State& s = st();
    const int64_t t0 = prof_now();   // (ACT6c: invariant RDTSC; avoids ~5,000 clock_gettime syscalls/frame in Kokiri)
    int64_t waited = 0;
    const auto take = [&] {
        if (s.mu.try_lock()) return;
        const int64_t w = prof_now();
        s.mu.lock();
        waited += prof_now() - w;
    };
    const auto spent = [&] { s.actor_ns += prof_now() - t0 - waited; };
    const uint64_t now = texture_frame_no();
    // Deduplicate prepass + main pass (and previously-skipped static identity chunks via UINT16_MAX) before ub_read().
    uint64_t dh = (uint64_t)(uintptr_t)k.depth ^ (k.vbuf * 0x9e3779b97f4a7c15ull) ^ (k.ibuf * 0xbf58476d1ce4e5b9ull) ^
                  (k.object * 0x94d049bb133111ebull) ^ ((uint64_t)(uint32_t)k.count << 32) ^
                  (uint32_t)k.base_vertex ^ (now * 0x2545f4914f6cdd1dull);
    dh ^= dh >> 30;
    dh *= 0xbf58476d1ce4e5b9ull;
    dh ^= dh >> 27;
    const auto is_dup_locked = [&]() -> bool {
        if (s.rigid_tab_frame != now) return false;
        const uint32_t mask = State::kRigidTab - 1, gen = s.rigid_dedup_gen_val;
        uint32_t slot = (uint32_t)dh & mask;
        for (uint32_t probe = 0; probe < State::kRigidTab; probe++, slot = (slot + 1) & mask) {
            if (s.rigid_dedup_gen[slot] != gen) return false;
            if (s.rigid_dedup_hash[slot] != dh) continue;
            const uint16_t raw = s.rigid_dedup_idx[slot];
            if (raw == UINT16_MAX) return k.bones == 0;   // (ACT6c: already seen & skipped as static identity on prepass)
            if (raw >= s.rigids.size()) continue;
            const auto& o = s.rigids[raw];
            if (o.frame == now && o.k.depth == k.depth && o.k.vbuf == k.vbuf && o.k.ibuf == k.ibuf &&
                o.k.count == k.count && o.k.base_vertex == k.base_vertex && o.k.object == k.object &&
                o.k.program != k.program && (o.k.bones != 0 || k.bones == 0))
                return true;
        }
        return false;
    };
    const auto insert_dedup_locked = [&](uint16_t val) {
        if (s.rigid_tab_frame != now) {
            s.rigids.clear();
            s.reset_rigid_tab();
            s.rigid_tab_frame = now;
        }
        if (s.rigid_dedup_entries >= State::kRigidTab / 2) return;
        const uint32_t mask = State::kRigidTab - 1, gen = s.rigid_dedup_gen_val;
        uint32_t slot = (uint32_t)dh & mask;
        for (uint32_t probe = 0; probe < State::kRigidTab; probe++, slot = (slot + 1) & mask) {
            if (s.rigid_dedup_gen[slot] != gen) {
                s.rigid_dedup_gen[slot] = gen;
                s.rigid_dedup_hash[slot] = dh;
                s.rigid_dedup_idx[slot] = val;
                s.rigid_dedup_entries++;
                break;
            }
        }
    };
    {
        take();
        std::lock_guard lk(s.mu, std::adopt_lock);
        if (is_dup_locked()) return spent();
        if (s.rigid_tab_frame == now && s.rigids.size() >= 2048) return spent();
    }
    float u1[19]{};   // (76 bytes: 0x00..0x2F = 3x4 row-major matrix, 0x40..0x4B = grid origin xyz)
    if (!ub_read(k.object, u1, sizeof u1)) return;
    float mat[12];
    std::memcpy(mat, u1, sizeof mat);
    const float orig[3] = {u1[16], u1[17], u1[18]};
    const bool ident = mat[0] == 1.0f && mat[1] == 0.0f && mat[2] == 0.0f && mat[3] == 0.0f &&
                       mat[4] == 0.0f && mat[5] == 1.0f && mat[6] == 0.0f && mat[7] == 0.0f &&
                       mat[8] == 0.0f && mat[9] == 0.0f && mat[10] == 1.0f && mat[11] == 0.0f;
    if (ident) {
        // (ACT6c) Static world-space terrain/wall/cliff chunks have exact identity u1[0x00..0x2F] and no 1-bone u3/u4:
        // their grid origin jumps by 10-unit cells and never moves smoothly, so skip them immediately and mark dh so
        // the main pass skips ub_read() too.
        if (k.bones == 0) {
            take();
            std::lock_guard lk(s.mu, std::adopt_lock);
            insert_dedup_locked(UINT16_MAX);
            return spent();
        }
        float bm[12];
        if (!ub_read(k.bones, bm, sizeof bm)) return;
        std::memcpy(mat, bm, sizeof mat);
    }
    // Sanity-check: finite origin & matrix, reasonable bounds, non-degenerate 3x3 basis.
    for (int c = 0; c < 3; c++)
        if (!std::isfinite(orig[c]) || std::fabs(orig[c]) > 1e6f) return;
    for (int i = 0; i < 12; i++)
        if (!std::isfinite(mat[i])) return;
    if (std::fabs(mat[3]) > 1e6f || std::fabs(mat[7]) > 1e6f || std::fabs(mat[11]) > 1e6f) return;
    for (int r = 0; r < 3; r++) {
        const float l2 = mat[r * 4] * mat[r * 4] + mat[r * 4 + 1] * mat[r * 4 + 1] + mat[r * 4 + 2] * mat[r * 4 + 2];
        if (!(l2 >= 1e-6f && l2 <= 1e6f)) return;
    }
    const float det = mat[0] * (mat[5] * mat[10] - mat[6] * mat[9]) -
                      mat[1] * (mat[4] * mat[10] - mat[6] * mat[8]) +
                      mat[2] * (mat[4] * mat[9] - mat[5] * mat[8]);
    if (!std::isfinite(det) || std::fabs(det) < 1e-9f) return;
    State::Rigid r;
    r.k = k;
    r.frame = now;
    r.model = dlss_actor::key(k.vbuf, k.ibuf, k.count, k.base_vertex, 0ull, 0) >> 8;
    std::memcpy(r.pose, orig, 12);
    std::memset(r.pose + 12, 0, 4);
    std::memcpy(r.pose + 16, mat, 48);
    r.place[0] = orig[0] + mat[3];
    r.place[1] = orig[1] + mat[7];
    r.place[2] = orig[2] + mat[11];
    uint64_t ph = r.model ^ 0x9e3779b97f4a7c15ull;
    uint32_t pw[16];
    std::memcpy(pw, r.pose, 64);
    for (int i = 0; i < 16; i++) {
        ph ^= (uint64_t)pw[i] + 0x9e3779b97f4a7c15ull + (ph << 6) + (ph >> 2);
        ph *= 0xff51afd7ed558ccdull;
    }
    r.pose_hash = ph ^ (ph >> 31);
    take();
    std::lock_guard lk(s.mu, std::adopt_lock);
    if (s.rigid_tab_frame != now) {
        s.rigids.clear();
        s.reset_rigid_tab();
        s.rigid_tab_frame = now;
    }
    if (s.rigids.size() >= 2048 || is_dup_locked()) return spent();
    const uint16_t new_idx = (uint16_t)s.rigids.size();
    s.rigids.push_back(std::move(r));
    insert_dedup_locked(new_idx);
    spent();
}

void temporal_ptcl_before(VkCommandBuffer cmd, Texture* color0, uint32_t level, uint32_t layer,
                          void (*end_pass_fn)(VkCommandBuffer)) {
    static const bool on = env_switch("RX_VK_DLSS_PARTICLES") > 0;
    if (!on || !temporal_wanted() || !color0 || !color0->image || !(color0->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ||
        color0->samples != VK_SAMPLE_COUNT_1_BIT || color0->type != VK_IMAGE_TYPE_2D)
        return;
    const uint64_t now = texture_frame_no();
    State& s = st();
    std::lock_guard lk(s.mu);
    if (s.ptcl_pre_frame == now) return;
    if (now < s.ptcl_retry_at) return;
    const uint32_t w = std::max(1u, color0->width >> level), h = std::max(1u, color0->height >> level);
    if (end_pass_fn) end_pass_fn(cmd);
    if (!s.ptcl_pre.image || s.ptcl_pre.width != w || s.ptcl_pre.height != h || s.ptcl_pre.format != color0->format) {
        if (!mblur_room()) {
            s.ptcl_retry_at = now + 600;
            return;
        }
        if (!make_lens_image(cmd, s.ptcl_pre, color0->format, w, h)) {
            s.ptcl_retry_at = now + 600;
            return;
        }
    }
    full_barrier(cmd);
    const VkImageCopy c{{VK_IMAGE_ASPECT_COLOR_BIT, level, layer, 1}, {0, 0, 0},
                        {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {w, h, 1}};
    vkCmdCopyImage(cmd, color0->image, VK_IMAGE_LAYOUT_GENERAL, s.ptcl_pre.image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
    full_barrier(cmd);
    s.ptcl_pre_frame = now;
    s.ptcl_pre_tex = color0;
}

void temporal_note_ptcl_draw(const PtclDraw& pd) {
    static const bool on = env_switch("RX_VK_DLSS_PARTICLES") > 0;
    static const bool fx_log = env_switch("RX_VK_FG_FX_LOG") > 0;
    static std::atomic<int> diag_fail{0}, diag_ok_c14{0}, diag_ok_ssbo{0};
    auto note_fail = [&](const char* why, uint64_t a = 0, uint64_t b = 0) {
        if (fx_log && diag_fail.fetch_add(1, std::memory_order_relaxed) < 8)
            logf("vk: ptcl-diag skip (%s) prog=%016llx inst=%d s1=%llu s2=%llu a=%llu b=%llu", why,
                 (unsigned long long)pd.program, pd.instances, (unsigned long long)pd.ssbo1_size,
                 (unsigned long long)pd.ssbo2_size, (unsigned long long)a, (unsigned long long)b);
    };
    if (!on || !temporal_wanted() || !pd.depth || !pd.c14 || pd.c14_size < 0x170 || !pd.ssbo1 || pd.ssbo1_size < 256 ||
        !pd.ssbo2 || pd.ssbo2_size < 16 || pd.instances <= 0)
        return;
    float c14[92]{};   // (0x170 bytes: 0..15 col-major emitter mat4, 80..81 base scale, 88..89 emitter scale)
    if (!ub_read(pd.c14, c14, sizeof c14)) {
        note_fail("c14_read");
        return;
    }
    bool c14_ok = true;
    for (int i = 0; i < 15; i++)
        if ((i & 3) != 3 && !std::isfinite(c14[i])) c14_ok = false;
    const float c14_basis = c14[0] * c14[0] + c14[1] * c14[1] + c14[2] * c14[2] +
                            c14[4] * c14[4] + c14[5] * c14[5] + c14[6] * c14[6] +
                            c14[8] * c14[8] + c14[9] * c14[9] + c14[10] * c14[10];
    if (!(c14_basis > 1e-6f)) c14_ok = false;
    const float sx_mul = c14[80] * c14[88], sy_mul = c14[81] * c14[89];
    if (!std::isfinite(sx_mul) || !std::isfinite(sy_mul)) {
        note_fail("c14_scale");
        return;
    }
    // (Divided-instance shaders like poe_21ad3cb6c847cbb5 divide InstanceIndex by 8 so ssbo2 holds inst/8 entries;
    // clamp to ssbo2_size / 16 and cap to 32 per draw / 128 per frame to keep replay-thread CPU cost negligible.)
    const int n = std::min<int>(pd.instances, std::min<int>(32, (int)(pd.ssbo2_size / 16)));
    if (n <= 0) {
        note_fail("ssbo2_small", pd.instances, pd.ssbo2_size);
        return;
    }
    uint32_t idx_buf[32 * 4];
    if (!memory_read_as_submitted(pd.ssbo2, idx_buf, (uint64_t)n * 16)) {
        note_fail("ssbo2_read", (uint64_t)n * 16, pd.ssbo2);
        return;
    }
    const uint64_t now = texture_frame_no();
    State& s = st();
    std::lock_guard lk(s.mu);
    if (s.ptcls_frame != now) {
        s.ptcls.clear();
        s.ptcls_frame = now;
    }
    if (s.ptcls.size() >= 128) return;
    float pblk[64]{};   // (256-byte nn::vfx particle record: 4..15 row-major 3x4 spawn mat, 32..34 pos, 48..49 scale, 59 spawn_time)
    int added = 0;
    for (int i = 0; i < n && s.ptcls.size() < 128; i++) {
        const uint32_t pidx = idx_buf[i * 4];
        if ((uint64_t)(pidx + 1) * 256 > pd.ssbo1_size) {
            if (i == 0) note_fail("pidx_oob", pidx, pd.ssbo1_size);
            continue;
        }
        if (!memory_read_as_submitted(pd.ssbo1 + ((uint64_t)pidx << 8), pblk, sizeof pblk)) {
            if (i == 0) note_fail("ssbo1_read", pidx);
            continue;
        }
        const float px = pblk[32], py = pblk[33], pz = pblk[34];
        const float psx = pblk[48], psy = pblk[49];
        if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz) || !std::isfinite(psx) || !std::isfinite(psy))
            continue;
        const float rx = 0.5f * std::fabs(psx * sx_mul);
        const float ry = 0.5f * std::fabs(psy * sy_mul);
        // Pixel-exact delta = |post - pre| already eliminates background smear; reject only giant > 1.5 m sky/fog quads.
        if (!(rx > 1e-4f && ry > 1e-4f) || rx > 1.50f || ry > 1.50f) continue;
        bool ssbo_mat_ok = true;
        for (int m = 4; m < 16; m++)
            if (!std::isfinite(pblk[m])) ssbo_mat_ok = false;
        const float sm_basis = pblk[4] * pblk[4] + pblk[5] * pblk[5] + pblk[6] * pblk[6] +
                               pblk[8] * pblk[8] + pblk[9] * pblk[9] + pblk[10] * pblk[10] +
                               pblk[12] * pblk[12] + pblk[13] * pblk[13] + pblk[14] * pblk[14];
        if (!(sm_basis > 1e-6f)) ssbo_mat_ok = false;
        const bool used_ssbo = (pd.use_ssbo_mat && ssbo_mat_ok) || (!c14_ok && ssbo_mat_ok);
        if (!used_ssbo && !c14_ok) continue;
        float wx = 0.0f, wy = 0.0f, wz = 0.0f;
        if (used_ssbo) {
            // FOLLOW_TYPE_NONE (cb=0xe001, 7/7 Poe shaders): per-particle 3x4 row-major spawn matrix at ssbo1+0x10..0x3F.
            wx = px * pblk[4] + py * pblk[5] + pz * pblk[6] + pblk[7];
            wy = px * pblk[8] + py * pblk[9] + pz * pblk[10] + pblk[11];
            wz = px * pblk[12] + py * pblk[13] + pz * pblk[14] + pblk[15];
        } else {
            // FOLLOW_TYPE_ALL (cb=0x6001, Navi etc.): column-major emitter mat4 in c14[0..15].
            wx = px * c14[0] + py * c14[4] + pz * c14[8] + c14[12];
            wy = px * c14[1] + py * c14[5] + pz * c14[9] + c14[13];
            wz = px * c14[2] + py * c14[6] + pz * c14[10] + c14[14];
        }
        if (!std::isfinite(wx) || !std::isfinite(wy) || !std::isfinite(wz) || std::fabs(wx) > 1e5f || std::fabs(wy) > 1e5f ||
            std::fabs(wz) > 1e5f)
            continue;
        uint32_t spawn_bits = 0;
        std::memcpy(&spawn_bits, &pblk[59], 4);
        uint64_t uid = pd.program ^ ((uint64_t)pidx * 0x9e3779b97f4a7c15ull) ^ ((uint64_t)spawn_bits * 0xbf58476d1ce4e5b9ull);
        uid ^= uid >> 30;
        uid *= 0xbf58476d1ce4e5b9ull;
        uid ^= uid >> 27;
        State::Ptcl item{};
        item.depth = pd.depth;
        item.uid = uid;
        item.pos[0] = wx, item.pos[1] = wy, item.pos[2] = wz;
        item.rx = std::clamp(rx, 0.03f, 1.50f);
        item.ry = std::clamp(ry, 0.03f, 1.50f);
        item.additive = pd.additive;
        s.ptcls.push_back(item);
        added++;
        if (fx_log && (used_ssbo ? (diag_ok_ssbo.fetch_add(1, std::memory_order_relaxed) < 5)
                                 : (diag_ok_c14.fetch_add(1, std::memory_order_relaxed) < 3))) {
            logf("vk: ptcl-diag ok prog=%016llx pidx=%u wpos=(%.2f,%.2f,%.2f) r=(%.2f,%.2f) ssbo_mat=%d add=%d n=%d",
                 (unsigned long long)pd.program, pidx, wx, wy, wz, item.rx, item.ry, used_ssbo ? 1 : 0, pd.additive ? 1 : 0, n);
        }
    }
    if (!added) note_fail("zero_valid", n, idx_buf[0]);
}

namespace {
/// The Upscaler's Off: the gameplay upscale's input stretched into its output, in place of the network (temporal_upscale's
/// dispatches, found the same way). known: one of the gameplay networks by its key; else a network of that shape, taken only
/// when its input is this frame's scene (the camera temporal_note_scene_draw took) and its output the picture. true: written
bool stretch(VkCommandBuffer cmd, uint64_t key, bool known, Texture* in, VkImageView in_view, Texture* out, VkImageView out_view,
             uint32_t out_level) {
    State& s = st();
    std::lock_guard lk(s.mu);
    if (!in || !in_view || !out || !out_view || !temporal_colour_pair(in->format, out->format)) return false;
    const bool rgba = out->format == VK_FORMAT_R16G16B16A16_SFLOAT;
    const uint32_t ow = std::max(1u, out->width >> out_level), oh = std::max(1u, out->height >> out_level);
    if (ow < in->width || oh < in->height) return false;   // (never a network that makes its picture smaller)
    if (!known) {
        // (the gameplay networks' formats, a picture larger than the input, and the input this frame's scene: as above)
        if (ow <= in->width) return false;
        note_output(out, out_level);
        const Camera& c = s.cam;
        if (!c.valid || texture_frame_no() - c.frame > 1 || in->width != c.width || in->height != c.height) return false;
    } else {
        note_output(out, out_level);
    }
    s.cam.valid = false;   // (each frame's own camera)
    if (!make_pipelines() || (rgba && !make_rgba_stretch())) {
        static bool told = false;
        if (!told) told = true, logf("vk: upscaler: Off: its shader was not made: the game's upscale runs");
        return false;
    }
    struct Disturbed {   // (the program's descriptor pushes are gone from the bind point and are pushed again)
        ~Disturbed() { descriptors_disturbed(); }
    } disturbed;
    full_barrier(cmd);   // (the scene's colour, written before)
    const int32_t pc[2] = {(int32_t)ow, (int32_t)oh};
    const VkDescriptorImageInfo info[2] = {{s.linear, in_view, VK_IMAGE_LAYOUT_GENERAL},
                                           {VK_NULL_HANDLE, out_view, VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet w[2]{{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
    w[0].dstBinding = 0, w[0].descriptorCount = 1, w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w[0].pImageInfo = &info[0];
    w[1].dstBinding = 1, w[1].descriptorCount = 1, w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    w[1].pImageInfo = &info[1];
    const VkPipeline pipe = rgba ? s.stretch_rgba : s.out;
    const VkPipelineLayout layout = rgba ? s.stretch_rgba_layout : s.out_layout;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 2, w);
    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
    vkCmdDispatch(cmd, (ow + 7) / 8, (oh + 7) / 8, 1);
    full_barrier(cmd);
    // (the log: once, and again at another size, as the dynamic resolution or the Render resolution row moves it)
    static uint64_t told = 0;
    static VkFormat told_format = VK_FORMAT_UNDEFINED;
    const uint64_t sizes = (uint64_t)in->width << 48 | (uint64_t)in->height << 32 | (uint64_t)ow << 16 | oh;
    if (told != sizes || told_format != out->format) {
        told = sizes, told_format = out->format;
        logf("vk: upscaler: Off: network %016llx left out, its input stretched linearly (%ux%u -> %ux%u), %s output",
             (unsigned long long)key, in->width, in->height, ow, oh, rgba ? "RGBA16F" : "packed");
    }
    return true;
}
}  // namespace

bool temporal_upscale(VkCommandBuffer cmd, uint64_t key, bool known, Texture* in, VkImageView in_view, Texture* out,
                      VkImageView out_view, uint32_t out_level) {
    const int mode = temporal_mode();
    if (mode == ur::GAME) return temporal_off() && stretch(cmd, key, known, in, in_view, out, out_view, out_level);
    State& s = st();
    std::lock_guard lk(s.mu);
    if (!known) {   // (another network of the upscale's shape: only the scene into the picture, the rest untouched and unsaid)
        const Camera& c = s.cam;
        // (the gameplay networks' own formats: they sample the scene's B10G11R11 colour and write the B10G11R11 picture.
        // Other cooperative-matrix networks of the same shape (one RGBA8 into A2B10G10R10, RGB9E5 into B10G11R11) are not it)
        if (!in || !out || !temporal_colour_pair(in->format, out->format) ||
            (out->width >> out_level) <= in->width)
            return false;
        note_output(out, out_level);
        // (one in the gameplay networks' formats whose input is not this frame's scene: counted for the status line)
        if (!c.valid || texture_frame_no() - c.frame > 1 || in->width != c.width || in->height != c.height)
            return s.status_passed++, false;
        static std::atomic<uint64_t> told{0};
        if (told.exchange(key) != key) logf("vk: upscaler: network %016llx is the gameplay upscale (%ux%u -> %ux%u)",
                                            (unsigned long long)key, in->width, in->height, out->width >> out_level,
                                            out->height >> out_level);
    }
    free_dead(false);
    if (known && in && out && temporal_colour_pair(in->format, out->format)) note_output(out, out_level);
    const Camera cam = s.cam;
    s.cam.valid = false;   // (each frame's own camera)
    struct SkinsDone {     // (the skinned draws, each frame's own too: actor_motion takes them, or they go here)
        State& s;
        ~SkinsDone() { s.skins.clear(); s.rigids.clear(); s.reset_rigid_tab(); }
    } skins_done{s};

    Engine& engine = engine_of(mode);
    if (!engine.e || engine.failed) return fail("it failed earlier");
    s.asked = texture_frame_no(), s.holding = true;   // (not after a failure: what it holds is let go, temporal_idle)
    if (!in || !in_view || !out || !out_view) return fail("no input or output view");
    if (!cam.valid || texture_frame_no() - cam.frame > 1) return fail("no scene camera this frame");
    if (!temporal_scene_format(cam.scene_format) || !temporal_scene_format(in->format))
        return fail("unexpected scene colour format");
    const bool psycho = scene_tonemap_on() && ur::takes_psychov35(mode) &&
                        temporal_scene_format(VK_FORMAT_R16G16B16A16_SFLOAT);
    if (cam.depth_gen != texture_destroy_generation()) return fail("the scene depth may be gone");
    const uint32_t rw = in->width, rh = in->height;
    const uint32_t ow = std::max(1u, out->width >> out_level), oh = std::max(1u, out->height >> out_level);
    if (rw != cam.width || rh != cam.height) return fail("the input is not the scene's size");
    if (cam.depth->width != rw || cam.depth->height != rh || !(cam.depth->usage & VK_IMAGE_USAGE_SAMPLED_BIT) ||
        cam.depth->samples != VK_SAMPLE_COUNT_1_BIT || !(cam.depth->aspect & VK_IMAGE_ASPECT_DEPTH_BIT))
        return fail("unexpected scene depth");
    if (!temporal_colour_pair(in->format, out->format) || !dlss_checks::scene_size_fits(rw, rh, ow, oh))
        return fail("unexpected output");
    if (!engine.started) engine.started = true, engine.ok = engine.e->start();
    if (!engine.ok) {
        engine.failed = true;
        return fail("not available");
    }
    if (!make_pipelines()) {
        engine.failed = true;
        return fail("its shaders were not made");
    }
    const VkImageView dview = depth_view(cam.depth);
    if (!dview) return fail("no view of the scene depth");
    // Give queued small scenes three frames to reach the requested native size.
    // Some games keep a smaller scene even at full scale: then use native AA at that size.
    // Creating DLAA for that queued scene would replace the feature twice in successive frames.
    const bool entering_dlaa = mode == ur::DLAA && s.drawing == engine.e && s.drawn_mode == ur::DLSS;
    const bool queued_native = entering_dlaa && (rw != ow || rh != oh);
    const uint64_t frame = texture_frame_no();
    if (queued_native && !s.dlaa_waiting) s.dlaa_waiting = true, s.dlaa_wait_frame = frame;
    const bool wait_expired = queued_native && (frame < s.dlaa_wait_frame || frame - s.dlaa_wait_frame >= 3);
    if (wait_expired)
        logf("vk: DLAA native scene still %ux%u after three frames; using it for output %ux%u", rw, rh, ow, oh);
    const bool waiting_for_native = queued_native && !wait_expired;
    if (!waiting_for_native) s.dlaa_waiting = false;
    const int draw_mode = waiting_for_native ? ur::DLSS : mode;
    if (s.drawing != engine.e) {   // (another engine than the one before: that one's state let go, and a new history)
        if (s.drawing) {
            logf("vk: upscaler: %s in place of %s (frame %llu)", engine.e->name, s.drawing->name,
                 (unsigned long long)texture_frame_no());
            s.drawing->release();
        }
        s.drawing = engine.e;
        s.last_frame = 0;
    }
    // (DLAA, FSR's native AA: the engine at the render size, anti-aliasing alone; its picture then scaled to the output's by
    // dlss_out.comp. With them the 3D is drawn at full scale, temporal_full_scale)
    const bool native = ur::full_scale(draw_mode);
    const uint32_t dw = native ? rw : ow, dh = native ? rh : oh;
    // (from here commands are recorded, the engine's own too: whichever way this returns, the program's descriptor pushes are
    // gone from the bind point and are pushed again)
    struct Disturbed {
        ~Disturbed() { descriptors_disturbed(); }
    } disturbed;
    uint32_t iw = rw, ih = rh;
    const char* why = nullptr;
    const int ready = engine.e->prepare(cmd, rw, rh, dw, dh, native, &iw, &ih, &why);
    if (ready < 0) {
        engine.failed = true;
        return fail(why ? why : "it could not be made");
    }
    if (ready == 0) return fail(why ? why : "not this frame");
    if (psycho && (!engine.e->hdr || !engine.e->hdr()))
        return fail(ur::is_fsr4(mode)   ? "PsychoV35 waits for the native HDR FSR 4 context"
                    : ur::is_xess(mode) ? "PsychoV35 waits for the native HDR XeSS context"
                    : mode == ur::FSR3  ? "PsychoV35 waits for the native HDR FSR 3.1 path"
                                        : "PsychoV35 waits for the native HDR DLSS feature");
    const bool rgba = psycho && in->format == VK_FORMAT_R16G16B16A16_SFLOAT && out->format == VK_FORMAT_R16G16B16A16_SFLOAT;
    if (s.psycho_last != psycho || s.history_input != in->format) {
        if (psycho || s.psycho_last || s.history_input == VK_FORMAT_R16G16B16A16_SFLOAT)
            logf("vk: PsychoV35 %s: %s route; scene format %u, network input %u, output %u",
                 ur::is_fsr4(mode) ? "FSR 4" : ur::is_xess(mode) ? "XeSS" : mode == ur::FSR3 ? "FSR 3.1" : "DLSS",
                 rgba ? "RGBA16F linear" : "packed", (unsigned)cam.scene_format, (unsigned)in->format, (unsigned)out->format);
        s.psycho_last = psycho;
        s.history_input = in->format;
        s.last_frame = 0;
    }
    if (ready == 2) s.engines_made++, s.last_frame = 0;   // (made just now: a new history)
    // (NVIDIA DLSS Frame Generation through NGX copies the depth and the motion each frame, vk_dlss.cpp dlss_fg_inputs: a
    // transfer's source too, always, so the Frame generation by row can turn it on at any time)
    const VkImageUsageFlags copied = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (!make_image(cmd, s.color, VK_FORMAT_R16G16B16A16_SFLOAT, iw, ih) ||
        !make_image(cmd, s.depth, VK_FORMAT_R32_SFLOAT, iw, ih, copied) ||
        !make_image(cmd, s.motion, VK_FORMAT_R16G16_SFLOAT, iw, ih, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | copied) ||
        !make_image(cmd, s.output, VK_FORMAT_R16G16B16A16_SFLOAT, dw, dh, VK_IMAGE_USAGE_TRANSFER_DST_BIT))   // (FSR 3.1 copies in)
        return fail("its images were not made");

    // (longshot) the projection without this frame's jitter, for an engine that makes its depth constants from it (FSR 3.1), and
    // its depth reversed for FSR's passes where the near plane is at 0 (fsr3_math.h): bit 3 of the prep's flags
    float projection[16];
    std::memcpy(projection, cam.projection, sizeof projection);
    dlss_math::unjitter(projection, cam.jitter);
    bool fsr_flip = false;
    fsr3_math::Camera fsr_cam{};
    bool has_fsr_cam = false;
    if (engine.e->fsr_depth) {
        if (!fsr3_math::camera_from_projection(projection, fsr_cam)) return fail("the scene's projection is not one FSR takes");
        fsr_flip = fsr_cam.flip_depth;
        has_fsr_cam = true;
    }
    const uint64_t now = texture_frame_no();
    const uint64_t last = s.last_frame;
    bool reset = !last || now - last > 2;
    uint8_t reset_reason = reset ? 1 : 0;
    float cut_val = 0.0f;
    struct {
        float reproject[16];
        float jitter[2];
        int32_t size[2];
        int32_t flags;
    } pc{};
    static const bool show_motion = getenv("RX_VK_DLSS_DEBUG") && !strcmp(getenv("RX_VK_DLSS_DEBUG"), "motion");
    // (the motion without the jitter: from this frame's jittered clip space to the frame before's without its jitter.
    // A jitter moves clip x by jitter * w: taken off the previous matrix's first two rows)
    // (the frame before's camera as the engine last drew it: the buffer's own slot for it, 0x180, holds zeros in this version)
    float previous[16];
    std::memcpy(previous, s.last_vp, sizeof previous);
    dlss_math::unjitter(previous, s.last_jitter);
    bool motion = !reset && dlss_math::reprojection(cam.current, previous, pc.reproject);
    if (!reset && !motion) reset_reason = 3;
    // (2026-12-03, CAM_CUT1 / 2026-12-07, CAM_CUT2) Catch camera cuts, room/position teleports, and sudden FOV snaps directly
    // from camera matrices so both the temporal upscaler and FSR 3.1 FI reset cleanly instead of smearing two scenes together.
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
    pc.flags = (motion ? 1 : 0) | (show_motion ? 2 : 0) | (fsr_flip ? 8 : 0);
    // (an engine made for HDR colour, as prepare made it this frame: the game's native HDR goes past 1, and the LDR pass's
    // clamp cut every highlight at the paper white, a flat picture. It is given linear light and gives it back: the HDR pair)
    const bool hdr = engine.e->hdr && engine.e->hdr();
    // The network receives perceptual colour after the scene pass: decode it even when its storage is RGBA16F.
    if (rgba && !make_rgba_output()) return fail("the RGBA16F output shader was not made");
    const VkPipeline prep_pipe = hdr ? s.prep_hdr : s.prep;
    const VkPipeline out_pipe = rgba ? s.out_rgba : hdr ? s.out_hdr : s.out;
    const VkPipelineLayout prep_layout = hdr ? s.prep_hdr_layout : s.prep_layout;
    const VkPipelineLayout out_layout = rgba ? s.out_rgba_layout : hdr ? s.out_hdr_layout : s.out_layout;

    const auto prep = [&] {
        const VkDescriptorImageInfo info[5] = {{s.point, in_view, VK_IMAGE_LAYOUT_GENERAL},
                                               {s.point, dview, ds_layout(cam.depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL)},
                                               {VK_NULL_HANDLE, s.color.view, VK_IMAGE_LAYOUT_GENERAL},
                                               {VK_NULL_HANDLE, s.depth.view, VK_IMAGE_LAYOUT_GENERAL},
                                               {VK_NULL_HANDLE, s.motion.view, VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet w[5]{};
        for (uint32_t i = 0; i < 5; i++) {
            w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w[i].dstBinding = i, w[i].descriptorCount = 1, w[i].pImageInfo = &info[i];
            w[i].descriptorType = i < 2 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, prep_pipe);
        vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, prep_layout, 0, 5, w);
        vkCmdPushConstants(cmd, prep_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        vkCmdDispatch(cmd, (rw + 7) / 8, (rh + 7) / 8, 1);
    };
    full_barrier(cmd);   // (the scene's colour and depth, written before)
    texture_transition_layout(cmd, cam.depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);   // (DS1)
    prep();
    full_barrier(cmd);
    // (what moves by itself: the skinned draws drawn again over the camera's motion, with their own)
    const int actors = actor_motion(cmd, cam, projection, previous, rw, rh, dview, motion);
    if (actors) full_barrier(cmd);
    // (2026-12-07, G1/G11, RX_VK_DLSS_PARTICLES=1) nn::vfx particle motion + depth over the scene's motion & depth.
    const int ptcls = ptcl_motion(cmd, cam, projection, previous, rw, rh, in, in_view, motion, fsr_flip);
    if (ptcls) full_barrier(cmd);
    // (2026-12-03, LENS_FG1) If OoT's Lens of Truth eye pass drew this frame, stamp zero motion and near-plane depth
    // onto the modified ring/sparkle pixels so the upscaler & FSR 3.1 FI lock the eye cleanly without ghost rings.
    if (s.lens_before_frame == now && s.lens_after_frame == now && s.lens_before.view && s.lens_after.view &&
        make_lens_pipeline()) {
        static const float lens_thresh = [] {
            const char* e = getenv("RX_VK_LENS_FG_THRESH");
            return e && *e ? std::clamp((float)atof(e), 0.005f, 1.0f) : 0.05f;
        }();
        const struct { int32_t size[2]; float thresh, near_depth; } lpc{
            {(int32_t)rw, (int32_t)rh}, lens_thresh, fsr_flip ? 0.9999f : 0.0001f};
        const VkDescriptorImageInfo linfo[4] = {
            {s.linear, s.lens_before.view, VK_IMAGE_LAYOUT_GENERAL},
            {s.linear, s.lens_after.view, VK_IMAGE_LAYOUT_GENERAL},
            {VK_NULL_HANDLE, s.depth.view, VK_IMAGE_LAYOUT_GENERAL},
            {VK_NULL_HANDLE, s.motion.view, VK_IMAGE_LAYOUT_GENERAL},
        };
        VkWriteDescriptorSet lw[4]{};
        for (uint32_t i = 0; i < 4; i++) {
            lw[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            lw[i].dstBinding = i, lw[i].descriptorCount = 1, lw[i].pImageInfo = &linfo[i];
            lw[i].descriptorType = i < 2 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.lens_pipe);
        vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.lens_layout, 0, 4, lw);
        vkCmdPushConstants(cmd, s.lens_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof lpc, &lpc);
        vkCmdDispatch(cmd, (rw + 7) / 8, (rh + 7) / 8, 1);
        full_barrier(cmd);
    }
    if (temporal_fx_wanted()) fx_finish_frame(cmd);   // (2026-12-03, FX1c: a run of additive effects still open ends here)
    if (show_motion && actors) {   // (RX_VK_DLSS_DEBUG=motion: the motion as it is now, the actors' in it)
        pc.flags = 4;
        prep();
        full_barrier(cmd);
    }
    TemporalFrame f;
    f.color = s.color.shown(), f.depth = s.depth.shown(), f.motion = s.motion.shown(), f.output = s.output.shown();
    f.render_w = rw, f.render_h = rh;
    // (the jitter in render pixels, x right and y down)
    dlss_math::jitter_to_pixels(cam.jitter, rw, rh, f.jitter);
    f.reset = reset;
    if (cam.near_z > 0.0f) f.near_z = cam.near_z, f.far_z = cam.far_z, f.fov_y = cam.fov_y;
    std::memcpy(f.projection, projection, sizeof f.projection);
    f.jitter_phases = (uint32_t)dlss_jitter_phases(rw, rh, dw, dh);
    f.depth_reversed = fsr_flip;   // (the prep wrote 1 - d: bit 3 of its flags)
    if (!s.told_camera && cam.near_z > 0.0f) {
        s.told_camera = true;
        logf("vk: upscaler: the scene's camera: near %.3f, far %.1f, vertical field of view %.1f degrees", cam.near_z,
             cam.far_z, cam.fov_y * 57.29578f);
    }
    if (!engine.e->evaluate(cmd, f)) {
        if (engine.e->retry) {   // (longshot: this frame only, TemporalEngine::retry; a new history next)
            s.last_frame = 0;
            return fail("its evaluation failed this frame");
        }
        logf("vk: %s: its evaluation failed: the game's upscale from now on", engine.e->name);
        engine.failed = true;
        return false;   // (the network writes its output over whatever the evaluation did)
    }
    full_barrier(cmd);
    // (2026-12-03, MB1) the picture blurred along its motion first when RX_VK_MBLUR asks (mblur_apply): the output pass then
    // reads the blurred copy, sharpening included; otherwise the engine's picture as before
    const VkImageView picture = mblur_apply(cmd, projection, fsr_flip, reset, motion, rw, rh) ? s.blur.view : s.output.view;
    {
        const int32_t opc[2] = {(int32_t)ow, (int32_t)oh};
        const VkDescriptorImageInfo info[2] = {{native ? s.linear : s.point, picture, VK_IMAGE_LAYOUT_GENERAL},
                                               {VK_NULL_HANDLE, out_view, VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet w[2]{{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
        w[0].dstBinding = 0, w[0].descriptorCount = 1, w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[0].pImageInfo = &info[0];
        w[1].dstBinding = 1, w[1].descriptorCount = 1, w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w[1].pImageInfo = &info[1];
        // (2026-11-23, up_sharpen: the plain picture, sharpened first when RX_VK_UP_SHARPEN asks and its pipeline is made)
        static const float gain = getenv("RX_VK_UP_SHARPEN_GAIN") ? (float)atof(getenv("RX_VK_UP_SHARPEN_GAIN")) : 2.0f;
        static const float over = getenv("RX_VK_UP_SHARPEN_OVER") ? (float)atof(getenv("RX_VK_UP_SHARPEN_OVER")) : 0.5f;
        const int pct = up_sharpen_pct();
        if (!rgba && !hdr && pct > 0 && make_sharp_pipeline()) {
            const struct { int32_t size[2]; float sharp, over; } spc{{(int32_t)ow, (int32_t)oh}, pct / 100.0f * gain,
                                                                       pct / 100.0f * over};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.out_sharp);
            vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.out_sharp_layout, 0, 2, w);
            vkCmdPushConstants(cmd, s.out_sharp_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof spc, &spc);
            up_sharpened_at.store(texture_frame_no() + 1, std::memory_order_relaxed);
        } else {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, out_pipe);
            vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, out_layout, 0, 2, w);
            vkCmdPushConstants(cmd, out_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof opc, opc);
        }
        vkCmdDispatch(cmd, (ow + 7) / 8, (oh + 7) / 8, 1);
    }
    // (NVIDIA DLSS Frame Generation through NGX, vk_dlss.cpp: this frame's depth, motion and camera for the present's made
    // frames. Nothing unless the run asked for it)
    dlss_fg_inputs(cmd, f, cam.projection, cam.current, cam.jitter, motion);
    // (2026-12-02, FSR3_INP1) When AMD FSR 3.1 runs on this temporal chain, publish our already-prepared reversed depth and
    // actor-tracked motion directly to fsr3_inputs (skipping fsr3_inputs::prepare's 27.5 MB images, fsr3_prep.comp, and take_motion copy).
    if (fsr3_inputs::share_with_temporal() && (fsr3fi::frames_wanted() || fsr3_inputs::fg_wanted()) && has_fsr_cam &&
        iw == rw && ih == rh && s.depth.view && s.motion.view) {
        fsr3_inputs::publish_temporal(s.color.view, s.depth.view, s.depth.image, s.motion.view, s.motion.image, rw, rh,
                                      f.jitter, fsr_cam, reset, now, cmd, reset_reason, cut_val, s.faded_near_actor);
    } else if (motion && (fsr3fi::frames_wanted() || fsr3_inputs::fg_chain_wanted()) && f.motion.image) {
        const bool took = fsr3_inputs::take_motion(cmd, f.motion.image, rw, rh);
        static bool told = false;
        if (took && !told) told = true, logf("vk: frame generation: the chain's motion (the skinned draws' own in it: %d this frame)", actors);
    }
    s.last_frame = now;
    s.drawn_mode = draw_mode;
    s.last_jitter[0] = cam.jitter[0], s.last_jitter[1] = cam.jitter[1];
    // (for the status line, temporal_status: the jitter the engine was given, in render pixels)
    s.status_jitter[0] = f.jitter[0], s.status_jitter[1] = f.jitter[1], s.status_motion = motion;
    s.status_drawn++;

    std::memcpy(s.last_vp, cam.current, sizeof s.last_vp);
    std::memcpy(s.last_proj, projection, sizeof s.last_proj);
    s.jitter.publish(rw, rh, (uint32_t)dlss_jitter_phases(rw, rh, dw, dh), now);
    if (s.reason) logf("vk: %s draws the upscale again (frame %llu)", engine.e->name, (unsigned long long)now);
    s.reason = nullptr;
    // (RX_VK_DLSS_DEBUG=alternate, a test's reference: every other frame the game's own upscale over the engine's, which still
    // draws and keeps its history. A frame of it then has the game's picture of the frames either side to be measured against)
    static const bool alternate = getenv("RX_VK_DLSS_DEBUG") && !strcmp(getenv("RX_VK_DLSS_DEBUG"), "alternate");
    if (alternate && (now & 1)) return false;
    // (2026-11-28, LB2) The share the upscaler really draws from, render width of output width in 1/10000 to the nearest 1 %:
    // the base PS5's 1746 of 1920 is 9100 where the Render resolution row reads 100 %. The texture LOD bias follows it
    // (upscale_lod_bias), the samplers made again when it changes
    if (ow) {
        const int share = (int)((uint64_t)rw * 100u / ow) * 100;
        if (temporal_share.exchange(share, std::memory_order_acq_rel) != share) samplers_changed();
    }
    if (s.told_first != engine.e) {
        s.told_first = engine.e;
        logf("vk: %s draws OoT's upscale: %ux%u -> %ux%u%s", name_of(mode), rw, rh, ow, oh,
             show_motion ? " (its motion shown)" : "");
    }
    return true;
}

/// (2026-11-23) Whether the upscaler sharpened the 3D in the last few frames (up_sharpen): the window's Sharpness then leaves
/// the picture alone (vk_framegen.cpp), so the 3D is not sharpened twice and the HUD not at all
bool upscaler_sharpened_recently() {
    const uint64_t at = up_sharpened_at.load(std::memory_order_relaxed);
    return at && texture_frame_no() + 1 - at <= 3;
}
} // namespace mkwvk
