// Frame interpolation (RX_VK_FRAMEGEN=1; off by default): frames made between the game's, from its last two, shown in
// between by a display thread, so a game at 60 fps is shown at 120 (RX_VK_FRAMEGEN_MULT=3: 180). The WebGPU
// renderer's (gpu/render/rx_framegen.cpp, whose comments explain it), on Vulkan:
//   1. each frame is copied (it may be drawn over next frame) and reduced to quarter-size luma;
//   2. block matching: a vector per 16x16 pixels within +-32 pixels (RX_VK_FRAMEGEN_RADIUS quarter texels, default
//      8), then a 3x3 median of them;
//   3. each in-between frame at time t blends the last frame moved back along t and the new one forward along 1 - t.
// Recorded into the present's own recording, after the game's work; the display thread shows the made frames and
// then the game's, evenly over the game's recent frame time, about one frame behind the game. Loading hitches
// (frames over 100 ms apart) are not interpolated.
#include <algorithm>
#ifdef __PROSPERO__
#include <pthread.h>
extern "C" int scePthreadGetprio(pthread_t, int*) __attribute__((weak));   // (PR1: libkernel)
extern "C" int scePthreadSetprio(pthread_t, int) __attribute__((weak));
extern "C" volatile int hos_dump_pad_presses;   // (FD6: host/nn_hid.c, the L1 + R1 + R3 presses)
extern "C" int hos_vi_fps_now(void);           // (MU2: host/nn_vi.c, the cap the pacing runs at now)
#ifdef __PROSPERO__
extern "C" int hos_ps5_mem_emergency(void);     // (FV1: host/ps5/win32_ps5.c, the memory guard's emergency)
extern "C" uint64_t hos_ps5_direct_room(void);  // (FVG1: host/ps5/win32_ps5.c, the title's free direct memory in all)
#endif
#endif
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <string>
#include <vector>
#include <mutex>
#include <thread>

#include <cmath>

#include "vk_framegen.h"
#include "vk_antilag.h"   // (AMD Anti-Lag 2: which game frame a set shows, antilag_frame / antilag_present_frame)
#include "vk_dlss.h"   // (NVIDIA DLSS Frame Generation through NGX: dlss_fg_frames)
#include "vk_reflex.h"   // (NVIDIA Reflex: which game frame a set shows, reflex_frame / reflex_present_frame)
#include "vk_fsr3_inputs.h"   // (AMD FSR 3.1 frame interpolation's depth and motion)
#include "vk_fsr3fi.h"
#include "vk_menu.h"
#include "vk_present_rect.h"
#include "crt_policy.h"
#include "vk_gprof.h"
#include "vk_texture.h"
#include "vk_temporal.h"   // (FX1: temporal_fx_mask, the frame's additive effects)
#include <vk_mem_alloc.h>
namespace mkwvk {
extern VmaAllocator vma;   // (vk_vma.cpp)
}

#include "vk_builtin_spv.h"   // (RX_VK_SHADER_DIR)
#include "shaders/fg_copy_comp_spv.h"
#include "shaders/fg_flow_comp_spv.h"
#include "shaders/fg_luma_comp_spv.h"
#include "shaders/fg_median_comp_spv.h"
#include "shaders/fg_scale_comp_spv.h"
#include "shaders/fg_scale_pq_comp_spv.h"   // (fg_scale.comp with FG_SCALE_PQ: an RGB10A2 destination)
#include "shaders/fg_synth_comp_spv.h"
#include "shaders/fg_down_comp_spv.h"     // (FP1: the coarse-to-fine motion search, fg_down.comp, fg_pflow.comp, fg_synth2.comp)
#include "shaders/fg_pflow_comp_spv.h"
#include "shaders/fg_synth2_comp_spv.h"
#include "shaders/fg_synth3_comp_spv.h"
#include "shaders/fg_gate_comp_spv.h"           // (CG2: the confidence gate after the synth)
#include "shaders/fg_fade_fit_comp_spv.h"       // (FL1/FC1: one model of each pair's fade for the whole picture)
#include "shaders/fg_scatter_comp_spv.h"        // (SF1: the scene's motion carried forward, the nearest surface kept)
#include "shaders/fv_compare_comp_spv.h"        // (FV1: the measuring mode's comparison)
#include "shaders/fg_hudless_comp_spv.h"         // (HUD1: the frame without its HUD; from upstream's fg_hud.comp)
#include "shaders/fg_hud_layer_comp_spv.h"       // (HUD1: how see-through the HUD is, upstream's #1565 / #1755)
#include "shaders/fg_hud_layer_rgba8_comp_spv.h"
#include "shaders/fg_hud_composite_comp_spv.h"   // (HUD1: this frame's HUD over each made frame)
#include "shaders/fg_hud_composite_rgba8_comp_spv.h"
#include "shaders/fg_hud_track_comp_spv.h"        // (HB1: the HUD's pieces and their moves)
#include "shaders/fg_hud_move_comp_spv.h"   // (HM1: the HUD that moves with the world: the speech bubbles)     // (GM1: fg_synth2.comp with the scene's own motion as a second choice)
#include <sys/stat.h>   // (FD1: mkdir for the dumps)
#ifdef __PROSPERO__
extern "C" int hos_oot_camera(double* yaw, double* pitch, int64_t* frame, int64_t* now);   // (host/hos_main.c)
extern "C" int hos_oot_menu_open(void);   // (MN2: host/oot_menu.c, the game's pause or panel menu is up)
extern "C" int hos_oot_menu_pages(void);  // (MC1: pause/panel/quick menu or a page opened from pause: Load/Save/Autosave)
extern "C" int hos_oot_pause_menu_open(void);   // (2026-12-07, G8: pause/panel/options only, excluding L1/R1 quick menus)
extern "C" int hos_oot_pause_pages(void);       // (2026-12-07, MC1+G8: pause/panel/options + Load/Save/Autosave, excluding quick menus)
extern "C" int hos_oot_quick_menu_open(void);   // (2026-12-07, G8: L1/R1 quick-select menus only)
#else
static inline int hos_oot_menu_pages(void) { return 0; }
static inline int hos_oot_pause_menu_open(void) { return 0; }
static inline int hos_oot_pause_pages(void) { return 0; }
static inline int hos_oot_quick_menu_open(void) { return 0; }
#endif
#include "shaders/hdr_encode_comp_spv.h"
#include "shaders/crt_downsample_comp_spv.h"
#include "shaders/crt_lottes_comp_spv.h"
#include "shaders/crt_hyllian_comp_spv.h"
#include "shaders/crt_zfast_comp_spv.h"
#ifndef LONGSHOT_ENV_H   // (env_on: the switches' one rule)
#include "longshot_env.h"
#endif
#include "vk_draw.h"   // (extern_guarded_shader_module, extern_guarded_compute)
#include "vk_work.h"   // (after the others: counts the commands that do GPU work, for full_barrier)

#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION   // (older Windows SDKs lack it: Windows 10 1803 and later take it)
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif

namespace mkwvk {
bool upscaler_sharpened_recently();   // (2026-11-23, vk_temporal.cpp up_sharpen: the 3D sharpened before the HUD)
int display_refresh_mhz();   // (vk_main.cpp: the window's display, mHz; outside the unnamed namespace, where it is defined)
extern std::atomic<uint32_t> present_kind;   // (vk_replay.cpp: the frame log's)
void present_last_copy(VkFence* f, int64_t* at, uint32_t* kind);   // (vk_replay.cpp, PQ0: the last present copy's fence and submit time)
extern thread_local uint64_t present_fg_value;   // (vk_replay.cpp, AC1: the set's tail on the compute queue, waited for by its copies)
extern thread_local uint64_t present_ready_value;   // (vk_replay.cpp, PQ1: the recordings' value the picture is done at)
uint64_t ps5_tex_reserve();   // (vk_texture.cpp: what is kept free for the game)
uint64_t ps5_evict_band();    // (vk_texture.cpp: the band over it)
namespace {

constexpr int kMaxMult = 8;   // (up to 8x: players asked; the made frames are allocated for the multiplier chosen only)

struct Img {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation alloc = nullptr;
    VkImageView view = VK_NULL_HANDLE;
};
struct OutSet {
    Img frame[kMaxMult];
    int made = 0;   // (frame[0..made) are made frames; frame[made] is the game's)
    bool busy = false;
    // (Auto: frame[0..shown) each at its own time, due[k] (steady clock), game[k] the game's own frame; shown < 0: the
    // fixed multipliers' frames, made + 1 of them, shown evenly)
    int shown = -1;
    int64_t due[kMaxMult] = {};
    bool game[kMaxMult] = {};
    uint64_t reflex_id = 0;   // (NVIDIA Reflex: the game frame it was made at, 0 none: its game frame is presented with it)
    uint64_t antilag_id = 0;  // (AMD Anti-Lag 2: the same, its game frame's present stage)
};
struct Job {
    OutSet* set;
    int64_t at;
    uint64_t value;   // (the recording that makes its frames)
    uint64_t fg_value = 0;   // (AC1: its tail on the compute queue, on frame generation's own timeline; 0: all on the graphics queue)
};
struct Pipe {
    VkDescriptorSetLayout set = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
};

struct State {
    bool init = false;
    std::atomic<bool> failed{false};   // also read by Reflex's game-thread eligibility check
    uint32_t w = 0, h = 0;
    Pipe copy, luma, flow, median, synth;
    VkSampler nearest = VK_NULL_HANDLE, linear = VK_NULL_HANDLE;
    Img frames[2], lumas[2], flows[2];
    OutSet sets[3];   // (one shown, one waiting its place on the line, one being made: the pacer never holds the game back)
    int cur = 0, next_set = 0;
    bool have_prev = false;
    int64_t last_at = 0;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Job> jobs;
    bool thread_started = false;
    OutSet* recorded = nullptr;   // (the set the last framegen_record filled, for framegen_queue)
    uint64_t recorded_fg = 0;     // (AC1: its tail's value on the compute queue, framegen_async_tail)
    int64_t recorded_at = 0;
    int mult = 0;   // (the multiplier the sets' frames were made for)
    int64_t game_ns = 0;     // (Auto: the game's frame time, smoothed: the delay its frames are shown at)
    int64_t slot_next = 0;   // (Auto: the display's next refresh to be given a frame, on the game's timeline)
} fg;

// (2026-11-28, FP1) The built-in generator's coarse-to-fine motion search. The block matching (fg_flow.comp) found one
// vector per 16x16 pixels within +-RX_VK_FRAMEGEN_RADIUS quarter-size texels (8: +-32 pixels): at the game's 30 frames a
// turn or a run moves the picture further than that between two frames, no vector fitted and fg_synth.comp showed the
// nearer frame as it was: the 60 felt like 30. Here the quarter-size luma is halved twice (fg_down.comp); the 1/16 level
// is searched +-RX_VK_FG_R2 texels (default 6: +-96 pixels) around no motion and around the camera's turn as the game
// reports it (host/hos_main.c, on the console), then the 1/8 and 1/4 levels +-RX_VK_FG_R1 / RX_VK_FG_R0 (2, 2) around the
// coarser vector (fg_pflow.comp), the last to a fraction of a texel: a vector per 8x8 pixels, filtered as before
// (fg_median.comp) and used by fg_synth2.comp, fg_synth.comp with its cell's size pushed. RX_VK_FG_PYRAMID=0: the block
// matching as before. RX_VK_FG_HFOV: the camera's horizontal field of view in degrees for the turn's prediction (default 70)
struct Pyr {
    bool tried = false, ok = false;
    Img l1[2], l2[2], f2, f1, f0, fm;
    Pipe down, pflow, synth2, synth3;   // (GM1: synth3, when made)
    uint32_t w1 = 0, h1 = 0, w2 = 0, h2 = 0, c0w = 0, c0h = 0, c1w = 0, c1h = 0, c2w = 0, c2h = 0;
    double last_yaw = 0, last_pitch = 0;
    int64_t last_frame = -1;
    uint64_t runs = 0, cam_runs = 0;
    float cam[2] = {0, 0};   // (FD1: the last search's camera start, for the dumps)
    Pipe gate;               // (CG2: fg_gate.comp)
    Img gate_stat;           // (CG2: 2x1 R32UI, the moved and the unexplained samples)
    bool gate_tried = false, gate_ok = false;
    bool gate_pending = false;   // (CG4: counted for this made frame, its decision not yet run)
    bool gate_force = false;     // (CG4: a cut or the menu coming or going (CUT1/MN3): the frame before as presented, whole)
    float gate_pc[3] = {};
} pyr;
void drop_img(Img& i);   // (below; CG2: drop_setup drops the gate's image)
// (2026-12-01, FL1/FC1) fg_fade_fit.comp before each made frame's synth: each pair's presented picture as one model of its scene
// (presented = T * scene + W: a fade drawn as a layer) and the new scene as one model of the last along the scene's motion
// (new = g * last + o: a fade or a light change drawn into the scene), in par (16x1 R32UI, made with the pyramid's images),
// read by fg_synth3.comp (FC1) and fg_hud_composite.comp (FL1). RX_VK_FG_FADEFIT=0: off, and the fade gate (CG3) on again
struct FadeFit {
    bool tried = false, ok = false;
    Pipe pipe;
    Img par;
} fadefit;
bool fadefit_on() {
    static const bool v = !getenv("RX_VK_FG_FADEFIT") || atoi(getenv("RX_VK_FG_FADEFIT")) != 0;
    return v;
}
// (2026-12-01, SF2) RX_VK_FG_FADECOMP=0: FC1 alone off (the synth's pictures no longer brought to the made frame's brightness
// through a fade drawn into the scene), FL1 (the fade drawn as a layer, fg_hud_composite.comp) kept: to tell the two apart
bool fadecomp_on() {
    static const bool v = !getenv("RX_VK_FG_FADECOMP") || atoi(getenv("RX_VK_FG_FADECOMP")) != 0;
    return v;
}
/// (2026-11-30, FVG1: 38.log, the measuring mode with the lab dumps: free memory fell to 482 MB in Kakariko (the dump's
/// 80 MB buffer, the bad frames' ring, the kept frames), under the game's reserve: the memory guard wrote memory out and the
/// renderer's submits took 358 ms a present for 45 s, the game frozen) The measuring mode's and the dumps' buffers are made,
/// and their copies recorded, only while more than the reserve, the band and `more` over them is free (on the console)
bool fv_room(uint64_t more) {
#ifdef __PROSPERO__
    return hos_ps5_direct_room() >= ps5_tex_reserve() + ps5_evict_band() + more;
#else
    (void)more;
    return true;
#endif
}
float fv_mv_scale = 1.0f;
// (2026-12-01, SF1) fg_scatter.comp before fg_synth3.comp: the scene's motion carried to the made frame's time with the nearest
// surface kept, and the frame before's depth as the new frame shows it (zt, vt, za: half the output's size, 6 MB at 1080p, made
// with the pyramid's images only while 64 MB over the reserve and the band is free: fv_room). dummy: a 1x1 RG16F image bound in
// vt's place when the fields are not there. RX_VK_FG_SCATTER=1: on.
// (2026-12-01, SF2: 48.log's videos: off by default. On the console Link and Navi ghosted more than before SF1 while he ran, rolled
// and jumped with the camera turning, and the ground around his shadow came out in dragged blocks (the Kakariko stairs' fade):
// the field's dilated motion (the nearest of 3x3 render texels, 4-6 output pixels) carried his motion onto the ground beside
// him, and its occlusion test forced the scene's motion where the pair disagreed. The offline lab's per-frame error had it
// better; the console's motion says otherwise. Kept opt-in for A/B)
struct Scatter {
    bool tried = false, ok = false, have = false;
    Pipe pipe;
    Img zt, vt, za, dummy;
    uint32_t hw = 0, hh = 0;
} sfs;
bool sf_on() {
    static const bool v = getenv("RX_VK_FG_SCATTER") && atoi(getenv("RX_VK_FG_SCATTER")) != 0;   // (SF2: opt-in)
    return v;
}
// (2026-12-01, FB1, with SF1's fields) where the field put a new-frame surface in front at t and the pair disagrees, the new frame's
// sample alone (fg_synth3.comp: Link solid, no see-through second shield; lab10). RX_VK_FG_FIELDB=0: SF1's fields without it
bool fieldb_on() {
    static const bool v = !getenv("RX_VK_FG_FIELDB") || atoi(getenv("RX_VK_FG_FIELDB")) != 0;
    return v;
}
const Img* fgd_fv_made = nullptr;    // (LAB1: the measuring mode's made frame and truth, for fgdump_record)
const Img* fgd_fv_truth = nullptr;   // (FV1: the scene's motion stretched to the measuring mode's pair, two game frames apart)

bool pyr_wanted() {
    static const bool on = !getenv("RX_VK_FG_PYRAMID") || atoi(getenv("RX_VK_FG_PYRAMID")) != 0;
    return on;
}

// Used only by present_image, whose lock serializes direct and interpolated presents.
struct ScaleState {
    bool init = false, failed = false;
    Pipe pipe;
    Pipe pipe_pq;           // (fg_scale_pq, for the game's own HDR10 picture: framegen_scale's pq; made at its first use)
    bool pq_tried = false;
    VkSampler linear = VK_NULL_HANDLE;
    Img cropped, scaled, small;   // (small: the picture at 1/8, for ultrawide's blurred menu sides)
    uint32_t cropped_w = 0, cropped_h = 0, scaled_w = 0, scaled_h = 0, small_w = 0, small_h = 0;
    bool pq = false;        // (the images above are RGB10A2, for pq, else RGBA8)
    VkImageView output_view = VK_NULL_HANDLE;   // the final scale/CRT image, also read by HDR expansion
} scale;

struct HdrState {   // (longshot) the HDR10 pass (framegen_hdr)
    bool init = false, failed = false;
    Pipe pipe;
    Img out;
    uint32_t w = 0, h = 0;
} hdr;

int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// (longshot) Frame generation's Auto (the menu's 1): a frame for each refresh of the display, no more. Each game frame
// is given the display's refreshes that fall between it and the game's frame before (on the game's own timeline, a
// refresh period apart), and each of them a frame made at its place between the two: 45 fps on a 60 Hz display makes one
// frame for every three of the game's (3 of 4 shown are made, at 3/4, 1/2, 1/4), on 120 Hz two or three a frame; at
// 60 fps on 60 Hz none (a refresh near a game frame shows it), and faster than the display a game frame may be given no refresh and is not shown. Shown one
// game frame time later, each at its refresh's time. The sets' frames are made once for the most a game frame may be
// given (the refresh over 30 fps, 2 to 4). An unknown refresh counts as 60 Hz.
int auto_cap() {
    const int hz = (display_refresh_mhz() + 500) / 1000;
    return std::clamp(hz > 0 ? (hz + 29) / 30 : 2, 2, 4);
}
int multiplier() {   // (the Insert menu; 1 Auto (its most); the game's frames alone at 0)
    return opts.framegen == 1 ? auto_cap() : std::clamp(opts.framegen, 1, kMaxMult);
}
/// Auto: the display's refreshes in the game frame's interval (last, now], next the first not given a frame yet (moved
/// past them). Each one's place between the two game frames in t (1: this one) and its time in at; most of them at the
/// most, those past it skipped. A timeline outside the interval (the first frame, a hitch) starts again at now.
int auto_slots(int64_t last, int64_t now, int64_t period, int64_t& next, float* t, int64_t* at, int most) {
    if (now <= last || period <= 0) return 0;
    if (next <= last || next > now + period) next = now;
    int n = 0;
    for (; next <= now; next += period)
        if (n < most) t[n] = (float)(next - last) / (float)(now - last), at[n++] = next;
    // A refresh within a quarter period of the game's frame shows that frame itself: at the game's rate the frames come
    // a little early or late (jitter), and without this nearly every refresh got a made frame at t near 1 and some game
    // frames none (their neighbour two). The timeline is pulled an eighth of the way to the frame, so that a game at the
    // display's rate (or a whole fraction of it) stays on it while the two clocks drift apart, and other rates hardly
    // change how many frames the display is given
    const int64_t snap = period / 4;   // (not "near": windows.h defines it empty)
    if (next - now < snap) {
        n = std::min(n + 1, most);
        t[n - 1] = 1.0f, at[n - 1] = now, next += period + (now - next) / 8;
    } else if (n > 0 && now - (next - period) < snap) {
        t[n - 1] = 1.0f, at[n - 1] = now, next += (now - (next - period)) / 8;
    }
    return n;
}

void drop_pipe(Pipe& p) {
    if (p.pipe) vkDestroyPipeline(dev.device, p.pipe, nullptr);
    if (p.layout) vkDestroyPipelineLayout(dev.device, p.layout, nullptr);
    if (p.set) vkDestroyDescriptorSetLayout(dev.device, p.set, nullptr);
    p = {};
}

/// A compute pipeline over bindings of these types (push descriptors), push constants of push bytes
bool make_pipe(Pipe& p, const uint32_t* code, size_t bytes, std::initializer_list<VkDescriptorType> types, uint32_t push,
               const VkSpecializationInfo* spec = nullptr) {
    Pipe made;
    const auto undo = [&] { drop_pipe(made); return false; };
    std::vector<VkDescriptorSetLayoutBinding> b;
    for (VkDescriptorType t : types) b.push_back({(uint32_t)b.size(), t, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    li.bindingCount = (uint32_t)b.size();
    li.pBindings = b.data();
    if (vkCreateDescriptorSetLayout(dev.device, &li, nullptr, &made.set) != VK_SUCCESS) return false;
    const VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, std::max(push, 4u)};
    VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pi.setLayoutCount = 1;
    pi.pSetLayouts = &made.set;
    pi.pushConstantRangeCount = push ? 1 : 0;
    pi.pPushConstantRanges = &pr;
    if (vkCreatePipelineLayout(dev.device, &pi, nullptr, &made.layout) != VK_SUCCESS) {
        made.layout = VK_NULL_HANDLE;
        return undo();
    }
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = bytes;
    mi.pCode = code;
    VkShaderModule m = VK_NULL_HANDLE;
    VkResult r;
    {
        IntelDriverGate gate;
        if (extern_guarded_shader_module(&mi, &m) != VK_SUCCESS) return undo();
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = m;
        ci.stage.pName = "main";
        ci.stage.pSpecializationInfo = spec;
        ci.layout = made.layout;
        r = extern_guarded_compute(VK_NULL_HANDLE, &ci, &made.pipe);
    }
    vkDestroyShaderModule(dev.device, m, nullptr);
    if (r != VK_SUCCESS) return undo();
    p = made;
    return true;
}

// The optional interpolation is disabled after setup fails: retain none of its unused setup objects.
void drop_setup() {
    for (Pipe* p : {&fg.copy, &fg.luma, &fg.flow, &fg.median, &fg.synth}) drop_pipe(*p);
    for (Pipe* p : {&pyr.down, &pyr.pflow, &pyr.synth2, &pyr.synth3, &pyr.gate, &fadefit.pipe, &sfs.pipe}) drop_pipe(*p);   // (FP1, GM1, CG2, FL1, SF1)
    drop_img(pyr.gate_stat), pyr.gate_tried = pyr.gate_ok = false;
    fadefit.tried = fadefit.ok = false;
    sfs.tried = sfs.ok = false;
    pyr.tried = pyr.ok = false;
    if (fg.nearest) vkDestroySampler(dev.device, fg.nearest, nullptr);
    if (fg.linear) vkDestroySampler(dev.device, fg.linear, nullptr);
    fg.nearest = fg.linear = VK_NULL_HANDLE;
}

bool init() {
    if (fg.init) return !fg.failed;
    fg.init = true;
    fg.failed = true;
    const auto undo = [] { drop_setup(); return false; };
    if (!dev.push_descriptor || !vkCmdPushDescriptorSetKHR) return false;
    const VkDescriptorType S = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, I = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    const int radius = getenv("RX_VK_FRAMEGEN_RADIUS") ? std::clamp(atoi(getenv("RX_VK_FRAMEGEN_RADIUS")), 1, 16) : 8;
    const VkSpecializationMapEntry me{0, 0, 4};
    const VkSpecializationInfo spec{1, &me, 4, &radius};
    if (!make_pipe(fg.copy, BUILTIN_SPV_ARGS(FG_COPY_COMP_SPV), {S, I}, 16) ||
        !make_pipe(fg.luma, BUILTIN_SPV_ARGS(FG_LUMA_COMP_SPV), {S, I}, 0) ||
        !make_pipe(fg.flow, BUILTIN_SPV_ARGS(FG_FLOW_COMP_SPV), {S, S, I}, 0, &spec) ||
        !make_pipe(fg.median, BUILTIN_SPV_ARGS(FG_MEDIAN_COMP_SPV), {S, I}, 0) ||
        !make_pipe(fg.synth, BUILTIN_SPV_ARGS(FG_SYNTH_COMP_SPV), {S, S, S, I}, 4))
        return undo();
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.maxLod = 0.25f;
    if (vkCreateSampler(dev.device, &si, nullptr, &fg.nearest) != VK_SUCCESS) {
        fg.nearest = VK_NULL_HANDLE;
        return undo();
    }
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    if (vkCreateSampler(dev.device, &si, nullptr, &fg.linear) != VK_SUCCESS) {
        fg.linear = VK_NULL_HANDLE;
        return undo();
    }
    fg.failed = false;
    if (opts.framegen == 1)
        logf("vk: frame interpolation ready: Auto, a frame for each of the display's refreshes (%d Hz; up to %d a game frame)",
             (display_refresh_mhz() + 500) / 1000, multiplier());
    else
        logf("vk: frame interpolation ready: %dx the game's frames (made from its last two, shown evenly)", multiplier());
    return true;
}

bool init_scale() {
    if (scale.init) return !scale.failed;
    scale.init = scale.failed = true;
    if (!dev.push_descriptor || !vkCmdPushDescriptorSetKHR) return false;
    const VkDescriptorType S = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, I = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    if (make_pipe(scale.pipe, BUILTIN_SPV_ARGS(FG_SCALE_COMP_SPV), {S, I, S}, 20)) {
        VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.maxLod = 0.25f;
        si.magFilter = si.minFilter = VK_FILTER_LINEAR;
        if (vkCreateSampler(dev.device, &si, nullptr, &scale.linear) == VK_SUCCESS) {
            scale.failed = false;
            return true;
        }
        scale.linear = VK_NULL_HANDLE;
    }
    drop_pipe(scale.pipe);
    return false;
}

bool make_img(Img& i, uint32_t w, uint32_t h, VkFormat f, VkImageUsageFlags usage) {
    Img made;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = f;
    ci.extent = {w, h, 1};
    ci.mipLevels = ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.usage = usage;
    // (2026-11-30, PQ1) with RX_VK_FG_ASYNC_PRESENT=1 the frames and the window's scaled picture are read by the compute queue's
    // copy to the screen (vk_replay.cpp pq1_present): shared by both families, no ownership moves
    static const bool pq1 = getenv("RX_VK_FG_ASYNC_PRESENT") && atoi(getenv("RX_VK_FG_ASYNC_PRESENT")) != 0;
    const uint32_t families[2] = {dev.queue_family, dev.present_family};
    if (pq1 && dev.present_queue && dev.present_family != dev.queue_family) {
        ci.sharingMode = VK_SHARING_MODE_CONCURRENT;
        ci.queueFamilyIndexCount = 2, ci.pQueueFamilyIndices = families;
    }
    fg_async_share(ci);   // (AC1: written on one queue, read on the other, no ownership moves)
    if (!create_image(ci, made.image, made.alloc)) return false;
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = made.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = f;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(dev.device, &vi, nullptr, &made.view) != VK_SUCCESS) {
        destroy_image(made.image, made.alloc);
        return false;
    }
    i = made;
    return true;
}
void drop_img(Img& i) {
    if (i.view) vkDestroyImageView(dev.device, i.view, nullptr);
    if (i.image) destroy_image(i.image, i.alloc);
    i = {};
}

void to_general(VkCommandBuffer cmd, VkImage image) {
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    d.imageMemoryBarrierCount = 1;
    d.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &d);
}

// (FP1) The pyramid's images, with the frames' (drop_size, ensure_size)
void pyr_drop_images() {
    for (int i = 0; i < 2; i++) drop_img(pyr.l1[i]), drop_img(pyr.l2[i]);
    for (Img* i : {&pyr.f2, &pyr.f1, &pyr.f0, &pyr.fm, &fadefit.par, &sfs.zt, &sfs.vt, &sfs.za, &sfs.dummy}) drop_img(*i);   // (FL1: par; SF1)
    sfs.have = false;
    pyr.ok = false;
}

/// (FP1) The pipelines once, then the images for quarter-size luma of qw x qh; false (and the block matching) when any is
/// not made. cmd: their layouts to GENERAL, as ensure_size does the frames'
bool pyr_make(VkCommandBuffer cmd, uint32_t qw, uint32_t qh) {
    if (!pyr_wanted()) return false;
    const VkDescriptorType S = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, I = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    if (!pyr.tried) {
        pyr.tried = true;
        if (!make_pipe(pyr.down, BUILTIN_SPV_ARGS(FG_DOWN_COMP_SPV), {S, I}, 0) ||
            !make_pipe(pyr.pflow, BUILTIN_SPV_ARGS(FG_PFLOW_COMP_SPV), {S, S, S, I}, 28) ||
            !make_pipe(pyr.synth2, BUILTIN_SPV_ARGS(FG_SYNTH2_COMP_SPV), {S, S, S, I}, 12)) {
            for (Pipe* p : {&pyr.down, &pyr.pflow, &pyr.synth2}) drop_pipe(*p);
            logf("vk: frame interpolation: the coarse-to-fine motion search's pipelines were not made: the block matching");
            return false;
        }
        // (GM1: the scene's motion as a second choice; without it, fg_synth2.comp as before)
        if (!make_pipe(pyr.synth3, BUILTIN_SPV_ARGS(FG_SYNTH3_COMP_SPV), {S, S, S, S, I, S, S, S, I, I, I, I}, 60))   // (FA1: + the 1/16 lumas; FS5: + depth; FC1: + par; SF1: + zt, vt, za)
            logf("vk: frame interpolation: fg_synth3's pipeline was not made: the image search's motion alone");
    }
    if (!pyr.pflow.pipe) return false;
    pyr.w1 = (qw + 1) / 2, pyr.h1 = (qh + 1) / 2, pyr.w2 = (pyr.w1 + 1) / 2, pyr.h2 = (pyr.h1 + 1) / 2;
    pyr.c0w = (qw + 1) / 2, pyr.c0h = (qh + 1) / 2, pyr.c1w = (pyr.w1 + 1) / 2, pyr.c1h = (pyr.h1 + 1) / 2;
    pyr.c2w = (pyr.w2 + 1) / 2, pyr.c2h = (pyr.h2 + 1) / 2;
    const VkImageUsageFlags rw = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;   // (FD1)
    bool ok = true;
    for (int i = 0; i < 2; i++) {
        ok = ok && make_img(pyr.l1[i], pyr.w1, pyr.h1, VK_FORMAT_R16_SFLOAT, rw);
        ok = ok && make_img(pyr.l2[i], pyr.w2, pyr.h2, VK_FORMAT_R16_SFLOAT, rw);
    }
    ok = ok && make_img(pyr.f2, pyr.c2w, pyr.c2h, VK_FORMAT_R16G16B16A16_SFLOAT, rw);
    ok = ok && make_img(pyr.f1, pyr.c1w, pyr.c1h, VK_FORMAT_R16G16B16A16_SFLOAT, rw);
    ok = ok && make_img(pyr.f0, pyr.c0w, pyr.c0h, VK_FORMAT_R16G16B16A16_SFLOAT, rw);
    ok = ok && make_img(pyr.fm, pyr.c0w, pyr.c0h, VK_FORMAT_R16G16B16A16_SFLOAT, rw);
    ok = ok && make_img(fadefit.par, 16, 1, VK_FORMAT_R32_UINT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);   // (FL1)
    if (ok && !make_img(sfs.dummy, 1, 1, VK_FORMAT_R16G16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT))   // (SF1: not fatal; without it SF1 stays off)
        logf("vk: frame interpolation: no RG16F storage image: the motion's forward scatter off (SF1)");
    if (!ok) {
        pyr_drop_images();
        logf("vk: frame interpolation: the coarse-to-fine motion search's images were not made: the block matching");
        return false;
    }
    for (int i = 0; i < 2; i++) to_general(cmd, pyr.l1[i].image), to_general(cmd, pyr.l2[i].image);
    for (Img* i : {&pyr.f2, &pyr.f1, &pyr.f0, &pyr.fm}) to_general(cmd, i->image);
    if (sfs.dummy.image) to_general(cmd, sfs.dummy.image);   // (SF1)
    {   // (FL1: par in GENERAL and zero, its mark absent until fg_fade_fit writes it)
        to_general(cmd, fadefit.par.image);
        const VkClearColorValue zero{};
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd, fadefit.par.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
        full_barrier(cmd);
    }
    pyr.ok = true;
    logf("vk: frame interpolation: the motion searched coarse to fine (1/16 %ux%u, 1/8 %ux%u, 1/4 %ux%u; a vector per 8x8 pixels)",
         pyr.w2, pyr.h2, pyr.w1, pyr.h1, qw, qh);
    return true;
}

// Only after the display jobs and device have drained (ensure_size), or before any frame used these images.
void drop_size() {
    pyr_drop_images();   // (FP1)
    for (int i = 0; i < 2; i++) {
        drop_img(fg.frames[i]), drop_img(fg.lumas[i]), drop_img(fg.flows[i]);
    }
    for (OutSet& set : fg.sets)
        for (Img& t : set.frame) drop_img(t);
    fg.w = fg.h = 0;
    fg.mult = 0;
    fg.have_prev = false;
    fg.recorded = nullptr;
}

bool ensure_size(VkCommandBuffer cmd, uint32_t w, uint32_t h) {
    if (fg.w == w && fg.h == h && fg.mult == multiplier()) return true;
    {   // (the display thread is done with the old sets first)
        std::unique_lock lk(fg.mu);
        fg.cv.wait(lk, [] { return fg.jobs.empty() && !fg.sets[0].busy && !fg.sets[1].busy && !fg.sets[2].busy; });
    }
    {
        std::lock_guard qk(dev.present_mu);   // (every queue idle: the present queue's too, device_wait_idle_locked)
        device_wait_idle_locked();
    }
    drop_size();
    const uint32_t qw = (w + 3) / 4, qh = (h + 3) / 4, cw = (qw + 3) / 4, ch = (qh + 3) / 4;
    const VkImageUsageFlags rw = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    bool ok = true;
    for (int i = 0; i < 2; i++) {
        ok = ok && make_img(fg.frames[i], w, h, VK_FORMAT_R8G8B8A8_UNORM, rw | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        ok = ok && make_img(fg.lumas[i], qw, qh, VK_FORMAT_R16_SFLOAT, rw | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);   // (FD1: dumps)
        ok = ok && make_img(fg.flows[i], cw, ch, VK_FORMAT_R16G16B16A16_SFLOAT, rw);
    }
    const int mult = multiplier();
    for (OutSet& set : fg.sets)
        for (int k = 0; k < mult; k++)
            ok = ok && make_img(set.frame[k], w, h, VK_FORMAT_R8G8B8A8_UNORM,
                                rw | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    if (!ok) {
        fg.failed = true;
        drop_size();
        // Older submissions were drained above; ensure_size precedes every pass recorded by framegen_record.
        drop_setup();
        logf("vk: frame interpolation: its images (%ux%u) were not made: off", w, h);
        return false;
    }
    fg.w = w, fg.h = h, fg.mult = mult;
    for (int i = 0; i < 2; i++) {
        to_general(cmd, fg.frames[i].image), to_general(cmd, fg.lumas[i].image), to_general(cmd, fg.flows[i].image);
    }
    pyr_make(cmd, qw, qh);   // (FP1: without it, the block matching)
    for (OutSet& set : fg.sets)
        for (Img& t : set.frame)
            if (t.image) to_general(cmd, t.image);   // (only the multiplier's frames are made: a barrier on no image crashed the driver)
    fg.have_prev = false;
    return true;
}

/// One pass: pipe over w x h in 8x8 groups, the bindings in order (a sampler when one is given: a sampled image)
void pass(VkCommandBuffer cmd, const Pipe& p, std::initializer_list<std::pair<VkImageView, VkSampler>> bindings,
          uint32_t w, uint32_t h, const void* push = nullptr, uint32_t push_bytes = 0) {
    VkDescriptorImageInfo ii[12];   // (FV2: up to 12 bindings)
    VkWriteDescriptorSet ws[12];
    uint32_t n = 0;
    for (const auto& [view, sampler] : bindings) {
        ii[n] = {sampler, view, VK_IMAGE_LAYOUT_GENERAL};
        ws[n] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        ws[n].dstBinding = n;
        ws[n].descriptorCount = 1;
        ws[n].descriptorType = sampler ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        ws[n].pImageInfo = &ii[n];
        n++;
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
    vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, n, ws);
    if (push_bytes) vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
    descriptors_disturbed();   // (Longshot #2949 port: the draw path's last push constants and descriptors are not the bind point's now)
    vkCmdDispatch(cmd, (w + 7) / 8, (h + 7) / 8, 1);
    // (2026-12-02, FSR3_PERF1) Targeted compute->compute/transfer barrier instead of full_barrier (avoids ~27 full RDNA2
    // graphics/depth/color cache flushes per frame across hb_run's 22 dispatches + HUD1/FL1 passes; RX_VK_FG_FAST_BARRIER=0 reverts)
    static const bool fast_bar = !getenv("RX_VK_FG_FAST_BARRIER") || atoi(getenv("RX_VK_FG_FAST_BARRIER")) != 0;
    if (fast_bar) {
        VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        b.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        b.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT;
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.memoryBarrierCount = 1, di.pMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cmd, &di);
    } else {
        full_barrier(cmd);
    }
}

/// (FP1) The camera's turn since the last game frame as the picture's shift in full-size pixels (its sign is not known:
/// fg_pflow.comp tries both), 0 away from gameplay or where the game's camera is not read (not the console)
void pyr_camera(float cam[2]) {
    cam[0] = cam[1] = 0.0f;
#ifdef __PROSPERO__
    static const float hfov = std::clamp((float)(getenv("RX_VK_FG_HFOV") ? atof(getenv("RX_VK_FG_HFOV")) : 70.0), 20.0f, 150.0f);
    double yaw, pitch;
    int64_t frame, now;
    if (!hos_oot_camera(&yaw, &pitch, &frame, &now)) return;
    const bool fresh = now - frame <= 6 && pyr.last_frame >= 0 && frame > pyr.last_frame && frame - pyr.last_frame <= 8;
    if (fresh) {
        const double steps = (double)(frame - pyr.last_frame);
        const double dyaw = (std::fmod(yaw - pyr.last_yaw + 540.0, 360.0) - 180.0) / steps, dpitch = (pitch - pyr.last_pitch) / steps;
        const double vfov = 2.0 * std::atan(std::tan(hfov * 0.5 * 3.14159265358979 / 180.0) * fg.h / fg.w) * 180.0 / 3.14159265358979;
        cam[0] = (float)(dyaw * fg.w / hfov), cam[1] = (float)(dpitch * fg.h / vfov);
    }
    if (frame != pyr.last_frame) pyr.last_yaw = yaw, pyr.last_pitch = pitch, pyr.last_frame = frame;
#endif
}

/// (FP1) The pyramid's two smaller levels of the new frame's luma (after fg.luma)
void pyr_down(VkCommandBuffer cmd, int cur) {
    if (!pyr.ok) return;
    pass(cmd, pyr.down, {{fg.lumas[cur].view, fg.nearest}, {pyr.l1[cur].view, VK_NULL_HANDLE}}, pyr.w1, pyr.h1, nullptr, 0);
    pass(cmd, pyr.down, {{pyr.l1[cur].view, fg.nearest}, {pyr.l2[cur].view, VK_NULL_HANDLE}}, pyr.w2, pyr.h2, nullptr, 0);
}

/// The vectors from fg.frames[prev] to fg.frames[cur], filtered: the coarse-to-fine search's (FP1) or the block
/// matching's (cw x ch). The synth pass that reads them: fg_synth2_pass
struct FlowOut { VkImageView view; float cell; bool pyramid; bool game = false; };

// (2026-11-28, GM1) The scene's own motion for the made frames: the camera's motion through the scene's depth, made at the
// render size for AMD FSR 3.1 (vk_fsr3_inputs.cpp), which the upscale makes every frame while FSR 3.1 upscales and, with
// RX_VK_FG_GAMEMV=1 or RX_VK_FG_DUMP=1, while another does (its inputs alone). RX_VK_FG_GAMEMV=1: fg_synth3.comp takes it
// per pixel where its two frames agree (RX_VK_FG_GAMEMV_TRUST, default 0.08 of the brightest channel's 0..1) or agree no worse
// than the image search's by RX_VK_FG_GAMEMV_BIAS (default 0.02); RX_VK_FG_GAMEMV_SHOW=1 tints those green, the search's red.
// Taken once per game frame, at make_flow; none on a reset (the first frame of a history, a gap) or another frame's
struct GameMotion {
    bool have = false;
    fsr3_inputs::Frame f;
    uint64_t asked = 0, had = 0;
    // (SY1) the game frame this present is (texture_frame_no at the take) less the one the motion was made at: 0 is the pair's
    // own; anything else is another frame's motion on this pair
    int64_t delta = 0;
    uint64_t same = 0, one = 0, other = 0;
} gmo;

bool gamemv_wanted() {
    static const bool on = getenv("RX_VK_FG_GAMEMV") && atoi(getenv("RX_VK_FG_GAMEMV")) > 0;
    return on;
}

void gamemv_take() {
    static const bool dump = getenv("RX_VK_FG_DUMP") && atoi(getenv("RX_VK_FG_DUMP")) != 0;
    gmo.have = false;
    if (!gamemv_wanted() && !dump) return;
    gmo.asked++;
    if (fsr3_inputs::take(gmo.f) && !gmo.f.reset && gmo.f.motion && gmo.f.motion_image && gmo.f.width && gmo.f.height) {
        gmo.have = true, gmo.had++;
        gmo.delta = (int64_t)texture_frame_no() - (int64_t)gmo.f.frame;   // (SY1)
        (gmo.delta == 0 ? gmo.same : gmo.delta == 1 ? gmo.one : gmo.other)++;
    }
    static bool told = false;
    if (gmo.have && !told) {
        told = true;
        logf("vk: frame interpolation: the scene's own motion, %ux%u, %s", gmo.f.width, gmo.f.height,
             gamemv_wanted() ? (pyr.synth3.pipe ? "taken per pixel where it fits (GM1)" : "not used: fg_synth3 was not made")
                             : "dumped only (RX_VK_FG_GAMEMV is off)");
    }
    if (gmo.asked % 600 == 0)
        logf("vk: frame interpolation: the scene's own motion for %llu of the last 600 of the game's frames; made at this "
             "present's frame %llu, at the one before %llu, further off %llu (SY1)", (unsigned long long)gmo.had,
             (unsigned long long)gmo.same, (unsigned long long)gmo.one, (unsigned long long)gmo.other),
            gmo.had = gmo.same = gmo.one = gmo.other = 0;
}

FlowOut make_flow(VkCommandBuffer cmd, int prev, int cur, uint32_t cw, uint32_t ch) {
    gamemv_take();   // (GM1)
    if (pyr.ok) {
        static const int r2 = std::clamp(getenv("RX_VK_FG_R2") ? atoi(getenv("RX_VK_FG_R2")) : 6, 1, 12);
        static const int r1 = std::clamp(getenv("RX_VK_FG_R1") ? atoi(getenv("RX_VK_FG_R1")) : 2, 1, 6);
        static const int r0 = std::clamp(getenv("RX_VK_FG_R0") ? atoi(getenv("RX_VK_FG_R0")) : 2, 1, 6);
        // (FP2) RX_VK_FG_SMOOTH: what a vector pays per texel it strays from the start it was searched around (default 0.4;
        // 0: as FP1); RX_VK_FG_MEDIAN: the 3x3 median's passes over the result (default 2; FP1 had 1)
        static const float smooth = std::clamp((float)(getenv("RX_VK_FG_SMOOTH") ? atof(getenv("RX_VK_FG_SMOOTH")) : 0.4), 0.0f, 8.0f);
        static const int medians = std::clamp(getenv("RX_VK_FG_MEDIAN") ? atoi(getenv("RX_VK_FG_MEDIAN")) : 2, 1, 4);
        struct { float cam[2]; float scale; int32_t radius, coarsest, subpixel; float smooth; } pc;
        pc.smooth = smooth;
        pyr_camera(pc.cam);
        pyr.cam[0] = pc.cam[0], pyr.cam[1] = pc.cam[1];
        if (pc.cam[0] != 0.0f || pc.cam[1] != 0.0f) pyr.cam_runs++;
        pc.scale = 16.0f, pc.radius = r2, pc.coarsest = 1, pc.subpixel = 0;
        pass(cmd, pyr.pflow, {{pyr.l2[prev].view, fg.nearest}, {pyr.l2[cur].view, fg.nearest}, {pyr.l2[prev].view, fg.linear},
                              {pyr.f2.view, VK_NULL_HANDLE}}, pyr.c2w, pyr.c2h, &pc, sizeof pc);
        pc.cam[0] = pc.cam[1] = 0.0f, pc.scale = 8.0f, pc.radius = r1, pc.coarsest = 0;
        pass(cmd, pyr.pflow, {{pyr.l1[prev].view, fg.nearest}, {pyr.l1[cur].view, fg.nearest}, {pyr.f2.view, fg.linear},
                              {pyr.f1.view, VK_NULL_HANDLE}}, pyr.c1w, pyr.c1h, &pc, sizeof pc);
        pc.scale = 4.0f, pc.radius = r0, pc.subpixel = 1;
        pass(cmd, pyr.pflow, {{fg.lumas[prev].view, fg.nearest}, {fg.lumas[cur].view, fg.nearest}, {pyr.f1.view, fg.linear},
                              {pyr.f0.view, VK_NULL_HANDLE}}, pyr.c0w, pyr.c0h, &pc, sizeof pc);
        pass(cmd, fg.median, {{pyr.f0.view, fg.nearest}, {pyr.fm.view, VK_NULL_HANDLE}}, pyr.c0w, pyr.c0h, nullptr, 0);
        for (int i = 1; i < medians; i++) {   // (FP2: f0 is free again after the first pass: back and forth, ending in fm)
            pass(cmd, fg.median, {{pyr.fm.view, fg.nearest}, {pyr.f0.view, VK_NULL_HANDLE}}, pyr.c0w, pyr.c0h, nullptr, 0);
            pass(cmd, fg.median, {{pyr.f0.view, fg.nearest}, {pyr.fm.view, VK_NULL_HANDLE}}, pyr.c0w, pyr.c0h, nullptr, 0);
        }
        if (++pyr.runs % 600 == 0)
            logf("vk: frame interpolation: coarse-to-fine motion for the last 600 of the game's frames, %llu of them with the "
                 "camera's turn as a start", (unsigned long long)pyr.cam_runs), pyr.cam_runs = 0;
        return {pyr.fm.view, 8.0f, true, gmo.have && gamemv_wanted() && pyr.synth3.pipe != VK_NULL_HANDLE};
    }
    pass(cmd, fg.flow, {{fg.lumas[prev].view, fg.nearest}, {fg.lumas[cur].view, fg.nearest}, {fg.flows[0].view, VK_NULL_HANDLE}},
         cw, ch, nullptr, 0);
    pass(cmd, fg.median, {{fg.flows[0].view, fg.nearest}, {fg.flows[1].view, VK_NULL_HANDLE}}, cw, ch, nullptr, 0);
    return {fg.flows[1].view, 16.0f, false};
}

// (2026-11-28, HUD1) The HUD for the renderer's own frame interpolation, ported from upstream's for AMD FSR 3.1's (#1464,
// #1487, #1538, #1565, #1755). The game draws its HUD (hearts, minimap, prompts) into the same picture as the scene, after
// its gameplay upscale. The picture is copied just after the upscale wrote it (framegen_hud_before, vk_draw.cpp), and again
// as presented: where the two differ is the HUD. Each game frame then has a HUD-less frame (hud.scenes, fg_hudless.comp:
// the frame's own pixel where nothing was drawn over it, the copy sRGB-encoded under the HUD), and the motion search and the
// made frames are of those: no HUD of either frame is ever moved with the scene, and the search is not misled by it. This
// frame's HUD goes over each made frame after by how see-through each HUD pixel is (fg_hud_layer.comp learns it from frame
// to frame: presented = B + T * scene; fg_hud_composite.comp lays B + T * the made frame's scene); where T is not known
// (the HUD changed: a count, a prompt), the presented pixel. RX_VK_FG_HUD=1; without the copy this present (a menu, a
// movie, the first frame), the frames as presented, as before
bool hud_wanted() {
    static const bool on = getenv("RX_VK_FG_HUD") && atoi(getenv("RX_VK_FG_HUD")) != 0;
    return on;
}

struct HudState {
    std::mutex mu;   // (framegen_hud_before is called from the replay's workers)
    bool init = false, failed = false, layer_failed = false, layer_hdr = false;
    Pipe hudless, fit_pipe, over_pipe, fit_pipe_rgba8, over_pipe_rgba8;
    Pipe move_pipe;            // (HM1)
    bool move_tried = false;
    // (HB1) the HUD's pieces: the cells' labels (two, by turns; the second the cells' slots after), the misfit sums, the
    // table (slots, listed cells, bests, the moving list): under a megabyte at 1080p
    Pipe track_pipe;
    Img hb_a, hb_b, hb_err, hb_tab;
    VkBuffer hb_ind = VK_NULL_HANDLE;   // (HB3: 48-byte indirect dispatch args for MATCH/BEST/FINE/PICK)
    VmaAllocation hb_ind_alloc = nullptr;
    bool hb_failed = false;
    bool hb_tab_zeroed = false;   // (FSR3_PERF4: hb_b + hb_tab cleared once to zero when tracking is off -> 0 dispatches/frame)
    uint32_t hb_w = 0, hb_h = 0;
    uint64_t hb_for = ~0ull, hb_moved = 0, hb_sets = 0;
    // (the picture after the upscale and as presented: this frame's at k, the frame before's at k ^ 1 for the layer's fit)
    Img before[2], after[2];
    int k = 0;
    bool prev = false;
    Img fit, layer;          // (the layer's fit, kept from frame to frame; B and T: the crop's size)
    Img scenes[2];           // (the HUD-less frames, one for each of fg.frames' slots)
    // (2026-12-03, FX1, RX_VK_FG_FX=1) the frame's additive effects (vk_temporal.cpp's mask, render size), copied with the picture
    // at k as hud.before is, and carried into the HUD-less frame's alpha (fg_hudless.comp)
    Img fxb[2];
    bool fx_ok[2] = {};
    uint32_t fx_w = 0, fx_h = 0;
    bool scene_ok[2] = {};
    bool layered = false;    // (this present's layer made)
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t pw = 0, ph = 0, sw = 0, sh = 0;
    int hx0 = 0, hy0 = 0;                // (HUD1_CROP: last picture offset used by hud_layer)
    VkImage picture = VK_NULL_HANDLE;   // (the picture copied: framegen_hud_before's)
    const Texture* tex = nullptr;       // (its texture at gpu: read only while texture_alive finds it still there)
    uint64_t gpu = 0;
    bool fresh = false;                 // (copied since the last present)
    struct Dead { uint64_t frame, value; Img img; };
    std::vector<Dead> dead;
    uint64_t presents = 0, scened = 0, layers = 0, used = 0;
    bool told = false;
} hud;

void hud_retire(Img& i) {
    if (i.image) hud.dead.push_back({texture_frame_no(), vk_retirement_value(), i});
    i = {};
}
void hud_free_dead() {
    const uint64_t now = texture_frame_no(), done = vk_timeline_completed();
    for (size_t i = 0; i < hud.dead.size();) {
        if (now - hud.dead[i].frame > 4 && hud.dead[i].value && done >= hud.dead[i].value) {
            drop_img(hud.dead[i].img);
            hud.dead[i] = hud.dead.back();
            hud.dead.pop_back();
        } else {
            i++;
        }
    }
}
bool hud_image(VkCommandBuffer cmd, Img& i, uint32_t w, uint32_t h, VkFormat f, VkImageUsageFlags usage) {
    if (i.image) return true;
    if (!make_img(i, w, h, f, usage)) return false;
    to_general(cmd, i.image);
    return true;
}

/// This present's HUD layer (upstream's hud_layer): from this frame's pictures and the frame before's
bool hud_layer(VkCommandBuffer cmd, int x0, int y0, uint32_t w, uint32_t h, bool hdr_layer) {
    if (hud.layer_failed) return false;
    const VkDescriptorType S = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, I = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    Pipe& fit_pipe = hdr_layer ? hud.fit_pipe : hud.fit_pipe_rgba8;
    Pipe& over_pipe = hdr_layer ? hud.over_pipe : hud.over_pipe_rgba8;
    if (!fit_pipe.pipe) {
        const bool ok = hdr_layer
                            ? make_pipe(fit_pipe, BUILTIN_SPV_ARGS(FG_HUD_LAYER_COMP_SPV), {S, S, S, S, I, I}, 20) &&
                                  make_pipe(over_pipe, BUILTIN_SPV_ARGS(FG_HUD_COMPOSITE_COMP_SPV), {I, S, S, S, I, I, S, S, I}, 20)
                            : make_pipe(fit_pipe, BUILTIN_SPV_ARGS(FG_HUD_LAYER_RGBA8_COMP_SPV), {S, S, S, S, I, I}, 20) &&
                                  make_pipe(over_pipe, BUILTIN_SPV_ARGS(FG_HUD_COMPOSITE_RGBA8_COMP_SPV), {I, S, S, S, I, I, S, S, I}, 20);   // (HC1: + the scene; HB1; FL1: + par)
        if (!ok) {
            drop_pipe(fit_pipe), drop_pipe(over_pipe);
            hud.layer_failed = true;
            logf("vk: frame interpolation: the HUD layer's pipelines were not made: the frames as presented");
            return false;
        }
    }
    if (hud.layer.image && hud.layer_hdr != hdr_layer) hud_retire(hud.layer);
    hud.layer_hdr = hdr_layer;
    const VkImageUsageFlags rw = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (!hud_image(cmd, hud.fit, w, h, VK_FORMAT_R16G16B16A16_SFLOAT, rw) ||
        !hud_image(cmd, hud.layer, w, h, hdr_layer ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM, rw)) {
        hud.layer_failed = true;
        logf("vk: frame interpolation: the HUD layer's images (%ux%u) were not made: the frames as presented", w, h);
        return false;
    }
    const int k = hud.k, j = hud.prev ? k ^ 1 : k;   // (no frame before: this frame's bound in its place, not read)
    const int32_t pc[5] = {x0, y0, (int32_t)w, (int32_t)h, hud.prev ? 1 : 0};
    pass(cmd, fit_pipe,
         {{hud.before[k].view, fg.nearest}, {hud.after[k].view, fg.nearest}, {hud.before[j].view, fg.nearest},
          {hud.after[j].view, fg.nearest}, {hud.fit.view, VK_NULL_HANDLE}, {hud.layer.view, VK_NULL_HANDLE}},
         w, h, pc, sizeof pc);
    hud.layers++;
    return true;
}

/// This present's HUD-less frame into hud.scenes[cur] (from fg.frames[cur], cropped at x0, y0 of the sw x sh picture), and
/// its HUD layer (hud.layered): when the picture was copied after its upscale this frame at the presented picture's size.
/// False: none this present (hud.scene_ok[cur] false)
bool hud_scene(VkCommandBuffer cmd, int cur, uint32_t sw, uint32_t sh, int x0, int y0, uint32_t w, uint32_t h, bool pq) {
    std::lock_guard lk(hud.mu);
    hud_free_dead();
    hud.presents++;
    hud.layered = false;
    hud.scene_ok[cur] = false;
    const bool fresh = hud.fresh;
    hud.fresh = false;
    const int k = hud.k;
    // (pq: the game's native HDR picture; the HUD's colours there are not the frame's encoding: as presented, as upstream)
    if (!fresh || pq || hud.failed || !hud.picture || !texture_alive(hud.gpu, hud.tex, hud.picture))
        return hud.prev = false;
    // (2026-12-02, HUD1_CROP) In handheld mode (HOS_HANDHELD=1) or docked tier-1 (2048x1152), the NVN window swapchain
    // backing texture is sw x sh (e.g. 2560x1440) presented with crop (x0, y0, w, h) (e.g. 1536x864 or 2048x1152), while
    // OoT's post-upscale picture (hud.picture, NVN 0x3f) may be sized to the cropped active picture w x h rather than the
    // full backing texture sw x sh. Previously requiring hud.pw == sw && hud.ph == sh rejected every handheld/tier-1 frame,
    // disabling HUD1 and letting FSR 3.1 FI ghost the entire HUD.
    const bool full_pic = (hud.pw == sw && hud.ph == sh);
    const bool crop_pic = !full_pic && (hud.pw == w && hud.ph == h);
    const bool sub_pic = !full_pic && !crop_pic && x0 >= 0 && y0 >= 0 &&
                         (uint64_t)(uint32_t)x0 + w <= hud.pw && (uint64_t)(uint32_t)y0 + h <= hud.ph;
    if (!full_pic && !crop_pic && !sub_pic) {
        static uint64_t mis_logged = 0;
        if (mis_logged++ % 600 == 0)
            logf("vk: frame interpolation: HUD1 skipped: upscale picture %ux%u does not match swapchain %ux%u or crop %d,%d %ux%u",
                 hud.pw, hud.ph, sw, sh, x0, y0, w, h);
        return hud.prev = false;
    }
    const int hx0 = crop_pic ? 0 : x0, hy0 = crop_pic ? 0 : y0;
    if (!hud.init) {
        hud.init = true;
        const VkDescriptorType S = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, I = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        if (!make_pipe(hud.hudless, BUILTIN_SPV_ARGS(FG_HUDLESS_COMP_SPV), {S, S, S, I, S}, 20)) {   // (FX1: + the effects' mask)
            hud.failed = true;
            logf("vk: frame interpolation: the HUD-less frame's pipeline was not made: the frames as presented");
            return hud.prev = false;
        }
    }
    if (hud.sw != w || hud.sh != h) {   // (the layer's fit is the crop's: started again)
        for (int i = 0; i < 2; i++) hud_retire(hud.scenes[i]), hud.scene_ok[i] = false;
        hud_retire(hud.fit), hud_retire(hud.layer);
        hud.sw = w, hud.sh = h, hud.prev = false;
    }
    if (hud.hx0 != hx0 || hud.hy0 != hy0) hud.hx0 = hx0, hud.hy0 = hy0, hud.prev = false;
    const VkImageUsageFlags rw = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (!hud_image(cmd, hud.after[k], hud.pw, hud.ph, hud.format, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT) ||
        !hud_image(cmd, hud.scenes[0], w, h, VK_FORMAT_R8G8B8A8_UNORM, rw) ||
        !hud_image(cmd, hud.scenes[1], w, h, VK_FORMAT_R8G8B8A8_UNORM, rw)) {
        hud.failed = true;
        logf("vk: frame interpolation: the HUD-less frames' images (%ux%u) were not made: the frames as presented", w, h);
        return hud.prev = false;
    }
    full_barrier(cmd);   // (the picture's last writes, and the last readers of this slot)
    const VkImageCopy c{{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0},
                        {hud.pw, hud.ph, 1}};
    vkCmdCopyImage(cmd, hud.picture, VK_IMAGE_LAYOUT_GENERAL, hud.after[k].image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
    full_barrier(cmd);
    // (FX1) pc[4] bit 1: this frame's effects' mask is bound (fg_hudless.comp carries it in the alpha); else the picture is bound
    // in its place and every alpha stays 1
    const bool fx = hud.fx_ok[k] && hud.fxb[k].view;
    const int32_t pc[5] = {hx0, hy0, (int32_t)w, (int32_t)h, fx ? 2 : 0};
    pass(cmd, hud.hudless,
         {{fg.frames[cur].view, fg.nearest}, {hud.before[k].view, fg.nearest}, {hud.after[k].view, fg.nearest},
          {hud.scenes[cur].view, VK_NULL_HANDLE}, {fx ? hud.fxb[k].view : hud.before[k].view, fg.nearest}},
         w, h, pc, sizeof pc);
    if (!hud.told) {
        hud.told = true;
        logf("vk: frame interpolation: the HUD kept out of the made frames: what the game drew over its picture after the "
             "upscale (%ux%u, crop %ux%u, format %d), laid over them by how see-through it is (HUD1)",
             hud.pw, hud.ph, w, h, (int)hud.format);
    }
    hud.layered = hud_layer(cmd, hx0, hy0, w, h, dev.hdr || opts.hdr != 0);
    hud.prev = hud.layered;   // (a fit uses the pair before only if its layer ran)
    hud.k ^= 1;
    hud.scened++;
    return hud.scene_ok[cur] = true;
}

void hud_before(VkCommandBuffer cmd, Texture* picture, uint32_t level) {
    if (!picture || level || !picture->image || picture->samples != VK_SAMPLE_COUNT_1_BIT || picture->type != VK_IMAGE_TYPE_2D ||
        (picture->format != VK_FORMAT_B10G11R11_UFLOAT_PACK32 && picture->format != VK_FORMAT_R16G16B16A16_SFLOAT) ||
        !hud_wanted() || !framegen_on())
        return;
    std::lock_guard lk(hud.mu);
    if (hud.failed) return;
    if (hud.format != picture->format || hud.pw != picture->width || hud.ph != picture->height) {
        for (int i = 0; i < 2; i++) hud_retire(hud.before[i]), hud_retire(hud.after[i]);
        hud.format = picture->format, hud.pw = picture->width, hud.ph = picture->height, hud.prev = false;
    }
    Img& before = hud.before[hud.k];   // (this frame's: the frame before's, at k ^ 1, is the layer's)
    if (!hud_image(cmd, before, hud.pw, hud.ph, hud.format, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
        hud.failed = true;
        logf("vk: frame interpolation: the HUD's copy (%ux%u) was not made: the frames as presented", hud.pw, hud.ph);
        return;
    }
    full_barrier(cmd);   // (the upscale's writes; and the last presents' passes, which read this copy)
    const VkImageCopy c{{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0},
                        {hud.pw, hud.ph, 1}};
    vkCmdCopyImage(cmd, picture->image, VK_IMAGE_LAYOUT_GENERAL, before.image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
    {   // (2026-12-03, FX1) this frame's additive effects, when vk_temporal.cpp made their mask at this upscale
        uint32_t mw = 0, mh = 0;
        const VkImage mask = temporal_fx_mask(&mw, &mh);
        hud.fx_ok[hud.k] = false;
        if (mask && mw && mh) {
            if (hud.fx_w != mw || hud.fx_h != mh) {
                for (int i = 0; i < 2; i++) hud_retire(hud.fxb[i]), hud.fx_ok[i] = false;
                hud.fx_w = mw, hud.fx_h = mh;
            }
            if (hud_image(cmd, hud.fxb[hud.k], mw, mh, VK_FORMAT_R8_UNORM,
                          VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
                const VkImageCopy mc{{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                     {0, 0, 0}, {mw, mh, 1}};
                vkCmdCopyImage(cmd, mask, VK_IMAGE_LAYOUT_GENERAL, hud.fxb[hud.k].image, VK_IMAGE_LAYOUT_GENERAL, 1, &mc);
                hud.fx_ok[hud.k] = true;
            }
        }
    }
    full_barrier(cmd);   // (before the game draws its HUD into the picture)
    hud.picture = picture->image, hud.tex = picture, hud.gpu = picture->gpu;
    hud.fresh = true;
}

// (HUD1) This present's sources for the made frames: the HUD-less frames when both of the pair have one and the HUD layer was
// made, else the frames as presented
struct FgSource {
    VkImageView a = VK_NULL_HANDLE, b = VK_NULL_HANDLE;
    bool hudless = false;
    int cur = 0;
} fgsrc;

// (2026-11-28, FD1) Frame generation's dumps, for working on it away from the console: RX_VK_FG_DUMP=1 writes, every
// RX_VK_FG_DUMP_EVERY of the game's frames (default 90: 3 s) up to RX_VK_FG_DUMP_MAX of them (default 40), what one made
// frame came from and what it was: the two game frames and the made one (RGBA8), the two quarter-size lumas (R16F), the
// pyramid's lumas and vectors at each level and the filtered ones (RGBA16F), into /app0/fgdump/NNN.bin with NNN.txt naming
// each part's offset, size and format, the camera's start and the settings. Its copies wait for the GPU once, at the next
// game frame (a hitch every 3 s while it is on). Off: nothing made, nothing copied
struct FgDump {
    bool on = false, failed = false, pending = false;
    int every = 90, max = 40, count = 0;
    uint64_t frames = 0;
    VkBuffer buf = VK_NULL_HANDLE;
    VmaAllocation alloc = nullptr;
    void* map = nullptr;
    uint64_t size = 0;
    struct Part { char name[16]; uint64_t off, bytes; uint32_t w, h; const char* fmt; };
    Part parts[24];
    int n = 0;
    char meta[1024] = {};
    // (2026-11-28, FD2) written on a thread of its own: the game is not held while the GPU's copies finish and the file is
    // written (65 MB, seconds at /app0's speed: lsfg3.log's 17.7 s present). A dump due while one is being written is let
    // go (skipped); the buffer is not touched again until the writer is done
    std::atomic<bool> busy{false};
    int skipped = 0;
    uint64_t last = 0;   // (FD4: the frame of the last dump, for RX_VK_FG_DUMP_PITCH's spacing)
} fgd;

void fgdump_part(VkCommandBuffer cmd, const char* name, const Img& img, uint32_t w, uint32_t h, uint32_t bpp, const char* fmt,
                 uint64_t& off) {
    if (fgd.n >= 24 || !img.image) return;
    FgDump::Part& p = fgd.parts[fgd.n++];
    snprintf(p.name, sizeof p.name, "%s", name);
    p.off = off, p.bytes = (uint64_t)w * h * bpp, p.w = w, p.h = h, p.fmt = fmt;
    VkBufferImageCopy c{};
    c.bufferOffset = off;
    c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    c.imageExtent = {w, h, 1};
    vkCmdCopyImageToBuffer(cmd, img.image, VK_IMAGE_LAYOUT_GENERAL, fgd.buf, 1, &c);
    off += (p.bytes + 255) & ~255ull;
}

void fgdump_part(VkCommandBuffer cmd, const char* name, VkImage image, uint32_t w, uint32_t h, uint32_t bpp, const char* fmt,
                 uint64_t& off) {   // (GM1: an image of another file's, the scene's motion and depth)
    Img i;
    i.image = image;
    fgdump_part(cmd, name, i, w, h, bpp, fmt, off);
}

/// After a made set (the fixed multiplier's path, the coarse-to-fine search): its parts copied out, if one is due
const char* fgdump_dir();   // (FD3)
void fgdump_record(VkCommandBuffer cmd, int prev, int cur, const OutSet& set, float t, uint32_t qw, uint32_t qh) {
    static const bool want = getenv("RX_VK_FG_DUMP") && atoi(getenv("RX_VK_FG_DUMP")) != 0;
    if (!want || fgd.failed || fgd.pending || !pyr.ok) return;
    if (!fgd.on) {
        fgd.on = true;
        if (getenv("RX_VK_FG_DUMP_EVERY")) fgd.every = std::clamp(atoi(getenv("RX_VK_FG_DUMP_EVERY")), 1, 100000);
        if (getenv("RX_VK_FG_DUMP_MAX")) fgd.max = std::clamp(atoi(getenv("RX_VK_FG_DUMP_MAX")), 1, 1000);
#ifdef __PROSPERO__
        mkdir("/data/hookshot", 0777);
        mkdir(fgdump_dir(), 0777);   // (FD3)
#endif
        logf("vk: frame generation dumps: to %s, one every %d of the game's frames, %d at most", fgdump_dir(), fgd.every, fgd.max);
    }
    // (FD4) RX_VK_FG_DUMP_PITCH=px: a dump only while the camera tilts up or down at least that many pixels a frame (its turn
    // as frame generation reads it, pyr.cam), at least RX_VK_FG_DUMP_EVERY frames after the last; without it every EVERY frames
    static const float pitch = getenv("RX_VK_FG_DUMP_PITCH") ? (float)atof(getenv("RX_VK_FG_DUMP_PITCH")) : 0.0f;
    if (fgd.count >= fgd.max) return;
    ++fgd.frames;
    // (2026-11-30, FD6) RX_VK_FG_DUMP_PAD=1: L1 + R1 + R3 together dumps the next 8 made frames (each a game frame apart): for
    // a moment no other trigger catches (the ocarina's buttons popping in). The other triggers are not used then
    static const bool pad = getenv("RX_VK_FG_DUMP_PAD") && atoi(getenv("RX_VK_FG_DUMP_PAD")) != 0;
    if (pad) {
        static int seen = -1;
        static uint64_t until = 0;
        const int n = __atomic_load_n(&hos_dump_pad_presses, __ATOMIC_RELAXED);
        if (seen < 0) seen = n;
        if (n != seen) {
            seen = n, until = fgd.frames + 8;
            logf("vk: frame generation dumps: L1 + R1 + R3: the next 8 made frames (FD6, RX_VK_FG_DUMP_PAD)");
        }
        if (fgd.frames >= until) return;
    } else {
        // (2026-11-30, FD5) RX_VK_FG_DUMP_FADE=1: a dump only while the picture fades (the transitions' fades stepped at 30 and
        // no dump of one had been caught: the count starts at the first made frame, the first ones always the title). Each game
        // frame its 1/16 luma is copied into a ring of four small slots; the one written three frames before (done on the GPU by
        // then) is averaged on the CPU and set against the frame before it: a change of over RX_VK_FG_DUMP_FADE_PCT (default 6) %
        // arms dumps for the next 12 frames, at least RX_VK_FG_DUMP_EVERY (default 4 here) apart. RX_VK_FG_DUMP_SKIP=<game frames>
        // (default 0): none before then (the title's own fades). Opt-in and for dumps only: a barrier and a 16 KB copy a frame
        static const bool fade = getenv("RX_VK_FG_DUMP_FADE") && atoi(getenv("RX_VK_FG_DUMP_FADE")) != 0;
        static const uint64_t skip = getenv("RX_VK_FG_DUMP_SKIP") ? (uint64_t)std::max(0, atoi(getenv("RX_VK_FG_DUMP_SKIP"))) : 0;
        if (fade) {
            static VkBuffer lb = VK_NULL_HANDLE;
            static VmaAllocation la = nullptr;
            static void* lm = nullptr;
            static uint64_t ln = 0, slot = 0, armed_until = 0;
            static float last_mean = -1.0f;
            static bool lfail = false;
            static const float pct = getenv("RX_VK_FG_DUMP_FADE_PCT") ? (float)atof(getenv("RX_VK_FG_DUMP_FADE_PCT")) : 6.0f;
            if (!getenv("RX_VK_FG_DUMP_EVERY")) fgd.every = 2;   // (FD5b: 2, a fade's middle is a few frames long)
            if (!lb && !lfail) {
                slot = ((uint64_t)pyr.w2 * pyr.h2 * 2 + 255) & ~255ull;
                if (!create_buffer_cached(slot * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, lb, la, &lm, true)) {
                    lfail = true;
                    logf("vk: frame generation dumps: no buffer for the fade's lumas (FD5): off");
                } else {
                    logf("vk: frame generation dumps: only while the picture fades (over %.1f %% a frame), %d frames apart at least, none "
                         "before game frame %llu (FD5, RX_VK_FG_DUMP_FADE)", pct, fgd.every, (unsigned long long)skip);
                }
            }
            if (lb) {
                if (ln >= 3) {
                    const uint16_t* h = (const uint16_t*)((const uint8_t*)lm + slot * ((ln - 3) & 3));
                    const uint32_t n = pyr.w2 * pyr.h2;
                    double sum = 0, qs[4] = {};   // (FD5b: and each quarter of the picture's)
                    for (uint32_t i = 0; i < n; i++) {
                        const uint32_t v = h[i], e = (v >> 10) & 31, m = v & 1023;
                        const float f = e == 0 ? (float)m / 1024.0f / 16384.0f : e == 31 ? 0.0f : std::ldexp(1.0f + (float)m / 1024.0f, (int)e - 15);
                        const double fv = (v & 0x8000) ? 0.0 : f;
                        sum += fv;
                        const uint32_t x = i % pyr.w2, y = i / pyr.w2;
                        qs[(x * 2 >= pyr.w2 ? 1 : 0) + (y * 2 >= pyr.h2 ? 2 : 0)] += fv;
                    }
                    const float mean = n ? (float)(sum / n) : 0.0f;
                    // (2026-11-30, FD5b, 17.log's dumps: of ten, four were the fade's end (all black or all white) and three a fast camera
                    // turn, none the middle of a fade. A fade now: every quarter of the picture changes the same way, by 6 % or more
                    // (a turn brightens some and darkens others), and the picture is neither black nor white (mean 0.02-0.85))
                    static double last_q[4] = {-1, -1, -1, -1};
                    bool uniform = last_q[0] >= 0;
                    for (int k = 0; k < 4 && uniform; k++) {
                        const double a = last_q[k], b = qs[k];
                        uniform = std::fabs(b - a) > pct / 100.0 * std::max(a, b) && ((b > a) == (mean > last_mean));
                    }
                    for (int k = 0; k < 4; k++) last_q[k] = qs[k];
                    if (last_mean >= 0.0f && uniform && mean > 0.02f && mean < 0.85f && last_mean > 0.02f && last_mean < 0.85f &&
                        std::fabs(mean - last_mean) > pct / 100.0f * std::max(mean, last_mean)) {
                        if (fgd.frames >= armed_until)
                            logf("vk: frame generation dumps: a fade at game frame %llu (luma %.4f -> %.4f) (FD5)",
                                 (unsigned long long)fgd.frames, last_mean, mean);
                        armed_until = fgd.frames + 12;
                    }
                    last_mean = mean;
                }
                full_barrier(cmd);
                VkBufferImageCopy c{};
                c.bufferOffset = slot * (ln & 3);
                c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                c.imageExtent = {pyr.w2, pyr.h2, 1};
                vkCmdCopyImageToBuffer(cmd, pyr.l2[cur].image, VK_IMAGE_LAYOUT_GENERAL, lb, 1, &c);
                full_barrier(cmd);
                ln++;
            }
            if (!lb || fgd.frames < skip || fgd.frames >= armed_until || fgd.frames - fgd.last < (uint64_t)fgd.every) return;
        } else if (fgd.frames < skip) {
            return;
        } else if (pitch > 0.0f) {
            if (fgd.frames - fgd.last < (uint64_t)fgd.every || std::fabs(pyr.cam[1]) < pitch) return;
        } else if (fgd.frames % (uint64_t)fgd.every != 0) {
            return;
        }
    }
    if (fgd.busy.load(std::memory_order_acquire)) return void(fgd.skipped++);   // (FD2: the last one still being written)
    if (!fv_room(256ull << 20)) {   // (FVG1: no dump while memory is short; its buffer let go)
        static int told = 0;
        if (told++ % 50 == 0) logf("vk: frame generation dumps: memory short: none now, the buffer let go (FVG1; %d so far)", told);
        if (fgd.buf) vmaDestroyBuffer(vma, fgd.buf, fgd.alloc), fgd.buf = VK_NULL_HANDLE, fgd.size = 0, fgd.map = nullptr;
        return;
    }
    fgd.last = fgd.frames;
    const uint64_t frame = (uint64_t)fg.w * fg.h * 4, luma = (uint64_t)qw * qh * 2;
    const uint64_t need = 4 * (frame + 256) + 2 * (luma + 256) + 4 * ((uint64_t)pyr.w1 * pyr.h1 * 2 + 256) +
                          4 * ((uint64_t)pyr.c0w * pyr.c0h * 8 + 256) + 1024 +
                          (gmo.have ? 2 * ((uint64_t)gmo.f.width * gmo.f.height * 4 + 256) : 0) +   // (GM1)
                          (fgsrc.hudless ? 3 * (frame + 256) : 0) +   // (HUD1)
                          (hud.hb_tab.image ? (uint64_t)hud.hb_w * hud.hb_h / 16 + 8192 * 4 * 4 + 1024 : 0);   // (HB1)
    if (!fgd.buf || fgd.size < need) {
        if (fgd.buf) vmaDestroyBuffer(vma, fgd.buf, fgd.alloc), fgd.buf = VK_NULL_HANDLE;
        if (!create_buffer_cached(need, VK_BUFFER_USAGE_TRANSFER_DST_BIT, fgd.buf, fgd.alloc, &fgd.map, true)) {
            fgd.failed = true;
            logf("vk: frame generation dumps: no %llu-byte buffer: off", (unsigned long long)need);
            return;
        }
        fgd.size = need;
    }
    full_barrier(cmd);
    fgd.n = 0;
    uint64_t off = 0;
    fgdump_part(cmd, "prev", fg.frames[prev], fg.w, fg.h, 4, "rgba8", off);
    fgdump_part(cmd, "cur", fg.frames[cur], fg.w, fg.h, 4, "rgba8", off);
    fgdump_part(cmd, "made", fgd_fv_made ? *fgd_fv_made : set.frame[0], fg.w, fg.h, 4, "rgba8", off);
    if (fgd_fv_truth) fgdump_part(cmd, "truth", *fgd_fv_truth, fg.w, fg.h, 4, "rgba8", off);   // (LAB1)
    fgdump_part(cmd, "luma_prev", fg.lumas[prev], qw, qh, 2, "r16f", off);
    fgdump_part(cmd, "luma_cur", fg.lumas[cur], qw, qh, 2, "r16f", off);
    fgdump_part(cmd, "l1_prev", pyr.l1[prev], pyr.w1, pyr.h1, 2, "r16f", off);
    fgdump_part(cmd, "l1_cur", pyr.l1[cur], pyr.w1, pyr.h1, 2, "r16f", off);
    fgdump_part(cmd, "l2_prev", pyr.l2[prev], pyr.w2, pyr.h2, 2, "r16f", off);
    fgdump_part(cmd, "l2_cur", pyr.l2[cur], pyr.w2, pyr.h2, 2, "r16f", off);
    fgdump_part(cmd, "f2", pyr.f2, pyr.c2w, pyr.c2h, 8, "rgba16f", off);
    fgdump_part(cmd, "f1", pyr.f1, pyr.c1w, pyr.c1h, 8, "rgba16f", off);
    fgdump_part(cmd, "f0", pyr.f0, pyr.c0w, pyr.c0h, 8, "rgba16f", off);
    fgdump_part(cmd, "fm", pyr.fm, pyr.c0w, pyr.c0h, 8, "rgba16f", off);
    if (gmo.have) {   // (GM1: the scene's motion, render pixels toward the frame before, and its depth, reversed: FSR's)
        fgdump_part(cmd, "gmv", gmo.f.motion_image, gmo.f.width, gmo.f.height, 4, "rg16f", off);
        fgdump_part(cmd, "gdepth", gmo.f.depth_image, gmo.f.width, gmo.f.height, 4, "r32f", off);
    }
    if (fgsrc.hudless) {   // (HUD1: the pair without its HUD, and the HUD's layer: B (its square root) and T, packed RGBA8)
        fgdump_part(cmd, "scene_prev", hud.scenes[prev], fg.w, fg.h, 4, "rgba8", off);
        fgdump_part(cmd, "scene_cur", hud.scenes[cur], fg.w, fg.h, 4, "rgba8", off);
        if (!hud.layer_hdr) fgdump_part(cmd, "hud_layer", hud.layer, fg.w, fg.h, 4, "rgba8", off);
        if (hud.hb_tab.image && hud.hb_b.image) {   // (HB1: the cells' slots and the table: its moving list on row 3)
            fgdump_part(cmd, "hb_cells", hud.hb_b, (hud.hb_w + 7) / 8, (hud.hb_h + 7) / 8, 4, "r32ui", off);
            fgdump_part(cmd, "hb_tab", hud.hb_tab, 2048, 4, 4, "r32ui", off);
        }
    }
    full_barrier(cmd);
    const char* e;
    snprintf(fgd.meta, sizeof fgd.meta,
             "w %u\nh %u\nt %.4f\ncam %.3f %.3f\nsmooth %s\nmedian %s\nr2 %s\nr1 %s\nr0 %s\nhfov %s\npace %d\nmult %d\n"
             "gamemv %d\ngame_have %d\ngame_size %u %u\ngame_frame %llu\ngame_near %.5f\ngame_far %.6g\ngame_fov %.5f\n"
             "gtrust %s\ngbias %s\nhudless %d\nchain_motion %llu\nmotion_delta %lld\nfv %d\nfv_mv_scale %.3f\nsharp %s\n",
             fg.w, fg.h, t, pyr.cam[0], pyr.cam[1], (e = getenv("RX_VK_FG_SMOOTH")) ? e : "0.4",
             (e = getenv("RX_VK_FG_MEDIAN")) ? e : "2", (e = getenv("RX_VK_FG_R2")) ? e : "6", (e = getenv("RX_VK_FG_R1")) ? e : "2",
             (e = getenv("RX_VK_FG_R0")) ? e : "2", (e = getenv("RX_VK_FG_HFOV")) ? e : "70", opts.pace, fg.mult,
             gamemv_wanted() ? 1 : 0, gmo.have ? 1 : 0, gmo.f.width, gmo.f.height, (unsigned long long)gmo.f.frame,
             gmo.f.camera.near_plane, gmo.f.camera.far_plane, gmo.f.camera.fov_y, (e = getenv("RX_VK_FG_GAMEMV_TRUST")) ? e : "0.08",
             (e = getenv("RX_VK_FG_GAMEMV_BIAS")) ? e : "0.02", fgsrc.hudless ? 1 : 0,
             (unsigned long long)fsr3_inputs::motions_taken(), (long long)gmo.delta, fgd_fv_truth ? 1 : 0, fgd_fv_truth ? 2.0 : 1.0,
             (e = getenv("RX_VK_FG_SHARP")) ? e : "0");
    fgd.pending = true;
}

/// The next game frame: the last dump's copies are done once the GPU is idle; written out
// (FD3) Where the dumps go: RX_VK_FG_DUMP_DIR, else on the console the internal storage's /data/hookshot/fgdump. /app0 (the
// title's folder) is where the game reads its .nup from, and slow to write: lsfg4.log's writes there took 6-20 s once an area
// streamed in, and the game's own loading threads waited behind them (0.4-15 fps for a minute)
const char* fgdump_dir() {
    static const char* dir = [] {
        if (const char* e = getenv("RX_VK_FG_DUMP_DIR"); e && *e) return e;
#ifdef __PROSPERO__
        return "/data/hookshot/fgdump";
#else
        return "fgdump";
#endif
    }();
    return dir;
}

void fgdump_write(uint64_t value, float cam0, float cam1) {   // (FD2: the writer thread's part)
    // (the copies recorded with the dump: done once the timeline passes the value that was next when it was handed over)
    if (value) {
        while (vk_timeline_completed() < value) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    fg_async_wait(0, 500);   // (AC1: the copies may be a tail's on the compute queue: everything submitted there so far)
    vmaInvalidateAllocation(vma, fgd.alloc, 0, VK_WHOLE_SIZE);
    char path[256];
    const char* dir = fgdump_dir();
    const auto t0 = std::chrono::steady_clock::now();
    snprintf(path, sizeof path, "%s/%03d.bin", dir, fgd.count);
    FILE* f = fopen(path, "wb");
    uint64_t total = 0;
    if (f) {
        for (int i = 0; i < fgd.n; i++) {
            fseek(f, (long)fgd.parts[i].off, SEEK_SET);
            // (FD3: in 2 MB pieces, 4 ms apart: the game's own reads of the same storage go in between)
            for (uint64_t at = 0; at < fgd.parts[i].bytes; at += 2u << 20) {
                fwrite((const char*)fgd.map + fgd.parts[i].off + at, 1, std::min<uint64_t>(2u << 20, fgd.parts[i].bytes - at), f);
                std::this_thread::sleep_for(std::chrono::milliseconds(4));
            }
            total = std::max(total, fgd.parts[i].off + fgd.parts[i].bytes);
        }
        fclose(f);
    }
    snprintf(path, sizeof path, "%s/%03d.txt", dir, fgd.count);
    if (FILE* m = fopen(path, "w")) {
        fputs(fgd.meta, m);
        for (int i = 0; i < fgd.n; i++)
            fprintf(m, "part %s %llu %llu %u %u %s\n", fgd.parts[i].name, (unsigned long long)fgd.parts[i].off,
                    (unsigned long long)fgd.parts[i].bytes, fgd.parts[i].w, fgd.parts[i].h, fgd.parts[i].fmt);
        fclose(m);
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    logf("vk: frame generation dump %d: %s/%03d.bin (%llu bytes, %d parts; camera start %.1f %.1f px; written in %.0f ms on "
         "its own thread, %d skipped while one was being written)%s", fgd.count, dir, fgd.count, (unsigned long long)total,
         fgd.n, cam0, cam1, ms, fgd.skipped, f ? "" : ": NOT WRITTEN (the file did not open)");
    fgd.count++;
    fgd.busy.store(false, std::memory_order_release);
}

void fgdump_flush() {
    if (!fgd.pending) return;
    fgd.pending = false;
    const uint64_t value = vk_retirement_value();
    if (!value) {   // (no timeline: the whole device, as before)
        std::lock_guard qk(dev.present_mu);
        device_wait_idle_locked();
    }
    fgd.busy.store(true, std::memory_order_release);
    std::thread(fgdump_write, value, pyr.cam[0], pyr.cam[1]).detach();
}

/// (2026-12-03, HB_LOG) RX_VK_FG_HUDTRACK_LOG=1: what fg_hud_track.comp decided for the pieces it moved, read back every 30th set
/// and logged a few sets later (the GPU done by then): each moving piece's root cell (where it is), its cells, its samples, its
/// misfit staying, HB7's bright samples and those bright in one frame only, and the move. For finding why a still piece moves
struct HbLog {
    VkBuffer buf = VK_NULL_HANDLE;
    VmaAllocation alloc = nullptr;
    void* map = nullptr;
    uint64_t pending_at = 0, sets = 0;
    uint32_t gw = 0;
    bool failed = false;
} hblog;
void hb_log_read() {
    if (!hblog.pending_at || hblog.sets < hblog.pending_at + 4 || !hblog.map) return;
    hblog.pending_at = 0;
    invalidate_mapped(hblog.alloc, 4096);
    const uint32_t* u = (const uint32_t*)hblog.map;
    const uint32_t* row0 = u;          // (roots' labels [0, 64), cells [64, 128))
    const uint32_t* row2 = u + 128;    // (coarse best [0, 64), staying sum [64, 128))
    const uint32_t* row3 = u + 256;    // (moving count, then slot and move)
    const uint32_t* er = u + 512;      // (per slot: samples, staying sum)
    const uint32_t* eb = u + 640;      // (per slot: bright samples, bright in one frame only)
    const uint32_t m = std::min(row3[0], 16u);
    if (!m) return;
    for (uint32_t i = 0; i < m; i++) {
        const uint32_t sl = row3[1 + 2 * i] & 63u, e = row3[2 + 2 * i];
        const int dx = (int)(e & 0xffffu) - 1024, dy = (int)(e >> 16) - 1024;
        const uint32_t root = row0[sl] ? row0[sl] - 1 : 0, gw = hblog.gw ? hblog.gw : 1;
        const uint32_t n = er[sl * 2];
        logf("vk: hud track: piece %u at (%u,%u) px, %u cells, %u samples, staying misfit %.3f, bright %u (one frame only %u), "
             "moved by (%d,%d) (HB_LOG)", sl, root % gw * 8, root / gw * 8, row0[64 + sl], n,
             n ? er[sl * 2 + 1] / 64.0 / n : 0.0, eb[sl * 2], eb[sl * 2 + 1], dx, dy);
    }
    (void)row2;
}
void hb_log_copy(VkCommandBuffer cmd, uint32_t gw) {
    hblog.sets++;
    hb_log_read();
    if (hblog.failed || hblog.pending_at || hblog.sets % 30) return;
    if (!hblog.buf && !create_buffer_cached(4096, VK_BUFFER_USAGE_TRANSFER_DST_BIT, hblog.buf, hblog.alloc, &hblog.map)) {
        hblog.failed = true;
        return;
    }
    const uint32_t nc = 67 * 25;
    full_barrier(cmd);
    VkBufferImageCopy t[3]{};
    t[0].bufferOffset = 0, t[0].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, t[0].imageOffset = {0, 0, 0},
    t[0].imageExtent = {128, 1, 1};
    t[1] = t[0], t[1].bufferOffset = 512, t[1].imageOffset = {0, 2, 0};
    t[2] = t[0], t[2].bufferOffset = 1024, t[2].imageOffset = {0, 3, 0}, t[2].imageExtent = {33, 1, 1};
    vkCmdCopyImageToBuffer(cmd, hud.hb_tab.image, VK_IMAGE_LAYOUT_GENERAL, hblog.buf, 3, t);
    VkBufferImageCopy e[2]{};
    e[0].bufferOffset = 2048, e[0].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, e[0].imageOffset = {(int32_t)nc, 0, 0},
    e[0].imageExtent = {2, 64, 1};
    e[1] = e[0], e[1].bufferOffset = 2560, e[1].imageOffset = {(int32_t)(nc + 2 + 49), 0, 0};
    vkCmdCopyImageToBuffer(cmd, hud.hb_err.image, VK_IMAGE_LAYOUT_GENERAL, hblog.buf, 2, e);
    full_barrier(cmd);
    hblog.pending_at = hblog.sets, hblog.gw = gw;
}

/// (2026-11-28, HB1) The HUD's pieces and the moving ones' moves for this set (fg_hud_track.comp), once a set: before the
/// first made frame's HUD. RX_VK_FG_HUDTRACK=0: the steps but the clearing left out (no piece moves: HC1's composite as
/// before). False: its images were not made (the made frames then go without the HUD laid over: the frames as presented)
bool hb_run(VkCommandBuffer cmd, int prev, int cur, uint32_t w, uint32_t h, bool force_off = false) {
    static const bool on = !getenv("RX_VK_FG_HUDTRACK") || atoi(getenv("RX_VK_FG_HUDTRACK")) != 0;
    const bool run_track = on && !force_off;
    if (hud.hb_failed) return false;
    const uint64_t key = hud.scened * 2 + (uint64_t)cur;
    if (run_track && hud.hb_for == key) return true;
    const uint32_t gw = (w + 7) / 8, gh = (h + 7) / 8;
    if (hud.hb_w != w || hud.hb_h != h) {
        hud_retire(hud.hb_a), hud_retire(hud.hb_b);
        hud.hb_w = w, hud.hb_h = h;
        hud.hb_tab_zeroed = false;
    }
    const uint32_t nc = 67 * 25, ew = nc + 2 + 49 + 2;   // (HB7: + the sharp HUD samples and those unchanged)
    const VkImageUsageFlags st = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!run_track) {
        // (2026-12-02, FSR3_PERF4) When speech-bubble tracking is off, fg_hud_composite reads only tab[0,3] == 0:
        // allocate only hb_b + hb_tab, clear them to 0 once on creation, and run ZERO dispatches / ZERO barriers per frame
        // (previously ran step(0) + step(1) = 4.1M texture fetches even with RX_VK_FG_HUDTRACK=0).
        if (!hud_image(cmd, hud.hb_b, gw, gh, VK_FORMAT_R32_UINT, st) ||
            !hud_image(cmd, hud.hb_tab, 8192, 5, VK_FORMAT_R32_UINT, st)) {   // (HB8: 8191 listed cells)
            hud.hb_failed = true;
            logf("vk: frame interpolation: fg_hud_track's images were not made: the HUD as presented over the made frames");
            return false;
        }
        if (!hud.hb_tab_zeroed) {
            const VkClearColorValue zero{};
            const VkImageSubresourceRange all{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdClearColorImage(cmd, hud.hb_b.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &all);
            vkCmdClearColorImage(cmd, hud.hb_tab.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &all);
            VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            b.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            b.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            b.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
            VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            di.memoryBarrierCount = 1, di.pMemoryBarriers = &b;
            vkCmdPipelineBarrier2(cmd, &di);
            hud.hb_tab_zeroed = true;
        }
        return true;
    }
    if (!hud.track_pipe.pipe) {
        const VkDescriptorType S = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, I = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                               B = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        if (!make_pipe(hud.track_pipe, BUILTIN_SPV_ARGS(FG_HUD_TRACK_COMP_SPV), {S, S, S, S, I, I, I, I, B}, 16)) {
            hud.hb_failed = true;
            logf("vk: frame interpolation: fg_hud_track's pipeline was not made: the HUD as presented over the made frames");
            return false;
        }
    }
    if (!hud.hb_ind &&
        !create_buffer_cached(64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                              hud.hb_ind, hud.hb_ind_alloc, nullptr, false)) {
        hud.hb_failed = true;
        logf("vk: frame interpolation: fg_hud_track's indirect buffer was not made: the HUD as presented over the made frames");
        return false;
    }
    if (!hud_image(cmd, hud.hb_a, gw, gh, VK_FORMAT_R32_UINT, st) || !hud_image(cmd, hud.hb_b, gw, gh, VK_FORMAT_R32_UINT, st) ||
        !hud_image(cmd, hud.hb_err, ew, 64, VK_FORMAT_R32_UINT, st) ||
        !hud_image(cmd, hud.hb_tab, 8192, 5, VK_FORMAT_R32_UINT, st)) {   // (HB8: 8191 listed cells, fg_hud_track.comp)
        hud.hb_failed = true;
        logf("vk: frame interpolation: fg_hud_track's images were not made: the HUD as presented over the made frames");
        return false;
    }
    hud.hb_for = key;
    hud.hb_tab_zeroed = false;
    // (2026-12-02, HB3) Bind pipeline & all 9 descriptors ONCE for the entire tracker sequence, cut PROP 16 -> 10 rounds
    // (2^10 = 1024 hops > 4x 1080p cell width), compact moving cells via mode 10, and launch MATCH/BEST/FINE/PICK via
    // vkCmdDispatchIndirect (0 workgroups on idle frames; ~20-40x fewer workgroups when NPC bubbles / rupee popups move).
    VkDescriptorImageInfo ii[8] = {
        {fg.nearest, fg.frames[cur].view, VK_IMAGE_LAYOUT_GENERAL},
        {fg.nearest, hud.scenes[cur].view, VK_IMAGE_LAYOUT_GENERAL},
        {fg.nearest, fg.frames[prev].view, VK_IMAGE_LAYOUT_GENERAL},
        {fg.nearest, hud.scenes[prev].view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, hud.hb_a.view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, hud.hb_b.view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, hud.hb_err.view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, hud.hb_tab.view, VK_IMAGE_LAYOUT_GENERAL},
    };
    VkDescriptorBufferInfo bi{hud.hb_ind, 0, 48};
    VkWriteDescriptorSet ws[9]{};
    for (uint32_t j = 0; j < 8; j++) {
        ws[j].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        ws[j].dstBinding = j;
        ws[j].descriptorCount = 1;
        ws[j].descriptorType = j < 4 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        ws[j].pImageInfo = &ii[j];
    }
    ws[8].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    ws[8].dstBinding = 8;
    ws[8].descriptorCount = 1;
    ws[8].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    ws[8].pBufferInfo = &bi;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hud.track_pipe.pipe);
    vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hud.track_pipe.layout, 0, 9, ws);
    const auto bar = [&](bool indirect_dst) {
        VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        b.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         (indirect_dst ? VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT : VK_PIPELINE_STAGE_2_NONE);
        b.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                          (indirect_dst ? VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT : VK_ACCESS_2_NONE);
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.memoryBarrierCount = 1, di.pMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cmd, &di);
    };
    const auto step = [&](int mode, int flip, uint32_t dw, uint32_t dh, bool indirect_dst = false) {
        const int32_t pc[4] = {(int32_t)w, (int32_t)h, mode, flip};
        vkCmdPushConstants(cmd, hud.track_pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
        descriptors_disturbed();   // (Longshot #2949 port: as pass)
        vkCmdDispatch(cmd, (dw + 7) / 8, (dh + 7) / 8, 1);
        bar(indirect_dst);
    };
    const auto step_ind = [&](int mode, VkDeviceSize ind_off) {
        const int32_t pc[4] = {(int32_t)w, (int32_t)h, mode, 0};
        vkCmdPushConstants(cmd, hud.track_pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
        vkCmdDispatchIndirect(cmd, hud.hb_ind, ind_off);
        bar(false);
    };
    step(0, 0, std::max(ew, 8192u), 64);   // (CLEAR; HB8: the table 8192 wide)
    step(1, 0, gw, gh);
    for (int i = 0; i < 10; i++) step(2, i & 1, gw, gh);   // (PROP: 10 rounds = 1024 hops, ends in lab_a)
    step(3, 0, gw, gh);
    step(4, 0, gw, gh);
    // (2026-12-03, HB7: fg_hud_track.comp edge_still: a piece whose bright part (letters, button plate) stands still is never moved; 107.log's
    // "Fire R2" prompt jumped on made frames. RX_VK_FG_HUDTRACK_EDGE=0: not counted, as before)
    static const bool edge_rule = !getenv("RX_VK_FG_HUDTRACK_EDGE") || atoi(getenv("RX_VK_FG_HUDTRACK_EDGE")) != 0;
    step(9, edge_rule ? 1 : 0, 64, 128);   // (ZERO: 8192 listed cells at most (HB8); HB7's counts with flip 1)
    step(10, 0, 8, 8, true);         // (COMPACT: 1 WG, writes indirect args for MATCH/BEST/FINE/PICK)
    step_ind(5, 0);                  // (MATCH: 0 WGs when idle, ~20-40x fewer when bubbles move)
    step_ind(6, 12);                 // (BEST)
    step_ind(7, 24);                 // (FINE)
    step_ind(8, 36);                 // (PICK)
    static const bool hb_log_on = getenv("RX_VK_FG_HUDTRACK_LOG") && atoi(getenv("RX_VK_FG_HUDTRACK_LOG")) != 0;
    if (hb_log_on) hb_log_copy(cmd, gw);   // (HB_LOG)
    hud.hb_sets++;
    static bool told = false;
    if (!told) {
        told = true;
        logf("vk: frame interpolation: the HUD's pieces that move between the game's frames (speech bubbles & pickups) drawn "
             "at the made frame's time, each whole (HB3 indirect; RX_VK_FG_HUDTRACK=0: off); a piece whose bright part stands "
             "still is never moved: %s (HB7, RX_VK_FG_HUDTRACK_EDGE)", edge_rule ? "on" : "off");
    }
    return true;
}

/// The frame at t between fg.frames[prev] and fg.frames[cur] along the vectors make_flow gave, into out
void synth_pass_frames(VkCommandBuffer cmd, VkImageView fa, VkImageView fb, const FlowOut& f, VkImageView out, uint32_t uw,
                       uint32_t uh, float t, int prev, int cur);
/// (2026-11-30, CG4) The gate's decision (fg_gate.comp mode 1) after the HUD's composite, and a gated frame is the frame before
/// as presented (fg.frames[prev]), not the synth's frame before: with the HUD-less frames that was the scene before its fade
/// layer, and the composite laid over it left it undimmed: the user's 19-13-16 video, every made frame of the fade brighter
/// than both its neighbours (35 against 25 and 19), the sky blown white
void gate_apply(VkCommandBuffer cmd, int prev, int cur, VkImageView out, uint32_t uw, uint32_t uh) {
    const bool force = pyr.gate_force && pyr.gate_ok;
    pyr.gate_force = false;
    if (!pyr.gate_pending && !force) return;
    pyr.gate_pending = false;
    struct { int32_t w, h, mode; float pct, least, fade; } pc{(int32_t)uw, (int32_t)uh, 1, pyr.gate_pc[0], pyr.gate_pc[1], pyr.gate_pc[2]};
    if (force) pc.pct = 0.0f, pc.least = -1.0f;   // (every frame gates: moved >= -1 x samples, bad x 100 >= 0)
    pass(cmd, pyr.gate, {{out, VK_NULL_HANDLE}, {fg.frames[prev].view, fg.nearest}, {pyr.gate_stat.view, VK_NULL_HANDLE},
                         {fg.frames[prev].view, fg.nearest}, {fg.frames[cur].view, fg.nearest}}, uw, uh, &pc, sizeof pc);
}
void synth_pass_body(VkCommandBuffer cmd, int prev, int cur, const FlowOut& f, VkImageView out, uint32_t uw, uint32_t uh, float t);
/// (2026-12-01, FL1/FC1) fg_fade_fit.comp over this pair: one workgroup over a 16-pixel grid of both frames (8160 samples at 1080p),
/// its models into fadefit.par for this made frame's synth and HUD composite. sa, sb: the pictures the synth makes it from (the
/// HUD-less scenes, or the frames as presented); game: the scene's motion is there (FC1 needs it)
void fade_fit(VkCommandBuffer cmd, int prev, int cur, VkImageView sa, VkImageView sb, uint32_t uw, uint32_t uh, bool game) {
    if (!fadefit_on() || !fadefit.par.view || !pyr.ok) return;
    if (!fadefit.tried) {
        fadefit.tried = true;
        const VkDescriptorType S = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, I = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        fadefit.ok = make_pipe(fadefit.pipe, BUILTIN_SPV_ARGS(FG_FADE_FIT_COMP_SPV), {S, S, S, S, I, S}, 24);
        logf("vk: frame interpolation: %s (FL1/FC1, RX_VK_FG_FADEFIT=0: off, and the fade gate CG3 on again)",
             fadefit.ok ? "fades as one model for the whole picture: a layer's T and W blended at the made frame's time, a fade in the "
                          "scene brought to its in-between before the synth"
                        : "fg_fade_fit's pipeline was not made: fades as before");
    }
    if (!fadefit.ok) return;
    const bool g = game && gmo.have && gmo.f.motion && gmo.f.width && gmo.f.height;
    struct { int32_t w, h, step, game; float sx, sy; } pc{(int32_t)uw, (int32_t)uh, 16, g ? 1 : 0,
                                                       g ? (float)uw / (float)gmo.f.width * fv_mv_scale : 0.0f,
                                                       g ? (float)uh / (float)gmo.f.height * fv_mv_scale : 0.0f};
    pass(cmd, fadefit.pipe, {{fg.frames[prev].view, fg.nearest}, {fg.frames[cur].view, fg.nearest}, {sa, fg.linear}, {sb, fg.nearest},
                             {fadefit.par.view, VK_NULL_HANDLE}, {g ? gmo.f.motion : sb, fg.linear}}, 8, 8, &pc, sizeof pc);
}
void synth_pass(VkCommandBuffer cmd, int prev, int cur, const FlowOut& f, VkImageView out, uint32_t uw, uint32_t uh, float t) {
    synth_pass_body(cmd, prev, cur, f, out, uw, uh, t);
    gate_apply(cmd, prev, cur, out, uw, uh);
}
void synth_pass_body(VkCommandBuffer cmd, int prev, int cur, const FlowOut& f, VkImageView out, uint32_t uw, uint32_t uh, float t) {
    // (HUD1: the HUD-less frames, and this frame's HUD laid over the made one after)
    const bool hudless = fgsrc.hudless && fgsrc.cur == cur;
    fade_fit(cmd, prev, cur, hudless ? fgsrc.a : fg.frames[prev].view, hudless ? fgsrc.b : fg.frames[cur].view, uw, uh, f.game);   // (FL1/FC1)
    synth_pass_frames(cmd, hudless ? fgsrc.a : fg.frames[prev].view, hudless ? fgsrc.b : fg.frames[cur].view, f, out, uw, uh, t,
                      prev, cur);
    // (HM1) the HUD that moves with the world (the speech bubbles) carried to its place in between along the scene's motion;
    // with the scene's motion and the SDR layer. Off unless RX_VK_FG_HUDMOVE=1: replayed on a dump with three bubbles
    // (hookshot dump 8), the scene's motion under a bubble is the wall's far behind it, not the person's it hangs over, and
    // the two frames' bubbles blended along it doubled their text; the new frame's bubble where it is stays clean
    static const bool hudmove = getenv("RX_VK_FG_HUDMOVE") && atoi(getenv("RX_VK_FG_HUDMOVE")) != 0;
    if (hudless && hudmove && f.game && !hud.layer_hdr) {
        if (!hud.move_tried) {
            hud.move_tried = true;
            const VkDescriptorType S = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, I = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            if (make_pipe(hud.move_pipe, BUILTIN_SPV_ARGS(FG_HUD_MOVE_COMP_SPV), {I, S, S, S, S, S, S}, 24))
                logf("vk: frame interpolation: the HUD that moves with the world (speech bubbles) carried with it (HM1)");
            else
                logf("vk: frame interpolation: fg_hud_move's pipeline was not made: the new frame's HUD where it is");
        }
        if (hud.move_pipe.pipe) {
            struct { int32_t w, h; float t, sx, sy; int32_t pq; } pc{(int32_t)uw, (int32_t)uh, t, (float)uw / (float)gmo.f.width,
                                                                      (float)uh / (float)gmo.f.height, 0};
            pass(cmd, hud.move_pipe,
                 {{out, VK_NULL_HANDLE}, {fg.frames[cur].view, fg.nearest}, {hud.layer.view, fg.nearest},
                  {fg.frames[prev].view, fg.nearest}, {hud.scenes[prev].view, fg.nearest}, {hud.scenes[cur].view, fg.nearest},
                  {gmo.f.motion, fg.linear}},
                 uw, uh, &pc, sizeof pc);
            return;
        }
    }
    if (hudless && hb_run(cmd, prev, cur, uw, uh)) {
        // (FL1: fg_fade_fit's par when it ran for this frame; else any R32UI image, its mark absent and fl 0)
        const bool fl = fadefit_on() && fadefit.ok && fadefit.par.view;
        struct { int32_t w, h, pq; float t; int32_t fl; } pc{(int32_t)uw, (int32_t)uh, 0, t, fl ? 1 : 0};
        const Pipe& over = hud.layer_hdr ? hud.over_pipe : hud.over_pipe_rgba8;
        pass(cmd, over,
             {{out, VK_NULL_HANDLE}, {fg.frames[cur].view, fg.nearest}, {hud.layer.view, fg.nearest},
              {hud.scenes[cur].view, fg.nearest}, {hud.hb_b.view, VK_NULL_HANDLE}, {hud.hb_tab.view, VK_NULL_HANDLE},
              {fg.frames[prev].view, fg.nearest}, {hud.scenes[prev].view, fg.nearest},   // (FS2: the frame before's, for a fade)
              {fl ? fadefit.par.view : hud.hb_tab.view, VK_NULL_HANDLE}},
             uw, uh, &pc, sizeof pc);
    }
}
/// (2026-12-01, SF1) fg_scatter.comp's three passes for this made frame (clear, the nearest depths, the winners' motion): true when
/// zt, vt and za hold this pair's fields for fg_synth3. Its images are made at the first need, at half the output's size, only
/// while fv_room(64 MB) (the reserve and the band kept free); refused, it asks again after 600 frames
bool sf_run(VkCommandBuffer cmd, uint32_t uw, uint32_t uh, float t) {
    if (!sf_on() || !sfs.dummy.view || !gmo.have || !gmo.f.depth || !gmo.f.motion || !gmo.f.width || !gmo.f.height) return false;
    const uint32_t hw = (uw + 1) / 2, hh = (uh + 1) / 2;
    if (sfs.have && (sfs.hw != hw || sfs.hh != hh)) {
        for (Img* i : {&sfs.zt, &sfs.vt, &sfs.za}) drop_img(*i);
        sfs.have = false;
    }
    if (!sfs.have) {
        static uint64_t refused_at = 0, calls = 0;
        ++calls;
        if (refused_at && calls - refused_at < 600) return false;
        const VkImageUsageFlags st = VK_IMAGE_USAGE_STORAGE_BIT;
        if (!fv_room(64ull << 20) || !make_img(sfs.zt, hw, hh, VK_FORMAT_R32_UINT, st) ||
            !make_img(sfs.vt, hw, hh, VK_FORMAT_R16G16_SFLOAT, st) || !make_img(sfs.za, hw, hh, VK_FORMAT_R32_UINT, st)) {
            for (Img* i : {&sfs.zt, &sfs.vt, &sfs.za}) drop_img(*i);
            refused_at = calls;
            static int told = 0;
            if (told++ < 4) logf("vk: frame interpolation: the motion's forward scatter not made (%s): the synth's walk alone (SF1)",
                                 fv_room(64ull << 20) ? "its images" : "free memory under the reserve, the band and 64 MB");
            return false;
        }
        for (Img* i : {&sfs.zt, &sfs.vt, &sfs.za}) to_general(cmd, i->image);
        sfs.hw = hw, sfs.hh = hh, sfs.have = true;
    }
    if (!sfs.tried) {
        sfs.tried = true;
        const VkDescriptorType S = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, I = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        sfs.ok = make_pipe(sfs.pipe, BUILTIN_SPV_ARGS(FG_SCATTER_COMP_SPV), {S, S, I, I, I}, 24);
        if (sfs.ok)
            logf("vk: frame interpolation: the scene's motion carried to each made frame's time, the nearest surface kept; the frame "
                 "before's hidden places known (%ux%u; SF1, opt-in: RX_VK_FG_SCATTER=1; FB1 %s, RX_VK_FG_FIELDB=0: off)", hw, hh,
                 fieldb_on() ? "on" : "off");
        else
            logf("vk: frame interpolation: fg_scatter's pipeline was not made: the synth's walk alone (SF1)");
    }
    if (!sfs.ok) return false;
    struct { int32_t w, h, mode; float t, msx, msy; } pc{(int32_t)uw, (int32_t)uh, 0, t,
                                                         (float)uw / (float)gmo.f.width * fv_mv_scale,
                                                         (float)uh / (float)gmo.f.height * fv_mv_scale};
    for (int mode = 0; mode < 3; mode++) {
        pc.mode = mode;
        pass(cmd, sfs.pipe, {{gmo.f.motion, fg.linear}, {gmo.f.depth, fg.nearest}, {sfs.zt.view, VK_NULL_HANDLE},
                             {sfs.vt.view, VK_NULL_HANDLE}, {sfs.za.view, VK_NULL_HANDLE}}, hw, hh, &pc, sizeof pc);
    }
    return true;
}
void synth_pass_inner(VkCommandBuffer cmd, VkImageView fa, VkImageView fb, const FlowOut& f, VkImageView out, uint32_t uw,
                      uint32_t uh, float t, int prev, int cur) {
    // (2026-11-30, CUT1: 28.log's dumps, 013: the camera cut to a new view between the two game frames (its turn read as 946 px
    // of 1920) and the made frame was both views torn into each other: the fragments in transitions and the song's scenes,
    // which cut. Across a cut there is nothing between the frames to make: the made frame is the frame before, as it is (one
    // repeat). MN3: the same for the game's pause and panel menus opening and closing (the menu's own screen fading in over a
    // dimmed, changed picture: the user's screenshot, bright outlines of the menu's art), 300 ms after the menu comes or goes.
    // RX_VK_FG_CUT=0: neither)
    static const bool cut_on = !getenv("RX_VK_FG_CUT") || atoi(getenv("RX_VK_FG_CUT")) != 0;
    if (cut_on) {
        static int menu_was = 0;
        static std::chrono::steady_clock::time_point menu_changed{};
        static int64_t st_cuts = 0, st_menu = 0;
        const int menu_now = hos_oot_menu_pages() ? 1 : 0;
        const auto tnow = std::chrono::steady_clock::now();
        // (2026-12-01, MN4: 47.log, leaving the L1 menu "a noticeable slowdown followed by a catch-up, as if the game were put in 30":
        // the menu's flag stays up 250 ms after its last update (host/oot_menu.c), while the cap is 60 and its frames pass through
        // (MU1/MU2: its closing at real 60), and when it fell MN3 made every made frame the frame before for 300 ms more: 9 game
        // frames at 30. Closing has nothing left to hide by then: only an opening is held. RX_VK_FG_MENU_CLOSE_MS=<ms>: a closing
        // held that long (0 default; 300: as before))
        static const int close_ms = std::clamp(getenv("RX_VK_FG_MENU_CLOSE_MS") ? atoi(getenv("RX_VK_FG_MENU_CLOSE_MS")) : 0, 0, 2000);
        static int menu_dir = 0;
        if (menu_now != menu_was) menu_dir = menu_now ? 1 : -1, menu_was = menu_now, menu_changed = tnow;
        const auto hold = std::chrono::milliseconds(menu_dir > 0 ? 300 : close_ms);
        const bool menu_turning = menu_changed.time_since_epoch().count() && tnow - menu_changed < hold;
        const bool cut = std::fabs(pyr.cam[0]) > 0.35f * (float)uw || std::fabs(pyr.cam[1]) > 0.35f * (float)uh;
        if (cut || menu_turning) {
            t = 0.0f;
            pyr.gate_force = true;   // (CG4: and the frame before as presented replaces it, after the HUD's composite)
            const int64_t n = cut ? ++st_cuts : ++st_menu;
            if (n <= 2 || n % 100 == 0)
                logf("vk: frame interpolation: %s: the made frame is the frame before (%lld so far; CUT1/MN3, RX_VK_FG_CUT=0: off)",
                     cut ? "a camera cut" : "the game's menu opening or closing", (long long)n);
        }
    }
    // (2026-11-30, MN2: the game's pause and panel menus came out at the game's 30. No scene is drawn under them, and the scene's
    // motion GM1 read was the last one drawn before the menu opened: the menu's pieces were fetched along the camera's last turn,
    // disagreed, and took the nearer frame whole. With a menu up, the image search's motion alone. RX_VK_FG_MENU_SEARCH=0: as before)
    static const bool mn2_on = !getenv("RX_VK_FG_MENU_SEARCH") || atoi(getenv("RX_VK_FG_MENU_SEARCH")) != 0;
    const bool menu_up = mn2_on && f.pyramid && hos_oot_menu_pages();
    if (f.game && !menu_up) {   // (GM1)
        static const float trust = std::clamp((float)(getenv("RX_VK_FG_GAMEMV_TRUST") ? atof(getenv("RX_VK_FG_GAMEMV_TRUST")) : 0.08), 0.0f, 1.0f);
        static const float bias = std::clamp((float)(getenv("RX_VK_FG_GAMEMV_BIAS") ? atof(getenv("RX_VK_FG_GAMEMV_BIAS")) : 0.02), -1.0f, 1.0f);
        static const float show = getenv("RX_VK_FG_GAMEMV_SHOW") && atoi(getenv("RX_VK_FG_GAMEMV_SHOW")) != 0 ? 1.0f : 0.0f;
        // (2026-11-30, FS5) RX_VK_FG_GAMEMV_DILATE=1: the nearest surface's motion at depth edges (fg_synth3.comp gm); opt-in
        static const float dilate = getenv("RX_VK_FG_GAMEMV_DILATE") && atoi(getenv("RX_VK_FG_GAMEMV_DILATE")) != 0 && gmo.f.depth ? 1.0f : 0.0f;
        // (2026-11-30, AC1) RX_VK_FG_ACTOR=1: the characters' own motion trusted where it stands out from its surroundings (opt-in)
        static const float actor = getenv("RX_VK_FG_ACTOR") && atoi(getenv("RX_VK_FG_ACTOR")) != 0 ? 1.0f : 0.0f;
        // (2026-11-30, SH1) RX_VK_FG_SHARP=1: Catmull-Rom fetches for the made pixel's samples (opt-in until the measuring mode says)
        static const float sharp = getenv("RX_VK_FG_SHARP") && atoi(getenv("RX_VK_FG_SHARP")) != 0 ? 1.0f : 0.0f;
        const float fc = fadefit_on() && fadecomp_on() && fadefit.ok ? 1.0f : 0.0f;   // (FC1: fg_fade_fit ran before this synth)
        const bool sfr = sf_run(cmd, uw, uh, t);   // (SF1; without its fields: R32UI par and the 1x1 RG16F in their places, unread)
        // (2026-12-01, RB8) RX_VK_FG_BASE (default 1): fg_synth3's lsfg8 rules with the later fixes; 0: the 12-01 morning rules
        static const float base = !getenv("RX_VK_FG_BASE") || atoi(getenv("RX_VK_FG_BASE")) != 0 ? 1.0f : 0.0f;
        static bool rb8_said = false;
        if (!rb8_said) {
            rb8_said = true;
            logf("vk: frame interpolation: fg_synth3's rules: %s (RB8, RX_VK_FG_BASE)",
                 base > 0.5f ? "lsfg8's (11-28) with the fade, stairs, HUD and gate fixes" : "12-01 morning's (SM1, GH1, GH2)");
        }
        // (2026-12-02, DK1) RX_VK_FG_DARK=<floor> (1 = 0.0625): the synth's tests scaled up on dark pairs (night ghosting); opt-in
        static const float dark = [] {
            const char* e = getenv("RX_VK_FG_DARK");
            if (!e) return 0.0f;
            const float v = (float)atof(e);
            const float r = v >= 1.0f ? 0.0625f : std::clamp(v, 0.0f, 0.25f);
            logf("vk: frame interpolation: dark pairs' tests scaled up to %.1fx (DK1, RX_VK_FG_DARK)", r > 0.0f ? 0.25f / r : 1.0f);
            return r;
        }();
        const float pc[15] = {t, f.cell, f.cell, (float)uw / (float)gmo.f.width * fv_mv_scale, (float)uh / (float)gmo.f.height * fv_mv_scale, trust, bias, show, dilate, actor, sharp, fc, sfr ? (fieldb_on() ? 2.0f : 1.0f) : 0.0f, base, dark};   // (FB1: 2; RB8; DK1)
        pass(cmd, pyr.synth3, {{fa, fg.linear}, {fb, fg.linear}, {f.view, fg.nearest},
                               {gmo.f.motion, fg.linear}, {out, VK_NULL_HANDLE}, {pyr.l2[prev].view, fg.linear},
                               {pyr.l2[cur].view, fg.linear}, {gmo.f.depth ? gmo.f.depth : gmo.f.motion, fg.nearest},
                               {fadefit.par.view, VK_NULL_HANDLE}, {sfr ? sfs.zt.view : fadefit.par.view, VK_NULL_HANDLE},
                               {sfr ? sfs.vt.view : sfs.dummy.view ? sfs.dummy.view : pyr.f0.view, VK_NULL_HANDLE}, {sfr ? sfs.za.view : fadefit.par.view, VK_NULL_HANDLE}},
             uw, uh, pc, sizeof pc);
        return;
    }
    if (f.pyramid) {
        const float pc[3] = {t, f.cell, f.cell};
        pass(cmd, pyr.synth2, {{fa, fg.linear}, {fb, fg.linear}, {f.view, fg.nearest},
                               {out, VK_NULL_HANDLE}}, uw, uh, pc, sizeof pc);
        return;
    }
    pass(cmd, fg.synth, {{fa, fg.linear}, {fb, fg.linear}, {f.view, fg.nearest},
                         {out, VK_NULL_HANDLE}}, uw, uh, &t, 4);
}

/// (2026-11-30, CG2) The made frame, then its confidence gate (fg_gate.comp): a frame where most of what moved has no motion
/// that explains it (a menu's list scrolling, a screen sliding in, a cut, a transition's picture changing whole: the user's
/// 30.log videos, text torn in strips) is the frame before as it is, one repeat, not a torn picture. Only after the image
/// search's synth (fg_synth2/3.comp mark their pixels in alpha). RX_VK_FG_GATE=0: off; RX_VK_FG_GATE_PCT (15, with the scene's motion; menus RX_VK_FG_GATE_MENU_PCT 25): the share of
/// the moved samples unexplained that gates; RX_VK_FG_GATE_LEAST (0.03): the share of the picture that must have moved
void synth_pass_frames(VkCommandBuffer cmd, VkImageView fa, VkImageView fb, const FlowOut& f, VkImageView out, uint32_t uw,
                       uint32_t uh, float t, int prev, int cur) {
    synth_pass_inner(cmd, fa, fb, f, out, uw, uh, t, prev, cur);
    static const bool on = !getenv("RX_VK_FG_GATE") || atoi(getenv("RX_VK_FG_GATE")) != 0;
    // (the share differs by synth: offline on the hookshot/latest-record/transition dumps, play with the scene's motion
    // (fg_synth3) leaves 2-9 % of what moved unexplained, a camera cut 13 %; the image search alone (fg_synth2: menus, no scene)
    // 30-60 % in 28.log's menu dumps, but 16-48 % in play too (the old Kakariko dumps), so it gates there only with a menu up)
    static const float pct_scene = std::clamp((float)(getenv("RX_VK_FG_GATE_PCT") ? atof(getenv("RX_VK_FG_GATE_PCT")) : 15.0), 1.0f, 100.0f);
    static const float pct_menu = std::clamp((float)(getenv("RX_VK_FG_GATE_MENU_PCT") ? atof(getenv("RX_VK_FG_GATE_MENU_PCT")) : 25.0), 1.0f, 100.0f);
    static const bool mn2_gate = !getenv("RX_VK_FG_MENU_SEARCH") || atoi(getenv("RX_VK_FG_MENU_SEARCH")) != 0;
    const bool menu = hos_oot_menu_pages() != 0;
    const bool scene_synth = f.game && !(mn2_gate && menu) && pyr.synth3.pipe;
    // (2026-11-30, CG6: the measuring run's worst frames (img_dump/more1): the title's Load list scrolling, torn, not gated: no
    // pause menu up (hos_oot_menu_open is the pause and panel menus'), so 45 % and 15 % of the picture moved. With no scene and
    // no scene motion (f.game false: the title, its lists, the menus) it is a menu's picture: the menus' thresholds)
    const bool menu_like = menu || !f.game;
    const float pct = scene_synth ? pct_scene : menu_like ? pct_menu : 45.0f;
    // (2026-11-30, CG5: 33.log's dumps, play: Link fighting (sword trails, sparks: 4-6 % of the picture moved, 57-60 % of it
    // unexplained), the Stalchildren (4 %, 61 %): gated, every fight in repeated frames. A torn picture is a large share of it:
    // the transitions' 32 %, the menus' 6-22 %. Outside a menu at least RX_VK_FG_GATE_LEAST (0.15) of the picture must have
    // moved; with a menu up RX_VK_FG_GATE_MENU_LEAST (0.03))
    static const float least_play = std::clamp((float)(getenv("RX_VK_FG_GATE_LEAST") ? atof(getenv("RX_VK_FG_GATE_LEAST")) : 0.15), 0.0f, 1.0f);
    static const float least_menu = std::clamp((float)(getenv("RX_VK_FG_GATE_MENU_LEAST") ? atof(getenv("RX_VK_FG_GATE_MENU_LEAST")) : 0.03), 0.0f, 1.0f);
    const float least = menu_like ? least_menu : least_play;
    if (!on || !f.pyramid) return;   // (the block matching's synth marks nothing)
    if (!pyr.gate_tried) {
        pyr.gate_tried = true;
        const VkDescriptorType S = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, I = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        pyr.gate_ok = make_pipe(pyr.gate, BUILTIN_SPV_ARGS(FG_GATE_COMP_SPV), {I, S, I, S, S}, 24) &&
                      make_img(pyr.gate_stat, 16, 1, VK_FORMAT_R32_UINT, VK_IMAGE_USAGE_STORAGE_BIT);
        if (pyr.gate_ok) to_general(cmd, pyr.gate_stat.image);
        logf("vk: frame interpolation: %s (CG2: a made frame where over %.0f %% (menus: RX_VK_FG_GATE_MENU_PCT) of what moved is unexplained is the frame before; "
             "RX_VK_FG_GATE=0: off)", pyr.gate_ok ? "the confidence gate on" : "the confidence gate's pipeline or image not made",
             pct_scene);
    }
    if (!pyr.gate_ok) return;
    // (2026-11-30, CG3) RX_VK_FG_GATE_FADE=<%> (5; 0 off; a transition's fade moves 6-8 % a game frame, the light of play 1 % or less): a fade (each quarter of the presented picture darker, or each
    // lighter, by over that share from the frame before) gates too: fg_gate.comp mode 3
    // (2026-12-01, FL1/FC1: with the fade fit on (the default) a fade is interpolated, not gated: 0 unless set)
    static const float fade = std::clamp((float)(getenv("RX_VK_FG_GATE_FADE") ? atof(getenv("RX_VK_FG_GATE_FADE")) : fadefit_on() ? 0.0 : 5.0), 0.0f, 100.0f);
    struct { int32_t w, h, mode; float pct, least, fade; } pc{(int32_t)uw, (int32_t)uh, 2, pct, least, fade};
    const auto run = [&](int mode, uint32_t w, uint32_t h) {
        pc.mode = mode;
        pass(cmd, pyr.gate, {{out, VK_NULL_HANDLE}, {fa, fg.nearest}, {pyr.gate_stat.view, VK_NULL_HANDLE},
                             {fg.frames[prev].view, fg.nearest}, {fg.frames[cur].view, fg.nearest}}, w, h, &pc, sizeof pc);
    };
    run(2, 16, 1);
    if (fade > 0.0f) run(3, (uw + 15) / 16, (uh + 15) / 16);
    run(0, (uw + 3) / 4, (uh + 3) / 4);
    // (CG4: the decision, mode 1, after the HUD's composite: gate_apply at synth_pass's end)
    pyr.gate_pending = true, pyr.gate_pc[0] = pct, pyr.gate_pc[1] = least, pyr.gate_pc[2] = fade;
}

// The fixed CRT profiles need no history or LUTs. Only the selected pipeline is made, and no CRT
// resource is touched while Off (including the normal direct-present path).
struct CrtState {
    bool init = false, failed = false;
    bool tried[3] = {};
    Pipe downsample, filter[3];
    VkSampler nearest = VK_NULL_HANDLE, linear = VK_NULL_HANDLE;
    Img raster, output;
    uint32_t rw = 0, rh = 0, w = 0, h = 0;
} crt;

bool init_crt(int filter) {
    const VkDescriptorType S = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, I = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    if (!crt.init) {
        crt.init = crt.failed = true;
        VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        si.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
        si.maxLod = 0.0f;
        if (dev.push_descriptor && vkCmdPushDescriptorSetKHR &&
            make_pipe(crt.downsample, BUILTIN_SPV_ARGS(CRT_DOWNSAMPLE_COMP_SPV), {S, I}, 0)) {
            if (vkCreateSampler(dev.device, &si, nullptr, &crt.nearest) != VK_SUCCESS) {
                crt.nearest = VK_NULL_HANDLE;
            } else {
                si.magFilter = si.minFilter = VK_FILTER_LINEAR;
                if (vkCreateSampler(dev.device, &si, nullptr, &crt.linear) == VK_SUCCESS) crt.failed = false;
                else crt.linear = VK_NULL_HANDLE;
            }
        }
        if (crt.failed) {
            drop_pipe(crt.downsample);
            if (crt.nearest) vkDestroySampler(dev.device, crt.nearest, nullptr);
            if (crt.linear) vkDestroySampler(dev.device, crt.linear, nullptr);
            crt.nearest = crt.linear = VK_NULL_HANDLE;
            logf("vk: CRT filter unavailable: its pipeline or samplers could not be made; the unfiltered picture is kept");
        }
    }
    if (crt.failed) return false;
    if (!crt.tried[filter]) {
        crt.tried[filter] = true;
        // (each filter's shader through builtin_spv, RX_VK_SHADER_DIR: only the one asked for is looked up)
        const bool made = filter == 0   ? make_pipe(crt.filter[filter], BUILTIN_SPV_ARGS(CRT_LOTTES_COMP_SPV), {S, I}, 36)
                          : filter == 1 ? make_pipe(crt.filter[filter], BUILTIN_SPV_ARGS(CRT_HYLLIAN_COMP_SPV), {S, I}, 36)
                                        : make_pipe(crt.filter[filter], BUILTIN_SPV_ARGS(CRT_ZFAST_COMP_SPV), {S, I}, 36);
        if (!made)
            logf("vk: CRT filter unavailable: shader %d could not be made; the unfiltered picture is kept", filter);
    }
    return crt.filter[filter].pipe != VK_NULL_HANDLE;
}

VkImage record_crt(VkCommandBuffer cmd, VkImageView src, uint32_t sw, uint32_t sh, uint32_t dw, uint32_t dh,
                   VkImageView& output_view) {
    const int mode = opts.crt_filter;
    const auto raster = crt_policy::raster(dw, dh, opts.crt_lines);
    const int filter = mode <= 2 ? 0 : mode - 2;
    if (!src || !sw || !sh || !raster.w || !raster.h || !init_crt(filter)) return VK_NULL_HANDLE;
    if (crt.rw != raster.w || crt.rh != raster.h || crt.w != dw || crt.h != dh) {
        {
            std::lock_guard qk(dev.present_mu);
            device_wait_idle_locked();
        }
        drop_img(crt.raster);
        drop_img(crt.output);
        crt.rw = crt.rh = crt.w = crt.h = 0;
        const VkImageUsageFlags sampled = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        if (!make_img(crt.raster, raster.w, raster.h, VK_FORMAT_R8G8B8A8_UNORM, sampled) ||
            !make_img(crt.output, dw, dh, VK_FORMAT_R8G8B8A8_UNORM, sampled | VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) {
            drop_img(crt.raster);
            drop_img(crt.output);
            crt.failed = true;
            logf("vk: CRT filter unavailable: its images could not be made; the unfiltered picture is kept");
            return VK_NULL_HANDLE;
        }
        crt.rw = raster.w, crt.rh = raster.h, crt.w = dw, crt.h = dh;
        to_general(cmd, crt.raster.image);
        to_general(cmd, crt.output.image);
    }
    const char* labels[] = {"", "crt-lottes-aperture", "crt-lottes-tv", "crt-hyllian", "crt-zfast"};
    GprofSpan timing(cmd, labels[mode]);   // existing opt-in GPU counters; no timestamp queries unless requested
    // Reduce the finished picture, not the 3D before its temporal upscaler. Area weights avoid aliasing
    // high-resolution detail into the deliberately low-resolution tube raster.
    pass(cmd, crt.downsample, {{src, crt.nearest}, {crt.raster.view, VK_NULL_HANDLE}}, raster.w, raster.h);
    const struct { float source[4], output[4]; uint32_t style; } pc{
        {(float)raster.w, (float)raster.h, 1.0f / raster.w, 1.0f / raster.h},
        {(float)dw, (float)dh, 1.0f / dw, 1.0f / dh}, (uint32_t)mode};
    static_assert(sizeof pc == 36);
    pass(cmd, crt.filter[filter], {{crt.raster.view, mode == 4 ? crt.linear : crt.nearest},
                                  {crt.output.view, VK_NULL_HANDLE}}, dw, dh, &pc, sizeof pc);
    static int last_mode = 0;
    static uint32_t last_w = 0, last_h = 0, last_lines = 0;
    if (last_mode != mode || last_w != dw || last_h != dh || last_lines != raster.h) {
        logf("vk: CRT %s: %ux%u virtual raster, %ux%u output; after scaling, before Longshot overlays",
             labels[mode], raster.w, raster.h, dw, dh);
        last_mode = mode, last_w = dw, last_h = dh, last_lines = raster.h;
    }
    output_view = crt.output.view;
    return crt.output.image;
}

// (longshot) The display thread's wait for a frame's time, on a high-resolution timer. sleep_for rests on the system timer,
// whose 1 ms (timeBeginPeriod) Windows 11 does not keep for a process whose window it takes as unseen: with the presents
// no longer blocking (a present queue of their own) the thread slept before most frames and woke up to 20 ms after their time.
void wait_until_near(int64_t ns) {
    static HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    LARGE_INTEGER d;
    d.QuadPart = -std::max<int64_t>(1, ns / 100);   // (relative, 100 ns units)
    if (timer && SetWaitableTimerEx(timer, &d, 0, nullptr, nullptr, nullptr, 0)) {
        WaitForSingleObject(timer, INFINITE);
        return;
    }
    std::this_thread::sleep_for(std::chrono::nanoseconds(ns));
}

/// Present ahead (display_main): a set of two (one made frame, paced) has its copies submitted together, which holds two
/// swapchain images acquired at once, so only where the swapchain has two to spare (an acquire past them has to time out,
/// the Vulkan spec). Larger sets present one at a time, as before
static bool present_ahead_wanted(bool env_on, bool pace, int shown, uint32_t spare) {
    // (each frame of the set holds a swapchain image from its copy to its present: as many spare images as frames. 2x was
    // the only one at first; at 3x and 4x the made frames' copies queued behind the game's next frame the same way, so their
    // presents reached the screen unevenly. vk_main.cpp asks for the images 3x and 4x need)
    return env_on && pace && shown >= 2 && spare >= (uint32_t)shown;
}

void display_main() {
    SetThreadDescription(GetCurrentThread(), L"mkw_vk display");
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
#ifdef __PROSPERO__
    // (2026-11-29, PR1, after AMD's frame generation: its pacing thread runs at a high priority) On the console the call above
    // does nothing (win32_posix.c only lowers), so the pacing thread woke at the game's threads' priority and a busy frame's
    // workers could hold a present past its line. It sleeps nearly all the time; RX_VK_FG_DISPLAY_PRIO=<steps> (64; 0: off)
    // raises it by that many of the kernel's steps (a lower number is a higher priority, 256 the highest)
    {
        const int steps = getenv("RX_VK_FG_DISPLAY_PRIO") ? std::max(0, atoi(getenv("RX_VK_FG_DISPLAY_PRIO"))) : 64;
        int was = 0;
        if (steps && scePthreadGetprio && scePthreadSetprio && scePthreadGetprio(pthread_self(), &was) == 0) {
            const int to = std::max(256, was - steps);
            const int r = scePthreadSetprio(pthread_self(), to);
            int now = 0;
            scePthreadGetprio(pthread_self(), &now);
            logf("vk: frame interpolation's pacing thread at priority %d (was %d; %s) (PR1, RX_VK_FG_DISPLAY_PRIO)", now, was,
                 r == 0 ? "raised" : "not raised");
        }
    }
#endif
    int64_t interval = 16666667, last_at = 0;
    struct { int on_time, late, skipped; int64_t since; int64_t hold_sum, hold_max; int hold_n; int64_t gpu_sum; int gpu_n; } stat{};
    int64_t next_show = 0, shown_at = 0;
    // (2026-11-28, LL1) RX_VK_FG_LOWLAT=1: the even line is pulled toward the moment each set's GPU work is done, so the made
    // frame is shown as soon as it can be and the game's frame its step later. The line otherwise kept whatever phase it
    // started at, and the hand-overs' spread (a frame later than the line restarts it from then; the earlier ones after that
    // wait for it) held the game's frames ~8 ms longer than they had to wait (25 ms from the hand-over at 30 fps, where its
    // step, 16.7, and the GPU's few are the least). Done is seen on the GPU's timeline (the set's recording, polled while the
    // thread waits anyway); its time after the hand-over is smoothed (lead), and each set the line moves RX_VK_FG_LOWLAT_GAIN
    // (default 0.25) of the way to the hand-over + lead + 1 ms: a few sets of slightly shorter steps, then even again
    // (2026-12-03, LL1 on by default: the user, on the FSR 3.1 FI builds since 12-02, serviceable and worth shipping. It moves only
    // when presents go out (the made frame is the midpoint whatever it does); 74/81/86/90/104.log, with it off: the made frame went
    // out ~24-28 ms after the hand-over while its set's GPU work was done at ~20-22. RX_VK_FG_LOWLAT=0: off)
    static const bool lowlat = !getenv("RX_VK_FG_LOWLAT") || atoi(getenv("RX_VK_FG_LOWLAT")) != 0;
    static const double ll_gain = std::clamp(getenv("RX_VK_FG_LOWLAT_GAIN") ? atof(getenv("RX_VK_FG_LOWLAT_GAIN")) : 0.25, 0.0, 1.0);
    int64_t lead = 0;
    int hist[6] = {};
    struct { VkFence fence = VK_NULL_HANDLE; int64_t at = 0, last_at = 0; uint32_t kind = 0; int hist[2][6] = {}; int64_t sum[2] = {}; int n[2] = {}; } pq;   // (PQ0)
    for (;;) {
        Job j;
        size_t waiting = 0;
        {
            std::unique_lock lk(fg.mu);
            fg.cv.wait(lk, [] { return !fg.jobs.empty(); });
            j = fg.jobs.front();
            fg.jobs.pop_front();
            waiting = fg.jobs.size();   // (CU1)
        }
        if (last_at) {
            const int64_t d = j.at - last_at;
            if (d > 0 && d < 100000000) interval = (interval * 7 + std::clamp<int64_t>(d, 4000000, 50000000)) / 8;
        }
        last_at = j.at;
        {   // (2026-12-01, PC1: 47.log, leaving the L1 menu: the game's frames had come 16.7 ms apart under the menu's 60 (MU1), and back at
            // the cap's 30 the smoothed spacing took ~15 frames to climb to 33: each set's made frame went out 8 ms after the game's
            // frame before it and the line restarted at every late frame, a half second of uneven 30-ish steps. When the cap drops
            // (60 -> 30), the spacing is the new cap's period at once and the line starts again)
            static int cap_was = 0;
            static const int qmode = (getenv("RX_VK_FG_QUICK_MENU") && *getenv("RX_VK_FG_QUICK_MENU")) ? atoi(getenv("RX_VK_FG_QUICK_MENU")) : 2;
            const int cap_now = hos_vi_fps_now();
            if (cap_now != cap_was) {
                if (cap_was > 0 && cap_now > 0 && cap_now < cap_was) {
                    interval = 1000000000LL / cap_now;
                    if (qmode == 2) {
                        if (next_show && next_show < now_ns()) next_show = 0;
                    } else {
                        next_show = 0;
                    }
                }
                cap_was = cap_now;
            }
        }
        if (!stat.since) stat.since = j.at;
        if (j.at - stat.since > 5000000000LL) {
            logf("vk: frame interpolation: %d frames shown on time, %d late (over 2 ms); shown apart: <7 ms %d, 7-9 %d, 9-12 %d, "
                 "12-17 %d, 17-25 %d, over 25 %d; the game's frame shown %.1f ms after it was handed over on average, %.1f at "
                 "most (FD1); its set's GPU work done %.1f ms after on average%s; %d sets cut short to catch up (CU1)", stat.on_time,
                 stat.late, hist[0], hist[1], hist[2], hist[3], hist[4], hist[5], stat.hold_n ? stat.hold_sum / 1e6 / stat.hold_n : 0.0,
                 stat.hold_max / 1e6, stat.gpu_n ? stat.gpu_sum / 1e6 / stat.gpu_n : 0.0, lowlat ? " (LL1: the line pulled to it)" : "",
                 stat.skipped);
            for (int k = 0; k < 2; k++)
                if (pq.n[k])
                    logf("vk: frame interpolation: the %s frames' copies to the screen done on the GPU after their submit: <2 ms %d, 2-4 %d, "
                         "4-8 %d, 8-12 %d, 12-17 %d, over 17 %d; %.1f ms on average (PQ0: queued behind the replay's work)",
                         k ? "made" : "game's", pq.hist[k][0], pq.hist[k][1], pq.hist[k][2], pq.hist[k][3], pq.hist[k][4], pq.hist[k][5],
                         pq.sum[k] / 1e6 / pq.n[k]);
            memset(pq.hist, 0, sizeof pq.hist), memset(pq.sum, 0, sizeof pq.sum), memset(pq.n, 0, sizeof pq.n);
            memset(hist, 0, sizeof hist);
            stat = {0, 0, 0, j.at};
        }
        // (longshot) The pacer. The game hands over frames 12 to 28 ms apart around a mean of 19, and shown as they came that
        // was the stutter, whatever the frame rate. Every frame now has its place on an even line, the recent frame time
        // apart, a frame early waiting for it: never more than one game frame behind what the game handed over, and a line
        // that has fallen behind what came starts again from now. RX_VK_PACE=0: as they come.
        const bool pace = opts.pace != 0;
        const bool timed = j.set->shown >= 0;   // (Auto: each frame at its own refresh's time)
        const int shown = timed ? j.set->shown : j.set->made + 1;
        int64_t step = interval / std::max(shown, 1);
        // (2026-11-30, RS1) The refresh's step. The swapchain is FIFO on the console, so a present reaches the screen at the
        // refresh after it. The line's step was the game's smoothed frame time over the set's frames: the game at 33.3 gave
        // 16.7 (lsfg10.log, sync: 90 % of presents 12-17 ms apart), but with the render thread the game's frames come 33.3
        // with a 50 now and then (declogs 12/13.log: ~34.5 on average), the step 17-18 ms, and each present a little later on
        // the refresh grid than the one before until one refresh got none (a repeat): 30-40 % of presents 17-25 ms apart
        // while the game's own frames were 30-40 ms apart. RX_VK_FG_SNAP=1: a step within a fifth of the refresh period
        // (60 Hz when not known) is the period itself; a late game frame still waits as before (its own hitch, no drift)
        static const bool rs_on = getenv("RX_VK_FG_SNAP") && atoi(getenv("RX_VK_FG_SNAP")) != 0;
        if (rs_on && pace && !timed) {
            const int mhz = display_refresh_mhz();
            const int64_t period = mhz > 0 ? 1000000000000LL / mhz : 16666667;
            if (step > period * 4 / 5 && step < period * 6 / 5) step = period;
            static bool said;
            if (!said) said = true, logf("vk: frame interpolation: the line's step the refresh period, %.2f ms, when within a fifth of it (RS1, RX_VK_FG_SNAP)", period / 1e6);
        }
        // (2026-11-28, CU1) Catching up. A set taken already a game frame late with another waiting behind it is a backlog:
        // with every present waiting for the screen's refresh, sets went out exactly as fast as they came, and a queue built
        // while the title's movie ran the game at 240 never went down again (lsfg6.log: every frame of the title 115 ms
        // late, at an even 60). Such a set shows its game frame alone; with two or more waiting it is let go whole. The line
        // starts again from the next one shown
        const int64_t behind = now_ns() - j.at;
        // (2026-11-28, PT1) Pass-through. The title, its movie and some loading screens run the game at 60 itself: a made frame
        // between two of them has no refresh of its own, and the sets queued behind the screen (lsfg10.log: every one of
        // them cut short, the game's frame shown 48 ms after its hand-over). Once the game's frames come under 20 ms apart
        // (out again over 24) each set shows its game frame alone at once, and one with a newer set waiting is let go: a
        // frame's wait at most. RX_VK_FG_PASSTHROUGH=0: off
        static const bool pt_on = !getenv("RX_VK_FG_PASSTHROUGH") || atoi(getenv("RX_VK_FG_PASSTHROUGH")) != 0;
        static bool through = false;
        if (pt_on && !timed) {
            const bool was = through;
            through = through ? interval < 24000000 : interval < 20000000;
            // (2026-11-30, MU2: 33.log, HOS_MENU_60: the menu's frames came at 60, but PT1 took a few of them (19-20 ms on
            // average, its line at 20) to pass them through, and made frames between 60 fps frames meanwhile: the menu's
            // buttons scrambled while moving fast (sesh2 dump 3). The cap at 60 with the game's menu up is a pass-through at once)
            static const int pt_qmode = (getenv("RX_VK_FG_QUICK_MENU") && *getenv("RX_VK_FG_QUICK_MENU")) ? atoi(getenv("RX_VK_FG_QUICK_MENU")) : 2;
            if (hos_vi_fps_now() == 60 && (pt_qmode == 1 ? hos_oot_pause_pages() : hos_oot_menu_pages())) through = true;
            // (2026-12-01, MU4: 46.log, leaving the L1 menu the game showed its 30 alone for a moment: the cap was back at 30 but the
            // frames' smoothed spacing took a few frames to climb past PT1's 24 ms. At a cap of 30 the game's frames cannot come at
            // 60: made frames again at once)
            else if (hos_vi_fps_now() == 30 && through) through = false;
            if (through != was) logf("vk: frame interpolation: the game's frames %.1f ms apart: %s (PT1)", interval / 1e6,
                                     through ? "shown as they come, none made between" : "made frames again");
        }
        if (through && waiting >= 1) {
            next_show = 0;
            std::lock_guard lk(fg.mu);
            j.set->busy = false;
            fg.cv.notify_all();
            continue;
        }
        const bool catch_up = through || (waiting >= 1 && behind > interval);
        if (catch_up && waiting >= 2) {
            stat.skipped++;
            next_show = 0;
            std::lock_guard lk(fg.mu);
            j.set->busy = false;
            fg.cv.notify_all();
            continue;
        }
        if (catch_up) stat.skipped += !through, next_show = 0;
        if (j.fg_value) {   // (AC1: the set's tail on the compute queue done before its copies are submitted: the graphics queue waits for
                            // nothing of the compute one. In play it is done ~5 ms after the head, as it was on the graphics queue)
            static int late;
            bool ready = fg_async_wait(j.fg_value, 200);
            if (!ready) {
                if (late++ < 8) logf("vk: frame generation on the compute queue: a set's tail not done in 200 ms (AC1)");
                // (2026-12-07, AC1_DEADLOCK_FIX) Heavy area loads (e.g. Graveyard ASTC bursts) can delay the graphics head
                // and compute tail past 200 ms. Keep waiting on the host instead of passing an unsignaled fgac_tl wait to
                // dev.queue, which deadlocked ABBA with pend.cbs / rec_timeline in 219.log and 234.log.
                ready = fg_async_wait(j.fg_value, 1300);
            }
            present_fg_value = ready ? j.fg_value : 0;
        }
        if (timed) menu_note_frame(true, 0);   // (the overlay's game rate: Auto counts each game frame, given a refresh or not)
        // (longshot) Present ahead (#1702; RX_VK_PRESENT_AHEAD=0: off). Each frame's copy into the window was submitted at its
        // time, behind the game's next frame on the same queue, and shown only once that frame's rendering was done: at 2x the
        // game's own frames reached the screen ~3 ms after the made ones, 5.7 and 11 ms apart instead of 8.3 (PresentMon, RTX
        // 5080, 60 fps), and a VRR display's refresh changed every frame (flicker on OLED). Now a set's copies go to the GPU
        // together, the first one's end is waited for, and only the presents keep their times on the line.
        static const bool ahead_env = !getenv("RX_VK_PRESENT_AHEAD") || atoi(getenv("RX_VK_PRESENT_AHEAD")) != 0;
        const bool ahead = !catch_up && present_ahead_wanted(ahead_env, pace, shown, dev.swap_spare.load(std::memory_order_relaxed));
        PendingPresent pending[kMaxMult];
        if (ahead) {
            static bool said;
            if (!said) said = true, logf("vk: present ahead: a set's copies submitted at once, its presents on time (RX_VK_PRESENT_AHEAD=0: off)");
            for (int k = 0; k < shown; k++) {
                present_kind.store(timed ? (j.set->game[k] ? 0 : 1) : k < j.set->made ? 1 : 0);
                reflex_present_frame = (timed ? j.set->game[k] : k == j.set->made) ? j.set->reflex_id : 0;
                antilag_present_frame = (timed ? j.set->game[k] : k == j.set->made) ? j.set->antilag_id : 0;
                present_defer_into = &pending[k];
                present_image(j.set->frame[k].image, fg.w, fg.h, nullptr, j.set->frame[k].view);
                present_defer_into = nullptr;
            }
            if (pending[0].used) vkWaitForFences(dev.device, 1, &pending[0].done, VK_TRUE, 100000000ull);   // (100 ms at most)
        }
        // (LL1, and the GPU's done time for the log either way: polled while the thread waits)
        int64_t done_at = 0;
        const auto poll_done = [&] {
            if (!done_at && j.value && (j.fg_value ? fg_async_wait(j.fg_value, 0) : vk_timeline_completed() >= j.value)) {
                done_at = now_ns();
                stat.gpu_sum += done_at - j.at, stat.gpu_n++;
                lead = lead ? (lead * 7 + (done_at - j.at)) / 8 : done_at - j.at;
            }
        };
        poll_done();
        // (2026-11-30, PQ0) how long the last present copy took on the GPU from its submit (queued behind the replay's work on the
        // one graphics queue): polled while this thread waits anyway, a fence status read every millisecond at most
        const auto poll_copy = [&] {
            if (!pq.fence) {
                VkFence f;
                int64_t at;
                uint32_t kind;
                present_last_copy(&f, &at, &kind);
                if (f && at > pq.last_at) pq.fence = f, pq.at = at, pq.kind = kind, pq.last_at = at;
            }
            if (pq.fence && now_ns() - pq.at > 40000000) {   // (its frame slot's fence may be reset by then: counted as over 17)
                pq.hist[pq.kind ? 1 : 0][5]++, pq.sum[pq.kind ? 1 : 0] += 40000000, pq.n[pq.kind ? 1 : 0]++;
                pq.fence = VK_NULL_HANDLE;
            }
            if (pq.fence && vkWaitForFences(dev.device, 1, &pq.fence, VK_TRUE, 0) == VK_SUCCESS) {
                const int64_t d = now_ns() - pq.at;
                const int b = d < 2000000 ? 0 : d < 4000000 ? 1 : d < 8000000 ? 2 : d < 12000000 ? 3 : d < 17000000 ? 4 : 5;
                pq.hist[pq.kind ? 1 : 0][b]++, pq.sum[pq.kind ? 1 : 0] += d, pq.n[pq.kind ? 1 : 0]++;
                pq.fence = VK_NULL_HANDLE;
            }
        };
        poll_copy();
        if (lowlat && !timed && pace && lead && next_show) {
            const int64_t target = j.at + lead + 1000000;
            if (next_show > target) next_show -= (int64_t)((double)(next_show - target) * ll_gain);
        }
        present_ready_value = j.value;   // (PQ1: the set's frames are done on the GPU at its recording's value)
        for (int k = 0; k < shown; k++) {
            if (catch_up && !(timed ? j.set->game[k] : k == j.set->made)) continue;   // (CU1: the game's frame alone)
            int64_t due = timed ? j.set->due[k] : pace ? next_show : 0;
            const int64_t now = now_ns();
            if (due < now) due = now;
            if (!timed && due > j.at + interval + step) due = j.at + interval + step;
            if (timed && due > now + 100000000) due = now;   // (a game frame time gone wrong: not held back)
            if (lowlat) {   // (LL1: in steps, the GPU's progress looked at between them)
                for (poll_done(), poll_copy(); due - now_ns() > 1500000; poll_done(), poll_copy()) wait_until_near(1000000);
            } else {
                for (poll_copy(); due - now_ns() > 2000000; poll_copy()) wait_until_near(1000000);   // (PQ0: in steps too)
                if (due - now_ns() > 1000000) wait_until_near(due - now_ns() - 1000000);
            }
            while (now_ns() < due) SwitchToThread();
            poll_done();
            const int64_t t = now_ns();
            if (ahead) {
                if (!present_commit(pending[k])) {   // (not shown: the line goes on, and the overlay and the counts leave it out)
                    next_show = t + step;
                    continue;
                }
            } else {
                present_kind.store(timed ? (j.set->game[k] ? 0 : 1) : k < j.set->made ? 1 : 0);
                // (NVIDIA Reflex: the set's game frame is presented as the game frame it was made at, made frames as none)
                reflex_present_frame = (timed ? j.set->game[k] : k == j.set->made) ? j.set->reflex_id : 0;
                antilag_present_frame = (timed ? j.set->game[k] : k == j.set->made) ? j.set->antilag_id : 0;
                present_image(j.set->frame[k].image, fg.w, fg.h, nullptr, j.set->frame[k].view);
            }
            menu_note_frame(!timed && k == j.set->made);
            if (timed ? j.set->game[k] : k == j.set->made) {   // (FD1: how long the game's own frame waited to be shown)
                const int64_t held = t - j.at;
                stat.hold_sum += held, stat.hold_max = std::max(stat.hold_max, held), stat.hold_n++;
            }
            if (shown_at) {
                const int64_t d = t - shown_at;
                hist[d < 7000000 ? 0 : d < 9000000 ? 1 : d < 12000000 ? 2 : d < 17000000 ? 3 : d < 25000000 ? 4 : 5]++;
            }
            shown_at = t;
            next_show = t + step;
            (t - due > 2000000 ? stat.late : stat.on_time)++;
        }
        present_ready_value = 0;
        present_fg_value = 0;
        std::lock_guard lk(fg.mu);
        j.set->busy = false;
        fg.cv.notify_all();
    }
}

// (longshot) The last sets' makers (framegen_maker): each framegen_record notes its set's on the replay thread; the menu's
// thread reads the counts. A ring of kMakerSets, the counts of each maker in it
constexpr int kMakerSets = 64;
std::atomic<int> maker_count[4] = {kMakerSets, 0, 0, 0};
uint8_t maker_ring[kMakerSets] = {};
int maker_pos = 0;
std::atomic<int64_t> maker_at{0};

void note_maker(FgMaker m) {
    uint8_t& slot = maker_ring[maker_pos];
    maker_count[slot].fetch_sub(1, std::memory_order_relaxed);
    slot = (uint8_t)m;
    maker_count[slot].fetch_add(1, std::memory_order_relaxed);
    maker_pos = (maker_pos + 1) % kMakerSets;
    maker_at.store(now_ns(), std::memory_order_relaxed);
}

} // namespace

FgMaker framegen_maker() {
    // (none recorded for half a second: Frame generation off, or the window's presents without it)
    if (now_ns() - maker_at.load(std::memory_order_relaxed) > 500000000) return FgMaker::None;
    const int b = maker_count[(int)FgMaker::BuiltIn].load(std::memory_order_relaxed);
    const int d = maker_count[(int)FgMaker::Dlss].load(std::memory_order_relaxed);
    const int f = maker_count[(int)FgMaker::Fsr3].load(std::memory_order_relaxed);
    if (!b && !d && !f) return FgMaker::None;
    return d >= b && d >= f ? FgMaker::Dlss : f >= b ? FgMaker::Fsr3 : FgMaker::BuiltIn;
}

void framegen_hud_before(VkCommandBuffer cmd, Texture* picture, uint32_t level) { hud_before(cmd, picture, level); }   // (HUD1)

// The Insert menu's Frame generation is off at 0. While it was ignored, every present still copied the frame and
// reduced it to luma (framegen_record), then a second thread showed it. Open areas paid for that on a full GPU and
// gained no made frames. Auto (1) and 2x and up are the interpolation; RX_VK_FRAMEGEN=0 keeps it off entirely.
bool framegen_wanted(int menu_value, int allow) {
    return allow && menu_value >= 1;   // (1: Auto)
}

bool framegen_on() {
    static const int allow = !getenv("RX_VK_FRAMEGEN") || atoi(getenv("RX_VK_FRAMEGEN")) != 0;
    return framegen_wanted(opts.framegen, allow) && !dev.offscreen && !fg.failed;
}

// Ultrawide's menus (the Insert menu's Ultrawide menus): which of nx2/oot_wide.py's keep-list screens keep the whole picture, told
// to the game's side each present, and, while a menu shows, the sides of the middle 16:9 to show out of focus (1)
// or black (2), as fractions of the width. A menu's layout is set up once, when it is first opened: what tells one is
// that the frame draws no world (vk_draw.cpp world_drawn_at), as a pause, the map, a loading screen or a movie
// does not (3 presents' grace for a frame the world skips). The middle is centred: its right edge is 1 - x0. One 8-byte atomic: the
// frame generation's display thread reads it (framegen_scale) while the replay thread writes it (wide_sides_tick)
struct WideSides { float x0 = 0.0f; int side = 0; };
std::atomic<bool> wide_possible{false};   // (a margin and the setting on: vk_replay.cpp takes the scale pass's path for the sides)
WideSides wide_sides() {
    WideSides w;
    if (!host || !host->wide_menus) return w;
    // (KEEP_VTABLES 1 and 3: the pause / system menus and the loading fade, whose layout host/hos_wide_ui.c then places as the
    // HUD's. 0, the item wheel's background, and 2, the event fade, keep covering the whole picture)
    constexpr uint32_t kMenus = 0xa;
    const float margin = host->wide_menus(opts.wide_menus ? 0xfu & ~kMenus : 0xfu);
    extern std::atomic<int64_t> world_drawn_at;
    extern int64_t presents_now;
    extern std::atomic<int64_t> wheel_drawn_at;
    // (no world: a menu. But not the item wheel, whose background is the last frame of play over the whole picture, as on the
    // console: its sides are left as the game draws them)
    const bool no_world = presents_now - world_drawn_at.load(std::memory_order_relaxed) > 3 &&
                          presents_now - wheel_drawn_at.load(std::memory_order_relaxed) > 3;
    wide_possible.store(opts.wide_menus && margin > 0.0f, std::memory_order_relaxed);
    if (opts.wide_menus && margin > 0.0f && no_world) w.x0 = margin, w.side = opts.wide_menus;
    static int told = 0;
    if (w.side != told) {   // (each change logged: a report of blurred sides in play says when they came and went)
        logf("vk: ultrawide menu sides %s at present %lld (the world last drawn at present %lld)", w.side ? "on" : "off",
             (long long)presents_now, (long long)world_drawn_at.load(std::memory_order_relaxed));
        told = w.side;
    }
    return w;
}
std::atomic<WideSides> wide_now;   // (wide_sides_tick's, each present)
bool wide_sides_possible() { return wide_possible.load(std::memory_order_relaxed); }

thread_local bool framegen_scale_force = false;   // (PQ1c: vk_framegen.h)
VkImage framegen_scale(VkCommandBuffer cmd, VkImageView src, VkImage image, uint32_t sw, uint32_t sh, const int crop[4], uint32_t dw, uint32_t dh,
                       bool pq) {
    const WideSides wide = wide_now.load(std::memory_order_relaxed);   // (wide_sides_tick, each present)
    if (!src || !image || !sw || !sh || !dw || !dh) return VK_NULL_HANDLE;
    const PresentSourceRect source = present_source_rect(sw, sh, crop);
    if (!source.w || !source.h) return VK_NULL_HANDLE;
    // (a picture larger than the window takes the pass even with the filter Off: the blit's linear filter reads 2 x 2 of the
    // picture whatever the shrink, and fine detail shimmered)
    const bool shrink = source.w > dw || source.h > dh;
    // (2026-11-23: the window's Sharpness leaves the picture alone while the upscaler sharpens the 3D before the HUD, up_sharpen)
    const int sharpness = upscaler_sharpened_recently() ? 0 : opts.sharpness;
    const bool scaling = framegen_scale_force || opts.upscale || sharpness || wide.side || shrink;   // (PQ1c: forced)
    const bool tube = crt_policy::enabled(opts.crt_filter, pq);
    if (!scaling && !tube) return VK_NULL_HANDLE;
    if (scaling && !init_scale()) return VK_NULL_HANDLE;
    // (pq: the game's own HDR10 picture (Native HDR), PQ codes in RGB10A2. Scaled into RGB10A2 images by fg_scale_pq: through
    // the RGBA8 ones its codes lost two bits, banding in the dark. Without that pass it is shown unscaled. The images made for
    // the other format are made again)
    if (pq && !scale.pq_tried) {
        scale.pq_tried = true;
        const VkDescriptorType S = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, I = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        if (!make_pipe(scale.pipe_pq, BUILTIN_SPV_ARGS(FG_SCALE_PQ_COMP_SPV), {S, I, S}, 20))
            logf("vk: the 10-bit window scaling pass could not be made: Native HDR's picture is shown unscaled");
    }
    if (pq && !scale.pipe_pq.pipe) return VK_NULL_HANDLE;
    if (scale.pq != pq) {
        scale.pq = pq;
        scale.cropped_w = scale.cropped_h = scale.scaled_w = scale.scaled_h = scale.small_w = scale.small_h = 0;
    }
    const VkFormat format = pq ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : VK_FORMAT_R8G8B8A8_UNORM;
    const Pipe& pipe = pq ? scale.pipe_pq : scale.pipe;
    // (the game draws into part of its window textures, 2048 x 1152 of 2560 x 1440 here: the filter was given the whole texture, and the
    // picture came out in the top left corner of the window with black around it. The crop first, then the filter)
    if (source.x || source.y || source.w != sw || source.h != sh) {
        const uint32_t cw = source.w, ch = source.h;
        if (scale.cropped_w != cw || scale.cropped_h != ch) {
            {
                std::lock_guard qk(dev.present_mu);
                device_wait_idle_locked();
            }
            drop_img(scale.cropped);
            scale.cropped_w = scale.cropped_h = 0;
            if (!make_img(scale.cropped, cw, ch, format, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
                drop_img(scale.cropped);
                return VK_NULL_HANDLE;
            }
            scale.cropped_w = cw, scale.cropped_h = ch;
            to_general(cmd, scale.cropped.image);
        }
        if (pq) {   // (the bits as they are: a blit converts from the image's own format, which is not always the picture's
                    // (vk_texture.cpp format_class shares images by class); a copy keeps the game's 10-bit codes either way)
            VkImageCopy c{};
            c.srcSubresource = c.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            c.srcOffset = {(int)source.x, (int)source.y, 0};
            c.extent = {cw, ch, 1};
            vkCmdCopyImage(cmd, image, VK_IMAGE_LAYOUT_GENERAL, scale.cropped.image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
        } else {
            VkImageBlit b{};
            b.srcSubresource = b.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            b.srcOffsets[0] = {(int)source.x, (int)source.y, 0};
            b.srcOffsets[1] = {(int)(source.x + cw), (int)(source.y + ch), 1};
            b.dstOffsets[1] = {(int)cw, (int)ch, 1};
            vkCmdBlitImage(cmd, image, VK_IMAGE_LAYOUT_GENERAL, scale.cropped.image, VK_IMAGE_LAYOUT_GENERAL, 1, &b, VK_FILTER_NEAREST);
        }
        full_barrier(cmd);
        src = scale.cropped.view;
    }
    // With no window effect, the CRT itself maps the finished game image to the output pixel grid.
    // Avoid an otherwise redundant full-size scale image and dispatch.
    if (!scaling) return record_crt(cmd, src, source.w, source.h, dw, dh, scale.output_view);
    if (scale.scaled_w != dw || scale.scaled_h != dh) {
        {
            std::lock_guard qk(dev.present_mu);   // (the queue is idle only while nothing else submits to it)
            device_wait_idle_locked();
        }
        drop_img(scale.scaled);
        scale.scaled_w = scale.scaled_h = 0;
        // (sampled too: with HDR on, framegen_hdr reads the scaled picture through a sampler. Without the usage that read is
        // undefined, and an upscaler or a Sharpness above 0 (every preset) gave a black, grey or purple HDR picture where 0 did not)
        if (!make_img(scale.scaled, dw, dh, format,
                      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT)) {
            drop_img(scale.scaled);
            return VK_NULL_HANDLE;
        }
        scale.scaled_w = dw, scale.scaled_h = dh;
        to_general(cmd, scale.scaled.image);
    }
    struct { int mode; float sharp; float x0, x1; int side; } pc{opts.upscale, sharpness / 100.0f, wide.x0, 1.0f - wide.x0, wide.side};
    if (wide.side == 1) {   // (the blurred sides: first the picture at 1/8, each pixel the mean of its 8 x 8, which they blur)
        // (from #1448's checked source rectangle, as the crop above: the picture src now holds)
        const uint32_t smw = std::max(1u, source.w / 8), smh = std::max(1u, source.h / 8);
        if (scale.small_w != smw || scale.small_h != smh) {
            {
                std::lock_guard qk(dev.present_mu);
                device_wait_idle_locked();
            }
            drop_img(scale.small);
            scale.small_w = scale.small_h = 0;
            if (!make_img(scale.small, smw, smh, format, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT)) {
                drop_img(scale.small);
                return VK_NULL_HANDLE;
            }
            scale.small_w = smw, scale.small_h = smh;
            to_general(cmd, scale.small.image);
        }
        pc.side = 3;   // (fg_scale.comp: make the small copy)
        pass(cmd, pipe, {{src, scale.linear}, {scale.small.view, VK_NULL_HANDLE}, {src, scale.linear}}, smw, smh, &pc, sizeof pc);
        full_barrier(cmd);
        pc.side = 1;
    }
    pass(cmd, pipe, {{src, scale.linear}, {scale.scaled.view, VK_NULL_HANDLE}, {wide.side == 1 ? scale.small.view : src, scale.linear}},
         dw, dh, &pc, sizeof pc);
    static const bool report = env_on("RX_VK_UPSCALE_LOG");
    static bool reported = false;
    if (report && !reported) {
        reported = true;
        logf("vk: upscale dispatched: mode %d, sharpness %d%% (of RCAS's strongest, neighbours one source pixel apart), source %ux%u, "
             "crop request %d,%d %dx%d, destination %ux%u",
             opts.upscale, sharpness, sw, sh, crop ? crop[0] : 0, crop ? crop[1] : 0,
             crop ? crop[2] : (int)sw, crop ? crop[3] : (int)sh, dw, dh);
    }
    if (tube)
        if (const VkImage filtered = record_crt(cmd, scale.scaled.view, dw, dh, dw, dh, scale.output_view)) return filtered;
    scale.output_view = scale.scaled.view;
    return scale.scaled.image;
}

VkImageView framegen_scaled_view() { return scale.output_view; }

/// (longshot) The Insert menu's HDR: src's crop to a dw x dh HDR10 image (PQ, Rec. 2020, 10 bits), to be copied into an HDR10
/// swapchain's image as the SDR picture is (shaders/hdr_encode.comp); null when it cannot be made (then the SDR picture;
/// Native's scaled picture, else black).
/// src is the SDR picture, expanded, or with pq the game's own HDR10 picture (Native); either graded by the HDR contrast row
VkImage framegen_hdr(VkCommandBuffer cmd, VkImageView src, uint32_t sw, uint32_t sh, const int crop[4], uint32_t dw, uint32_t dh,
                     bool pq) {
    if (!src || !sw || !sh || !dw || !dh) return VK_NULL_HANDLE;
    const PresentSourceRect source = present_source_rect(sw, sh, crop);
    if (!source.w || !source.h) return VK_NULL_HANDLE;
    if (!hdr.init) {
        hdr.init = hdr.failed = true;
        const VkDescriptorType S = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, I = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        if (dev.push_descriptor && vkCmdPushDescriptorSetKHR && init_scale() &&
            make_pipe(hdr.pipe, BUILTIN_SPV_ARGS(HDR_ENCODE_COMP_SPV), {S, I}, 48))
            hdr.failed = false;
        else
            logf("vk: HDR: the HDR pass could not be made: SDR");
    }
    if (hdr.failed) return VK_NULL_HANDLE;
    if (hdr.w != dw || hdr.h != dh) {
        {
            std::lock_guard qk(dev.present_mu);
            device_wait_idle_locked();
        }
        drop_img(hdr.out);
        hdr.w = hdr.h = 0;
        if (!make_img(hdr.out, dw, dh, VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) {
            drop_img(hdr.out);
            static bool told;
            if (!told) told = true, logf("vk: HDR: no 10-bit storage image on this GPU: SDR");
            return VK_NULL_HANDLE;
        }
        hdr.w = dw, hdr.h = dh;
        to_general(cmd, hdr.out.image);
    }
    const float x0 = source.x / (float)sw, y0 = source.y / (float)sh;
    const float x1 = (source.x + source.w) / (float)sw, y1 = (source.y + source.h) / (float)sh;
    // (hdr_encode.comp's push constants: the crop, paper white, peak, knee, mode, contrast, exposure (1: none), two pads)
    const struct { float uv[4]; float white, peak, knee, mode, contrast, exposure, pad0, pad1; } pc{
        {x0, y0, x1, y1}, (float)std::clamp(opts.hdr_white, 80, 500), (float)std::clamp(opts.hdr_peak, 400, 10000), 0.6f,
        pq ? 1.0f : 0.0f, std::clamp(opts.hdr_contrast, 50, 200) / 100.0f, 1.0f, 0.0f, 0.0f};
    pass(cmd, hdr.pipe, {{src, scale.linear}, {hdr.out.view, VK_NULL_HANDLE}}, dw, dh, &pc, sizeof pc);
    return hdr.out.image;
}

VkImage framegen_made_image(uint32_t* w, uint32_t* h) {
    if (!fg.recorded || !fg.recorded->made) return VK_NULL_HANDLE;
    *w = fg.w, *h = fg.h;
    return fg.recorded->frame[0].image;
}

/// (longshot) The made frame of a 2x set by AMD FSR 3.1's frame interpolation (vk_fsr3fi.h), from this frame's HUD-less colour
/// (hud.scenes[cur] when HUD1 is active, else fg.frames[cur]) and the scene's depth and motion (vk_fsr3_inputs.h, including
/// dlss_actor's skinned motion vectors via take_motion): 1 when it populated set.frame[0] (either AMD FSR 3.1's interpolated
/// frame with HB2/HC1/FL1 HUD+fade compositing, or a clean repeat on a camera cut / menu / reset frame), 0 when it did not
/// (no 3D inputs this present or deferred for memory room), which leaves the set to the interpolation below.
/// (2026-12-02, FSR3_HUD1 + FSR3_MEM1 + FSR3_CUT1)
int fsr3fi_frame(VkCommandBuffer cmd, OutSet& set, int prev, int cur, bool scene, uint32_t uw, uint32_t uh, uint64_t sequence,
                 bool native_pq) {
    // (every 600 presents asked: how many FSR made, how many HUD-less, how many clean cuts/resets/menus, and how many without inputs)
    static uint64_t asked = 0, made = 0, made_hudless = 0, clean_holds = 0, no_inputs = 0;
    // (2026-12-07, FG_HOLD_LOG) Exact per-reason hold/reset breakdown (RX_VK_FG_HOLD_LOG=1; off by default).
    static const bool hold_log = getenv("RX_VK_FG_HOLD_LOG") && atoi(getenv("RX_VK_FG_HOLD_LOG")) != 0;
    struct HoldStats {
        uint64_t menu_pause = 0, menu_quick = 0, cut_pyr = 0, cut_fov = 0, cut_rot = 0, cut_pos = 0, cut_sing = 0;
        uint64_t gap = 0, resize = 0, reproj = 0, temporal = 0, hudless_chg = 0, prev_bad = 0, fsr_seq = 0;
        uint64_t no_cam = 0, no_upscale = 0, no_other = 0;
        uint64_t last_scd = 0;
        int64_t last_hold_ns = 0;
        uint32_t logged = 0;
    };
    static HoldStats hs{};
    const auto note_hold = [&](const char* why, double val) {
        if (!hold_log) return;
        const int64_t t = now_ns();
        const double dt_ms = hs.last_hold_ns ? (double)(t - hs.last_hold_ns) / 1e6 : 0.0;
        hs.last_hold_ns = t;
        if (hs.logged < 64) {
            hs.logged++;
            logf("vk: fg hold-log: seq %llu reason=%s val=%.3f dt=%.1f ms", (unsigned long long)sequence, why, val, dt_ms);
        }
    };
    if (++asked % 600 == 0) {
        logf("vk: fsr3fi: %llu of the last 600 made frames by FSR 3.1 (%llu HUD-less+HB2/FL1), %llu clean cut/menu/reset holds, "
             "%llu without 3D inputs (FSR3_HUD1)",
             (unsigned long long)made, (unsigned long long)made_hudless, (unsigned long long)clean_holds,
             (unsigned long long)no_inputs);
        if (hold_log) {
            const uint64_t scd_now = fsr3fi::scd_forced_repeats();
            const uint64_t scd_d = scd_now - hs.last_scd;
            hs.last_scd = scd_now;
            logf("vk: fg hold-log (600p): pause=%llu quick=%llu pyr_cut=%llu cam_fov=%llu cam_rot=%llu cam_pos=%llu cam_sing=%llu "
                 "gap=%llu resize=%llu reproj=%llu temp=%llu hudless=%llu prev=%llu seq=%llu no_cam=%llu no_up=%llu no_oth=%llu gpu_scd=%llu",
                 (unsigned long long)hs.menu_pause, (unsigned long long)hs.menu_quick, (unsigned long long)hs.cut_pyr,
                 (unsigned long long)hs.cut_fov, (unsigned long long)hs.cut_rot, (unsigned long long)hs.cut_pos,
                 (unsigned long long)hs.cut_sing, (unsigned long long)hs.gap, (unsigned long long)hs.resize,
                 (unsigned long long)hs.reproj, (unsigned long long)hs.temporal, (unsigned long long)hs.hudless_chg,
                 (unsigned long long)hs.prev_bad, (unsigned long long)hs.fsr_seq, (unsigned long long)hs.no_cam,
                 (unsigned long long)hs.no_upscale, (unsigned long long)hs.no_other, (unsigned long long)scd_d);
            hs.menu_pause = hs.menu_quick = hs.cut_pyr = hs.cut_fov = hs.cut_rot = hs.cut_pos = hs.cut_sing = 0;
            hs.gap = hs.resize = hs.reproj = hs.temporal = hs.hudless_chg = hs.prev_bad = hs.fsr_seq = 0;
            hs.no_cam = hs.no_upscale = hs.no_other = 0;
        }
        made = made_hudless = clean_holds = no_inputs = 0;
    }

    const VkImageCopy full_copy{{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0},
                                {uw, uh, 1}};
    // (FSR3_CUT1: track gameplay camera turns for hard-cut detection and guard pause/panel menu transitions, matching CUT1/MN2/MN4)
    static const bool cut_on = !getenv("RX_VK_FG_CUT") || atoi(getenv("RX_VK_FG_CUT")) != 0;
    static const int close_ms = std::clamp(getenv("RX_VK_FG_MENU_CLOSE_MS") ? atoi(getenv("RX_VK_FG_MENU_CLOSE_MS")) : 0, 0, 2000);
    // (2026-12-07, G8, RX_VK_FG_QUICK_MENU=1|2) Mode 1: keep L1/R1 quick menus at 30+FG (no hold, no reset).
    // Mode 2: hold quick menus cleanly without calling fsr3fi::reset() and with zero close tail.
    static const int qmode = (getenv("RX_VK_FG_QUICK_MENU") && *getenv("RX_VK_FG_QUICK_MENU")) ? atoi(getenv("RX_VK_FG_QUICK_MENU")) : 2;
    pyr_camera(pyr.cam);
    const bool pyr_cut = cut_on && (std::fabs(pyr.cam[0]) > 0.35f * (float)uw || std::fabs(pyr.cam[1]) > 0.35f * (float)uh);
    bool menu_hold = false;
    bool quick_only_hold = false;
    if (cut_on) {
        static int menu_was = 0, menu_dir = 0;
        static std::chrono::steady_clock::time_point menu_changed{};
        const int pause_now = hos_oot_pause_pages() ? 1 : 0;
        const int quick_now = hos_oot_quick_menu_open() ? 1 : 0;
        const int menu_now = qmode == 1 ? pause_now : (pause_now || quick_now ? 1 : 0);
        const auto tnow = std::chrono::steady_clock::now();
        if (menu_now != menu_was) menu_dir = menu_now ? 1 : -1, menu_was = menu_now, menu_changed = tnow;
        const auto hold = std::chrono::milliseconds(menu_dir > 0 ? 300 : close_ms);
        const bool menu_turning = menu_changed.time_since_epoch().count() && tnow - menu_changed < hold;
        if (qmode == 2 && !pause_now && quick_now) {
            menu_hold = true;
            quick_only_hold = true;
        } else {
            menu_hold = menu_now != 0 || menu_turning;
        }
    }
    if (menu_hold) {
        // (Pause/panel menu open or opening: never warp 2D menu UI with stale 3D depth/motion; reset FSR history for clean exit)
        if (!quick_only_hold) fsr3fi::reset();
        GprofSpan sp(cmd, "fg menu hold copy");
        vkCmdCopyImage(cmd, fg.frames[prev].image, VK_IMAGE_LAYOUT_GENERAL, set.frame[0].image, VK_IMAGE_LAYOUT_GENERAL, 1,
                       &full_copy);
        clean_holds++;
        if (hold_log) {
            if (hos_oot_pause_pages()) hs.menu_pause++, note_hold("menu_pause", 1.0);
            else hs.menu_quick++, note_hold("menu_quick", (double)qmode);
        }
        return 1;
    }

    fsr3_inputs::Frame f;
    if (!fsr3_inputs::take(f)) {
        no_inputs++;
        if (hold_log) {
            const char* r = fsr3_inputs::last_no_input_reason();
            if (!strcmp(r, "no_scene_cam")) hs.no_cam++;
            else if (!strcmp(r, "no_upscale_dispatch")) hs.no_upscale++;
            else hs.no_other++;
            note_hold(r, 0.0);
        }
        return 0;
    }

    // (2026-12-07, G12, RX_VK_FG_CUT_MATRIX_ONLY=1) Trust exact 3D camera-matrix cut detection when 3D inputs are present,
    // instead of the async guest yaw/pitch pyr_camera heuristic (which trips at ~15 deg vertical pitch).
    static const bool cut_matrix_only = !getenv("RX_VK_FG_CUT_MATRIX_ONLY") || atoi(getenv("RX_VK_FG_CUT_MATRIX_ONLY")) != 0;
    const bool cut = !cut_matrix_only && pyr_cut;

    // (FSR3_HUD1: feed HUD-less scene whenever HUD1 + layer + HB2 are active so AMD's optical flow, disocclusion, and inpainting
    // never smear hearts/minimap/text; reset on any HUD-less <-> HUD-included boundary so history never mixes the two)
    const bool use_hudless = scene && hud.layered && !hud.hb_failed && hud.scenes[cur].image && hud.scenes[cur].view;
    static bool last_hudless = false;
    const bool hudless_changed = (use_hudless != last_hudless);
    last_hudless = use_hudless;

    fsr3fi::Inputs in;
    in.color = use_hudless ? hud.scenes[cur].view : fg.frames[cur].view;
    in.color_image = use_hudless ? hud.scenes[cur].image : fg.frames[cur].image;
    in.color_format = VK_FORMAT_R8G8B8A8_UNORM;   // (ensure_size / hud_scene: RGBA8_UNORM in GENERAL)
    in.native_pq = native_pq;
    in.max_luminance = native_pq ? (float)std::clamp(opts.hdr_peak, 400, 10000) : 1.0f;
    in.width = uw, in.height = uh;
    in.depth = f.depth, in.motion = f.motion;
    in.render_width = f.width, in.render_height = f.height;
    in.jitter[0] = f.jitter[0], in.jitter[1] = f.jitter[1];
    in.camera = f.camera;
    in.frame_time_ms = f.frame_ms;
    in.reset = f.reset || cut || hudless_changed;
    in.faded_near_actor = f.faded_near_actor;
    in.sequence = sequence;
    in.allow_alloc = fv_room(128ull << 20);   // (FSR3_MEM1: require 128 MB above PS5 reserve + evict band before allocating ~87 MB)
    // (2026-12-02, FSR3_PERF3) Zero-copy I/O: feed our already-live previous-frame view directly (eliminating fi_previous_source
    // 8.3 MB VRAM + 8.3 MB/frame copy + 2 barriers) and render directly into set.frame[0].view (eliminating made[0] 8.3 MB VRAM
    // + 8.3 MB/frame copy + 1 barrier). RX_VK_FSR3_ZERO_COPY=0 reverts.
    static const bool zero_copy = !getenv("RX_VK_FSR3_ZERO_COPY") || atoi(getenv("RX_VK_FSR3_ZERO_COPY")) != 0;
    const bool prev_ok = use_hudless ? (fg.have_prev && hud.scene_ok[prev] && hud.scenes[prev].view != VK_NULL_HANDLE)
                                     : (fg.have_prev && fg.frames[prev].view != VK_NULL_HANDLE);
    if (!prev_ok) in.reset = true;
    if (zero_copy) {
        in.prev_color = prev_ok ? (use_hudless ? hud.scenes[prev].view : fg.frames[prev].view) : in.color;
        in.out_view = set.frame[0].view;
    }

    const bool generated = fsr3fi::generate(cmd, in);
    if (!generated) {
        if (fsr3fi::ready()) {
            // (Reset / camera cut / first frame: FSR 3.1 already primed its luma + previous_source history; output a crisp repeat
            // instead of falling back to blurry synth_pass across a cut)
            vkCmdCopyImage(cmd, fg.frames[prev].image, VK_IMAGE_LAYOUT_GENERAL, set.frame[0].image, VK_IMAGE_LAYOUT_GENERAL, 1,
                           &full_copy);
            clean_holds++;
            if (hold_log) {
                if (cut) hs.cut_pyr++, note_hold("cut_pyr", std::max(std::fabs(pyr.cam[0]), std::fabs(pyr.cam[1])));
                else if (hudless_changed) hs.hudless_chg++, note_hold("hudless_changed", use_hudless ? 1.0 : 0.0);
                else if (!prev_ok) hs.prev_bad++, note_hold("prev_not_ok", 0.0);
                else if (f.reset) {
                    switch (f.reset_reason) {
                        case 1: hs.gap++, note_hold("input_gap", 0.0); break;
                        case 2: hs.resize++, note_hold("input_resize", 0.0); break;
                        case 3: hs.reproj++, note_hold("reproj_fail", 0.0); break;
                        case 4: hs.cut_fov++, note_hold("cam_cut_fov", f.cut_val); break;
                        case 5: hs.cut_rot++, note_hold("cam_cut_rot", f.cut_val); break;
                        case 6: hs.cut_pos++, note_hold("cam_cut_pos", f.cut_val); break;
                        case 7: hs.cut_sing++, note_hold("cam_cut_singular", f.cut_val); break;
                        default: hs.temporal++, note_hold("temporal_reset", f.cut_val); break;
                    }
                } else {
                    hs.fsr_seq++, note_hold("fsr_seq_reset", 0.0);
                }
            }
            return 1;
        }
        return 0;
    }
    if (!zero_copy) {
        if (!fsr3fi::made_image()) return 0;
        vkCmdCopyImage(cmd, fsr3fi::made_image(), VK_IMAGE_LAYOUT_GENERAL, set.frame[0].image, VK_IMAGE_LAYOUT_GENERAL, 1,
                       &full_copy);
    }
    bool composited = false;
    if (use_hudless && fgsrc.hudless && fgsrc.cur == cur) {
        if (!zero_copy) {   // (FSR3_PERF2: targeted TRANSFER -> COMPUTE barrier when copying from made_image)
            VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            b.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            b.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            b.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
            VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            di.memoryBarrierCount = 1, di.pMemoryBarriers = &b;
            vkCmdPipelineBarrier2(cmd, &di);
        }
        // (Expose this frame's game motion to fade_fit so FL1 models screen fades accurately over the HUD-less scene.
        // With zero_copy, fade_fit overlaps P_FI_INPAINTING and its trailing COMPUTE->COMPUTE barrier syncs both before over_pipe!)
        gmo.f = f;
        gmo.have = !f.reset && f.motion && f.width && f.height;
        {
            GprofSpan sp(cmd, "fg fade fit");
            fade_fit(cmd, prev, cur, hud.scenes[prev].view, hud.scenes[cur].view, uw, uh, gmo.have);
        }
        const bool fl = fadefit_on() && fadefit.ok && fadefit.par.view && pyr.ok;
        // (2026-12-02, HB3) With indirect-dispatch compaction (0 WGs idle, 20-40x fewer when bubbles move) + 10-round PROP,
        // speech-bubble & rupee-pickup 60 fps tracking is cheap enough to run ON by default under FSR 3.1 FI!
        // RX_VK_FSR3_HUDTRACK=0 (or RX_VK_FG_HUDTRACK=0) disables it (0 dispatches/frame).
        static const bool fsr3_hudtrack = [] {
            if (const char* e = getenv("RX_VK_FSR3_HUDTRACK")) return atoi(e) != 0;
            if (const char* e = getenv("RX_VK_FG_HUDTRACK")) return atoi(e) != 0;
            return true;
        }();
        bool hb_ran = false;
        {
            GprofSpan sp(cmd, "fg HUD tracking");
            hb_ran = hb_run(cmd, prev, cur, uw, uh, !fsr3_hudtrack);
        }
        if (hb_ran) {
            if (zero_copy && !fl && !fsr3_hudtrack) {
                // (Neither fade_fit nor hb_run emitted a COMPUTE->COMPUTE barrier after P_FI_INPAINTING: sync set.frame[0] now)
                VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                b.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                b.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
                b.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                b.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
                VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                di.memoryBarrierCount = 1, di.pMemoryBarriers = &b;
                vkCmdPipelineBarrier2(cmd, &di);
            }
            // (2026-12-03, FL2) Under AMD FSR 3.1 FI, skip fg_hud_composite's unmoved 3x3 fade_clamp (FS7), which clamped
            // motion-compensated pixels to the unmoved prev/cur envelope and caused double-exposed shifting & 30 Hz strobing
            // during moving area-entry fades. pc.fl = 2 (FL1 on, no fade_clamp) / -1 (FL1 off, no fade_clamp);
            // RX_VK_FSR3_FADE_CLAMP=1 restores the legacy clamp for A/B.
            // (2026-12-07, G2, RX_VK_FG_HUD_BLEND=1) Opt-in (off by default, matching fg_hud_composite.comp:110): bit 3
            // (value +/-8) cross-fades changing unknown-alpha HUD overlays, but misclassifies opaque changing HUD elements
            // like the minimap's rotating yellow vision cone as additive and bleeds the moving 3D background through them.
            static const bool fsr3_fade_clamp = getenv("RX_VK_FSR3_FADE_CLAMP") && atoi(getenv("RX_VK_FSR3_FADE_CLAMP")) != 0;
            static const bool hud_blend = getenv("RX_VK_FG_HUD_BLEND") && atoi(getenv("RX_VK_FG_HUD_BLEND")) != 0;
            int32_t fl_mode = fsr3_fade_clamp ? (fl ? 1 : 0) : (fl ? 2 : -1);
            if (hud_blend) fl_mode = fl_mode >= 0 ? (fl_mode | 8) : -((-fl_mode) | 8);
            struct { int32_t w, h, pq; float t; int32_t fl; } pc{(int32_t)uw, (int32_t)uh, 0, 0.5f, fl_mode};
            const Pipe& over = hud.layer_hdr ? hud.over_pipe : hud.over_pipe_rgba8;
            GprofSpan sp(cmd, "fg HUD composite");
            pass(cmd, over,
                 {{set.frame[0].view, VK_NULL_HANDLE}, {fg.frames[cur].view, fg.nearest}, {hud.layer.view, fg.nearest},
                  {hud.scenes[cur].view, fg.nearest}, {hud.hb_b.view, VK_NULL_HANDLE}, {hud.hb_tab.view, VK_NULL_HANDLE},
                  {fg.frames[prev].view, fg.nearest}, {hud.scenes[prev].view, fg.nearest},
                  {fl ? fadefit.par.view : hud.hb_tab.view, VK_NULL_HANDLE}},
                 uw, uh, &pc, sizeof pc);
            composited = true;
        }
    }
    made++;
    if (composited) made_hudless++;
    static bool told = false;
    if (!told) {
        told = true;
        logf("vk: fsr3fi: AMD FSR 3.1 makes the frame between each two of the game's (%ux%u, depth+motion %ux%u, %s; FSR3_HUD1%s)",
             uw, uh, f.width, f.height, composited ? "HUD-less + HC1/FL1 composite" : "as presented (set RX_VK_FG_HUD=1 for HUD-less)",
             zero_copy ? "+PERF3/PERF4" : "");
    }
    return 1;
}

// (2026-11-30, FV1) Frame generation's measuring mode. RX_VK_FG_VALIDATE=1, with the game at its own 60 (HOS_FPS_MAX=60): every
// other game frame is held back as the truth and shown as it is; at the next one, frame generation makes the held-back frame from
// the two either side of it (the pair two game frames apart, as at the game's 30; the scene's motion, one game frame's, stretched
// to it: fv_mv_scale), exactly as it makes frames in play (the search, the scene's motion, the HUD's composite, the gate), and
// fv_compare.comp scores the made frame against the truth, and a plain repeat of the frame before against it. Nothing made is
// shown: the screen is the game's 60 as it is. Every scored frame is a line of fgdump_dir()/fv.csv; each window of
// RX_VK_FV_WINDOW scored frames (300, about 10 s) a log line, and its worst made frame (the most samples over 24 off), with the
// truth and the frame before, is written as fvNNN.bin / .txt (fgdump's format: parts prev, made, truth), RX_VK_FV_DUMPS of them
// at most (20; 0 none). Opt-in, for measuring: two full-size images and three for the worst, and a host buffer for its writing
struct FvState {
    bool tried = false, ok = false, have_truth = false;
    int phase = 0;   // (0: the next game frame makes and scores; 1: the next one is held back as the truth)
    Pipe cmp;
    Img truth, made, keep[4], stat;   // (keep: the worst's frame before, made frame, truth, frame after)
    // (FV3: every bad frame, small: fv_compare.comp mode 5's mosaic, copied each scored frame into a ring of 8 host slots; the
    // ones the counts call bad handed to a writer thread)
    Img mosaic;
    uint32_t mw = 0, mh = 0;
    uint64_t mslot_bytes = 0;
    VkBuffer mb = VK_NULL_HANDLE;
    VmaAllocation ma = nullptr;
    void* mm = nullptr;
    std::mutex qmu;
    std::condition_variable qcv;
    std::deque<std::pair<int, std::string>> queue;   // (ring slot, its .txt)
    bool writer = false;
    int bad_written = 0, bad_skipped = 0, bad_seen = 0;
    uint32_t w = 0, h = 0;
    int64_t ts_prev = 0, ts_truth = 0;
    VkBuffer rb = VK_NULL_HANDLE;
    VmaAllocation ra = nullptr;
    void* rm = nullptr;
    uint64_t rn = 0;   // (scored frames whose counts went to the read-back ring)
    uint64_t rframe[8] = {};
    float rt[8] = {};
    // (the window)
    uint64_t win = 0, gated = 0, frames = 0;
    double em = 0, er = 0, bm = 0, br = 0, worst = 0, span = 0;
    uint64_t worst_at = 0;
    FILE* csv = nullptr;
    // (the worst's writing)
    VkBuffer db = VK_NULL_HANDLE;
    VmaAllocation da = nullptr;
    void* dm = nullptr;
    std::atomic<bool> busy{false};
    bool pending = false;
    int dumps = 0;
    char meta[512] = {};
} fv;

bool fv_wanted() {
    static const bool on = getenv("RX_VK_FG_VALIDATE") && atoi(getenv("RX_VK_FG_VALIDATE")) != 0;
    return on;
}

bool fv_ready(VkCommandBuffer cmd, uint32_t w, uint32_t h) {
    if (fv.ok && fv.w == w && fv.h == h) return true;
    if (fv.tried && !fv.ok) return false;
    fv.tried = true;
#ifdef __PROSPERO__
    if (hos_ps5_mem_emergency() || !fv_room(384ull << 20)) {   // (FVG1: not with memory short; asked again at the next game frame)
        fv.tried = false;
        return false;
    }
#endif
    for (Img* i : {&fv.truth, &fv.made, &fv.keep[0], &fv.keep[1], &fv.keep[2], &fv.keep[3]}) drop_img(*i);
    const VkDescriptorType S = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, I = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    const VkImageUsageFlags all = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    bool ok = (fv.cmp.pipe || make_pipe(fv.cmp, BUILTIN_SPV_ARGS(FV_COMPARE_COMP_SPV), {S, S, S, I, I, I, I, S, I, I}, 20)) &&
              make_img(fv.truth, w, h, VK_FORMAT_R8G8B8A8_UNORM, all) && make_img(fv.made, w, h, VK_FORMAT_R8G8B8A8_UNORM, all);
    for (int k = 0; k < 4 && ok; k++) ok = make_img(fv.keep[k], w, h, VK_FORMAT_R8G8B8A8_UNORM, all);
    static const int fv_scale = getenv("RX_VK_FV_BAD_SCALE") ? std::clamp(atoi(getenv("RX_VK_FV_BAD_SCALE")), 1, 8) : 3;
    fv.mw = 2 * ((w + fv_scale - 1) / fv_scale), fv.mh = 2 * ((h + fv_scale - 1) / fv_scale);
    fv.mslot_bytes = ((uint64_t)fv.mw * fv.mh * 4 + 255) & ~255ull;
    if (ok) drop_img(fv.mosaic), ok = make_img(fv.mosaic, fv.mw, fv.mh, VK_FORMAT_R8G8B8A8_UNORM, all);
    if (ok && fv.mb) vmaDestroyBuffer(vma, fv.mb, fv.ma), fv.mb = VK_NULL_HANDLE;
    if (ok) ok = create_buffer_cached(8 * fv.mslot_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, fv.mb, fv.ma, &fv.mm, true);
    if (ok && !fv.stat.image) ok = make_img(fv.stat, 16, 1, VK_FORMAT_R32_UINT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    if (ok && !fv.rb) ok = create_buffer_cached(8 * 256, VK_BUFFER_USAGE_TRANSFER_DST_BIT, fv.rb, fv.ra, &fv.rm, false);
    const uint64_t frame = ((uint64_t)w * h * 4 + 255) & ~255ull;
    if (ok && fv.db) vmaDestroyBuffer(vma, fv.db, fv.da), fv.db = VK_NULL_HANDLE;
    if (ok) ok = create_buffer_cached(4 * frame, VK_BUFFER_USAGE_TRANSFER_DST_BIT, fv.db, fv.da, &fv.dm, true);
    if (!ok) {
        logf("vk: frame generation's measuring mode: its pipeline, images or buffers were not made: off (FV1)");
        return false;
    }
    for (Img* i : {&fv.truth, &fv.made, &fv.keep[0], &fv.keep[1], &fv.keep[2], &fv.keep[3], &fv.stat, &fv.mosaic}) to_general(cmd, i->image);
    fv.w = w, fv.h = h, fv.ok = true, fv.phase = 0, fv.have_truth = false;
    {
        const int32_t pc[5] = {0, 0, 4, 0, 1};   // (the worst forgotten, the counts zeroed)
        pass(cmd, fv.cmp, {{fv.made.view, fg.nearest}, {fv.truth.view, fg.nearest}, {fv.truth.view, fg.nearest},
                           {fv.stat.view, VK_NULL_HANDLE}, {fv.keep[0].view, VK_NULL_HANDLE}, {fv.keep[1].view, VK_NULL_HANDLE},
                           {fv.keep[2].view, VK_NULL_HANDLE}, {fv.truth.view, fg.nearest}, {fv.keep[3].view, VK_NULL_HANDLE},
                           {fv.mosaic.view, VK_NULL_HANDLE}}, 16, 1, pc, sizeof pc);
    }
#ifdef __PROSPERO__
    mkdir("/data/hookshot", 0777);
    mkdir(fgdump_dir(), 0777);
#endif
    if (!fv.csv) {
        char path[256];
        snprintf(path, sizeof path, "%s/fv.csv", fgdump_dir());
        fv.csv = fopen(path, "w");
        if (fv.csv) fprintf(fv.csv, "frame,t,made_err,repeat_err,made_bad_pct,repeat_bad_pct,gated\n");
    }
    logf("vk: frame generation's measuring mode on, %ux%u: every other game frame held back and made from the two beside it, "
         "scored against itself; nothing made is shown (FV1, RX_VK_FG_VALIDATE; the scores in %s/fv.csv)", w, h, fgdump_dir());
    return true;
}

void fv_write(uint64_t value, int n) {   // (the worst's writer, a thread of its own)
    if (value)
        while (vk_timeline_completed() < value) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    fg_async_wait(0, 500);   // (AC1: as fgdump_write)
    vmaInvalidateAllocation(vma, fv.da, 0, VK_WHOLE_SIZE);
    const uint64_t frame = ((uint64_t)fv.w * fv.h * 4 + 255) & ~255ull, bytes = (uint64_t)fv.w * fv.h * 4;
    static const char* names[4] = {"prev", "made", "truth", "cur"};
    char path[256];
    snprintf(path, sizeof path, "%s/fv%03d.bin", fgdump_dir(), n);
    if (FILE* f = fopen(path, "wb")) {
        for (int k = 0; k < 4; k++) {
            fseek(f, (long)(k * frame), SEEK_SET);
            for (uint64_t at = 0; at < bytes; at += 2u << 20) {
                fwrite((const char*)fv.dm + k * frame + at, 1, std::min<uint64_t>(2u << 20, bytes - at), f);
                std::this_thread::sleep_for(std::chrono::milliseconds(4));
            }
        }
        fclose(f);
    }
    snprintf(path, sizeof path, "%s/fv%03d.txt", fgdump_dir(), n);
    if (FILE* m = fopen(path, "w")) {
        fprintf(m, "w %u\nh %u\n%s", fv.w, fv.h, fv.meta);
        for (int k = 0; k < 4; k++)
            fprintf(m, "part %s %llu %llu %u %u rgba8\n", names[k], (unsigned long long)(k * frame), (unsigned long long)bytes, fv.w,
                    fv.h);
        fclose(m);
    }
    fv.busy.store(false, std::memory_order_release);
}

/// At each game frame first: a worst frame's copies recorded at the last one go to their writer
void fv_flush() {
    if (!fv.pending) return;
    fv.pending = false;
    const uint64_t value = vk_retirement_value();
    if (!value) {   // (no timeline to wait on: let it go)
        fv.busy.store(false, std::memory_order_release);
        return;
    }
    std::thread(fv_write, value, fv.dumps++).detach();
}

/// (2026-11-30, FV3) Every bad scored frame written, small: the four frames side by side (fvbNNNN.bin, RGBA8, before | made over
/// truth | after) and fvbNNNN.txt with its scores. Bad: not the gate's repeat, at least RX_VK_FV_BAD_PCT (3) % of the made frame
/// over 24 off, and either at least half a repeat's share or RX_VK_FV_BAD_HI (12) % or more. RX_VK_FV_BAD_MAX (2000) at most;
/// 0 none. RX_VK_FV_BAD_SCALE (3): each frame at 1/3 of its side (640x360 at 1080p, 3.7 MB a file)
void fv_writer_main() {
    std::vector<uint8_t> local;
    for (;;) {
        std::pair<int, std::string> job;
        {
            std::unique_lock lk(fv.qmu);
            fv.qcv.wait(lk, [] { return !fv.queue.empty(); });
            job = fv.queue.front();
            fv.queue.pop_front();
        }
        // (the slot copied out at once: it is written again 16 scored frames on)
        vmaInvalidateAllocation(vma, fv.ma, 0, VK_WHOLE_SIZE);
        const uint64_t bytes = (uint64_t)fv.mw * fv.mh * 4;
        local.resize(bytes);
        memcpy(local.data(), (const uint8_t*)fv.mm + (uint64_t)job.first * fv.mslot_bytes, bytes);
        const int n = fv.bad_written++;
        char path[256];
        snprintf(path, sizeof path, "%s/fvb%04d.bin", fgdump_dir(), n);
        if (FILE* f = fopen(path, "wb")) {
            for (uint64_t at = 0; at < bytes; at += 1u << 20) fwrite(local.data() + at, 1, std::min<uint64_t>(1u << 20, bytes - at), f);
            fclose(f);
        }
        snprintf(path, sizeof path, "%s/fvb%04d.txt", fgdump_dir(), n);
        if (FILE* m = fopen(path, "w")) {
            fprintf(m, "mosaic %u %u rgba8 (top: before | made; bottom: truth | after)\n%s", fv.mw, fv.mh, job.second.c_str());
            fclose(m);
        }
    }
}

void fv_bad(uint64_t scored, uint64_t frame, float t, double em, double er, double bm, double br, bool gated) {
    static const double lo = getenv("RX_VK_FV_BAD_PCT") ? atof(getenv("RX_VK_FV_BAD_PCT")) : 3.0;
    static const double hi = getenv("RX_VK_FV_BAD_HI") ? atof(getenv("RX_VK_FV_BAD_HI")) : 12.0;
    static const int most = getenv("RX_VK_FV_BAD_MAX") ? std::max(0, atoi(getenv("RX_VK_FV_BAD_MAX"))) : 2000;
    if (gated || bm < lo || (bm < 0.5 * br && bm < hi)) return;
    fv.bad_seen++;
    if (fv.bad_seen > most) return;
    if (!fv.writer) {
        fv.writer = true;
        std::thread(fv_writer_main).detach();
        logf("vk: frame generation measured (FV3): every bad made frame to %s/fvbNNNN.bin, %d at most (RX_VK_FV_BAD_MAX), "
             "each frame at 1/%d of its side", fgdump_dir(), most,
             getenv("RX_VK_FV_BAD_SCALE") ? std::clamp(atoi(getenv("RX_VK_FV_BAD_SCALE")), 1, 8) : 3);
    }
    char meta[256];
    snprintf(meta, sizeof meta, "frame %llu\nt %.3f\nmade_err %.3f\nrepeat_err %.3f\nmade_bad_pct %.3f\nrepeat_bad_pct %.3f\n",
             (unsigned long long)frame, t, em, er, bm, br);
    std::lock_guard lk(fv.qmu);
    if (fv.queue.size() >= 4 || !fv_room(128ull << 20)) {   // (the writer behind: its slots would be written over first; FVG1)
        fv.bad_skipped++;
        return;
    }
    fv.queue.push_back({(int)(scored % 8), meta});
    fv.qcv.notify_one();
}

/// The made frame (fv.made) against the truth (fv.truth), the frame before (fg.frames[prev]) as a repeat's: counted, kept if the
/// worst, read back three scored frames later, logged by windows
void fv_score(VkCommandBuffer cmd, int prev, int cur, uint32_t uw, uint32_t uh, float t) {
    static const uint64_t window = getenv("RX_VK_FV_WINDOW") ? (uint64_t)std::max(30, atoi(getenv("RX_VK_FV_WINDOW"))) : 300;
    static const int max_dumps = getenv("RX_VK_FV_DUMPS") ? std::clamp(atoi(getenv("RX_VK_FV_DUMPS")), 0, 200) : 20;
    const uint32_t frame_id = (uint32_t)(fv.frames & 0xffffffffu);
    static const int32_t bad_scale = getenv("RX_VK_FV_BAD_SCALE") ? std::clamp(atoi(getenv("RX_VK_FV_BAD_SCALE")), 1, 8) : 3;
    const auto run = [&](int mode, uint32_t w, uint32_t h) {
        const struct { int32_t w, h, mode; uint32_t frame; int32_t scale; } pc{(int32_t)uw, (int32_t)uh, mode, frame_id, bad_scale};
        pass(cmd, fv.cmp, {{fv.made.view, fg.nearest}, {fv.truth.view, fg.nearest}, {fg.frames[prev].view, fg.nearest},
                           {fv.stat.view, VK_NULL_HANDLE}, {fv.keep[0].view, VK_NULL_HANDLE}, {fv.keep[1].view, VK_NULL_HANDLE},
                           {fv.keep[2].view, VK_NULL_HANDLE}, {fg.frames[cur].view, fg.nearest}, {fv.keep[3].view, VK_NULL_HANDLE},
                           {fv.mosaic.view, VK_NULL_HANDLE}},
             w, h, &pc, sizeof pc);
    };
    run(0, 16, 1);
    run(1, (uw + 1) / 2, (uh + 1) / 2);
    run(2, uw, uh);
    run(3, 1, 1);
    // (FVL1: RX_VK_FV_BAD_MAX=0: no bad frames written, so no small copies either: a lighter measuring run)
    static const bool bad_on = !getenv("RX_VK_FV_BAD_MAX") || atoi(getenv("RX_VK_FV_BAD_MAX")) > 0;
    if (bad_on) run(5, fv.mw, fv.mh);   // (FV3: the four frames small, into the ring's slot rn % 8)
    if (bad_on) {
        VkBufferImageCopy c{};
        c.bufferOffset = (fv.rn % 8) * fv.mslot_bytes;
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        c.imageExtent = {fv.mw, fv.mh, 1};
        vkCmdCopyImageToBuffer(cmd, fv.mosaic.image, VK_IMAGE_LAYOUT_GENERAL, fv.mb, 1, &c);
    }
    // (the counts to the read-back ring, slot rn % 8)
    {
        VkBufferImageCopy c{};
        c.bufferOffset = (fv.rn % 8) * 256;
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        c.imageExtent = {16, 1, 1};
        vkCmdCopyImageToBuffer(cmd, fv.stat.image, VK_IMAGE_LAYOUT_GENERAL, fv.rb, 1, &c);
        full_barrier(cmd);
        fv.rframe[fv.rn % 8] = fv.frames, fv.rt[fv.rn % 8] = t;
        fv.rn++;
    }
    fv.frames++;
    if (fv.rn < 4) return;
    // (three scored frames back: done on the GPU by now)
    vmaInvalidateAllocation(vma, fv.ra, 0, VK_WHOLE_SIZE);
    const uint64_t slot = (fv.rn - 4) % 8;
    const uint32_t* v = (const uint32_t*)((const uint8_t*)fv.rm + slot * 256);
    const double samples = std::max<uint32_t>(1u, v[4]);
    const double em = v[0] / samples, er = v[1] / samples, bm = 100.0 * v[2] / samples, br = 100.0 * v[3] / samples;
    const bool gated = v[5] == 0;
    if (fv.csv)
        fprintf(fv.csv, "%llu,%.3f,%.3f,%.3f,%.3f,%.3f,%d\n", (unsigned long long)fv.rframe[slot], fv.rt[slot], em, er, bm, br,
                gated ? 1 : 0);
    fv.win++, fv.em += em, fv.er += er, fv.bm += bm, fv.br += br, fv.gated += gated;
    fv_bad(fv.rn - 4, fv.rframe[slot], fv.rt[slot], em, er, bm, br, gated);   // (FV3)
    if (bm > fv.worst) fv.worst = bm, fv.worst_at = fv.rframe[slot];
    if (fv.win < window) return;
    const double n = (double)fv.win;
    logf("vk: frame generation measured (FV1), %llu frames: the made frame %.2f off on average (a repeat %.2f), %.2f %% of it over "
         "24 off (a repeat %.2f %%), %llu of them the gate's repeat; the worst, frame %llu: %.2f %% over 24; the pair %.1f ms apart",
         (unsigned long long)fv.win, fv.em / n, fv.er / n, fv.bm / n, fv.br / n, (unsigned long long)fv.gated,
         (unsigned long long)fv.worst_at, fv.worst, fv.span / n);
    if (fv.csv) fflush(fv.csv);
    if (fv.writer)
        logf("vk: frame generation measured (FV3): %d bad made frames so far, %d written, %d let go (the writer behind)",
             fv.bad_seen, fv.bad_written, fv.bad_skipped);
    // (the window's worst, kept on the GPU: written out, then forgotten for the next window)
    if (fv.dumps < max_dumps && !fv.busy.load(std::memory_order_acquire) && v[8] > 0) {
        fv.busy.store(true, std::memory_order_release);
        const uint64_t frame = ((uint64_t)fv.w * fv.h * 4 + 255) & ~255ull;
        for (int k = 0; k < 4; k++) {
            VkBufferImageCopy c{};
            c.bufferOffset = k * frame;
            c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            c.imageExtent = {fv.w, fv.h, 1};
            vkCmdCopyImageToBuffer(cmd, fv.keep[k].image, VK_IMAGE_LAYOUT_GENERAL, fv.db, 1, &c);
        }
        full_barrier(cmd);
        snprintf(fv.meta, sizeof fv.meta,
                 "t 0.5000\nfv_frame %u\nfv_bad_samples %u\nfv_window_made_err %.3f\nfv_window_repeat_err %.3f\nfv_window_made_bad %.3f\n",
                 v[9], v[8], fv.em / n, fv.er / n, fv.bm / n);
        fv.pending = true;
        logf("vk: frame generation measured (FV1): the window's worst made frame (frame %u, %.2f %% over 24) to %s/fv%03d.bin",
             v[9], 100.0 * v[8] / samples, fgdump_dir(), fv.dumps);
    }
    run(4, 16, 1);
    fv.win = fv.gated = 0, fv.em = fv.er = fv.bm = fv.br = fv.worst = fv.span = 0, fv.worst_at = 0;
}

bool framegen_record(VkCommandBuffer cmd, VkImageView src, uint32_t sw, uint32_t sh, const int crop[4], bool native_pq) {
    // (2026-11-29, FGT1: frame generation's GPU time was never measured; it runs in the frame's last batch, on the graphics queue,
    // after the scene. With RX_VK_PASS_TIMING=1 its whole recording is one span in the pass report, "framegen (FGT1)": what an
    // async-compute queue could take off the graphics queue. Off: nothing recorded)
    // (2026-12-07, FGT2: RX_VK_PASS_TIMING=3, its parts instead, each a span of its own: "fg ..." here, "fsr3fi ..." in vk_fsr3fi.cpp)
    GprofSpan fg_span(gprof_level() >= 3 ? VK_NULL_HANDLE : cmd, "framegen (FGT1)");
    const PresentSourceRect source = present_source_rect(sw, sh, crop);
    const int x0 = (int)source.x, y0 = (int)source.y, w = (int)source.w, h = (int)source.h;
    if (!src || w <= 0 || h <= 0 || !init() || !ensure_size(cmd, (uint32_t)w, (uint32_t)h)) return false;
    if (!fg.thread_started) {
        fg.thread_started = true;
        std::thread(display_main).detach();
    }
    fgdump_flush();   // (FD1: the last game frame's dump, its copies done)
    fv_flush();   // (FV1: the last window's worst, its copies recorded at the frame before)
    const int64_t now = now_ns(), before = fg.last_at;
    const bool gap = fg.last_at && now - fg.last_at > 100000000;   // (a loading hitch: nothing to blend)
    if (fg.last_at && !gap)
        fg.game_ns = fg.game_ns ? (fg.game_ns * 7 + (now - fg.last_at)) / 8 : now - fg.last_at;
    fg.last_at = now;
    OutSet* set;
    {
        std::unique_lock lk(fg.mu);
        fg.cv.wait(lk, [] { return !fg.sets[fg.next_set].busy; });
        set = &fg.sets[fg.next_set];
        set->busy = true;
        fg.next_set = (fg.next_set + 1) % 3;
    }
    // (the multiplier the sets were made for, ensure_size above: the row read again here could be one step up by now, the
    // menu runs on the display thread, and the set's last image would be one that was never made)
    const int cur = fg.cur, prev = cur ^ 1, m = fg.mult;
    const bool auto_rate = opts.framegen == 1;   // (read once, for the same reason)
    const bool blend = fg.have_prev && !gap;
    set->reflex_id = reflex_frame();   // (NVIDIA Reflex: the game frame this set shows, vk_reflex.cpp)
    set->antilag_id = antilag_frame();   // (AMD Anti-Lag 2: the same, vk_antilag.cpp)
    static uint64_t sequence = 0;
    sequence++;
    const uint32_t uw = (uint32_t)w, uh = (uint32_t)h;
    const uint32_t qw = (uw + 3) / 4, qh = (uh + 3) / 4, cw = (qw + 3) / 4, ch = (qh + 3) / 4;
    full_barrier(cmd);
    const int32_t pc[4] = {x0, y0, w, h};
    // (FV1) the measuring mode: this game frame held back as the truth, shown as it is, nothing else done with it
    const bool fv_mode = fv_wanted() && fv_ready(cmd, uw, uh);
    if (fv_mode && (gap || !fg.have_prev)) fv.phase = 0, fv.have_truth = false;   // (a fresh start: this one is the pair's first)
    if (fv_mode && fv.phase == 1) {
        pass(cmd, fg.copy, {{src, fg.nearest}, {fv.truth.view, VK_NULL_HANDLE}}, uw, uh, pc, sizeof pc);
        const VkImageCopy c{{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0},
                            {uw, uh, 1}};
        vkCmdCopyImage(cmd, fv.truth.image, VK_IMAGE_LAYOUT_GENERAL, set->frame[0].image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
        full_barrier(cmd);
        fv.ts_truth = now, fv.have_truth = true, fv.phase = 0;
        set->made = 0;
        set->shown = -1;
        note_maker(FgMaker::None);
        fg.recorded = set;
        fg.recorded_at = now;
        return true;
    }
    {
        GprofSpan sp(cmd, "fg copy in");
        pass(cmd, fg.copy, {{src, fg.nearest}, {fg.frames[cur].view, VK_NULL_HANDLE}}, uw, uh, pc, sizeof pc);
    }
    // (HUD1: this frame's HUD-less frame, the search's luma from it; the made frames of the HUD-less pair, the HUD laid over)
    bool scene = false;
    {
        GprofSpan sp(cmd, "fg HUD-less frame and layer");
        scene = hud_wanted() && hud_scene(cmd, cur, sw, sh, x0, y0, uw, uh, native_pq);
    }
    if (hud_wanted() && !scene) hud.scene_ok[cur] = false;
    fgsrc.hudless = scene && hud.scene_ok[prev] && hud.layered && fg.have_prev && !hud.hb_failed;   // (HB1: its composite needs them)
    fgsrc.a = hud.scenes[prev].view, fgsrc.b = hud.scenes[cur].view, fgsrc.cur = cur;
    if (fgsrc.hudless) hud.used++;
    if (hud_wanted() && hud.presents % 600 == 0)
        logf("vk: frame interpolation: %llu of the last 600 presents made from the frames without their HUD, %llu with a HUD-less "
             "frame, %llu with its layer (HUD1)", (unsigned long long)hud.used, (unsigned long long)hud.scened,
             (unsigned long long)hud.layers), hud.used = hud.scened = hud.layers = 0;
    // (2026-12-02, FSR3_PERF1) Skip building the built-in optical flow luma pyramid (fg.luma + 2x pyr_down) when AMD FSR 3.1 FI
    // is driving 2x: FSR 3.1 builds its own 7-level luma pyramid and never reads fg.lumas/pyr.l1/l2. Built lazily on fallback below.
    const bool fsr3_primary = !auto_rate && !fv_mode && m == 2 && fsr3fi::frames_wanted() != 0;
    bool built_luma = false;
    if (!fsr3_primary) {
        GprofSpan sp(cmd, "fg luma pyramid");
        pass(cmd, fg.luma, {{scene ? hud.scenes[cur].view : fg.frames[cur].view, fg.nearest}, {fg.lumas[cur].view, VK_NULL_HANDLE}},
             qw, qh);
        pyr_down(cmd, cur);   // (FP1)
        built_luma = true;
    }
    // (2026-12-07, G3, RX_VK_FSR3_CUTSCENE_INPUTS=1) If a 3D cutscene drew a valid scene camera+depth without invoking
    // the gameplay upscale network, prepare depth+camera motion on the graphics queue before handing off to async compute.
    static const bool cutscene_inp = !getenv("RX_VK_FSR3_CUTSCENE_INPUTS") || atoi(getenv("RX_VK_FSR3_CUTSCENE_INPUTS")) != 0;
    if (cutscene_inp && fsr3_primary && blend && !fsr3_inputs::has_frame_now())
        fsr3_inputs::prepare_from_cam(cmd);
    // (2026-12-07, AC1, RX_VK_FG_ASYNC=1) The graphics queue's part ends here: what follows reads frame generation's own images only
    // (the frame pair, the HUD-less pair, the HUD's layer, the scene's depth and motion for FSR), and is recorded for the compute
    // queue (vk_replay.cpp fg_async_tail_begin; cmd itself when it stays here). Not the measuring mode's frames, nor the generators
    // that are not this renderer's own compute passes (DLSS-G), nor FSR's inputs while the temporal chain's are
    // shared without RX_VK_FSR3_ASYNC_COPY=1 (those are the chain's images, made and remade on the graphics queue)
    {
        bool async_ok = !fv_mode && !swapchain_dlssg() && fsr3_inputs::async_safe();
        if (async_ok) cmd = fg_async_tail_begin(cmd);
        else if (fg_async_wanted()) {   // (said once a reason: RX_VK_FG_ASYNC=1 asked for, and this frame stays on the graphics queue)
            static uint32_t said = 0;
            const int why = fv_mode ? 0 : swapchain_dlssg() ? 1 : 2;
            static const char* const text[] = {"the measuring mode", "DLSS-G makes the frames",
                                               "FSR's inputs are the temporal chain's own (RX_VK_FSR3_ASYNC_COPY=1 or RX_VK_FSR3_SHARE_INPUTS=0 makes them async-safe)"};
            if (!(said & (1u << why))) said |= 1u << why, logf("vk: frame generation on the graphics queue: %s (AC1, said once)", text[why]);
        }
    }
    set->made = 0;
    set->shown = -1;
    if (fv_mode) {   // (FV1: the held-back frame made from this one and the one before it, scored; this one shown as it is)
        if (blend && fv.have_truth && fv.ts_prev && now > fv.ts_prev && fv.ts_truth > fv.ts_prev && now > fv.ts_truth) {
            // (FV2: the held-back frame at the pair's middle and the scene's motion doubled, as the game's steps are even. 35.log:
            // the present times bunch (the replay records frames late and in runs), and t from them ran 0.3-0.8 with the motion
            // stretched to match: frames measured at the wrong moment. RX_VK_FV_TIMED=1: from the present times, as FV1 did)
            static const bool timed = getenv("RX_VK_FV_TIMED") && atoi(getenv("RX_VK_FV_TIMED")) != 0;
            static const bool fv_fsr = getenv("RX_VK_FV_FSR") && atoi(getenv("RX_VK_FV_FSR")) != 0;
            const float tt = (timed && !fv_fsr) ? std::clamp((float)(fv.ts_truth - fv.ts_prev) / (float)(now - fv.ts_prev), 0.05f, 0.95f) : 0.5f;
            fv_mv_scale = (timed && !fv_fsr) ? (float)(now - fv.ts_prev) / (float)(now - fv.ts_truth) : 2.0f;
            if (fv_fsr && fsr3fi::frames_wanted()) {
                // (2026-12-07, FV_FSR, RX_VK_FV_FSR=1) Score AMD FSR 3.1 FI + HUD/fade composite directly against held-back
                // real 60 fps truth frames (motion vectors scaled 2x to span the 2-frame interval prev -> cur).
                static uint64_t fv_seq = 0;
                static bool fv_fsr_told = false;
                if (!fv_fsr_told) {
                    fv_fsr_told = true;
                    logf("vk: frame generation measuring mode (FV_FSR, RX_VK_FV_FSR=1): scoring AMD FSR 3.1 FI + HUD composite against 60 fps truth");
                }
                const VkImageCopy full_copy{{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0},
                                            {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {uw, uh, 1}};
                fsr3_inputs::Frame fi;
                bool ok_made = false;
                if (fsr3_inputs::take(fi)) {
                    const bool use_hudless = scene && hud.layered && !hud.hb_failed && hud.scenes[cur].image && hud.scenes[cur].view &&
                                             hud.scene_ok[prev] && hud.scenes[prev].view;
                    fsr3fi::Inputs in;
                    in.color = use_hudless ? hud.scenes[cur].view : fg.frames[cur].view;
                    in.color_image = use_hudless ? hud.scenes[cur].image : fg.frames[cur].image;
                    in.color_format = VK_FORMAT_R8G8B8A8_UNORM;
                    in.native_pq = native_pq;
                    in.max_luminance = native_pq ? (float)std::clamp(opts.hdr_peak, 400, 10000) : 1.0f;
                    in.width = uw, in.height = uh;
                    in.depth = fi.depth, in.motion = fi.motion;
                    in.render_width = fi.width, in.render_height = fi.height;
                    in.motion_scale[0] = fv_mv_scale, in.motion_scale[1] = fv_mv_scale;
                    in.jitter[0] = fi.jitter[0], in.jitter[1] = fi.jitter[1];
                    in.camera = fi.camera;
                    in.frame_time_ms = fi.frame_ms * fv_mv_scale;
                    in.reset = fi.reset;
                    in.faded_near_actor = fi.faded_near_actor;
                    in.sequence = ++fv_seq;
                    in.allow_alloc = fv_room(128ull << 20);
                    in.prev_color = use_hudless ? hud.scenes[prev].view : fg.frames[prev].view;
                    in.out_view = fv.made.view;
                    ok_made = fsr3fi::generate(cmd, in);
                    if (ok_made && use_hudless && fgsrc.hudless && fgsrc.cur == cur) {
                        gmo.f = fi;
                        gmo.have = !fi.reset && fi.motion && fi.width && fi.height;
                        fade_fit(cmd, prev, cur, hud.scenes[prev].view, hud.scenes[cur].view, uw, uh, gmo.have);
                        const bool fl = fadefit_on() && fadefit.ok && fadefit.par.view && pyr.ok;
                        static const bool fsr3_hudtrack = [] {
                            if (const char* e = getenv("RX_VK_FSR3_HUDTRACK")) return atoi(e) != 0;
                            if (const char* e = getenv("RX_VK_FG_HUDTRACK")) return atoi(e) != 0;
                            return true;
                        }();
                        if (hb_run(cmd, prev, cur, uw, uh, !fsr3_hudtrack)) {
                            full_barrier(cmd);
                            static const bool fsr3_fade_clamp = getenv("RX_VK_FSR3_FADE_CLAMP") && atoi(getenv("RX_VK_FSR3_FADE_CLAMP")) != 0;
                            static const bool hud_blend = getenv("RX_VK_FG_HUD_BLEND") && atoi(getenv("RX_VK_FG_HUD_BLEND")) != 0;
                            int32_t fl_mode = fsr3_fade_clamp ? (fl ? 1 : 0) : (fl ? 2 : -1);
                            if (hud_blend) fl_mode = fl_mode >= 0 ? (fl_mode | 8) : -((-fl_mode) | 8);
                            struct { int32_t w, h, pq; float t; int32_t fl; } hpc{(int32_t)uw, (int32_t)uh, 0, 0.5f, fl_mode};
                            const Pipe& over = hud.layer_hdr ? hud.over_pipe : hud.over_pipe_rgba8;
                            pass(cmd, over,
                                 {{fv.made.view, VK_NULL_HANDLE}, {fg.frames[cur].view, fg.nearest}, {hud.layer.view, fg.nearest},
                                  {hud.scenes[cur].view, fg.nearest}, {hud.hb_b.view, VK_NULL_HANDLE}, {hud.hb_tab.view, VK_NULL_HANDLE},
                                  {fg.frames[prev].view, fg.nearest}, {hud.scenes[prev].view, fg.nearest},
                                  {fl ? fadefit.par.view : hud.hb_tab.view, VK_NULL_HANDLE}},
                                 uw, uh, &hpc, sizeof hpc);
                        }
                    }
                }
                if (!ok_made) {
                    vkCmdCopyImage(cmd, fg.frames[prev].image, VK_IMAGE_LAYOUT_GENERAL, fv.made.image, VK_IMAGE_LAYOUT_GENERAL, 1,
                                   &full_copy);
                }
                full_barrier(cmd);
                fv_mv_scale = 1.0f;
            } else {
                const FlowOut f = make_flow(cmd, prev, cur, cw, ch);
                synth_pass(cmd, prev, cur, f, fv.made.view, uw, uh, tt);
                fv_mv_scale = 1.0f;
                // (2026-11-30, LAB1) RX_VK_FG_DUMP=1 with the measuring mode: the dump is this pair's, every input frame generation
                // used (both frames, their HUD-less scenes and the HUD's layer, the search's vectors, the scene's motion and depth),
                // the made frame and the truth: frame generation run again off the console and scored against the truth
                // (LAB1b: gameplay only, the scene's motion there: lab1/lab2 spent 17 of their 24 dumps on the title and menus)
                if (f.pyramid && f.game) {
                    fgd_fv_made = &fv.made, fgd_fv_truth = &fv.truth;
                    fgdump_record(cmd, prev, cur, *set, tt, qw, qh);
                    fgd_fv_made = fgd_fv_truth = nullptr;
                }
            }
            fv.span += (double)(now - fv.ts_prev) / 1e6;
            fv_score(cmd, prev, cur, uw, uh, tt);
        }
        fv.have_truth = false, fv.phase = 1, fv.ts_prev = now;
        note_maker(FgMaker::BuiltIn);
        const VkImageCopy c{{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0},
                            {uw, uh, 1}};
        vkCmdCopyImage(cmd, fg.frames[cur].image, VK_IMAGE_LAYOUT_GENERAL, set->frame[0].image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
        full_barrier(cmd);
        fg.have_prev = true;
        fg.cur = prev;
        fg.recorded = set;
        fg.recorded_at = now;
        return true;
    }
    if (auto_rate) {   // (Auto: a frame for each of the display's refreshes, at its own time)
        const int mhz = display_refresh_mhz();
        const int64_t period = (int64_t)(1e12 / (mhz > 0 ? mhz : 60000));
        float t[kMaxMult];
        int64_t at[kMaxMult];
        int n;
        if (blend) {
            n = auto_slots(before, now, period, fg.slot_next, t, at, std::min(fg.mult, kMaxMult));
        } else {   // (nothing to blend from: the game's frame, and the timeline starts at it)
            n = 1, t[0] = 1.0f, at[0] = now, fg.slot_next = now + period;
        }
        bool flow = false;
        FlowOut flow_out{};
        for (int k = 0; k < n; k++) {
            set->game[k] = t[k] > 0.999f;
            set->due[k] = at[k] + fg.game_ns;
            if (set->game[k]) {
                const VkImageCopy c{{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                    {0, 0, 0}, {uw, uh, 1}};
                vkCmdCopyImage(cmd, fg.frames[cur].image, VK_IMAGE_LAYOUT_GENERAL, set->frame[k].image,
                               VK_IMAGE_LAYOUT_GENERAL, 1, &c);
                continue;
            }
            if (!flow) flow = true, flow_out = make_flow(cmd, prev, cur, cw, ch);   // (FP1: coarse to fine, or the block matching)
            synth_pass(cmd, prev, cur, flow_out, set->frame[k].view, uw, uh, t[k]);
        }
        set->shown = n;
        set->made = n > 0 && !set->game[n - 1] ? n : std::max(0, n - 1);   // (for framegen_made_image: any made)
        note_maker(flow ? FgMaker::BuiltIn : FgMaker::None);   // (Auto: the renderer's own, DLSS-G is not asked)
        full_barrier(cmd);
        fg.have_prev = true;
        fg.cur = prev;
        fg.recorded = set;
        fg.recorded_at = now;
        return true;
    }
    // (longshot) NVIDIA DLSS Frame Generation through NGX where it runs and the Frame generation by row asks for it (vk_dlss.cpp):
    // every made frame of the set, from the scene's own depth, motion and camera. A set it does not make goes on below as before
    // (asked every present: turned off, it lets its feature go)
    if (m > 1) {
        VkImage outs[kMaxMult];
        VkImageView views[kMaxMult];
        for (int k = 0; k < m - 1; k++) outs[k] = set->frame[k].image, views[k] = set->frame[k].view;
        set->made = dlss_fg_frames(cmd, fg.frames[cur].image, fg.frames[cur].view, uw, uh, m - 1, outs, views, blend, sequence);
    }
    FgMaker maker = set->made ? FgMaker::Dlss : FgMaker::None;
    // (longshot) At 2x, AMD FSR 3.1's frame interpolation where it runs; it makes the midpoint only, so 3x and more (and Auto,
    // above) stay with the interpolation below, as does any present it does not take
    if (set->made == 0 && blend && m == 2 && fsr3fi::frames_wanted())
        set->made = fsr3fi_frame(cmd, *set, prev, cur, scene, uw, uh, sequence, native_pq);
    if (maker == FgMaker::None && set->made) maker = FgMaker::Fsr3;
    if (set->made == 0 && blend && m > 1) {
        if (!built_luma) {
            pass(cmd, fg.luma, {{scene ? hud.scenes[cur].view : fg.frames[cur].view, fg.nearest}, {fg.lumas[cur].view, VK_NULL_HANDLE}},
                 qw, qh);
            pyr_down(cmd, cur);
            built_luma = true;
        }
        const FlowOut f = make_flow(cmd, prev, cur, cw, ch);   // (FP1: coarse to fine, or the block matching)
        for (int k = 1; k < m; k++) synth_pass(cmd, prev, cur, f, set->frame[k - 1].view, uw, uh, (float)k / (float)m);
        if (f.pyramid) fgdump_record(cmd, prev, cur, *set, 1.0f / (float)m, qw, qh);   // (FD1)
        set->made = m - 1;
        maker = FgMaker::BuiltIn;
    }
    note_maker(maker);
    const VkImageCopy c{{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0},
                        {uw, uh, 1}};
    {
        GprofSpan sp(cmd, "fg set copy");
        vkCmdCopyImage(cmd, fg.frames[cur].image, VK_IMAGE_LAYOUT_GENERAL, set->frame[set->made].image,
                       VK_IMAGE_LAYOUT_GENERAL, 1, &c);
    }
    full_barrier(cmd);
    fg.have_prev = true;
    fg.cur = prev;
    fg.recorded = set;
    fg.recorded_at = now;
    return true;
}

void framegen_queue(uint64_t value) {
    if (!fg.recorded) return;
    std::lock_guard lk(fg.mu);
    fg.jobs.push_back({fg.recorded, fg.recorded_at, value, fg.recorded_fg});
    fg.recorded = nullptr;
    fg.recorded_fg = 0;
    fg.cv.notify_all();
}
void framegen_async_tail(uint64_t fg_value) { fg.recorded_fg = fg_value; }

/// Each present (vk_replay.cpp): ultrawide's menu setting to the game's side, and the sides to treat now
void wide_sides_tick() { wide_now = wide_sides(); }

} // namespace mkwvk
