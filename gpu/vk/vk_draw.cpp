// Draws and dispatches: a program's pipeline layout (its stages' descriptors in Eden's order, as the SPIR-V back end
// numbered them, one push-descriptor set when they fit), graphics pipelines (whatever Vulkan 1.3 and
// VK_EXT_extended_dynamic_state3 take as dynamic state is dynamic; the rest is the key), each draw's descriptors
// (driver banks and c1 from the recording's stream, user uniform and storage buffers in the imported pools, textures
// and storage images as views of vk_texture.cpp's images, texel buffers), passes kept open while the targets stay,
// and the draws themselves.
//
// Pipelines persist in a VkPipelineCache in the game folder's cache/ (longshot_vk_pipelines.bin).
#ifdef __PROSPERO__
#include <cerrno>
#include <unistd.h>   // (PW1: the pipeline cache written in one write() call)
#endif
#include <algorithm>
#include <cmath>     // (RS2: std::isfinite, std::ldexp in record_draw)
#include <filesystem>
#include <iterator>
#include <tuple>
#include <atomic>
#include <chrono>
#include <memory>
#include <new>
#include <cstdio>
#include <cstring>
#include <cstdarg>
#include <deque>
#include <exception>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <map>
#include <set>
#include <utility>
#include <vector>
#include <thread>
#include <setjmp.h>
#include <signal.h>
#if defined(__linux__) && defined(__GLIBC__)
#include <malloc.h>
#endif

#include "shader_recompiler/backend/spirv/emit_spirv.h"

#include "vk_paths.h"
#include "pipeline_cache_file.h"
#include "vk_draw.h"
#include "draw_key.h"     // (the draw path's questions answered from their arguments alone: pipe_same, dyn_same, ...)
#include "flat_map.h"
#include "vk_menu.h"          // (opts.anisotropy: the Anisotropic filtering row; resolution_scale)
#include "upscaler_rows.h"    // (upscale_lod_bias: which upscalers draw the 3D smaller)
#include "dlss_actor.h"
#include "vk_temporal.h"
#include "vk_framegen.h"   // (HUD1: framegen_hud_before, a gameplay upscale's picture for frame generation's HUD-less frames)
#include "vk_fsr3.h"          // (AMD FSR 3.1 in the gameplay upscale's place)
#include "vk_fsr3_inputs.h"
#include "reactive_policy.h"
#include "upscaler_rows.h"
#include "linux_pressure.h"
#include "pcache_stamp.h"
#include "vk_reactive.h"   // (the upscalers' reactive mask: the scene copied before its transparent draws)
#include "vk_dump.h"
#include "vk_gprof.h"
#include "vk_jobs.h"
#include "vk_shader.h"
#include "vk_texture.h"
#include "static_shadow_map.h"   // (issue 1295, Longshot #1367: the smaller static shadow map's viewport, scissor and clears)
#include "movie_upscale_policy.h"
#include "skip_code.h"
#include "driver_faults.h"
#include "fallback_size_policy.h"
#include "translate_wait.h"
#include "precompile_save.h"   // (the pipeline cache written before the title after a long precompile)
#include "quick_pipe.h"

#include "vk_builtin_spv.h"   // (RX_VK_SHADER_DIR)
#include "shaders/clear_f_frag_spv.h"
#include "shaders/clear_i_frag_spv.h"
#include "shaders/clear_u_frag_spv.h"
#include "shaders/clear_vert_spv.h"
#include "shaders/taau_upscale_comp_spv.h"
#include "shaders/taau_upscale_rgba_comp_spv.h"
#include "shaders/shadow_stab_comp_spv.h"
#include "shaders/movie_upscale_comp_spv.h"
#include "shader_recompiler/backend/spirv/mma_layout.h"
#include "shaders/meshfb_gate_comp_spv.h"   // (base PS5, RX_VK_FB_MULTI: the fallback's count gate)
#ifndef LONGSHOT_ENV_H   // (env_on: the switches' one rule)
#include "longshot_env.h"
#endif
#include "vk_programs.h"
#include "vk_pipelines.h"
#include "warm_bounded.h"
#include "crash_markers.h"   // (the files that count the starts that crashed in a step: a close puts them back)
#include "pipe_fast.h"       // (Longshot #2991, RX_VK_PIPE_FAST: the L1 pipeline cache and the direct key)
#include "draw_overhead_lean.h"   // (Longshot #3048, RX_VK_DRAW_OVERHEAD_LEAN: inline draw/descriptor/pass lean guards)
#include "vk_work.h"   // (after the others: counts the commands that do GPU work, for full_barrier)

namespace mkwvk {
// (EvilOOT, RX_VK_DRAW_STATS: the pointer table's regions, vk_bank.cpp)
struct PointerEntry { uint64_t addr, size; };
const PointerEntry* pointer_table(const NvnState& s, int stage);
uint32_t stage_cbuf_word(const NvnState& s, const Stage& st, uint32_t index, uint32_t offset);   // (vk_shader.cpp)
uint64_t sampler_registrations_generation();   // (vk_bank.cpp: sampler_for's cache)
#ifdef __PROSPERO__
uint64_t ps5_tex_reserve();   // (vk_texture.cpp: what is kept free for the game; the kept descriptor pools' guard, desc_pool_short)
#endif
namespace {
// ---- (longshot) this file's per-thread objects that need a constructor or a destructor ----
// With llvm-mingw every use of such a thread_local calls the file's TLS init function, which saves registers, finds the
// thread's TLS block and checks a guard byte however long ago the thread set them up: ~2.4% of the replay thread on a
// Ryzen 9 3900X in Kokiri Forest (HOS_SAMPLE). Each one is reached through a plain thread_local pointer instead, which needs
// no init function: TLS_OBJECT(name, type) makes name(), the calling thread's object, made on its first use and deleted when
// the thread ends. Only the list that owns them has a destructor, and only a thread's first use of each object touches it.
// A new per-thread object of a type with a constructor or destructor belongs here too (tests/test_tls_objects.py checks).
// (They go when the thread ends, with the list: no other thread_local's destructor may use them.)
struct TlsOwned {
    void* object;
    void** slot;
    void (*del)(void*);
};
std::vector<TlsOwned>& tls_owned() {
    struct List {
        std::vector<TlsOwned> v;
        ~List() {
            for (auto it = v.rbegin(); it != v.rend(); ++it) it->del(it->object), *it->slot = nullptr;
        }
    };
    static thread_local List list;
    return list.v;
}
template <class T>
T& tls_make(T*& slot) {
    slot = new T();   // (value-initialized: zeroed as a thread_local's static storage was)
    tls_owned().push_back({slot, reinterpret_cast<void**>(&slot), [](void* p) { delete static_cast<T*>(p); }});
    return *slot;
}
#define TLS_OBJECT(name, ...)                                                         \
    thread_local __VA_ARGS__* name##_tls = nullptr;                                   \
    inline __VA_ARGS__& name() {                                                      \
        __VA_ARGS__* p = name##_tls;                                                  \
        return p ? *p : tls_make(name##_tls);                                         \
    }

// ---- (longshot) RX_VK_PROF_FINE=1: where a draw's time goes, finer than the frame line's phases, and what each draw does ----
// Off, each site is a test of one constant. On, a timed site reads the clock twice (~15 ns; the frame line's phases grow by the same, so
// compare a run with it on to another with it on) and the sums are logged with the frame statistics, "a frame (fine)": the times in ms a
// frame, the counts a draw. FT_*: the sections of the descriptor build (banks, c1, user uniform buffers, storage buffers, textures) and
// of the commands (hazards and the pass, pipeline bind, descriptor push, push constants, dynamic state, vertex and index binds, the draw)
enum FineT { FT_BANK, FT_C1, FT_UBO, FT_STORAGE, FT_TEX, FT_HAZARD, FT_BINDPL, FT_BINDDESC, FT_PUSHCALL, FT_PUSHC, FT_DYN, FT_VERTEX,
             FT_DRAWCALL, FT_COUNT };
const char* const kFineT[] = {"banks", "c1", "user uniform buffers", "storage buffers", "textures", "hazards+pass", "bind pipeline",
                                      "bind descriptors", "of it the push call", "push constants", "dynamic state", "vertex+index binds",
                                      "draw call"};
enum FineC { FC_DRAWS, FC_BUILDS, FC_DESCS, FC_WRITES, FC_BANK_CALLS, FC_BANK_GEN, FC_BANK_FILLS, FC_BANK_FILL_BYTES, FC_BANK_SAME,
             FC_BANK_NEW, FC_BANK_NEW_BYTES, FC_C1_CALLS, FC_UBO_CALLS, FC_UBO_OVERLAY, FC_UBO_STREAM, FC_PUSH_FULL, FC_PUSH_DELTA,
             FC_PUSH_NONE, FC_PUSH_WRITES, FC_PUSH_DESCS, FC_BIND_PIPE, FC_DYN_FAST, FC_DYN_FULL, FC_DYN_CALLS, FC_VBIND, FC_IBIND,
             FC_PUSHC, FC_PIPE_FAST, FC_PIPE_MAP, FC_POOL_SETS, FC_POOL_DESCS, FC_SSBO_DESCS, FC_COUNT };
const char* const kFineC[] = {"draws", "descriptor builds", "descriptors", "descriptor writes", "bank calls",
                                      "bank kept by its stage's generation", "bank fills", "bank bytes filled", "bank refills equal",
                                      "bank copies into the stream", "bank bytes copied", "c1 calls", "user uniform buffer calls",
                                      "uniform ranges copied with an update's overlay", "uniform ranges copied into the stream",
                                      "full pushes", "pushes of changed writes only", "pushes of nothing (all as pushed)",
                                      "writes pushed", "descriptors pushed", "pipeline binds", "dynamic state from the draw before",
                                      "dynamic state worked out", "dynamic state commands", "vertex stream binds", "index buffer binds",
                                      "push constants", "pipeline keys from the fast pair", "pipeline keys from the thread's map",
                                      "sets allocated (over the push limit)", "descriptors in them", "storage buffer descriptors built"};
static_assert(std::size(kFineT) == FT_COUNT && std::size(kFineC) == FC_COUNT, "every section and count is named");
// (2026-11-21, base PS5: read at the first recording, not at the library's start. As a global's initializer it ran before the
// console's env file was read, so RX_VK_PROF_FINE=1 never took: klog_75 has no "a frame (fine)" line)
bool g_fine = false;
int64_t fine_ns[FT_COUNT], fine_n[FC_COUNT];
struct FineScope {
    int ph;
    int64_t t0;
    explicit FineScope(int p) : ph(p), t0(g_fine ? prof_now() : 0) {}
    ~FineScope() { if (g_fine) fine_ns[ph] += prof_now() - t0; }
    FineScope(const FineScope&) = delete;
    FineScope& operator=(const FineScope&) = delete;
};
#define FINE_SCOPE(ph) FineScope fine_scope_##ph(ph)
#define FINE_N(c, n) do { if (g_fine) fine_n[c] += (n); } while (0)
#define FINE_X(c, n) (g_fine ? (void)(fine_n[c] += (n)) : (void)0)   // (the same, as an expression)
/// The sums since the last report, as a frame's times and a draw's counts (the caller: every 120 frames)
void fine_report(double frames) {
    if (!g_fine) return;
    static int64_t last_ns[FT_COUNT], last_n[FC_COUNT];
    char line[900];
    int k = snprintf(line, sizeof line, "vk: a frame (fine): ms:");
    for (int i = 0; i < FT_COUNT; i++) {
        k += snprintf(line + k, sizeof line - k, " %s %.2f%s", kFineT[i], (fine_ns[i] - last_ns[i]) / frames / 1e6, i + 1 < FT_COUNT ? "," : "");
        last_ns[i] = fine_ns[i];
    }
    logf("%s", line);
    const double draws = std::max<double>(1.0, (double)(fine_n[FC_DRAWS] - last_n[FC_DRAWS]));
    k = snprintf(line, sizeof line, "vk: a frame (fine): %.0f draws; a draw:", draws / frames);
    for (int i = 1; i < FC_COUNT; i++) {
        k += snprintf(line + k, sizeof line - k, " %s %.2f%s", kFineC[i], (fine_n[i] - last_n[i]) / draws, i + 1 < FC_COUNT ? "," : "");
        if (k > (int)sizeof line - 80) {
            logf("%s", line);
            k = snprintf(line, sizeof line, "vk: a frame (fine): a draw:");
        }
    }
    logf("%s", line);
    for (int i = 0; i < FC_COUNT; i++) last_n[i] = fine_n[i];
}

bool no_a2c() {   // (RX_VK_NO_A2C, read once: it was a getenv on every alpha-to-coverage draw, the foliage's)
    static const bool v = env_on("RX_VK_NO_A2C");
    return v;
}

/// 32 lanes, where the stage can be held to it (workgroup_x: a compute stage's width, which full subgroups must divide)
void pin_subgroup(VkPipelineShaderStageCreateInfo& st, uint32_t workgroup_x = 0) {
    static const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo size = [] {
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo r{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
        r.requiredSubgroupSize = 32;
        return r;
    }();
    if (!(dev.sg32_stages & st.stage)) return;
    st.pNext = &size;
    if (workgroup_x && !(workgroup_x % 32) && dev.vk13.computeFullSubgroups)
        st.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
}

// ---- environment switches, read once ----
struct Switches {
    bool no_depth = env_on("RX_VK_NODEPTH");
    bool no_cull = env_on("RX_VK_NOCULL");
    bool ignore_discard = env_on("RX_VK_IGNORE_DISCARD");
    bool log_draws = env_on("RX_VK_LOG_DRAWS");
};
const Switches& sw() {
    static const Switches s;
    return s;
}

// (EvilOOT, RX_VK_DRAW_STATS) the storage buffers bound in the measured frame, with their programs: who writes what
struct StatsBind {
    uint64_t prog, addr, size;
    int stage;
    bool written, table;
    uint32_t cbuf = 0, off = 0;
    uint64_t raw = 0;
    uint64_t vkbuf = 0, vkoff = 0;   // (the Vulkan buffer and offset the binding resolved to: two pools over one range show here)
};
std::mutex stats_bind_mu;
std::vector<StatsBind> stats_binds;
// (and the GPU addresses the small storage buffers of each dispatch hold: pointers its program may follow)
struct StatsPtr { uint64_t prog, in_buffer, value; };
std::vector<StatsPtr> stats_ptrs;
std::vector<StatsPtr> stats_ptrs2;   // (second level: in the pointer table's regions, covered by nothing the dispatch has)
// (RX_VK_DRAW_STATS_PROGS: those programs' uniform and storage buffers as the dispatch saw them, hex, once each)
std::vector<std::string> stats_dumps;
// (and as the GPU held them after the wanted draws: 32 slots of up to 1 MB each; StatsQuery::gpu_dump)
constexpr uint32_t kGpuDumpSlot = 1u << 20, kGpuDumpSlots = 32;
VkBuffer stats_gpu = VK_NULL_HANDLE;
VmaAllocation stats_gpu_mem = nullptr;
uint8_t* stats_gpu_map = nullptr;
struct GpuDumpRec { uint64_t prog, addr; uint32_t slot, bytes; int stage, index; };
std::vector<GpuDumpRec> stats_gpu_recs;
// (RX_VK_MISS_LOG=1: each program's slice of one host-visible buffer, its c0+0xff0 descriptor: the global memory
// accesses no binding held, counted, the first 63 addresses kept; translate_program.cpp, spirv_emit_context.cpp)
// (RX_VK_BLOCK_PROBE: 16 KB slices, the per-block entry counters at word 128 + block, emit_spirv.cpp Traverse)
// (2026-12-02, ENV_INIT: read lazily on first use, after main() calls load_longshot_env())
uint32_t miss_slice_bytes() { static const uint32_t v = getenv("RX_VK_BLOCK_PROBE") ? 16384u : 512u; return v; }
uint32_t miss_slice_count() { static const uint32_t v = getenv("RX_VK_BLOCK_PROBE") ? 1024u : 4096u; return v; }
VkBuffer miss_buf = VK_NULL_HANDLE;
VmaAllocation miss_mem = nullptr;
uint32_t* miss_map = nullptr;
std::mutex miss_mu;
std::unordered_map<uint64_t, uint32_t> miss_slot;   // program key -> slice
VkDescriptorBufferInfo miss_binding(uint64_t prog) {
    std::lock_guard lk(miss_mu);
    const uint32_t slice = miss_slice_bytes(), slices = miss_slice_count();
    if (!miss_buf) {
        void* m = nullptr;
        if (!create_buffer((uint64_t)slice * slices, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, miss_buf, miss_mem, &m))
            return {VK_NULL_HANDLE, 0, VK_WHOLE_SIZE};
        miss_map = (uint32_t*)m;
        std::memset(miss_map, 0, (size_t)slice * slices);
    }
    auto it = miss_slot.find(prog);
    if (it == miss_slot.end()) {
        if (miss_slot.size() >= slices) return {miss_buf, 0, slice};   // (full: all share the first)
        it = miss_slot.emplace(prog, (uint32_t)miss_slot.size()).first;
    }
    return {miss_buf, (VkDeviceSize)it->second * slice, slice};
}
/// (RX_VK_DRAW_STATS_PROGS) a stage's uniform and storage buffers as recorded, hex (first 1 KB each), once per program
void stats_dump_stage(uint64_t prog, const NvnState& s, int stage) {
    static std::mutex dm;
    static std::unordered_set<uint64_t> done;
    static int64_t done_frame = -1;   // (once per program per measured frame)
    {
        std::lock_guard lk(dm);
        const int64_t f = (int64_t)texture_frame_no();
        if (f != done_frame) done.clear(), done_frame = f;
        if (!done.insert(prog ^ ((uint64_t)stage << 56)).second) return;
    }
    const auto dump = [&](const char* kind, int slot, const nvn_p_bind_buf& b) {
        if (!b.addr || !b.size) return;
        // (uniform buffers whole up to 2 KB and with the stream's inline updates, ub_read: what the shader reads)
        const bool ubo = kind[0] == 'u';
        // (RX_VK_DUMP_LIVE=1: storage buffers as guest memory holds them now, not as submitted: what the CPU wrote since)
        static const bool live = env_on("RX_VK_DUMP_LIVE");
        const auto read = [&](uint64_t a, void* dst, uint64_t bytes) {
            return ubo ? ub_read(a, dst, bytes) : live ? host->gpu_read(a, dst, bytes) : memory_read_as_submitted(a, dst, bytes);
        };
        const uint64_t n = std::min<uint64_t>(b.size, ubo ? 0x800 : 0x400) & ~15ull;
        std::vector<uint32_t> w(n / 4);
        if (w.empty() || !read(b.addr, w.data(), n)) return;
        uint64_t nonzero = 0, total = 0;   // (over the whole binding, up to 16 MB: is anything in it at all)
        uint64_t first_nz = UINT64_MAX;    // (and where the data past the first 64 bytes starts, 64 words of it shown)
        std::vector<uint32_t> at_nz;
        {
            const uint64_t all = std::min<uint64_t>(b.size, 16ull << 20) & ~3ull;
            std::vector<uint32_t> big(all / 4);
            if (!big.empty() && read(b.addr, big.data(), all))
                for (size_t i = 0; i < big.size(); i++) {
                    nonzero += big[i] != 0, total++;
                    if (big[i] && i >= 16 && first_nz == UINT64_MAX) first_nz = i * 4;
                }
            if (first_nz != UINT64_MAX && first_nz >= 0x400)
                at_nz.assign(big.begin() + first_nz / 4, big.begin() + std::min<size_t>(big.size(), first_nz / 4 + 64));
        }
        std::string text;
        char line[240];
        snprintf(line, sizeof line, "%016llx s%d %s%d at %#llx size %#llx (game memory: %llu of %llu words non-zero; first past "
                 "+0x40 at %s%llx):\n", (unsigned long long)prog, stage, kind, slot, (unsigned long long)b.addr,
                 (unsigned long long)b.size, (unsigned long long)nonzero, (unsigned long long)total, first_nz == UINT64_MAX ? "none " : "+",
                 (unsigned long long)(first_nz == UINT64_MAX ? 0 : first_nz));
        text += line;
        for (size_t i = 0; i < w.size(); i += 4) {
            snprintf(line, sizeof line, "  +%03zx: %08x %08x %08x %08x\n", i * 4, w[i], w[i + 1], w[i + 2], w[i + 3]);
            text += line;
        }
        for (size_t i = 0; i + 4 <= at_nz.size(); i += 4) {
            snprintf(line, sizeof line, "  +%06llx: %08x %08x %08x %08x\n", (unsigned long long)(first_nz + i * 4), at_nz[i], at_nz[i + 1],
                     at_nz[i + 2], at_nz[i + 3]);
            text += line;
        }
        std::lock_guard bl(stats_bind_mu);
        if (stats_dumps.size() < 256) stats_dumps.push_back(text);
    };
    for (int i = 0; i < 16; i++) dump("ubo", i, s.ubo[stage][i]);
    for (int i = 0; i < 16; i++) dump("ssbo", i, s.ssbo[stage][i]);
}
bool stats_prog_wanted(uint64_t key) {
    static const std::vector<uint64_t> want = [] {
        std::vector<uint64_t> v;
        for (const char* q = getenv("RX_VK_DRAW_STATS_PROGS"); q && *q;) {
            char* end;
            const uint64_t k = strtoull(q, &end, 16);
            if (end == q) break;
            v.push_back(k);
            q = *end ? end + 1 : end;
        }
        return v;
    }();
    return std::find(want.begin(), want.end(), key) != want.end();
}
bool stats_frame_now();   // (below: the frame being measured is the current one)
/// (EvilOOT) RX_VK_SKIP_FILE=<file>: the draws of the programs listed in it (hex keys, comma or newline separated) left out,
/// the file read again whenever it changes (checked every 300 ms): a bisection in one run, from the scene being looked at
bool skip_live(uint64_t key) {
    static const char* path = getenv("RX_VK_SKIP_FILE");
    if (!path || !*path) return false;
    static std::mutex mu;
    static std::vector<uint64_t> keys;
    static std::atomic<int64_t> next_check{0};
    static int64_t last_size = -1, last_time = -1;
    const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    std::lock_guard lk(mu);
    if (now >= next_check.load(std::memory_order_relaxed)) {
        next_check.store(now + 300, std::memory_order_relaxed);
        // (size and write time, portably: the Linux build has no GetFileAttributesExA)
        std::error_code ec;
        const auto fsize = std::filesystem::file_size(path, ec);
        const auto ftime = ec ? std::filesystem::file_time_type{} : std::filesystem::last_write_time(path, ec);
        if (!ec) {
            const int64_t size = (int64_t)fsize;
            const int64_t time = (int64_t)ftime.time_since_epoch().count();
            if (size != last_size || time != last_time) {
                last_size = size, last_time = time;
                keys.clear();
                if (FILE* f = fopen(path, "rb")) {
                    std::string text;
                    char buf[4096];
                    for (size_t n; (n = fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, n);
                    fclose(f);
                    for (const char* q = text.c_str(); *q;) {
                        char* e;
                        const uint64_t k = strtoull(q, &e, 16);
                        if (e == q) { q++; continue; }
                        keys.push_back(k);
                        q = e;
                    }
                    std::sort(keys.begin(), keys.end());
                }
                logf("vk: RX_VK_SKIP_FILE: %zu programs left out now", keys.size());
            }
        } else if (!keys.empty()) {
            keys.clear(), last_size = last_time = -1;
        }
    }
    return std::binary_search(keys.begin(), keys.end(), key);
}
void stats_note_bind(uint64_t prog, int stage, uint64_t addr, uint64_t size, bool written, bool table, uint32_t cbuf = 0,
                     uint32_t off = 0, uint64_t raw = 0, uint64_t vkbuf = 0, uint64_t vkoff = 0) {
    if (!stats_frame_now()) return;
    std::lock_guard lk(stats_bind_mu);
    if (stats_binds.size() < 200000) stats_binds.push_back({prog, addr, size, stage, written, table, cbuf, off, raw, vkbuf, vkoff});
}

/// The recording being built (each recording thread's own)
thread_local VkCommandBuffer rec_cmd = VK_NULL_HANDLE;
thread_local uint64_t rec_value = 0;

// ---- per recording: a descriptor pool and an upload stream (reset when the recording is reused) ----
struct RecordingRes {
    VkDescriptorPool pool = VK_NULL_HANDLE;
    std::vector<VkDescriptorPool> extra;   // (pools added when the first ran out)
    // (HeyListen 6ed31109, RX_VK_DESC_POOL_KEEP) the extra pools are kept from one recording to the next, reset, not destroyed and made
    // again: extra_used of them are in use now (the one sets come from is the last of them, else `pool`), the rest idle; idle ones
    // unused for kExtraIdle recordings go (base PS5: at once while direct memory is under the texture reserve)
    size_t extra_used = 0;
    uint32_t extra_idle = 0;
    // (longshot #1158) what the recording took of its pools: sets, and descriptors by make_pool's types (ub, sb, cis, si, utb, stb):
    // the most a recording took is logged with the streams (base PS5, klog_52: 4619 extra pools made in one run: which type runs out)
    uint32_t pool_sets = 0, pool_descs[6] = {};
    // (the stream in use: the first, or one a recording that outgrew it was moved to. Descriptors written before the move hold
    // the old buffer's range, so the old ones stay until the slot's next recording, which the GPU's use of this one is done by)
    VkBuffer stream = VK_NULL_HANDLE;
    VmaAllocation stream_alloc = nullptr;
    uint8_t* mapped = nullptr;
    uint64_t used = 0, size = 0;
    struct Stream { VkBuffer buffer; VmaAllocation alloc; uint8_t* mapped; uint64_t size; };
    std::vector<Stream> streams;   // (the first, then the ones made on demand: kept for the slot's next recordings)
    size_t si = 0;                 // (the one in use)
    uint64_t before = 0;           // (what the recording used of the streams before this one)
    uint32_t idle = 0;             // (recordings of the slot that stayed in the first stream)
    // (flat (flat_map.h): an unordered_map put a malloc into every c1 upload kept, and a free into the next recording's clear)
    FlatMap<uintptr_t, std::pair<VkBuffer, uint64_t>> c1_at;   // (c1 of a stage, by the stage's address: uploaded once a recording)
    uint64_t ub_snap_epoch = 0;   // (this recording's number among all: its uniform copies in ub_snaps)
};
// (a recording's first stream: one for each of the kRecordings slots. RX_VK_STREAM_MB=<n>: that size, 2 by default; a recording
// that needs more is given a bigger stream for the rest of it (RX_VK_STREAM_GROW_OFF=1: draws are skipped instead, and the default
// is 24 MB as before); the most a recording used is logged: "the recording streams")
bool stream_grow_off() {
    static const bool off = env_on("RX_VK_STREAM_GROW_OFF");
    return off;
}
// (longshot #1158, 382a3d67) 1 MB, not 2: the most a recording held was 339-381 KB on PC, 572 KB on the base PS5 (klog_52); a recording
// that needs more still gets a bigger stream. 48 MB of host-visible memory given back. RX_VK_STREAM_MB=2: as before
// (2026-12-02, ENV_INIT: read lazily on first use, after main() calls load_longshot_env())
uint64_t stream_initial_bytes() {
    static const uint64_t v =
        (getenv("RX_VK_STREAM_MB") ? (uint64_t)std::max(1, atoi(getenv("RX_VK_STREAM_MB"))) : stream_grow_off() ? 24u : 1u) << 20;
    return v;
}
std::atomic<uint64_t> stream_peak{0}, stream_extra{0}, stream_grown{0};
std::atomic<uint64_t> pools_extra{0};   // (descriptor pools made because a recording's own ran out: make_pool)
std::atomic<uint64_t> pools_reused{0};  // (HeyListen 6ed31109: a kept extra pool taken again instead of a new one)
// (HeyListen 6ed31109, RX_VK_DESC_POOL_KEEP=0: the extra pools destroyed at each recording's start and made again where one runs out,
// as before.) A recording with more sets or descriptors than its pool holds made a pool (vkCreateDescriptorPool of 8192 sets / 32768
// descriptors: on RADV a buffer of ~4 MB made and mapped, on the base PS5 direct memory mapped and unmapped) in the middle of its
// draws, and destroyed it at the slot's next recording: 4619 times in klog_52. Kept, it is reset with the first (cheap) and found ready
bool desc_pool_keep() {
    static const bool v = !getenv("RX_VK_DESC_POOL_KEEP") || atoi(getenv("RX_VK_DESC_POOL_KEEP")) != 0;
    return v;
}
constexpr uint32_t kExtraIdle = 120;   // (recordings of a slot that did not need its idle extra pools before they are destroyed)
#ifdef __PROSPERO__
extern "C" uint64_t hos_ps5_direct_room(void);   // (host/ps5/win32_ps5.c: free direct memory now)
#endif
// (base PS5 guard for the kept pools: under the texture reserve the idle ones are not kept: memory first, as before the change)
bool desc_pool_short() {
#ifdef __PROSPERO__
    return hos_ps5_direct_room() < ps5_tex_reserve();
#else
    return false;
#endif
}
std::deque<RecordingRes> res;   // (a deque: a recording thread keeps its own in place while another is added)
thread_local RecordingRes* cur = nullptr;

VkDescriptorPool make_pool() {
    // (each recording's pool: 8192 sets of up to 32768 descriptors a type, for the programs with more descriptors than the push limit,
    // 24 or 48 pools at once, and the driver may keep host memory for all of that. A pool that runs out is followed by another of the same
    // size (cur->extra), so a smaller one is safe, and costs a pool made and destroyed per recording in a scene that needs more: the
    // streams' line counts those (pools_extra), which is what says how small is too small.
    // RX_VK_DESC_POOL_DIV=<n> (1..32): a n-th of both)
    static const uint32_t div = getenv("RX_VK_DESC_POOL_DIV") ? (uint32_t)std::clamp(atoi(getenv("RX_VK_DESC_POOL_DIV")), 1, 32) : 1;
    const VkDescriptorPoolSize sizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 32768 / div}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16384 / div},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 32768 / div}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4096 / div},
        {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 2048 / div}, {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 2048 / div}};
    VkDescriptorPoolCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    ci.maxSets = 8192 / div;
    ci.poolSizeCount = (uint32_t)std::size(sizes);
    ci.pPoolSizes = sizes;
    VkDescriptorPool p = VK_NULL_HANDLE;
    return vkCreateDescriptorPool(dev.device, &ci, nullptr, &p) == VK_SUCCESS ? p : VK_NULL_HANDLE;
}

constexpr VkBufferUsageFlags kStreamUse = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;   // (vertex too: a binding served from a copy, gpu_buffer_bind)
// Commit ownership only after the complete mapping and its container entry exist.
bool stream_insert(RecordingRes& r, size_t index, uint64_t bytes) {
    if (!bytes || index > r.streams.size()) return false;
    RecordingRes::Stream s{};
    s.size = bytes;
    void* mapped = nullptr;
    if (!create_buffer(bytes, kStreamUse, true, s.buffer, s.alloc, &mapped, true) || !s.buffer || !s.alloc || !mapped) {
        if (s.buffer || s.alloc) destroy_buffer(s.buffer, s.alloc);
        return false;
    }
    s.mapped = (uint8_t*)mapped;
    try {
        r.streams.insert(r.streams.begin() + (ptrdiff_t)index, s);
    } catch (const std::exception&) {
        destroy_buffer(s.buffer, s.alloc);
        return false;
    }
    return true;
}
/// The recording goes on in its next stream (made when the slot has none yet, twice the last one's size up to 32 MB, or the size asked)
bool stream_next(uint64_t need) {
    constexpr uint64_t mb = 1ull << 20;
    if (!cur || need > UINT64_MAX - (mb - 1)) return false;
    RecordingRes& r = *cur;
    if (r.si >= r.streams.size()) return false;
    if (r.si + 1 < r.streams.size() && r.streams[r.si + 1].size >= need) {
        r.si++;
    } else {
        if (stream_grow_off()) return false;
        const uint64_t bytes = std::max<uint64_t>((need + mb - 1) & ~(mb - 1), std::min<uint64_t>(r.size, 16ull << 20) * 2);
        const size_t next = r.si + 1;
        // Keep old bindings alive; a fitting bigger stream goes before smaller retained ones.
        if (!stream_insert(r, next, bytes)) return false;
        r.si = next;
        stream_extra += bytes, stream_grown++;
        static int logged;
        if (logged++ < 8)
            logf("vk: a recording needed more than its %llu MB stream: one of %llu MB made (%llu MB of them in all)",
                 (unsigned long long)(r.size >> 20), (unsigned long long)(bytes >> 20), (unsigned long long)(stream_extra.load() >> 20));
    }
    r.before += r.used;
    r.stream = r.streams[r.si].buffer, r.stream_alloc = r.streams[r.si].alloc, r.mapped = r.streams[r.si].mapped;
    r.size = r.streams[r.si].size, r.used = 0;
    return true;
}
/// Room for n bytes at align in the recording's stream, moving it to a bigger one when there is none (false: no room)
bool stream_reserve(uint64_t n, uint64_t align) {
    if (!cur || !cur->stream || !cur->mapped || !align || (align & (align - 1))) return false;
    if (cur->used <= cur->size) {
        const uint64_t padding = (0 - cur->used) & (align - 1);
        const uint64_t left = cur->size - cur->used;
        if (padding <= left && n <= left - padding) return true;
    }
    if (n > UINT64_MAX - align) return false;
    if (stream_next(n + align)) return true;
    static int logged;
    if (logged++ < 4) logf("vk: the recording's stream is full (%llu MB)", (unsigned long long)(cur->size >> 20));
    return false;
}
/// Space in the recording's stream (UINT64_MAX when there is none; the buffer is cur->stream and cur->mapped after the call)
uint64_t stream_alloc(uint64_t n, uint64_t align) {
    if (!stream_reserve(n, align)) return UINT64_MAX;
    const uint64_t at = (cur->used + align - 1) & ~(align - 1);
    cur->used = at + n;
    return at;
}

VkBuffer zero_buffer = VK_NULL_HANDLE;   // (attributes the program reads that no stream supplies; 64 KB of zeros)
VmaAllocation zero_alloc = nullptr;

// ---- NVN state to Vulkan ----
/// 3-component 8/16-bit vertex formats are not vertex formats everywhere: read 4 (the 4th past the attribute)
VkFormat supported_vertex_format(VkFormat f) {
    static std::mutex mu;   // (pipelines are built on workers)
    std::lock_guard lk(mu);
    static std::unordered_map<int, VkFormat> known;
    auto it = known.find((int)f);
    if (it != known.end()) return it->second;
    VkFormatProperties p{};
    vkGetPhysicalDeviceFormatProperties(dev.physical, f, &p);
    VkFormat out = f;
    if (!(p.bufferFeatures & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT)) {
        switch (f) {
        case VK_FORMAT_R8G8B8_UNORM: out = VK_FORMAT_R8G8B8A8_UNORM; break;
        case VK_FORMAT_R8G8B8_SNORM: out = VK_FORMAT_R8G8B8A8_SNORM; break;
        case VK_FORMAT_R8G8B8_UINT: out = VK_FORMAT_R8G8B8A8_UINT; break;
        case VK_FORMAT_R8G8B8_SINT: out = VK_FORMAT_R8G8B8A8_SINT; break;
        case VK_FORMAT_R8G8B8_USCALED: out = VK_FORMAT_R8G8B8A8_USCALED; break;
        case VK_FORMAT_R8G8B8_SSCALED: out = VK_FORMAT_R8G8B8A8_SSCALED; break;
        case VK_FORMAT_R16G16B16_SFLOAT: out = VK_FORMAT_R16G16B16A16_SFLOAT; break;
        case VK_FORMAT_R16G16B16_UNORM: out = VK_FORMAT_R16G16B16A16_UNORM; break;
        case VK_FORMAT_R16G16B16_SNORM: out = VK_FORMAT_R16G16B16A16_SNORM; break;
        case VK_FORMAT_R16G16B16_UINT: out = VK_FORMAT_R16G16B16A16_UINT; break;
        case VK_FORMAT_R16G16B16_SINT: out = VK_FORMAT_R16G16B16A16_SINT; break;
        case VK_FORMAT_R16G16B16_USCALED: out = VK_FORMAT_R16G16B16A16_USCALED; break;
        case VK_FORMAT_R16G16B16_SSCALED: out = VK_FORMAT_R16G16B16A16_SSCALED; break;
        default: break;
        }
    }
    known[(int)f] = out;
    return out;
}

// ---- pipeline layouts and pipelines ----
// (+ the guest page table's address, a task draw's first, and the fallback's two buffer addresses)
constexpr uint32_t kPushSize = Shader::Backend::SPIRV::MESH_FALLBACK_PUSH_END;

struct DescTemplate {
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorUpdateTemplate set_tpl = VK_NULL_HANDLE;
    VkDescriptorUpdateTemplate push_tpl[2]{};   // [0] graphics, [1] compute
    size_t data_bytes = 0;
    uint64_t sig = 0;   // (Longshot #2949 port: the entries' bindings, counts and types: desc_writes_sig must match it, below)
};
std::mutex desc_tpl_mu;
std::unordered_map<const Program*, DescTemplate> desc_tpl_map;
TLS_OBJECT(desc_tpl_cache, FlatMap<uintptr_t, DescTemplate>)

const DescTemplate* desc_template_for(const Program& p) {
    if (!p.layout) return nullptr;
    auto& cache = desc_tpl_cache();
    if (auto* slot = cache.find((uintptr_t)&p); slot && slot->second.layout == p.layout) return &slot->second;
    DescTemplate dt{};
    {
        std::lock_guard lk(desc_tpl_mu);
        const auto it = desc_tpl_map.find(&p);
        if (it == desc_tpl_map.end() || it->second.layout != p.layout) return nullptr;
        dt = it->second;
    }
    cache[(uintptr_t)&p] = dt;
    return &cache.find((uintptr_t)&p)->second;
}

void desc_template_destroy(const Program& p) {
    DescTemplate dt{};
    {
        std::lock_guard lk(desc_tpl_mu);
        const auto it = desc_tpl_map.find(&p);
        if (it == desc_tpl_map.end()) return;
        dt = it->second;
        desc_tpl_map.erase(it);
    }
    if (vkDestroyDescriptorUpdateTemplate) {
        if (dt.set_tpl) vkDestroyDescriptorUpdateTemplate(dev.device, dt.set_tpl, nullptr);
        for (const VkDescriptorUpdateTemplate t : dt.push_tpl)
            if (t) vkDestroyDescriptorUpdateTemplate(dev.device, t, nullptr);
    }
}

struct BorrowTplGuard {
    const Program& p;
    ~BorrowTplGuard() { desc_template_destroy(p); }
};

/// (Longshot #2949 port, 2026-12-06) The template's data is the writes' infos packed in turn (pack_template_data): right only
/// when the writes are the template's entries, binding by binding with their counts and types. A draw whose writes differ (a
/// path of ours that writes another set) is pushed the plain way: the signature of both, compared per draw
inline uint64_t desc_sig_step(uint64_t h, uint32_t binding, uint32_t count, uint32_t type) {
    h ^= ((uint64_t)binding << 40) ^ ((uint64_t)count << 8) ^ (uint64_t)type;
    return (h + 0x9e3779b97f4a7c15ull) * 0xff51afd7ed558ccdull;
}
size_t build_desc_template_entries(const std::vector<VkDescriptorSetLayoutBinding>& bindings,
                                   std::vector<VkDescriptorUpdateTemplateEntry>& entries) {
    entries.reserve(bindings.size());
    size_t offset = 0;
    for (const VkDescriptorSetLayoutBinding& b : bindings) {
        if (!b.descriptorCount) continue;
        size_t stride = 0;
        switch (b.descriptorType) {
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: stride = sizeof(VkDescriptorBufferInfo); break;
        case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
        case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
        case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
        case VK_DESCRIPTOR_TYPE_SAMPLER:
        case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: stride = sizeof(VkDescriptorImageInfo); break;
        case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
        case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: stride = sizeof(VkBufferView); break;
        default: break;
        }
        if (!stride) continue;
        entries.push_back({b.binding, 0, b.descriptorCount, b.descriptorType, offset, stride});
        offset += (size_t)b.descriptorCount * stride;
    }
    return offset;
}

void ensure_layout(Program& p) {
    if (p.layout) return;
    static std::mutex layout_mu;
    std::lock_guard layout_lk(layout_mu);
    if (p.layout) return;
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    uint64_t total = 0;   // (64-bit: a sum of 32-bit counts)
    auto add = [&](VkDescriptorType type, VkShaderStageFlags stage, const auto& descriptors) {
        for (const auto& d : descriptors) {
            bindings.push_back({(uint32_t)bindings.size(), type, d.count, stage, nullptr});
            p.binding_types.push_back(type);
            total += d.count;
        }
    };
    for (const Stage& st : p.stages) {   // (Eden's order, as the SPIR-V back end numbered them)
        add(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, st.vk_stage, st.info.constant_buffer_descriptors);
        add(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, st.vk_stage, st.info.storage_buffers_descriptors);
        add(VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, st.vk_stage, st.info.texture_buffer_descriptors);
        add(VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, st.vk_stage, st.info.image_buffer_descriptors);
        add(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, st.vk_stage, st.info.texture_descriptors);
        add(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, st.vk_stage, st.info.image_descriptors);
    }
    p.push = dev.push_descriptor && vkCmdPushDescriptorSetKHR && total <= dev.max_push_descriptors;
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    if (p.push) li.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    li.bindingCount = (uint32_t)bindings.size();
    li.pBindings = bindings.data();
    vkCreateDescriptorSetLayout(dev.device, &li, nullptr, &p.set_layout);
    VkShaderStageFlags stages = 0;
    for (const Stage& st : p.stages) stages |= st.vk_stage;
    const VkPushConstantRange range{stages, 0, kPushSize};
    VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pi.setLayoutCount = 1;
    pi.pSetLayouts = &p.set_layout;
    pi.pushConstantRangeCount = 1;
    pi.pPushConstantRanges = &range;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    vkCreatePipelineLayout(dev.device, &pi, nullptr, &layout);
    DescTemplate dt{};
    dt.layout = layout;
    std::vector<VkDescriptorUpdateTemplateEntry> entries;
    dt.data_bytes = build_desc_template_entries(bindings, entries);
    for (const VkDescriptorUpdateTemplateEntry& en : entries)
        dt.sig = desc_sig_step(dt.sig, en.dstBinding, en.descriptorCount, (uint32_t)en.descriptorType);
    if (!entries.empty() && vkCreateDescriptorUpdateTemplate) {
        if (!p.push && vkUpdateDescriptorSetWithTemplate) {
            VkDescriptorUpdateTemplateCreateInfo ti{VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO};
            ti.descriptorUpdateEntryCount = (uint32_t)entries.size();
            ti.pDescriptorUpdateEntries = entries.data();
            ti.templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET;
            ti.descriptorSetLayout = p.set_layout;
            vkCreateDescriptorUpdateTemplate(dev.device, &ti, nullptr, &dt.set_tpl);
        } else if (p.push && vkCmdPushDescriptorSetWithTemplateKHR) {
            auto make_push = [&](VkPipelineBindPoint bp, VkDescriptorUpdateTemplate& out) {
                VkDescriptorUpdateTemplateCreateInfo ti{VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO};
                ti.descriptorUpdateEntryCount = (uint32_t)entries.size();
                ti.pDescriptorUpdateEntries = entries.data();
                ti.templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_PUSH_DESCRIPTORS_KHR;
                ti.pipelineBindPoint = bp;
                ti.pipelineLayout = layout;
                ti.set = 0;
                vkCreateDescriptorUpdateTemplate(dev.device, &ti, nullptr, &out);
            };
            if (!p.compute) make_push(VK_PIPELINE_BIND_POINT_GRAPHICS, dt.push_tpl[0]);
            if (p.compute || p.fallback) make_push(VK_PIPELINE_BIND_POINT_COMPUTE, dt.push_tpl[1]);
        }
    }
    if (dt.set_tpl || dt.push_tpl[0] || dt.push_tpl[1]) {
        std::lock_guard lk(desc_tpl_mu);
        desc_tpl_map[&p] = dt;
    }
    p.push_stages = stages;
    for (const Stage& st : p.stages) p.uses_render_area |= st.info.uses_render_area;
    p.uses_push = p.uses_render_area;
    for (const Stage& st : p.stages) p.uses_push |= st.info.uses_rescaling_uniform;
    static const bool follow_graphics = !getenv("RX_VK_FOLLOW_GRAPHICS") || atoi(getenv("RX_VK_FOLLOW_GRAPHICS")) != 0;
    for (const Stage& st : p.stages)   // (the page table; EvilOOT: and graphics stages with RX_VK_FOLLOW_GRAPHICS)
        p.uses_push |= ((st.vk_stage & (VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT)) ||
                        follow_graphics) &&
                       st.info.uses_global_memory;
    for (const Stage& st : p.stages) p.uses_push |= (st.vk_stage & VK_SHADER_STAGE_TASK_BIT_EXT) != 0;   // (its first workgroup)
    if (p.fallback) p.uses_push = true;   // (its records' and payloads' addresses)
    std::atomic_thread_fence(std::memory_order_release);   // (the layout last: a thread that sees it sees the rest)
    p.layout = layout;
}

// ---- the pipeline cache, on disk ----
VkPipelineCache pcache = VK_NULL_HANDLE;
std::string pcache_path;
/// (longshot) What the last save on this thread did: a forced save runs on its caller's thread, which reads it (precompile_save.h)
thread_local precompile_save::Outcome pcache_save_outcome;

// ---- (PK1, 2026-11-25) The pipeline pack: each program's graphics pipelines in a pipeline cache of its own, packed into one file ----
// With the shipped pipeline list the pipeline cache held 38,390 graphics pipelines: 454 MB, read whole at every start and kept by
// the driver for the whole run, which left the console's textures short of memory (24.log: 13 emergencies, 61 textures made small;
// RX_VK_PCACHE_LOAD=0 gave the memory back and cost 1-2% of the frames, 25.log). Here the preparation's warm pass builds each
// program's noted pipelines into a cache of that program alone and packs its data into cache/longshot_vk_pipelines.pack, with an
// index (key -> place, size, how many notes it was built for) in longshot_vk_pipelines.pack.idx. In play, a graphics pipeline of a
// program in the pack is asked of that program's own cache, read in with one read when the thread first needs it and kept until the
// thread asks for another program's (a lease, pack_start_cache): what stays in memory is the index and one small cache a thread,
// not every pipeline. The compute pipelines, the stage libraries and the play files stay in the pipeline cache, as before.
// RX_VK_PIPELINE_PACK=1: on (the preparation builds the pack, play uses it). A pack made for another translator or driver is not
// read. A program the pack has no part for is asked of the pipeline cache, as before
namespace pack {
constexpr char kMagic[8] = {'H', 'K', 'P', 'A', 'C', 'K', '0', '1'};
struct Head {
    char magic[8];
    uint64_t stamp;
    uint8_t uuid[VK_UUID_SIZE];
    uint32_t vendor, device;
};
struct Rec {   // (the record's head in the pack, before its data; an index entry is the same with the data's place)
    uint64_t key, size;
    uint32_t notes, pad;
};
struct Entry {
    uint64_t at = 0, size = 0;
    uint32_t notes = 0;
};
std::mutex mu;   // (the index, the held records and the files)
std::unordered_map<uint64_t, Entry> index;
std::vector<uint8_t> held;   // (records not written yet: a preparation's, written 8 MB at a time with one write call)
FILE* out = nullptr;
FILE* in = nullptr;
int64_t end = -1;            // (where the next record goes)
int64_t written_end = -1;    // (what of the file is on the disk; a read past it flushes first)
bool opened = false, usable = false;
bool on() {
    // (on by default since 1.2.0: RX_VK_PIPELINE_PACK=0 goes back to the one pipeline cache)
    static const bool v = [] { const char* e = getenv("RX_VK_PIPELINE_PACK"); return e ? !env_value_off(e) : true; }();
    return v;
}
std::string path() { return cache_path("longshot_vk_pipelines.pack"); }
std::string idx_path() { return path() + ".idx"; }
Head head_now() {
    Head h{};
    std::memcpy(h.magic, kMagic, 8);
    h.stamp = program_cache_stamp();
    std::memcpy(h.uuid, dev.props.pipelineCacheUUID, VK_UUID_SIZE);
    h.vendor = dev.props.vendorID, h.device = dev.props.deviceID;
    return h;
}
/// (mu held) bytes onto a stream's end with as few write calls as the system takes (the console: one), then flushed
void put(FILE* f, const void* data, size_t n) {
    if (!f || !n) return;
    size_t off = 0;
    fflush(f);
#ifdef __PROSPERO__
    static const bool stdio = getenv("RX_VK_DISK_STDIO") && atoi(getenv("RX_VK_DISK_STDIO")) != 0;   // (PW1's switch)
    const int fd = fileno(f);
    while (!stdio && off < n) {
        const ssize_t w = ::write(fd, (const uint8_t*)data + off, n - off);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) break;
        off += (size_t)w;
    }
#endif
    if (off < n) fwrite((const uint8_t*)data + off, 1, n - off, f);
    fflush(f);
}
void flush_locked() {
    if (held.empty()) return;
    put(out, held.data(), held.size());
    written_end += (int64_t)held.size();
    held.clear();
}
/// (mu held) the index file written whole (small: 32 bytes a program)
void index_write_locked() {
    std::vector<uint8_t> o;
    const Head h = head_now();
    o.insert(o.end(), (const uint8_t*)&h, (const uint8_t*)&h + sizeof h);
    for (const auto& [key, e] : index) {
        const Rec r{key, e.size, e.notes, 0};
        o.insert(o.end(), (const uint8_t*)&r, (const uint8_t*)&r + sizeof r);
        o.insert(o.end(), (const uint8_t*)&e.at, (const uint8_t*)&e.at + 8);
    }
    const std::string tmp = idx_path() + ".tmp";
    if (FILE* f = fopen(tmp.c_str(), "wb")) {
        put(f, o.data(), o.size());
        fclose(f);
        MoveFileExA(tmp.c_str(), idx_path().c_str(), MOVEFILE_REPLACE_EXISTING);
    }
}
/// The pack opened once (needs the device: its stamp and the driver's cache UUID): its index read in, the file opened to read and
/// to add to. A pack of another stamp or driver is started over. Returns whether it has anything for play
bool open() {
    std::lock_guard lk(mu);
    if (opened) return usable;
    opened = true;
    if (!on()) return false;
    const Head now = head_now();
    bool good = false;
    if (FILE* f = fopen(idx_path().c_str(), "rb")) {
        Head h{};
        if (fread(&h, sizeof h, 1, f) == 1 && !memcmp(&h, &now, sizeof h)) {
            good = true;
            Rec r;
            uint64_t at = 0;
            while (fread(&r, sizeof r, 1, f) == 1 && fread(&at, 8, 1, f) == 1) index[r.key] = Entry{at, r.size, r.notes};
        }
        fclose(f);
    }
    std::error_code ec;
    const auto size = std::filesystem::file_size(path(), ec);
    if (good && (ec || size < sizeof(Head))) good = false, index.clear();
    if (good) {
        for (auto it = index.begin(); it != index.end();)   // (an entry past the file's end: the file was cut, the entry goes)
            it = it->second.at + it->second.size > (uint64_t)size ? index.erase(it) : std::next(it);
        out = fopen(path().c_str(), "ab");
        end = written_end = (int64_t)size;
    } else {
        index.clear();
        out = fopen(path().c_str(), "wb");
        if (out) put(out, &now, sizeof now);
        end = written_end = (int64_t)sizeof now;
        remove(idx_path().c_str());
    }
    in = out ? fopen(path().c_str(), "rb") : nullptr;
    usable = in != nullptr && !index.empty();
    logf("vk: pipeline pack (RX_VK_PIPELINE_PACK): %zu programs' graphics pipelines in %s (%lld MB)%s", index.size(),
         path().c_str(), (long long)(end >> 20), good ? "" : ", started over (none, or another translator's or driver's)");
    return usable;
}
bool has_any() {
    if (!open()) return false;
    std::lock_guard lk(mu);
    return !index.empty();
}
/// The notes a program's part was built for (0: none in the pack)
uint32_t notes_of(uint64_t key) {
    std::lock_guard lk(mu);
    const auto it = index.find(key);
    return it == index.end() ? 0 : it->second.notes;
}
bool read(uint64_t key, std::vector<uint8_t>& data) {
    Entry e;
    {
        std::lock_guard lk(mu);
        const auto it = index.find(key);
        if (it == index.end() || !in) return false;
        e = it->second;
        if ((int64_t)(e.at + e.size) > written_end) flush_locked();   // (a part this run made, still held)
    }
    data.resize((size_t)e.size);
#ifdef __PROSPERO__
    size_t got = 0;
    const int fd = fileno(in);
    while (got < e.size) {
        const ssize_t r = ::pread(fd, data.data() + got, e.size - got, (off_t)(e.at + got));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        got += (size_t)r;
    }
    return got == e.size;
#else
    std::lock_guard lk(mu);
    return _fseeki64(in, (int64_t)e.at, SEEK_SET) == 0 && fread(data.data(), 1, data.size(), in) == data.size();
#endif
}
/// A program's part, built: its cache's data onto the pack, the index told (written out at index_save)
void add(uint64_t key, VkPipelineCache cache, uint32_t notes) {
    size_t n = 0;
    if (vkGetPipelineCacheData(dev.device, cache, &n, nullptr) != VK_SUCCESS || !n) return;
    std::vector<uint8_t> data(n);
    if (vkGetPipelineCacheData(dev.device, cache, &n, data.data()) != VK_SUCCESS) return;
    data.resize(n);
    std::lock_guard lk(mu);
    if (!out) return;
    const Rec r{key, (uint64_t)n, notes, 0};
    held.insert(held.end(), (const uint8_t*)&r, (const uint8_t*)&r + sizeof r);
    const uint64_t at = (uint64_t)end + sizeof r;
    held.insert(held.end(), data.begin(), data.end());
    end += (int64_t)(sizeof r + n);
    index[key] = Entry{at, (uint64_t)n, notes};
    if (held.size() >= (8u << 20)) flush_locked();
}
void save() {
    std::lock_guard lk(mu);
    if (!out) return;
    flush_locked();
    index_write_locked();
}
}  // namespace pack
// (PK1) the program whose graphics pipeline build_graphics is making (play: its part of the pack is leased), and the program's own
// cache a preparation is filling (precompile_warm)
thread_local uint64_t pack_prog = 0;
thread_local VkPipelineCache pack_build_cache = VK_NULL_HANDLE;
/// (PK1) The cache a graphics pipeline of pack_prog is asked of in play: that program's part of the pack, kept for the thread until it
/// asks for another program's; pcache where the pack has none
VkPipelineCache pack_start_cache() {
    // (2026-12-03, PK_LRU) Keep an 8-entry thread-local LRU of leased per-program pack caches (~240 KB/thread)
    // instead of 1 entry so alternating between shadow/color/UI/mesh programs hits RAM instead of re-reading from disk.
    static constexpr int kSlots = 8;
    struct Lease {
        uint64_t key = 0;
        VkPipelineCache cache = VK_NULL_HANDLE;
        uint64_t tick = 0;
    };
    static thread_local Lease slots[kSlots];
    static thread_local uint64_t clock = 0;
    if (!pack_prog || !pack::on() || !pack::has_any()) return pcache;
    for (int i = 0; i < kSlots; i++) {
        if (slots[i].key == pack_prog) {
            slots[i].tick = ++clock;
            return slots[i].cache ? slots[i].cache : pcache;
        }
    }
    int victim = 0;
    for (int i = 1; i < kSlots; i++)
        if (slots[i].tick < slots[victim].tick) victim = i;
    Lease& lease = slots[victim];
    if (lease.cache) vkDestroyPipelineCache(dev.device, lease.cache, nullptr), lease.cache = VK_NULL_HANDLE;
    lease.key = pack_prog;
    lease.tick = ++clock;
    static thread_local std::vector<uint8_t> data;
    const auto t0 = std::chrono::steady_clock::now();
    if (!pack::read(pack_prog, data)) return pcache;
    VkPipelineCacheCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    ci.initialDataSize = data.size(), ci.pInitialData = data.data();
    if (vkCreatePipelineCache(dev.device, &ci, nullptr, &lease.cache) != VK_SUCCESS) lease.cache = VK_NULL_HANDLE;
    // (how much the leases cost: a part read and its cache made, every 1,000)
    static std::atomic<int64_t> leased{0}, lease_ns{0}, lease_bytes{0};
    lease_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count(),
                       std::memory_order_relaxed);
    lease_bytes.fetch_add((int64_t)data.size(), std::memory_order_relaxed);
    if (const int64_t n = leased.fetch_add(1, std::memory_order_relaxed) + 1; n % 1000 == 0)
        logf("vk: pipeline pack: %lld programs' parts read in (%.1f MB, %.1f ms each on average)", (long long)n,
             lease_bytes.load() / 1048576.0, lease_ns.load() / 1e6 / (double)n);
    return lease.cache ? lease.cache : pcache;
}
std::atomic<int64_t> pcache_built_since_save{0};
// (longshot) The size of the cache's data when it was last read or written. The count above takes in every pipeline made
// with the cache, the ones it already held too: the precompile's ~13,000 at each start, all found in the cache, made the
// first check in play (present 300) write the whole cache again, 1.1 GB, at every start, the file the same 1146 MB each
// time. On a SATA SSD that write took 4-10 s and left the disk's reads slow (10-450 ms) for the minutes after, the game's
// own reads too. A save asks the driver the data's size first (no data is copied for that) and writes only a different
// size: data the cache took in since. The pipeline creation feedback cannot tell the new ones apart: NVIDIA's driver reports
// most precompiled pipelines as not found in the app's cache (~460 of ~12,900 here), which it then serves from its own.
std::atomic<size_t> pcache_saved_size{0};
bool pcache_no_save = false;   // (RX_VK_PCACHE_LOAD=0: pcache_init)
/// A pipeline cache file's data, or nothing when it cannot be read or was made by another device or driver
PipelineCacheFile pcache_file_read(const std::string& path) {
    return PipelineCacheFile::read(path, [](const uint8_t* head, uint64_t size) {
        uint32_t head_size = 0, version = 0, vendor = 0, device = 0;
        std::memcpy(&head_size, head, 4);
        std::memcpy(&version, head + 4, 4);
        std::memcpy(&vendor, head + 8, 4);
        std::memcpy(&device, head + 12, 4);
        return head_size >= 32 && head_size <= size && version == VK_PIPELINE_CACHE_HEADER_VERSION_ONE &&
               vendor == dev.props.vendorID && device == dev.props.deviceID &&
               !std::memcmp(head + 16, dev.props.pipelineCacheUUID, VK_UUID_SIZE);
    });
}
std::string pcache_dir;

// (longshot) Intel's Windows driver faults in vkGetPipelineCacheData (igvk64.dll+0x79ddf3, an access violation) when it fetches
// a cache's data while other threads build pipelines with that cache: the game closes with no message
// (https://github.com/NotRexed/Hookshot/issues/999: the Arc 140V, and 4 runs of 6 on a Core Ultra 7 155H, driver 101.9175).
// Vulkan allows it; on Intel the fetches and the builds take turns: a build holds this shared, a fetch alone.
// The fetch holds it around the vkGetPipelineCacheData calls only, never across a file's write nor across a wait for the
// builds (play_cache_save's wait for a generation's users: a builder counted in there may be between two of its builds, waiting
// for this lock, and would never count itself out). The background save does not queue behind the builds: it tries a while,
// then leaves the save to the next one; after kFetchPutOffs saves put off in a row it queues, for a bounded time. With the lock
// on, the window's close waits a bounded time too: a build stuck in the driver costs the play file, not the close. With it off,
// every wait is as before (a build on AMD's Windows driver can take 5-13 s: the close waits for it rather than lose the file).
// RX_VK_PCACHE_FETCH_LOCK=0: off, =1: on any GPU
std::shared_timed_mutex pcache_fetch_mu;
bool pcache_fetch_lock_on() {
    static const bool on = [] {
        const char* e = getenv("RX_VK_PCACHE_FETCH_LOCK");
#ifdef _WIN32
        return e ? env_on("RX_VK_PCACHE_FETCH_LOCK") : dev.props.vendorID == 0x8086;
#else
        return e && env_on("RX_VK_PCACHE_FETCH_LOCK");
#endif
    }();
    return on;
}
/// (issue 496) compute pipelines built one at a time, on a thread of their own (jobs_push_serial): Intel's by default.
/// RX_VK_COMPUTE_SERIAL=1 or 0 says so on any GPU
bool serial_builds_on() {
    static const bool on = getenv("RX_VK_COMPUTE_SERIAL") ? getenv("RX_VK_COMPUTE_SERIAL")[0] == '1' : dev.props.vendorID == 0x8086;
    return on;
}
thread_local int pcache_fetch_depth = 0;   // (a fetch inside a fetch on the same thread: pcache_saved_now's save)
constexpr int kFetchPollMs = 2000;    // (the background save's patience, polled)
constexpr int kFetchPutOffs = 3;      // (saves put off in a row before the next one queues)
constexpr int kFetchQueueMs = 10000;  // (how long a queued fetch waits: the window's close, a save put off kFetchPutOffs times)
/// A fetch of a pipeline cache's data, the builds held off while it lasts (held() says whether it was had).
/// wait_ms < 0: waits until the builds under way are done. queue: waits in the lock, as a writer (new builds wait behind it), at
/// most wait_ms; not queue: polled for wait_ms, had only at a moment no build is under way (a writer waiting in the lock would
/// stall the builds behind it, the replay thread's draw-time asks among them)
struct PcacheFetch {
    bool owns = false, outer = true;
    explicit PcacheFetch(int wait_ms, bool queue = true) {
        if (!pcache_fetch_lock_on()) return;
        if (pcache_fetch_depth > 0) {
            outer = false, pcache_fetch_depth++;
            return;
        }
        if (wait_ms < 0) pcache_fetch_mu.lock(), owns = true;
        else if (queue) owns = pcache_fetch_mu.try_lock_for(std::chrono::milliseconds(wait_ms));
        else
            for (const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(wait_ms);
                 !(owns = pcache_fetch_mu.try_lock()) && std::chrono::steady_clock::now() < until;)
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
        if (owns) pcache_fetch_depth = 1;
    }
    ~PcacheFetch() {
        if (!outer) pcache_fetch_depth--;
        else if (owns) pcache_fetch_depth = 0, pcache_fetch_mu.unlock();
    }
    bool held() const { return !pcache_fetch_lock_on() || !outer || owns; }
};
/// A pipeline built with a cache, while no fetch of one is under way (PcacheFetch)
struct PcacheUse {
    bool on = false;
    explicit PcacheUse(VkPipelineCache cache) : on(cache && pcache_fetch_lock_on() && pcache_fetch_depth == 0) {
        if (on) pcache_fetch_mu.lock_shared();
    }
    ~PcacheUse() {
        if (on) pcache_fetch_mu.unlock_shared();
    }
};

// ---- (longshot) What play makes goes into a cache of its own, one per save ----
// pcache takes what the start-up builds and is then left as it was read. Every save in play wrote it whole again for what play had
// added: NVIDIA's driver copies into the cache a pipeline is made with each pipeline it takes from its own disk cache, so a first
// visit grew it at each new pipeline, and the save every 32 of them wrote 0.5-1.2 GB to add a few MB (497-539 MB written six times
// in a 4-minute walk, 1.4-3.2 s each, 3 GB in all to keep 42 MB). In play a pipeline goes into the generation's own cache (or comes
// from pcache, create_cached), and a save writes that generation alone, to longshot_vk_pipelines_play_<n>.bin, while play goes on into
// a new one. The next start merges those files into pcache as it reads it; at kPlayFilesKept of them they are written into
// longshot_vk_pipelines.bin there, once, and removed. RX_VK_PLAY_CACHE=0: everything into pcache, as before
struct PlayCache {
    VkPipelineCache cache = VK_NULL_HANDLE;
    std::atomic<int> users{0};       // (pipelines being made with it now)
    std::atomic<int64_t> built{0};   // (pipelines put into it)
    // (of play's pipelines while it was the generation: from the driver's own cache, compiled, from pcache)
    std::atomic<int64_t> from_driver{0}, compiled{0}, from_start{0};
};
std::atomic<PlayCache*> play_cache{nullptr};   // (null before play, and without pipelineCreationCacheControl)
uint32_t play_seq = 0;                         // (the highest play file number read or written)
constexpr size_t kPlayFilesKept = 16;
std::string play_path(uint32_t n) {
    return pcache_dir + "longshot_vk_pipelines_play_" + std::to_string(n) + ".bin";
}
/// A cache's data written whole to path, through a .tmp moved over it: its size, 0 when it is not in place (also when the
/// fetch lock was not had within wait_ms, PcacheFetch: the file's write is outside it)
size_t play_file_write(VkPipelineCache cache, const std::string& path, int wait_ms = -1, bool queue = true) {
    size_t n = 0;
#ifdef __PROSPERO__
    // (PS5: as pipeline_cache_save writes mkw_vk_pipelines.bin there, a heap copy to a .tmp and a rename. PipelineCacheFile's
    // temporary (mkstemp, flock, fsync) never published on the console: three runs' play files, minutes of compiles each, all
    // lost, with no line to say so)
    {
        std::vector<uint8_t> data;
        {   // (the fetch lock, as below)
            PcacheFetch fetch(wait_ms, queue);
            if (!fetch.held() || vkGetPipelineCacheData(dev.device, cache, &n, nullptr) != VK_SUCCESS || !n) return 0;
            data.resize(n);
            if (vkGetPipelineCacheData(dev.device, cache, &n, data.data()) != VK_SUCCESS) return 0;
        }
        const std::string tmp = path + ".tmp";
        FILE* f = fopen(tmp.c_str(), "wb");
        if (!f) {
            logf("vk: pipeline cache: %s could not be made (errno %d)", tmp.c_str(), errno);
            return 0;
        }
        const bool ok = fwrite(data.data(), 1, n, f) == n;
        fclose(f);
        if (!ok || !MoveFileExA(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING)) {
            logf("vk: pipeline cache: %s not written (errno %d)", path.c_str(), errno);
            return 0;
        }
        return n;
    }
#else
    {
        PcacheFetch fetch(wait_ms, queue);
        if (!fetch.held() || vkGetPipelineCacheData(dev.device, cache, &n, nullptr) != VK_SUCCESS || !n) return 0;
    }
    auto data = PipelineCacheFile::writable(path, n);
    if (data.empty()) return 0;
    {   // (a cache grown since its size was asked does not fit: not written, tried again at the next save)
        PcacheFetch fetch(wait_ms, queue);
        if (!fetch.held() || vkGetPipelineCacheData(dev.device, cache, &n, data.data()) != VK_SUCCESS) return 0;
    }
    return data.publish(n) ? n : 0;
#endif
}
/// (pcache_init, before any other thread has pcache) the play files the last starts wrote, merged into pcache; at kPlayFilesKept
/// of them pcache is written into its file and they are removed. A file of another driver is of no use: removed. The number merged
size_t play_files_merge() {
    std::vector<std::string> merged;
    size_t merged_kb = 0;
    std::error_code ec;
    static const std::string pre = "longshot_vk_pipelines_play_", suf = ".bin";
    for (const auto& e : std::filesystem::directory_iterator(pcache_dir, ec)) {
        const std::string name = e.path().filename().string();
        if (name.size() <= pre.size() + suf.size() || name.compare(0, pre.size(), pre) ||
            name.compare(name.size() - suf.size(), suf.size(), suf))
            continue;
        const std::string num = name.substr(pre.size(), name.size() - pre.size() - suf.size());
        if (num.size() > 9 || num.find_first_not_of("0123456789") != std::string::npos) continue;
        play_seq = std::max(play_seq, (uint32_t)std::stoul(num));
        const std::string path = e.path().string();
        auto part = pcache_file_read(path);
        VkPipelineCache tmp = VK_NULL_HANDLE;
        VkPipelineCacheCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        ci.initialDataSize = part.size(), ci.pInitialData = part.data();
        if (part.empty()) {
            if (part.rejected()) remove(path.c_str()); // Only a proven incompatible header can discard a generation.
            continue;
        }
        if (vkCreatePipelineCache(dev.device, &ci, nullptr, &tmp) != VK_SUCCESS) {
            if (part.reset()) remove(path.c_str()); // Release a mapped Windows view before removing rejected bytes.
            continue;
        }
        if (vkMergePipelineCaches(dev.device, pcache, 1, &tmp) == VK_SUCCESS) merged.push_back(path), merged_kb += part.size() >> 10;
        vkDestroyPipelineCache(dev.device, tmp, nullptr);
    }
    if (!merged.empty()) logf("vk: pipeline cache: %zu play files merged (%zu KB)", merged.size(), merged_kb);
    if (merged.size() >= kPlayFilesKept) {   // (into the one file, here at the start, and out of the play files)
        if (const size_t wrote = play_file_write(pcache, pcache_path)) {
            for (const std::string& path : merged) remove(path.c_str());
            logf("vk: pipeline cache: the play files written into it (%zu KB)", wrote >> 10);
        }
    }
    return merged.size();
}
PlayCache* play_cache_make() {
    auto* g = new PlayCache;   // (never freed: a thread that read the pointer before a save took it may still count itself in)
    VkPipelineCacheCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    if (vkCreatePipelineCache(dev.device, &ci, nullptr, &g->cache) != VK_SUCCESS) {
        delete g;   // (never published)
        return nullptr;
    }
    return g;
}
/// (the start-up done, vk_main's start) play begins: what is made from now on goes into the play generations
void play_cache_begin() {
    static const bool off = getenv("RX_VK_PLAY_CACHE") && atoi(getenv("RX_VK_PLAY_CACHE")) == 0;
    if (pcache_no_save || off || !pcache || !dev.vk13.pipelineCreationCacheControl || play_cache.load()) return;
    if (PlayCache* g = play_cache_make()) {
        play_cache.store(g);
        logf("vk: pipeline cache: what play makes goes into play files (RX_VK_PLAY_CACHE=0: into the one cache)");
    }
}
void predicted_use_log();   // (below, with the predicted pipelines)
/// (pipeline_cache_save's thread, or the window's close) play's generation taken away once nothing is being made with it, a new one
/// in its place, and written alone. One not written is kept and tried again at the next save. wait_ms and queue: the fetch lock's
/// (PcacheFetch), which is never held across the wait for a generation's users. With the fetch lock on, a bounded save (the
/// window's close, the background save's poll) waits for the users that long too: a build stuck in the driver leaves its
/// generation for a next save, and neither the save nor a close behind it (mu) hangs. With the lock off the users are waited
/// for as before. The close's worst case: wait_ms for the users, then wait_ms for each of play_file_write's two fetches
void play_cache_save(int wait_ms = -1, bool queue = true) {
    static std::mutex mu;   // (a save's thread and the window's close, pipeline_cache_close)
    std::lock_guard lk(mu);
    static std::vector<PlayCache*> unsaved;
    if (PlayCache* g = play_cache.load(); g && g->built.load()) {
        unsaved.reserve(unsaved.size() + 1);   // (before it is taken away: it cannot then be lost to a failed allocation)
        if (PlayCache* next = play_cache_make()) {
            play_cache.store(next);
            unsaved.push_back(g);
        }
    }
    const bool bounded = pcache_fetch_lock_on() && wait_ms >= 0;   // (queue or not: a polled save holds mu too)
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(bounded ? wait_ms : 0);
    for (auto it = unsaved.begin(); it != unsaved.end();) {
        PlayCache* old = *it;
        // (written once nothing is being made with it)
        while (old->users.load() && (!bounded || std::chrono::steady_clock::now() < until)) Sleep(1);
        if (old->users.load()) {
            static std::atomic<int> told{0};
            if (told++ < 4) logf("vk: pipeline cache: a play file not written yet: a pipeline was still being built in it");
            ++it;
            continue;
        }
        if (const size_t wrote = play_file_write(old->cache, play_path(play_seq + 1), wait_ms, queue)) {
            play_seq++;
            logf("vk: pipeline cache: play file %u saved (%zu KB): %lld pipelines, %lld from the driver's cache, %lld compiled; %lld "
                 "more from the start's cache",
                 play_seq, wrote >> 10, (long long)old->built.load(), (long long)old->from_driver.load(), (long long)old->compiled.load(),
                 (long long)old->from_start.load());
            predicted_use_log();
            vkDestroyPipelineCache(dev.device, old->cache, nullptr);
            old->cache = VK_NULL_HANDLE;
            it = unsaved.erase(it);
        } else {
            ++it;
        }
    }
}
/// Before play, a pipeline made with pcache. In play pcache is left as it was read: asked of it first, a pipeline new to it would
/// grow it all the same (NVIDIA copies in what it takes from its own cache). Asked without compiling
/// (VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT), in this order:
///  1. the generation's cache: one the driver has in its own cache comes back, copied into the generation;
///  2. pcache: one it holds comes back from it (the computes the prepare warmed, on a driver without a cache of its own);
///  3. else it is compiled, into the generation's cache.
/// One the caller already asks without compiling (a dispatch's compute pipeline) takes steps 1 and 2 alone: asked of pcache
/// first it too would grow it in play, NVIDIA answering from its own cache.
/// A stage library asked without compiling is the exception: pcache first, then the generation, never compiled. A draw waits
/// for it on the replay thread, and pcache is where the prepare's warm pass put the stage libraries: found there the ask is an
/// in-memory hit, while asked of the empty generation first every one came from the driver's disk cache, about five times as
/// slow (a 10-minute first visit on an RTX 4070 Ti SUPER: 7.3 s of links against 1.3 s, 2.2 ms a pipeline against 0.4).
/// pcache grows by it only for a library the warm pass did not leave there (a folder prepared before the warm pass), and
/// only in memory: it is not written in play for that (pipeline_cache_save) until it has grown 64 MB.
/// RX_VK_PLAY_ASK_START_FIRST=0: the generation first for the libraries too, as before
/// The load when the game makes a program (vk_programs.cpp) asks the same way as a stage library, and for the same reason: what
/// it asks for is what the prepare built into pcache, an in-memory hit there; asked of the generation first, each would come
/// from the driver's disk cache and be copied into the generation, and a session's play files would hold every pipeline again
thread_local bool ask_start_first = false;
template <class CI>
VkResult create_cached(VkResult (*create)(VkPipelineCache, const CI*, VkPipeline*), const CI* ci, VkPipeline* pl) {
    // (PK1: a graphics pipeline of a program in the pipeline pack is asked of that program's part, not of pcache)
    // (2026-12-03, PK_START_FIRST) When pack_start_cache() returned a leased per-program pack cache (start != pcache),
    // ask it FIRST before empty g->cache: otherwise RADV misses g->cache, falls back to its slower on-disk shader cache,
    // wastes the pack lease we just loaded, and bloats play files with duplicate pipelines (104.log: 35+ MB / 1930 dups).
    // A leased pack cache is never saved to disk, so asking it first never grows pcache. RX_VK_PACK_START_FIRST=0: as before.
    VkPipelineCache start = pcache;
    bool pack_hit_first = false;
    if constexpr (std::is_same_v<CI, VkGraphicsPipelineCreateInfo>) {
        static const bool pack_first = !getenv("RX_VK_PACK_START_FIRST") || atoi(getenv("RX_VK_PACK_START_FIRST")) != 0;
        start = pack_start_cache();
        pack_hit_first = pack_first && start != pcache;
    }
    PlayCache* g = play_cache.load();
    if (!g) return create(start, ci, pl);
    const bool ask_only = (ci->flags & VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT) != 0;
    // (counted in before it is used: a save takes the generation away only once its count is back to 0)
    for (;;) {
        g = play_cache.load();
        g->users.fetch_add(1);
        if (play_cache.load() == g) break;
        g->users.fetch_sub(1);
    }
    CI ask = *ci;
    ask.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
    static const bool start_first = !getenv("RX_VK_PLAY_ASK_START_FIRST") || atoi(getenv("RX_VK_PLAY_ASK_START_FIRST")) != 0;
    if (pack_hit_first || (ask_only && (((ci->flags & VK_PIPELINE_CREATE_LIBRARY_BIT_KHR) && start_first) || ask_start_first))) {
        VkResult r = create(start, &ask, pl);
        // (the census counts what a draw or dispatch asked for; what the load at create asks for is counted there)
        if (r == VK_SUCCESS) {
            g->from_start.fetch_add(1), census.play_from_start += !ask_start_first, use_counters.made_how = 2;
        } else if (r == VK_PIPELINE_COMPILE_REQUIRED) {
            *pl = VK_NULL_HANDLE;
            r = create(g->cache, &ask, pl);   // (one play compiled into this generation or the driver's cache)
            if (r == VK_SUCCESS) {
                g->built.fetch_add(1), g->from_driver.fetch_add(1), census.play_from_driver += !ask_start_first, use_counters.made_how = 1;
            } else if (r == VK_PIPELINE_COMPILE_REQUIRED && !ask_only) {
                *pl = VK_NULL_HANDLE;
                r = create(g->cache, ci, pl);
                if (r == VK_SUCCESS) g->built.fetch_add(1), g->compiled.fetch_add(1), census.play_compiled++, use_counters.made_how = 3;
            }
        }
        g->users.fetch_sub(1);
        return r;
    }
    VkResult r = create(g->cache, &ask, pl);
    if (r == VK_SUCCESS) {
        g->built.fetch_add(1), g->from_driver.fetch_add(1), census.play_from_driver++, use_counters.made_how = 1;
    } else if (r == VK_PIPELINE_COMPILE_REQUIRED) {
        *pl = VK_NULL_HANDLE;
        r = create(start, &ask, pl);
        if (r == VK_SUCCESS) {
            g->from_start.fetch_add(1), census.play_from_start++, use_counters.made_how = 2;
        } else if (r == VK_PIPELINE_COMPILE_REQUIRED && !ask_only) {
            *pl = VK_NULL_HANDLE;
            r = create(g->cache, ci, pl);
            if (r == VK_SUCCESS) g->built.fetch_add(1), g->compiled.fetch_add(1), census.play_compiled++, use_counters.made_how = 3;
        }
    }
    g->users.fetch_sub(1);
    return r;
}
/// (pipeline_cache_save) play has begun and what it makes goes into the play generations
bool play_cache_in_use() { return play_cache.load() != nullptr; }
// ---- (end of the play caches) ----

// (RX_VK_PCACHE_LOAD=0, an A/B of what the file costs in memory: its 2.5 GB read whole and held by the driver. The cache
// starts empty and is not saved; the driver's own shader cache is all there is)
bool pcache_load_off() {
    static const bool off = [] { const char* e = getenv("RX_VK_PCACHE_LOAD"); return e && env_value_off(e); }();   // (longshot_env.h: 0/off/false/no)
    return off;
}
/// (longshot) The pipeline cache's files go when they were made for another translator than this one (program_cache_stamp,
/// which the program cache and the prepare record start over by): their pipelines can no longer be hit, and the file only grew,
/// read whole at every start and held by the driver (pcache_stamp.h). Once a run, before the first of pcache_init and
/// prepare_run: whether files went, so that prepare_run makes the stage libraries the warm pass kept in them again
/// (prepared_for.warmed), whatever its record says. RX_VK_PCACHE_STAMP=0: kept whatever made them, as before
bool pcache_drop_stale() {
    static const bool dropped = [] {
        static const bool by_stamp = [] { const char* e = getenv("RX_VK_PCACHE_STAMP"); return !e || !env_value_off(e); }();
        if (pcache_load_off() || !by_stamp) return false;
        const std::string dir = cache_path("");   // (where pcache_init keeps them: the game folder's cache/, vk_paths.h)
        const pcache_stamp::Dropped gone = pcache_stamp::check(dir, program_cache_stamp());
        if (gone.files)
            logf("vk: pipeline cache: %zu files made for another translator dropped (%llu MB); it starts empty", gone.files,
                 (unsigned long long)(gone.bytes >> 20));
        return gone.files > 0;
    }();
    return dropped;
}
std::string pipe_notes_path();         // (below: the notes; PK1 asks for them here)
std::string precompile_built_path();
void pcache_init() {
    if (pcache) return;
    const std::string dir = pcache_dir = cache_path("");   // (the game folder's cache/, with its separator: vk_paths.h)
    if (const size_t removed = PipelineCacheFile::cleanup_temporaries(dir))
        logf("vk: pipeline cache: %zu old temporary files removed", removed);
    pcache_path = dir + "longshot_vk_pipelines.bin";
    const bool off = pcache_load_off();
    pcache_no_save = off;
    pcache_drop_stale();   // (before the files are read)
    // (PK1) The pipeline pack on and empty while notes exist: this folder's pipeline cache holds every noted graphics pipeline, the
    // memory the pack is there to save. It is not read: the start's warm pass (precompile_run, its marker taken away) builds the
    // pack and the compute pipelines, and the pipeline cache it then saves holds those alone
    bool pack_migrates = false;
    if (pack::on() && !off) {
        pack::open();
        if (!pack::has_any()) {
            if (FILE* f = fopen(pipe_notes_path().c_str(), "rb")) {
                fclose(f);
                pack_migrates = true;
                remove(precompile_built_path().c_str());
                logf("vk: pipeline pack: none yet beside the notes: the pipeline cache starts empty and this start builds the pack");
            }
        }
    }
    auto data = off || pack_migrates ? PipelineCacheFile{} : pcache_file_read(pcache_path);
    VkPipelineCacheCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    ci.initialDataSize = data.size();
    ci.pInitialData = data.empty() ? nullptr : data.data();
    if (vkCreatePipelineCache(dev.device, &ci, nullptr, &pcache) != VK_SUCCESS) {
        ci.initialDataSize = 0, ci.pInitialData = nullptr;
        vkCreatePipelineCache(dev.device, &ci, nullptr, &pcache);
    }
    logf("vk: pipeline cache %s (%zu KB)", pcache_path.c_str(), data.size() >> 10);
    data = {};
    if (pcache && !off) play_files_merge();
    // (what it holds as read, the play files too: a save of data that size has nothing to add to the files)
    size_t held = 0;
    PcacheFetch fetch(-1);
    if (pcache && vkGetPipelineCacheData(dev.device, pcache, &held, nullptr) == VK_SUCCESS) pcache_saved_size = held;
}

struct Targets {
    Texture* color[8]{};
    VkImageView color_view[8]{};
    VkImage block_image[8]{};
    VkFormat color_format[8]{};
    int color_view_nvn[8]{};   // (longshot) the NVN format each is drawn in (view_nvn_format): the pipeline state list's
    uint32_t color_level[8]{}, color_layer[8]{}, depth_level = 0, depth_layer = 0;   // (the levels and layers viewed)
    Texture* depth = nullptr;
    VkImageView depth_view = VK_NULL_HANDLE;
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
    // (DS1, RX_VK_DS_LAYOUTS: the layout the pass opens the depth target in; GENERAL with the switch off)
    VkImageLayout depth_layout = texture_ds_layouts() ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;
    int n = 0;
    bool has_block_images = false;
    uint32_t width = 0, height = 0;
    uint32_t depth_pct = 100;  // (longshot, issue 1295) the depth target made at depth_pct % of the game's side: the game's
                               // viewport, scissor and clears scaled to it (static_shadow_map.h)
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    uint64_t rt_serial = ~0ull;
};

/// (longshot) The colour output types a program is translated for: each target's, by its format (Shader::AttributeType). The draw's,
/// and the pipeline state list's from the formats it maps the game's to (state_targets)
void color_types_of(const Targets& at, uint8_t types[8]) {
    for (int i = 0; i < 8; i++) {
        const VkFormat f = i < at.n ? at.color_format[i] : VK_FORMAT_UNDEFINED;
        switch (f) {
        case VK_FORMAT_R8_UINT: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_R16_UINT:
        case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16B16A16_UINT: case VK_FORMAT_R32_UINT: case VK_FORMAT_R32G32_UINT:
        case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_A2B10G10R10_UINT_PACK32:
            types[i] = (uint8_t)Shader::AttributeType::UnsignedInt;
            break;
        case VK_FORMAT_R8_SINT: case VK_FORMAT_R8G8_SINT: case VK_FORMAT_R8G8B8A8_SINT: case VK_FORMAT_R16_SINT:
        case VK_FORMAT_R16G16_SINT: case VK_FORMAT_R16G16B16A16_SINT: case VK_FORMAT_R32_SINT: case VK_FORMAT_R32G32_SINT:
        case VK_FORMAT_R32G32B32A32_SINT:
            types[i] = (uint8_t)Shader::AttributeType::SignedInt;
            break;
        default: types[i] = (uint8_t)Shader::AttributeType::Float; break;
        }
    }
}
/// (longshot) A mesh draw's topology (it has none of its own) and the topology a draw's pipeline is made with: the drawn one, or for
/// the mesh fallback's program the points, lines or triangles its mesh program makes. The draw's, and the pipeline state list's
constexpr VkPrimitiveTopology kMeshDrawTopology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
VkPrimitiveTopology pipeline_topology(const Program& p, VkPrimitiveTopology drawn) {
    return p.fallback ? p.fallback_topology : drawn;
}

/// A graphics pipeline: built on a worker (vk_jobs.h); ready once pipeline is set (null: it failed)
struct PipeEntry {
    std::atomic<bool> ready{false};
    std::atomic<VkPipeline> pipeline{VK_NULL_HANDLE};   // (a fast-linked one first, the worker's full build over it)
    std::atomic<const Program*> prog{nullptr};          // (ProjectReLink e894874: the program object it was built from)
    std::atomic<uint8_t> how{0};   // (the census: how play made it, UseCounters::made_how; 0: before play, or not made)
    std::atomic<uint8_t> quick{0};   // (longshot: quick_pipeline's, before the full build: quick_pipe.h's kNone, kMaking, kTried)
    std::atomic<uint32_t> area{0};      // (PR1: the area it was last drawn in, pr_area)
    std::atomic<bool> job_open{false};  // (PR1: a worker's build of it is queued or running: not let go)
    bool cached_rebuild = false;        // (2026-12-02, PR_WAIT: evicted by PR1/KR2, already in driver cache)
};
std::unordered_map<uint64_t, std::unique_ptr<PipeEntry>> pipelines;   // (the replay thread's)
// (PR1, 2026-11-27, base PS5) Pipelines of areas left behind let go. Every pipeline made stayed for the session: 63.log made
// 3,447 -> 14,643 and the heap's blocks in use went 1,049 -> 1,296 MiB with them (~55 KB each), and the game notes 37,703 in all,
// so a long session through many areas only ever grew. An area is told by the frames: a stretch of 8 or more presents of fewer
// than 250 draws (a load's black frames) and then, within the next 60 presents, 32 or more new textures (a pause menu makes
// none). Each pipeline notes the area it was last drawn in; at each new area the ones not drawn in the last RX_VK_PIPE_AREAS
// areas (this one included) leave the table on the replay thread, the thread tables forget them (pr_epoch), and each is
// destroyed once the GPU is past every recording made so far (vk_retirement_value). Drawn again later, one is made again like
// a new one (the driver's caches have it: a few ms on a worker; its draws may be left out a frame or two meanwhile).
// RX_VK_PIPE_AREAS=<n> (2 or more; 0 or unset: off, as before)
std::atomic<uint32_t> pr_area{0};
std::atomic<uint32_t> pr_epoch{0};
std::atomic<bool> pr_sweep_req{false};
struct PrDead { VkPipeline pl; uint64_t after; };
std::mutex pr_dead_mu;
std::vector<PrDead> pr_dead;   // (pr_dead_mu)
std::unordered_set<uint64_t> pr_gone;   // (the keys let go, until asked for again: the replay thread's)
int64_t pr_let_go = 0, pr_again = 0;
std::atomic<int64_t> pr_destroyed{0};
int pr_keep() {
    static const int k = [] {
        const char* e = getenv("RX_VK_PIPE_AREAS");
        int v = e ? atoi(e) : 0;
        if (v < 0) v = 0;
        if (v == 1) v = 2;
        if (v) logf("vk: pipelines not drawn in the last %d areas are let go at each new area (RX_VK_PIPE_AREAS)", v);
        return v;
    }();
    return k;
}
// (longshot) Pipelines made ahead of their first draw by the load at a program's create call (vk_programs.cpp), by their keys.
// `pipelines` is the replay's own and has no lock outside the parallel replay, so a background job puts what it made here and
// the draw's lookup takes it the first time it asks for that key (graphics_pipeline)
std::mutex kept_ready_mu;
// (base PS5, klog_18: with RX_VK_LOAD=create the pipelines a program's create call makes wait here for their first draw, and that
// draw can pick another program object of the same key: ProjectReLink e894874's freeze near water, through the one door its fix
// does not cover. Each kept pipeline now names the object it was made from, and is taken only by a draw of that object)
struct KeptPipe {
    VkPipeline pl = VK_NULL_HANDLE;
    const Program* prog = nullptr;
    int64_t made = 0;   // (KR1: steady ns when it was kept; kept_ready_sweep)
};
std::unordered_map<uint64_t, KeptPipe> kept_ready;
std::atomic<size_t> kept_ready_n{0};
// (KR2, 2026-11-26) the keys of kept-ready pipelines let go under memory pressure (kept_ready_sweep): a draw that asks for one
// later builds it on a worker like a new one (graphics_pipeline), never the synchronous cache ask KR1's let-go ones took on the
// replay thread. Under kept_ready_mu
std::unordered_set<uint64_t> kr_freed;
std::atomic<size_t> kr_freed_n{0};
std::atomic<int64_t> kr_asked_again{0};
int64_t st_draws, st_skipped, st_dispatches, st_passes, st_mesh, st_pending_skips, st_waits;
// (longshot) skips by the line that made them, reported with the frame statistics (draw_skip_report)
namespace {
struct SkipSite { std::atomic<int> line{0}; std::atomic<int64_t> n{0}; int64_t last = 0; };
SkipSite skip_sites[48];
int skip_slot(int line) {
    for (auto& k : skip_sites) {
        int z = 0;
        if (k.line.load() == line || k.line.compare_exchange_strong(z, line) || k.line.load() == line)
            return (int)(&k - skip_sites);
    }
    return 47;
}
}  // namespace
#define SKIP_HERE() do { static const int slot_ = skip_slot(__LINE__); skip_sites[slot_].n.fetch_add(1, std::memory_order_relaxed); st_skipped++; return; } while (0)
void skip_report_impl(double frames) {
    char line[600];
    int n = snprintf(line, sizeof line, "vk: skips a frame by vk_draw.cpp line:");
    bool any = false;
    for (auto& k : skip_sites) {
        const int64_t v = k.n.load(std::memory_order_relaxed);
        if (k.line.load() && v != k.last && n < (int)sizeof line - 32) {
            n += snprintf(line + n, sizeof line - n, " %d: %.1f", k.line.load(), (v - k.last) / frames);
            any = true;
        }
        k.last = v;
    }
    if (any) logf("%s", line);
}
std::atomic<int64_t> st_pipelines, st_links, st_link_us, st_lib_hits, st_lib_cold, st_lib_built, st_lib_build_us;
std::atomic<int64_t> st_pipeline_us;
double st_wait_ms;

bool depth_aspect(VkFormat f) {
    return is_depth_format(f) && f != VK_FORMAT_S8_UINT;
}

// (longshot) The programs the driver faulted on (driver_faults.h): not asked of it again in this run, nor in later runs on the
// same driver (longshot_driver_faults.txt beside the executable). One program's builds go to the driver one at a time on AMD,
// where a build behind a faulted one hung (issue 996); other drivers keep building a program's variants in parallel.
// RX_VK_DRIVER_FAULTS=0: off; =1: the default; =2: one at a time on every driver
constexpr VkResult kDriverFault = (VkResult)-77;   // (what the guards below answer for a fault in the driver)
int driver_faults_mode() {
    static const int mode = getenv("RX_VK_DRIVER_FAULTS") ? std::clamp(atoi(getenv("RX_VK_DRIVER_FAULTS")), 0, 2) : 1;
    return mode;
}
bool driver_faults_on() { return driver_faults_mode() != 0; }
std::string driver_faults_path() { return cache_path("longshot_driver_faults.txt"); }
driver_faults::Quarantine& fault_quarantine() {
    static driver_faults::Quarantine q;
    static std::once_flag once;
    std::call_once(once, [] {   // (the earlier runs' faults, this device's driver only)
        std::string text;
        if (FILE* f = fopen(driver_faults_path().c_str(), "rb")) {
            char b[4096];
            size_t n;
            while ((n = fread(b, 1, sizeof b, f)) > 0) text.append(b, n);
            fclose(f);
        }
        const auto keys = driver_faults::parse(text, dev.props.vendorID, dev.props.driverVersion);
        q.load(keys);
        q.set_serial(driver_faults_mode() == 2 || dev.props.vendorID == 0x1002);
        if (!keys.empty())
            logf("vk: %zu programs the driver faulted on in earlier runs are not asked of it (%s; RX_VK_DRIVER_FAULTS=0: they are)",
                 keys.size(), driver_faults_path().c_str());
        if (q.serial())
            logf("vk: one build of a program goes to the driver at a time (%s; RX_VK_DRIVER_FAULTS=0: as many as ask)",
                 driver_faults_mode() == 2 ? "RX_VK_DRIVER_FAULTS=2" : "AMD");
    });
    return q;
}
#ifdef __PROSPERO__
extern "C" uint64_t hos_ps5_direct_room(void);   // (host/ps5/win32_ps5.c: free direct memory now)
extern "C" int hos_ps5_mem_emergency(void);       // (the memory guard's emergency)
#endif
void driver_fault_note(uint64_t key) {
#ifdef __PROSPERO__
    // (base PS5) klog_6: all 9 faults of a Kokiri-to-Hyrule-Field run came with 153-676 MiB free, none with more: the driver's
    // compiler running out of memory, not programs it cannot compile. Written here they were kept out of every later run, and
    // what they draw with them stayed invisible (Kaepora Gaebora, the Deku Tree's beard). A fault with less than
    // HOS_PS5_FAULT_KEEP_MB (1024) MiB free, or in the guard's emergency, keeps the program out for this run only
    {
        static const uint64_t keep_mb = getenv("HOS_PS5_FAULT_KEEP_MB") ? strtoull(getenv("HOS_PS5_FAULT_KEEP_MB"), nullptr, 10) : 1024;
        const uint64_t room_mb = hos_ps5_direct_room() >> 20;
        if (room_mb < keep_mb || hos_ps5_mem_emergency()) {
            logf("vk: %016llx kept out for this run only, not written to %s: %llu MiB free when the driver faulted (under %llu "
                 "MiB, likely its compiler out of memory, not the program; HOS_PS5_FAULT_KEEP_MB)",
                 (unsigned long long)key, driver_faults_path().c_str(), (unsigned long long)room_mb, (unsigned long long)keep_mb);
            return;
        }
    }
#endif
    static std::mutex mu;
    std::lock_guard lk(mu);
    const std::string path = driver_faults_path();
    FILE* f = fopen(path.c_str(), "ab");
    if (!f) {   // (a folder the game cannot write to: Program Files)
        static bool told;
        if (!told) told = true, logf("vk: %s could not be written: the faulted programs are kept out for this run only", path.c_str());
        return;
    }
    fseek(f, 0, SEEK_END);   // (in append mode ftell says 0 until the first write, on Windows: the file's own end)
    if (ftell(f) == 0)
        fputs("# Longshot: programs the graphics driver's compiler faulted on, not asked of it again on that driver\n"
              "# (gpu/vk/driver_faults.h). <vendor> <driver version> <program key>. Delete this file to try them again.\n", f);
    fputs(driver_faults::line(dev.props.vendorID, dev.props.driverVersion, key).c_str(), f);
    fclose(f);
}

// (longshot) A driver's compiler that faults on a shader (amdvlk64.dll on a mesh program, Longshot issue 26) costs that one draw, not the game
std::atomic<int> st_driver_faults{0};
/// (the faults caught below, counted: a driver can stop answering after one, and the preparation's watchdog says so, vk_main.cpp
/// driver_faults)
void note_driver_fault() { st_driver_faults.fetch_add(1, std::memory_order_relaxed); }
#ifdef _WIN32
__declspec(noinline) VkResult guarded_graphics(VkPipelineCache cache, const VkGraphicsPipelineCreateInfo* ci, VkPipeline* pl) {
    __try {
        return vkCreateGraphicsPipelines(dev.device, cache, 1, ci, nullptr, pl);
    } __except (1) {
        *pl = VK_NULL_HANDLE;   // (whatever the driver wrote before it faulted is not a pipeline)
        note_driver_fault();
        logf("vk: the driver faulted compiling a graphics pipeline (exception %#lx): that one is left out", (unsigned long)GetExceptionCode());
        return (VkResult)-77;   // (a fault in the driver, as guarded_compute's: driver_faults.h keeps the program out)
    }
}
__declspec(noinline) VkResult guarded_compute(VkPipelineCache cache, const VkComputePipelineCreateInfo* ci, VkPipeline* pl) {
    __try {
        return vkCreateComputePipelines(dev.device, cache, 1, ci, nullptr, pl);
    } __except (1) {
        *pl = VK_NULL_HANDLE;   // (whatever the driver wrote before it faulted is not a pipeline)
        note_driver_fault();
        logf("vk: the driver faulted compiling a compute pipeline (exception %#lx): that one is left out", (unsigned long)GetExceptionCode());
        return (VkResult)-77;   // (a fault in the driver, told apart from what it returns)
    }
}
#else
// (linux: no structured exceptions, so the fault arrives as a signal on the compiling thread: an armed window covers the driver
// call alone, and a fault in it is reported as the call's failure, as the Windows guard above reports an access violation. A fault
// outside it goes to whoever had the signal before, so the game's own crash report is unchanged)
static thread_local sigjmp_buf fault_jmp;
static thread_local volatile sig_atomic_t fault_armed;
static struct sigaction fault_previous[2];
static const int fault_signals[2] = {SIGSEGV, SIGBUS};

static void on_driver_fault(int sig, siginfo_t* si, void* ctx) {
    if (fault_armed) {
        fault_armed = 0;
        siglongjmp(fault_jmp, 1);
    }
    const struct sigaction* p = &fault_previous[sig == SIGSEGV ? 0 : 1];
    if ((p->sa_flags & SA_SIGINFO) && p->sa_sigaction) {
        p->sa_sigaction(sig, si, ctx);
    } else if (p->sa_handler && p->sa_handler != SIG_IGN && p->sa_handler != SIG_DFL) {
        p->sa_handler(sig);
    } else {
        signal(sig, SIG_DFL);
    }
}

static void install_driver_fault_guard() {
    static std::once_flag once;
    std::call_once(once, [] {
        for (int i = 0; i < 2; i++) {
            struct sigaction sa;
            memset(&sa, 0, sizeof sa);
            sa.sa_sigaction = on_driver_fault;
            sa.sa_flags = SA_SIGINFO;
            sigemptyset(&sa.sa_mask);
            sigaction(fault_signals[i], &sa, &fault_previous[i]);
        }
    });
}

VkResult guarded_graphics(VkPipelineCache cache, const VkGraphicsPipelineCreateInfo* ci, VkPipeline* pl) {
    install_driver_fault_guard();
    if (sigsetjmp(fault_jmp, 1) != 0) {
        *pl = VK_NULL_HANDLE;   // (whatever the driver wrote before it faulted is not a pipeline)
        note_driver_fault();
        logf("vk: the driver faulted compiling a graphics pipeline: that one is left out");
        return (VkResult)-77;
    }
    fault_armed = 1;
    const VkResult r = vkCreateGraphicsPipelines(dev.device, cache, 1, ci, nullptr, pl);
    fault_armed = 0;
    return r;
}
VkResult guarded_compute(VkPipelineCache cache, const VkComputePipelineCreateInfo* ci, VkPipeline* pl) {
    install_driver_fault_guard();
    if (sigsetjmp(fault_jmp, 1) != 0) {
        *pl = VK_NULL_HANDLE;   // (whatever the driver wrote before it faulted is not a pipeline)
        note_driver_fault();
        logf("vk: the driver faulted compiling a compute pipeline: that one is left out");
        return (VkResult)-77;
    }
    fault_armed = 1;
    const VkResult r = vkCreateComputePipelines(dev.device, cache, 1, ci, nullptr, pl);
    fault_armed = 0;
    return r;
}
#endif
VkPipeline build_graphics(const Program& p, const NvnState& s, const Targets& at, VkPrimitiveTopology topo, int part = -1,
                          bool* cold = nullptr);
bool gpl_libs_cached() {
    static const bool on = !env_on("RX_VK_GPL_NO_CACHE");
    return on;
}
// (longshot) vkCreateShaderModule has no guard of its own. Translation workers call it, and on Windows their stack into
// igvk64 is short: an access violation there is not the pipeline guards' "driver faulted compiling" line, and it ends
// the process. The same answer as those guards: that program is left out.
#ifdef _WIN32
__declspec(noinline) VkResult guarded_shader_module(const VkShaderModuleCreateInfo* ci, VkShaderModule* m) {
    __try {
        return vkCreateShaderModule(dev.device, ci, nullptr, m);
    } __except (1) {
        *m = VK_NULL_HANDLE;   // (whatever the driver wrote before it faulted is not a module)
        note_driver_fault();
        logf("vk: the driver faulted creating a shader module (exception %#lx): that program is left out",
             (unsigned long)GetExceptionCode());
        return (VkResult)-77;
    }
}
#else
VkResult guarded_shader_module(const VkShaderModuleCreateInfo* ci, VkShaderModule* m) {
    install_driver_fault_guard();
    if (sigsetjmp(fault_jmp, 1) != 0) {
        *m = VK_NULL_HANDLE;
        note_driver_fault();
        logf("vk: the driver faulted creating a shader module: that program is left out");
        return (VkResult)-77;
    }
    fault_armed = 1;
    const VkResult r = vkCreateShaderModule(dev.device, ci, nullptr, m);
    fault_armed = 0;
    return r;
}
#endif
thread_local bool driver_cache_only = false;   // (predict_run's: pipelines for the driver's own cache, not into ours)
thread_local bool quick_build = false;   // (longshot: quick_pipeline's, without the driver's optimizer and into no cache)
thread_local bool draw_is_character = false;   // (CD1: the draw being recorded is a character's: character_draw)
thread_local bool gate_busy = false;   // (longshot: set by build_graphics when the driver-fault gate answered kBusy: quick_pipeline's)
thread_local bool slow_full_build = false;   // (longshot: the worker's full build in graphics_pipeline's job: RX_VK_TEST_SLOW_MS's)
/// (longshot, a test from Mako) RX_VK_TEST_SLOW_MS=<ms> holds each full build that long, as AMD's optimizer on a cold cache, to
/// see quick pipelines and the brief wait at work on any GPU. Off unless set; a value not a number is ignored. Read once
int test_slow_ms() {
    static const int slow_ms = [] {
        const char* e = getenv("RX_VK_TEST_SLOW_MS");
        bool bad = false;
        const int ms = quick_pipe::slow_ms(e, &bad);
        if (bad) logf("vk: RX_VK_TEST_SLOW_MS=%s is not a number of milliseconds: ignored", e);
        if (ms > 0) logf("vk: every full pipeline build is held %d ms (RX_VK_TEST_SLOW_MS, a test)", ms);
        return ms;
    }();
    return slow_ms;
}
// (with driver_cache_only: the cache handed to the driver instead of none, predicted_check's empty one, as play hands its generation's)
thread_local VkPipelineCache driver_ask_cache = VK_NULL_HANDLE;
/// (with the pipeline cache: from it, or in play into the play generation's, create_cached)
/// (the guards with the cache held from a fetch, PcacheFetch)
VkResult note_out_of_memory(VkResult r) {
    if (r == VK_ERROR_OUT_OF_DEVICE_MEMORY || r == VK_ERROR_OUT_OF_HOST_MEMORY)
        st_driver_out_of_memory.fetch_add(1, std::memory_order_relaxed);
    return r;
}
VkResult guarded_graphics_held(VkPipelineCache cache, const VkGraphicsPipelineCreateInfo* ci, VkPipeline* pl) {
    PcacheUse use(cache);
    return note_out_of_memory(guarded_graphics(cache, ci, pl));
}
VkResult guarded_compute_held(VkPipelineCache cache, const VkComputePipelineCreateInfo* ci, VkPipeline* pl) {
    PcacheUse use(cache);
    return note_out_of_memory(guarded_compute(cache, ci, pl));
}
bool compiles_nothing(VkPipelineCreateFlags flags) { return (flags & VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT) != 0; }
/// (longshot) Windows Intel: an ask, or a dispatch's module, left to a worker because another thread held Intel's compiler gate
/// (IntelDriverGate: a worker's compile). There is no lookup of the driver's cache or ours that does not enter the driver, so
/// the pipeline may be in a cache all the same: its draw or dispatch is left out, as a cold one is, until a worker has made it.
/// Counted and logged (the first 8, then at each power of two), so the Intel runs show how often it happens
std::atomic<int64_t> st_intel_gate_busy{0};
VkResult intel_gate_busy() {
    const int64_t n = ++st_intel_gate_busy;
    if (n <= 8 || (n & (n - 1)) == 0)
        logf("vk: asked cold: Intel's gate busy (a worker compiles); left to a worker, %lld so far", (long long)n);
    return VK_PIPELINE_COMPILE_REQUIRED;
}
VkResult cached_graphics(const VkGraphicsPipelineCreateInfo* ci, VkPipeline* pl) {
    IntelDriverGate gate(compiles_nothing(ci->flags));
    if (gate.busy) return intel_gate_busy();
    return create_cached(guarded_graphics_held, ci, pl);
}
VkResult cached_compute(const VkComputePipelineCreateInfo* ci, VkPipeline* pl) {
    IntelDriverGate gate(compiles_nothing(ci->flags));
    if (gate.busy) return intel_gate_busy();
    return create_cached(guarded_compute_held, ci, pl);
}
/// (longshot) What a compute program's pipeline is made from: its one stage, pinned to 32 lanes where the GPU can, and its
/// layout (ensure_layout first). noopt: RX_VK_NOOPT is followed, as play's builds follow it (the precompile's do not)
VkComputePipelineCreateInfo compute_pipeline_info(const Program& q, bool noopt) {
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = q.stages[0].module;
    ci.stage.pName = "main";
    pin_subgroup(ci.stage, q.workgroup[0]);
    ci.layout = q.layout;
    static const bool noopt_on = env_on("RX_VK_NOOPT");
    if (noopt && noopt_on) ci.flags |= VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT;
    return ci;
}
/// (longshot) Before play on Intel's one-at-a-time builds (precompile_run, precompile_warm): ci asked without the optimizer, the
/// pipeline a dispatch's first build asks for (Intel quick compute builds), so that a dispatch finds it in the cache. With the
/// optimizer, one of the game's compute pipelines took Intel's compiler up to 389.5 s on a UHD Graphics (i3-1115G4), past the
/// shader preparation's 300 s with nothing finished: the preparation was stopped (longshot_prepare_skipped) and every later
/// start built each shader when first drawn. true: asked so (the optimized build is then owed to its first dispatch)
bool precompile_compute_quick(VkComputePipelineCreateInfo& ci) {
    if (!serial_builds_on() || !intel_quick_compute() || (ci.flags & VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT)) return false;
    ci.flags |= VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT;
    return true;
}
/// (longshot) That pipeline asked of the caches without compiling (create_cached: the driver's own, then the start's): null when
/// neither has it, and where the driver cannot be asked that way
VkPipeline compute_pipeline_cached(const Program& q, bool noopt) {
    if (!dev.vk13.pipelineCreationCacheControl) return VK_NULL_HANDLE;
    VkComputePipelineCreateInfo asked = compute_pipeline_info(q, noopt);
    asked.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
    VkPipeline cached = VK_NULL_HANDLE;
    return cached_compute(&asked, &cached) == VK_SUCCESS ? cached : VK_NULL_HANDLE;
}
/// (a graphics pipeline made with the cache chosen for it: pcache through the play caches, another or none as it is)
VkResult graphics_with(VkPipelineCache cache, const VkGraphicsPipelineCreateInfo* ci, VkPipeline* pl) {
    if (cache && cache == pcache) return cached_graphics(ci, pl);
    IntelDriverGate gate(compiles_nothing(ci->flags));
    if (gate.busy) return intel_gate_busy();
    return guarded_graphics_held(cache, ci, pl);
}

/// A target's write mask: the state's channel mask, nothing for a target the fragment shader leaves unwritten
/// (Maxwell keeps its texels; Vulkan writes undefined values: TOTK's maxwell.md 1.1)
uint32_t target_write_mask(const Program& p, const NvnState& s, int i) {
    const Stage* fs = nullptr;
    for (const Stage& st : p.stages)
        if (st.vk_stage == VK_SHADER_STAGE_FRAGMENT_BIT) fs = &st;
    if (!fs || i >= 8 || !fs->info.stores_frag_color[i]) return 0;
    // (amd-fix, Lichii #353) and none of the components it does not write: Vulkan writes undefined values there, AMD its
    // export registers' garbage (NaN and saturated pixels above OoT's horizon, which the bloom spread). RX_VK_ALL_COMPONENTS=1: off
    static const bool all = env_on("RX_VK_ALL_COMPONENTS");
    const uint32_t written = fs->info.frag_color_components[i];
    return (s.chmask.mask >> (4 * i)) & 0xF & (all || !written ? 0xFu : (uint32_t)written);
}
/// (longshot) What target_write_mask reads of a program, as one word: whether its fragment stage stores each output and which
/// components it writes of it (6 bits each). Two programs with the same word make the same masks from the same state
uint64_t program_wm_sig(const Program& p) {
    if (const int64_t known = p.wm_sig.load(std::memory_order_relaxed); known >= 0) return (uint64_t)known;
    const Stage* fs = nullptr;
    for (const Stage& st : p.stages)
        if (st.vk_stage == VK_SHADER_STAGE_FRAGMENT_BIT) fs = &st;
    uint64_t sig = 0;
    for (int i = 0; fs && i < 8; i++)
        if (fs->info.stores_frag_color[i]) {
            const uint32_t written = fs->info.frag_color_components[i];
            sig |= (uint64_t)(1u | (written ? 2u : 0u) | (written & 0xFu) << 2) << (6 * i);
        }
    p.wm_sig.store((int64_t)sig, std::memory_order_relaxed);   // (replay threads may ask at once: the same word)
    return sig;
}

// ---- (longshot) The precompile, as TotK Recomp's (runtime/vk_pipeline.c vk_pipeline_prewarm, keys in pipeline-keys.bin): each
// pipeline the game asks for is noted in longshot_pipelines.bin, by what built it; a release build, before the game starts,
// makes every kept program ready and builds every noted pipeline on all the CPUs (the driver's own cache, longshot_vk_pipelines.bin,
// makes that quick), so that nothing is built during play. RX_VK_PRECOMPILE=1: in any build; =0: off. A build with
// RX_RELEASE=1 (nx2/build.py) has it on. The notes are written in every build ----
std::mutex note_mu;
FILE* note_file = nullptr;
std::unordered_set<uint64_t> noted;   // (a pipeline once in the file, however many runs meet it)
// (NB1, 2026-11-25) A preparation's notes, held: each was written and flushed alone, a write call into the title folder of ~60 ms
// on the console. The shipped list's 22,000 new notes kept a start in its silent "state list" step for 7 minutes with the CPU at
// 5% (23.log, 25.log). While notes_holding they collect here and go out in one write() at notes_flush, before anything reads the
// file (pipe_notes_read and the references' walks below) and at the state list's end. RX_VK_DISK_STDIO=1: written one by one
std::vector<uint8_t> notes_held;
bool notes_holding = false;   // (note_mu)
/// (note_mu held) what is held, onto the notes file's end in as few write calls as the system takes
void notes_flush_locked() {
    if (notes_held.empty() || !note_file) return notes_held.clear();
    size_t off = 0;
    bool ok = fflush(note_file) == 0;
#ifdef __PROSPERO__
    if (ok) {
        const int fd = fileno(note_file);
        while (off < notes_held.size()) {
            const ssize_t w = ::write(fd, notes_held.data() + off, notes_held.size() - off);
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) break;
            off += (size_t)w;
        }
    }
#endif
    if (off < notes_held.size()) fwrite(notes_held.data() + off, 1, notes_held.size() - off, note_file);
    fflush(note_file);
    (void)ok;
    notes_held.clear();
}
void notes_flush() {
    std::lock_guard lk(note_mu);
    notes_flush_locked();
}
void notes_hold(bool on) {
    static const bool stdio = getenv("RX_VK_DISK_STDIO") && atoi(getenv("RX_VK_DISK_STDIO")) != 0;
    std::lock_guard lk(note_mu);
    notes_holding = on && !stdio;
    if (!on) notes_flush_locked();
}
std::string pipe_notes_path() { return cache_path("longshot_pipelines.bin"); }
/// (longshot) longshot_pipelines.bin.built: a precompile that got to its end built every note there was into the pipeline cache
/// (its stamp, and how many). RX_VK_LOAD=create loads pipelines from the caches alone, and only once this says they are there.
/// What adds notes without building them (state_list_prepare) removes it; a note play adds was built by play, into its cache
std::string precompile_built_path() { return pipe_notes_path() + ".built"; }
void precompile_built_write(size_t notes) {
    // (not by a --prepare-shaders run: on NVIDIA the pipeline cache that process writes does not answer the play process
    // ("kept 0 of 32"), so the first play after a preparation found none of the noted pipelines in a cache and compiled them
    // in play with draws left out. Left unwritten, the first play start builds them itself, and its cache does answer)
    if (env_on("LONGSHOT_PREPARE_ONLY")) return;
    if (FILE* f = fopen(precompile_built_path().c_str(), "wb")) {
        const uint64_t rec[2] = {program_cache_stamp(), (uint64_t)notes};
        fwrite(rec, 8, 2, f);
        fclose(f);
    }
}
/// The notes of this build (longshot_pipelines.bin), each pipeline once
/// (longshot) Targets a pipeline can be made with: at most 8 colour targets, a sample count Vulkan has, a topology it has.
/// The notes and the state list are files: what they say is checked before a pipeline is made from it
bool targets_ok(uint32_t n, uint32_t samples, uint32_t topo) {
    return n <= 8 && samples >= 1 && samples <= 64 && !(samples & (samples - 1)) && topo <= VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
}
/// (longshot) Formats a pipeline can be made with: each colour target's none or one this device draws to, the depth target's
/// one it uses as depth. They come from the notes and the shareable state list, and any number reached the driver as a
/// VkFormat (a crash in the shader preparation, at every start, until the file was deleted)
bool formats_ok(uint32_t n, const uint32_t color[8], uint32_t has_depth, uint32_t depth) {
    if (!dev.physical) return true;   // (no device to ask: the pipeline is not made either)
    auto supports = [](uint32_t f, VkFormatFeatureFlags need) {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(dev.physical, (VkFormat)f, &fp);
        return (fp.optimalTilingFeatures & need) == need;
    };
    for (uint32_t i = 0; i < n && i < 8; i++)
        if (color[i] != VK_FORMAT_UNDEFINED && !supports(color[i], VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)) return false;
    return !has_depth || depth == VK_FORMAT_UNDEFINED ||
           (is_depth_format((VkFormat)depth) && supports(depth, VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT));
}
/// (longshot) a note read from longshot_pipelines.bin: its counts in range, its booleans 0 or 1, and no host pointers (the
/// render targets' objects of the run that wrote it mean nothing here)
bool note_sane(PipeNote& n) {
    if (!targets_ok(n.n, n.samples, n.topo) || n.s.nvattr < 0 || n.s.nvattr > 16 ||
        !formats_ok(n.n, n.color_format, n.has_depth, n.depth_format))
        return false;
    n.s.rt = nvn_p_set_rt{};
    for (bool* b : {&n.s.has_prog, &n.s.restart, &n.s.depth_clamp, &n.s.raster_discard, &n.s.render_enabled}) {
        unsigned char v;
        std::memcpy(&v, b, 1);
        v = v != 0;
        std::memcpy(b, &v, 1);
    }
    return n.s.prog.nstage <= 6;
}
std::vector<std::unique_ptr<PipeNote>> pipe_notes_read() {
    std::vector<std::unique_ptr<PipeNote>> notes;
    notes_flush();   // (NB1: held notes into the file first)
    if (FILE* f = fopen(pipe_notes_path().c_str(), "rb")) {
        uint64_t head[2] = {0, 0};
        if (fread(head, 8, 2, f) == 2 && head[0] == program_cache_stamp() && head[1] == sizeof(PipeNote)) {
            std::unordered_set<uint64_t> seen;
            for (;;) {
                auto rec = std::make_unique<PipeNote>();
                if (fread(rec.get(), sizeof(PipeNote), 1, f) != 1) break;
                if (!note_sane(*rec)) continue;
                if (seen.insert(rec->key).second) notes.push_back(std::move(rec));
            }
        }
        fclose(f);
    }
    return notes;
}
/// A note's targets, as its draw had them
Targets note_targets(const PipeNote& n) {
    Targets at{};
    at.n = (int)n.n;
    at.samples = (VkSampleCountFlagBits)n.samples;
    at.depth_format = (VkFormat)n.depth_format;
    at.depth = n.has_depth ? (Texture*)1 : nullptr;   // (never read through: whether there is one)
    for (int k = 0; k < 8; k++) at.color_format[k] = (VkFormat)n.color_format[k];
    return at;
}
void state_record(const Program& p, const NvnState& s, const Targets& at, VkPrimitiveTopology topo, const uint8_t color_types[8]);
uint64_t pipeline_key(const Program& p, const NvnState& s, const Targets& at, VkPrimitiveTopology topo);
/// (note_mu held) the notes file opened for this run's new pipelines, the keys it holds noted. known: its notes as pipe_notes_read
/// has just read them (precompile_run, before play; a note it left out as not sane is written again when its pipeline is met,
/// and the next read takes that one). Without them the records are read here in order. The first new pipeline in play opened
/// the file and read its keys back with a seek and an 8-byte read each: 142 ms for 1150 notes on the thread replaying
void notes_open_locked(const std::vector<std::unique_ptr<PipeNote>>* known) {
    static const uint64_t stamp = program_cache_stamp();
    const std::string path = pipe_notes_path();
    uint64_t head[2] = {0, 0};
    if (FILE* f = fopen(path.c_str(), "rb")) {
        if (fread(head, 8, 2, f) != 2) head[0] = 0;
        fclose(f);
    }
    const bool same = head[0] == stamp && head[1] == sizeof(PipeNote);
    if (same && known) {
        for (const auto& n : *known) noted.insert(n->key);
    } else if (same) {
        if (FILE* f = fopen(path.c_str(), "rb")) {
            auto rec = std::make_unique<PipeNote>();
            if (_fseeki64(f, 16, SEEK_SET) == 0)
                while (fread(rec.get(), sizeof(PipeNote), 1, f) == 1) noted.insert(rec->key);
            fclose(f);
        }
    }
    note_file = fopen(path.c_str(), same ? "ab" : "wb");
    if (note_file && !same) {
        const uint64_t h[2] = {stamp, sizeof(PipeNote)};
        fwrite(h, 8, 2, note_file);
    }
}
/// Whether key was new to the notes (play meets it for the first time on this install)
bool pipeline_note(uint64_t key, const Program& p, const NvnState& s, const Targets& at, VkPrimitiveTopology topo,
                   const uint8_t* color_types = nullptr) {
    static const bool off = env_on("RX_VK_NO_PROGRAM_CACHE");
    if (off) return false;
    if (color_types) state_record(p, s, at, topo, color_types);
    auto rec = std::make_unique<PipeNote>();
    rec->key = key, rec->prog = p.key, rec->variant = p.variant, rec->topo = (uint32_t)topo, rec->n = (uint32_t)at.n;
    rec->samples = (uint32_t)at.samples, rec->depth_format = (uint32_t)at.depth_format, rec->has_depth = at.depth != nullptr;
    for (int i = 0; i < 8; i++) rec->color_format[i] = (uint32_t)at.color_format[i];
    rec->s = s;
    std::lock_guard lk(note_mu);
    if (!note_file) notes_open_locked(nullptr);
    if (!note_file || !noted.insert(key).second) return false;
    if (notes_holding) {   // (NB1: a preparation's, out at notes_flush)
        notes_held.insert(notes_held.end(), (const uint8_t*)rec.get(), (const uint8_t*)rec.get() + sizeof(PipeNote));
        if (notes_held.size() >= (8u << 20)) notes_flush_locked();
    } else {
        fwrite(rec.get(), sizeof(PipeNote), 1, note_file), fflush(note_file);
    }
    return true;
}

// ---- (longshot) The compute programs play dispatches, each key once, in longshot_computes.bin beside the executable. The precompile
// made every kept compute program ready and kept a pipeline for each: 10,328 of them, a few GB of RAM that grew a 16 GB PC out of memory
// ("memory busted", out-of-memory crashes, Discord and issues 1228/1245, 2026-11-09), where play dispatches a few hundred. With the list
// only those are kept ready; the rest stay on disk and are made when first dispatched, from the driver's and our pipeline cache (the
// prepare warmed both: milliseconds, at the dispatch). Keys only, no stamp: a key no longer kept is just made in play.
// This file is what this install's own play dispatched. The shipped pipeline state list names compute programs too
// (StateRec2::kCompute: from the pipeline tour and the contributed lists), and the precompile keeps ready those and these, each
// once (computes_plan): a program this install's play has not reached yet is ready the first time it is dispatched.
// RX_VK_PRECOMPILE_COMPUTES=all: every kept compute program, as before; =none: none; =learned: this file's alone, the shipped
// list's left out; =listed: the shipped list's and this file's on a first start too, where every kept one is the default ----
constexpr char kComputesMagic[8] = {'H', 'K', 'C', 'O', 'M', 'P', '1', 0};
std::mutex compute_note_mu;
FILE* compute_note_file = nullptr;
std::unordered_set<uint64_t> computes_noted;
std::string computes_path() { return cache_path("longshot_computes.bin"); }
std::unordered_set<uint64_t> computes_read() {
    std::unordered_set<uint64_t> keys;
    if (FILE* f = fopen(computes_path().c_str(), "rb")) {
        char magic[8] = {};
        if (fread(magic, 1, 8, f) == 8 && !memcmp(magic, kComputesMagic, 8))
            for (uint64_t k = 0; fread(&k, 8, 1, f) == 1;) keys.insert(k);
        fclose(f);
    }
    return keys;
}
void compute_note(uint64_t key) {
    static const bool off = env_on("RX_VK_NO_PROGRAM_CACHE");
    if (off) return;
    std::lock_guard lk(compute_note_mu);
    if (!compute_note_file) {
        computes_noted = computes_read();
        const bool append = !computes_noted.empty();   // (none read: a new file, or one that is not a list)
        compute_note_file = fopen(computes_path().c_str(), append ? "ab" : "wb");
        if (compute_note_file && !append) fwrite(kComputesMagic, 1, 8, compute_note_file);
    }
    if (compute_note_file && computes_noted.insert(key).second) fwrite(&key, 8, 1, compute_note_file), fflush(compute_note_file);
}

// ---- (longshot) The variants of compute programs play dispatches, each once, in longshot_compute_variants.bin beside the
// executable: a program's key and the variant's hash (Program::variant, the hash of its texture answers). A compute program
// has up to 64 kept variants and which one a dispatch runs is only known from what is bound then; with RX_VK_LOAD=create the
// variants this install's play ran before get their code and pipeline when the game makes the program (vk_programs.cpp), the
// others only what a pick needs. Hashes only, this install's own, never sent: a pair that names no kept variant does nothing ----
constexpr char kComputeVariantsMagic[8] = {'H', 'K', 'C', 'V', 'A', 'R', '1', 0};
std::mutex compute_variant_mu;
FILE* compute_variant_file = nullptr;
std::unordered_set<uint64_t> compute_variants_noted;   // (mix(key, variant))
std::string compute_variants_path() { return computes_path().substr(0, computes_path().size() - strlen("longshot_computes.bin")) + "longshot_compute_variants.bin"; }
std::vector<std::pair<uint64_t, uint64_t>> compute_variants_read() {
    std::vector<std::pair<uint64_t, uint64_t>> pairs;
    if (FILE* f = fopen(compute_variants_path().c_str(), "rb")) {
        char magic[8] = {};
        if (fread(magic, 1, 8, f) == 8 && !memcmp(magic, kComputeVariantsMagic, 8))
            for (uint64_t r[2]; fread(r, 8, 2, f) == 2;) pairs.push_back({r[0], r[1]});
        fclose(f);
    }
    return pairs;
}
void compute_variant_note(uint64_t key, uint64_t variant) {
    static const bool off = env_on("RX_VK_NO_PROGRAM_CACHE");
    if (off) return;
    std::lock_guard lk(compute_variant_mu);
    if (!compute_variant_file) {
        const auto had = compute_variants_read();
        for (const auto& [k, v] : had) compute_variants_noted.insert(mix(k, v));
        compute_variant_file = fopen(compute_variants_path().c_str(), had.empty() ? "wb" : "ab");
        if (compute_variant_file && had.empty()) fwrite(kComputeVariantsMagic, 1, 8, compute_variant_file);
    }
    if (compute_variant_file && compute_variants_noted.insert(mix(key, variant)).second) {
        const uint64_t r[2] = {key, variant};
        fwrite(r, 8, 2, compute_variant_file), fflush(compute_variant_file);
    }
}

// ---- (longshot) The pipeline state list: each pipeline the game asks for, by what it is made of and nothing of the game's code
// (its stages' code keys, the vertex input and colour output types its program was translated for, the draw state baked into it), in
// longshot_pipeline_states.bin beside the executable. Unlike longshot_pipelines.bin it is good for any build of the back end: when
// the shaders are prepared for a new one (prepare_run), every pipeline in it is noted for the precompile, its program translated
// first when the seed's are not that one, so that a new release, or a new install with a list from someone else's play
// (longshot_pipeline_states_shipped.bin, nx2/make_game.py: merged from assets/pipeline_states/), builds them before the game and not in
// play. Only hashes, formats and state: the stages themselves come from the player's own game (longshot_shaders.bin).
// Version 2 (HKSTATE2) holds what the game asked for, not what this GPU made of it: the targets' NVN formats (version 1 had the
// Vulkan formats this device chose: decoded ASTC, widened formats), the draw's own topology and whether it was a mesh draw (not the
// mesh fallback's topology), and the program variant's answers with its stages numbered as every GPU numbers them (the mesh
// fallback adds a vertex stage: answers_portable). The prepare maps each record through the rules the draw itself follows
// (state_targets: attachment_format; pipeline_topology; color_types_of), so one list made on one PC prepares the pipelines another
// GPU's draws will ask for, the mesh fallback's included. A record with variant 0 and no answers or questions stands for the variant
// nothing bound makes (seed_plain_of: each texture as its instruction declares it), as lists converted from records that hold no
// texture answers have them. Version 1 lists (a play folder's own from an older build) are still read.
// A version 2 record of kind kCompute names a compute program play dispatched, by its compute stage's code key in code[0] and
// nothing else (every other field 0): no pipeline state, a compute pipeline has none. It is the key longshot_computes.bin holds,
// a hash of the game's stage like the others, the same on every GPU and with any settings. The record's size and the magic are
// unchanged: lists without such records are what they were, and a build from before them drops one (its sample count, 0, is
// not one a pipeline can have: targets_ok), so it never takes one for a graphics pipeline ----
constexpr char kStateMagic[8] = {'H', 'K', 'S', 'T', 'A', 'T', 'E', '1'};
constexpr char kStateMagic2[8] = {'H', 'K', 'S', 'T', 'A', 'T', 'E', '2'};
/// A version 1 record as the file has it, and in memory any record resolved for this device (state_list_read): the Vulkan formats
/// and colour output types this GPU draws with, the answers and variant numbered as answers_portable numbers them
struct StateRec {
    uint64_t code[4];        // the stages' code keys: vertex (mesh), fragment, task, the header-only stage (0: none)
    uint64_t variant;        // the program's (its answers about the textures)
    uint32_t mesh, topo, n, samples, depth_format, has_depth;
    uint32_t color_format[8];
    uint8_t color_types[8];  // (Shader::AttributeType of each target: what the fragment outputs are translated for)
    uint64_t blend[8];       // (nvn_blend_st)
    uint32_t vattr[16], nvattr;   // (nvn_va_st: the vertex attributes' formats)
    uint32_t stride[16], divisor[16];
    uint32_t blend_en, chmask, poly_mode, depth_clamp, a2c, pad;
    // the program variant's texture answers: by descriptor (Program::answers: stage << 28 | descriptor << 12 | image << 8 | type), and
    // as the translation asked them (Program::questions); a variant with more is noted without them, and made in play
    uint32_t nanswers, nquestions;
    uint32_t answers[24];
    uint8_t questions[32];
};
static_assert(sizeof(StateRec) == 528 && std::is_trivially_copyable_v<StateRec>, "the state list's record is a file format");
/// A version 2 record: what the game asked for, the same on every GPU and with any settings
struct StateRec2 {
    uint64_t code[4];        // as version 1
    uint64_t variant;        // portable_variant: the hash of the answers below
    uint32_t mesh;           // a mesh draw (task / mesh stages), whether this GPU runs it natively or through the fallback
    uint32_t topo;           // the draw's topology (a mesh draw's: kMeshDrawTopology; pipeline_topology makes the pipeline's)
    uint32_t n, samples, has_depth;
    uint32_t depth_nvn;      // the depth target's NVN format
    uint32_t color_nvn[8];   // each colour target's NVN texture format, 0: none
    uint32_t view_nvn[8];    // and the format it is drawn in (view_nvn_format: its view's)
    uint64_t blend[8];
    uint32_t vattr[16], nvattr;
    uint32_t stride[16], divisor[16];
    uint32_t blend_en, chmask, poly_mode, depth_clamp, a2c;
    uint32_t nanswers, nquestions;
    uint32_t answers[24];    // (stages numbered as answers_portable numbers them)
    uint8_t questions[32];
    uint32_t kind;           // 0: a graphics or mesh pipeline (all the lists held before it); kCompute: a compute program
    uint32_t pad;
    static constexpr uint32_t kCompute = 1;   // (code[0]: the compute stage's code key, Program::key; the other fields 0)
};
static_assert(sizeof(StateRec2) == 552 && std::is_trivially_copyable_v<StateRec2>, "the state list's record is a file format");
std::string state_list_path(const char* name) {
    // (the shipped list is the build's, beside the game; the ones play adds to are this PC's, in the game folder's cache/)
    return strstr(name, "_shipped") ? game_folder_path() + name : cache_path(name);
}
// ---- (SL1, 2026-11-25) Whether the shipped pipeline list is new or replaced since the last preparation that read it: the console's
// start then runs the state lists' refresh (prepare_run refresh_states: only the programs not kept yet translated, only the
// pipelines not noted before noted, and precompile_run builds those), so an install that already has a cache builds what the list
// adds and nothing else. A fresh install prepares everything anyway (the full preparation reads the lists) and is marked after it.
// Told by the list's size, time and bytes and the program cache's stamp, kept in cache/longshot_shipped_prepared.bin ----
namespace {
std::string shipped_mark_path() { return cache_path("longshot_shipped_prepared.bin"); }
std::string shipped_list_path() { return state_list_path("longshot_pipeline_states_shipped.bin"); }
/// [the program cache's stamp, size, time, content hash]; the hash only when asked (a new build's copy has a new time, the same bytes)
bool shipped_now(uint64_t out[4], bool hash) {
    std::error_code ec;
    const std::filesystem::path p(shipped_list_path());
    const auto size = std::filesystem::file_size(p, ec);
    if (ec) return false;
    const auto when = std::filesystem::last_write_time(p, ec);
    if (ec) return false;
    out[0] = program_cache_stamp(), out[1] = (uint64_t)size, out[2] = (uint64_t)when.time_since_epoch().count(), out[3] = 0;
    if (hash) {
        FILE* f = fopen(shipped_list_path().c_str(), "rb");
        if (!f) return false;
        uint64_t h = 0xCBF29CE484222325ull;
        static thread_local std::vector<uint8_t> b(1 << 20);
        for (size_t n; (n = fread(b.data(), 1, b.size(), f)) > 0;)
            for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 1099511628211ull;
        fclose(f);
        out[3] = h;
    }
    return true;
}
bool shipped_kept(uint64_t kept[4]) {
    FILE* f = fopen(shipped_mark_path().c_str(), "rb");
    if (!f) return false;
    const bool ok = fread(kept, 8, 4, f) == 4;
    fclose(f);
    return ok;
}
void shipped_write(const uint64_t v[4]) {
    if (FILE* f = fopen(shipped_mark_path().c_str(), "wb")) fwrite(v, 8, 4, f), fclose(f);
}
}  // namespace
}  // namespace (the file's unnamed one, left for these two: vk_main.cpp links to them)
// (longshot) The start-up bar of a start with nothing to prepare (precompile_at_create): it reported nothing, and the bar sat at
// 0% until the game began. In thousandths: the notes 0 to 250, the programs read 250 to 700, their pipelines 700 to 1000
std::atomic<void (*)(size_t done, size_t total)> load_progress_fn{nullptr};
extern void (*load_some_progress)(size_t done, size_t total);   // (vk_progcache.cpp)
bool precompile_loading() { return load_progress_fn.load() != nullptr; }
void load_progress(size_t lo, size_t hi, size_t done, size_t total) {
    if (const auto fn = load_progress_fn.load(); fn && total) fn(lo + (hi - lo) * std::min(done, total) / total, 1000);
}
bool shipped_states_changed() {
    static int known = -1;   // (once a start: the console's start asks before the instance (preparation_ahead) and again after)
    if (known >= 0) return known != 0;
    known = 0;
    uint64_t now[4], kept[4];
    if (!shipped_now(now, false)) return false;   // (no list: nothing to refresh)
    if (shipped_kept(kept) && kept[0] == now[0] && kept[1] == now[1]) {
        if (kept[2] == now[2]) return false;
        // (the same size, another time: a new build's copy of the same list, most likely. The bytes decide; the time is kept)
        if (shipped_now(now, true) && now[3] == kept[3]) {
            shipped_write(now);
            return false;
        }
    }
    logf("vk: the shipped pipeline list is new or replaced since the last preparation (%llu KB): the pipelines it adds are made "
         "now, the rest is kept", (unsigned long long)(now[1] >> 10));
    known = 1;
    return true;
}
void shipped_states_mark() {
    uint64_t now[4];
    if (shipped_now(now, true)) shipped_write(now);
}
namespace {   // (the file's unnamed namespace again)
template <class R>
uint64_t state_hash(const R& r) {
    uint64_t h = 0xCBF29CE484222325ull;
    const uint8_t* b = (const uint8_t*)&r;
    for (size_t i = 0; i < sizeof r; i++) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}
/// The targets a record's draw renders into on this device: each NVN format as the draw's own texture_get and texture_view make it
/// (attachment_format), the sample count and whether there is depth as the game had them
Targets state_targets(uint32_t n, uint32_t samples, const uint32_t color_nvn[8], const uint32_t view_nvn[8], uint32_t has_depth,
                      uint32_t depth_nvn) {
    Targets at{};
    at.n = (int)std::min(n, 8u), at.samples = (VkSampleCountFlagBits)samples;
    for (int k = 0; k < at.n; k++)
        at.color_format[k] = color_nvn[k] ? attachment_format((int)color_nvn[k], (int)view_nvn[k]) : VK_FORMAT_UNDEFINED;
    at.depth = has_depth ? (Texture*)1 : nullptr;   // (never read through: whether there is one)
    at.depth_format = has_depth ? attachment_format((int)depth_nvn, (int)depth_nvn) : VK_FORMAT_UNDEFINED;
    return at;
}
/// A version 1 record's answers, numbered as answers_portable numbers them: a mesh record made with the fallback has a fragment
/// stage one further (after the generated vertex stage) and the fallback's topology. False: it cannot be told apart (its answers left
/// out) and is not used
bool state_v1_portable(StateRec& r) {
    if (!r.mesh) return true;
    const uint32_t g = r.code[2] ? 2 : 1;   // (where the fallback's generated vertex stage is: after (task,) mesh)
    bool fallback = r.topo != (uint32_t)kMeshDrawTopology;
    for (uint32_t i = 0; i < r.nanswers && i < 24; i++) fallback |= (r.answers[i] >> 28) > g;
    if (!fallback) return true;
    if (!r.nanswers) return false;
    std::vector<Program::Answer> answers(r.nanswers);
    for (uint32_t i = 0; i < r.nanswers; i++) {
        uint32_t stage = r.answers[i] >> 28;
        if (stage > g) stage--, r.answers[i] = (r.answers[i] & 0x0FFFFFFFu) | stage << 28;
        answers[i] = {(uint16_t)stage, (uint16_t)(r.answers[i] >> 12 & 0xFFFF), (uint8_t)(r.answers[i] & 0xFF), (r.answers[i] >> 8 & 1) != 0};
    }
    r.variant = answers_hash_of(answers), r.topo = (uint32_t)kMeshDrawTopology;
    return true;
}
/// A version 2 record for this device (false: it cannot be, its counts out of range or a format this GPU does not draw to)
bool state_v2_resolve(const StateRec2& v, StateRec& r) {
    if (v.nanswers > std::size(v.answers) || v.nquestions > std::size(v.questions) || v.nvattr > 16 || !targets_ok(v.n, v.samples, v.topo))
        return false;
    r = StateRec{};
    std::memcpy(r.code, v.code, sizeof r.code);
    r.variant = v.variant, r.mesh = v.mesh != 0, r.topo = v.topo;
    const Targets at = state_targets(v.n, v.samples, v.color_nvn, v.view_nvn, v.has_depth, v.depth_nvn);
    r.n = (uint32_t)at.n, r.samples = (uint32_t)at.samples, r.has_depth = at.depth != nullptr, r.depth_format = (uint32_t)at.depth_format;
    for (int k = 0; k < 8; k++) r.color_format[k] = (uint32_t)at.color_format[k];
    color_types_of(at, r.color_types);
    std::memcpy(r.blend, v.blend, sizeof r.blend);
    std::memcpy(r.vattr, v.vattr, sizeof r.vattr), r.nvattr = v.nvattr;
    std::memcpy(r.stride, v.stride, sizeof r.stride), std::memcpy(r.divisor, v.divisor, sizeof r.divisor);
    r.blend_en = v.blend_en, r.chmask = v.chmask, r.poly_mode = v.poly_mode, r.depth_clamp = v.depth_clamp, r.a2c = v.a2c;
    r.nanswers = v.nanswers, r.nquestions = v.nquestions;
    std::memcpy(r.answers, v.answers, sizeof r.answers), std::memcpy(r.questions, v.questions, sizeof r.questions);
    return formats_ok(r.n, r.color_format, r.has_depth, r.depth_format);
}
/// The records of a state list of either version, each resolved for this device (none when it is not one). *version: the file's
/// (0: not a list). Only its pipelines: the compute programs it names (StateRec2::kCompute) have nothing to resolve and are read by
/// state_list_computes; a kind this build does not know is left out
std::vector<StateRec> state_list_read(const std::string& path, int* version = nullptr) {
    std::vector<StateRec> out;
    if (version) *version = 0;
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return out;
    char magic[8];
    uint32_t size = 0;
    if (fread(magic, 8, 1, f) == 1 && fread(&size, 4, 1, f) == 1) {
        if (!memcmp(magic, kStateMagic, 8) && size == sizeof(StateRec)) {
            if (version) *version = 1;
            StateRec r;
            while (fread(&r, sizeof r, 1, f) == 1) {
                if (r.nanswers > std::size(r.answers) || r.nquestions > std::size(r.questions) || r.nvattr > 16 ||
                    !targets_ok(r.n, r.samples, r.topo) || !formats_ok(r.n, r.color_format, r.has_depth, r.depth_format) ||
                    !state_v1_portable(r))
                    continue;   // (longshot: a pipeline is made from the rest: its counts must be ones it can have)
                out.push_back(r);
            }
        } else if (!memcmp(magic, kStateMagic2, 8) && size == sizeof(StateRec2)) {
            if (version) *version = 2;
            StateRec2 v;
            StateRec r;
            while (fread(&v, sizeof v, 1, f) == 1)
                if (!v.kind && state_v2_resolve(v, r)) out.push_back(r);
        }
    }
    fclose(f);
    return out;
}
/// The compute programs a state list names, as the file has them (each maybe more than once), and nothing else of it: no record
/// resolved, no device asked (precompile_run reads the shipped list at every start for these alone, some 20 MB of it pipelines)
std::vector<uint64_t> state_list_computes(const std::string& path) {
    std::vector<uint64_t> keys;
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return keys;
    char magic[8];
    uint32_t size = 0;
    if (fread(magic, 8, 1, f) == 1 && fread(&size, 4, 1, f) == 1 && !memcmp(magic, kStateMagic2, 8) && size == sizeof(StateRec2)) {
        std::vector<StateRec2> some(256);   // (whole records only: one cut short at the end is not read)
        for (size_t n; (n = fread(some.data(), sizeof(StateRec2), some.size(), f)) > 0;)
            for (size_t i = 0; i < n; i++)
                if (some[i].kind == StateRec2::kCompute && some[i].code[0]) keys.push_back(some[i].code[0]);
    }
    fclose(f);
    return keys;
}
/// The compute programs the precompile keeps ready before play (precompile_run). which: RX_VK_PRECOMPILE_COMPUTES, null when not set.
/// keys, each once: those this install's play dispatched (longshot_computes.bin: learned) and those the shipped state list names
/// (every one of them: a list is bounded where it is made, nx2/pipeline_states.py check and read_sent, never cut short here, where
/// a program left out would only show as a stall in play; not when state_lists is false or which is "learned").
/// all: every kept compute program instead:
///  - a first start, with nothing learned yet (and whenever nothing names any, or which is "all"). The shipped list names what
///    someone's play dispatched, not what this player's will: a program it misses would be loaded and its pipeline made at its
///    first dispatch, which a first start has never done. It costs that start the memory of every program (the comment at
///    longshot_computes.bin); from the second start on only the listed ones are kept, as before;
///  - which "listed" takes the shipped list's alone on a first start too: far less memory there, and a program the list
///    misses is made at its first dispatch.
/// none: which is "none"
struct ComputePlan {
    std::unordered_set<uint64_t> keys;
    bool all = false, none = false, learned_only = false;
    size_t shipped = 0, learned = 0;   // (the keys the shipped list names, and those play dispatched here)
    size_t fresh = 0;                  // (the shipped list's that this install's play has not dispatched)
};
ComputePlan computes_plan(const char* which, bool state_lists) {
    ComputePlan plan;
    plan.learned_only = which && !strcmp(which, "learned");
    plan.keys = computes_read();
    plan.learned = plan.keys.size();
    if (state_lists && !plan.learned_only) {
        std::unordered_set<uint64_t> seen;
        for (const uint64_t k : state_list_computes(state_list_path("longshot_pipeline_states_shipped.bin")))
            if (seen.insert(k).second) plan.shipped++, plan.fresh += plan.keys.insert(k).second;
    }
    const bool listed = which && !strcmp(which, "listed");
    plan.all = which && !plan.learned_only && !listed ? !strcmp(which, "all") : listed ? plan.keys.empty() : !plan.learned;
    plan.none = !plan.all && which && !strcmp(which, "none");
    return plan;
}
std::mutex state_mu;
FILE* state_file = nullptr;
std::unordered_set<uint64_t> state_seen;
/// (state_mu held) the state list opened for this run's new pipelines, the records it holds hashed. precompile_run opens it before
/// play: the first new pipeline in play read and hashed the whole list on the thread replaying, 8-18 ms. A version 1 list (an older
/// build's) is kept as longshot_pipeline_states_v1.bin, which the prepare reads too, and this build's records start a version 2 one.
/// RX_VK_NO_STATE_LIST=1: never called
void state_open_locked() {
    const std::string path = state_list_path("longshot_pipeline_states.bin");
    bool keep = false;
    if (FILE* f = fopen(path.c_str(), "rb")) {
        char magic[8];
        uint32_t size = 0;
        const bool v2 = fread(magic, 8, 1, f) == 1 && fread(&size, 4, 1, f) == 1 && !memcmp(magic, kStateMagic2, 8) &&
                        size == sizeof(StateRec2);
        const bool v1 = !v2 && !memcmp(magic, kStateMagic, 8) && size == sizeof(StateRec);
        if (v2) {
            StateRec2 r;
            while (fread(&r, sizeof r, 1, f) == 1) state_seen.insert(state_hash(r)), keep = true;
        }
        fclose(f);
        if (v1) {
            const std::string old = state_list_path("longshot_pipeline_states_v1.bin");
            remove(old.c_str());
            if (rename(path.c_str(), old.c_str()) == 0) logf("vk: state list: the version 1 list kept as %s", old.c_str());
        }
    }
    state_file = fopen(path.c_str(), keep ? "ab" : "wb");
    if (state_file && !keep) {
        const uint32_t size = sizeof(StateRec2);
        fwrite(kStateMagic2, 8, 1, state_file), fwrite(&size, 4, 1, state_file);
    }
    // (the compute programs this install's play dispatched before, longshot_computes.bin: in the list too, each once, so that
    // the list a player sends (Save my pipeline list) names them all, not only those of the runs since this build)
    if (state_file) {
        bool added = false;
        for (const uint64_t key : computes_read()) {
            StateRec2 r{};
            r.code[0] = key, r.kind = StateRec2::kCompute;
            if (key && state_seen.insert(state_hash(r)).second) fwrite(&r, sizeof r, 1, state_file), added = true;
        }
        if (added) fflush(state_file);
    }
}
/// (the draw's state; topo: the pipeline's, pipeline_topology's) the pipeline as the game asked for it, in the list once
void state_record(const Program& p, const NvnState& s, const Targets& at, VkPrimitiveTopology topo, const uint8_t color_types[8]) {
    static const bool off = env_on("RX_VK_NO_STATE_LIST");
    if (off) return;
    (void)color_types;   // (made again from the formats: color_types_of)
    StateRec2 r{};
    std::memcpy(r.code, p.codes, sizeof r.code);   // (kept with the program: the stages' lock is not taken on the draw's path)
    if (!r.code[0] || p.compute) return;
    r.variant = portable_variant(p);
    r.mesh = p.mesh || p.fallback ? 1 : 0;
    r.topo = r.mesh ? (uint32_t)kMeshDrawTopology : (uint32_t)topo, r.n = (uint32_t)at.n, r.samples = (uint32_t)at.samples;
    for (int i = 0; i < at.n && i < 8; i++)
        if (at.color[i]) r.color_nvn[i] = (uint32_t)at.color[i]->nvn_format, r.view_nvn[i] = (uint32_t)at.color_view_nvn[i];
    r.has_depth = at.depth != nullptr;
    if (at.depth) r.depth_nvn = (uint32_t)at.depth->nvn_format;
    for (int i = 0; i < 16; i++) r.vattr[i] = s.vattr[i], r.stride[i] = s.vstream[i].stride, r.divisor[i] = s.vstream[i].divisor;
    r.nvattr = (uint32_t)s.nvattr;
    for (int i = 0; i < 8; i++) std::memcpy(&r.blend[i], &s.blend[i], 8);
    r.blend_en = (uint32_t)s.color.blend_en, r.chmask = s.chmask.mask, r.poly_mode = (uint32_t)s.poly.mode;
    r.depth_clamp = s.depth_clamp ? 1 : 0, r.a2c = s.ms.a2c ? 1 : 0;
    if (p.answers.size() <= 24 && p.questions.size() <= 32) {
        const std::vector<Program::Answer> answers = answers_portable(p);
        r.nanswers = (uint32_t)answers.size(), r.nquestions = (uint32_t)p.questions.size();
        for (size_t i = 0; i < answers.size(); i++) {
            const Program::Answer& a = answers[i];
            r.answers[i] = (uint32_t)(a.stage & 0xF) << 28 | (uint32_t)(a.desc & 0xFFFF) << 12 | (a.image ? 1u : 0u) << 8 | a.type;
        }
        std::memcpy(r.questions, p.questions.data(), p.questions.size());
    }
    const uint64_t h = state_hash(r);
    std::lock_guard lk(state_mu);
    if (!state_file) state_open_locked();
    if (state_file && state_seen.insert(h).second) fwrite(&r, sizeof r, 1, state_file), fflush(state_file);
}
/// (a compute program's first dispatch of this run: dispatch) the program in the list once, by its key alone, as a kCompute record
void state_record_compute(uint64_t key) {
    static const bool off = env_on("RX_VK_NO_STATE_LIST");
    if (off || !key) return;
    StateRec2 r{};
    r.code[0] = key, r.kind = StateRec2::kCompute;
    const uint64_t h = state_hash(r);
    std::lock_guard lk(state_mu);
    if (!state_file) state_open_locked();
    if (state_file && state_seen.insert(h).second) fwrite(&r, sizeof r, 1, state_file), fflush(state_file);
}
/// (longshot) The player's own state list as it is now, whole records only (state_mu held, so no record is half written): what
/// the menu's Save my pipeline list zips (vk_menu.cpp). *present: whether there is one
std::string state_list_bytes(bool* present) {
    std::lock_guard lk(state_mu);
    if (state_file) fflush(state_file);
    std::string bytes;
    *present = false;
    if (FILE* f = fopen(state_list_path("longshot_pipeline_states.bin").c_str(), "rb")) {
        *present = true;
        char b[1 << 16];
        for (size_t n; (n = fread(b, 1, sizeof b, f)) > 0;) bytes.append(b, n);
        fclose(f);
    }
    return bytes;
}
/// Every pipeline of the state lists (the player's own and the shipped one): its program translated
/// when the program cache lacks it, then noted in longshot_pipelines.bin for precompile_run to build. RX_VK_NO_STATE_LIST=1: off
// ---- (LP1, 2026-11-25) The state list's own count, for the start-up screen and the log: it ran with none in a full preparation, and
// its reading and noting parts had none at all (the screen stood at "N / N shaders" for minutes, 23.log, 25.log). Its three
// parts: 1 the list's programs translated, 2 the programs read in from the program cache, 3 the pipelines noted ----
std::atomic<int> list_phase{0};
std::atomic<size_t> list_done{0}, list_total{0};
}  // namespace (the file's unnamed one, left for this: vk_main.cpp links to it)
void state_list_progress(int* phase, size_t* done, size_t* total) {
    *phase = list_phase.load(std::memory_order_relaxed);
    *done = list_done.load(std::memory_order_relaxed), *total = list_total.load(std::memory_order_relaxed);
}
namespace {   // (the file's unnamed namespace again)
void state_list_prepare(void (*progress)(size_t done, size_t total), bool open_seed = false) {
    if (env_on("RX_VK_NO_STATE_LIST")) return;
    struct NotesHeld {   // (NB1: the notes this makes go out together, at the end, whichever way it returns)
        NotesHeld() { notes_hold(true); }
        ~NotesHeld() { notes_hold(false); }
    } notes_held_here;
    struct ListCount {   // (LP1: the count back to none, whichever way it returns)
        ~ListCount() { list_phase.store(0), list_done.store(0), list_total.store(0); }
    } list_count_here;
    remove((pipe_notes_path().substr(0, pipe_notes_path().find_last_of("\\/") + 1) + "longshot_load_start.txt").c_str());
    remove((pipe_notes_path().substr(0, pipe_notes_path().find_last_of("\\/") + 1) + "longshot_load_start.txt.waited").c_str());   // (a preparation: loads at create are tried again, load_default.h load_fallback_path)
    const auto t0 = std::chrono::steady_clock::now();
    int shipped_version = 0;
    // (the shipped list's compute programs are not pipelines to note: precompile_run keeps them ready, computes_plan)
    std::vector<StateRec> recs = state_list_read(state_list_path("longshot_pipeline_states_shipped.bin"), &shipped_version);
    const size_t shipped = recs.size();
    // (the player's own: this build's, and an older build's version 1 list, state_open_locked)
    for (const char* own : {"longshot_pipeline_states.bin", "longshot_pipeline_states_v1.bin"})
        for (const StateRec& r : state_list_read(state_list_path(own))) recs.push_back(r);
    if (recs.empty() || (open_seed && !seed_open())) return;
    // the programs: each once (by its stages and the types it was translated for)
    struct Want { const StateRec* r; uint64_t key = 0; };
    std::vector<Want> want;
    std::unordered_map<uint64_t, size_t> by_program;
    std::vector<size_t> rec_program(recs.size());
    for (size_t i = 0; i < recs.size(); i++) {
        const StateRec& r = recs[i];
        uint64_t h = 0xCBF29CE484222325ull;
        const auto add = [&h](const void* d, size_t n) {
            for (size_t k = 0; k < n; k++) h = (h ^ ((const uint8_t*)d)[k]) * 1099511628211ull;
        };
        add(r.code, sizeof r.code), add(&r.mesh, 4), add(r.color_types, 8);
        for (int k = 0; k < 16; k++) {   // (the input types, not the formats: what the program key holds)
            const uint8_t t = (uint8_t)attribute_type_of(r.vattr[k]);
            add(&t, 1);
        }
        const auto [it, fresh] = by_program.emplace(h, want.size());
        if (fresh) want.push_back({&r});
        rec_program[i] = it->second;
    }
    // The texture variants that need translation are only known after loading the base programs.
    size_t done = 0, total = want.size() + recs.size();
    std::mutex progress_mu;
    const auto report_done = [&] {
        list_done.fetch_add(1, std::memory_order_relaxed);   // (LP1)
        if (progress) {
            std::lock_guard<std::mutex> lock(progress_mu);
            progress(++done, total);
        }
    };
    list_total.store(want.size()), list_done.store(0), list_phase.store(1);   // (LP1: the programs to translate)
    if (progress) progress(0, total);
    std::atomic<size_t> next{0}, made{0}, missing{0};
    const auto worker = [&] {
        ub_thread_off();   // (a background thread: see ub_thread_off; the pipeline state list's builds raced the replay's updates)
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        for (;;) {
            const size_t i = next++;
            if (i >= want.size()) return;
            const StateRec& r = *want[i].r;
            std::unique_ptr<Program> p;
            // (a mesh program: native or the mesh fallback's, as this GPU draws it (seed_translate); one with a header-only stage is
            // made in play)
            if (!r.code[3]) p = seed_program_of(r.code, r.mesh != 0, r.vattr, r.color_types, &want[i].key);
            if (!want[i].key) missing++;
            if (p) {
                if (!p->failed) made++;
                for (Stage& st : p->stages)
                    if (st.module) vkDestroyShaderModule(dev.device, st.module, nullptr);
            }
            report_done();
        }
    };
    std::vector<std::thread> threads;
    for (unsigned i = 0; i < std::clamp(prepare_cpus(), 1u, 32u); i++) threads.emplace_back(worker);
    for (std::thread& t : threads) t.join();
    // then each pipeline, noted as a draw would note it
    std::unordered_set<uint64_t> keys;
    for (const Want& w : want)
        if (w.key) keys.insert(w.key);
    // (these keys only: the kept compute programs stay on disk for precompile_run, which builds their pipelines)
    list_total.store(keys.size()), list_done.store(0), list_phase.store(2);   // (LP1: the programs read in)
    program_cache_load_some(keys, [](Program& p) {
        ensure_layout(p);
        list_done.fetch_add(1, std::memory_order_relaxed);
    }, false);
    // the variants made by other textures (the seed's are for nothing bound): translated with the answers the game's gave
    // (a record with variant 0 and no answers or questions stands for the variant nothing bound makes: a list converted from records
    // that hold no texture answers has those; a program without textures has variant 0 already, and is found as it is)
    const auto plain = [](const StateRec& r) { return !r.variant && !r.nanswers && !r.nquestions; };
    std::vector<size_t> variant_of;   // (a record of each variant the cache lacks)
    size_t plain_wanted = 0;
    {
        std::unordered_set<uint64_t> seen;
        for (size_t i = 0; i < recs.size(); i++) {
            const StateRec& r = recs[i];
            const uint64_t key = want[rec_program[i]].key;
            // (a plain record: the variant nothing bound makes has the hash of its answers, not 0, so it is looked up by them:
            // loaded from the program cache already, it is not translated, and saved, again)
            if (key && (r.nanswers || r.nquestions || plain(r)) && !program_find_portable(key, r.variant) &&
                !(plain(r) && program_find_plain(key)) && seen.insert(mix(key, r.variant)).second)
                variant_of.push_back(i), plain_wanted += plain(r);
        }
    }
    total = want.size() + variant_of.size();
    if (progress) progress(done, total);
    std::atomic<size_t> variants_made{0};
    std::vector<const Program*> made_plain(variant_of.size());   // (each worker writes its own records' only)
    next = 0;
    const auto variant_worker = [&] {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        for (;;) {
            const size_t i = next++;
            if (i >= variant_of.size()) return;
            const StateRec& r = recs[variant_of[i]];
            const Program* p = nullptr;
            if (plain(r)) {
                p = made_plain[i] = seed_plain_of(r.code, r.mesh != 0, r.vattr, r.color_types);
            } else {
                std::vector<uint8_t> questions(r.questions, r.questions + r.nquestions);
                std::vector<Program::Answer> answers(r.nanswers);
                for (uint32_t k = 0; k < r.nanswers; k++)
                    answers[k] = {(uint16_t)(r.answers[k] >> 28), (uint16_t)(r.answers[k] >> 12 & 0xFFFF), (uint8_t)(r.answers[k] & 0xFF),
                                  (r.answers[k] >> 8 & 1) != 0};
                p = seed_variant_of(r.code, r.mesh != 0, r.vattr, r.color_types, questions, answers);
                if (p && portable_variant(*p) == r.variant) variants_made++;
            }
            if (p) ensure_layout(const_cast<Program&>(*p));
            report_done();
        }
    };
    threads.clear();
    for (unsigned i = 0; i < std::clamp(prepare_cpus(), 1u, 32u); i++) threads.emplace_back(variant_worker);
    for (std::thread& t : threads) t.join();
    std::unordered_map<uint64_t, const Program*> plain_of;   // (by program key: the variant nothing bound makes)
    for (size_t i = 0; i < variant_of.size(); i++)
        if (made_plain[i]) plain_of.emplace(want[rec_program[variant_of[i]]].key, made_plain[i]);
    size_t noted_n = 0, no_variant = 0, noted_mesh = 0, noted_fallback = 0, noted_plain = 0, added = 0;
    auto s = std::make_unique<NvnState>();
    list_total.store(recs.size()), list_done.store(0), list_phase.store(3);   // (LP1: the pipelines noted)
    for (size_t i = 0; i < recs.size(); i++) {
        list_done.store(i, std::memory_order_relaxed);
        const StateRec& r = recs[i];
        const uint64_t key = want[rec_program[i]].key;
        if (!key) continue;
        const Program* p = program_find_portable(key, r.variant);
        if (!p && plain(r)) {   // (made now, or loaded from the program cache)
            const auto it = plain_of.find(key);
            p = it != plain_of.end() ? it->second : program_find_plain(key);
            noted_plain += p != nullptr;
        }
        if (!p) {
            no_variant++;
            continue;
        }
        *s = NvnState{};
        for (int k = 0; k < 16; k++) s->vattr[k] = r.vattr[k], s->vstream[k].stride = r.stride[k], s->vstream[k].divisor = r.divisor[k];
        s->nvattr = (int)r.nvattr;
        for (int k = 0; k < 8; k++) std::memcpy(&s->blend[k], &r.blend[k], 8);
        s->color.blend_en = r.blend_en, s->chmask.mask = r.chmask, s->poly.mode = r.poly_mode;
        s->depth_clamp = r.depth_clamp != 0, s->ms.a2c = (uint8_t)r.a2c;
        Targets at{};
        at.n = (int)r.n, at.samples = (VkSampleCountFlagBits)r.samples, at.depth_format = (VkFormat)r.depth_format;
        at.depth = r.has_depth ? (Texture*)1 : nullptr;   // (never read through: whether there is one)
        for (int k = 0; k < 8; k++) at.color_format[k] = (VkFormat)r.color_format[k];
        if (!p->layout) ensure_layout(const_cast<Program&>(*p));
        const VkPrimitiveTopology topo = pipeline_topology(*p, (VkPrimitiveTopology)r.topo);   // (the draw's: the fallback's own)
        added += pipeline_note(pipeline_key(*p, *s, at, topo), *p, *s, at, topo);
        noted_n++;
        noted_mesh += p->mesh, noted_fallback += p->fallback;
    }
    logf("vk: state list: %zu pipelines (%zu shipped, version %d), %zu programs (%zu translated now, %zu with stages not in the seed), "
         "%zu variants by their textures (%zu made), %zu by nothing bound (%zu made), %zu noted (%zu native mesh, %zu mesh fallback, "
         "%zu by nothing bound), %zu whose program variant was not made, in %.1f s", recs.size(), shipped, shipped_version, want.size(),
         made.load(), missing.load(), variant_of.size() - plain_wanted, variants_made.load(), plain_wanted, plain_of.size(), noted_n,
         noted_mesh, noted_fallback, noted_plain, no_variant, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    // (longshot, ported from Hookshot 0824d761, NotRexed) Only new notes take the marker that every note's pipeline is in the
    // pipeline cache (precompile_covers_notes): they are added here without their pipelines, and precompile_run builds them. It
    // was removed at every call, and the preparation after every build calls this: each update, even one that changed no shader,
    // left the next start to build every noted pipeline again ("Loading pipelines", 44,000 upstream, minutes on a slower PC)
    // after the preparation had already built them in its own process. A list that notes nothing new leaves the marker, and the
    // start loads at create
    if (added) {
        remove(precompile_built_path().c_str());
        logf("vk: state list: %zu pipelines not noted before: the next start builds them into the pipeline cache", added);
    }
    if (open_seed && !env_on("RX_VK_SEED_CHECK")) seed_close();
}

// ---- (longshot) Stage libraries, as TotK Recomp's runtime/vk_pipeline.c: the part of a pipeline that costs is its shaders, and with
// VK_EXT_graphics_pipeline_library they are built apart from what a draw adds (vertex layout, target formats). prepare_run builds
// each program's two shader libraries once, for the driver's own cache to keep; a draw that needs a pipeline nothing has built gets
// them back from that cache, links them on the spot, and draws at once. The worker's full build then takes over. Needs the blend,
// polygon, clamp and alpha-to-coverage state dynamic, or those would be in the libraries too. RX_VK_GPL=1: on
// (a library the driver does not have compiled is not compiled in the draw: asked for with
// VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT, it comes back at once either way. Cold, the draw is left out or waits
// for the worker's full build, as without libraries, and a worker builds the library after it, for the program's next pipeline.
// Needs pipelineCreationCacheControl. RX_VK_GPL_SYNC (set to anything): compiled in the draw, as before) ----
bool gpl_wanted() {
    static const bool on = dev.graphics_pipeline_library && dev.eds3_blend && dev.eds3_polygon && dev.eds3_clamp && dev.eds3_a2c &&
                           env_on("RX_VK_GPL");   // (off until the driver step is safe: linked cold, the libraries stall the draw)
    return on;
}
bool gpl_ask_only() {
    static const bool on = dev.vk13.pipelineCreationCacheControl && !env_on("RX_VK_GPL_SYNC");
    return on;
}
std::mutex gpl_mu;
std::unordered_map<uint64_t, VkPipeline> gpl_libs;   // (null: cold and a worker's to build, or it failed. Not asked for again)
/// cold_key: set to the library's key when the driver would have had to compile it (the caller has a worker build it: gpl_build_cold)
VkPipeline gpl_part(const Program& p, const NvnState& s, const Targets& at, VkPrimitiveTopology topo, int part, uint64_t key,
                    uint64_t* cold_key) {
    key = mix(key, (uint64_t)part);
    {
        std::lock_guard lk(gpl_mu);
        if (auto it = gpl_libs.find(key); it != gpl_libs.end()) return it->second;
    }
    const bool ask = (part == 1 || part == 2) && gpl_ask_only();   // (the two with shaders in them)
    bool cold = false;
    VkPipeline made = build_graphics(p, s, at, topo, part, ask ? &cold : nullptr);
    if (ask && made) st_lib_hits++;
    st_lib_cold += cold;
    std::lock_guard lk(gpl_mu);
    const auto [it, fresh] = gpl_libs.emplace(key, made);
    if (!fresh && made) vkDestroyPipeline(dev.device, made, nullptr);
    if (fresh && cold && cold_key) *cold_key = key;
    return it->second;
}
/// (a worker's: a library gpl_part found cold. One that fails stays null, so it is built once at most)
void gpl_build_cold(const Program& p, const NvnState& s, const Targets& at, VkPrimitiveTopology topo, int part, uint64_t key) {
    const auto t0 = std::chrono::steady_clock::now();
    const VkPipeline made = build_graphics(p, s, at, topo, part);
    // (what the cold libraries cost the workers: their jobs are in the one queue with the pipelines and translations of the
    // draws left out, and nothing else says how long those waited behind them)
    st_lib_build_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    if (!made) return;
    st_lib_built++;
    std::lock_guard lk(gpl_mu);
    gpl_libs[key] = made;
}
/// cold: the keys of the pre-rasterization and fragment libraries this call found cold (0: not)
VkPipeline gpl_link(const Program& p, const NvnState& s, const Targets& at, VkPrimitiveTopology topo, uint64_t cold[2]) {
    if (at.n < 0 || at.n > 8) return VK_NULL_HANDLE;   // (longshot: at most 8 colour targets)
    const uint64_t program = mix(p.key, p.variant);
    uint64_t input = (uint64_t)topology_class(topo) + 1;
    if (!p.mesh && !p.fallback) {
        const Shader::Info& vs = p.stages[0].info;
        for (int i = 0; i < 16; i++)
            input = mix(input, vs.loads.Generic(i) ? (uint64_t)s.vattr[i] << 8 | (i < s.nvattr) : 0);
        for (int i = 0; i < 16; i++) input = mix(input, (uint64_t)s.vstream[i].divisor);
    }
    uint64_t output = (uint64_t)at.samples << 8 | (uint64_t)at.n;
    for (int i = 0; i < at.n; i++) output = mix(output, (uint64_t)at.color_format[i]);
    output = mix(output, at.depth ? (uint64_t)at.depth_format : 0);
    VkPipeline libs[4];
    uint32_t n = 0;
    if (!p.mesh) libs[n++] = gpl_part(p, s, at, topo, 0, input, nullptr);
    libs[n++] = gpl_part(p, s, at, topo, 1, program, &cold[0]);
    libs[n++] = gpl_part(p, s, at, topo, 2, mix(program, (uint64_t)at.samples), &cold[1]);
    libs[n++] = gpl_part(p, s, at, topo, 3, output, nullptr);
    for (uint32_t i = 0; i < n; i++)
        if (!libs[i]) return VK_NULL_HANDLE;
    VkPipelineLibraryCreateInfoKHR li{VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR};
    li.libraryCount = n;
    li.pLibraries = libs;
    VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    ci.pNext = &li;
    ci.layout = p.layout;
    VkPipeline pl = VK_NULL_HANDLE;
    IntelDriverGate gate;
    if (guarded_graphics(VK_NULL_HANDLE, &ci, &pl) != VK_SUCCESS) return VK_NULL_HANDLE;
    return pl;
}

/// The pipeline entry of a draw (a new one is queued for a worker; RX_VK_SYNC_PIPELINES=1 builds it here)
/// What a graphics pipeline was built from, so the next draw of the same material does not hash it again
struct PipeFast {
    bool on = false;
    PipeEntry* pe = nullptr;
    uint64_t prog = 0, variant = 0;
    int topo = 0, n = 0, nvattr = 0;
    uint32_t samples = 0, depth = 0, blend_en = 0, chmask = 0, poly = 0, clamp = 0, a2c = 0;
    uint32_t formats[8]{}, vattr[16]{}, div[16]{};
    uint64_t blend[8]{};
};
thread_local PipeFast pipe_fast[2];

static_assert(VK_SHADER_STAGE_VERTEX_BIT == pipe_fast::kVkStageVertexBit &&
              VK_SHADER_STAGE_FRAGMENT_BIT == pipe_fast::kVkStageFragmentBit);
TLS_OBJECT(pipe_fast_tls, pipe_fast::StateT<PipeEntry>)
thread_local int pipe_fast_mode = 1;
thread_local pipe_fast::Stats pipe_fast_flushed{};
thread_local uint64_t pipe_fast_recordings = 0;
std::atomic<uint64_t> st_pf_calls{0}, st_pf_l1_hits{0}, st_pf_l1_misses{0}, st_pf_mine_hits{0},
    st_pf_loads_hits{0}, st_pf_loads_misses{0}, st_pf_checks{0}, st_pf_key_mismatches{0}, st_pf_mismatches{0};

int parse_pipe_fast_env() {
    const char* e = getenv("RX_VK_PIPE_FAST");
    if (!e || !*e) return 1;
    if (std::strcmp(e, "check") == 0 || std::strcmp(e, "2") == 0) return 2;
    return env_value_off(e) ? 0 : 1;
}

void pipe_fast_flush_stats() {
    if (!pipe_fast_tls_tls) return;
    const pipe_fast::Stats& cur = pipe_fast_tls_tls->stats;
    pipe_fast::Stats& prev = pipe_fast_flushed;
    auto flush = [](std::atomic<uint64_t>& dst, uint64_t now, uint64_t& was) {
        const uint64_t d = now - was;
        if (d) {
            dst.fetch_add(d, std::memory_order_relaxed);
            was = now;
        }
    };
    flush(st_pf_calls, cur.calls, prev.calls);
    flush(st_pf_l1_hits, cur.l1_hits, prev.l1_hits);
    flush(st_pf_l1_misses, cur.l1_misses, prev.l1_misses);
    flush(st_pf_mine_hits, cur.mine_hits, prev.mine_hits);
    flush(st_pf_loads_hits, cur.loads_hits, prev.loads_hits);
    flush(st_pf_loads_misses, cur.loads_misses, prev.loads_misses);
    flush(st_pf_checks, cur.checks, prev.checks);
    flush(st_pf_key_mismatches, cur.key_mismatches, prev.key_mismatches);
    flush(st_pf_mismatches, cur.mismatches, prev.mismatches);
}

void pipe_fast_log(const char* why) {
    pipe_fast_flush_stats();
    const uint64_t calls = st_pf_calls.load(std::memory_order_relaxed);
    const uint64_t hits = st_pf_l1_hits.load(std::memory_order_relaxed);
    const uint64_t misses = st_pf_l1_misses.load(std::memory_order_relaxed);
    const uint64_t mine_hits = st_pf_mine_hits.load(std::memory_order_relaxed);
    const uint64_t loads_hits = st_pf_loads_hits.load(std::memory_order_relaxed);
    const uint64_t loads_misses = st_pf_loads_misses.load(std::memory_order_relaxed);
    const uint64_t checks = st_pf_checks.load(std::memory_order_relaxed);
    const uint64_t key_mm = st_pf_key_mismatches.load(std::memory_order_relaxed);
    const uint64_t pe_mm = st_pf_mismatches.load(std::memory_order_relaxed);
    if (!calls && !checks && !key_mm && !pe_mm) return;
    const double hit_pct = calls ? (100.0 * (double)hits / (double)calls) : 0.0;
    logf("vk: [pipe_fast] %s: mode=%d calls=%llu l1_hits=%llu (%.1f%%) l1_misses=%llu mine_hits=%llu "
         "loads_hits=%llu loads_misses=%llu checks=%llu key_mismatches=%llu mismatches=%llu",
         why, pipe_fast_mode, (unsigned long long)calls, (unsigned long long)hits, hit_pct,
         (unsigned long long)misses, (unsigned long long)mine_hits, (unsigned long long)loads_hits,
         (unsigned long long)loads_misses, (unsigned long long)checks, (unsigned long long)key_mm,
         (unsigned long long)pe_mm);
}

void pipe_fast_begin_recording() {
    static const int env = parse_pipe_fast_env();
    // (Longshot #2991 port: 0 off, 1 on. Its check mode (2) keys this thread's map by the bare key, not by the program
    // object's as graphics_pipeline does here (ProjectReLink e894874): not offered)
    pipe_fast_mode = std::clamp(env, 0, 1);
    if (pipe_fast_mode != 0) (void)pipe_fast_tls();
    pipe_fast_flush_stats();
    if (++pipe_fast_recordings % 60 == 0 && (pipe_fast_mode == 2 || st_pf_checks.load(std::memory_order_relaxed))) {
        pipe_fast_log("periodic");
    }
}

[[gnu::noinline]] void pipe_fast_check_record(pipe_fast::StateT<PipeEntry>& st, const Program& p, const Targets& at,
                                              uint8_t eds_mask, uint64_t fast_key, uint64_t base_key,
                                              PipeEntry* fast_pe, PipeEntry* base_pe, bool l1_hit) {
    st.stats.checks++;
    if (fast_key != base_key) {
        st.stats.key_mismatches++;
        const uint64_t n = st_pf_key_mismatches.fetch_add(1, std::memory_order_relaxed) + 1;
        pipe_fast_flushed.key_mismatches = st.stats.key_mismatches;
        if (n <= 20) {
            logf("vk: [pipe_fast] key mismatch: prog=%016llx var=%016llx fast=%016llx base=%016llx "
                 "(mesh=%d fb=%d n=%d eds=%#x)",
                 (unsigned long long)p.key, (unsigned long long)p.variant,
                 (unsigned long long)fast_key, (unsigned long long)base_key,
                 p.mesh ? 1 : 0, p.fallback ? 1 : 0, at.n, (unsigned)eds_mask);
        }
    }
    if (fast_pe != base_pe) {
        st.stats.mismatches++;
        const uint64_t n = st_pf_mismatches.fetch_add(1, std::memory_order_relaxed) + 1;
        pipe_fast_flushed.mismatches = st.stats.mismatches;
        if (n <= 20) {
            logf("vk: [pipe_fast] pe mismatch: prog=%016llx var=%016llx fast_pe=%p base_pe=%p "
                 "(l1_hit=%d fast_key=%016llx base_key=%016llx)",
                 (unsigned long long)p.key, (unsigned long long)p.variant,
                 (void*)fast_pe, (void*)base_pe, l1_hit ? 1 : 0,
                 (unsigned long long)fast_key, (unsigned long long)base_key);
        }
    }
}

/// (longshot) the stage a graphics pipeline's vertex input comes from (a fallback program's first stage is a compute one)
const Shader::Info* vertex_info(const Program& p) {
    for (const Stage& st : p.stages)
        if (st.vk_stage == VK_SHADER_STAGE_VERTEX_BIT) return &st.info;
    return p.stages.empty() ? nullptr : &p.stages[0].info;
}

/// What a draw's pipeline key is made from (draw_key.h KeyInputs), read out of the program, the state, the targets and the
/// device. Each word is the one the key always mixed in, cast as it was there: the keys are in players' pipeline lists and caches
KeyInputs key_inputs(const Program& p, const NvnState& s, const Targets& at, VkPrimitiveTopology topo) {
    KeyInputs k;
    k.prog = p.key, k.variant = p.variant;
    k.topo_class = (uint64_t)topology_class(topo), k.samples = (uint64_t)at.samples;
    k.vertex_input = !p.mesh && !p.fallback;
    if (k.vertex_input) {
        const Shader::Info& vs = *vertex_info(p);
        for (int i = 0; i < 16; i++) {
            if (vs.loads.Generic(i)) k.loads |= 1u << i;
            k.vattr[i] = (uint64_t)s.vattr[i], k.divisor[i] = (uint64_t)s.vstream[i].divisor;
        }
        k.nvattr = s.nvattr;
    }
    k.n = at.n;
    for (int i = 0; i < at.n; i++) {
        k.color_format[i] = (uint64_t)at.color_format[i];
        std::memcpy(&k.blend[i], &s.blend[i], 8);
    }
    k.depth_format = (uint64_t)at.depth_format;
    k.blend_en = s.color.blend_en;
    k.eds3_blend = dev.eds3_blend, k.eds3_polygon = dev.eds3_polygon, k.eds3_clamp = dev.eds3_clamp, k.eds3_a2c = dev.eds3_a2c;
    if (!k.eds3_blend)
        for (int i = 0; i < at.n; i++) k.write_masks |= (uint64_t)target_write_mask(p, s, i) << (4 * i);
    k.poly_mode = (uint64_t)s.poly.mode, k.depth_clamp = (uint64_t)s.depth_clamp, k.a2c = (uint64_t)s.ms.a2c;
    return k;
}
/// A graphics pipeline's key: what is baked into it (the rest is dynamic state). The arithmetic is draw_key.h's
uint64_t pipeline_key(const Program& p, const NvnState& s, const Targets& at, VkPrimitiveTopology topo) {
    if (at.n < 0 || at.n > 8) return 0;   // (longshot: at most 8 colour targets)
    return pipeline_key(key_inputs(p, s, at, topo));
}

bool predicted_key(uint64_t key);   // (the predicted pipelines' keys, below)
void predicted_use(int how);
PipeEntry* graphics_pipeline(const Program& p, const NvnState& s, const Targets& at, VkPrimitiveTopology topo, const uint8_t color_types[8]) {
    {   // (PR1: a new area's sweep, on this thread, the one the table is used on; then this thread's tables forget what it let go:
        // the two last pipelines, the map of this thread's and, Longshot #2991 port, the L1 that points into the cache too)
        static thread_local uint32_t pr_seen = 0;
        if (pr_sweep_req.load(std::memory_order_relaxed)) [[unlikely]] pipeline_sweep();
        const uint32_t ep = pr_epoch.load(std::memory_order_acquire);
        if (ep != pr_seen) [[unlikely]] {
            pr_seen = ep;
            pipe_fast[0].on = pipe_fast[1].on = false;
            auto& pst = pipe_fast_tls();
            pst.mine.clear();
            for (auto& set : pst.l1)
                for (auto& w : set) w = {};
            std::memset(pst.l1_mru, 0, sizeof pst.l1_mru);
        }
    }
    // the key: what is baked into it (the rest is dynamic state)
    // (longshot: and which variant: p.key is the same for all the variants of a program by its textures' types, and a draw of
    // one ran another's shaders under its own descriptors)
    const int mode = pipe_fast_mode;
    const int topo_c = topology_class(topo);
    uint8_t eds_mask = 0;
    uint16_t vloads_mask = 0;
    uint32_t fs_write_mask = 0;
    uint64_t key = 0;
    mkwvk::pipe_fast::StateT<PipeEntry>* pf_st_ptr = nullptr;
    auto remember_base = [&](PipeEntry* e, const uint32_t formats[8], const uint32_t vattr[16], const uint32_t divs[16],
                             uint32_t blend_en, const uint64_t blend[8], uint32_t chmask, uint32_t poly, uint32_t clamp, uint32_t a2c) {
        if (!e) return;
        if (!(pipe_fast[0].on && pipe_fast[0].pe == e)) pipe_fast[1] = pipe_fast[0];
        PipeFast& f = pipe_fast[0];
        f.on = true, f.pe = e, f.prog = (uint64_t)(uintptr_t)&p, f.variant = p.variant, f.topo = topo_c;
        f.samples = (uint32_t)at.samples, f.n = at.n, f.depth = (uint32_t)at.depth_format, f.nvattr = s.nvattr;
        f.blend_en = blend_en, f.chmask = chmask, f.poly = poly, f.clamp = clamp, f.a2c = a2c;
        std::memcpy(f.formats, formats, sizeof f.formats);
        std::memcpy(f.vattr, vattr, sizeof f.vattr);
        std::memcpy(f.div, divs, sizeof f.div);
        std::memcpy(f.blend, blend, sizeof f.blend);
    };
    if (mode == 0) {
        uint32_t formats[8]{};
        uint32_t vattr[16]{}, divs[16]{};
        uint64_t blend[8]{};
        for (int i = 0; i < 8 && i < at.n; i++) formats[i] = (uint32_t)at.color_format[i];
        for (int i = 0; i < 16; i++) vattr[i] = s.vattr[i], divs[i] = s.vstream[i].divisor;
        for (int i = 0; i < 8; i++) std::memcpy(&blend[i], &s.blend[i], 8);
        const uint32_t blend_en = (uint32_t)s.color.blend_en, chmask = s.chmask.mask, poly = (uint32_t)s.poly.mode;
        const uint32_t clamp = s.depth_clamp ? 1u : 0u, a2c = s.ms.a2c ? 1u : 0u;
        for (const PipeFast& f : pipe_fast)
            if (f.on && f.pe &&
                pipe_same((uint64_t)(uintptr_t)&p, p.variant, topo_c, (uint32_t)at.samples, at.n, (uint32_t)at.depth_format,
                          formats, s.nvattr, vattr, divs, blend_en, blend, chmask, poly, clamp, a2c, f.prog, f.variant, f.topo,
                          f.samples, f.n, f.depth, f.formats, f.nvattr, f.vattr, f.div, f.blend_en, f.blend, f.chmask, f.poly,
                          f.clamp, f.a2c)) {
                FINE_N(FC_PIPE_FAST, 1);
                return f.pe;
            }
        key = pipeline_key(p, s, at, topo);
        pf_st_ptr = &pipe_fast_tls();
    } else {
        pf_st_ptr = &pipe_fast_tls();
        mkwvk::pipe_fast::StateT<PipeEntry>& pf_st = *pf_st_ptr;
        auto& mine = pf_st.mine;
        eds_mask = mkwvk::pipe_fast::make_eds_mask(dev.eds3_blend, dev.eds3_polygon, dev.eds3_clamp, dev.eds3_a2c);
        pf_st.stats.calls++;
        PipeEntry* fast_l1_pe = mkwvk::pipe_fast::lookup(pf_st, p, s, at, topo_c, eds_mask);
        if (fast_l1_pe) {
            pf_st.stats.l1_hits++;
            if (mode == 1) {
                FINE_N(FC_PIPE_FAST, 1);
                return fast_l1_pe;
            }
        } else {
            pf_st.stats.l1_misses++;
        }
        key = mkwvk::pipe_fast::compute_pipeline_key(pf_st, p, s, at, topo_c, eds_mask, &vloads_mask, &fs_write_mask);
        if (mode == 2) {
            uint32_t formats[8]{};
            uint32_t vattr[16]{}, divs[16]{};
            uint64_t blend[8]{};
            for (int i = 0; i < 8 && i < at.n; i++) formats[i] = (uint32_t)at.color_format[i];
            for (int i = 0; i < 16; i++) vattr[i] = s.vattr[i], divs[i] = s.vstream[i].divisor;
            for (int i = 0; i < 8; i++) std::memcpy(&blend[i], &s.blend[i], 8);
            const uint32_t blend_en = (uint32_t)s.color.blend_en, chmask = s.chmask.mask, poly = (uint32_t)s.poly.mode;
            const uint32_t clamp = s.depth_clamp ? 1u : 0u, a2c = s.ms.a2c ? 1u : 0u;
            PipeEntry* base_l1_pe = nullptr;
            for (const PipeFast& f : pipe_fast)
                if (f.on && f.pe &&
                    pipe_same((uint64_t)(uintptr_t)&p, p.variant, topo_c, (uint32_t)at.samples, at.n, (uint32_t)at.depth_format,
                              formats, s.nvattr, vattr, divs, blend_en, blend, chmask, poly, clamp, a2c, f.prog, f.variant, f.topo,
                              f.samples, f.n, f.depth, f.formats, f.nvattr, f.vattr, f.div, f.blend_en, f.blend, f.chmask, f.poly,
                              f.clamp, f.a2c)) {
                    base_l1_pe = f.pe;
                    break;
                }
            const uint64_t base_key = pipeline_key(p, s, at, topo);
            PipeEntry* fast_pe = fast_l1_pe;
            if (!fast_pe) {
                if (auto m = mine.find(key); m != mine.end()) fast_pe = m->second;
                else if (auto it = pipelines.find(key); it != pipelines.end()) fast_pe = it->second.get();
            }
            PipeEntry* base_pe = base_l1_pe;
            if (!base_pe) {
                if (auto m = mine.find(base_key); m != mine.end()) base_pe = m->second;
                else if (auto it = pipelines.find(base_key); it != pipelines.end()) base_pe = (mine[base_key] = it->second.get());
            }
            pipe_fast_check_record(pf_st, p, at, eds_mask, key, base_key, fast_pe, base_pe, fast_l1_pe != nullptr);
            key = base_key;
            if (base_pe) {
                if (!fast_l1_pe) mkwvk::pipe_fast::store(pf_st, base_pe, p, s, at, topo_c, eds_mask, vloads_mask, fs_write_mask);
                if (!base_l1_pe) remember_base(base_pe, formats, vattr, divs, blend_en, blend, chmask, poly, clamp, a2c);
                if (fast_l1_pe) FINE_N(FC_PIPE_FAST, 1);
                else FINE_X(FC_PIPE_MAP, 1);
                return base_pe;
            }
        }
    }
    mkwvk::pipe_fast::StateT<PipeEntry>& pf_st = *pf_st_ptr;
    auto& mine = pf_st.mine;
    auto remember = [&](PipeEntry* e) {
        if (!e) return e;
        if (mode != 0) mkwvk::pipe_fast::store(pf_st, e, p, s, at, topo_c, eds_mask, vloads_mask, fs_write_mask);
        if (mode != 1) {
            uint32_t formats[8]{};
            uint32_t vattr[16]{}, divs[16]{};
            uint64_t blend[8]{};
            for (int i = 0; i < 8 && i < at.n; i++) formats[i] = (uint32_t)at.color_format[i];
            for (int i = 0; i < 16; i++) vattr[i] = s.vattr[i], divs[i] = s.vstream[i].divisor;
            for (int i = 0; i < 8; i++) std::memcpy(&blend[i], &s.blend[i], 8);
            remember_base(e, formats, vattr, divs, (uint32_t)s.color.blend_en, blend, s.chmask.mask,
                          (uint32_t)s.poly.mode, s.depth_clamp ? 1u : 0u, s.ms.a2c ? 1u : 0u);
        }
        return e;
    };
    // (ProjectReLink e894874, issues 6, 7, 27, 35, 39, 46, 53: the cause of its freeze near water) The key names a program by its
    // code and its variant's hash, and two program objects can have both the same: one a pipeline was made from (the
    // precompile's note, a program's create call under RX_VK_LOAD=create, kept_ready) and another a draw picks. The draw then ran
    // one object's shaders under the other's descriptors and constants; the scene's lit programs read garbage for their light
    // count and the GPU never finished the draw (device lost near Lake Hylia, seven runs of seven, none with this). A pipeline
    // belongs to the program object it was built from: another object with the same key gets its own, under a key of its own.
    // RX_VK_PIPE_BY_PROGRAM=0: shared by the key alone, as before. (Longshot #2991 port: the key above, pipeline_key's or
    // compute_pipeline_key's, the same bits; the L1 is keyed by the program object's address too, so it keeps this rule)
    static const bool by_program = !getenv("RX_VK_PIPE_BY_PROGRAM") || atoi(getenv("RX_VK_PIPE_BY_PROGRAM")) != 0;
    const uint64_t own = mix(key, (uint64_t)(uintptr_t)&p);
    const uint64_t mkey = by_program ? own : key;
    if (auto m = mine.find(mkey); m != mine.end()) {
        if (mode == 1) pf_st.stats.mine_hits++;
        return FINE_X(FC_PIPE_MAP, 1), remember(m->second);
    }
    PROF_EXACT();   // (new to this thread, or new: rare, and a pipeline made can take milliseconds)
    ParLock lk;
    auto it = pipelines.find(key);
    bool own_key = false;
    if (by_program && it != pipelines.end()) {
        const Program* made_for = it->second->prog.load(std::memory_order_acquire);
        if (made_for && made_for != &p) {
            static std::atomic<int> told{0};
            if (told++ < 12)
                logf("vk: pipeline %016llx was made for another program object of %016llx (variant %016llx): this one gets its own",
                     (unsigned long long)key, (unsigned long long)p.key, (unsigned long long)p.variant);
            key = own, own_key = true;
            it = pipelines.find(key);
        }
    }
    if (it != pipelines.end()) return remember(mine[mkey] = it->second.get());
    pcache_init();
    PipeEntry* e = pipelines.emplace(key, std::make_unique<PipeEntry>()).first->second.get();
    e->prog.store(&p, std::memory_order_release);
    e->area.store(pr_area.load(std::memory_order_relaxed), std::memory_order_relaxed);
    if (!pr_gone.empty() && pr_gone.erase(key)) pr_again++, e->cached_rebuild = true;   // (PR1/PR_WAIT: evicted, in driver cache)
    if (kr_freed_n.load(std::memory_order_acquire)) {   // (KR2: let go under memory pressure: a worker builds it, below)
        std::lock_guard kl(kept_ready_mu);
        if (kr_freed.erase(key)) {
            kr_freed_n.store(kr_freed.size(), std::memory_order_release);
            kr_asked_again.fetch_add(1, std::memory_order_relaxed);
            e->cached_rebuild = true;
        }
    }
    if (kept_ready_n.load(std::memory_order_acquire)) {   // (made at its program's create call: ready, as one the precompile built)
        VkPipeline kept = VK_NULL_HANDLE;
        bool deferred = false;
        {
            std::lock_guard kl(kept_ready_mu);
            if (const auto k = kept_ready.find(key); k != kept_ready.end() && (!by_program || !k->second.prog || k->second.prog == &p)) {
                kept = k->second.pl;
                deferred = !kept;   // (longshot #1564: the loader left this noted state to its first draw)
                kept_ready.erase(k);
                kept_ready_n.store(kept_ready.size(), std::memory_order_release);
            }
        }
        if (kept) {
            e->pipeline = kept;
            e->ready.store(true, std::memory_order_release);
            census.pipes_taken++;
            return remember(e);
        }
        // The loader yielded this noted state to first use. Try its cache before queuing a build.
        if (deferred && dev.vk13.pipelineCreationCacheControl) {
            bool cold = false;
            const quick_pipe::Raise asking(ask_start_first);
            if (const VkPipeline pl = build_graphics(p, s, at, topo, -1, &cold)) {
                e->pipeline = pl;
                e->ready.store(true, std::memory_order_release);
                return remember(e);
            }
            census.load_pipes_cold++;
        }
    }
    use_counters.pipes_new++, census.play_pipes_new++;
    // (new to the notes and one the preparation predicted: only the prediction put it in a cache. Counted once made, by how)
    const bool fresh = !own_key && pipeline_note(key, p, s, at, topo, color_types);   // (its own key holds an address: not noted)
    const bool predicted = fresh && predicted_key(key);
    static const bool sync = env_on("RX_VK_SYNC_PIPELINES");
    if (sync) {
        if (program_cache_complete_graphics(p)) e->pipeline = build_graphics(p, s, at, topo);
        e->ready = true;
        return remember(e);
    }
    // (linked here, from the libraries: the draw goes ahead, and the worker's full build replaces it when it is done. Not linked
    // when a library is cold: the entry stays not ready, and the draw is left out or waits for the full build)
    uint64_t cold[2]{};
    if (gpl_wanted() && !p.fallback) {
        if (!program_cache_complete_graphics(p)) {
            e->ready.store(true, std::memory_order_release);
            return remember(e);
        }
        const auto t0 = std::chrono::steady_clock::now();
        const VkPipeline linked = gpl_link(p, s, at, topo, cold);
        st_link_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
        st_links++;
        if (linked) {
            e->pipeline = linked;
            e->ready.store(true, std::memory_order_release);
        }
    }
    struct Job {
        PipeEntry* e;
        const Program* p;
        NvnState s;
        Targets at;
        VkPrimitiveTopology topo;
        uint64_t cold[2];
        bool predicted;
    };
    auto job = std::make_shared<Job>();
    e->job_open.store(true, std::memory_order_release);   // (PR1: not let go while this is queued or running)
    job->e = e, job->p = &p, job->s = s, job->at = at, job->topo = topo, job->cold[0] = cold[0], job->cold[1] = cold[1];
    job->predicted = predicted;
    jobs_push([job] {
        // (over a linked one or a quick one, which are left alone: draws recorded with them may still be on their way. Neither is
        // destroyed: nothing here knows when the recordings that read the handle are done on the GPU, so a replaced quick
        // pipeline stays for the session, one more per entry that got one, counted in quick_pipeline's log line)
        if (!program_cache_complete_graphics(*job->p)) {
            job->e->ready.store(true, std::memory_order_release);
            job->e->job_open.store(false, std::memory_order_release);
            return;
        }
        use_counters.made_how = 0;
        VkPipeline full;
        {   // (RX_VK_TEST_SLOW_MS: held inside the driver-fault gate, build_graphics)
            const quick_pipe::Raise slow(slow_full_build);
            full = build_graphics(*job->p, job->s, job->at, job->topo);
        }
        if (full) {
            job->e->pipeline = full;
        } else if (job->e->pipeline.load(std::memory_order_acquire)) {
            // (longshot, deliberate) a full build that failed, or that the driver faulted on, leaves a quick pipeline (no optimizer)
            // the entry's for the session: its draws are drawn with it, where without one they would be left out (SKIP_HERE)
            static std::atomic<int> told{0};
            if (told++ < 10)
                logf("vk: the full pipeline of %016llx was not made: the one made ahead of it is drawn with for the session",
                     (unsigned long long)job->p->key);
        }
        job->e->how.store(use_counters.made_how, std::memory_order_relaxed);
        if (job->predicted) predicted_use(use_counters.made_how);
        job->e->ready.store(true, std::memory_order_release);
        job->e->job_open.store(false, std::memory_order_release);   // (PR1: nothing below reads the entry)
        // (the cold libraries after it and behind what is queued, with no flag: the draw waits for the pipeline above, and
        // jobs_wait runs one job)
        for (int i = 0; i < 2; i++)
            if (job->cold[i])
                jobs_push([job, i] { gpl_build_cold(*job->p, job->s, job->at, job->topo, i + 1, job->cold[i]); });
    }, false, &e->ready, [job]() noexcept {
        // Keep a linked pipeline if one was already usable; otherwise null means the completed build failed.
        job->e->ready.store(true, std::memory_order_release);
        job->e->job_open.store(false, std::memory_order_release);
    });   // (a draw that waits for it runs it at once if it is still queued: jobs_wait)
    return remember(e);
}

/// part: -1 the whole pipeline, or the graphics pipeline library it stands for: 0 vertex input, 1 pre-rasterization, 2 fragment
/// shader, 3 fragment output
/// cold: made only if the driver has it compiled already; set, and nothing made, when it would have had to compile
VkPipeline build_graphics(const Program& p, const NvnState& s, const Targets& at, VkPrimitiveTopology topo, int part, bool* cold) {
    const ProgramBuildShared hold(p);   // (MR1: its modules are not let go again while they are read here; nothing when off)
    if (at.n < 0 || at.n > 8 || program_modules_dropped(p)) return VK_NULL_HANDLE;   // (longshot: at most 8 colour targets)
    const Shader::Info& vs = *vertex_info(p);
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<VkPipelineShaderStageCreateInfo> stages;
    for (const Stage& st : p.stages) {
        // (longshot: the fallback's dispatches are not graphics stages. Only a fallback program's: with native mesh shaders
        // the task and mesh stages are the pipeline's own, and a mesh program built without them was a fragment stage
        // alone, which drew none of its geometry and then lost the device, issue 640)
        if (p.fallback && (st.vk_stage & (VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT)))
            continue;
        VkPipelineShaderStageCreateInfo si{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        si.stage = st.vk_stage;
        si.module = st.module;
        si.pName = "main";
        pin_subgroup(si);
        stages.push_back(si);
    }
    // vertex input: the attributes the vertex stage reads; those without a stream read zeros (binding 15)
    std::vector<VkVertexInputBindingDescription> vb;
    std::vector<VkVertexInputAttributeDescription> va;
    bool stream_used[16]{};
    bool zero_used = false;
    if (!p.mesh && !p.fallback)
        for (uint32_t i = 0; i < 16; i++) {
            if (!vs.loads.Generic(i)) continue;
            const nvn_va_st a = *reinterpret_cast<const nvn_va_st*>(&s.vattr[i]);
            const VkFormat f = (int)i < s.nvattr ? vertex_format(a.fmt) : VK_FORMAT_UNDEFINED;
            if (f == VK_FORMAT_UNDEFINED || a.stream >= 15) {
                va.push_back({i, 15, VK_FORMAT_R32_SFLOAT, 0});   // (an unset attribute reads (0, 0, 0, 1))
                zero_used = true;
                continue;
            }
            va.push_back({i, a.stream, supported_vertex_format(f), a.offset & 0x3FFF});
            stream_used[a.stream] = true;
        }
    for (uint32_t b = 0; b < 15; b++)
        if (stream_used[b])
            vb.push_back({b, s.vstream[b].stride,
                          s.vstream[b].divisor ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX});
    if (zero_used) vb.push_back({15, 0, VK_VERTEX_INPUT_RATE_VERTEX});
    // (a divisor over 1: one element per that many instances (VK_EXT_vertex_attribute_divisor); it read one per
    // instance before)
    std::vector<VkVertexInputBindingDivisorDescriptionEXT> vdivs;
    for (uint32_t b = 0; b < 15; b++)
        if (stream_used[b] && s.vstream[b].divisor > 1) {
            static std::atomic<int> logged{0};
            if (logged++ < 8)
                logf("vk: vertex stream %u divisor %u%s", b, s.vstream[b].divisor, dev.vertex_divisor ? "" : " (not supported: 1)");
            if (dev.vertex_divisor) vdivs.push_back({b, s.vstream[b].divisor});
        }
    {   // (each NVN vertex format once: what the game draws with)
        static std::mutex mu;
        static bool seen[256];
        std::lock_guard lk(mu);
        for (const auto& d : va)
            if (d.binding != 15) {
                const nvn_va_st a = *reinterpret_cast<const nvn_va_st*>(&s.vattr[d.location]);
                if (a.fmt < 256 && !seen[a.fmt]) seen[a.fmt] = true, logf("vk: vertex format NVN %#x -> vk %d", (unsigned)a.fmt, (int)d.format);
            }
    }
    VkPipelineVertexInputDivisorStateCreateInfoEXT vdi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT};
    vdi.vertexBindingDivisorCount = (uint32_t)vdivs.size();
    vdi.pVertexBindingDivisors = vdivs.data();
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vi.vertexBindingDescriptionCount = (uint32_t)vb.size();
    vi.pVertexBindingDescriptions = vb.data();
    vi.vertexAttributeDescriptionCount = (uint32_t)va.size();
    vi.pVertexAttributeDescriptions = va.data();
    if (!vdivs.empty()) vi.pNext = &vdi;
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = topo;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    // (dynamic: left out, or each value of them would be another library)
    rs.depthClampEnable = !dev.eds3_clamp && s.depth_clamp;
    rs.polygonMode = dev.eds3_polygon || s.poly.mode > 1 ? VK_POLYGON_MODE_FILL : s.poly.mode == 0 ? VK_POLYGON_MODE_POINT : VK_POLYGON_MODE_LINE;
    rs.lineWidth = 1.0f;
    VkPipelineRasterizationProvokingVertexStateCreateInfoEXT pvs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT};
    pvs.provokingVertexMode = VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;   // (NVN's default, as OpenGL's)
    if (dev.provoking_vertex) rs.pNext = &pvs;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = at.samples;
    ms.alphaToCoverageEnable = s.ms.a2c && !dev.eds3_a2c && !no_a2c();
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState cb[8]{};
    for (int i = 0; i < at.n; i++) {
        const nvn_blend_st& b = s.blend[i];
        cb[i].blendEnable = (s.color.blend_en >> i & 1) && at.color_format[i] ? VK_TRUE : VK_FALSE;
        cb[i].srcColorBlendFactor = blend_factor(b.src_rgb);
        cb[i].dstColorBlendFactor = blend_factor(b.dst_rgb);
        cb[i].colorBlendOp = blend_op(b.eq_rgb);
        cb[i].srcAlphaBlendFactor = blend_factor(b.src_a);
        cb[i].dstAlphaBlendFactor = blend_factor(b.dst_a);
        cb[i].alphaBlendOp = blend_op(b.eq_a);
        cb[i].colorWriteMask = target_write_mask(p, s, i);
    }
    VkPipelineColorBlendStateCreateInfo bs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    bs.attachmentCount = (uint32_t)at.n;
    bs.pAttachments = cb;
    std::vector<VkDynamicState> dyn = {
        VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT, VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT, VK_DYNAMIC_STATE_BLEND_CONSTANTS,
        VK_DYNAMIC_STATE_STENCIL_REFERENCE, VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK, VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
        VK_DYNAMIC_STATE_DEPTH_BIAS, VK_DYNAMIC_STATE_CULL_MODE, VK_DYNAMIC_STATE_FRONT_FACE,
        VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE, VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_COMPARE_OP, VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE, VK_DYNAMIC_STATE_STENCIL_OP,
        VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE, VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE, VK_DYNAMIC_STATE_LINE_WIDTH,
        VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE};
    if (!p.mesh) {
        dyn.push_back(VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY);
        dyn.push_back(VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE);
        // The fallback vertex stage reads records by vertex index, with no vertex buffers bound.
        if (!p.fallback) dyn.push_back(VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE);
    }
    if (dev.eds3_blend) {
        dyn.push_back(VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT);
        dyn.push_back(VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT);
        dyn.push_back(VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT);
    }
    if (dev.eds3_polygon) dyn.push_back(VK_DYNAMIC_STATE_POLYGON_MODE_EXT);
    if (dev.eds3_clamp) dyn.push_back(VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT);
    if (dev.eds3_a2c) dyn.push_back(VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT);
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dy.dynamicStateCount = (uint32_t)dyn.size();
    dy.pDynamicStates = dyn.data();
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = (uint32_t)at.n;
    ri.pColorAttachmentFormats = at.color_format;
    if (at.depth) {
        if (depth_aspect(at.depth_format)) ri.depthAttachmentFormat = at.depth_format;
        if (has_stencil(at.depth_format)) ri.stencilAttachmentFormat = at.depth_format;
    }
    VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    ci.pNext = &ri;
    ci.stageCount = (uint32_t)stages.size();
    ci.pStages = stages.data();
    ci.pVertexInputState = p.mesh ? nullptr : &vi;
    ci.pInputAssemblyState = p.mesh ? nullptr : &ia;
    ci.pViewportState = &vp;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pDepthStencilState = &ds;
    ci.pColorBlendState = &bs;
    ci.pDynamicState = &dy;
    ci.layout = p.layout;
    VkGraphicsPipelineLibraryCreateInfoEXT library{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT};
    std::vector<VkPipelineShaderStageCreateInfo> part_stages;
    if (part >= 0) {
        static const VkGraphicsPipelineLibraryFlagsEXT parts[4] = {
            VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT, VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT,
            VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT, VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT};
        library.flags = parts[part];
        ri.pNext = &library;
        ci.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
        for (const VkPipelineShaderStageCreateInfo& si : stages)
            if ((part == 2 && si.stage == VK_SHADER_STAGE_FRAGMENT_BIT) || (part == 1 && si.stage != VK_SHADER_STAGE_FRAGMENT_BIT))
                part_stages.push_back(si);
        ci.stageCount = (uint32_t)part_stages.size();
        ci.pStages = part_stages.data();
        ci.pVertexInputState = part == 0 ? &vi : nullptr;
        ci.pInputAssemblyState = part == 0 ? &ia : nullptr;
        ci.pViewportState = part == 1 ? &vp : nullptr;
        ci.pRasterizationState = part == 1 ? &rs : nullptr;
        ci.pMultisampleState = part >= 2 ? &ms : nullptr;
        ci.pDepthStencilState = part == 2 ? &ds : nullptr;
        ci.pColorBlendState = part == 3 ? &bs : nullptr;
        ci.layout = part == 1 || part == 2 ? p.layout : VK_NULL_HANDLE;
        if (part != 3) {
            ri.colorAttachmentCount = 0, ri.pColorAttachmentFormats = nullptr;
            ri.depthAttachmentFormat = ri.stencilAttachmentFormat = VK_FORMAT_UNDEFINED;
        }
    }
    VkPipeline pl = VK_NULL_HANDLE;
    {   // (local) RX_VK_NOOPT=1: build every pipeline without the driver's optimizer. AMD's proprietary compiler crashes
        // (-13 here) or takes minutes on some Ocarina shaders it builds in seconds unoptimized (Lichii #200, #210).
        static const bool noopt = env_on("RX_VK_NOOPT");
        if (noopt) ci.flags |= VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT;
        // (from PR 430, YunaraDebugs: on AMD the task and mesh programs (OoT's foliage culling, following pointers through its
        // tables) hung the GPU when the driver's optimizer built them: a device lost one to four minutes into Kokiri, each time with
        // another of them first (RX 6600, issues 461 and 484); never in runs where they were built without it. They are built
        // without it on AMD. RX_VK_MESH_OPT=1: with it, as the others)
        // (longshot) Not on Mesa's RADV: there the task programs built without it run long enough to reset the GPU while the
        // save loads at the Great Deku Tree (Steam Deck OLED, RX 6800 XT; issue 1000). Built with it, that reset is gone; other
        // RADV hangs remain (issue 1000).
        static const bool amd = dev.props.vendorID == 0x1002 && dev.driver_id != VK_DRIVER_ID_MESA_RADV;
        static const bool mesh_opt = env_on("RX_VK_MESH_OPT");
        if (amd && !mesh_opt) {
            bool mesh = false;
            for (const Stage& st : p.stages) mesh |= (st.vk_stage & (VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT)) != 0;
            if (mesh) {
                ci.flags |= VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT;
                static std::atomic<int> told{0};
                if (told++ < 1) logf("vk: task and mesh programs built without the driver's optimizer (AMD; RX_VK_MESH_OPT=1: with it)");
            }
        }
    }
#ifdef _WIN32
    // AMD's optimizer can leave this cloth color pipeline pending after its depth pass has drawn (issues #461, #1540).
    if (p.key == 0x5fa56485a6b07619ull) {
        VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        props.pNext = &driver;
        vkGetPhysicalDeviceProperties2(dev.physical, &props);
        if (driver.driverID == VK_DRIVER_ID_AMD_PROPRIETARY) ci.flags |= VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT;
    }
#endif
    if (quick_build) {   // (longshot) quick_pipeline's: none when the full build is made without the optimizer already
        if (part >= 0 || (ci.flags & VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT)) return VK_NULL_HANDLE;
        ci.flags |= VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT;
    }
    if (cold) ci.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
    // (the two shader libraries go into our cache, as whole pipelines do: asked for under the flag, the driver answers from a cache
    // it is handed and not from its own on disk, so a library the warm pass built and let go was cold again at its first draw
    // (measured: 21 of 21). gpl_libs_cached: RX_VK_GPL_NO_CACHE=1 keeps them out, as before. With our cache: through
    // graphics_with, so in play one compiled goes into the play generation, and an ask under the flag still goes to pcache)
    const bool lib_cached = (part == 1 || part == 2) && gpl_libs_cached();
    // (longshot) a program the driver faulted on is not asked of it again, and on AMD one program's builds go to it one at a
    // time, so a second build waits here and not inside the driver behind a faulted one (driver_faults.h, issue 996). A cold
    // probe does not wait: another build of its program under way is, for it, a compile that is required. Nor does a quick
    // build: behind the program's full build it would be no quicker; the draw goes on without it
    const bool gated = driver_faults_on();
    if (gated) {
        const auto gate = fault_quarantine().begin(p.key, !cold && !quick_build);
        if (gate == driver_faults::Quarantine::kBusy) return gate_busy = true, cold ? (*cold = true, VK_NULL_HANDLE) : VK_NULL_HANDLE;
        if (gate == driver_faults::Quarantine::kFaulted) {
            static std::atomic<int> told{0};
            if (told++ < 10)
                logf("vk: a pipeline of %016llx left out: the driver faulted on that program (%s)", (unsigned long long)p.key,
                     driver_faults_path().c_str());
            return VK_NULL_HANDLE;
        }
    }
    // (longshot, RX_VK_TEST_SLOW_MS) the worker's full build held here, inside the gate, where AMD's optimizer holds it: a quick
    // build meets the gate busy as on AMD, where the gate is serial (RX_VK_DRIVER_FAULTS=2 makes it so on every driver)
    if (slow_full_build && test_slow_ms() > 0) std::this_thread::sleep_for(std::chrono::milliseconds(test_slow_ms()));
    // (longshot) a quick build into no cache: an unoptimized pipeline saved would be what a later run's full build is answered with
    VkPipelineCache cache = quick_build ? VK_NULL_HANDLE
                            : lib_cached || (part < 0 && !driver_cache_only) ? pcache : driver_ask_cache;
    // (PK1: a preparation filling a program's own cache builds into it; in play the pack's part is asked through pcache's path,
    // create_cached, for this program)
    if (cache == pcache && part < 0 && pack_build_cache) cache = pack_build_cache;
    struct PackProg {
        uint64_t was;
        explicit PackProg(uint64_t key) : was(pack_prog) { pack_prog = key; }
        ~PackProg() { pack_prog = was; }
    } pack_prog_here(part < 0 ? p.key : 0);
    VkResult r = graphics_with(cache, &ci, &pl);
    // The AMD Windows compiler can reject ordinary graphics pipelines with its optimizer on. (A fault caught in it is kDriverFault
    // now, VK_ERROR_UNKNOWN before: the retry stays for both, under the gate)
    if (dev.props.vendorID == 0x1002 && dev.task_mesh_fallback && !p.mesh && part < 0 &&
        (r == VK_ERROR_UNKNOWN || r == kDriverFault) && !(ci.flags & VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT)) {
        ci.flags |= VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT;
        pl = VK_NULL_HANDLE;
        r = graphics_with(cache, &ci, &pl);
        if (r == VK_SUCCESS)
            logf("vk: graphics pipeline for %016llx recovered with optimization disabled", (unsigned long long)p.key);
    }
    if (gated && fault_quarantine().end(p.key, r == kDriverFault)) {
        logf("vk: the driver faulted building a pipeline of %016llx: that program is not asked of it again (%s)",
             (unsigned long long)p.key, driver_faults_path().c_str());
        driver_fault_note(p.key);
    }
    if (cold && r == VK_PIPELINE_COMPILE_REQUIRED) return *cold = true, VK_NULL_HANDLE;
    if (part >= 0) {
        if (r != VK_SUCCESS) {
            static std::atomic<int> logged;
            if (logged++ < 10) logf("vk: library %d of %016llx not made (%d)", part, (unsigned long long)p.key, (int)r);
            return VK_NULL_HANDLE;
        }
        pcache_built_since_save += lib_cached && !cold;   // (one that was compiled, here or by a worker: the cache has something to save)
        return pl;
    }
    if (r != VK_SUCCESS) {
        static std::atomic<int> logged;
        if (logged++ < 10) logf("vk: graphics pipeline for %016llx not made (%d)", (unsigned long long)p.key, (int)r);
        pl = VK_NULL_HANDLE;
    }
    pcache_built_since_save += !driver_cache_only && !quick_build;
    if (!quick_build) {   // (longshot: quick builds are counted apart, in quick_pipeline's log line)
        st_pipelines++;
        st_pipeline_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    }
    return pl;
}

/// (longshot) RX_VK_QUICK_MS, read once and logged: quick_pipe.h
double quick_budget_ms() {
    static const double ms = [] {
        const char* e = getenv("RX_VK_QUICK_MS");
        bool bad = false;
        const double v = quick_pipe::quick_ms(e, &bad);
        if (bad)
            logf("vk: RX_VK_QUICK_MS=%s is not a number of milliseconds: ignored, quick pipelines off (%.0f is the suggested value)",
                 e, quick_pipe::kQuickSuggestedMs);
        if (v > 0)
            logf("vk: a draw whose pipeline is still being built gets one from the caches or made without the driver's optimizer, "
                 "%.0f ms of those a frame on each recording thread (RX_VK_QUICK_MS)", v);
        return v;
    }();
    return ms;
}
/// (longshot) RX_VK_PIPE_WAIT_MS, read once and logged: quick_pipe.h
/// (2026-12-02, PIPE_BRIEF_WAIT) Default to 6 ms on PS5 when unset so cached ~0.5-3 ms pipeline builds finish
/// instead of skipping draws (which caused King Zora cyan + 1-frame black 3D flashes in flash.log / 85.log),
/// while still capping waits on truly cold uncached shader compiles. RX_VK_PIPE_WAIT_MS=0: off, as before.
double pipe_wait_budget_ms() {
    static const double ms = [] {
        const char* e = getenv("RX_VK_PIPE_WAIT_MS");
        bool bad = false;
#ifdef __PROSPERO__
        const double v = e ? quick_pipe::wait_ms(e, &bad) : 6.0;
#else
        const double v = quick_pipe::wait_ms(e, &bad);
#endif
        if (bad) logf("vk: RX_VK_PIPE_WAIT_MS=%s is not a number of milliseconds: ignored", e);
        if (v > 0)
            logf("vk: a pipeline still being built, for a draw on earlier frames' targets, is moved to the queue's front and waited "
                 "for at most %.0f ms a frame on each recording thread before the draw is left out (RX_VK_PIPE_WAIT_MS)", v);
        return v;
    }();
    return ms;
}
/// (longshot, ported from Mako, by sharkiix, 8292d363) A pipeline for a draw whose full build is not done (quick_pipe::take):
/// the full one if a cache has it compiled, asked without compiling, else one made here without the driver's optimizer and
/// into no cache, set as the entry's pipeline and not ready: the worker's full build replaces it. At most RX_VK_QUICK_MS a frame
/// on each recording thread, but for a draw that cannot be left out (must). true: the entry has one to draw with
bool quick_pipeline(PipeEntry& e, const Program& p, const NvnState& s, const Targets& at, VkPrimitiveTopology topo, bool must) {
    const double budget_ms = quick_budget_ms();
    if (budget_ms <= 0 || program_modules_dropped(p)) return false;
    static thread_local quick_pipe::FrameBudget budget;
    const auto now_ms = [] {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    // (busy: the driver-fault gate had another build of the program in the driver (AMD): the entry is tried again later)
    const auto ask = [&](bool& busy) -> VkPipeline {   // (needs pipelineCreationCacheControl, as pipeline_from_caches)
        if (!dev.vk13.pipelineCreationCacheControl) return VK_NULL_HANDLE;
        bool cold = false;
        gate_busy = false;
        const quick_pipe::Raise asking(ask_start_first);
        const VkPipeline pl = build_graphics(p, s, at, topo, -1, &cold);
        busy = gate_busy;
        return pl;
    };
    double quick_took = 0;
    const auto build = [&](bool& busy) -> VkPipeline {
        const double t0 = now_ms();
        gate_busy = false;
        const quick_pipe::Raise quick(quick_build);
        const VkPipeline pl = build_graphics(p, s, at, topo);
        busy = gate_busy;
        quick_took = now_ms() - t0;
        return pl;
    };
    const auto destroy = [](VkPipeline pl) { vkDestroyPipeline(dev.device, pl, nullptr); };
    const auto poll = [] { std::this_thread::sleep_for(std::chrono::milliseconds(1)); };
    const quick_pipe::Got got = quick_pipe::take(e, must, budget_ms, budget, texture_frame_no(), ask, build, destroy, now_ms, poll);
    // (each one made here stays for the session once the full build replaces it: graphics_pipeline's job. The counts below
    // are those kept pipelines)
    if (got == quick_pipe::Got::kCached) {
        static std::atomic<int64_t> hits{0};
        const int64_t h = ++hits;
        if (h <= 5 || h % 200 == 0)
            logf("vk: pipeline from the caches for a draw ahead of its build (%lld so far, each kept for the session)", (long long)h);
    } else if (got == quick_pipe::Got::kQuick) {
        static std::atomic<int64_t> n{0}, total_us{0};
        const int64_t k = ++n;
        total_us += (int64_t)(quick_took * 1000);
        if (k <= 20 || k % 50 == 0)
            logf("vk: quick pipeline (no optimizer) for %016llx in %.1f ms, drawn with until its full build is done (%lld so far, "
                 "%.0f ms in all, each kept for the session)", (unsigned long long)p.key, quick_took, (long long)k,
                 total_us.load() / 1000.0);
    }
    return got != quick_pipe::Got::kNothing;
}

// ---- samplers (by NVN sampler parameters) ----
/// (longshot) What vkCreateSampler reads of the create info sampler_make fills in, less what no sample can reach: the anisotropy
/// of a sampler without anisotropic filtering (Vulkan ignores it), the border colour of one no address mode clamps to its border.
/// Two keys whose infos are equal get samplers that sample alike, so they share one (sampler_book). The comparison of a sampler
/// that does not compare stays in it: a driver may compare anyway (the amd-fix note below, RX_VK_DREF_FROM_SAMPLER=1). 32-bit
/// words without padding, compared as bytes (a bias of -0 apart from one of +0: two samplers, as two keys were)
struct SamplerInfo {
    uint32_t mag, min, mip, u, v, w;
    float bias, aniso, min_lod, max_lod;
    uint32_t aniso_on, compare_on, compare_op, border;
    float custom[4];      // (a custom border colour's, else 0)
    uint32_t reduction;   // (VK_SAMPLER_REDUCTION_MODE_* + 1; 0: none)
    bool operator==(const SamplerInfo& o) const { return !std::memcmp(this, &o, sizeof o); }
};
static_assert(sizeof(SamplerInfo) == 19 * 4, "SamplerInfo is compared as bytes: no padding");
struct SamplerInfoHash {
    size_t operator()(const SamplerInfo& i) const {
        uint32_t w[sizeof i / 4];
        std::memcpy(w, &i, sizeof i);
        uint64_t h = 0x5A;
        for (const uint32_t x : w) h = mix(h, x);
        return (size_t)h;
    }
};
SamplerInfo sampler_info(const VkSamplerCreateInfo& ci) {
    SamplerInfo i{};
    i.mag = ci.magFilter, i.min = ci.minFilter, i.mip = ci.mipmapMode;
    i.u = ci.addressModeU, i.v = ci.addressModeV, i.w = ci.addressModeW;
    i.bias = ci.mipLodBias, i.min_lod = ci.minLod, i.max_lod = ci.maxLod;
    i.aniso_on = ci.anisotropyEnable, i.aniso = ci.anisotropyEnable ? ci.maxAnisotropy : 0.0f;
    i.compare_on = ci.compareEnable, i.compare_op = ci.compareOp;
    const VkSamplerAddressMode b = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    const bool border = ci.addressModeU == b || ci.addressModeV == b || ci.addressModeW == b;
    i.border = border ? (uint32_t)ci.borderColor : 0u;
    for (auto* n = static_cast<const VkBaseInStructure*>(ci.pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT && border)
            std::memcpy(i.custom, reinterpret_cast<const VkSamplerCustomBorderColorCreateInfoEXT*>(n)->customBorderColor.float32,
                        sizeof i.custom);
        else if (n->sType == VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO)
            i.reduction = (uint32_t)reinterpret_cast<const VkSamplerReductionModeCreateInfo*>(n)->reductionMode + 1u;
    }
    return i;
}
/// (longshot) The samplers sampler_make made: one for each SamplerInfo, and the keys that resolve to each, under the replay's lock
/// (ParLock; the atomics are read without it). A driver makes at most maxSamplerAllocationCount samplers (NVIDIA 4000, NVK 4096):
/// past that vkCreateSampler fails, and a draw with a failed sampler is refused (bind_descriptors). So before a new one would go
/// past the room sampler_room keeps, the least recently resolved one is retired: out of every table at once, and destroyed once
/// the GPU is past every recording made so far (vk_retirement_value), since a thread's own tables (sampler_for's, mine) may still
/// hand it to the draws it is recording until it reads retired_gen again. Those tables hide a sampler's use from the book, so
/// from half the retiring point on (watching) their entries last a present: each sampler in use resolves here once a present
struct SamplerBook {
    struct Made { VkSampler s; uint64_t used; };       // (used: tick when a key last resolved to it here; only the order to retire in)
    struct Retired { VkSampler s; uint64_t after; };   // (destroyed once the timeline reaches after; 0: never)
    std::unordered_map<SamplerInfo, Made, SamplerInfoHash> made;   // (the owner)
    std::unordered_map<uint64_t, Made*> keys;   // (sampler_make's key -> its sampler in made; several keys may share one)
    std::vector<Retired> retired;
    uint64_t tick = 0, retirements = 0;
    std::atomic<uint64_t> retired_gen{0};   // (moves at each retirement: each thread's sampler_make drops its mine)
    std::atomic<bool> watching{false};      // (near the device's limit, for good: the threads' tables last a present)
};
SamplerBook sampler_book;
/// (longshot) The retired samplers the GPU is done with (the timeline at completed), destroyed
void samplers_reap(uint64_t completed) {
    std::erase_if(sampler_book.retired, [completed](const SamplerBook::Retired& r) {
        if (!r.after || r.after > completed) return false;
        vkDestroySampler(dev.device, r.s, nullptr);
        return true;
    });
}
/// (longshot) The least recently resolved sampler retired (sampler_book). false: none, or no room to note it (it stays made: one
/// not noted would never be destroyed)
bool sampler_retire() {
    SamplerBook& b = sampler_book;
    if (b.made.empty()) return false;
    auto lru = b.made.begin();
    for (auto it = b.made.begin(); it != b.made.end(); ++it)
        if (it->second.used < lru->second.used) lru = it;
    try {
        b.retired.push_back({lru->second.s, vk_retirement_value()});
    } catch (const std::exception&) {
        return false;
    }
    const SamplerBook::Made* gone = &lru->second;
    std::erase_if(b.keys, [gone](const auto& kv) { return kv.second == gone; });
    b.made.erase(lru);
    b.retired_gen.fetch_add(1, std::memory_order_acq_rel);
    samplers_changed();   // (sampler_for's tables and the descriptors kept by reuse resolve theirs again)
    if (++b.retirements == 1 || b.retirements % 1000 == 0)
        logf("vk: samplers: %zu made, the device allows %u: the least recently used retired (%llu so far), each destroyed once "
             "the GPU is past the recordings that may use it", b.made.size() + 1, dev.props.limits.maxSamplerAllocationCount,
             (unsigned long long)b.retirements);   // (made + 1: as many as there were)
    return true;
}
/// (longshot) Whether sampler_make may make one more sampler. The room: maxSamplerAllocationCount (4000, Vulkan's least, when not
/// known) less a reserve of 64 (a quarter of a smaller limit) for the renderer's other samplers (the blits', the upscalers', frame
/// generation's) and an upscaler SDK's. From 3/4 of it the least recently resolved ones are retired, one for each made; the last
/// 1/4 is for those made while retired ones are still the GPU's. Full only when the GPU may still use every one of those: then
/// nothing is retired and the draw waits for a later present (the failed key's rule), as one whose creation failed does
bool sampler_room() {
    SamplerBook& b = sampler_book;
    const uint64_t limit = dev.props.limits.maxSamplerAllocationCount ? dev.props.limits.maxSamplerAllocationCount : 4000;
    const uint64_t room = limit - std::min<uint64_t>(64, limit / 4), keep = room - room / 4;
    if (!b.retired.empty()) samplers_reap(vk_timeline_completed());
    if (b.made.size() + b.retired.size() >= room) {
        static std::atomic<int> told{0};
        if (told++ < 8)
            logf("vk: samplers: %zu made and %zu retired that the GPU may still use fill the %llu this device allows "
                 "(maxSamplerAllocationCount %u): a draw needing a new one waits for a later present", b.made.size(),
                 b.retired.size(), (unsigned long long)room, dev.props.limits.maxSamplerAllocationCount);
        return false;
    }
    if (b.made.size() >= keep / 2) b.watching.store(true, std::memory_order_relaxed);
    while (b.made.size() >= keep && sampler_retire()) {}
    return true;
}
VkSamplerAddressMode wrap(uint8_t w) {
    switch (w) {
    case NVN_WRAP_MODE_REPEAT: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    case NVN_WRAP_MODE_MIRRORED_REPEAT: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    case NVN_WRAP_MODE_CLAMP_TO_BORDER: case NVN_WRAP_MODE_MIRROR_CLAMP_TO_BORDER: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    case NVN_WRAP_MODE_MIRROR_CLAMP: case NVN_WRAP_MODE_MIRROR_CLAMP_TO_EDGE: return VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
    default: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    }
}
// (longshot) The Anisotropic filtering row (opts.anisotropy): the samplers that filter linearly between texels and have mip
// levels get at least n-times anisotropic filtering (the game's value if it asks for more; the device's limit if n is above it):
// surfaces seen at a slant, the ground ahead above all, keep their detail. OoT asks for 1x or 2x (its log line below), which
// at a PC's resolutions smears paths and floors a few metres off. 16x by default; Game's: what the game asks for
uint32_t anisotropy_row() {
    static const uint32_t times[] = {0, 2, 4, 8, 16};
    const int v = opts.anisotropy;
    return v >= 0 && v < 5 ? times[v] : 16u;
}
// RX_VK_ANISO=<n> over the row for a run (0: the game's own). Part of every sampler's key below, so no cached sampler is one made
// for another n; a change of the row moves the samplers' generation (samplers_changed), so sampler_for's tables and the
// descriptors kept by reuse take the new ones
uint32_t aniso_override() {
    static const int env = getenv("RX_VK_ANISO") ? std::clamp(atoi(getenv("RX_VK_ANISO")), 0, 16) : -1;
    return env >= 0 ? (uint32_t)env : anisotropy_row();
}
// (longshot) The upscalers' texture LOD bias. OoT draws its 3D at 3/4 of the output and gives its world's materials a LOD bias of
// -0.5 for that (sampler_make's log line). An upscaler that draws from another share adds to the samplers the game biases below 0
// (upscaler_rows.h upscale_lod_bias_for): DLSS and DLAA NVIDIA's log2(render / output) - 1 in all (Quality -1.17 more, DLAA -0.58,
// Auto -1), FSR 3.1 and FSR 4 log2(share / 0.75) below 75 %; 0 with the game's own upscale, Off and FSR 4's native AA.
// RX_VK_UPSCALE_LOD_BIAS=0: off. RX_VK_DLSS_LOD_OFFSET=<steps>: DLSS's -1 for a run (0: the render size's own detail, as
// before). Part of every sampler's key; the menu's Upscaler, Render resolution and Quality preset rows move the samplers' generation
float upscale_lod_bias() {
    static const bool off = getenv("RX_VK_UPSCALE_LOD_BIAS") && atoi(getenv("RX_VK_UPSCALE_LOD_BIAS")) == 0;
    if (off) return 0.0f;
    static const float offset = [] {
        const char* e = getenv("RX_VK_DLSS_LOD_OFFSET");
        const float v = e && *e ? (float)atof(e) : -1.0f;
        return std::isfinite(v) ? std::clamp(v, -3.0f, 0.0f) : -1.0f;
    }();
    const int up = fsr3_wanted() ? (int)upscaler_rows::FSR3 : temporal_mode();
    // (2026-11-28, LB1, after upstream #2707) RX_VK_FSR_LOD=1: FSR 3.1 and FSR 4 biased as DLSS is, AMD's FSR 3.1 / FSR 4
    // specification's log2(render / output) - 1 on the game's own at native size: log2(share / 0.75) + the offset (-1,
    // RX_VK_DLSS_LOD_OFFSET). At the base PS5's 1746 of 1920 (91 %) that is -0.72 on top of the game's -0.5, where it was 0:
    // the output's own texture detail for FSR to resolve, sharper distant and slanted surfaces; some shimmer on fine patterns
    // is its cost. Off unless set
    static const bool fsr_lod = getenv("RX_VK_FSR_LOD") && atoi(getenv("RX_VK_FSR_LOD")) != 0;
    if (fsr_lod && (up == (int)upscaler_rows::FSR3 || upscaler_rows::is_fsr4(up))) {
        // (LB2: the share the upscale really draws from, temporal_render_share; the row's own before the first, which read 100 %
        // on the base PS5 for its 1746 of 1920 and gave -0.58 for -0.72)
        const int drawn = temporal_render_share(), share = drawn > 0 ? drawn : resolution_scale();
        const float r = upscaler_rows::full_scale(up) ? 1.0f : share > 0 ? (float)share / 10000.0f : 0.75f;
        const float v = std::min(0.0f, std::log2(r / 0.75f) + offset);
        static std::atomic<float> told{1.0f};   // (sampler_make runs on the recording threads)
        if (told.exchange(v, std::memory_order_relaxed) != v) logf("vk: FSR's texture LOD bias %.2f on the game's world materials, %d %% of the output drawn "
                                      "(RX_VK_FSR_LOD, LB1/LB2)", v, (int)(r * 100.0f + 0.5f));
        return v;
    }
    return upscaler_rows::upscale_lod_bias_for(up, resolution_scale(), offset);   // (share in 1/10000 of the output; 0: Auto)
}
/// compare: the shader reads depth with a reference (a sampler without one cannot compare). one_level: the image bound with it
/// has a single level, and the Anisotropic filtering row's anisotropy is not added (the game's own stays; Longshot #910)
VkSampler sampler_make(int id, bool compare, bool one_level);
// (each texture of each draw found its sampler through reg_mu, a copy of the registration, a hash of it and a map lookup:
// ~48000 times a frame at 3000 draws. Now a thread's table by id and compare, good while no sampler registration's contents
// changed (sampler_registrations_generation). RX_VK_SAMPLER_CACHE=0 turns off both this table and the parameters' cache inside
// sampler_make; =1 or the Sampler cache row turns the parameters' cache on (this table stays on, as it is without the option)
bool sampler_cache_on();   // (longshot, RX_VK_SAMPLER_CACHE and the Sampler cache row: defined below with the descriptor fingerprint's)
// (base PS5) the table through TLS_OBJECT, made on a thread's first call: as a plain thread_local array it was 192 KB of every
// thread's static TLS block with native TLS (PS5_NATIVE_TLS), the game's hundred-odd threads included, for the few that record
struct SamplerForTable {
    struct Entry { uint64_t gen; VkSampler s; uint64_t frame; };
    Entry e[2][2][4096];   // [compare][one_level] (gen 0: never filled; the generation starts at 1)
};
TLS_OBJECT(sampler_for_table, SamplerForTable)
VkSampler sampler_for(int id, bool compare, bool one_level) {
    static const bool on = !getenv("RX_VK_SAMPLER_CACHE") || atoi(getenv("RX_VK_SAMPLER_CACHE")) != 0;
    if (!on || id < 0 || id >= 4096) return sampler_make(id, compare, one_level);
    using Entry = SamplerForTable::Entry;
    auto& table = sampler_for_table().e;
    const uint64_t gen = sampler_registrations_generation();   // (read first: a registration after it makes the next call miss)
    // (near the device's sampler limit, an entry lasts a present: the book sees the samplers in use, sampler_book)
    const uint64_t frame = sampler_book.watching.load(std::memory_order_relaxed) ? texture_frame_no() : 0;
    Entry& e = table[compare ? 1 : 0][one_level ? 1 : 0][id];
    if (e.gen == gen && e.frame == frame) return e.s;
    const VkSampler made = sampler_make(id, compare, one_level);
    if (made) e = {gen, made, frame};   // (a failed creation is retryable without a new registration)
    return made;
}
VkSampler sampler_make(int id, bool compare, bool one_level) {
    nvn_samp_par p{};
    bool known = false;
    if (sampler_cache_on()) {   // (longshot: what an id holds stays cached with its version on this thread: resolving an id
        static thread_local std::unordered_map<int, std::pair<uint32_t, nvn_samp_par>> seen;   // (that was not registered
        const uint32_t v = sampler_slot_version(id);                                            // (anew takes no lock)
        if (auto it = seen.find(id); it != seen.end() && it->second.first == v)
            p = it->second.second, known = true;
        else if (sampler_of(id, &p)) {
            known = true;
            try { seen[id] = {v, p}; } catch (const std::exception&) {}   // (only an acceleration cache)
        }
    } else
        known = sampler_of(id, &p);
    if (!known) p.minf = NVN_MIN_FILTER_LINEAR, p.magf = NVN_MAG_FILTER_LINEAR, p.lod_max = 1000.0f;
    const float up_bias = p.lod_bias < 0.0f ? upscale_lod_bias() : 0.0f;   // (the game's upscaled materials only)
    uint32_t up_bits;
    std::memcpy(&up_bits, &up_bias, sizeof up_bits);
    // (one_level: the row's anisotropy is not added, so it is not part of the key either)
    const uint32_t row_aniso = one_level ? 0u : aniso_override();
    uint64_t key = mix(mix(compare ? 0xC0 : 0xAB, row_aniso), up_bits);
    const uint8_t* b = reinterpret_cast<const uint8_t*>(&p);
    for (size_t i = 0; i < sizeof p; i += 8) {
        uint64_t w = 0;
        std::memcpy(&w, b + i, std::min<size_t>(8, sizeof p - i));
        key = mix(key, w);
    }
    static thread_local std::unordered_map<uint64_t, VkSampler> mine;   // (dropped at a retirement, its samplers may be going, and
    static thread_local uint64_t mine_gen = 0, mine_frame = 0;          // at each present near the limit: sampler_for's note)
    const uint64_t g = sampler_book.retired_gen.load(std::memory_order_acquire);
    const uint64_t f = sampler_book.watching.load(std::memory_order_relaxed) ? texture_frame_no() : 0;
    if (g != mine_gen || f != mine_frame) mine.clear(), mine_gen = g, mine_frame = f;
    if (auto m = mine.find(key); m != mine.end()) return m->second;
    ParLock lk;
    SamplerBook& book = sampler_book;
    if (auto it = book.keys.find(key); it != book.keys.end()) {
        it->second->used = ++book.tick;
        try { mine.emplace(key, it->second->s); } catch (const std::exception&) {}   // (the book still owns it)
        return it->second->s;
    }
    // Keep valid cache hits ahead of failure tracking. A bad key gets at most one failed attempt per present;
    // unrelated keys can still work, and a later present can retry without changing the registration.
    static uint64_t failed_frame = UINT64_MAX;
    static std::unordered_set<uint64_t> failed;
    static bool tracking_failed = false;
    const uint64_t frame = texture_frame_no();
    if (failed_frame != frame) {
        failed.clear();
        failed_frame = frame;
        tracking_failed = false;
    }
    if (tracking_failed || failed.count(key)) return VK_NULL_HANDLE;
    auto remember_failure = [&] {
        try { failed.insert(key); } catch (const std::exception&) { tracking_failed = true; }
    };
    VkSamplerCreateInfo ci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    ci.magFilter = p.magf == NVN_MAG_FILTER_NEAREST ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
    ci.minFilter = (p.minf == NVN_MIN_FILTER_NEAREST || p.minf == NVN_MIN_FILTER_NEAREST_MIPMAP_NEAREST ||
                    p.minf == NVN_MIN_FILTER_NEAREST_MIPMAP_LINEAR) ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
    ci.mipmapMode = (p.minf == NVN_MIN_FILTER_NEAREST_MIPMAP_LINEAR || p.minf == NVN_MIN_FILTER_LINEAR_MIPMAP_LINEAR)
                        ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    {   // (longshot, issue 1117: blocky halos, smoke and fog shafts since v2.0.6, gone with every sampler linear. The nearest ones
        // named, with the game's own words for them; RX_VK_FORCE_LINEAR=1: every sampler linear, for the A/B)
        static const bool force_linear = env_on("RX_VK_FORCE_LINEAR");
        if (ci.magFilter == VK_FILTER_NEAREST || ci.minFilter == VK_FILTER_NEAREST) {
            static std::atomic<int> told{0};
            if (told++ < 24)
                logf("vk: sampler %d is nearest: min filter %u, mag filter %u, wrap %u/%u/%u, lod %g..%g bias %g, aniso %g, compare %d%s", id,
                     (unsigned)p.minf, (unsigned)p.magf, (unsigned)p.ws, (unsigned)p.wt, (unsigned)p.wr, (double)p.lod_min,
                     (double)p.lod_max, (double)p.lod_bias, (double)p.aniso, (int)compare, force_linear ? " (made linear: RX_VK_FORCE_LINEAR)" : "");
            if (force_linear) ci.magFilter = ci.minFilter = VK_FILTER_LINEAR;
        }
    }
    ci.addressModeU = wrap(p.ws), ci.addressModeV = wrap(p.wt), ci.addressModeW = wrap(p.wr);
    ci.mipLodBias = std::clamp(p.lod_bias + up_bias, -dev.props.limits.maxSamplerLodBias, dev.props.limits.maxSamplerLodBias);
    float aniso = p.aniso;
    {   // (what the game asks for is told once for each anisotropy, filter and LOD bias, 16 at most: not known otherwise)
        static std::mutex am;
        static std::unordered_set<uint64_t> asked;
        uint32_t bits, bias;
        std::memcpy(&bits, &p.aniso, sizeof bits);
        std::memcpy(&bias, &p.lod_bias, sizeof bias);
        std::lock_guard ag(am);
        if (asked.size() < 16 && asked.insert((uint64_t)bits << 32 ^ (uint64_t)bias << 3 ^ p.minf ^ (uint64_t)one_level << 63).second)
            logf("vk: sampler anisotropy: the game asks for %g (min filter %u, mip filter %s, LOD bias %g; made with %u%s)", (double)p.aniso,
                 (unsigned)p.minf, ci.mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR ? "linear" : "nearest", (double)p.lod_bias, row_aniso,
                 one_level ? ", an image of one level: not the row's" : "");
    }
    // (a linear filter with mip levels, linear or nearest between them: OoT asks for both, 2x with linear levels and 1x with
    // nearest ones, its world's materials with a LOD bias of -0.5 either way)
    // (Longshot #910: not for an image of one level: the game's own pictures it reads back (a half-size fog and particle layer,
    // the scene's depth), where a 2x2 block of pixels across an object's edge has texture coordinates far apart, and an
    // anisotropic filter takes texels along that whole span: dashed bright lines along ridges and roofs, 1a7482c0ec9991ea)
    if (row_aniso && ci.minFilter == VK_FILTER_LINEAR && p.minf != NVN_MIN_FILTER_LINEAR)
        aniso = std::max(aniso, (float)row_aniso);
    ci.anisotropyEnable = aniso > 1.0f && dev.features.samplerAnisotropy;
    ci.maxAnisotropy = std::clamp(aniso, 1.0f, dev.props.limits.maxSamplerAnisotropy);
    ci.compareEnable = compare && p.cmp_mode != 0;
    ci.compareOp = compare_op(p.cmp_func);
    {   // (amd-fix) A depth-reference sample through a sampler that does not compare is undefined in Vulkan: NVIDIA's driver
        // compares anyway, AMD's does not (OoT samples this way: compare mode 0, function 0). A shader that compares gets
        // a comparing sampler: the game's function when it set one, LEQUAL otherwise. RX_VK_DREF_FROM_SAMPLER=1: as before
        static const bool as_before = env_on("RX_VK_DREF_FROM_SAMPLER");
        if (compare && !as_before && !ci.compareEnable) {
            ci.compareEnable = VK_TRUE;
            ci.compareOp = p.cmp_func >= 1 && p.cmp_func <= 8 ? compare_op(p.cmp_func) : VK_COMPARE_OP_LESS_OR_EQUAL;
        }
        static std::mutex lm;
        static std::unordered_set<uint32_t> told;
        std::lock_guard lg(lm);
        if (compare && told.size() < 16 && told.insert((uint32_t)p.cmp_mode << 8 | p.cmp_func).second)
            logf("vk: depth-compare sampler: the game's compare mode %u function %u -> compare %s op %d (filters min %d mag %d)",
                 p.cmp_mode, p.cmp_func, ci.compareEnable ? "on" : "off", (int)ci.compareOp, (int)ci.minFilter, (int)ci.magFilter);
    }
    {   // (longshot) A depth comparison through a nearest filter is one test a pixel: shadow edges in stair steps, the shadow map's
        // texels as squares over Hyrule Field's hills (Discord, 2026-11-09). Linear, the GPU tests the four nearest texels and blends
        // them (percentage-closer filtering), the soft edge the console's picture has. RX_VK_SHADOW_PCF=0: the game's filter
        static const bool pcf = !getenv("RX_VK_SHADOW_PCF") || atoi(getenv("RX_VK_SHADOW_PCF")) != 0;
        if (pcf && ci.compareEnable) ci.magFilter = ci.minFilter = VK_FILTER_LINEAR;
    }
    ci.minLod = std::max(0.0f, p.lod_min);
    // (no mipmap filter: the base level only, as NVN samples it)
    ci.maxLod = (p.minf == NVN_MIN_FILTER_NEAREST || p.minf == NVN_MIN_FILTER_LINEAR) ? ci.minLod + 0.25f
                                                                                       : std::max(ci.minLod, p.lod_max);
    VkSamplerCustomBorderColorCreateInfoEXT bc{VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT};
    const bool black = !p.border[0] && !p.border[1] && !p.border[2];
    const bool white = p.border[0] == 1.0f && p.border[1] == 1.0f && p.border[2] == 1.0f;
    if (black && !p.border[3]) ci.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    else if (black && p.border[3] == 1.0f) ci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
    else if (white && p.border[3] == 1.0f) ci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    else if (dev.custom_border_color) {
        ci.borderColor = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT;
        std::memcpy(bc.customBorderColor.float32, p.border, 16);
        bc.format = VK_FORMAT_UNDEFINED;
        ci.pNext = &bc;
    } else {
        ci.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    }
    if (p.reduction && !compare) {   // (min / max filtering)
        static VkSamplerReductionModeCreateInfo rm{VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO};
        rm.reductionMode = p.reduction == 1 ? VK_SAMPLER_REDUCTION_MODE_MIN : VK_SAMPLER_REDUCTION_MODE_MAX;
        rm.pNext = (void*)ci.pNext;
        ci.pNext = &rm;
    }
    const SamplerInfo info = sampler_info(ci);
    if (auto it = book.made.find(info); it != book.made.end()) {   // (another key's sampler samples alike: shared, not made again)
        it->second.used = ++book.tick;
        try { book.keys.emplace(key, &it->second); } catch (const std::exception&) {}   // (only the keys' table: made owns it)
        return it->second.s;
    }
    if (!sampler_room()) {   // (the device's samplers all in the GPU's hands: none made past its limit)
        remember_failure();
        return VK_NULL_HANDLE;
    }
    VkSampler sm = VK_NULL_HANDLE;
    if (vkCreateSampler(dev.device, &ci, nullptr, &sm) != VK_SUCCESS) {
        remember_failure();   // (an error's output handle is undefined, not a resource to cache or destroy)
        return VK_NULL_HANDLE;
    }
    SamplerBook::Made* made = nullptr;
    try {
        made = &book.made.emplace(info, SamplerBook::Made{sm, ++book.tick}).first->second;
    } catch (const std::exception&) {
        vkDestroySampler(dev.device, sm, nullptr);   // (only the new sampler whose ownership was not committed)
        remember_failure();
        return VK_NULL_HANDLE;
    }
    try { book.keys.emplace(key, made); } catch (const std::exception&) {}   // (only the keys' table: the next look finds it by info)
    return sm;
}

VkImageViewType view_type(Shader::TextureType t) {
    switch (t) {
    case Shader::TextureType::Color1D: return VK_IMAGE_VIEW_TYPE_1D;
    case Shader::TextureType::ColorArray1D: return VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    case Shader::TextureType::ColorArray2D: return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    case Shader::TextureType::Color3D: return VK_IMAGE_VIEW_TYPE_3D;
    case Shader::TextureType::ColorCube: return VK_IMAGE_VIEW_TYPE_CUBE;
    case Shader::TextureType::ColorArrayCube: return VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    default: return VK_IMAGE_VIEW_TYPE_2D;
    }
}
VkFormat image_format(Shader::ImageFormat f) {
    switch (f) {
    case Shader::ImageFormat::R8_UINT: return VK_FORMAT_R8_UINT;
    case Shader::ImageFormat::R8_SINT: return VK_FORMAT_R8_SINT;
    case Shader::ImageFormat::R16_UINT: return VK_FORMAT_R16_UINT;
    case Shader::ImageFormat::R16_SINT: return VK_FORMAT_R16_SINT;
    case Shader::ImageFormat::R32_UINT: return VK_FORMAT_R32_UINT;
    case Shader::ImageFormat::R32G32_UINT: return VK_FORMAT_R32G32_UINT;
    case Shader::ImageFormat::R32G32B32A32_UINT: return VK_FORMAT_R32G32B32A32_UINT;
    default: return VK_FORMAT_UNDEFINED;
    }
}

// Dummy descriptors for what does not resolve (the null descriptor where the device has it)
struct Dummies {
    Texture* tex[7]{};
    VkImageView view[7]{};
} dummies;
/// (base PS5) A depth-compare sample whose texture is missing (not registered, evicted under memory pressure, or a stale handle
/// table entry) read the black dummy, or a null descriptor where the device has nullDescriptor (RADV): depth 0, so every
/// shadow test failed and the surface went fully shadowed, black where no other light reaches it (the black carts, crates and
/// banners, lit again only by Navi's light, are a candidate). It reads this instead: a 1x1 depth image at 1.0 (the far
/// plane), so a test against it passes and the surface is lit, as with no shadow cast. RX_VK_DEPTH_DUMMY=black: as before
struct DepthDummies {
    VkImage img = VK_NULL_HANDLE;
    VmaAllocation mem = nullptr;
    VkImageView view[7]{};   // (2D, CUBE, 2D_ARRAY, CUBE_ARRAY; the others stay null and take the colour dummy)
} depth_dummies;
bool depth_dummy_on() {
    static const bool on = [] {
        const char* e = getenv("RX_VK_DEPTH_DUMMY");
        const bool v = !(e && !strcmp(e, "black"));
        logf("vk: a depth comparison with no texture reads %s (RX_VK_DEPTH_DUMMY)", v ? "depth 1.0: lit" : "the black dummy: shadowed");
        return v;
    }();
    return on;
}
std::atomic<int64_t> st_depth_dummy{0}, st_depth_dummy_null{0};

// (2026-12-02, HANDLE_ALIGN) On PS5, storage_binding_align() == 256 (vk_main.cpp:296), so Eden's
// global_memory_to_storage_buffer_pass (StorageOffset) bakes (raw_addr & (salign - 1)) into every SSBO load offset
// — including handle_programs! vk_shader.cpp's stage_storage_base() returned raw_addr without masking ~(salign - 1),
// which double-added the 64-byte alignment remainder whenever OoT's double-buffered clustered light table sat at
// +0x40 mod 256 (0x53b77a040 vs 0x53b762000), corrupting ALL light/shadow handles on every odd frame (15 Hz flashing
// on Bongo Bongo, Link's hat rim, and Zora's River water!). Implemented here in unstamped vk_draw.cpp so
// translator_files.stamp (shader cache) is untouched. RX_VK_HANDLE_ALIGN_FIX=0 reverts.
static bool handle_align_fix_on() {
    static const bool on = !getenv("RX_VK_HANDLE_ALIGN_FIX") || atoi(getenv("RX_VK_HANDLE_ALIGN_FIX")) != 0;
    return on;
}
static uint64_t stage_storage_base_aligned(const NvnState& s, const Stage& st, uint32_t binding) {
    if (binding >= st.info.storage_buffers_descriptors.size()) return 0;
    const auto& d = st.info.storage_buffers_descriptors[binding];
    const uint64_t addr = stage_cbuf_word(s, st, d.cbuf_index, d.cbuf_offset) |
                          (uint64_t)stage_cbuf_word(s, st, d.cbuf_index, d.cbuf_offset + 4) << 32;
    return addr & ~(storage_binding_align() - 1);
}
static uint32_t stage_storage_word_aligned(uint64_t base, uint32_t offset) {
    uint32_t v = 0;
    static const bool live = env_on("RX_VK_HANDLES_LIVE");
    if (base) {
        if (live) host->gpu_read(base + offset, &v, 4);
        else ub_read(base + offset, &v, 4);
    }
    return v;
}
static uint32_t stage_handle_aligned(const NvnState& s, const Stage& st, uint32_t program, uint32_t element) {
    if (!handle_align_fix_on() || storage_binding_align() <= 16) return stage_handle(s, st, program, element);
    if (program >= st.info.handle_programs.size()) return 0;
    return Shader::EvaluateHandleProgram(
               st.info.handle_programs[program],
               [&](uint32_t index, uint32_t offset) -> uint32_t { return stage_cbuf_word(s, st, index, offset); },
               [&](uint32_t binding, uint32_t offset) -> uint32_t {
                   return stage_storage_word_aligned(stage_storage_base_aligned(s, st, binding), offset);
               },
               element)
        .value_or(0U);
}
static void stage_handles_aligned(const NvnState& s, const Stage& st, uint32_t program, uint32_t count, uint32_t* out) {
    if (!handle_align_fix_on() || storage_binding_align() <= 16) {
        stage_handles(s, st, program, count, out);
        return;
    }
    if (program >= st.info.handle_programs.size()) {
        std::fill(out, out + count, 0u);
        return;
    }
    struct Word { uint32_t index, offset, value; };
    std::array<Word, 16> words;
    size_t num_words = 0;
    const auto read_cbuf = [&](uint32_t index, uint32_t offset) -> uint32_t {
        for (size_t w = 0; w < num_words; w++)
            if (words[w].index == index && words[w].offset == offset) return words[w].value;
        const uint32_t value = stage_cbuf_word(s, st, index, offset);
        if (num_words < words.size()) words[num_words++] = {index, offset, value};
        return value;
    };
    static_assert(Shader::Info::MAX_SSBOS <= 64, "one bit a binding");
    std::array<uint64_t, Shader::Info::MAX_SSBOS> bases;
    uint64_t known = 0;
    const auto read_storage = [&](uint32_t binding, uint32_t offset) -> uint32_t {
        if (binding >= bases.size()) return 0U;
        if (!(known >> binding & 1)) bases[binding] = stage_storage_base_aligned(s, st, binding), known |= uint64_t{1} << binding;
        return stage_storage_word_aligned(bases[binding], offset);
    };
    const auto& code = st.info.handle_programs[program];
    for (uint32_t k = 0; k < count; k++) out[k] = Shader::EvaluateHandleProgram(code, read_cbuf, read_storage, k).value_or(0U);
}

/// A handle word pair as the shader reads it (Eden's TexturePair: primary, optionally ORed with a secondary)
template <class D>
uint32_t handle_of(const NvnState& s, const Stage& st, const D& d, uint32_t k) {
    if constexpr (requires { d.handle_program; }) {   // (read from a storage buffer: its handle program's; of a table, element k's)
        if (d.handle_program != ~0U) return stage_handle_aligned(s, st, d.handle_program, k);
    }
    const uint32_t step = 1u << d.size_shift;
    uint32_t h = stage_cbuf_word(s, st, d.cbuf_index, d.cbuf_offset + k * step);
    if constexpr (requires { d.has_secondary; }) {
        if (d.has_secondary) {
            const uint32_t a = h << d.shift_left;
            const uint32_t b = stage_cbuf_word(s, st, d.secondary_cbuf_index, d.secondary_cbuf_offset + k * step)
                               << d.secondary_shift_left;
            h = a | b;
        }
    }
    return h;
}

/// (Fritchii d603d98bb, HandleIsStoragePointer) The handle word of texture k is where a storage buffer of the same program
/// keeps its 8-byte address (and the handle is not computed per draw). (Lichii 282a585a) Or the translation saw the word
/// reach the handle only as a load's address (TextureDescriptor::handle_is_pointer_word), storage buffer or not
bool handle_is_storage_pointer(const Shader::Info& info, const Shader::TextureDescriptor& d, uint32_t k) {
    static const bool off = getenv("RX_VK_HANDLE_POINTER") && getenv("RX_VK_HANDLE_POINTER")[0] == '1';
    if (off || d.handle_program != ~0U) return false;
    if (d.handle_is_pointer_word) return true;
    const uint32_t at = d.cbuf_offset + (k << d.size_shift);
    for (const auto& sb : info.storage_buffers_descriptors) {
        if (sb.cbuf_index != d.cbuf_index) continue;
        for (uint32_t j = 0; j < sb.count; j++) {
            const uint32_t a = sb.cbuf_offset + j * 16;
            if (at >= a && at < a + 8) return true;
        }
    }
    return false;
}

/// The view a texture handle samples (null: nothing resolves)
/// The handles a recording resolved, with what they gave (draws bind the same textures again and again: the slot
/// lookup, the cache's key and the view's are made once a recording, and again when a slot is registered anew)
struct HandleHit {
    VkImageView view;
    Texture* tex;
    uint64_t destroy_gen;
    uint32_t level;   // (the image level the view starts at)
    uint32_t version; // (the slot's, when resolved)
    uint32_t tex_epoch;   // (the texture epoch it was last touched in)
    bool sampling;    // (its use reads the texture's contents)
};
TLS_OBJECT(handle_hits, FlatMap<uint64_t, HandleHit>)
// (longshot) RX_VK_TRACE_TEX=<w>x<h>,...: each draw sampling a texture of that size is logged with its state, every 30th frame, 600 lines: a
// model that does not show is found by its textures, and whether the game draws it, and how, read from the line
thread_local const Texture* trace_tex_hit = nullptr;
thread_local uint32_t trace_tex_mask = 0;
bool trace_tex_wanted(const Texture* t) {
    static const std::vector<std::pair<uint32_t, uint32_t>> want = [] {
        std::vector<std::pair<uint32_t, uint32_t>> v;
        if (const char* e = getenv("RX_VK_TRACE_TEX"))
            for (const char* q = e; *q;) {
                uint32_t w = 0, h = 0;
                if (sscanf(q, "%ux%u", &w, &h) == 2) v.push_back({w, h});
                q = strchr(q, ',');
                if (!q) break;
                q++;
            }
        return v;
    }();
    for (size_t i = 0; i < want.size(); i++)
        if (t->width == want[i].first && t->height == want[i].second) trace_tex_mask |= 1u << i;
    return !want.empty() && trace_tex_mask == (1u << want.size()) - 1;   // (a draw with all of them)
}
thread_local VkFormat last_view_format = VK_FORMAT_UNDEFINED;   // (longshot: RX_VK_LOG_IMG, the view last made)
bool log_img_wanted(uint64_t key) {   // (longshot) RX_VK_LOG_IMG=<key prefix,...>: its texture and image bindings, 8 times
    static const char* want = getenv("RX_VK_LOG_IMG");
    if (!want) return false;
    char hex[24];
    snprintf(hex, sizeof hex, "%016llx", (unsigned long long)key);
    for (const char* q = want; *q;) {
        const char* e = q;
        while (*e && *e != ',') e++;
        if (e > q && !strncmp(hex, q, (size_t)(e - q))) return true;
        q = *e ? e + 1 : e;
    }
    return false;
}

int64_t st_view_kept, st_desc_kept;   // (2026-11-21: views and descriptor sets kept through other textures' destroys)
/// (2026-11-21) The textures a descriptor build resolved (null ones left out), and whether it holds anything the destroy ring
/// cannot vouch for: a handle that resolved to no texture (the dummy, or the upload placeholder), or texel buffer views
TLS_OBJECT(desc_texs, std::vector<const Texture*>)
thread_local bool desc_texs_fragile = false;
inline void desc_tex_note(uint32_t handle, const Texture* tex) {
    if (tex) desc_texs().push_back(tex);
    else if (handle) desc_texs_fragile = true;
}
/// Whether a descriptor set resolved at destroy generation `from` still stands at `to` for its textures
bool desc_textures_kept(const std::vector<const Texture*>& texs, bool fragile, uint64_t from, uint64_t to) {
    if (from == to) return true;
    if (fragile) return false;
    for (const Texture* t : texs)
        if (!texture_kept_since(t, from, to)) return false;
    return true;
}
VkImageView texture_view_of(uint32_t handle, VkImageViewType want, ViewUse use, VkFormat storage_as = VK_FORMAT_UNDEFINED,
                            Texture** tex_out = nullptr, uint32_t* level_out = nullptr) {
    const uint32_t version = texture_slot_version((int)(handle & 0xFFFFF));
    const uint64_t dgen = texture_destroy_generation();
    const uint64_t key = (uint64_t)(handle & 0xFFFFF) | (uint64_t)want << 20 | (uint64_t)use << 28 | (uint64_t)storage_as << 32;
    static const bool log_hits = env_on("RX_VK_LOG_HITS");
    static int64_t st_hit, st_new, st_ver, st_gen, st_n;
    const auto it = handle_hits().find(key);
    if (log_hits) {   // (the counters were a second search of this map on every binding, with the log off)
        if (++st_n % 200000 == 0)
            logf("vk: handle hits %lld, new %lld, slot re-registered %lld, a texture destroyed %lld", (long long)st_hit,
                 (long long)st_new, (long long)st_ver, (long long)st_gen);
        if (it == handle_hits().end()) st_new++;
        else if (it->second.version != version) st_ver++;
        else if (it->second.destroy_gen != dgen) st_gen++;
        else st_hit++;
    }
    // (2026-11-21, gone_ring.h) a texture destroyed since the view was resolved that was not its own: the view stands
    if (it != handle_hits().end() && it->second.version == version && it->second.destroy_gen != dgen &&
        texture_kept_since(it->second.tex, it->second.destroy_gen, dgen))
        it->second.destroy_gen = dgen, st_view_kept++;
    if (it != handle_hits().end() && it->second.version == version && it->second.destroy_gen == dgen) {
        if (it->second.tex && it->second.tex_epoch != texture_epoch()) {   // (once a submission: its age and contents)
            if (!texture_touch_quick(it->second.tex, it->second.sampling)) {
                ParLock lk;
                texture_touch(it->second.tex, it->second.sampling);
            }
            it->second.tex_epoch = texture_epoch();
        }
        if (tex_out) *tex_out = it->second.tex;
        if (level_out) *level_out = it->second.level;
        return it->second.view;
    }
    ParLock lk;
    nvn_tex t;
    nvn_view v;
    bool has_view = false;
    VkImageView view = VK_NULL_HANDLE;
    Texture* tex = nullptr;
    uint32_t level = 0;
    const bool known = texture_of((int)(handle & 0xFFFFF), &t, &v, &has_view);
    if (known) {
        tex = texture_get(&t, use == ViewUse::Sample || use == ViewUse::Storage);
        if (tex) view = texture_view(tex, &t, has_view ? &v : nullptr, want, use, &last_view_format, storage_as);
        if (tex) level = image_level(tex, has_view ? view_level(&v) : 0);
    }
    if (!view) {   // (what a shader reads as the dummy instead: once per texture slot)
        static std::unordered_map<uint32_t, int> told;
        if (told.size() < 64 && !told[handle & 0xFFFFF]++) {
            if (!known)
                logf("vk: texture slot %#x (handle %#x) is not registered: sampled as the dummy", handle & 0xFFFFF, handle);
            else
                logf("vk: texture slot %#x (handle %#x): %s; NVN target %d format %#x %ux%ux%u levels %u gpu %#llx, view %s "
                     "(format %#x target %d), wanted view type %d use %d",
                     handle & 0xFFFFF, handle, tex ? "no view of it" : "no image for it", t.d.target, t.d.format, t.d.width,
                     t.d.height, t.d.depth, t.d.levels, (unsigned long long)t.gpu, has_view ? "yes" : "no",
                     has_view && v.set_format ? v.format : 0, has_view && v.set_target ? v.target : -1, (int)want, (int)use);
        }
    }
    handle_hits()[key] = {view, tex, dgen, level, version, texture_epoch(), use == ViewUse::Sample || use == ViewUse::Storage};
    if (tex_out) *tex_out = tex;
    if (level_out) *level_out = level;
    return view;
}

/// A uniform buffer's descriptor range: the bank uploaded (driver banks, c1) or the user buffer in its pool
struct BankCache {
    const Program* prog = nullptr;
    int stage = -1;
    uint32_t index = 0, size = 0;
    uint64_t at = 0;
    VkBuffer buf = VK_NULL_HANDLE;   // (the stream it is in: a recording may have moved to a bigger one since)
    uint64_t bind_gen = ~0ull;   // (the bindings it was made for: the same and no new grid, the same bank)
    uint32_t grid[3]{};
    std::vector<uint8_t> bytes;
};
TLS_OBJECT(bank_cache, std::array<std::array<BankCache, kNvnStages>, 2>)   // [c0 or c2][NVN stage]: the last upload (draws in a row share most of it)
// (AyyBeeDee20738, PR 252) An indirect dispatch's grid as its program reads it from c0+0..0xc. dispatch() fills it from guest
// memory as the recording saw it, but OoT's foliage culling chains write the next pass's group counts on the GPU in the same
// frame: the program read stale counts (its own work bounds) and culled plants or kept last frame's. grid_patch_want: c0 gets an
// upload of its own, grid_patch_at, into which dispatch() copies the 12 bytes of arguments on the GPU just before the dispatch,
// as the console's hardware sees them. RX_VK_NO_GRID_PATCH=1: as before
thread_local bool grid_patch_want = false;
thread_local uint64_t grid_patch_at = UINT64_MAX;
thread_local VkBuffer grid_patch_buf = VK_NULL_HANDLE;   // (the stream c0 went to: PR 585's streams can move on)

int desc_reuse_level();   // (below: RX_VK_DESC_REUSE and the Descriptor reuse row)
/// (longshot) A draw's uniform copies (uniform_range) are read from guest memory together once its descriptors are built, with
/// pools_mu taken once for all of them (memory_read_as_submitted_many) rather than once a copy: the lock and its release were
/// two thirds of a copy's time on an Arc B580 (HOS_SAMPLE, Castle Town's market: about 10,000 copies a frame, 4 a draw). The
/// stream's bytes they fill are read by the GPU alone, after the recording is submitted. RX_VK_UB_READ_BATCH=0: each read where
/// it is asked, as before; 2 (a test): both, compared, the differences counted in the log
int ub_read_batch_mode() {
    static const int mode = [] {
        const char* e = getenv("RX_VK_UB_READ_BATCH");
        return e && *e ? std::clamp(atoi(e), 0, 2) : 1;
    }();
    return mode;
}
TLS_OBJECT(ub_reads_pending, std::vector<SubmittedRead>)   // (the build's reads not made yet: ub_reads_flush)
void ub_reads_flush() {
    std::vector<SubmittedRead>& p = ub_reads_pending();
    if (p.empty()) return;
    if (ub_read_batch_mode() == 2) {
        static thread_local std::vector<uint8_t> again;
        static std::atomic<int64_t> asked{0}, differ{0};
        for (const SubmittedRead& r : p) {
            again.resize(r.n);
            const SubmittedRead one{r.gpu, again.data(), r.n};
            memory_read_as_submitted_many(&one, 1);
            if (std::memcmp(again.data(), r.dst, r.n)) differ++;
            if (++asked % 200000 == 0)
                logf("vk: ub read batch (check): %lld reads made again at their draw's end, %lld differed", (long long)asked.load(),
                     (long long)differ.load());
        }
    } else {
        memory_read_as_submitted_many(p.data(), p.size());
    }
    p.clear();
}
struct UbReadsScope {   // (build_descriptors: its reads made when it is over, whichever way it ends)
    ~UbReadsScope() { ub_reads_flush(); }
};
/// (longshot) A recording's uniform copies, by address and size: a draw that binds the range an earlier draw of the recording had
/// copied into the stream, with the same captures in view (memory_capture_view), is given that copy instead of one of its own. In
/// Castle Town's market on an Arc B580 the snapshot made 10,400 copies a frame, 19 MB, of 4,200 distinct ranges, 2.4 MB, and a
/// range's contents were the same in every copy of it within a recording (RX_VK_UB_SNAP_DEDUP=2 in the market: 9.9 million
/// compared, none differed). By size as well as address: an address is bound with different sizes (a program's used size of
/// it). The stream's own updates to a range (ub_overlay) come before this, as before. RX_VK_UB_SNAP_DEDUP=0: a copy for every
/// binding, as before; 2 (a test): a copy for every binding all the same, each compared with the recording's first copy of its
/// range, the differences counted in the log
int ub_snap_dedup_mode() {
    static const int mode = [] {
        const char* e = getenv("RX_VK_UB_SNAP_DEDUP");
        return e && *e ? std::clamp(atoi(e), 0, 2) : 1;
    }();
    return mode;
}
struct UbSnap {
    uint64_t addr = 0, n = 0, view = 0, epoch = 0, at = 0;
    VkBuffer buf = VK_NULL_HANDLE;
    std::vector<uint8_t> bytes;   // (RX_VK_UB_SNAP_DEDUP=2: the first copy's contents)
};
constexpr size_t kUbSnaps = 4096;   // (a thread's: a recording in the market held about 130 distinct ranges)
TLS_OBJECT(ub_snaps, std::vector<UbSnap>)
/// The slot of (addr, n) in the thread's table: its own (hit: this recording's copy, with these captures in view), or one to fill
/// (another recording's, or this one's of the range with other captures in view); nullptr when 16 probes found neither
UbSnap* ub_snap_slot(uint64_t addr, uint64_t n, uint64_t view, bool& hit) {
    hit = false;
    if (!cur) return nullptr;
    std::vector<UbSnap>& snaps = ub_snaps();
    if (snaps.empty()) snaps.resize(kUbSnaps);
    uint64_t h = (addr ^ n * 0x9E3779B97F4A7C15ull) * 0xBF58476D1CE4E5B9ull;
    h ^= h >> 31;
    const uint64_t epoch = cur->ub_snap_epoch;
    for (size_t i = 0; i < 16; i++) {
        UbSnap& e = snaps[(h + i) & (kUbSnaps - 1)];
        if (e.epoch != epoch) return &e;
        if (e.addr == addr && e.n == n) {
            hit = e.view == view;
            return &e;
        }
    }
    return nullptr;
}
void ub_snap_count(bool hit, uint64_t n) {
    static thread_local int64_t asked, given, saved;
    asked++;
    if (hit) given++, saved += (int64_t)n;
    if (asked % 4000000 == 0)
        logf("vk: uniform copies (RX_VK_UB_SNAP_DEDUP=%d): %lld of %lld given the recording's earlier copy of their range, %.1f MB not "
             "copied", ub_snap_dedup_mode(), (long long)given, (long long)asked, saved / 1048576.0);
}
/// (RX_VK_UB_SNAP_DEDUP=2) The copy made now, as with the switch off, and compared with the recording's first of the range
void ub_snap_check(UbSnap* memo, bool hit, uint64_t addr, uint8_t* dst, uint64_t n) {
    static thread_local std::vector<uint8_t> now;
    now.assign(n, 0);
    memory_read_as_submitted(addr, now.data(), n);
    std::memcpy(dst, now.data(), n);   // (the stream is written, never read back: write-combined)
    if (hit && memo && memo->bytes.size() == n) {
        static std::atomic<int64_t> compared{0}, differ{0};
        if (std::memcmp(memo->bytes.data(), now.data(), n)) {
            static std::atomic<int> shown{0};
            if (shown++ < 8)
                logf("vk: uniform copies (check): %#llx +%#llx differs from the recording's first copy of it",
                     (unsigned long long)addr, (unsigned long long)n);
            differ++;
        }
        if (++compared % 100000 == 0)
            logf("vk: uniform copies (check): %lld compared with the recording's first copy of their range, %lld differed",
                 (long long)compared.load(), (long long)differ.load());
    } else if (memo) {
        memo->bytes.assign(now.begin(), now.end());
    }
}
/// (longshot) Whether a uniform buffer is copied into the stream as submitted rather than bound where the game keeps it
/// (RX_VK_UB_SNAPSHOT; the reason in uniform_range). On by default on Intel, its iGPUs and its discrete Arc cards alike
bool ub_snapshot_wanted() {
    if (const char* e = getenv("RX_VK_UB_SNAPSHOT")) return !env_value_off(e);
    return dev.props.vendorID == 0x8086;
}
// (2026-11-23, TO1: the Kakariko gate GPU hang without a translator change) OoT's meshlet culling task shader 2c56dc1006942f74
// (read offline from the console's cache: _spv/507e946d64f2d55e_r0_s0_m5_task_nocullcache.txt) enters its occlusion test, a
// walk over a coarse depth grid of up to (c3 byte 3088) x (c3 byte 3092) cells per meshlet, only while bit 4 (16) of its
// c3 word at byte 1920 is set; with it clear the branch is skipped and the grid walk with it. RX_VK_MESH_NOCULL's IR pattern
// (bank 3 byte 2320, AND 4) is not in this build of the shader, and changing it would be a translator change. Here: for the
// task stage (NVN stage 6) of a program whose task code key starts with one of RX_VK_TASK_NOOCCL=<prefix,...> (off unless
// set), bank 3 is bound as a copy with that bit cleared. Which way the skipped test counts (drawn or left out) is not proven
// from the code: the test run shows it (models there, or missing)
bool task_noocc_wanted(const NvnState& s, const Stage& st, uint32_t index, uint64_t n) {
    static const char* list = getenv("RX_VK_TASK_NOOCCL");
    if (!list || !*list || index != 3 || st.nvn_stage != 6 || n < 1924) return false;
    const std::string codes = program_code_keys(s);
    for (const char* q = list; *q;) {
        const char* e = q;
        while (*e && *e != ',') e++;
        if (e > q) {
            const std::string want = " 6:" + std::string(q, (size_t)(e - q));
            if (codes.find(want) != std::string::npos) return true;
        }
        q = *e ? e + 1 : e;
    }
    return false;
}
void task_noocc_note(uint64_t addr, uint32_t before) {
    static std::atomic<int64_t> n{0};
    if (n.fetch_add(1, std::memory_order_relaxed) % 2000 == 0)
        logf("vk: task occlusion test off: bank 3 at %#llx word 1920 %#x -> %#x (%lld so far; RX_VK_TASK_NOOCCL)",
             (unsigned long long)addr, before, before & ~16u, (long long)n.load(std::memory_order_relaxed));
}
VkDescriptorBufferInfo uniform_range(const NvnState& s, const Stage& st, uint32_t index) {
    VkDescriptorBufferInfo bi{VK_NULL_HANDLE, 0, VK_WHOLE_SIZE};
    const uint64_t align = std::max<uint64_t>(dev.props.limits.minUniformBufferOffsetAlignment, 16);
    uint32_t used = index < Shader::Info::MAX_CBUFS ? st.info.constant_buffer_used_sizes[index] : 0;
    // Global fallbacks read descriptor words added after the IR's constant-bank usage was collected.
    if (st.info.uses_global_memory)
        for (const auto& d : st.info.storage_buffers_descriptors)
            if (d.cbuf_index == index) used = std::max(used, d.cbuf_offset + d.count * 16u);
    if (index == 0 || index == 2) {   // the driver's banks: only what the program reads of them
        FINE_SCOPE(FT_BANK);
        FINE_N(FC_BANK_CALLS, 1);
        const uint32_t n = std::clamp<uint32_t>((used + 15) & ~15u, 16, 0xA00);
        BankCache& c = bank_cache()[index == 2][std::clamp(st.nvn_stage, 0, kNvnStages - 1)];
        if (index == 0 && st.nvn_stage == 5 && grid_patch_want) {   // (PR 252) an upload of its own, patched on the GPU
            const uint64_t at = stream_alloc(n, align);
            if (at == UINT64_MAX) return bi;
            driver_bank_fill(s, 0, 5, cur->mapped + at, n);
            grid_patch_at = at, grid_patch_buf = cur->stream;
            c.at = UINT64_MAX;   // (not shared: its first words change on the GPU)
            return {cur->stream, at, n};
        }
        const bool grid_same = st.nvn_stage != 5 || !std::memcmp(c.grid, s.grid, sizeof c.grid);
        static const bool no_bank_cache = desc_reuse_level() == 0;   // (RX_VK_DESC_REUSE=never: filled every time)
        // (longshot) a graphics stage's c2 is made from its textures, samplers and images, its c0 from its storage buffers: it stands while
        // those do, whatever else was bound (a uniform buffer for each draw). RX_VK_BANK_GEN_OFF=1: while nothing at all was bound anew)
        static const bool stage_gen_off = env_on("RX_VK_BANK_GEN_OFF");
        const int bank_stage = std::clamp(st.nvn_stage, 0, kNvnStages - 1);
        const uint64_t gen = stage_gen_off || bank_stage > 4 ? s.bind_gen : index == 2 ? s.tex_gen[bank_stage] : s.ssbo_gen[bank_stage];
        if (!no_bank_cache && c.at != UINT64_MAX && c.bind_gen == gen && grid_same && c.size >= n) {
            FINE_N(FC_BANK_GEN, 1);
            return {c.buf, c.at, n};
        }
        static thread_local std::vector<uint8_t> tmp;
        tmp.resize(n);
        FINE_N(FC_BANK_FILLS, 1);
        FINE_N(FC_BANK_FILL_BYTES, n);
        driver_bank_fill(s, (int)index, st.nvn_stage, tmp.data(), n);
        static const bool check = env_on("RX_VK_CHECK_BANKS");   // (the fill against the word path)
        if (check)
            for (uint32_t off = 0; off < n; off += 4) {
                const uint32_t w = driver_bank_word(s, (int)index, st.nvn_stage, off);
                static int bad;
                if (std::memcmp(&w, tmp.data() + off, 4) && bad++ < 20)
                    logf("vk: bank c%u stage %d word %#x: fill %#x, word path %#x", index, st.nvn_stage, off,
                         *(const uint32_t*)(tmp.data() + off), w);
            }
        if (c.at != UINT64_MAX && c.size >= n && c.bytes.size() >= n && !std::memcmp(c.bytes.data(), tmp.data(), n) &&
            c.prog != nullptr) {
            c.bind_gen = gen;
            std::memcpy(c.grid, s.grid, sizeof c.grid);
            FINE_N(FC_BANK_SAME, 1);
            return {c.buf, c.at, n};
        }
        const uint64_t at = stream_alloc(n, align);
        if (at == UINT64_MAX) return bi;
        FINE_N(FC_BANK_NEW, 1);
        FINE_N(FC_BANK_NEW_BYTES, n);
        std::memcpy(cur->mapped + at, tmp.data(), n);
        c.bind_gen = gen;
        std::memcpy(c.grid, s.grid, sizeof c.grid);
        c.prog = (const Program*)1, c.at = at, c.buf = cur->stream, c.size = n, c.bytes = tmp;
        return {cur->stream, at, n};
    }
    if (index == 1) {
        FINE_SCOPE(FT_C1);
        FINE_N(FC_C1_CALLS, 1);
        const uintptr_t key = (uintptr_t)&st;
        auto it = cur->c1_at.find(key);
        const uint64_t n = std::max<uint64_t>((st.c1.size() + 15) & ~15ull, 16);
        if (it != cur->c1_at.end()) return {it->second.first, it->second.second, n};
        const uint64_t at = stream_alloc(n, align);
        if (at == UINT64_MAX) return bi;
        std::memset(cur->mapped + at, 0, n);
        std::memcpy(cur->mapped + at, st.c1.data(), st.c1.size());
        cur->c1_at[key] = {cur->stream, at};
        return {cur->stream, at, n};
    }
    if (index >= 3 && index < 3 + 16) {
        FINE_SCOPE(FT_UBO);
        FINE_N(FC_UBO_CALLS, 1);
        const nvn_p_bind_buf& u = s.ubo[std::clamp(st.nvn_stage, 0, kNvnStages - 1)][index - 3];
        if (!u.addr) return bi;
        const uint64_t want = used ? std::max<uint64_t>(used, 16) : std::max<uint64_t>(u.size, 16);
        const uint64_t n = std::min<uint64_t>(std::min<uint64_t>(want, u.size ? std::max<uint64_t>(u.size, 16) : want),
                                              dev.props.limits.maxUniformBufferRange);
        // (updates the stream made to this range in this submission or ones still in flight: a copy with them in)
        // (room first: the overlay copies into the stream's mapping, which a move to a bigger stream in the middle would change)
        if (stream_reserve(n, align))
            if (const uint64_t at = ub_overlay(u.addr, n, cur->mapped, stream_alloc, align); at != UINT64_MAX) {
                FINE_N(FC_UBO_OVERLAY, 1);
                if (task_noocc_wanted(s, st, index, n)) {
                    uint32_t w = 0;
                    std::memcpy(&w, cur->mapped + at + 1920, 4);
                    if (w & 16u) {
                        task_noocc_note(u.addr, w);
                        w &= ~16u;
                        std::memcpy(cur->mapped + at + 1920, &w, 4);
                    }
                }
                // (LC1, newlogs30: the cap's copy was made after this path only, so a fragment bank 6 the stream had updated
                // in this submission kept the game's 1000: the cap tests could not rule the loop out. The overlay is already
                // a copy in the stream: its word is held here too)
                if (index == 6 && st.nvn_stage == 1 && n >= 1812) {
                    static const uint32_t ocap = [] {
                        const char* e = getenv("RX_VK_LIGHT_CAP");
                        return e ? (uint32_t)strtoul(e, nullptr, 0) : 0u;
                    }();
                    uint32_t v = 0;
                    std::memcpy(&v, cur->mapped + at + 1808, 4);
                    if (ocap && v > ocap && v <= 65536) {
                        std::memcpy(cur->mapped + at + 1808, &ocap, 4);
                        static std::atomic<int64_t> ocapped{0};
                        if (ocapped.fetch_add(1, std::memory_order_relaxed) % 2000 == 0)
                            logf("vk: light cap: an updated fragment bank 6 at %#llx held to %u (the game's %u; %lld so far)",
                                 (unsigned long long)u.addr, ocap, v, (long long)ocapped.load(std::memory_order_relaxed));
                    }
                }
                return {cur->stream, at, n};
            }
        // (2026-11-23, LC1: the Kakariko GPU hang) the lit fragment shaders (7417455821baf4f9, a5f1042f8fc75223, 46c14f8ee79c5349 and
        // others, read offline in _spv/) loop over a screen cell's light list min(ssbo0[cell], c6 word 452) + 1 times, the body
        // ~2000 instructions; c6 word 452 (byte 1808) is 1000 in play (newlogs25). After the cucco box breaks, a cell's list grows
        // and a large draw's pixels run up to 1001 rounds each: the GPU holds for seconds and the console's compositor is killed
        // (newlogs19-25). Here that word, when it is over RX_VK_LIGHT_CAP (off by default; it did not stop the hang), is bound as a copy with it set to
        // the cap, made once a recording per block (a fragment stage's bank 6 only). Lights past the 64th in one cell go unlit
        if (task_noocc_wanted(s, st, index, n)) {
            uint32_t w = 0;
            if (ub_read(u.addr + 1920, &w, 4) && (w & 16u)) {
                struct NoMemo { uint64_t epoch = 0, addr = 0, at = 0, n = 0; VkBuffer buf = VK_NULL_HANDLE; };
                static thread_local NoMemo memo;
                if (memo.epoch == cur->ub_snap_epoch && memo.addr == u.addr && memo.n == n && memo.buf == cur->stream)
                    return {memo.buf, memo.at, n};
                if (stream_reserve(n, align)) {
                    const uint64_t at = stream_alloc(n, align);
                    if (at != UINT64_MAX && memory_read_as_submitted(u.addr, cur->mapped + at, n)) {
                        uint32_t c = 0;
                        std::memcpy(&c, cur->mapped + at + 1920, 4);
                        task_noocc_note(u.addr, c);
                        c &= ~16u;
                        std::memcpy(cur->mapped + at + 1920, &c, 4);
                        memo = {cur->ub_snap_epoch, u.addr, at, n, cur->stream};
                        return {cur->stream, at, n};
                    }
                }
            }
        }
        if (index == 6 && st.nvn_stage == 1 && n >= 1812) {
            static const uint32_t cap = [] {
                const char* e = getenv("RX_VK_LIGHT_CAP");
                return e ? (uint32_t)strtoul(e, nullptr, 0) : 0u;   // (off by default: newlogs26/27 hung at 64 and at 1)
            }();
            uint32_t v = 0;
            if (cap && ub_read(u.addr + 1808, &v, 4) && v > cap && v <= 65536) {
                struct CapMemo { uint64_t epoch = 0, addr = 0, at = 0, n = 0; VkBuffer buf = VK_NULL_HANDLE; };
                static thread_local CapMemo memo;
                if (memo.epoch == cur->ub_snap_epoch && memo.addr == u.addr && memo.n == n && memo.buf == cur->stream)
                    return {memo.buf, memo.at, n};
                if (stream_reserve(n, align)) {
                    const uint64_t at = stream_alloc(n, align);
                    if (at != UINT64_MAX && memory_read_as_submitted(u.addr, cur->mapped + at, n)) {
                        std::memcpy(cur->mapped + at + 1808, &cap, 4);
                        memo = {cur->ub_snap_epoch, u.addr, at, n, cur->stream};
                        static std::atomic<int64_t> capped{0};
                        if (capped.fetch_add(1, std::memory_order_relaxed) % 2000 == 0)
                            logf("vk: light cap: a cell's light list held to %u (the game's %u) in a fragment bank 6 at %#llx "
                                 "(%lld so far; RX_VK_LIGHT_CAP=0: off)", cap, v, (unsigned long long)u.addr,
                                 (long long)capped.load(std::memory_order_relaxed));
                        return {cur->stream, at, n};
                    }
                }
            }
        }
        // (RX_VK_UB_SNAPSHOT=1: the contents as they are now, in the stream, not the pool the GPU reads later)
        // (on by default on Intel: when the GPU reads the game's memory itself as it runs the frame, the game has by then
        // written the next frame's uniforms over the ones submitted (the per-object matrices are in memory it reuses frame
        // after frame). Longshot #446. PS5: the same can hold with RX_VK_CAPTURE=0 (guest pools read in place): the black
        // props are a candidate, RX_VK_UB_SNAPSHOT=1 the test; the parallel replay is not made with it (par_snapshot_serial))
        static const bool snapshot = ub_snapshot_wanted();
        // (but a range the GPU writes earlier in this submission, in any of its parts, or in an earlier submission the GPU
        // has not done yet, is bound in place, where the GPU reads it after that write: guest memory and the captures, which
        // the copy is made from, do not have the GPU's bytes yet. Not asked while a parallel replay records segments
        // (RX_VK_PARALLEL), whose writes are not noted: memory_gpu_written)
        const int gpu_written = snapshot && memory_gpu_writes_any() && !par_active.load(std::memory_order_relaxed)
                                    ? memory_gpu_written(u.addr < (1ull << 40) ? u.addr : host->gpu_guest(u.addr), n) : 0;
        // (2026-11-21, Rekarina 1.2.8 vk_usnap.c USNAP_LIVE_SIZE) the fog's light injection, a compute pass, reads a uniform
        // block of 0x3500 bytes the game keeps in two buffers by frame and writes after the submission and before the console's
        // GPU would read it, with no CPU wait between: a copy as submitted held an older state in some frames and the light
        // shafts falling from above lost their light for a frame, their smoothing showing it for eight (Rekarina: 25-38 dips
        // per 1000 frames, 0 read in place). So with the snapshot on that block alone is bound where it is, as with it off.
        // RX_VK_UB_LIVE_SIZE=<bytes> (0: copied as every other block)
        static const uint64_t live_size = [] {
            const char* e = getenv("RX_VK_UB_LIVE_SIZE");
            return (uint64_t)(e ? strtoull(e, nullptr, 0) : 0x3500ull);
        }();
        const bool live = snapshot && live_size && st.nvn_stage == 5 && u.size == live_size;
        if (live) {
            static std::atomic<int> told{0};
            if (told.fetch_add(1, std::memory_order_relaxed) < 2)
                logf("vk: uniform block %#llx of %#llx bytes of a compute program read in place with the snapshot on "
                     "(the light injection's: RX_VK_UB_LIVE_SIZE)", (unsigned long long)u.addr, (unsigned long long)u.size);
        }
        BufferRef b = snapshot && !gpu_written && !live ? BufferRef{} : gpu_buffer_bind(u.addr, n, false);
        static std::atomic<int64_t> after_gpu[2][2];
        if (gpu_written) after_gpu[gpu_written - 1][b && !(b.offset & (align - 1)) ? 0 : 1].fetch_add(1, std::memory_order_relaxed);
        if (b && !(b.offset & (align - 1))) return {b.buffer, b.offset, n};   // (a power of two: Vulkan's, and stream_reserve asks it)
        // (longshot #952: the sharing and the batched reads are the snapshot's alone: with it off, a range that can't be bound in
        // place, unaligned or outside the pools, is read and copied at its binding as before, and bind_descriptors keeps its delta push)
        static const int dedup = snapshot ? ub_snap_dedup_mode() : 0;   // (the recording's earlier copy of the range: ub_snap_slot)
        bool hit = false;
        const uint64_t view = dedup ? memory_capture_view() : 0;
        UbSnap* memo = dedup ? ub_snap_slot(u.addr, n, view, hit) : nullptr;
        if (dedup) ub_snap_count(hit && dedup == 1, n);
        if (hit && dedup == 1) return {memo->buf, memo->at, n};
        const uint64_t at = stream_alloc(n, align);   // (unaligned or outside the pools: copied into the stream)
        if (at == UINT64_MAX) return bi;
        FINE_N(FC_UBO_STREAM, 1);
        // (as the submission had it, not as the game has rewritten it since: the captures' pages)
        static const int batch = snapshot ? ub_read_batch_mode() : 0;
        if (dedup == 2) {
            ub_snap_check(memo, hit, u.addr, cur->mapped + at, n);
        } else {
            if (batch != 1) memory_read_as_submitted(u.addr, cur->mapped + at, n);
            if (batch != 0) ub_reads_pending().push_back({u.addr, cur->mapped + at, n});   // (read at the build's end: UbReadsScope)
        }
        if (memo && !hit)
            memo->addr = u.addr, memo->n = n, memo->view = view, memo->epoch = cur->ub_snap_epoch, memo->at = at, memo->buf = cur->stream;
        static int64_t copied;
        if (++copied % 5000 == 1)
            logf("vk: uniform buffer %#llx +%#llx copied into the stream (%s; %lld so)", (unsigned long long)u.addr,
                 (unsigned long long)n, b ? "unaligned" : "outside the pools", (long long)copied);
        return {cur->stream, at, n};
    }
    return bi;
}

// ---- (Longshot #3048, #3328) RX_VK_DRAW_OVERHEAD_LEAN & RX_VK_PUSH_WORDS_BULK ----
thread_local int draw_overhead_lean_mode = 1;
thread_local int push_words_bulk_mode = 1;
thread_local bool tl_reactive_wanted = false;
thread_local draw_overhead_lean::CheckStats draw_lean_stats{};
thread_local uint64_t push_words_checks = 0, push_words_mismatches = 0;

void draw_overhead_lean_begin_recording() {
    static const int env = draw_overhead_lean::parse_mode(getenv("RX_VK_DRAW_OVERHEAD_LEAN"));
    draw_overhead_lean_mode = std::clamp(env, 0, 2);
}
void push_words_bulk_begin_recording() {
    static const int env = draw_overhead_lean::parse_mode(getenv("RX_VK_PUSH_WORDS_BULK"));
    push_words_bulk_mode = std::clamp(env, 0, 2);
}
inline void draw_lean_log_summary_if_due() {
    if (draw_lean_stats.checks && draw_lean_stats.checks % 100000 == 0) {
        logf("vk: draw_overhead_lean check: %llu checks, %llu fast_skips, %llu mismatches",
             (unsigned long long)draw_lean_stats.checks,
             (unsigned long long)draw_lean_stats.fast_skips,
             (unsigned long long)draw_lean_stats.mismatches);
    }
}
[[gnu::noinline]] void draw_lean_report_mismatch(const char* what, uint64_t a, uint64_t b) {
    draw_lean_stats.mismatches++;
    if (draw_lean_stats.mismatches <= 20)
        logf("vk: draw_overhead_lean mismatch (%s): lean=%llu legacy=%llu", what, (unsigned long long)a, (unsigned long long)b);
}
[[gnu::always_inline]] inline void draw_lean_note_check(const char* what, bool ok, bool fast_skipped = false,
                                                        uint64_t a = 0, uint64_t b = 0) {
    draw_lean_stats.checks++;
    if (fast_skipped) draw_lean_stats.fast_skips++;
    if (!ok) [[unlikely]] draw_lean_report_mismatch(what, a, b);
    draw_lean_log_summary_if_due();
}

struct DescWriter {
    struct DepthSample {   // (DS1)
        Texture* tex;
        size_t img_index;
    };
    std::vector<VkWriteDescriptorSet> writes;
    std::vector<VkDescriptorBufferInfo> bufs;
    std::vector<VkDescriptorImageInfo> imgs;
    std::vector<VkBufferView> views;
    std::vector<uint8_t> tpl_data;   // (Longshot #2949: a descriptor update template's data)
    std::vector<DepthSample> depth_samples;   // (DS1: all sampled depth/stencil textures and their imgs[] slot; none with the switch off)
    const Program* prog = nullptr;   // (the program they were built for: a dispatch builds its own over a draw's)
    bool unbindable_image = false;   // (Longshot #3048: an image bind_descriptors refuses)
    DescWriter() {
        writes.reserve(32);
        bufs.reserve(48);
        imgs.reserve(32);
        views.reserve(8);
        depth_samples.reserve(8);
    }
    void reset() {
        writes.clear(), bufs.clear(), imgs.clear(), views.clear(), depth_samples.clear();
        prog = nullptr;
        unbindable_image = false;
    }
};
TLS_OBJECT(dw, DescWriter)
TLS_OBJECT(draw_sampled, std::vector<const Texture*>)   // (the textures the descriptors being built sample or store)
TLS_OBJECT(gfx_sampled, std::vector<const Texture*>)    // (the last draw's: kept while its descriptors are reused)
TLS_OBJECT(gfx_depth_sampled, std::vector<Texture*>)    // (DS1: the last graphics draw's sampled depth/stencil textures)

/// Fills dw with the program's descriptors for the bound state (bindings in Eden's order). Storage the program
/// writes is noted: textures it stores into are GPU-written, buffers it stores into are stamped (vk_memory.cpp).
struct DumpWritten { Texture* tex; uint32_t level; };
TLS_OBJECT(dump_written, std::vector<DumpWritten>)
// (RX_VK_DUMP_SAMPLED=prog[,prog...]: in a dump, the textures those programs sample too, each once, 96 at most)
TLS_OBJECT(dump_sampled, std::vector<Texture*>)
bool dump_sampled_wanted(uint64_t key) {
    static const std::vector<uint64_t> want = [] {
        std::vector<uint64_t> v;
        if (const char* e = getenv("RX_VK_DUMP_SAMPLED"))
            for (const char* q = e; *q;) {
                char* end;
                const uint64_t k = strtoull(q, &end, 16);
                if (end == q) break;
                v.push_back(k);
                q = *end ? end + 1 : end;
            }
        return v;
    }();
    return std::find(want.begin(), want.end(), key) != want.end();
}   // (RX_VK_DUMP: the storage images the descriptors let the program write)
TLS_OBJECT(dump_inputs, std::string)               // (and what it samples)
int64_t st_dummy_textures;               // (textures sampled as the dummy: no image for the handle)

void dump_input(char kind, uint32_t index, uint32_t handle, const Texture* tex) {
    char b[160];
    if (!tex)
        snprintf(b, sizeof b, " %c%u:none(%#x)", kind, index, handle);
    else
    {
        nvn_tex t;
        nvn_view v;
        bool has_view = false;
        const int nf = texture_of((int)(handle & 0xFFFFF), &t, &v, &has_view)
                           ? (has_view && v.set_format ? (int)v.format : (int)t.d.format) : -1;
        snprintf(b, sizeof b, " %c%u:#%u:%llx/f%d/n%#x/%ux%ux%u%s%s", kind, index, tex->id, (unsigned long long)tex->gpu,
                 (int)tex->format, nf, tex->width, tex->height, tex->type == VK_IMAGE_TYPE_3D ? tex->depth : tex->layers,
                 tex->gpu_written ? "/G" : "", tex->uploaded ? "/U" : "");
    }
    dump_inputs() += b;
}

/// A descriptor over 2 ms is logged, 40 times, and only while RX_VK_SLOW_DESC is set. Off, the clock is not read.
bool slow_desc_timing() {
    static const int on = env_on("RX_VK_SLOW_DESC");
    return on;
}

// (longshot) one switch read two ways, like the Robust buffers row of vk_main.cpp: the environment variable says it for test
// runs (any value, 0 off); else the row's line in longshot_options.ini in the user folder; else off.
/// (the row's value in longshot_options.ini, read before the menu has loaded it; the environment's switch first. def: no
/// file, no line, or a file older than options_version since (one whose line was only ever the old default, vk_menu.cpp
/// load))
bool menu_env_on(const char* env_name, const char* ini_key_name, bool def = false, int since = 0) {
    if (const char* e = getenv(env_name)) return !env_value_off(e);   // (longshot_env.h: the switches' one rule)
    const std::string ini = options_path();   // (vk_paths.h)
    const size_t klen = strlen(ini_key_name);
    int v = -1, version = 0;
    if (FILE* f = fopen(ini.c_str(), "r")) {
        char line[80];
        while (fgets(line, sizeof line, f)) {
            if (!strncmp(line, ini_key_name, klen) && line[klen] == '=') v = atoi(line + klen + 1);
            if (!strncmp(line, "options_version=", 16)) version = atoi(line + 16);
        }
        fclose(f);
    }
    if (v < 0 || version < since) return def;
    return v != 0;
}
/// (longshot) How far a draw keeps the descriptors (and the banks) of the draw before it, one switch for the three it had:
///   2  the Descriptor reuse row's On (the default since options_version 4): kept through registrations of the texture slots
///      it does not sample. What it does sample is checked by slot version, and the samplers by their registrations'
///      generation, instead of the global one every registration moves
///   1  the row's Off: kept while no registration at all was made since
///   0  never: every draw builds its own and fills its banks (an A/B against the reuse itself)
/// RX_VK_DESC_REUSE goes over the row for a run, with the row's values: 0 (or off) its Off, 1 (or on) its On; never: level 0.
/// (It replaces RX_VK_DESC_SLOTGEN, same values, RX_VK_NO_DESC_REUSE=1, now never, and RX_VK_DESC_REUSE_DGEN, which turned
/// off the texture-destroy check of issue 1126 and is gone: host/hos_main.c names the replacement when one is still set)
/// The row applies in play (menu_debug_rows): a draw keeps descriptors only from a build made at the same level, desc_fp_on.
/// RX_VK_DESC_REUSE holds the level for the run
std::atomic<int> desc_reuse_row{-1}, sampler_cache_row{-1};   // (the rows as the menu has them now; -1 before it has loaded)
} // namespace
void menu_debug_rows(int descriptor_reuse, int sampler_cache) {   // (vk_draw.h: the menu, when it loads and when either row changes)
    desc_reuse_row.store(descriptor_reuse != 0, std::memory_order_relaxed);
    sampler_cache_row.store(sampler_cache != 0, std::memory_order_relaxed);
}
namespace {
int desc_reuse_level() {
    static int start = -1;
    static bool env = false;
    if (start < 0) {
        const char* e = getenv("RX_VK_DESC_REUSE");
        env = e != nullptr;
        start = e && !strcmp(e, "never") ? 0 : menu_env_on("RX_VK_DESC_REUSE", "descriptor_reuse", true, 4) ? 2 : 1;
        if (start == 2)
            logf("vk: descriptor slotgen ready: draws keep their descriptors through the registrations of slots they do not "
                 "sample (menu: Descriptor reuse)");
        if (start == 0) logf("vk: RX_VK_DESC_REUSE=never: every draw builds its own descriptors");
    }
    const int row = env ? -1 : desc_reuse_row.load(std::memory_order_relaxed);
    const int level = row < 0 ? start : row ? 2 : 1;
    static std::atomic<int> last{-1};
    if (last.load(std::memory_order_relaxed) != level && last.exchange(level, std::memory_order_relaxed) >= 0)
        logf("vk: Descriptor reuse %s (menu)", level == 2 ? "on: draws keep their descriptors through other slots' registrations"
                                                          : "off: kept only while no registration at all was made");
    return level;
}
bool desc_slotgen_on() { return desc_reuse_level() == 2; }
/// (longshot) the Sampler cache row / RX_VK_SAMPLER_CACHE=1: what a sampler id holds is kept next to its version on the replay
/// thread, so resolving an id that was not registered anew takes no lock (the registrations' mutex contends with the texture streaming)
/// The row applies in play (menu_debug_rows): what is kept is checked by the slot's version, so entries from before it was
/// turned off and on again are still good while the slot was not registered anew. RX_VK_SAMPLER_CACHE holds it for the run
bool sampler_cache_on() {
    static int start = -1;
    static bool env = false;
    if (start < 0) {
        env = getenv("RX_VK_SAMPLER_CACHE") != nullptr;
        start = menu_env_on("RX_VK_SAMPLER_CACHE", "sampler_cache");
        if (start) logf("vk: sampler cache ready: sampler ids answer their parameters without the registrations' lock (menu: Sampler cache)");
    }
    const int row = env ? -1 : sampler_cache_row.load(std::memory_order_relaxed);
    return row < 0 ? start != 0 : row != 0;
}
// (Descriptor reuse) What the descriptors being built read of the registrations: the version of every slot whose handle they
// resolved. The next draw of the same bindings keeps them while none of those versions moved. A handle read as 0 is noted: of a
// slot that is not registered, only a registration (the global generation) can tell us that it is one now.
TLS_OBJECT(desc_fp, std::vector<uint64_t>)   // ((version << 20 | slot), a handle read)
thread_local bool desc_fp_dummy = false;      // (some handle read 0)
thread_local bool desc_fp_on = false;         // (the build being made records its handles: Descriptor reuse on when it began)
thread_local uint64_t desc_samp_seen = 0;     // (the samplers' generation when the build began)
thread_local uint64_t desc_destroy_seen = 0;  // (the eviction generation: destroy_later retires a view without touching any slot or sampler generation)
void desc_fp_note(uint32_t handle) {
    if (!desc_fp_on) return;
    const uint32_t slot = handle & 0xFFFFF;
    desc_fp().push_back((uint64_t)texture_slot_version((int)slot) << 20 | slot);
    desc_fp_dummy |= handle == 0;
}

/// (a descriptor that took over 2 ms to resolve: logged, 40 of them)
void slow_descriptor(std::chrono::steady_clock::time_point t0, const char* what, uint64_t addr, uint64_t size) {
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    static int logged;
    if (ms >= 2.0 && logged++ < 40)
        logf("vk: slow descriptor %.1f ms: %s %#llx size %#llx", ms, what, (unsigned long long)addr, (unsigned long long)size);
}

// ---- RX_VK_WATCH_PROG: a program's bindings, the last 40 kept and logged when the device is lost ----
bool watched(uint64_t key) {   // (RX_VK_WATCH_PROG=<key>[,<key>...])
    static const std::vector<uint64_t> keys = [] {
        std::vector<uint64_t> v;
        for (const char* q = getenv("RX_VK_WATCH_PROG"); q && *q;) {
            v.push_back(strtoull(q, nullptr, 16));
            while (*q && *q != ',') q++;
            if (*q) q++;
        }
        return v;
    }();
    return std::find(keys.begin(), keys.end(), key) != keys.end();
}
uint64_t watch_prog() {
    static const uint64_t w = getenv("RX_VK_WATCH_PROG") ? strtoull(getenv("RX_VK_WATCH_PROG"), nullptr, 16) : 0;
    return w;
}
std::mutex watch_mu;
std::string watch_ring[40];
int watch_at = 0;
void watch_note(const char* fmt, ...) {
    char line[400];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    std::lock_guard lk(watch_mu);
    watch_ring[watch_at++ % 40] = line;
}

/// (RX_VK_DUMP_SSBO=<prog>[,...]: in a dump, those programs' storage buffers, in guest memory and as the GPU has them)
bool dump_ssbo_wanted(uint64_t key) {
    static const std::vector<uint64_t> want = [] {
        std::vector<uint64_t> v;
        for (const char* q = getenv("RX_VK_DUMP_SSBO"); q && *q;) {
            char* end;
            const uint64_t k = strtoull(q, &end, 16);
            if (end == q) break;
            v.push_back(k);
            q = *end ? end + 1 : end;
        }
        return v;
    }();
    return std::find(want.begin(), want.end(), key) != want.end();
}
/// (and the GPU's copies of them, before or after the dispatch)
void dump_ssbos(VkCommandBuffer cmd, const Program& p, const char* when) {
    if (!dump_on() || !dump_ssbo_wanted(p.key)) return;
    uint32_t sb = 0;
    for (const VkWriteDescriptorSet& w : dw().writes) {
        if (w.descriptorType != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || !w.pBufferInfo) continue;
        for (uint32_t i = 0; i < w.descriptorCount; i++, sb++) {
            const VkDescriptorBufferInfo& b = w.pBufferInfo[i];
            if (!b.buffer || b.range == VK_WHOLE_SIZE) continue;
            char what[128];
            snprintf(what, sizeof what, "%03d prog %016llx sb%u %s", dump_seq(), (unsigned long long)p.key, sb, when);
            dump_buffer(cmd, b.buffer, b.offset, b.range, what);
        }
    }
}

// (HeyListen 33873659, from hookshot 53eb0441, pixl27, RX_VK_METER_ZERO) where an exposure program's sums were bound, for its
// dispatch's reset
struct MeterOut { VkBuffer buffer = VK_NULL_HANDLE; VkDeviceSize offset = 0, size = 0; };
thread_local MeterOut meter_out;

// ---- (2026-12-02, RX_VK_FLASH_DIAG) 4-frame period-2 (A <-> B <-> A <-> B) diagnostic dumper ----
// Zero cost when unset (one relaxed atomic load). When RX_VK_FLASH_DIAG=1 (every 300 presents) or =N (N >= 30),
// captures 4 consecutive gameplay frames and prints EVERY pass, texture, handle table, storage buffer, and uniform
// buffer that alternates strictly in period 2 (f0 == f2 && f1 == f3 && f0 != f1), isolating 15 Hz lighting flashes.
namespace flash_diag {
enum Kind : uint8_t { K_TEX = 0, K_TABLE = 1, K_SB = 2, K_UB = 3 };
struct BindKey {
    uint64_t prog;
    uint32_t meta;   // (kind << 28) | ((stage & 0xF) << 24) | (slot & 0xFFFFFF)
    bool operator==(const BindKey& o) const { return prog == o.prog && meta == o.meta; }
};
struct BindKeyHash {
    size_t operator()(const BindKey& k) const {
        uint64_t x = k.prog ^ ((uint64_t)k.meta * 0x9E3779B97F4A7C15ull);
        x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33;
        return (size_t)x;
    }
};
struct BindVal {
    uint32_t count = 0;
    uint64_t sig_fold = 0;      // order-independent XOR-mix of per-draw state signatures
    uint64_t data_fold = 0;     // order-independent XOR-mix of data/content hashes (UB/SB/table handles)
    uint64_t addr_sample = 0;
    uint64_t size_sample = 0;
    uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
    // TEX/TABLE/SB status aggregates
    uint32_t null_n = 0, ddummy_n = 0, ptrsup_n = 0, unb_n = 0, dnul_n = 0;
    uint32_t live_sum = 0, nonnull_sum = 0, arr_count = 0;
    uint32_t tex_id = 0, tex_w = 0, tex_h = 0, tex_fmt = 0, handle = 0;
    uint32_t last_wr_age = 0;
    uint8_t flags = 0;          // bit0: gpu_written, bit1: only_cleared, bit2: is_written
};
struct PassRec {
    uint64_t key = 0;           // (first_prog ^ (w<<16) ^ h ^ (fmt<<32))
    uint64_t first_prog = 0;
    uint64_t c0_gpu = 0, d_gpu = 0;
    uint32_t w = 0, h = 0, fmt = 0, c0_id = 0, c0_layers = 0, c0_age = 0;
    uint32_t count = 0, draws = 0, clears = 0;
};
struct FrameData {
    std::unordered_map<BindKey, BindVal, BindKeyHash> binds;
    std::unordered_map<uint64_t, PassRec> passes;
    int64_t draws = 0, cube_skips = 0, ddummy = 0, dummy_tex = 0, ptrsup = 0, tbl_dnul = 0, sb_unb = 0;
    uint64_t frame_no = 0;
    void clear() {
        binds.clear(); passes.clear();
        draws = cube_skips = ddummy = dummy_tex = ptrsup = tbl_dnul = sb_unb = 0;
        frame_no = 0;
    }
};
std::atomic<int> g_slot{-1};
std::mutex g_mu;
FrameData g_f[4];
int64_t g_start_present = 0;
int64_t g_base_draws = 0, g_base_cubes = 0, g_base_ddummy = 0, g_base_dtex = 0;

inline bool active() { return g_slot.load(std::memory_order_relaxed) >= 0; }
inline uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
inline uint64_t fnv_bytes(const void* p, size_t n) {
    uint64_t h = 14695981039346656037ull;
    const uint8_t* b = (const uint8_t*)p;
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}
inline uint32_t make_meta(Kind kind, int stage, uint32_t slot) {
    return ((uint32_t)kind << 28) | (((uint32_t)stage & 0xFu) << 24) | (slot & 0xFFFFFFu);
}

void note_pass(uint64_t first_prog, uint32_t w, uint32_t h, uint32_t fmt, const Texture* c0, const Texture* dt,
               int draws, int clears) {
    const int s = g_slot.load(std::memory_order_relaxed);
    if (s < 0 || s >= 4) return;
    const uint64_t fno = texture_frame_no();
    const uint64_t pk = mix64(first_prog) ^ mix64(((uint64_t)w << 32) | h) ^ mix64((uint64_t)fmt | ((uint64_t)(c0 ? c0->layers : 0) << 32));
    std::lock_guard lk(g_mu);
    if (g_slot.load(std::memory_order_relaxed) != s) return;
    if (g_f[s].passes.size() > 512 && !g_f[s].passes.count(pk)) return;
    PassRec& r = g_f[s].passes[pk];
    r.key = pk, r.first_prog = first_prog, r.w = w, r.h = h, r.fmt = fmt;
    r.count++, r.draws += (uint32_t)std::max(0, draws), r.clears += (uint32_t)std::max(0, clears);
    if (c0) {
        r.c0_gpu = c0->gpu, r.c0_id = c0->id, r.c0_layers = c0->layers;
        r.c0_age = c0->last_written ? (uint32_t)std::min<uint64_t>(9999, fno >= c0->last_written ? fno - c0->last_written : 0) : 9999;
    }
    if (dt) r.d_gpu = dt->gpu;
}

void note_ub(uint64_t prog, int stage, uint32_t ub_idx, uint64_t addr, uint64_t size) {
    const int s = g_slot.load(std::memory_order_relaxed);
    if (s < 0 || s >= 4 || !addr || !size) return;
    uint32_t buf[64]{};
    const size_t n = (size_t)std::min<uint64_t>(size, sizeof buf);
    const bool ok = ub_read(addr, buf, n);
    const uint64_t h = ok ? fnv_bytes(buf, n) : 0xDEAD0001ull;
    const BindKey bk{prog, make_meta(K_UB, stage, ub_idx)};
    std::lock_guard lk(g_mu);
    if (g_slot.load(std::memory_order_relaxed) != s) return;
    if (g_f[s].binds.size() > 8192 && !g_f[s].binds.count(bk)) return;
    BindVal& v = g_f[s].binds[bk];
    if (!v.count) { v.addr_sample = addr, v.size_sample = size, v.w0 = buf[0], v.w1 = buf[1], v.w2 = buf[2], v.w3 = buf[3]; }
    v.count++;
    v.sig_fold ^= mix64(size ^ (ok ? 1ull : 0ull));
    v.data_fold ^= mix64(h);
}

void note_sb(uint64_t prog, int stage, uint32_t sb_idx, uint64_t addr, uint64_t size, bool bound, bool written) {
    const int s = g_slot.load(std::memory_order_relaxed);
    if (s < 0 || s >= 4) return;
    uint32_t buf[16]{};
    uint64_t h = 0;
    if (addr && bound) {
        const size_t n = (size_t)std::min<uint64_t>(size ? size : 64ull, sizeof buf);
        if (ub_read(addr, buf, n)) h = fnv_bytes(buf, n);
    }
    const BindKey bk{prog, make_meta(K_SB, stage, sb_idx)};
    std::lock_guard lk(g_mu);
    if (g_slot.load(std::memory_order_relaxed) != s) return;
    if (!bound && addr) g_f[s].sb_unb++;
    if (g_f[s].binds.size() > 8192 && !g_f[s].binds.count(bk)) return;
    BindVal& v = g_f[s].binds[bk];
    if (!v.count) { v.addr_sample = addr, v.size_sample = size, v.w0 = buf[0], v.w1 = buf[1], v.w2 = buf[2], v.w3 = buf[3]; }
    v.count++;
    if (!bound && addr) v.unb_n++;
    if (written) v.flags |= 4;
    v.sig_fold ^= mix64((bound ? 1ull : 0ull) | (size << 2));
    v.data_fold ^= mix64(h);
}

void note_tex(uint64_t prog, int stage, uint32_t slot, uint32_t handle, const Texture* tex, bool is_null,
              bool is_depth_dummy, bool ptr_suppressed) {
    const int s = g_slot.load(std::memory_order_relaxed);
    if (s < 0 || s >= 4) return;
    const uint64_t fno = texture_frame_no();
    const uint32_t age = (tex && tex->gpu_written)
        ? (tex->last_written ? (uint32_t)std::min<uint64_t>(9999, fno >= tex->last_written ? fno - tex->last_written : 0) : 9999)
        : 0;
    const BindKey bk{prog, make_meta(K_TEX, stage, slot)};
    std::lock_guard lk(g_mu);
    if (g_slot.load(std::memory_order_relaxed) != s) return;
    if (ptr_suppressed) g_f[s].ptrsup++;
    if (g_f[s].binds.size() > 8192 && !g_f[s].binds.count(bk)) return;
    BindVal& v = g_f[s].binds[bk];
    if (!v.count) {
        v.handle = handle;
        if (tex) {
            v.addr_sample = tex->gpu, v.tex_id = tex->id, v.tex_w = tex->width, v.tex_h = tex->height;
            v.tex_fmt = (uint32_t)tex->format, v.last_wr_age = age;
            v.flags = (uint8_t)((tex->gpu_written ? 1 : 0) | (tex->only_cleared ? 2 : 0));
        }
    }
    v.count++;
    if (is_null) v.null_n++;
    if (is_depth_dummy) v.ddummy_n++;
    if (ptr_suppressed) v.ptrsup_n++;
    const uint64_t state_sig = ((uint64_t)is_null) | ((uint64_t)is_depth_dummy << 1) | ((uint64_t)ptr_suppressed << 2) |
                               ((uint64_t)(tex ? tex->format : 0) << 4) | ((uint64_t)(tex ? tex->width : 0) << 16) |
                               ((uint64_t)(tex ? tex->height : 0) << 32) | ((uint64_t)(age > 1 ? 1 : 0) << 48) |
                               ((uint64_t)(tex && tex->only_cleared ? 1 : 0) << 49);
    v.sig_fold ^= mix64(state_sig);
    v.data_fold ^= mix64((tex ? tex->gpu : 0ull) ^ ((uint64_t)handle << 1));
}

void note_table(uint64_t prog, int stage, uint32_t slot, uint32_t live, uint32_t arr_count, uint32_t non_null,
                uint32_t depth_nulled, uint64_t handles_hash, uint64_t tex_ids_hash) {
    const int s = g_slot.load(std::memory_order_relaxed);
    if (s < 0 || s >= 4) return;
    const BindKey bk{prog, make_meta(K_TABLE, stage, slot)};
    std::lock_guard lk(g_mu);
    if (g_slot.load(std::memory_order_relaxed) != s) return;
    g_f[s].tbl_dnul += depth_nulled;
    if (g_f[s].binds.size() > 8192 && !g_f[s].binds.count(bk)) return;
    BindVal& v = g_f[s].binds[bk];
    v.count++;
    v.live_sum += live, v.nonnull_sum += non_null, v.dnul_n += depth_nulled, v.arr_count = arr_count;
    v.sig_fold ^= mix64(((uint64_t)live << 32) | ((uint64_t)non_null << 16) | depth_nulled);
    v.data_fold ^= mix64(handles_hash ^ mix64(tex_ids_hash));
}

void analyze_and_log() {
    if (g_f[0].draws < 100 || g_f[1].draws < 100 || g_f[2].draws < 100 || g_f[3].draws < 100) return;
    logf("[FLASH_DIAG] presents %lld..%lld: draws=[%lld,%lld,%lld,%lld] passes=[%zu,%zu,%zu,%zu] cube_skips=[%lld,%lld,%lld,%lld] "
         "depth_dummy=[%lld,%lld,%lld,%lld] dummy_tex=[%lld,%lld,%lld,%lld] ptr_sup=[%lld,%lld,%lld,%lld] tbl_dnul=[%lld,%lld,%lld,%lld] sb_unb=[%lld,%lld,%lld,%lld]",
         (long long)g_start_present, (long long)(g_start_present + 3),
         (long long)g_f[0].draws, (long long)g_f[1].draws, (long long)g_f[2].draws, (long long)g_f[3].draws,
         g_f[0].passes.size(), g_f[1].passes.size(), g_f[2].passes.size(), g_f[3].passes.size(),
         (long long)g_f[0].cube_skips, (long long)g_f[1].cube_skips, (long long)g_f[2].cube_skips, (long long)g_f[3].cube_skips,
         (long long)g_f[0].ddummy, (long long)g_f[1].ddummy, (long long)g_f[2].ddummy, (long long)g_f[3].ddummy,
         (long long)g_f[0].dummy_tex, (long long)g_f[1].dummy_tex, (long long)g_f[2].dummy_tex, (long long)g_f[3].dummy_tex,
         (long long)g_f[0].ptrsup, (long long)g_f[1].ptrsup, (long long)g_f[2].ptrsup, (long long)g_f[3].ptrsup,
         (long long)g_f[0].tbl_dnul, (long long)g_f[1].tbl_dnul, (long long)g_f[2].tbl_dnul, (long long)g_f[3].tbl_dnul,
         (long long)g_f[0].sb_unb, (long long)g_f[1].sb_unb, (long long)g_f[2].sb_unb, (long long)g_f[3].sb_unb);

    // 1. Period-2 PASS differences (f0==f2 && f1==f3 && f0!=f1, or present on only even/odd frames)
    int p_logged = 0;
    std::unordered_set<uint64_t> all_pk;
    for (int i = 0; i < 4; i++) for (const auto& [k, _] : g_f[i].passes) all_pk.insert(k);
    for (uint64_t pk : all_pk) {
        const PassRec* r[4];
        for (int i = 0; i < 4; i++) {
            auto it = g_f[i].passes.find(pk);
            r[i] = it != g_f[i].passes.end() ? &it->second : nullptr;
        }
        const auto d_of = [&](int i) { return r[i] ? r[i]->draws : ~0u; };
        const auto c_of = [&](int i) { return r[i] ? r[i]->count : 0u; };
        const auto a_of = [&](int i) { return r[i] ? r[i]->c0_age : 9999u; };
        const bool p2_pres = (r[0] != nullptr) == (r[2] != nullptr) && (r[1] != nullptr) == (r[3] != nullptr) && (r[0] != nullptr) != (r[1] != nullptr);
        const bool p2_draw = (d_of(0) == d_of(2) && d_of(1) == d_of(3) && d_of(0) != d_of(1));
        const bool p2_cnt  = (c_of(0) == c_of(2) && c_of(1) == c_of(3) && c_of(0) != c_of(1));
        const bool p2_age  = r[0] && r[1] && r[2] && r[3] && (a_of(0) == a_of(2) && a_of(1) == a_of(3) && a_of(0) != a_of(1));
        if ((p2_pres || p2_draw || p2_cnt || p2_age) && p_logged++ < 16) {
            const PassRec* rep = r[0] ? r[0] : r[1];
            logf("[FLASH_DIAG] PASS A<->B: prog=%016llx %ux%u fmt=%u lay=%u | cnt=[%u,%u] draws=[%d,%d] age=[%u,%u] c0=[%#llx,%#llx]",
                 (unsigned long long)rep->first_prog, rep->w, rep->h, rep->fmt, rep->c0_layers,
                 c_of(0), c_of(1), r[0] ? (int)r[0]->draws : -1, r[1] ? (int)r[1]->draws : -1,
                 a_of(0), a_of(1), (unsigned long long)(r[0] ? r[0]->c0_gpu : 0), (unsigned long long)(r[1] ? r[1]->c0_gpu : 0));
        }
    }

    // 2. Period-2 CRITICAL TEX / TABLE / SB / UB differences
    int crit_logged = 0, data_logged = 0, pp_logged = 0;
    std::unordered_set<uint64_t> pp_seen;
    for (const auto& [bk, v0] : g_f[0].binds) {
        auto i1 = g_f[1].binds.find(bk), i2 = g_f[2].binds.find(bk), i3 = g_f[3].binds.find(bk);
        if (i1 == g_f[1].binds.end() || i2 == g_f[2].binds.end() || i3 == g_f[3].binds.end()) continue;
        const BindVal &v1 = i1->second, &v2 = i2->second, &v3 = i3->second;
        const Kind kind = (Kind)(bk.meta >> 28);
        const int stage = (int)((bk.meta >> 24) & 0xFu);
        const uint32_t slot = bk.meta & 0xFFFFFFu;
        const bool p2_sig  = (v0.sig_fold == v2.sig_fold && v1.sig_fold == v3.sig_fold && v0.sig_fold != v1.sig_fold);
        const bool p2_data = (v0.data_fold == v2.data_fold && v1.data_fold == v3.data_fold && v0.data_fold != v1.data_fold);
        const bool p2_cnt  = (v0.count == v2.count && v1.count == v3.count && v0.count != v1.count);

        if (kind == K_TEX) {
            if ((p2_sig || p2_cnt) && crit_logged++ < 24) {
                logf("[FLASH_DIAG] CRIT_TEX A<->B: prog=%016llx st=%d slot=%u cnt=[%u,%u] | f0: h=%#x #%u %ux%u fmt=%u null=%u dd=%u ps=%u gw=%u oc=%u age=%u | f1: h=%#x #%u %ux%u fmt=%u null=%u dd=%u ps=%u gw=%u oc=%u age=%u",
                     (unsigned long long)bk.prog, stage, slot, v0.count, v1.count,
                     v0.handle, v0.tex_id, v0.tex_w, v0.tex_h, v0.tex_fmt, v0.null_n, v0.ddummy_n, v0.ptrsup_n, v0.flags & 1, (v0.flags >> 1) & 1, v0.last_wr_age,
                     v1.handle, v1.tex_id, v1.tex_w, v1.tex_h, v1.tex_fmt, v1.null_n, v1.ddummy_n, v1.ptrsup_n, v1.flags & 1, (v1.flags >> 1) & 1, v1.last_wr_age);
            } else if (p2_data && v0.addr_sample != v1.addr_sample && pp_logged < 12) {
                const uint64_t pairk = std::min(v0.addr_sample, v1.addr_sample) ^ mix64(std::max(v0.addr_sample, v1.addr_sample));
                if (pp_seen.insert(pairk).second) {
                    pp_logged++;
                    logf("[FLASH_DIAG] PINGPONG_TEX: prog=%016llx st=%d slot=%u | f0: %#llx #%u %ux%u fmt=%u gw=%u oc=%u age=%u | f1: %#llx #%u %ux%u fmt=%u gw=%u oc=%u age=%u",
                         (unsigned long long)bk.prog, stage, slot,
                         (unsigned long long)v0.addr_sample, v0.tex_id, v0.tex_w, v0.tex_h, v0.tex_fmt, v0.flags & 1, (v0.flags >> 1) & 1, v0.last_wr_age,
                         (unsigned long long)v1.addr_sample, v1.tex_id, v1.tex_w, v1.tex_h, v1.tex_fmt, v1.flags & 1, (v1.flags >> 1) & 1, v1.last_wr_age);
                }
            }
        } else if (kind == K_TABLE) {
            if ((p2_sig || p2_data || p2_cnt) && crit_logged++ < 24) {
                logf("[FLASH_DIAG] TABLE A<->B: prog=%016llx st=%d slot=%u cnt=[%u,%u] arr=%u | f0: live_sum=%u nn_sum=%u dnul=%u dh=%#llx | f1: live_sum=%u nn_sum=%u dnul=%u dh=%#llx",
                     (unsigned long long)bk.prog, stage, slot, v0.count, v1.count, v0.arr_count,
                     v0.live_sum, v0.nonnull_sum, v0.dnul_n, (unsigned long long)v0.data_fold,
                     v1.live_sum, v1.nonnull_sum, v1.dnul_n, (unsigned long long)v1.data_fold);
            }
        } else if (kind == K_SB || kind == K_UB) {
            if ((p2_sig || p2_data) && data_logged++ < 24) {
                logf("[FLASH_DIAG] %s A<->B: prog=%016llx st=%d slot=%u cnt=[%u,%u] unb=[%u,%u] wr=%u | f0: %#llx+%#llx w=%08x %08x %08x %08x | f1: %#llx+%#llx w=%08x %08x %08x %08x",
                     kind == K_SB ? "SB" : "UB", (unsigned long long)bk.prog, stage, slot, v0.count, v1.count, v0.unb_n, v1.unb_n, (v0.flags >> 2) & 1,
                     (unsigned long long)v0.addr_sample, (unsigned long long)v0.size_sample, v0.w0, v0.w1, v0.w2, v0.w3,
                     (unsigned long long)v1.addr_sample, (unsigned long long)v1.size_sample, v1.w0, v1.w1, v1.w2, v1.w3);
            }
        }
    }
    logf("[FLASH_DIAG] summary: p2_pass=%d p2_crit_tex_tbl=%d p2_sb_ub=%d p2_pingpong=%d (scanned %zu keys)",
         p_logged, crit_logged, data_logged, pp_logged, g_f[0].binds.size());
}
} // namespace flash_diag
/// (2026-11-23, Longshot #2258, nightly-749: "no more storms of texture re-uploads") A handle table's array has d.count
/// elements, the game's table as many records as the frame needs (OoT's light table: 3 in Kokiri Forest, about 20 in Castle
/// Town by day, 40 by night). The records behind them are leftovers of earlier frames, whose handles name slots the game has
/// released and given to other textures since (upstream: a 3840x2160 frame target, a 4096x4096 depth; klog_82 here: floats read
/// as handles, 0x3d4ccccd and 0x3c206a46 in the "depth comparison with no texture ... a handle table" lines). No pixel asks for
/// them (the lists a pixel's light index comes from hold only numbers under the count), but every draw fetched every element's
/// texture, and a fetch uploads it from guest memory when a GPU buffer write has marked it. The elements at and behind the
/// table's own count name nothing now. The count is taken only from a table that says it is one: records of one size from byte
/// 16, element k's handle inside record k, word 0 the number of records and word 2 the capacity, which must be the storage
/// buffer's size in whole records past the header, rounded down (the game's 1024-light buffer has 48 bytes over). Anything else:
/// every element, as before. RX_VK_HANDLE_TABLE_COUNT=0: every element.
/// off0, off1: the storage offsets elements 0 and 1 read their handles at; size: the storage buffer's; n, cap: its words 0 and 2
uint32_t handle_table_live(uint32_t count, uint32_t off0, uint32_t off1, uint64_t size, uint32_t n, uint32_t cap) {
    if (off1 <= off0) return count;
    const uint64_t record = off1 - off0;
    if (record < 4 || off0 < 16 || off0 - 16 >= record) return count;   // (the handle is not a word of record 0)
    if (!cap || size < 16 || (size - 16) / record != cap || n > cap) return count;   // (not that header, or not that buffer)
    return std::min(count, n);
}
/// The elements of handle program `program` (a table of `count`) that are the game's: handle_table_live, from the program's own
/// layout (run with each storage read giving back its offset, so no memory is read for it) and the table's header. key: the
/// program's, for the log
uint32_t handle_table_live_count(const NvnState& s, const Stage& st, uint32_t program, uint32_t count, uint64_t key) {
    static const bool on = [] {
        const char* e = getenv("RX_VK_HANDLE_TABLE_COUNT");
        return !e || atoi(e) != 0;
    }();
    if (count < 2 || !on || program >= st.info.handle_programs.size()) return count;
    const auto& code = st.info.handle_programs[program];
    struct Word { uint32_t index, offset, value; };
    std::array<Word, 16> words;
    size_t num_words = 0;
    const auto read_cbuf = [&](uint32_t index, uint32_t offset) -> uint32_t {
        for (size_t w = 0; w < num_words; w++)
            if (words[w].index == index && words[w].offset == offset) return words[w].value;
        const uint32_t value = stage_cbuf_word(s, st, index, offset);
        if (num_words < words.size()) words[num_words++] = {index, offset, value};
        return value;
    };
    // (the layout: one storage read in each run (the program has no branches: a nested read shows as two); elements 0 and 1 give
    // the record's size, element 2 and the last must lie on the same line, so a masked or clamped index ((k & 7) * 96 + 16,
    // min(k, 39) * 96 + 16), which would name live records from elements behind the count, is bound whole)
    uint32_t table = ~0U, reads = 0;
    const auto read_offset = [&](uint32_t binding, uint32_t offset) -> uint32_t {
        table = binding, ++reads;
        return offset;
    };
    const auto offset_of = [&](uint32_t k) -> std::optional<uint32_t> {
        reads = 0;
        const auto off = Shader::EvaluateHandleProgram(code, read_cbuf, read_offset, k);
        if (reads != 1 || !off) return std::nullopt;
        return *off;
    };
    const auto first = offset_of(0), second = offset_of(1);
    if (!first || !second || *second <= *first) return count;
    const uint32_t off0 = *first, off1 = *second;
    for (const uint32_t k : {2U, count - 1}) {
        if (k < 2 || k >= count) continue;
        const auto off = offset_of(k);
        if (!off || *off != off0 + k * (off1 - off0)) return count;
    }
    if (table >= st.info.storage_buffers_descriptors.size()) return count;
    const auto& sd = st.info.storage_buffers_descriptors[table];
    const uint64_t base = read_cbuf(sd.cbuf_index, sd.cbuf_offset) | (uint64_t)read_cbuf(sd.cbuf_index, sd.cbuf_offset + 4) << 32;
    if (!base || (base & 15)) return count;   // (the offsets are from the address rounded down to storage_binding_align)
    // (2026-12-02, HANDLE_ALIGN) Handle-program offsets include (base & (salign - 1)): subtract that remainder so
    // off0/off1 are relative to `base` itself (e.g. 0x53b77a040 on PS5 where salign=256 and remainder=0x40).
    const uint32_t align_rem = handle_align_fix_on() ? (uint32_t)(base & (storage_binding_align() - 1)) : 0u;
    if (off0 < align_rem) return count;
    const uint32_t rel0 = off0 - align_rem, rel1 = off1 - align_rem;
    if (rel0 < 16 || rel0 - 16 >= rel1 - rel0) return count;   // (the layout first: for a table of another shape nothing is read)
    const uint64_t size = read_cbuf(sd.cbuf_index, sd.cbuf_offset + 8);
    // (words 0 to 2 in one read, and only from a read that succeeded: a failed one gives zeros, which would pass for an empty
    // table and leave every element unbound)
    uint32_t header[3]{};
    if (!ub_read(base, header, sizeof header)) return count;
    const uint32_t live = handle_table_live(count, rel0, rel1, size, header[0], header[2]);
    if (live >= count) return count;
    {   // (once a program, 64 at most: which programs the count cuts, for the log)
        static thread_local uint64_t last_told = ~0ULL;
        if (key != last_told) {
            last_told = key;
            static std::mutex told_mu;
            static std::vector<uint64_t> told;
            std::lock_guard lk(told_mu);
            if (told.size() < 64 && std::find(told.begin(), told.end(), key) == told.end()) {
                told.push_back(key);
                logf("vk: handle table: program %016llx: %u of its %u elements are the game's (its table's count; capacity %u): the "
                     "others name nothing (RX_VK_HANDLE_TABLE_COUNT=0: every element)", (unsigned long long)key, live, count, header[2]);
            }
        }
    }
    return live;
}
// ---- (2026-12-06, TM1) The texture memo: a draw's sampled texture, its view and its sampler, from a small per-thread table ----
// (after Longshot #2920's tex_desc_memo, written for this tree) A heavy frame binds ~12,000 sampled textures (206.log: 2,100-2,600
// draws, ~5 a draw), nearly all the same as the frame before, and each bind resolved them again: the slot's version (a 4 MB table,
// one word a slot: a memory miss on the console), handle_hits (a hash map of every handle seen), the sampler table (4 x 4096) and
// the texture's own fields. This table answers a handle seen before from one 64-byte line. What it keeps is what those give and
// nothing more; every other step of a texture's bind (descriptor reuse's notes, the textures the draw samples, DS1's depth samples,
// the character and deferred upload rules at a texture's creation) still runs as before.
// An entry is used only while:
//  - no texture slot was registered or released since it was checked (registrations_generation, bumped with every slot version;
//    when it moved, the slot's own version is compared once, as texture_view_of compares it every time);
//  - no texture was destroyed since, or the destroy ring vouches for this one (texture_kept_since: texture_view_of's own rule);
//  - the samplers are as they were (sampler_registrations_generation, and the present while sampler_book watches: sampler_for's).
// The texture's age and contents are seen to once a submission, as texture_view_of's hit does (texture_touch_quick, else
// texture_touch). A handle that resolves to nothing (the dummy, a depth dummy) is never kept: those take the full path.
// Off while a diagnostic that logs per texture is on (dump, RX_VK_WATCH_PROG, RX_VK_TRACE_TEX, RX_VK_LOG_IMG, flash_diag), and for
// handle tables. RX_VK_TEX_DESC_MEMO=0: off; =check (or 2): every hit resolved the full way too and compared, the full way's
// result used, the differences counted and the first 24 logged; unset or 1: on.
int tex_memo_mode() {
    static const int m = [] {
        const char* e = getenv("RX_VK_TEX_DESC_MEMO");
        if (!e || !*e) return 1;
        if (env_value_off(e)) return 0;
        if (!strcmp(e, "check") || !strcmp(e, "2")) return 2;
        return 1;
    }();
    return m;
}
struct TexMemoEntry {
    VkImageView view;
    VkSampler sampler;
    Texture* tex;
    uint64_t destroy_gen;
    uint32_t reg_checked;  // (registrations_generation and sampler_registrations_generation, their low 32 bits: 4 billion
    uint32_t samp_gen;     // registrations apart before two could be taken for one)
    uint32_t samp_frame;   // (sampler_for's present while sampler_book watches, else 0)
    uint32_t handle;
    uint32_t slot_ver;
    uint32_t tex_epoch;
    uint8_t key;           // (0x80 | view type | 8 depth comparison: 0 = empty)
    uint8_t depth_tex;     // (is_depth_texture: fixed for the texture's life)
    uint8_t victim;        // (the set's next way to fill: kept in way 0)
    uint8_t pad;
};
static_assert(sizeof(TexMemoEntry) == 64);
constexpr uint32_t kTexMemoSets = 512, kTexMemoWays = 4;   // (2,048 textures, 128 KB a thread: in the core's 512 KB L2)
struct TexMemo {
    TexMemoEntry e[kTexMemoSets][kTexMemoWays]{};
    int64_t hits = 0, misses = 0, stores = 0, touched = 0, kept = 0;
};
TLS_OBJECT(tex_memo, TexMemo)
std::atomic<int64_t> tm_check_n{0}, tm_check_diff{0};
inline uint8_t tex_memo_key(VkImageViewType vt, bool is_depth) { return (uint8_t)(0x80u | ((unsigned)vt & 7u) | (is_depth ? 8u : 0u)); }
inline uint32_t tex_memo_set(uint32_t handle) { return ((handle * 0x9E3779B1u) >> 23) & (kTexMemoSets - 1); }
/// What sampler_for checks its own table by: the samplers' generation, and the present while sampler_book watches
inline uint32_t tex_memo_samp_frame() {
    return sampler_book.watching.load(std::memory_order_relaxed) ? (uint32_t)texture_frame_no() : 0u;
}
/// The entry of (handle, key) if it may be used now: else null (the caller takes the full path and stores what it gives)
TexMemoEntry* tex_memo_hit(TexMemo& m, uint32_t handle, uint8_t key, uint64_t reg_gen, uint64_t dgen, uint32_t epoch,
                           uint64_t samp_gen, uint32_t samp_frame) {
    TexMemoEntry* set = m.e[tex_memo_set(handle)];
    for (uint32_t w = 0; w < kTexMemoWays; w++) {
        TexMemoEntry& e = set[w];
        if (e.handle != handle || e.key != key) continue;
        if (e.samp_gen != (uint32_t)samp_gen || e.samp_frame != samp_frame) return nullptr;
        if (e.reg_checked != (uint32_t)reg_gen) {
            if (texture_slot_version((int)(handle & 0xFFFFF)) != e.slot_ver) return nullptr;
            e.reg_checked = (uint32_t)reg_gen;
        }
        if (e.destroy_gen != dgen) {
            if (!texture_kept_since(e.tex, e.destroy_gen, dgen)) return nullptr;
            e.destroy_gen = dgen, m.kept++;
        }
        if (e.tex_epoch != epoch) {   // (once a submission: its age and contents, as texture_view_of's hit)
            if (!texture_touch_quick(e.tex, true)) {
                ParLock lk;
                texture_touch(e.tex, true);
            }
            e.tex_epoch = epoch, m.touched++;
        }
        return &e;
    }
    return nullptr;
}
void tex_memo_store(TexMemo& m, uint32_t handle, uint8_t key, VkImageView view, VkSampler samp, Texture* tex, uint32_t slot_ver,
                    uint64_t reg_gen, uint64_t dgen, uint32_t epoch, uint64_t samp_gen, uint32_t samp_frame) {
    TexMemoEntry* set = m.e[tex_memo_set(handle)];
    TexMemoEntry* e = nullptr;
    for (uint32_t w = 0; w < kTexMemoWays && !e; w++)
        if (set[w].handle == handle && set[w].key == key) e = &set[w];
    if (!e) {
        const uint8_t v = set[0].victim;
        e = &set[v & (kTexMemoWays - 1)];
        set[0].victim = (uint8_t)((v + 1) & (kTexMemoWays - 1));
    }
    e->view = view, e->sampler = samp, e->tex = tex;
    e->destroy_gen = dgen, e->reg_checked = (uint32_t)reg_gen, e->samp_gen = (uint32_t)samp_gen, e->samp_frame = samp_frame;
    e->handle = handle, e->slot_ver = slot_ver, e->tex_epoch = epoch, e->key = key;
    e->depth_tex = is_depth_texture(tex) ? 1 : 0;   // (the set's fill counter is way 0's victim field: not written here)
    m.stores++;
}
void tex_memo_log(TexMemo& m) {
    const int64_t n = m.hits + m.misses;
    if (n < (1ll << 22)) return;
    logf("vk: texture memo (TM1, RX_VK_TEX_DESC_MEMO mode %d): %.1f%% of %lld binds from the table; %lld stored, %lld touched for a "
         "new submission, %lld kept through a destroy; check: %lld compared, %lld differed",
         tex_memo_mode(), 100.0 * (double)m.hits / (double)n, (long long)n, (long long)m.stores, (long long)m.touched,
         (long long)m.kept, (long long)tm_check_n.load(), (long long)tm_check_diff.load());
    m.hits = m.misses = m.stores = m.touched = m.kept = 0;
}
void build_descriptors(const NvnState& s, const Program& p) {
    if (p.key == 0x435a0138b9013040ull || p.key == 0x592079442d7129daull) meter_out = {};
    // (longshot) the thread's writer asked for once: each dw() is a thread-local lookup, a call in a shared library, and a
    // build made dozens of them
    const UbReadsScope ub_reads;   // (the uniform copies' reads made together when the build is over: ub_read_batch_mode)
    DescWriter& out = dw();
    out.reset();
    out.prog = &p;
    desc_fp().clear(), desc_fp_dummy = false;   // (Descriptor reuse: the samplers' generation is read before the first handle,
    if (draw_overhead_lean_mode != 0 && desc_fp().capacity() < 32) desc_fp().reserve(32);
    desc_fp_on = desc_slotgen_on();             // (the row read once for the whole build: it changes in play)
    desc_samp_seen = sampler_registrations_generation();   // (so one registered during the build still forces the next rebuild)
    desc_destroy_seen = texture_destroy_generation();      // (an eviction retires views behind the slots' backs: it bumps only this)
    desc_texs().clear(), desc_texs_fragile = false;        // (2026-11-21: what the ring is asked about at the next reuse)
    draw_sampled().clear();
    dump_written().clear();
    dump_inputs().clear();
    // (longshot) how many of each the program has: its own, the same at every build. Counted once and kept with the program
    // (desc_counts): every build walked six lists a stage only for these three numbers. RX_VK_DESC_COUNTS=0: counted each time
    size_t nbuf = 0, nimg = 0, nview = 0;
    static const bool keep_counts = !getenv("RX_VK_DESC_COUNTS") || strcmp(getenv("RX_VK_DESC_COUNTS"), "0") != 0;
    const uint64_t kept = keep_counts ? p.desc_counts.load(std::memory_order_relaxed) : ~0ull;
    if (kept != ~0ull) {
        desc_counts_unpack(kept, &nbuf, &nimg, &nview);
    } else {
        for (const Stage& st : p.stages) {
            for (const auto& d : st.info.constant_buffer_descriptors) nbuf += d.count;
            for (const auto& d : st.info.storage_buffers_descriptors) nbuf += d.count;
            for (const auto& d : st.info.texture_buffer_descriptors) nview += d.count;
            for (const auto& d : st.info.image_buffer_descriptors) nview += d.count;
            for (const auto& d : st.info.texture_descriptors) nimg += d.count;
            for (const auto& d : st.info.image_descriptors) nimg += d.count;
        }
        // (kept only once the program is whole: its stages are filled in by a worker before `ready`)
        if (keep_counts && p.ready.load(std::memory_order_acquire)) {
            const uint64_t packed = desc_counts_pack(nbuf, nimg, nview);
            if (packed != ~0ull) p.desc_counts.store(packed, std::memory_order_relaxed);
        }
    }
    out.bufs.reserve(nbuf), out.imgs.reserve(nimg), out.views.reserve(nview);   // (stable pointers below)
    FINE_N(FC_DESCS, (int64_t)(nbuf + nimg + nview));
    uint32_t binding = 0;
    auto write = [&](VkDescriptorType type, uint32_t count) {
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstBinding = binding++;
        w.descriptorCount = count;
        w.descriptorType = type;
        return w;
    };
    const uint64_t salign = storage_binding_align();   // (the translator's: vk_internal.h)
    for (const Stage& st : p.stages) {
        const Shader::Info& info = st.info;
        const int ns = st.nvn_stage;
        for (const auto& d : info.constant_buffer_descriptors) {
            VkWriteDescriptorSet w = write(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, d.count);
            const size_t first = out.bufs.size();
            for (uint32_t k = 0; k < d.count; k++) {
                const auto t0 = slow_desc_timing() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                out.bufs.push_back(uniform_range(s, st, d.index + k));
                if (slow_desc_timing()) slow_descriptor(t0, "uniform buffer", d.index + k, out.bufs.back().range);
                if (flash_diag::active()) {
                    const uint32_t u = d.index + k;
                    if (u >= 3 && u < 8) {
                        const nvn_p_bind_buf& ub = s.ubo[std::clamp(ns, 0, kNvnStages - 1)][u - 3];
                        flash_diag::note_ub(p.key, ns, u, ub.addr, ub.size);
                    }
                }
            }
            w.pBufferInfo = &out.bufs[first];
            out.writes.push_back(w);
        }
        for (const auto& d : info.storage_buffers_descriptors) {
            FINE_SCOPE(FT_STORAGE);
            FINE_N(FC_SSBO_DESCS, d.count);
            VkWriteDescriptorSet w = write(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, d.count);
            const size_t first = out.bufs.size();
            for (uint32_t k = 0; k < d.count; k++) {
                const uint32_t off = d.cbuf_offset + k * 16;
                if (d.count == 1 && d.cbuf_index == 0 && d.cbuf_offset == 0xff0) {   // (EvilOOT, RX_VK_MISS_LOG)
                    out.bufs.push_back(miss_binding(p.key));
                    continue;
                }
                // (AyyBeeDee20738, PR 138; EvilOOT the same before it, for OoT's culling tables in c4) through the stage's banks as
                // its program reads them (c1 from the program, c3+ from the bound uniform buffer with the stream's inline updates):
                // a storage buffer named there read 0 from the driver banks and was bound to nothing
                const uint64_t addr = stage_cbuf_word(s, st, d.cbuf_index, off) |
                                      (uint64_t)stage_cbuf_word(s, st, d.cbuf_index, off + 4) << 32;
                uint64_t size = stage_cbuf_word(s, st, d.cbuf_index, off + 8);
                // (EvilOOT) a table entry that is a bare pointer (its size word 0, as OoT's culling setup keeps them): bound up to
                // 1 MB of its pool, as the mesh pointer table's regions are; the shader takes the binding's length as its end.
                // Not marked written: the 1 MB is a guess past the real buffer, and its copy back to guest memory overwrote
                // the CPU's own data beside it (a pool header's pointer, the game crashed). What the GPU writes there (the
                // culling passes' group counts) is read by later GPU work, which binds the same mirror.
                bool bare = false;
                // (Fritchii 8193f926f, jpkto, Lichii #351) A read-only one is the base of an object pool the shader reads
                // anywhere in: bound to the pool's end, as far as a storage buffer reaches (at most 1 GB). OoT's froxel fog
                // finds its light probes this way, up to ~130 MB past the pointer: the probes past the binding read 0 and the
                // fog took an overbright constant from them (the white haze, zones overexposed or too dark). Written ones keep
                // 1 MB. RX_VK_BARE_READ_MB=<MB> caps it (1: as before)
                static const uint64_t bare_read = [] {
                    const uint64_t reach = std::min<uint64_t>(dev.props.limits.maxStorageBufferRange, 1ull << 30);
                    const uint64_t cap = getenv("RX_VK_BARE_READ_MB") ? (uint64_t)atoll(getenv("RX_VK_BARE_READ_MB")) << 20 : reach;
                    return std::max<uint64_t>(1ull << 20, std::min(cap, reach - std::min<uint64_t>(reach, 64ull << 10)));
                }();
                if (d.count > 1 && !size && addr && !(addr & 3) && host->gpu_guest(addr))
                    if (const uint64_t end = gpu_pool_end(addr); end > addr)
                        size = std::min<uint64_t>(end - addr, d.is_written ? (1ull << 20) : bare_read) & ~3ull, bare = true;
                // (EvilOOT) the pointer table's regions (c0+0x880, vk_bank.cpp pointer_table) are guesses too: GPU-only, as above
                if (d.cbuf_index == 0 && d.cbuf_offset == 0x880 && d.count == 3) bare = true;
                // (Fritchii's storage buffer pass, Info::native_global_bounds) a program whose accesses pick among candidate
                // pointers at run time: those are bare 8-byte arguments, the word after one another argument (a stride, a
                // handle), not an NVN size. Unless that word looks like this pointer's size (its high half 0, inside the
                // pool), bound to the pool's end, 8 MB at most (Fritchii's limit), 1 MB and GPU-only if written, as the
                // bare table entries above; the shaders take the binding's length as the end
                if (info.native_global_bounds && d.count == 1 && d.cbuf_index != 0 && addr && !(addr & 3) &&
                    host->gpu_guest(addr)) {
                    const uint64_t end = gpu_pool_end(addr);
                    const bool sized = size && !stage_cbuf_word(s, st, d.cbuf_index, off + 12) && end > addr && size <= end - addr;
                    if (!sized && end > addr)
                        size = std::min<uint64_t>(end - addr, d.is_written ? (1ull << 20) : (8ull << 20)) & ~3ull, bare = true;
                }
                if (d.is_written) memory_writer_key(p.key);   // (RX_VK_LOG_RB_WRITERS: the program a written page is from)
                const uint64_t base = addr & ~(salign - 1);
                uint64_t n = std::max<uint64_t>(((size + (addr - base)) + 3) & ~3ull, 16);
                {   // (longshot, RX_VK_SSBO_STRETCH=1: a read-only buffer bound to its pool's end, up to 64 MB. Lichii bf3f395c9: the grass's
                    // task and mesh programs read records 12-18 MB past a base whose size word said less, read 0 and culled every blade)
                    static const bool stretch = env_on("RX_VK_SSBO_STRETCH");
                    if (stretch && !d.is_written && addr && d.count == 1)
                        if (const uint64_t end = gpu_pool_end(base); end > base + n)
                            n = std::max<uint64_t>(n, std::min<uint64_t>(end - base, 64ull << 20) & ~uint64_t{3});
                }
                // (EvilOOT) RX_VK_SSBO_WIDE=<MB>, experiment: single storage buffers bound from their base to the end of their
                // pool (that many MB at most), so that a pointer loaded through the buffer and used with the buffer's binding
                // (the pointer pass's split accesses) reads its target instead of 0 past the descriptor's size. Only the
                // descriptor's own range is marked written (copied back to guest memory): the rest stays the GPU's.
                uint64_t wide_n = 0;
                {
                    static const uint64_t wide = getenv("RX_VK_SSBO_WIDE") ? (uint64_t)atoll(getenv("RX_VK_SSBO_WIDE")) << 20 : 0;
                    if (wide && d.count == 1 && addr)
                        if (const uint64_t end = gpu_pool_end(base); end > base + n) wide_n = std::min(end - base, wide) & ~3ull;
                }
                const auto t0 = slow_desc_timing() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                // (longshot) a storage buffer table's entries (count > 1, Info::global_tables): the ones past the table's
                // end are whatever the constant buffer holds there, bound only when they look like a buffer
                const bool plausible = d.count == 1 || (size && size <= (256ull << 20) && host->gpu_guest(base));
                BufferRef b = addr && plausible ? gpu_buffer_bind(base, n, d.is_written && !bare) : BufferRef{};
                // (AyyBeeDee20738, PR 138) a table entry's region that does not fit its pool this moment bound nothing, and the next
                // frame bound it again: its reads flipped between the data and 0, the picture between bright and dark. Smaller,
                // down to 1 MB, rather than nothing (and past what is bound the shaders' search now goes on to the page table)
                static const bool no_shrink = env_on("RX_VK_NO_TABLE_SHRINK");   // (A/B: unbound as before)
                if (!b.buffer && d.count > 1 && addr && plausible && !no_shrink) {
                    uint64_t m = n;
                    if (const uint64_t end = gpu_pool_end(base); end > base) m = std::min<uint64_t>(m, end - base);
                    for (; !b.buffer && m >= (1ull << 20); m = (m / 2) & ~3ull) {
                        b = gpu_buffer_bind(base, m, d.is_written && !bare);
                        if (b.buffer) {   // (EvilOOT: the descriptor's range what was bound, so the search ends there)
                            n = m;
                            break;
                        }
                    }
                }
                // (EvilOOT) a bare entry the program writes through: its first 64 bytes marked written (the same mirror), so
                // the counts and records the culling setup writes there survive the mirror's syncs from guest memory and go
                // back to it, as on the console; the rest of the guessed 1 MB stays the GPU's (copied back whole, it
                // overwrote the CPU's own data beside it)
                if (b && bare && d.is_written && d.cbuf_offset != 0x880) {
                    const uint64_t head = std::min<uint64_t>(n, (addr - base) + 0x40);
                    (void)gpu_buffer_bind(base, (head + 3) & ~3ull, true);
                }
                // (RX_VK_PROTECT_BARE=1: the whole range kept for the GPU against the CPU's page syncs, vk_memory.cpp prot_pages)
                if (b && bare && d.is_written)
                    if (const uint64_t guest = host->gpu_guest(base)) memory_protect_gpu(guest, n);
                if (b && wide_n) {   // (the same buffer, its binding longer, nothing more marked written)
                    const BufferRef w = gpu_buffer_bind(base, wide_n, false);
                    if (w && w.buffer == b.buffer && w.offset == b.offset) b = w, n = wide_n;
                }
                // (longshot) all a program may write through it, past what is marked written (a bare entry's guessed range, the
                // pointer table's, a wide binding's): not copied back, but a GPU write hazard for the readback refresh of a later
                // recording in the submission (vk_memory.cpp memory_rb_refresh)
                if (b && d.is_written && (bare || wide_n)) memory_note_gpu_write(base, n);
                {   // (EvilOOT) the wanted programs' storage descriptors in order, once: descriptor n = the IR's "#n"
                    static std::mutex lm;
                    static std::unordered_set<uint64_t> told;
                    static const bool stats_env = getenv("RX_VK_DRAW_STATS") != nullptr;
                    if (stats_env && stats_prog_wanted(p.key)) {
                        const size_t n_desc = (size_t)(&d - info.storage_buffers_descriptors.data());
                        std::lock_guard lk(lm);
                        const uint64_t tk = p.key ^ ((uint64_t)ns << 56) ^ ((uint64_t)n_desc << 48) ^ ((uint64_t)k << 40);
                        if (told.insert(tk).second)
                            logf("vk: descriptors of %016llx stage %d: #%zu[%u] c%u+%#x%s -> %#llx size %#llx (bound %s)", (unsigned long long)p.key,
                                 ns, n_desc, k, (unsigned)d.cbuf_index, off, d.is_written ? " written" : "", (unsigned long long)addr,
                                 (unsigned long long)size, b ? "yes" : "NO");
                    }
                }
                // (HeyListen 33873659, from hookshot 53eb0441) OoT's exposure meter: where its two programs bind their block
                if ((p.key == 0x435a0138b9013040ull || p.key == 0x592079442d7129daull) && d.is_written && b && n == 0x1040) {
                    memory_meter_range(host->gpu_guest(base), n);
                    meter_out = {b.buffer, b.offset + (addr - base), n - (addr - base)};
                }
                // (census: every single descriptor, and table entries that hold something, with where they came from)
                if (d.count == 1 || addr) {
                    // (unresolved: the uniform buffer the word was read from, its address and size, in the vk fields)
                    const nvn_p_bind_buf* ub = d.cbuf_index >= 3 && d.cbuf_index < 3 + 16
                                                   ? &s.ubo[std::clamp(ns, 0, kNvnStages - 1)][d.cbuf_index - 3] : nullptr;
                    const bool none = !(addr && plausible);
                    stats_note_bind(p.key, ns, none ? 0 : base, none ? size : n, d.is_written, d.count > 1, d.cbuf_index, off, addr,
                                    none && ub ? ub->addr : (uint64_t)(uintptr_t)b.buffer, none && ub ? ub->size : b.offset);
                }
                static std::atomic<int> table_told{0}, table_seen{0};
                static const int table_unlimited = env_on("RX_VK_LOG_TABLE");
                if (d.count > 1 && table_track_open(table_told.load(std::memory_order_relaxed),
                                                    table_seen.load(std::memory_order_relaxed), table_unlimited)) {
                    table_seen.fetch_add(1, std::memory_order_relaxed);   // (longshot) a table entry bound one frame and not the next, 60 lines, then it stops looking
                    static std::mutex tm;
                    static std::unordered_map<uint64_t, std::pair<bool, uint64_t>> was;   // -> bound, its address
                    static int told;
                    const uint64_t key = p.key ^ ((uint64_t)off << 48) ^ ((uint64_t)ns << 60);
                    const bool bound = b.buffer != VK_NULL_HANDLE;
                    std::lock_guard lk(tm);
                    auto it = was.find(key);
                    if (it != was.end() && it->second.first != bound && told < 60) {
                        told++, table_told++;
                        logf("vk: table entry %s at frame %llu: prog %016llx ssbo %u of %u (c%u+%#x) addr %#llx size %#llx "
                             "(before %#llx)", bound ? "bound again" : "UNBOUND", (unsigned long long)texture_frame_no(),
                             (unsigned long long)p.key, k, d.count, (unsigned)d.cbuf_index, off, (unsigned long long)addr,
                             (unsigned long long)size, (unsigned long long)it->second.second);
                    }
                    was[key] = {bound, addr};
                }
                {   // (longshot) RX_VK_LOG_WRITEBACK=1: the programs that bind a big written storage buffer (each written
                    // range is copied back to guest memory at the submission's end), 40 of them
                    static const bool log_wb = env_on("RX_VK_LOG_WRITEBACK");
                    static int logged;
                    if (log_wb && d.is_written && n >= (8ull << 20) && logged < 40) {
                        static std::vector<std::pair<uint64_t, uint32_t>> seen;
                        const std::pair<uint64_t, uint32_t> key{p.key, d.cbuf_offset + k * 16};
                        if (std::find(seen.begin(), seen.end(), key) == seen.end()) {
                            seen.push_back(key);
                            logged++;
                            logf("vk: written storage buffer of %.1f MB: prog %016llx ssbo %u of %u (c%u+%#x) at %#llx, stage %d",
                                 n / 1048576.0, (unsigned long long)p.key, k, d.count, (unsigned)d.cbuf_index, off,
                                 (unsigned long long)addr, ns);
                        }
                    }
                }
                if (watch_prog() && p.key == watch_prog()) {   // (RX_VK_WATCH_PROG=<key>: that program's bindings)
                        watch_note("vk: watch %016llx: ssbo %u (c%u+%#x%s) addr %#llx size %#llx -> buffer %p offset %#llx range %#llx; grid %u %u %u",
                             (unsigned long long)p.key, k, (unsigned)d.cbuf_index, off, d.is_written ? ", written" : "",
                             (unsigned long long)addr, (unsigned long long)size, (void*)b.buffer,
                             (unsigned long long)b.offset, (unsigned long long)n, s.grid[0], s.grid[1], s.grid[2]);
                }
                if (slow_desc_timing()) slow_descriptor(t0, d.is_written ? "storage buffer (written)" : "storage buffer", base, n);
                if (dump_on() && dump_ssbo_wanted(p.key)) {   // (RX_VK_DUMP_SSBO: where it is, and what the CPU's memory holds)
                    std::vector<uint32_t> words((size_t)std::min<uint64_t>(n, 65536) / 4);
                    size_t nz = 0;
                    const bool read = b && addr && !words.empty() && host->gpu_read(base, words.data(), words.size() * 4);
                    if (read)
                        for (uint32_t w : words) nz += w != 0;
                    logf("vk: dump ssbo %03d prog %016llx stage %d sb%u (c%u+%#x%s): addr %#llx size %#llx bound %s; guest "
                         "memory: %s%zu of %zu words not zero", dump_seq(), (unsigned long long)p.key, ns, k,
                         (unsigned)d.cbuf_index, off, d.is_written ? ", written" : "", (unsigned long long)addr,
                         (unsigned long long)size, b ? "yes" : "NO", read ? "" : "(unreadable) ", nz, words.size());
                }
                {   // (RX_VK_PEEK_PROG=<key prefix>: that program's storage buffers' first words in guest memory, and what the
                    // first 64-bit word points at: the foliage culling's inputs)
                    static const char* peek = getenv("RX_VK_PEEK_PROG");
                    static std::atomic<int> peeked{0};
                    char hex[24];
                    if (peek) snprintf(hex, sizeof hex, "%016llx", (unsigned long long)p.key);   // (only with the switch: once per buffer per draw)
                    if (peek && addr && !strncmp(hex, peek, strlen(peek)) && peeked++ < 60) {
                        uint32_t w[8]{}, q[8]{};
                        const bool ok = host->gpu_read(addr, w, sizeof w);
                        const uint64_t ptr = (uint64_t)w[1] << 32 | w[0];
                        const bool ok2 = ptr && host->gpu_read(ptr, q, sizeof q);
                        logf("vk: peek %s sb%u (c%u+%#x%s) addr %#llx size %#llx: %s%08x %08x %08x %08x %08x %08x %08x %08x; at %#llx: %s%08x %08x %08x %08x %08x %08x",
                             hex, k, (unsigned)d.cbuf_index, off, d.is_written ? ", written" : "", (unsigned long long)addr,
                             (unsigned long long)size, ok ? "" : "(unreadable) ", w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7],
                             (unsigned long long)ptr, ok2 ? "" : "(unreadable) ", q[0], q[1], q[2], q[3], q[4], q[5]);
                    }
                }
                if (addr && plausible && !b) {   // (a storage buffer that could not be bound: the program reads zeros from it)
                    // (base PS5: each program and slot once, 200 at most. 40 lines in all were one program's, every run: any other
                    // program reading zeros, such as the lighting of the surfaces that go black in the shade, was never named)
                    static std::mutex unbound_mu;
                    static std::unordered_set<uint64_t> unbound_seen;
                    bool first;
                    {
                        std::lock_guard ul(unbound_mu);
                        first = unbound_seen.size() < 200 && unbound_seen.insert(p.key ^ ((uint64_t)off << 40) ^ ((uint64_t)d.cbuf_index << 56) ^ ((uint64_t)ns << 60)).second;
                    }
                    if (first)
                        logf("vk: storage buffer NOT bound (reads zeros): program %016llx stage %d c%u+%#x addr %#llx size "
                             "%#llx%s", (unsigned long long)p.key, ns, (unsigned)d.cbuf_index, off,
                             (unsigned long long)addr, (unsigned long long)size, d.is_written ? " (written)" : "");
                }
                out.bufs.push_back(b ? VkDescriptorBufferInfo{b.buffer, b.offset, n}
                                    : VkDescriptorBufferInfo{dev.null_descriptor ? VK_NULL_HANDLE : zero_buffer, 0,
                                                             dev.null_descriptor ? VK_WHOLE_SIZE : 16});
                if (flash_diag::active() && (d.count == 1 || addr))
                    flash_diag::note_sb(p.key, ns, ((uint32_t)(&d - info.storage_buffers_descriptors.data()) << 8) | (k & 0xFFu),
                                        addr, b ? n : size, b.buffer != VK_NULL_HANDLE, d.is_written);
                {   // (RX_VK_LOG_WRITTEN=1: every storage buffer range a program writes, once, 300 of them)
                    static const bool on = env_on("RX_VK_LOG_WRITTEN");
                    if (on && d.is_written) {
                        static std::mutex wm;
                        static std::unordered_set<uint64_t> seen;
                        std::lock_guard lk(wm);
                        if (seen.size() < 300 && seen.insert(p.key ^ (addr >> 12) * 0x9E3779B97F4A7C15ull).second)
                            logf("vk: writes storage: prog %016llx c%u+%#x addr %#llx size %#llx frame %llu", (unsigned long long)p.key,
                                 (unsigned)d.cbuf_index, off, (unsigned long long)addr, (unsigned long long)size, (unsigned long long)texture_frame_no());
                    }
                }
                if (b && d.is_written) {
                    const auto t1 = slow_desc_timing() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    const uint64_t guest = host->gpu_guest(base);
                    if (guest) { ParLock lk; memory_stamp_gpu(guest, n); }
                    if (slow_desc_timing()) slow_descriptor(t1, "stamp", base, n);
                }
            }
            w.pBufferInfo = &out.bufs[first];
            out.writes.push_back(w);
        }
        auto texel_views = [&](const auto& list, VkDescriptorType type, bool storage) {
            for (const auto& d : list) {
                VkWriteDescriptorSet w = write(type, d.count);
                const size_t first = out.views.size();
                for (uint32_t k = 0; k < d.count; k++) {
                    const uint32_t handle = handle_of(s, st, d, k);
                    desc_fp_note(handle);   // (Descriptor reuse)
                    nvn_tex t;
                    nvn_view v;
                    bool has_view = false;
                    VkBufferView bv = VK_NULL_HANDLE;
                    if (handle && texture_of((int)(handle & 0xFFFFF), &t, &v, &has_view)) {
                        ParLock lk;
                        bv = texel_buffer_view(&t, has_view ? &v : nullptr, storage);
                    }
                    out.views.push_back(bv);
                    desc_texs_fragile = true;   // (2026-11-21: a texel buffer view: kept only while no texture at all went, as before)
                }
                w.pTexelBufferView = &out.views[first];
                out.writes.push_back(w);
            }
        };
        texel_views(info.texture_buffer_descriptors, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, false);
        texel_views(info.image_buffer_descriptors, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, true);
        // (TM1: the texture memo for this stage's textures. The generations are read for each texture, as texture_view_of reads
        // them, and before it is resolved: a registration, destroy or sampler change while it is makes its entry be checked again)
        static const bool tm_diag_env = getenv("RX_VK_TRACE_TEX") || getenv("RX_VK_LOG_IMG");
        const int tm_mode = info.texture_descriptors.empty() ? 0 : tex_memo_mode();
        const bool tm_on = tm_mode && !tm_diag_env && !dump_on() && !watch_prog() && !flash_diag::active();
        TexMemo* tm = tm_on ? &tex_memo() : nullptr;
        const bool tm_defer = st.vk_stage != VK_SHADER_STAGE_COMPUTE_BIT && !draw_is_character;   // (as the full path's)
        for (const auto& d : info.texture_descriptors) {
            FINE_SCOPE(FT_TEX);
            VkWriteDescriptorSet w = write(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, d.count);
            const size_t first = out.imgs.size();
            const VkImageViewType vt = view_type(d.type);
            // (Lichii bd0171f7) A handle table's array: the shader indexes it per pixel with an index it read itself (OoT's
            // clustered lights: a light index from the pixel's list), and element k is table entry k's texture (that light's
            // shadow map). The handles of all elements at once: the constant words and storage addresses the program reads
            // are read once
            static thread_local std::vector<uint32_t> table;
            const bool is_table = d.handle_program != ~0U && d.count > 1;
            uint32_t fd_tbl_live = d.count, fd_tbl_nn = 0, fd_tbl_dnul = 0;
            uint64_t fd_tbl_hhash = 14695981039346656037ull, fd_tbl_thash = 14695981039346656037ull;
            if (is_table) {   // (2026-11-23, Longshot #2258: only the game's own entries, the rest 0: handle_table_live_count)
                table.resize(d.count);
                const uint32_t live = handle_table_live_count(s, st, d.handle_program, d.count, p.key);
                fd_tbl_live = live;
                stage_handles_aligned(s, st, d.handle_program, live, table.data());
                std::fill(table.begin() + live, table.end(), 0u);
            }
            uint32_t prev_handle = 0;
            VkImageView prev_view = VK_NULL_HANDLE;
            Texture* prev_tex = nullptr;
            bool have_prev = false;
            const uint32_t fd_tex_desc_idx = (uint32_t)(&d - info.texture_descriptors.data());
            for (uint32_t k = 0; k < d.count; k++) {
                // (Fritchii d603d98bb) A handle word where a storage buffer of the same program keeps its address is not a
                // handle: OoT's water samples each light's texture with a handle loaded per pixel from the light buffer, and
                // the translation falls back to the first constant word on its path, c0[0x520], the light buffer's address.
                // Its low bits named an unrelated texture that changed with the double-buffered buffer: the water flickered
                // every other frame. No texture there now. RX_VK_HANDLE_POINTER=1: the old handle
                // (fragment stages only, the water's case: in other stages (the foliage culling's) the textures went missing and
                // the foliage was culled whenever Link swung his sword. RX_VK_HANDLE_POINTER_ALL=1: every stage, as before)
                // (Handle tables now give those samples their own textures: this is for what the translation still cannot
                // compute per draw)
                static const bool all_stages = env_on("RX_VK_HANDLE_POINTER_ALL");
                const bool fd_ptr_sup = !is_table && (all_stages || st.vk_stage == VK_SHADER_STAGE_FRAGMENT_BIT) &&
                                        handle_is_storage_pointer(info, d, k);
                const uint32_t handle = is_table ? table[k] : (fd_ptr_sup ? 0u : handle_of(s, st, d, k));
                desc_fp_note(handle);   // (Descriptor reuse)
                const bool tm_try = tm && !is_table && handle;
                uint64_t tm_reg = 0, tm_dgen = 0, tm_sgen = 0;
                uint32_t tm_epoch = 0, tm_sframe = 0;
                if (tm_try) {   // (TM1: a texture seen before, as the full path below would give it)
                    tm_reg = registrations_generation(), tm_sgen = sampler_registrations_generation();
                    tm_dgen = texture_destroy_generation(), tm_epoch = texture_epoch(), tm_sframe = tex_memo_samp_frame();
                    upload_defer_ok = tm_defer;   // (its touch for a new submission reads it, as texture_view_of's does)
                    TexMemoEntry* e = tex_memo_hit(*tm, handle, tex_memo_key(vt, d.is_depth), tm_reg, tm_dgen, tm_epoch, tm_sgen, tm_sframe);
                    bool use = e != nullptr;
                    if (e && tm_mode == 2) {   // (check: resolved the full way too; a difference takes the full path)
                        Texture* ftex = nullptr;
                        const VkImageView fview = texture_view_of(handle, vt, ViewUse::Sample, VK_FORMAT_UNDEFINED, &ftex);
                        const VkSampler fsamp = fview ? sampler_for((int)(handle >> 20), d.is_depth, ftex && ftex->levels <= 1) : VK_NULL_HANDLE;
                        tm_check_n++;
                        if (fview != e->view || ftex != e->tex || fsamp != e->sampler) {
                            use = false;
                            const int64_t n = ++tm_check_diff;
                            if (n <= 24)
                                logf("vk: texture memo (check): program %016llx handle %#x: the table gave view %p texture #%u sampler %p, "
                                     "the full way view %p texture #%u sampler %p (%lld so far)", (unsigned long long)p.key, handle,
                                     (void*)e->view, e->tex ? e->tex->id : 0, (void*)e->sampler, (void*)fview, ftex ? ftex->id : 0,
                                     (void*)fsamp, (long long)n);
                        }
                    }
                    upload_defer_ok = false;
                    if (use) {
                        tm->hits++;
                        Texture* htex = e->tex;
                        desc_tex_note(handle, htex);
                        if (htex->gpu_written) draw_sampled().push_back(htex);
                        const bool depth_img = e->depth_tex && texture_ds_layouts();   // (ds_tracked)
                        if (depth_img) out.depth_samples.push_back({htex, out.imgs.size()});
                        const VkDescriptorImageInfo img{e->sampler, e->view,
                            depth_img ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL};
                        if (draw_overhead_lean::image_unbindable(img, dev.null_descriptor)) out.unbindable_image = true;
                        out.imgs.push_back(img);
                        continue;
                    }
                    tm->misses++;
                }
                const uint32_t tm_ver = tm_try ? texture_slot_version((int)(handle & 0xFFFFF)) : 0;   // (before it is resolved)
                Texture* tex = nullptr;
                VkImageView view = VK_NULL_HANDLE;
                if (is_table && have_prev && handle == prev_handle) {   // (a table repeats entries: unused ones are 0)
                    view = prev_view, tex = prev_tex;
                } else {
                    upload_defer_ok = st.vk_stage != VK_SHADER_STAGE_COMPUTE_BIT && !draw_is_character;   // (a draw's: its new ASTC textures may wait a frame; CD1: not a character's)
                    view = handle ? texture_view_of(handle, vt, ViewUse::Sample, VK_FORMAT_UNDEFINED, &tex) : VK_NULL_HANDLE;
                    upload_defer_ok = false;
                    // (Lichii bd0171f7) A depth-compare sample of a colour texture is undefined and differs between vendors: a
                    // handle read from memory (an unused or stale table entry) that names one binds nothing
                    if (is_table && view && tex && d.is_depth && !is_depth_format(tex->format)) {
                        static std::atomic<int> told{0};
                        if (told++ < 8)
                            logf("vk: handle table: element %u of program %016llx names texture #%u (format %d) for a depth "
                                 "comparison: bound as nothing", k, (unsigned long long)p.key, tex->id, (int)tex->format);
                        view = VK_NULL_HANDLE, tex = nullptr;
                        fd_tbl_dnul++;
                    }
                    if (is_table) prev_handle = handle, prev_view = view, prev_tex = tex, have_prev = true;
                }
                // (the shader clamps its index to the last element: a table that names a texture there may run past the
                // array, and its lights from that index on all take this one's texture. Said once)
                if (is_table && k + 1 == d.count && view) {
                    static std::atomic<bool> told{false};
                    if (!told.exchange(true))
                        logf("vk: handle table: last element %u of program %016llx names texture #%u: the table may have more "
                             "entries than the array, and those take this texture (said once)", k, (unsigned long long)p.key,
                             tex ? tex->id : 0);
                }
                desc_tex_note(handle, view ? tex : nullptr);   // (2026-11-21)
                if (dump_on()) dump_input('t', (uint32_t)(out.imgs.size() - 0), handle, view ? tex : nullptr);
                if (view && tex && trace_tex_wanted(tex)) trace_tex_hit = tex;
                if (log_img_wanted(p.key)) {
                    static std::atomic<int> told{0};
                    if (told++ < 40)
                        logf("vk: img prog %016llx texture %u: handle %#x, shader integer %d type %d depth %d, view format "
                             "%d, texture #%d format %d %ux%ux%u x%u levels %u sparse %d view %p", (unsigned long long)p.key, k,
                             handle, (int)d.is_integer, (int)d.type, (int)d.is_depth, (int)last_view_format,
                             tex ? (int)tex->id : -1, tex ? (int)tex->format : -1, tex ? tex->width : 0, tex ? tex->height : 0,
                             tex ? tex->depth : 0, tex ? tex->layers : 0, tex ? tex->levels : 0, tex ? (int)tex->sparse : 0,
                             (void*)view);
                }
                if (dump_on() && view && tex && dump_sampled_wanted(p.key)) {
                    static std::unordered_set<uint32_t> done;
                    static int last_seq = 0;
                    if (dump_seq() < last_seq) done.clear();
                    last_seq = dump_seq();
                    if (done.size() < 96 && done.insert(tex->id).second) dump_sampled().push_back(tex);
                }
                if (watch_prog() && p.key == watch_prog())
                    watch_note("vk: watch %016llx: texture %u handle %#x -> #%u %#llx %ux%ux%u image %p view %p%s",
                               (unsigned long long)p.key, k, handle, tex ? tex->id : 0, (unsigned long long)(tex ? tex->gpu : 0),
                               tex ? tex->width : 0, tex ? tex->height : 0, tex ? tex->layers : 0, tex ? (void*)tex->image : nullptr,
                               (void*)view, view ? "" : " (dummy)");
                if (view && tex && tex->gpu_written) draw_sampled().push_back(tex);
                const bool depth_img = view && ds_tracked(tex);   // (DS1: sampled in DEPTH_STENCIL_READ_ONLY_OPTIMAL)
                if (depth_img) out.depth_samples.push_back({const_cast<Texture*>(tex), out.imgs.size()});
                const bool fd_was_null = !view;
                bool fd_was_dd = false;
                if (!view && d.is_depth && depth_dummies.view[(int)vt]) {   // (base PS5: lit, not shadowed: DepthDummies)
                    view = depth_dummies.view[(int)vt];
                    fd_was_dd = true;
                    const int64_t n = ++st_depth_dummy;
                    if (!handle) st_depth_dummy_null++;
                    if (n <= 24 || (n & (n - 1)) == 0)
                        logf("vk: depth comparison with no texture (program %016llx, slot %u, handle %#x%s): read as lit; %lld so "
                             "far (%lld with no handle)", (unsigned long long)p.key, k, handle, is_table ? ", a handle table" : "",
                             (long long)n, (long long)st_depth_dummy_null.load());
                }
                if (!view) view = dummies.view[(int)vt], st_dummy_textures += handle != 0;
                if (flash_diag::active()) {
                    if (is_table) {
                        if (!fd_was_null) fd_tbl_nn++;
                        fd_tbl_hhash = (fd_tbl_hhash ^ handle) * 1099511628211ull;
                        fd_tbl_thash = (fd_tbl_thash ^ (tex ? tex->id : 0u)) * 1099511628211ull;
                    } else {
                        flash_diag::note_tex(p.key, ns, (fd_tex_desc_idx << 8) | (k & 0xFFu), handle, tex, fd_was_null, fd_was_dd, fd_ptr_sup);
                    }
                }
                // (an image of one level: no anisotropy of the row's, sampler_make; Longshot #910)
                const VkSampler samp = sampler_for((int)(handle >> 20), d.is_depth, tex && tex->levels <= 1);
                const VkDescriptorImageInfo actual_img{samp, view,
                    depth_img ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL};
                if (draw_overhead_lean::image_unbindable(actual_img, dev.null_descriptor)) out.unbindable_image = true;
                out.imgs.push_back(actual_img);
                // (TM1: kept when it resolved to a texture of its own: never the dummies, never a sampler that failed)
                if (tm_try && !fd_was_null && tex && samp)
                    tex_memo_store(*tm, handle, tex_memo_key(vt, d.is_depth), view, samp, tex, tm_ver, tm_reg, tm_dgen, tm_epoch,
                                   tm_sgen, tm_sframe);
            }
            if (is_table && flash_diag::active())
                flash_diag::note_table(p.key, ns, fd_tex_desc_idx, fd_tbl_live, d.count, fd_tbl_nn, fd_tbl_dnul, fd_tbl_hhash, fd_tbl_thash);
            w.pImageInfo = &out.imgs[first];
            out.writes.push_back(w);
        }
        if (tm) tex_memo_log(*tm);
        for (const auto& d : info.image_descriptors) {
            VkWriteDescriptorSet w = write(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, d.count);
            const size_t first = out.imgs.size();
            const VkImageViewType vt = view_type(d.type);
            for (uint32_t k = 0; k < d.count; k++) {
                const uint32_t handle = handle_of(s, st, d, k);
                desc_fp_note(handle);   // (Descriptor reuse)
                Texture* tex = nullptr;
                uint32_t level = 0;
                VkImageView view = handle ? texture_view_of(handle, vt, ViewUse::Storage, image_format(d.format), &tex, &level)
                                          : VK_NULL_HANDLE;
                desc_tex_note(handle, view ? tex : nullptr);   // (2026-11-21)
                if (view && tex && d.is_written) { ParLock lk; texture_written(tex, "a storage image of a draw"); }
                if (view && tex) draw_sampled().push_back(tex);
                if (log_img_wanted(p.key)) {
                    static std::atomic<int> told{0};
                    if (told++ < 16)
                        logf("vk: img prog %016llx image %u: handle %#x, shader integer %d format %d (view as %d), "
                             "view format %d, texture format %d", (unsigned long long)p.key, k, handle,
                             (int)d.is_integer, (int)d.format, (int)image_format(d.format),
                             (int)last_view_format, tex ? (int)tex->format : -1);
                }
                if (tex && tex->sparse && d.is_written) {
                    static int logged;
                    if (logged++ < 20)
                        logf("vk: program %016llx stores into sparse texture %#llx (handle %#x, view format %d, %s)",
                             (unsigned long long)p.key, (unsigned long long)tex->gpu, handle, (int)image_format(d.format),
                             view ? "view made" : "NO view");
                }
                if (view && tex && d.is_written && (dump_on() || probe_on())) dump_written().push_back({tex, level});
                if (dump_on()) dump_input(d.is_written ? 'W' : 'R', (uint32_t)out.imgs.size(), handle, view ? tex : nullptr);
                if (!view && !dev.null_descriptor) view = dummies.view[(int)vt];
                out.imgs.push_back({VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL});
            }
            w.pImageInfo = &out.imgs[first];
            out.writes.push_back(w);
        }
    }
}

/// Binds the descriptors built: pushed, or a set from the recording's pool
// (push descriptors keep what is not pushed again: a program drawn again pushes only the bindings that changed,
// while nothing else was bound at its bind point in this command buffer)
struct Pushed {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    size_t n = 0;                                // (the writes as pushed)
    std::vector<std::vector<uint64_t>> writes;   // (each write's descriptors, as pushed; RX_VK_PUSH_STATE_OLD=1)
    // (longshot) the same in one vector of words and where each write's begin: a program change was a vector of vectors resized to the
    // new program's writes, each new one grown word by word (3 allocations a write, and the ones cut off freed: a dozen of each a draw)
    std::vector<uint64_t> words;
    std::vector<uint32_t> at;
};
TLS_OBJECT(pushed, std::array<Pushed, 2>)   // [graphics, compute]

std::atomic<int64_t> st_tpl_sig_miss{0};   // (draws the template did not fit: pushed the plain way)
bool desc_writes_fit(const DescWriter& wr, const DescTemplate& dt) {
    uint64_t h = 0;
    size_t bytes = 0;
    for (const VkWriteDescriptorSet& w : wr.writes) {
        if (!w.descriptorCount) continue;
        h = desc_sig_step(h, w.dstBinding, w.descriptorCount, (uint32_t)w.descriptorType);
        bytes += (size_t)w.descriptorCount * (w.pBufferInfo ? sizeof(VkDescriptorBufferInfo)
                                              : w.pImageInfo ? sizeof(VkDescriptorImageInfo) : sizeof(VkBufferView));
    }
    if (h == dt.sig && bytes == dt.data_bytes) return true;
    const int64_t n = ++st_tpl_sig_miss;
    if (n <= 8 || (n & (n - 1)) == 0)
        logf("vk: a draw's descriptor writes do not fit its program's update template: pushed the plain way (%lld so far)", (long long)n);
    return false;
}
void pack_template_data(const DescWriter& wr, uint8_t* dst) {
    for (const VkWriteDescriptorSet& w : wr.writes) {
        if (!w.descriptorCount) continue;
        size_t bytes = 0;
        const void* src = nullptr;
        if (w.pBufferInfo) bytes = (size_t)w.descriptorCount * sizeof(VkDescriptorBufferInfo), src = w.pBufferInfo;
        else if (w.pImageInfo) bytes = (size_t)w.descriptorCount * sizeof(VkDescriptorImageInfo), src = w.pImageInfo;
        else if (w.pTexelBufferView) bytes = (size_t)w.descriptorCount * sizeof(VkBufferView), src = w.pTexelBufferView;
        if (bytes && src) std::memcpy(dst, src, bytes), dst += bytes;
    }
}
} // namespace
std::string state_list_snapshot(bool* present) { return state_list_bytes(present); }   // (vk_draw.h: the menu's)
bool uniform_snapshot_on() {   // (vk_internal.h: ub_snapshot_wanted's answer for vk_memory.cpp's guard and vk_replay.cpp's parallel replay)
    static const bool on = ub_snapshot_wanted();
    return on;
}
/// (longshot) A compute pipeline of the back end's own, made elsewhere (vk_fsr3.cpp), through the pipeline cache the game's are kept
/// in across runs (longshot_vk_pipelines.bin), as theirs are: in play through the play caches (create_cached), so that it does not grow
/// the start's cache; before the cache is loaded, with none. (Outside the unnamed namespace: vk_fsr3.cpp links to it)
VkResult shared_compute_pipeline(const VkComputePipelineCreateInfo* ci, VkPipeline* out) {
    return cached_compute(ci, out);
}
/// (longshot) The driver faults the pipeline compiles caught so far (guarded_graphics, guarded_compute): the preparation's
/// watchdog says so (vk_main.cpp). Outside the unnamed namespace: vk_main.cpp links to it
int driver_faults() { return st_driver_faults.load(std::memory_order_relaxed); }
std::atomic<int64_t> st_driver_out_of_memory{0};
/// (longshot) The guarded driver calls, for vk_shader.cpp and vk_temporal.cpp. Declaring guarded_* itself in the header
/// is a second function (the definitions sit in the unnamed namespace) and every call in this file is ambiguous.
VkResult extern_guarded_graphics(VkPipelineCache cache, const VkGraphicsPipelineCreateInfo* ci, VkPipeline* pl) {
    return guarded_graphics(cache, ci, pl);
}
VkResult extern_guarded_compute(VkPipelineCache cache, const VkComputePipelineCreateInfo* ci, VkPipeline* pl) {
    return guarded_compute(cache, ci, pl);
}
VkResult extern_guarded_shader_module(const VkShaderModuleCreateInfo* ci, VkShaderModule* m) {
    return guarded_shader_module(ci, m);
}
/// (longshot) A program whose shader module the driver faulted on (vk_shader.cpp make_module) is kept out as one whose pipeline
/// it faulted on: not asked of it again in this run, nor in later runs on the same driver (driver_faults.h)
bool driver_faulted_program(uint64_t key) { return key && driver_faults_on() && fault_quarantine().contains(key); }
void driver_faulted_module(uint64_t key) {
    if (!key || !driver_faults_on() || fault_quarantine().contains(key)) return;
    fault_quarantine().load({key});
    logf("vk: the driver faulted making a shader module of %016llx: that program is not asked of it again (%s)",
         (unsigned long long)key, driver_faults_path().c_str());
    driver_fault_note(key);
}
/// (longshot) Whether predict_run or precompile_run went on and left workers inside the driver: the pipeline cache's save can wait
/// on them, and so can exit() unloading the driver (vk_main.cpp, the --prepare-shaders run)
std::atomic<bool> st_left_workers{false};
void prepare_left_workers_note() { st_left_workers.store(true); }
bool prepare_left_workers() { return st_left_workers.load(); }
void draw_skip_report(double frames) { skip_report_impl(frames), fine_report(frames); }
void pipe_fast_close() { pipe_fast_log("close"); }
void push_constants_disturbed();
void descriptors_disturbed() {
    pushed()[0].cmd = pushed()[1].cmd = VK_NULL_HANDLE;
    push_constants_disturbed();
}
bool stream_holds(const uint8_t* base, uint64_t at, uint64_t n) {
    return cur && cur->mapped == base && n && at + n >= at && at + n <= cur->used;
}
bool mesh_args_ready();             // (below: the task programs' firsts)
extern uint64_t mesh_args_address;
namespace {

void write_words(const VkWriteDescriptorSet& w, std::vector<uint64_t>& out) {
    out.clear();
    out.push_back((uint64_t)w.descriptorType << 32 | w.dstBinding);
    for (uint32_t k = 0; k < w.descriptorCount; k++) {
        if (w.pBufferInfo) {
            const VkDescriptorBufferInfo& b = w.pBufferInfo[k];
            out.push_back((uint64_t)b.buffer), out.push_back(b.offset), out.push_back(b.range);
        } else if (w.pImageInfo) {
            const VkDescriptorImageInfo& i = w.pImageInfo[k];
            out.push_back((uint64_t)i.sampler), out.push_back((uint64_t)i.imageView);
        } else if (w.pTexelBufferView) {
            out.push_back((uint64_t)w.pTexelBufferView[k]);
        }
    }
}

bool bind_descriptors(VkCommandBuffer cmd, VkPipelineBindPoint bp, const Program& p) {
    DescWriter& wr = dw();   // (once: the accessor is a call and a thread-local read at each use. The same object for the thread's life: build_descriptors resets it in place)
    if (wr.writes.empty()) return true;
    // A failed sampler is retryable, but cannot be published to either descriptor path.
    // Check the entire array before updating the pushed-state cache or allocating a set.
    for (const auto& w : wr.writes)
        if (w.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
            for (uint32_t k = 0; k < w.descriptorCount; k++)
                if (!w.pImageInfo[k].sampler) return false;
    Pushed& ps = pushed()[bp == VK_PIPELINE_BIND_POINT_COMPUTE];
    if (p.push) {
        static const bool whole = env_on("RX_VK_PUSH_ALL");   // (A/B: every binding every time)
        static const bool old_state = env_on("RX_VK_PUSH_STATE_OLD");   // (A/B: a vector of words a write, as before)
        if (whole || ps.cmd != cmd || ps.layout != p.layout || ps.n != wr.writes.size()) {
            if (g_fine) {
                fine_n[FC_PUSH_FULL]++, fine_n[FC_PUSH_WRITES] += (int64_t)wr.writes.size();
                for (const VkWriteDescriptorSet& w : wr.writes) fine_n[FC_PUSH_DESCS] += w.descriptorCount;
            }
            {
                FINE_SCOPE(FT_PUSHCALL);
                const bool is_compute = bp == VK_PIPELINE_BIND_POINT_COMPUTE;
                const DescTemplate* dt = cmd_fast_on() ? desc_template_for(p) : nullptr;
                const VkDescriptorUpdateTemplate push_tpl = dt ? dt->push_tpl[is_compute] : VK_NULL_HANDLE;
                if (push_tpl && dt->data_bytes && desc_writes_fit(wr, *dt)) {
                    wr.tpl_data.resize(dt->data_bytes);
                    pack_template_data(wr, wr.tpl_data.data());
                    rec::g_template_bytes = dt->data_bytes;
                    vkCmdPushDescriptorSetWithTemplateKHR(cmd, push_tpl, p.layout, 0, wr.tpl_data.data());
                    rec::g_template_bytes = 0;
                } else {
                    vkCmdPushDescriptorSetKHR(cmd, bp, p.layout, 0, (uint32_t)wr.writes.size(), wr.writes.data());
                }
            }
            ps.cmd = cmd, ps.layout = p.layout, ps.n = wr.writes.size();
            if (old_state) {
                ps.writes.resize(wr.writes.size());
                for (size_t i = 0; i < wr.writes.size(); i++) write_words(wr.writes[i], ps.writes[i]);
            } else {
                ps.words.clear(), ps.at.clear();
                for (const VkWriteDescriptorSet& w : wr.writes) ps.at.push_back((uint32_t)ps.words.size()), words_append(w, ps.words);
            }
            return true;
        }
        static thread_local std::vector<VkWriteDescriptorSet> changed;
        static thread_local std::vector<uint64_t> words;
        changed.clear();
        // (longshot) With the uniform copies shared within a recording (ub_snap_dedup_mode), a draw's uniform buffer writes are
        // often the ones pushed for the draw before. An Arc B580 (driver 32.0.101.9154) draws wrong when a push carries some of a
        // draw's uniform buffer writes and leaves others out as unchanged: objects with other objects' matrices (Castle Town's
        // market), as with the snapshot off (RX_VK_UB_SNAPSHOT=0: main's delta push there). Pushing those left out along with them
        // puts it right; adding them to a push with no uniform buffer write, or to a draw that pushes nothing, does not (one
        // session each, PR 952). The banks and c1, left out unchanged beside a draw's own new copies, draw right: what tells the
        // two apart is not known. Before the sharing each draw had copies of its own, so every one of its uniform buffer writes
        // had changed and was pushed: they still all are, the textures and storage buffers only when changed, as before
        static const bool ub_every = ub_snapshot_wanted() && ub_snap_dedup_mode() == 1;
        const auto again = [&](const VkWriteDescriptorSet& w) { return ub_every && w.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; };
        if (old_state) {
            for (size_t i = 0; i < wr.writes.size(); i++) {
                write_words(wr.writes[i], words);
                if (words != ps.writes[i]) changed.push_back(wr.writes[i]), ps.writes[i].swap(words);
                else if (again(wr.writes[i])) changed.push_back(wr.writes[i]);
            }
        } else {   // (the same layout, so the same count of words in each write: compared and kept in place)
            for (size_t i = 0; i < wr.writes.size(); i++) {
                const uint64_t* end = ps.words.data() + (i + 1 < ps.at.size() ? ps.at[i + 1] : ps.words.size());
                const int same = words_same_store(wr.writes[i], ps.words.data() + ps.at[i], end);
                if (same < 0) {   // (not so: nothing is known of what is pushed; the whole set again)
                    ps.cmd = VK_NULL_HANDLE;
                    return bind_descriptors(cmd, bp, p);
                }
                if (!same || again(wr.writes[i])) changed.push_back(wr.writes[i]);
            }
        }
        if (!changed.empty()) {
            if (g_fine) {
                fine_n[FC_PUSH_DELTA]++, fine_n[FC_PUSH_WRITES] += (int64_t)changed.size();
                for (const VkWriteDescriptorSet& w : changed) fine_n[FC_PUSH_DESCS] += w.descriptorCount;
            }
            FINE_SCOPE(FT_PUSHCALL);
            vkCmdPushDescriptorSetKHR(cmd, bp, p.layout, 0, (uint32_t)changed.size(), changed.data());
        } else {
            FINE_N(FC_PUSH_NONE, 1);
        }
        return true;
    }
    ps.cmd = VK_NULL_HANDLE;   // (a set bound: what was pushed is not known to stay)
    if (g_fine) {
        fine_n[FC_POOL_SETS]++;
        for (const VkWriteDescriptorSet& w : wr.writes) fine_n[FC_POOL_DESCS] += w.descriptorCount;
    }
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    const bool keep = desc_pool_keep();
    ai.descriptorPool = keep ? (cur->extra_used ? cur->extra[cur->extra_used - 1] : cur->pool)
                             : (cur->extra.empty() ? cur->pool : cur->extra.back());
    if (!ai.descriptorPool) return false;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &p.set_layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (vkAllocateDescriptorSets(dev.device, &ai, &set) != VK_SUCCESS && keep && cur->extra_used < cur->extra.size()) {
        // (HeyListen 6ed31109: an idle one kept from an earlier recording of the slot, reset at its start)
        ai.descriptorPool = cur->extra[cur->extra_used++];
        pools_reused.fetch_add(1, std::memory_order_relaxed);
        set = VK_NULL_HANDLE;
        if (vkAllocateDescriptorSets(dev.device, &ai, &set) != VK_SUCCESS) set = VK_NULL_HANDLE;
    }
    if (!set) {
        const VkDescriptorPool pool = make_pool();
        if (!pool) return false;
        ai.descriptorPool = pool;
        if (vkAllocateDescriptorSets(dev.device, &ai, &set) != VK_SUCCESS) {
            vkDestroyDescriptorPool(dev.device, pool, nullptr);
            return false;
        }
        try {
            if (keep) {   // (after the ones in use, before the idle ones: extra_used stays the one sets come from)
                cur->extra.insert(cur->extra.begin() + (ptrdiff_t)cur->extra_used, pool);
                cur->extra_used++;
            } else {
                cur->extra.push_back(pool);
            }
            pools_extra.fetch_add(1, std::memory_order_relaxed);
        } catch (const std::exception&) {
            vkDestroyDescriptorPool(dev.device, pool, nullptr);
            return false;
        }
    }
    cur->pool_sets++;
    for (auto& w : wr.writes) {
        w.dstSet = set;
        switch (w.descriptorType) {   // (make_pool's order: longshot #1158's count)
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: cur->pool_descs[0] += w.descriptorCount; break;
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: cur->pool_descs[1] += w.descriptorCount; break;
            case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: cur->pool_descs[2] += w.descriptorCount; break;
            case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: cur->pool_descs[3] += w.descriptorCount; break;
            case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: cur->pool_descs[4] += w.descriptorCount; break;
            case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: cur->pool_descs[5] += w.descriptorCount; break;
            default: break;
        }
    }
    if (cmd_fast_on()) {
        if (const DescTemplate* dt = desc_template_for(p); dt && dt->set_tpl && dt->data_bytes && desc_writes_fit(wr, *dt)) {
            if (rec::on()) {
                rec::update_and_bind_descriptor_set(
                    dev.device, set, dt->set_tpl, cmd, bp, p.layout, dt->data_bytes,
                    [&](uint8_t* dst) { pack_template_data(wr, dst); });
            } else {
                wr.tpl_data.resize(dt->data_bytes);
                pack_template_data(wr, wr.tpl_data.data());
                vkUpdateDescriptorSetWithTemplate(dev.device, set, dt->set_tpl, wr.tpl_data.data());
                vkCmdBindDescriptorSets(cmd, bp, p.layout, 0, 1, &set, 0, nullptr);
            }
        } else {
            vkUpdateDescriptorSets(dev.device, (uint32_t)wr.writes.size(), wr.writes.data(), 0, nullptr);
            vkCmdBindDescriptorSets(cmd, bp, p.layout, 0, 1, &set, 0, nullptr);
        }
    } else {
        vkUpdateDescriptorSets(dev.device, (uint32_t)wr.writes.size(), wr.writes.data(), 0, nullptr);
        vkCmdBindDescriptorSets(cmd, bp, p.layout, 0, 1, &set, 0, nullptr);
    }
    return true;
}

// (Longshot #3048 + #3328) Lean descriptor push: O(1) unbindable check, bulk word store (RX_VK_PUSH_WORDS_BULK),
// stack-allocated delta array (changed_stack[64]), and hoisted descriptor-type comparison (words_same_store_lean).
[[gnu::noinline]] void push_words_bulk_check(const Pushed& ps, const std::vector<VkWriteDescriptorSet>& ws) {
    static thread_local std::vector<uint64_t> words;
    static thread_local std::vector<uint32_t> at;
    words_store_all(ws.data(), ws.size(), words, at);
    if ((words != ps.words || at != ps.at) && ++push_words_mismatches <= 20)
        logf("vk: push_words_bulk mismatch: %zu writes, %zu words (bulk %zu)", ws.size(), ps.words.size(), words.size());
    if (++push_words_checks % 100000 == 0)
        logf("vk: push_words_bulk check: %llu checks, %llu mismatches", (unsigned long long)push_words_checks,
             (unsigned long long)push_words_mismatches);
}
inline void pushed_words_store(Pushed& ps, const std::vector<VkWriteDescriptorSet>& ws) {
    if (push_words_bulk_mode == 1) return words_store_all(ws.data(), ws.size(), ps.words, ps.at);
    ps.words.clear(), ps.at.clear();
    for (const VkWriteDescriptorSet& w : ws) ps.at.push_back((uint32_t)ps.words.size()), words_append(w, ps.words);
    if (push_words_bulk_mode == 2) push_words_bulk_check(ps, ws);
}
[[gnu::always_inline]] inline int lean_words_same_store(const VkWriteDescriptorSet& w, uint64_t* o, const uint64_t* end) {
    if (draw_overhead_lean_mode == 1) return draw_overhead_lean::words_same_store_lean(w, o, end);
    if (draw_overhead_lean_mode == 0) return words_same_store(w, o, end);
    const size_t nwords = static_cast<size_t>(end - o);
    uint64_t stack_copy[64];
    std::vector<uint64_t> heap_copy;
    uint64_t* copy = stack_copy;
    if (nwords > 64) {
        heap_copy.resize(nwords);
        copy = heap_copy.data();
    }
    std::memcpy(copy, o, nwords * sizeof(uint64_t));
    const int leg = words_same_store(w, o, end);
    const int lean = draw_overhead_lean::words_same_store_lean(w, copy, copy + nwords);
    const bool eq = (leg == lean) && (std::memcmp(o, copy, nwords * sizeof(uint64_t)) == 0);
    draw_lean_note_check("words_same_store_lean", eq, false, (uint64_t)(leg + 2), (uint64_t)(lean + 2));
    return leg;
}
bool bind_descriptors_lean(VkCommandBuffer cmd, VkPipelineBindPoint bp, const Program& p) {
    DescWriter& wr = dw();
    if (wr.writes.empty()) return true;
    if (draw_overhead_lean_mode == 2) {
        const bool leg_refused =
            draw_overhead_lean::legacy_unbindable_image(wr.writes.data(), wr.writes.size(), dev.null_descriptor);
        draw_lean_note_check("unbindable_image", wr.unbindable_image == leg_refused, !wr.unbindable_image,
                             (uint64_t)wr.unbindable_image, (uint64_t)leg_refused);
        if (leg_refused) return false;
    } else if (wr.unbindable_image) {
        return false;
    }
    static const bool old_state = env_on("RX_VK_PUSH_STATE_OLD");
    if (!p.push || old_state) return bind_descriptors(cmd, bp, p);
    Pushed& ps = pushed()[bp == VK_PIPELINE_BIND_POINT_COMPUTE];
    static const bool whole = env_on("RX_VK_PUSH_ALL");
    if (whole || ps.cmd != cmd || ps.layout != p.layout || ps.n != wr.writes.size()) {
        if (g_fine) {
            fine_n[FC_PUSH_FULL]++, fine_n[FC_PUSH_WRITES] += (int64_t)wr.writes.size();
            for (const VkWriteDescriptorSet& w : wr.writes) fine_n[FC_PUSH_DESCS] += w.descriptorCount;
        }
        {
            FINE_SCOPE(FT_PUSHCALL);
            const bool is_compute = bp == VK_PIPELINE_BIND_POINT_COMPUTE;
            const DescTemplate* dt = cmd_fast_on() ? desc_template_for(p) : nullptr;
            const VkDescriptorUpdateTemplate push_tpl = dt ? dt->push_tpl[is_compute] : VK_NULL_HANDLE;
            if (push_tpl && dt->data_bytes && desc_writes_fit(wr, *dt)) {
                wr.tpl_data.resize(dt->data_bytes);
                pack_template_data(wr, wr.tpl_data.data());
                rec::g_template_bytes = dt->data_bytes;
                vkCmdPushDescriptorSetWithTemplateKHR(cmd, push_tpl, p.layout, 0, wr.tpl_data.data());
                rec::g_template_bytes = 0;
            } else {
                vkCmdPushDescriptorSetKHR(cmd, bp, p.layout, 0, (uint32_t)wr.writes.size(), wr.writes.data());
            }
        }
        ps.cmd = cmd, ps.layout = p.layout, ps.n = wr.writes.size();
        pushed_words_store(ps, wr.writes);
        return true;
    }
    static const bool ub_every = ub_snapshot_wanted() && ub_snap_dedup_mode() == 1;
    const auto again = [&](const VkWriteDescriptorSet& w) { return ub_every && w.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; };
    const size_t nw = wr.writes.size();
    VkWriteDescriptorSet changed_stack[64];
    std::vector<VkWriteDescriptorSet> changed_heap;
    const bool use_stack = nw <= 64;
    if (!use_stack) changed_heap.reserve(nw);
    uint32_t changed_n = 0;
    for (size_t i = 0; i < nw; i++) {
        const uint64_t* end = ps.words.data() + (i + 1 < ps.at.size() ? ps.at[i + 1] : ps.words.size());
        const int same = lean_words_same_store(wr.writes[i], ps.words.data() + ps.at[i], end);
        if (same < 0) {
            ps.cmd = VK_NULL_HANDLE;
            return bind_descriptors_lean(cmd, bp, p);
        }
        if (!same || again(wr.writes[i])) {
            if (use_stack) changed_stack[changed_n++] = wr.writes[i];
            else changed_heap.push_back(wr.writes[i]);
        }
    }
    const uint32_t push_n = use_stack ? changed_n : (uint32_t)changed_heap.size();
    const VkWriteDescriptorSet* push_ptr = use_stack ? changed_stack : changed_heap.data();
    if (draw_overhead_lean_mode == 2 && use_stack)
        draw_lean_note_check("changed_stack[64]", push_n <= 64, true, push_n, nw);
    if (push_n) {
        if (g_fine) {
            fine_n[FC_PUSH_DELTA]++, fine_n[FC_PUSH_WRITES] += (int64_t)push_n;
            for (uint32_t i = 0; i < push_n; i++) fine_n[FC_PUSH_DESCS] += push_ptr[i].descriptorCount;
        }
        FINE_SCOPE(FT_PUSHCALL);
        vkCmdPushDescriptorSetKHR(cmd, bp, p.layout, 0, push_n, push_ptr);
    } else {
        FINE_N(FC_PUSH_NONE, 1);
    }
    return true;
}

// ---- RX_VK_CHECKPOINTS: a marker before each draw and dispatch (VK_NV_device_diagnostic_checkpoints); when the
// device is lost, the markers the GPU reached say which program it was running ----
struct Checkpoint { uint64_t prog; uint64_t frame; uint32_t seq; char kind; };
Checkpoint checkpoints[1 << 16];
std::atomic<uint32_t> checkpoint_n{0};

// (VK_AMD_buffer_marker, where the NV checkpoints are missing: marker i's sequence number goes to word 2i when the GPU
// reaches it and to word 2i + 1 once all the work before it is done. Host memory, not VRAM: a GPU reset loses VRAM.)
VkBuffer marker_buffer = VK_NULL_HANDLE;
volatile uint32_t* marker_words = nullptr;

// (RX_VK_CHECKPOINTS=ext: the extension on, no markers: which of the two keeps the device from being lost)
bool checkpoint_markers() {
    static const bool on = !getenv("RX_VK_CHECKPOINTS") || strcmp(getenv("RX_VK_CHECKPOINTS"), "ext") != 0;
    return on;
}
bool checkpoints_on() {
    return ((dev.checkpoints && vkCmdSetCheckpointNV) || marker_words) && checkpoint_markers();
}
void set_checkpoint(VkCommandBuffer cmd, uint32_t i, uint32_t seq) {
    if (marker_words) {
        vkCmdWriteBufferMarkerAMD(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, marker_buffer, 8ull * i, seq);
        vkCmdWriteBufferMarkerAMD(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, marker_buffer, 8ull * i + 4, seq);
    } else {
        vkCmdSetCheckpointNV(cmd, (void*)(uintptr_t)(i + 1));
    }
}
void checkpoint(VkCommandBuffer cmd, const Program& p, char kind) {
    if (!checkpoints_on()) return;
    const uint32_t seq = ++checkpoint_n, i = (seq - 1) & 0xFFFF;
    checkpoints[i] = {p.key, texture_frame_no(), seq, kind};
    set_checkpoint(cmd, i, seq);
}
const char* checkpoint_kind(char c) {
    return c == 'd' ? "draw of program" : c == 'c' ? "dispatch of program" : c == 'i' ? "INDIRECT dispatch of program"
         : c == 'm' ? "mirror sync of pool"
         : c == 'b' ? "write-back of pool" : c == 'w' ? "write-back diff pass, chunk count" : c == 'u' ? "upload of texture"
         : c == 'g' ? "GPU unswizzle of texture"
         : "?";
}

} // namespace

void device_fault_report() {
    if (!dev.device_fault || !vkGetDeviceFaultInfoEXT) {
        logf("vk: device fault: VK_EXT_device_fault not available");
        return;
    }
    VkDeviceFaultCountsEXT counts{VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT};
    if (const VkResult r = vkGetDeviceFaultInfoEXT(dev.device, &counts, nullptr); r != VK_SUCCESS) {
        logf("vk: device fault: no information (%d)", (int)r);
        return;
    }
    std::vector<VkDeviceFaultAddressInfoEXT> addrs(counts.addressInfoCount);
    std::vector<VkDeviceFaultVendorInfoEXT> vendor(counts.vendorInfoCount);
    VkDeviceFaultInfoEXT info{VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT};
    info.pAddressInfos = addrs.data(), info.pVendorInfos = vendor.data();
    counts.vendorBinarySize = 0;
    if (vkGetDeviceFaultInfoEXT(dev.device, &counts, &info) != VK_SUCCESS) return;
    logf("vk: device fault: %s", info.description);
    static const char* kinds[] = {"none", "read invalid", "write invalid", "execute invalid", "instruction pointer unknown",
                                  "instruction pointer invalid", "instruction pointer fault"};
    for (const auto& a : addrs)
        logf("vk:   %s at %#llx (precision %#llx)", (unsigned)a.addressType < 7 ? kinds[a.addressType] : "?",
             (unsigned long long)a.reportedAddress, (unsigned long long)a.addressPrecision);
    for (const auto& v : vendor)
        logf("vk:   vendor: %s (code %#llx, data %#llx)", v.description, (unsigned long long)v.vendorFaultCode,
             (unsigned long long)v.vendorFaultData);
}

void checkpoint_mark(VkCommandBuffer cmd, uint64_t key, char kind) {
    if (!checkpoints_on()) return;
    const uint32_t seq = ++checkpoint_n, i = (seq - 1) & 0xFFFF;
    checkpoints[i] = {key, texture_frame_no(), seq, kind};
    set_checkpoint(cmd, i, seq);
}

void buffer_markers_init() {
    if (!vkCmdWriteBufferMarkerAMD) return;
    const VkDeviceSize size = 8ull << 16;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer buffer{};
    if (vkCreateBuffer(dev.device, &bi, nullptr, &buffer) != VK_SUCCESS) return;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev.device, buffer, &req);
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t type = UINT32_MAX;
    for (int pass = 0; pass < 2 && type == UINT32_MAX; pass++)   // (system memory first: it outlasts a reset)
        for (uint32_t i = 0; i < dev.memory.memoryTypeCount && type == UINT32_MAX; i++) {
            const VkMemoryPropertyFlags f = dev.memory.memoryTypes[i].propertyFlags;
            if ((req.memoryTypeBits >> i & 1) && (f & want) == want && (pass || !(f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)))
                type = i;
        }
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = type;
    VkDeviceMemory memory{};
    void* words = nullptr;
    if (type == UINT32_MAX || vkAllocateMemory(dev.device, &ai, nullptr, &memory) != VK_SUCCESS) {
        vkDestroyBuffer(dev.device, buffer, nullptr);
        logf("vk: RX_VK_CHECKPOINTS: no host memory for the buffer markers");
        return;
    }
    vkBindBufferMemory(dev.device, buffer, memory, 0);
    if (vkMapMemory(dev.device, memory, 0, size, 0, &words) != VK_SUCCESS) {
        vkDestroyBuffer(dev.device, buffer, nullptr);
        vkFreeMemory(dev.device, memory, nullptr);
        return;
    }
    std::memset(words, 0, size);
    marker_buffer = buffer;
    marker_words = (volatile uint32_t*)words;
    logf("vk: RX_VK_CHECKPOINTS: VK_AMD_buffer_marker, a marker before each draw and dispatch (memory type %u)", type);
}

#ifdef __PROSPERO__
extern "C" void hos_ps5_klog_now(const char* fmt, ...);
#endif
namespace {
// (the markers the GPU reached whose earlier work never finished: the hang is in the work after the last marker that did)
void buffer_markers_report() {
    const uint32_t n = checkpoint_n.load(), first = n > 0xFFFF ? n - 0xFFFF : 1;
    uint32_t reached = 0, last_done = 0;
    std::vector<uint32_t> stuck;
    for (uint32_t s = first; s && s <= n; s++) {
        const uint32_t i = (s - 1) & 0xFFFF;
        const bool r = marker_words[2 * i] == s, d = marker_words[2 * i + 1] == s;
        reached += r;
        if (d) last_done = s;
        else if (r) stuck.push_back(s);
    }
    logf("vk: device lost: %u markers set, %u reached; the last whose earlier work all finished: %u", n, reached, last_done);
    const auto line = [](const char* what, uint32_t s) {
        const Checkpoint& k = checkpoints[(s - 1) & 0xFFFF];
        logf("vk:   %s: marker %u (%s %016llx, frame %llu)", what, s, checkpoint_kind(k.kind), (unsigned long long)k.prog,
             (unsigned long long)k.frame);
#ifdef __PROSPERO__
        // (straight to klog as well: the exit that follows can outrun standard error's pipe, klog_21)
        hos_ps5_klog_now("[ps5] gpu hang marker: %s: %u (%s %016llx, frame %llu)", what, s, checkpoint_kind(k.kind),
                         (unsigned long long)k.prog, (unsigned long long)k.frame);
#endif
    };
    for (uint32_t s = last_done > 6 ? last_done - 6 : 1; last_done && s < last_done; s++) line("finished before", s);
    // (from the last finished marker to the first reached one whose earlier work did not finish: what the GPU was running)
    const uint32_t start = last_done ? last_done : first;
    const uint32_t end = std::max(start, stuck.empty() ? start + 8 : std::min(stuck.front(), start + 16));
    for (uint32_t s = start; s && s <= end && s <= n; s++) line(s == last_done ? "RUNNING after" : "running", s);
    for (size_t j = 0; j < stuck.size() && j < 12; j++) line("reached, earlier work unfinished", stuck[j]);
}
} // namespace

void draw_records_log(uint64_t lo, uint64_t hi);
void checkpoints_report() {
    static bool done;
    if (done) return;
    done = true;
    if (env_on("RX_VK_FAULT_INFO")) device_fault_report();   // (now, while the process is still alive: the faulting address)
    {   // (RX_VK_FLASH_RECORD=<program,...>: those programs' last draws, sizes and all)
        const uint64_t f = texture_frame_no();
        draw_records_log(f > 6 ? f - 6 : 0, f);
    }
    // (checkpoints first: on NVIDIA vkGetDeviceFaultInfoEXT has not come back after a fault, which lost the report)
    // The host's crash/freeze records read this prefix (host/hos_report_prefixes.h); keep it stable.
    logf("vk: device lost: reading %s", dev.checkpoints ? "the checkpoints"
                                        : marker_words ? "the buffer markers"
                                                       : "the fault info (RX_VK_CHECKPOINTS=1 for markers)");
    struct FaultLast { ~FaultLast() { if ((!dev.checkpoints && !marker_words) || env_on("RX_VK_FAULT_INFO")) device_fault_report(); } } fault_last;
    const auto watched = [] {
        std::lock_guard lk(watch_mu);
        for (int i = 0; i < 40; i++)
            if (!watch_ring[(watch_at + i) % 40].empty()) logf("%s", watch_ring[(watch_at + i) % 40].c_str());
    };
    if (marker_words) {
        buffer_markers_report();
        watched();
        return;
    }
    if (!dev.checkpoints || !vkGetQueueCheckpointDataNV) return;
    uint32_t n = 0;
    vkGetQueueCheckpointDataNV(dev.queue, &n, nullptr);
    std::vector<VkCheckpointDataNV> cps(n, VkCheckpointDataNV{VK_STRUCTURE_TYPE_CHECKPOINT_DATA_NV});
    vkGetQueueCheckpointDataNV(dev.queue, &n, cps.data());
    logf("vk: device lost: %u checkpoints (%u markers set)", n, checkpoint_n.load());
    watched();
    for (const VkCheckpointDataNV& c : cps) {
        const uint32_t i = (uint32_t)(uintptr_t)c.pCheckpointMarker - 1;
        if (i >= (1u << 16)) continue;
        const Checkpoint& k = checkpoints[i];
        const auto kind = checkpoint_kind;
        logf("vk:   stage %#x: marker %u (%s %016llx, frame %llu)", (unsigned)c.stage, k.seq, kind(k.kind),
             (unsigned long long)k.prog, (unsigned long long)k.frame);
        // (the ones before it, for context)
        for (uint32_t b = 1; b <= 6; b++) {
            const Checkpoint& o = checkpoints[(i - b) & 0xFFFF];
            logf("vk:     before: %s %016llx", kind(o.kind), (unsigned long long)o.prog);
        }
        // (and the ones after it: what the GPU never reached)
        for (uint32_t b = 1; b <= 8; b++) {
            const Checkpoint& o = checkpoints[(i + b) & 0xFFFF];
            logf("vk:     after: marker %u %s %016llx, frame %llu", o.seq, kind(o.kind), (unsigned long long)o.prog, (unsigned long long)o.frame);
        }
    }
}

Texture* texture_live(uint64_t gpu, uint32_t id);   // (vk_texture.cpp: twin_carry)
namespace {

// ---- the open render pass ----
struct Pass {
    bool open = false;
    VkImageView color[8]{};
    VkImage block_image[8]{};
    bool has_block_images = false;
    Texture* tex[8]{};   // (RX_VK_DUMP: what the pass renders into, and the last program it drew with)
    uint32_t level[8]{}, layer[8]{};
    Texture* depth_tex = nullptr;
    uint32_t depth_level = 0, depth_layer = 0;
    uint64_t prog = 0;
    VkImageView depth = VK_NULL_HANDLE;
    VkImageLayout depth_layout = VK_IMAGE_LAYOUT_UNDEFINED;   // (DS1: the open pass's depth layout)
    int n = 0;
    uint32_t width = 0, height = 0;
    int draws = 0;           // (RX_VK_GPU_PROFILE: its draws, and its label's targets)
    uint32_t wm_or = 0, wm_n = 0;   // (RX_VK_PASS_TRACE: the colour write masks its draws set, target 0, and the targets)
    int clears = 0;          // (RX_VK_PASS_TRACE: its clears, and the first program it drew with)
    uint64_t first_prog = 0;
    VkFormat format0 = VK_FORMAT_UNDEFINED;
    std::vector<const Texture*> sampled;   // First six distinct samples for pass tracing only.
    uint16_t sampled_targets = 0;          // (colour i bit i, depth bit 8: targets earlier draws sampled)
    uint16_t written = 0;                  // (its targets written so far: colour i bit i, depth bit 8)
    uint64_t rt_serial = ~0ull;
};
TLS_OBJECT(pass, Pass)
thread_local bool work_since_barrier = false;   // (GPU work recorded since the last full barrier: a dispatch orders after it)
// what the command buffer has bound (draws skip what is already there): CmdBound, below, with the types it is made of
/// The descriptors the graphics bind point has: what they were built from
struct DescBound {
    bool valid = false;
    const Program* prog = nullptr;
    uint64_t bind = 0, reg = 0, ub = 0, dgen = 0;
    // (Descriptor reuse: the versions of the slots the last build resolved, the samplers' generation it saw, and whether it
    // sampled an unregistered slot; the same draw keeps its descriptors while none of those moved)
    std::vector<uint64_t> fp;
    bool fp_dummy = false;
    bool fp_on = false;   // (the last build recorded its handles: one made with the row off has none to check)
    uint64_t samp = 0, destroy = 0;
    bool depth_feedback = false;   // (DS1: built with its own depth target sampled in GENERAL)
    std::vector<const Texture*> texs;   // (2026-11-21: the textures it resolved, for the destroy ring)
    bool texs_fragile = true;
};
int64_t st_desc_slotgen_saves;   // (reuses the global registrations' generation check would have rebuilt for)
struct LastVb { VkBuffer b[16]; VkDeviceSize o[16], z[16], s[16]; };
// (the guest streams and index buffer already bound on this command buffer; a new recording drops them)
struct VertexSet {
    uint64_t stamp = 0;
    uint64_t addr[16]{};
    uint64_t size[16]{};
    uint32_t stride[16]{};
    bool on = false;
};
struct IndexBind {
    uint64_t buffer = 0, offset = 0;
    uint32_t type = 0;
    bool on = false;
};
int64_t st_desc_reused;

thread_local uint64_t targets_serial = ~0ull;   // (the state's render targets resolved once per NOP_SET_RT)
thread_local Targets cached_targets;

Targets targets(NvnState& s) {
    if (targets_serial == s.rt_serial) return cached_targets;
    ParLock lk;
    Targets at;
    at.n = std::clamp(s.rt.n, 0, 8);
    for (int i = 0; i < at.n; i++) {
        const nvn_tex* t = s.rt.color[i];
        Texture* tex = t ? texture_get(t, false) : nullptr;
        if (tex && !(tex->aspect & VK_IMAGE_ASPECT_COLOR_BIT)) tex = nullptr;
        if (!tex) continue;
        const nvn_view* v = s.rt.has_cview[i] ? &s.rt.cview[i] : nullptr;
        const auto [view, f, blocks] = texture_attachment(tex, t, v);
        if (!view) continue;
        at.color[i] = tex, at.color_view[i] = view, at.color_format[i] = f, at.color_view_nvn[i] = view_nvn_format(t, v);
        at.block_image[i] = blocks;
        at.has_block_images |= blocks != VK_NULL_HANDLE;
        const uint32_t level = image_level(tex, view_level(v));
        at.color_level[i] = level, at.color_layer[i] = v ? view_layer(v) : 0;
        uint32_t w = std::max(1u, tex->width >> level), h = std::max(1u, tex->height >> level);
        // (a raw view of a compressed target is one texel a block: its extent in blocks. The texels' 64 x 64 over the 16 x 16
        // view of OoT's noise volumes put the render area past the attachment)
        const auto bc = [](VkFormat x) { return x >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && x <= VK_FORMAT_BC7_SRGB_BLOCK; };
        if (bc(tex->format) && !bc(f)) w = (w + 3) / 4, h = (h + 3) / 4;
        at.width = at.width ? std::min(at.width, w) : w;
        at.height = at.height ? std::min(at.height, h) : h;
        at.samples = tex->samples;
    }
    // (a texture at two slots: the later one left unattached, as nxnative does for BotW's G-buffer)
    for (int i = 0; i < at.n; i++)
        for (int j = 0; j < i; j++)
            if (at.color_view[i] && at.color_view[i] == at.color_view[j]) {
                at.color[i] = nullptr, at.color_view[i] = VK_NULL_HANDLE, at.color_format[i] = VK_FORMAT_UNDEFINED, at.color_view_nvn[i] = 0;
                at.block_image[i] = VK_NULL_HANDLE;
                break;
            }
    while (at.n > 0 && !at.color[at.n - 1]) at.n--;   // (trailing empty targets)
    if (s.rt.depth) {
        Texture* tex = texture_get(s.rt.depth, false);
        if (tex && (tex->aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT))) {
            const nvn_view* v = s.rt.has_dview ? &s.rt.dview : nullptr;
            VkFormat f = VK_FORMAT_UNDEFINED;
            const VkImageView view = texture_view(tex, s.rt.depth, v, VK_IMAGE_VIEW_TYPE_2D, ViewUse::Attachment, &f);
            if (view) {
                at.depth = tex, at.depth_view = view, at.depth_format = tex->format;
                const uint32_t level = image_level(tex, view_level(v));
                at.depth_level = level, at.depth_layer = v ? view_layer(v) : 0;
                const uint32_t w = std::max(1u, tex->width >> level), h = std::max(1u, tex->height >> level);
                at.width = at.width ? std::min(at.width, w) : w;
                at.height = at.height ? std::min(at.height, h) : h;
                if (!at.n) at.samples = tex->samples;
                if (tex->rt_pct != 100 && !at.n) {
                    at.depth_pct = tex->rt_pct;
                } else if (tex->rt_pct != 100) {   // (not seen: the static shadow map is drawn with no colour target)
                    static int logged;
                    if (logged++ < 4)
                        logf("vk: depth target %#llx made at %u%% of the game's side drawn with %d colour target(s): its "
                             "draws are not scaled (RX_VK_SHADOW_MAP_SIZE=100: whole)", (unsigned long long)tex->gpu,
                             tex->rt_pct, at.n);
                }
            }
        }
    }
    targets_serial = s.rt_serial;
    at.rt_serial = s.rt_serial;
    cached_targets = at;
    return at;
}

/// A draw with no target at all (a fragment shader that only writes storage): the pass is the viewport's area
Targets bare_targets(const NvnState& s, Targets at) {
    if (at.n || at.depth || at.width) return at;
    at.width = (uint32_t)std::max(1.0f, s.viewport[0][0] + s.viewport[0][2]);
    at.height = (uint32_t)std::max(1.0f, s.viewport[0][1] + s.viewport[0][3]);
    at.width = std::min(at.width, 16384u), at.height = std::min(at.height, 16384u);
    at.rt_serial = ~0ull;
    return at;
}

/// Whether the targets of a draw kept a picture from an earlier frame (a draw left out of them shows for one frame)
// (2026-11-30, SS2: the Kakariko building's shadow, gone up close, "sometimes fine after a save made next to it, wrong after
// walking there or running around first". The game draws its static shadow maps (the 12288 D16 one and a 4096 D16 one, no
// colour target) once, at the area's load, over more than one frame, and samples them for the rest of the stay (24.log: both
// "drawn at 3941", sampled 2400 frames later). A draw on a target first drawn an earlier frame may be left out while its
// shader or pipeline is still being made: here that is a building's caster missing from the map until the next area load,
// its wall lit up close, by chance of which pipelines were ready. Draws into those maps are never left out: they wait (a
// loading screen's time). RX_VK_STATIC_MAP_WAIT=0: as before)
static bool static_map_target(const Targets& at) {
    static const bool on = !getenv("RX_VK_STATIC_MAP_WAIT") || atoi(getenv("RX_VK_STATIC_MAP_WAIT")) != 0;
    if (!on || at.n || !at.depth) return false;
    const Texture& t = *at.depth;
    if (t.nvn_format != 0x32 || t.width != t.height || t.width < 4096 || t.levels != 1 || t.layers != 1) return false;
    static std::atomic<int> told{0};
    if (!told.exchange(1))
        logf("vk: draws into a static shadow map (%ux%u D16) wait for their shaders and pipelines, never left out (SS2; "
             "RX_VK_STATIC_MAP_WAIT=0: as before)", t.width, t.height);
    return true;
}
bool targets_persistent(const Targets& at) {
    if (static_map_target(at)) return false;   // (SS2)
    const uint64_t now = texture_frame_no();
    for (int i = 0; i < at.n; i++)
        if (at.color[i] && at.color[i]->first_render_frame && at.color[i]->first_render_frame < now) return true;
    return at.depth && at.depth->first_render_frame && at.depth->first_render_frame < now;
}

/// (2026-11-21, base PS5: the sky's clouds gone for a frame, a few times a second while the frame rate varies) The game keeps
/// its cloud map in two 512x512 RGBA16F targets and updates only its red and green each frame (program f0d02bf1511e778c, 3
/// draws, write mask 3); the blue and alpha, and the rest of the picture, are what the target already holds. Which of the
/// two it updates and samples follows a count that at our frame rates moves by two most frames: the game stays on one target
/// for seconds, then a frame on the other one, then back (klog_64: every flash frame, 16 of 16, was a frame on the other
/// target; the passes otherwise the same). That other target holds what was drawn into it seconds before, or nothing, and
/// the clouds came out empty. At the console's rate, a frame a target, the other one is always the frame before. So when
/// one of these programs draws first into a target its earlier draw did not use the frame before, while its last target
/// of the same shape was drawn then, that target is copied into this one first: the frame before, as on the console.
/// RX_VK_TWIN_CARRY=0: off; =<hex key>[,<hex key>...]: those programs in place of the cloud map's
void twin_carry(VkCommandBuffer cmd, uint64_t prog, const Targets& at) {
    static const std::vector<uint64_t> progs = [] {
        std::vector<uint64_t> v;
        const char* e = getenv("RX_VK_TWIN_CARRY");
        // (off by default since klog_66: the game alternates the two targets every frame, so the premise did not hold)
        if (!e || !*e || !strcmp(e, "0")) return v;
        for (const char* q = e; *q;) {
            char* end;
            const uint64_t k = strtoull(q, &end, 16);
            if (end == q) break;
            if (k) v.push_back(k);
            q = *end ? end + 1 : end;
        }
        logf("vk: twin targets carried over (RX_VK_TWIN_CARRY): %zu program(s), first %016llx", v.size(),
             (unsigned long long)(v.empty() ? 0 : v[0]));
        return v;
    }();
    if (progs.empty() || std::find(progs.begin(), progs.end(), prog) == progs.end()) return;
    {   // (its first draws seen, with their targets: whether this path is reached at all)
        static std::atomic<int> seen{0};
        if (seen.fetch_add(1, std::memory_order_relaxed) < 3)
            logf("vk: twin carry: program %016llx draws into %d colour target(s)%s, first #%u %#llx", (unsigned long long)prog, at.n,
                 at.depth ? " and a depth target" : "", at.color[0] ? at.color[0]->id : 0,
                 (unsigned long long)(at.color[0] ? at.color[0]->gpu : 0));
    }
    if (at.n != 1 || at.depth || !at.color[0]) return;
    Texture* t = at.color[0];
    struct Last { uint64_t gpu = 0; uint32_t id = 0; };
    static std::mutex mu;
    static std::unordered_map<uint64_t, Last> last;   // (program -> the target its last draw used)
    std::lock_guard lk(mu);
    Last& l = last[prog];
    const uint64_t now = texture_frame_no();
    if (l.id && l.id != t->id && t->image) {
        ParLock pl(true);
        Texture* o = texture_live(l.gpu, l.id);
        const bool ok = o && o != t && o->image && o->last_written + 1 >= now && o->width == t->width && o->height == t->height &&
                        o->format == t->format && o->aspect == t->aspect && o->layers == t->layers && o->samples == t->samples;
        {   // (the first switches between targets, carried or not, and why: klog_65 showed none carried)
            static std::atomic<int> told{0};
            if (told.fetch_add(1, std::memory_order_relaxed) < 30)
                logf("vk: twin switch (program %016llx, frame %llu): to #%u %#llx %ux%u fmt %d written at %llu, from #%u %#llx %s%s",
                     (unsigned long long)prog, (unsigned long long)now, t->id, (unsigned long long)t->gpu, t->width, t->height,
                     (int)t->format, (unsigned long long)t->last_written, l.id, (unsigned long long)l.gpu,
                     o ? "found" : "gone", ok ? ": carried" : o ? ": not carried (shape, format or not drawn the frame before)" : "");
        }
        if (ok) {
            end_pass(cmd);
            full_barrier(cmd, "barrier (before a twin target's copy)");
            VkImageCopy r{};
            r.srcSubresource = r.dstSubresource = {t->aspect, 0, 0, t->layers};
            r.extent = {t->width, t->height, 1};
            const VkImageLayout tw_src = o == t ? VK_IMAGE_LAYOUT_GENERAL : ds_layout(o, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);   // (DS1)
            const VkImageLayout tw_dst = o == t ? VK_IMAGE_LAYOUT_GENERAL : ds_layout(t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            texture_transition_layout(cmd, o, tw_src);
            texture_transition_layout(cmd, t, tw_dst);
            vkCmdCopyImage(cmd, o->image, tw_src, t->image, tw_dst, 1, &r);
            full_barrier(cmd, "barrier (after a twin target's copy)");
            o->last_value = std::max(o->last_value, rec_value);
            static std::atomic<int64_t> n{0};
            const int64_t k = ++n;
            if (k <= 20 || k % 200 == 0)
                logf("vk: twin target #%u %#llx %ux%u took #%u %#llx's picture of the frame before (program %016llx, frame %llu; "
                     "%lld so far)", t->id, (unsigned long long)t->gpu, t->width, t->height, o->id, (unsigned long long)o->gpu,
                     (unsigned long long)prog, (unsigned long long)now, (long long)k);
        }
    }
    l.gpu = t->gpu, l.id = t->id;
}

/// (DS1) The layout a pass opens its depth target in: GENERAL where a draw samples what it writes (rule 5's self-feedback),
/// READ_ONLY where it is only sampled or only tested (in a pass already open read-only), ATTACHMENT_OPTIMAL otherwise.
/// GENERAL always with the switch off
VkImageLayout depth_attachment_layout(bool samples_depth, bool writes_depth, bool open_read_only) {
    if (!texture_ds_layouts()) return VK_IMAGE_LAYOUT_GENERAL;
    if (samples_depth && writes_depth) return VK_IMAGE_LAYOUT_GENERAL;
    if (samples_depth || (!writes_depth && open_read_only)) return VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    return VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
}

void begin_pass(VkCommandBuffer cmd, const Targets& at, VkImageAspectFlags depth_clear_aspect = 0,
                VkClearDepthStencilValue depth_clear_val = VkClearDepthStencilValue()) {
    Pass& ps = pass();   // (once: the accessor is a call and a thread-local read at each use. The same object for the thread's life: draw_begin_recording resets it in place)
    bool same = false;
    if (cmd_fast_on() && ps.open && ps.rt_serial != ~0ull && ps.rt_serial == at.rt_serial) {
        same = (!at.depth || ps.depth_layout == at.depth_layout) && !depth_clear_aspect;
    } else {
        same = ps.open && ps.depth == at.depth_view && (!at.depth || ps.depth_layout == at.depth_layout) &&
               ps.n == at.n && ps.width == at.width && ps.height == at.height && !depth_clear_aspect;
        for (int i = 0; i < at.n && same; i++) same = ps.color[i] == at.color_view[i];
    }
    if (same) return;
    end_pass(cmd);
    if (at.has_block_images) {
        full_barrier(cmd, "barrier (before BC slice loads)");
        for (int i = 0; i < at.n; i++)
            if (at.block_image[i])
                copy_block_attachment(cmd, *at.color[i], at.block_image[i], at.color_level[i], at.color_layer[i], true);
        full_barrier(cmd, "barrier (after BC slice loads)");
    } else {
        pass_start_barrier(cmd);   // (what the pass before wrote, and the transfers before it: vk_texture.cpp)
    }
    if (at.depth) {   // (DS1: nothing with the switch off)
        const bool discard = depth_clear_aspect && depth_clear_aspect == at.depth->aspect && at.depth->levels == 1 &&
                             at.depth->layers == 1 && at.width == at.depth->width && at.height == at.depth->height;
        texture_transition_layout(cmd, at.depth, at.depth_layout, discard);
    }
    work_since_barrier = true;
    VkRenderingAttachmentInfo ca[8]{};
    bool marks = !texture_marked(at.depth);
    for (int i = 0; i < at.n && !marks; i++) marks = !texture_marked(at.color[i]);
    ParLock lk(marks);
    for (int i = 0; i < at.n; i++) {
        ca[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca[i].imageView = at.color_view[i];
        ca[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        ca[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        ca[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ps.color[i] = at.color_view[i];
        ps.block_image[i] = at.block_image[i];
        ps.tex[i] = at.color[i], ps.level[i] = at.color_level[i], ps.layer[i] = at.color_layer[i];
        texture_written(at.color[i], "a pass's colour target");
        texture_rendered(at.color[i]);
    }
    for (int i = at.n; i < 8; i++) ps.color[i] = VK_NULL_HANDLE;
    VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    VkRenderingAttachmentInfo sa{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    if (at.depth) {
        const bool ro = at.depth_layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;   // (DS1: never with the switch off)
        da.imageView = at.depth_view;
        da.imageLayout = at.depth_layout;
        da.loadOp = (depth_clear_aspect & VK_IMAGE_ASPECT_DEPTH_BIT) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        da.storeOp = ro ? VK_ATTACHMENT_STORE_OP_NONE : VK_ATTACHMENT_STORE_OP_STORE;
        da.clearValue.depthStencil = depth_clear_val;
        sa = da;
        sa.loadOp = (depth_clear_aspect & VK_IMAGE_ASPECT_STENCIL_BIT) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        if (!ro) texture_written(at.depth, "a pass's depth target");
        texture_rendered(at.depth);
    }
    ps.depth = at.depth_view;
    ps.depth_layout = at.depth ? at.depth_layout : VK_IMAGE_LAYOUT_UNDEFINED;
    ps.has_block_images = at.has_block_images;
    ps.depth_tex = at.depth, ps.depth_level = at.depth_level, ps.depth_layer = at.depth_layer;
    ps.n = at.n, ps.width = at.width, ps.height = at.height;
    ps.rt_serial = at.rt_serial;
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, {at.width, at.height}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = (uint32_t)at.n;
    ri.pColorAttachments = ca;
    if (at.depth && depth_aspect(at.depth_format)) ri.pDepthAttachment = &da;
    if (at.depth && has_stencil(at.depth_format)) ri.pStencilAttachment = &sa;
    gprof_begin(cmd);
    ps.draws = 0, ps.format0 = at.n ? at.color_format[0] : at.depth_format;
    ps.wm_or = 0, ps.wm_n = 0;
    ps.clears = 0, ps.first_prog = 0;
    ps.sampled.clear(), ps.sampled_targets = 0, ps.written = 0;
    vkCmdBeginRendering(cmd, &ri);
    ps.open = true;
    st_passes++;
}

/// The dynamic state a draw sets, compared with what the command buffer has (only what changed is set again: most
/// draws repeat their neighbours' state, and these calls were a third of the replay's command time)
struct DynState {
    VkViewport vp;
    VkRect2D sc;
    float blend[4];
    uint32_t sref[2], scmp[2], swm[2];
    float bias[3];
    VkBool32 bias_en;
    VkCullModeFlags cull;
    VkFrontFace front;
    VkPrimitiveTopology topo;
    VkBool32 restart, dt, dw, st, discard, clamp, a2c;
    VkCompareOp dop;
    VkStencilOp sops[2][3];
    VkCompareOp scmpop[2];
    VkPolygonMode poly;
    int n;
    VkBool32 en[8];
    VkColorBlendEquationEXT eq[8];
    VkColorComponentFlags wm[8];
};
// (cb: the thread's CmdBound, in dynamic_state)
#define DYN_CHANGED(f) ((!cb.dyn_valid || std::memcmp(&d.f, &cb.dyn.f, sizeof d.f)) && (FINE_X(FC_DYN_CALLS, 1), true))

constexpr int kDynF = 13, kDynU = 35;
struct DynFast {
    bool on = false;
    float fp[kDynF]{};
    uint32_t up[kDynU]{};
    uint8_t raw[160]{};
    int nb = 0;
    uint32_t wm0 = 0, wm_n = 0;
};
/// What this thread's command buffer has bound, which the next draw does not bind or set again: the pipeline, the vertex
/// streams, the index buffer, the dynamic state and the graphics descriptors. One object a recording thread (bound()), so
/// that what forgets it is one call. (The pushed descriptors' words are pushed(), forgotten by descriptors_disturbed(), which
/// the other files call; the buffers kept_vb resolved are no binding and last a submission.)
struct CmdBound {
    VkPipeline pipeline = VK_NULL_HANDLE;
    LastVb vb{};
    bool vb_valid = false;
    VertexSet vertex_set;   // (the guest streams bound: a draw with the same ones looks no buffer up)
    IndexBind ib;
    DynState dyn{};
    bool dyn_valid = false;
    DynFast dyn_fast;       // (the inputs dyn was made from; read only while dyn_valid)
    DescBound desc;
    VkPipelineLayout push_layout = VK_NULL_HANDLE;
    VkShaderStageFlags push_stages = 0;
    uint8_t push_data[kPushSize]{};
    bool push_valid = false;
    uint32_t push_epoch = 0;   // (Longshot #2949 port: g_push_epoch at the last push of ours)
    /// Commands recorded by something else bound a pipeline and set state of their own, but no index buffer (a masked
    /// clear): the next draw binds its pipeline, vertex streams and descriptors and sets its dynamic state again
    void reset_keeping_index() {
        dyn_valid = false, desc.valid = false, vb_valid = false, pipeline = VK_NULL_HANDLE;
        push_valid = false, push_layout = VK_NULL_HANDLE, push_stages = 0;
        vertex_set.on = false;   // (the next draw binds its vertex streams again, as vb_valid above asks)
    }
    /// A new command buffer, or commands recorded by something else that may have bound anything (an upscaler's stand-in):
    /// nothing is known to be bound
    void reset() {
        reset_keeping_index();
        ib.on = false;
    }
};
TLS_OBJECT(bound, CmdBound)
thread_local uint64_t fallback_payload_address = 0, fallback_records_address = 0;   // (the draw's fallback buffers)
thread_local uint64_t fallback_indirect_input = 0;

void push_constants(VkCommandBuffer cmd, const Program& p, const Targets* at, uint32_t fallback_first = 0) {
    checkpoint(cmd, p, at ? 'd' : 'c');
    {   // (frame overlap, vk_replay.cpp: each draw and dispatch counted here, where every one comes by whatever it pushes.
        // A dispatch, the mesh fallback's compute stages, and a draw whose program follows pointers through the page table
        // (a pool never bound has no mirror there) read the game's memory at the GPU's time as far as the replay knows)
        bool follows = !at;
        if (at && p.uses_push)
            for (const Stage& st : p.stages) follows |= st.info.uses_global_memory;
        frame_overlap_op(follows);
    }
    if (!p.uses_push) return;   // (most programs read none: a push a draw was ~5% of the replay's commands)
    uint8_t data[kPushSize]{};
    const float one = 1.0f;
    std::memcpy(data + Shader::Backend::SPIRV::RESCALING_LAYOUT_DOWN_FACTOR_OFFSET, &one, 4);
    {   // (guest memory's page table, for the pointers compute, task and mesh stages follow)
        static const uint64_t pages = memory_guest_pages();
        std::memcpy(data + Shader::Backend::SPIRV::GUEST_PAGES_PUSH_OFFSET, &pages, 8);
    }
    if (p.fallback_task) {
        std::memcpy(data + Shader::Backend::SPIRV::MESH_FIRST_PUSH_OFFSET, &fallback_first, sizeof fallback_first);
    } else if (at && mesh_args_ready()) {   // (a task program's firsts: entry 0's 0 until its draw says otherwise, never address 0)
        const uint64_t firsts = mesh_args_address + 12;
        std::memcpy(data + Shader::Backend::SPIRV::MESH_FIRST_PUSH_OFFSET, &firsts, 8);
    }
    if (p.fallback) {   // (the fallback's records and payloads, pushed as addresses)
        std::memcpy(data + Shader::Backend::SPIRV::MESH_FALLBACK_PAYLOAD_PUSH_OFFSET, &fallback_payload_address, 8);
        std::memcpy(data + Shader::Backend::SPIRV::MESH_FALLBACK_RECORDS_PUSH_OFFSET, &fallback_records_address, 8);
        std::memcpy(data + Shader::Backend::SPIRV::MESH_FALLBACK_INDIRECT_INPUT_PUSH_OFFSET, &fallback_indirect_input, 8);
    }
    if (p.uses_render_area && at) {
        // (at the block's own offset, 0, as Eden pushes it: the SPIR-V back end declares RenderAreaInfo at offset 0,
        // over the rescaling words. Placed after RescalingLayout, the shaders read zeros: every full-screen pass
        // that takes its texel size from it (SMAA's edges, weights and blending) sampled at infinity, and the
        // title's SMAA flagged 94% of the picture as edges: the red and streaked frames)
        const float ra[4] = {(float)at->width, (float)at->height, 0.0f, 0.0f};
        std::memcpy(data + Shader::Backend::SPIRV::RENDERAREA_LAYOUT_OFFSET, ra, sizeof ra);
    }
    CmdBound& cb = bound();
    if (cmd_fast_on() && cb.push_valid && cb.push_epoch == g_push_epoch && cb.push_layout == p.layout &&
        cb.push_stages == p.push_stages && std::memcmp(cb.push_data, data, kPushSize) == 0)
        return;
    FINE_N(FC_PUSHC, 1);
    vkCmdPushConstants(cmd, p.layout, p.push_stages, 0, kPushSize, data);
    if (cmd_fast_on()) {
        cb.push_layout = p.layout;
        cb.push_stages = p.push_stages;
        std::memcpy(cb.push_data, data, kPushSize);
        cb.push_valid = true;
        cb.push_epoch = g_push_epoch;   // (after this push's count: another push since makes it stale)
    } else {
        cb.push_valid = false;
    }
}
/// (Descriptor reuse) Whether every slot the last build resolved still holds what it did: no registration since touched a
/// slot this draw samples, so its descriptors stand through the streaming's churn. A build that sampled an unregistered slot
/// keeps the old check: a registration is the only thing that could make such a handle resolve, and no slot version moved.
bool desc_slots_kept(const DescBound& k, uint64_t reg_gen) {
    if (k.samp != sampler_registrations_generation()) return false;
    if (!desc_textures_kept(k.texs, k.texs_fragile, k.destroy, texture_destroy_generation())) return false;   // (an eviction sweep: destroy_later retires the
    if (k.fp_dummy && k.reg != reg_gen) return false;      // (views without bumping any slot, so they alone stay silent)
    for (const uint64_t e : k.fp)
        if (texture_slot_version((int)(e & 0xFFFFF)) != (uint32_t)(e >> 20)) return false;
    return true;
}
/// wm_sig: what the draw's program makes of the write masks (program_wm_sig)
int dyn_pack(const NvnState& s, const Targets& at, VkPrimitiveTopology topo, bool mesh, bool fallback, uint64_t wm_sig, float* fp, uint32_t* up,
             uint8_t* raw) {
    fp[0] = s.viewport[0][0], fp[1] = s.viewport[0][1], fp[2] = s.viewport[0][2], fp[3] = s.viewport[0][3];
    fp[4] = s.depth_near, fp[5] = s.depth_far;
    std::memcpy(fp + 6, s.blend_color, sizeof s.blend_color);
    fp[10] = s.poly_offset[0], fp[11] = s.poly_offset[1], fp[12] = s.poly_offset[2];
    up[0] = (uint32_t)s.scissor[0], up[1] = (uint32_t)s.scissor[1], up[2] = (uint32_t)s.scissor[2], up[3] = (uint32_t)s.scissor[3];
    up[4] = s.stencil_ref[0], up[5] = s.stencil_ref[1];
    up[6] = s.stencil_value_mask[0], up[7] = s.stencil_value_mask[1];
    up[8] = s.stencil_mask[0], up[9] = s.stencil_mask[1];
    up[10] = at.width, up[11] = at.height, up[12] = (uint32_t)at.n, up[13] = (uint32_t)at.depth_format;
    up[14] = (at.depth != nullptr ? 1u : 0u) | at.depth_pct << 1;   // (the scale of the game's viewport and scissor too)
    up[15] = (uint32_t)s.color.blend_en, up[16] = s.chmask.mask;
    up[17] = (uint32_t)topo, up[18] = (mesh ? 1u : 0u) | (fallback ? 2u : 0u);
    up[19] = s.restart ? 1u : 0u, up[20] = s.raster_discard ? 1u : 0u, up[21] = s.depth_clamp ? 1u : 0u, up[22] = s.ms.a2c ? 1u : 0u;
    up[23] = (uint32_t)s.poly.cull, up[24] = (uint32_t)s.poly.front, up[25] = (uint32_t)s.poly.mode, up[26] = (uint32_t)s.poly.offset_en;
    for (int i = 0; i < 8; i++) up[27 + i] = (uint32_t)at.color_format[i];
    static_assert(sizeof(s.ds) + sizeof(s.blend) + 8 <= 160);
    int atb = 0;
    std::memcpy(raw + atb, &s.ds, sizeof s.ds);
    atb += (int)sizeof s.ds;
    std::memcpy(raw + atb, s.blend, sizeof s.blend);
    atb += (int)sizeof s.blend;
    // (longshot) what the program makes of the write masks, not the program: draws change program far more often than they change that,
    // and each program change worked the whole state out again)
    std::memcpy(raw + atb, &wm_sig, 8);
    return atb + 8;
}

/// p: the draw's program, for its dynamic write masks
void dynamic_state(VkCommandBuffer cmd, const NvnState& s, const Targets& at, VkPrimitiveTopology topo, bool mesh, const Program& p) {
    Pass& ps = pass();   // (once: the accessor is a call and a thread-local read at each use. The same object for the thread's life: draw_begin_recording resets it in place)
    CmdBound& cb = bound();   // (once, as the pass)
    float df[kDynF];
    uint32_t du[kDynU];
    uint8_t db[160];
    const int nb = dyn_pack(s, at, topo, mesh, p.fallback, program_wm_sig(p), df, du, db);
    if (!dump_on() && cb.dyn_valid && cb.dyn_fast.on && cb.dyn_fast.nb == nb &&
        dyn_same(df, kDynF, du, kDynU, db, nb, cb.dyn_fast.fp, cb.dyn_fast.up, cb.dyn_fast.raw)) {
        ps.wm_or |= cb.dyn_fast.wm0, ps.wm_n = cb.dyn_fast.wm_n;   // (the pass trace still sees the masks)
        FINE_N(FC_DYN_FAST, 1);
        return;
    }
    FINE_N(FC_DYN_FULL, 1);
    DynState d;
    std::memset(&d, 0, sizeof d);   // (padding compared too)
    // (RX_VK_FOOTPRINT=<key>,...: those programs' draws write depth wherever they rasterize, both faces, whatever is
    // there already: with RX_VK_DUMP_EACH, each one's footprint (diagnostics))
    static const std::vector<uint64_t> footprint = [] {
        std::vector<uint64_t> v;
        for (const char* q = getenv("RX_VK_FOOTPRINT"); q && *q;) {
            char* end;
            const uint64_t k = strtoull(q, &end, 16);
            if (end == q) break;
            v.push_back(k);
            q = *end ? end + 1 : end;
        }
        return v;
    }();
    const bool fp = dump_on() && at.depth && depth_aspect(at.depth_format) && !footprint.empty() &&
                    std::find(footprint.begin(), footprint.end(), p.key) != footprint.end();
    // the viewport upside down (negative height): NVN's NDC has +y up, Vulkan's down
    float vx = s.viewport[0][0], vy = s.viewport[0][1], vw = s.viewport[0][2], vh = s.viewport[0][3];
    if (vw == 0.0f && vh == 0.0f) {
        vx = 0, vy = 0, vw = (float)at.width, vh = (float)at.height;
    } else if (at.depth_pct != 100) {   // (issue 1295: the game's texels of the full image, in the smaller one)
        float v[4] = {vx, vy, vw, vh};
        static_shadow_map::scale_viewport(v, at.depth_pct);
        vx = v[0], vy = v[1], vw = v[2], vh = v[3];
    }
    d.vp = {vx, vy + vh, vw, -vh, std::clamp(s.depth_near, 0.0f, 1.0f), std::clamp(s.depth_far, 0.0f, 1.0f)};
    d.sc = {{0, 0}, {at.width, at.height}};
    if (s.scissor[2] > 0 && s.scissor[3] > 0) {
        const auto q = static_shadow_map::scale_rect(s.scissor[0], s.scissor[1], s.scissor[2], s.scissor[3], at.depth_pct);
        const int32_t x0 = std::max(0, q.x), y0 = std::max(0, q.y);
        const int32_t x1 = (int32_t)std::min<int64_t>((int64_t)q.x + q.w, (int64_t)at.width);
        const int32_t y1 = (int32_t)std::min<int64_t>((int64_t)q.y + q.h, (int64_t)at.height);
        d.sc = {{x0, y0}, {(uint32_t)std::max(0, x1 - x0), (uint32_t)std::max(0, y1 - y0)}};
    }
    std::memcpy(d.blend, s.blend_color, sizeof d.blend);
    for (int f = 0; f < 2; f++)
        d.sref[f] = s.stencil_ref[f] & 0xFF, d.scmp[f] = s.stencil_value_mask[f] & 0xFF, d.swm[f] = s.stencil_mask[f] & 0xFF;
    d.bias[0] = s.poly_offset[1], d.bias[1] = s.poly_offset[2], d.bias[2] = s.poly_offset[0];
    d.bias_en = s.poly.offset_en != 0;
    {   // (longshot) The characters' own shadow maps (square, depth only, 768 and less; 1e26755d projects them on the screen): their
        // stored depth is moved away from the light, or they shadow themselves whole: Link and the ferns black in the shade, while
        // the ground behind them keeps their shadow. RX_VK_SHADOW_BIAS=<units>,<slope>; 0: as the game asks
        // (read once, thread-safely: parallel recording threads reach here at once)
        static float units = 250000.0f, slope = 0.0f;
        static const bool bias_read = [] {
            if (const char* e = getenv("RX_VK_SHADOW_BIAS")) sscanf(e, "%f,%f", &units, &slope);
            return true;
        }();
        (void)bias_read;
        if (units > 0 && at.n == 0 && at.width == at.height && at.width <= 768 && at.depth) {
            d.bias[0] += units, d.bias[2] += slope;
            d.bias_en = true;
        }
        // (amd-fix, 11-07) the sun's shadow cascades (square, depth only, past 768): RX_VK_CASCADE_BIAS=<units>,<slope> added;
        // RX_VK_LOG_CASCADE_BIAS=1: what the game asks for them
        if (at.n == 0 && at.width == at.height && at.width > 768 && at.depth) {
            static float cu = 0, cs = 0;
            static const bool parsed = [] {
                if (const char* e = getenv("RX_VK_CASCADE_BIAS")) sscanf(e, "%f,%f", &cu, &cs);
                return true;
            }();
            (void)parsed;
            static const bool log_on = env_on("RX_VK_LOG_CASCADE_BIAS");
            static int logged;
            if (log_on && logged < 40) {
                logged++;
                logf("vk: cascade %ux%u bias: enabled %d units %g clamp %g slope %g", at.width, at.height, (int)d.bias_en,
                     d.bias[0], d.bias[1], d.bias[2]);
            }
            if (cu != 0 || cs != 0) d.bias[0] += cu, d.bias[2] += cs, d.bias_en = true;
        }
    }
    d.cull = sw().no_cull ? VK_CULL_MODE_NONE
           : s.poly.cull == NVN_FACE_FRONT ? VK_CULL_MODE_FRONT_BIT
           : s.poly.cull == NVN_FACE_BACK ? VK_CULL_MODE_BACK_BIT
           : s.poly.cull == NVN_FACE_FRONT_AND_BACK ? VK_CULL_MODE_FRONT_AND_BACK : VK_CULL_MODE_NONE;
    // The viewport is flipped (negative height), which reverses the screen-space winding, so NVN's front face maps
    // straight across: telling Vulkan the opposite is what culled every triangle (the frame was black).
    d.front = s.poly.front == NVN_FRONT_FACE_CCW ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
    if (fp) d.cull = VK_CULL_MODE_NONE;
    d.topo = mesh ? VK_PRIMITIVE_TOPOLOGY_MAX_ENUM : topo;
    d.restart = !mesh && s.restart && topo != VK_PRIMITIVE_TOPOLOGY_POINT_LIST && topo != VK_PRIMITIVE_TOPOLOGY_LINE_LIST &&
                topo != VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST && topo != VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
    const bool depth = at.depth && depth_aspect(at.depth_format);
    const bool stencil = at.depth && has_stencil(at.depth_format);
    d.dt = !sw().no_depth && depth && s.ds.dt;
    d.dw = !sw().no_depth && depth && s.ds.dw;
    d.dop = compare_op(s.ds.df);
    if (fp) d.dt = true, d.dw = true, d.dop = VK_COMPARE_OP_ALWAYS;
    {   // (longshot) A colour pass after a depth pass tests EQUAL against what another program wrote. Intel's compiler does not give two
        // programs the same position to the last bit, and the ground came out in holes: the sky through them, a white forest.
        // A small margin towards the camera instead. RX_VK_EQ_BIAS=<units>, 0: as the game asks.
        static const float eq_bias = getenv("RX_VK_EQ_BIAS") ? (float)atof(getenv("RX_VK_EQ_BIAS")) : dev.props.vendorID == 0x8086 ? 64.0f : 0.0f;
        if (eq_bias > 0 && d.dt && !d.dw && d.dop == VK_COMPARE_OP_EQUAL) {
            bool blends = false;
            for (int i = 0; i < at.n && !blends; i++) {
                const nvn_blend_st& b = s.blend[i];
                blends = (s.color.blend_en >> i & 1) && at.color_format[i] && target_write_mask(p, s, i) &&
                         (blend_factor(b.src_rgb) != VK_BLEND_FACTOR_ONE || blend_factor(b.dst_rgb) != VK_BLEND_FACTOR_ZERO);
            }
            if (!blends) {
                d.dop = VK_COMPARE_OP_LESS_OR_EQUAL;
                d.bias_en = VK_TRUE;
                d.bias[0] = -eq_bias, d.bias[1] = 0.0f, d.bias[2] = 0.0f;
            }
        }
    }
    {   // (PS5 / RDNA2 mesh-fallback foliage) Compute-fallback mesh stages cannot mark gl_Position Invariant, so
        // depth-prepass (6afe/a6a6) vs colour-pass (d905/739a) FP reassociation can push z_colour a few ULPs past
        // z_depth. Foliage colour passes test LESS_OR_EQUAL (dop3), so RX_VK_EQ_BIAS never applies to them and failed
        // grass blades leave the bright cyan/white sky behind them. Apply a small negative depth bias ONLY on
        // non-blended mesh-fallback depth-read LEQUAL/EQUAL colour draws (leaving non-fallback geometry like Link's
        // hair untouched). RX_VK_FB_LEQ_BIAS=<units>[,<slope>] (default 16 on mesh_fallback, 0: off).
        static float fb_units = 0.0f, fb_slope = 0.0f;
        static const bool fb_bias_read = [] {
            // (2026-12-10: off by default. It also turned the flowers' and leaf cards' EQUAL colour passes into LEQUAL, so
            // their see-through texels, nearer than what is behind them, drew: solid flower and leaf cards, halos round tree
            // crowns. The Lon Lon grass was the records area (emit_spirv.h), not depth precision. =<units> still turns it on)
            fb_units = 0.0f;
            if (const char* e = getenv("RX_VK_FB_LEQ_BIAS")) {
                fb_units = 0.0f;
                fb_slope = 0.0f;
                sscanf(e, "%f,%f", &fb_units, &fb_slope);
            }
            if (fb_units > 0.0f || fb_slope > 0.0f)
                logf("vk: mesh fallback LEQUAL depth bias: -%g units, -%g slope (RX_VK_FB_LEQ_BIAS=0: off)", fb_units, fb_slope);
            return true;
        }();
        (void)fb_bias_read;
        if ((fb_units > 0.0f || fb_slope > 0.0f) && p.fallback && d.dt && !d.dw &&
            (d.dop == VK_COMPARE_OP_LESS_OR_EQUAL || d.dop == VK_COMPARE_OP_EQUAL)) {
            bool blends = false;
            for (int i = 0; i < at.n && !blends; i++) {
                const nvn_blend_st& b = s.blend[i];
                blends = (s.color.blend_en >> i & 1) && at.color_format[i] && target_write_mask(p, s, i) &&
                         (blend_factor(b.src_rgb) != VK_BLEND_FACTOR_ONE || blend_factor(b.dst_rgb) != VK_BLEND_FACTOR_ZERO);
            }
            if (!blends) {
                d.dop = VK_COMPARE_OP_LESS_OR_EQUAL;
                d.bias_en = VK_TRUE;
                d.bias[0] -= fb_units;
                d.bias[2] -= fb_slope;
            }
        }
    }
    d.st = stencil && s.ds.st;
    d.sops[0][0] = stencil_op(s.ds.fail_f), d.sops[0][1] = stencil_op(s.ds.zpass_f), d.sops[0][2] = stencil_op(s.ds.zfail_f);
    d.sops[1][0] = stencil_op(s.ds.fail_b), d.sops[1][1] = stencil_op(s.ds.zpass_b), d.sops[1][2] = stencil_op(s.ds.zfail_b);
    d.scmpop[0] = compare_op(s.ds.sf_f), d.scmpop[1] = compare_op(s.ds.sf_b);
    d.discard = s.raster_discard && !sw().ignore_discard;
    d.poly = s.poly.mode == 0 ? VK_POLYGON_MODE_POINT : s.poly.mode == 1 ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL;
    static const bool fp_lines = env_on("RX_VK_FOOTPRINT_LINES");   // (the footprints as wireframes)
    if (fp && fp_lines) d.poly = VK_POLYGON_MODE_LINE;
    d.clamp = s.depth_clamp, d.a2c = s.ms.a2c != 0 && !no_a2c();
    d.n = dev.eds3_blend ? at.n : 0;
    for (int i = 0; i < d.n; i++) {
        const nvn_blend_st& b = s.blend[i];
        d.en[i] = (s.color.blend_en >> i & 1) && at.color_format[i] ? VK_TRUE : VK_FALSE;
        d.eq[i] = {blend_factor(b.src_rgb), blend_factor(b.dst_rgb), blend_op(b.eq_rgb), blend_factor(b.src_a),
                   blend_factor(b.dst_a), blend_op(b.eq_a)};
        d.wm[i] = target_write_mask(p, s, i);
    }
    if (dump_on()) {   // (RX_VK_DUMP: the state a program draws with, once per change)
        char line[400];
        int k = snprintf(line, sizeof line, "prog %016llx n%d depth %s dt%u dw%u dop%d st%u cull%u front%u vp %.0f,%.0f %.0fx%.0f z %.2f-%.2f sc %d,%d %ux%u:",
                         (unsigned long long)p.key, at.n,
                         at.depth ? (depth ? "yes" : "stencil") : "no", d.dt, d.dw, (int)d.dop, d.st, d.cull, d.front,
                         d.vp.x, d.vp.y, d.vp.width, d.vp.height, d.vp.minDepth, d.vp.maxDepth, d.sc.offset.x, d.sc.offset.y,
                         d.sc.extent.width, d.sc.extent.height);
        for (int i = 0; i < at.n && k < (int)sizeof line - 40; i++)
            k += snprintf(line + k, sizeof line - k, " c%d:%s wm%x en%u %d/%d/%d", i, at.color[i] ? "" : "none", d.wm[i],
                          d.en[i], (int)d.eq[i].srcColorBlendFactor, (int)d.eq[i].dstColorBlendFactor,
                          (int)d.eq[i].colorBlendOp);
        static std::string last;
        if (last != line) last = line, logf("vk: dump-st %03d %s", dump_seq(), line);
    }
    if (DYN_CHANGED(vp)) vkCmdSetViewportWithCount(cmd, 1, &d.vp);
    if (DYN_CHANGED(sc)) vkCmdSetScissorWithCount(cmd, 1, &d.sc);
    if (DYN_CHANGED(blend)) vkCmdSetBlendConstants(cmd, d.blend);
    if (DYN_CHANGED(sref)) {
        vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_BIT, d.sref[0]);
        vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_BACK_BIT, d.sref[1]);
    }
    if (DYN_CHANGED(scmp)) {
        vkCmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_FRONT_BIT, d.scmp[0]);
        vkCmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_BACK_BIT, d.scmp[1]);
    }
    if (DYN_CHANGED(swm)) {
        vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_FRONT_BIT, d.swm[0]);
        vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_BACK_BIT, d.swm[1]);
    }
    if (DYN_CHANGED(bias)) vkCmdSetDepthBias(cmd, d.bias[0], d.bias[1], d.bias[2]);
    if (DYN_CHANGED(bias_en)) vkCmdSetDepthBiasEnable(cmd, d.bias_en);
    if (!cb.dyn_valid) vkCmdSetLineWidth(cmd, 1.0f), vkCmdSetDepthBoundsTestEnable(cmd, VK_FALSE);
    if (DYN_CHANGED(cull)) vkCmdSetCullMode(cmd, d.cull);
    if (DYN_CHANGED(front)) vkCmdSetFrontFace(cmd, d.front);
    if (!mesh) {
        if (DYN_CHANGED(topo)) vkCmdSetPrimitiveTopology(cmd, d.topo);
        if (DYN_CHANGED(restart) || cb.dyn.topo == VK_PRIMITIVE_TOPOLOGY_MAX_ENUM) vkCmdSetPrimitiveRestartEnable(cmd, d.restart);
    }
    if (DYN_CHANGED(dt)) vkCmdSetDepthTestEnable(cmd, d.dt);
    if (DYN_CHANGED(dw)) vkCmdSetDepthWriteEnable(cmd, d.dw);
    if (DYN_CHANGED(dop)) vkCmdSetDepthCompareOp(cmd, d.dop);
    if (DYN_CHANGED(st)) vkCmdSetStencilTestEnable(cmd, d.st);
    if (DYN_CHANGED(sops) || DYN_CHANGED(scmpop)) {
        vkCmdSetStencilOp(cmd, VK_STENCIL_FACE_FRONT_BIT, d.sops[0][0], d.sops[0][1], d.sops[0][2], d.scmpop[0]);
        vkCmdSetStencilOp(cmd, VK_STENCIL_FACE_BACK_BIT, d.sops[1][0], d.sops[1][1], d.sops[1][2], d.scmpop[1]);
    }
    if (DYN_CHANGED(discard)) vkCmdSetRasterizerDiscardEnable(cmd, d.discard);
    if (dev.eds3_polygon && DYN_CHANGED(poly)) vkCmdSetPolygonModeEXT(cmd, d.poly);
    if (dev.eds3_clamp && DYN_CHANGED(clamp)) vkCmdSetDepthClampEnableEXT(cmd, d.clamp);
    if (dev.eds3_a2c && DYN_CHANGED(a2c)) vkCmdSetAlphaToCoverageEnableEXT(cmd, d.a2c);
    if (d.n) {
        const bool same_n = cb.dyn_valid && cb.dyn.n == d.n;
        if (!same_n || std::memcmp(d.en, cb.dyn.en, sizeof(VkBool32) * d.n))
            FINE_X(FC_DYN_CALLS, 1), vkCmdSetColorBlendEnableEXT(cmd, 0, (uint32_t)d.n, d.en);
        if (!same_n || std::memcmp(d.eq, cb.dyn.eq, sizeof(VkColorBlendEquationEXT) * d.n))
            FINE_X(FC_DYN_CALLS, 1), vkCmdSetColorBlendEquationEXT(cmd, 0, (uint32_t)d.n, d.eq);
        if (!same_n || std::memcmp(d.wm, cb.dyn.wm, sizeof(VkColorComponentFlags) * d.n))
            FINE_X(FC_DYN_CALLS, 1), vkCmdSetColorWriteMaskEXT(cmd, 0, (uint32_t)d.n, d.wm);
    }
    cb.dyn = d;
    cb.dyn_valid = true;
    cb.dyn_fast.on = true, cb.dyn_fast.nb = nb;
    std::memcpy(cb.dyn_fast.fp, df, sizeof df);
    std::memcpy(cb.dyn_fast.up, du, sizeof du);
    std::memcpy(cb.dyn_fast.raw, db, (size_t)nb);
    cb.dyn_fast.wm0 = d.n ? (uint32_t)d.wm[0] : 0, cb.dyn_fast.wm_n = (uint32_t)d.n;
    ps.wm_or |= cb.dyn_fast.wm0, ps.wm_n = cb.dyn_fast.wm_n;
}
#undef DYN_CHANGED

/// (base PS5) depth_dummies: made once in the first recording (rec_cmd), with or without nullDescriptor
void make_depth_dummies() {
    if (depth_dummies.img || !rec_cmd || !depth_dummy_on()) return;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = VK_FORMAT_D32_SFLOAT;
    ci.extent = {1, 1, 1};
    ci.mipLevels = 1, ci.arrayLayers = 6;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (!create_image(ci, depth_dummies.img, depth_dummies.mem)) {
        depth_dummies.img = VK_NULL_HANDLE, depth_dummies.mem = nullptr;
        logf("vk: the depth dummy (a depth comparison with no texture): not made, the colour dummy as before");
        return;
    }
    const VkImageSubresourceRange r{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 6};
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = VK_PIPELINE_STAGE_2_NONE, b.dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
    b.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = depth_dummies.img, b.subresourceRange = r;
    VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    d.imageMemoryBarrierCount = 1, d.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(rec_cmd, &d);
    const VkClearDepthStencilValue far{1.0f, 0};
    vkCmdClearDepthStencilImage(rec_cmd, depth_dummies.img, VK_IMAGE_LAYOUT_GENERAL, &far, 1, &r);
    b.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT, b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, b.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
    b.oldLayout = b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    vkCmdPipelineBarrier2(rec_cmd, &d);
    const VkImageViewType types[4] = {VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_VIEW_TYPE_CUBE, VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                                      VK_IMAGE_VIEW_TYPE_CUBE_ARRAY};
    const uint32_t view_layers[4] = {1, 6, 6, 6};
    for (int i = 0; i < 4; i++) {
        if (types[i] == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY && !dev.features.imageCubeArray) continue;
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = depth_dummies.img;
        vi.viewType = types[i];
        vi.format = VK_FORMAT_D32_SFLOAT;
        vi.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, view_layers[i]};
        if (vkCreateImageView(dev.device, &vi, nullptr, &depth_dummies.view[types[i]]) != VK_SUCCESS)
            depth_dummies.view[types[i]] = VK_NULL_HANDLE;
    }
    logf("vk: the depth dummy made: a depth comparison with no texture reads 1.0 (lit)");
}

/// Without robustness2's nullDescriptor a descriptor's image view must not be VK_NULL_HANDLE
/// (VUID-VkWriteDescriptorSet-descriptorType-02997): 1x1 black images (1D, 2D/cube, 3D) and a view of each type, made once
/// in the first recording (rec_cmd). Images that could not all be made are given back: the views stay null, as before
void make_dummies() {
    static VkImage img[3]{};
    static VmaAllocation mem[3]{};
    if (img[0] || dev.null_descriptor || !rec_cmd) return;
    const VkImageType type[3] = {VK_IMAGE_TYPE_1D, VK_IMAGE_TYPE_2D, VK_IMAGE_TYPE_3D};
    const uint32_t layers[3] = {1, 6, 1};
    for (int i = 0; i < 3; i++) {
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.flags = i == 1 ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
        ci.imageType = type[i];
        ci.format = VK_FORMAT_R8G8B8A8_UNORM;
        ci.extent = {1, 1, 1};
        ci.mipLevels = 1, ci.arrayLayers = layers[i];
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (!create_image(ci, img[i], mem[i])) {
            for (int j = 0; j <= i; j++) {
                if (img[j]) destroy_image(img[j], mem[j]);
                img[j] = VK_NULL_HANDLE, mem[j] = nullptr;
            }
            static int logged;
            if (logged++ < 4) logf("vk: the dummy images (no nullDescriptor): not made");
            return;
        }
    }
    VkImageMemoryBarrier2 b[3]{};
    for (int i = 0; i < 3; i++) {
        b[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        b[i].srcStageMask = VK_PIPELINE_STAGE_2_NONE, b[i].dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
        b[i].dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, b[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b[i].srcQueueFamilyIndex = b[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b[i].image = img[i];
        b[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers[i]};
    }
    VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    d.imageMemoryBarrierCount = 3, d.pImageMemoryBarriers = b;
    vkCmdPipelineBarrier2(rec_cmd, &d);
    const VkClearColorValue black{};
    for (int i = 0; i < 3; i++) {
        const VkImageSubresourceRange r{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers[i]};
        vkCmdClearColorImage(rec_cmd, img[i], VK_IMAGE_LAYOUT_GENERAL, &black, 1, &r);
    }
    for (int i = 0; i < 3; i++) {
        b[i].srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT, b[i].srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b[i].dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b[i].dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
        b[i].oldLayout = b[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
    }
    vkCmdPipelineBarrier2(rec_cmd, &d);
    // (VkImageViewType order: 1D, 2D, 3D, CUBE, 1D_ARRAY, 2D_ARRAY, CUBE_ARRAY)
    const int src[7] = {0, 1, 2, 1, 0, 1, 1};
    const uint32_t view_layers[7] = {1, 1, 1, 6, 1, 6, 6};
    for (int v = 0; v < 7; v++) {
        if (v == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY && !dev.features.imageCubeArray) continue;
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = img[src[v]];
        vi.viewType = (VkImageViewType)v;
        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, view_layers[v]};
        if (vkCreateImageView(dev.device, &vi, nullptr, &dummies.view[v]) != VK_SUCCESS) dummies.view[v] = VK_NULL_HANDLE;
    }
}


// ---- clears: between the draws of a pass, cut by scissor 0 (as deko3d programs every clear), a channel mask with
// a full-screen triangle (vkCmdClearAttachments has no write mask; TOTK's maxwell.md 1.3) ----
VkRect2D clear_rect(const NvnState& s, uint32_t w, uint32_t h, uint32_t pct = 100) {
    VkRect2D r{{0, 0}, {w, h}};
    if (s.scissor[2] > 0 && s.scissor[3] > 0) {   // (pct: the target at pct % of the game's side, issue 1295)
        const auto q = static_shadow_map::scale_rect(s.scissor[0], s.scissor[1], s.scissor[2], s.scissor[3], pct);
        const int32_t x0 = std::clamp(q.x, 0, (int32_t)w), y0 = std::clamp(q.y, 0, (int32_t)h);
        const int32_t x1 = (int32_t)std::clamp<int64_t>((int64_t)q.x + q.w, 0, (int64_t)w);
        const int32_t y1 = (int32_t)std::clamp<int64_t>((int64_t)q.y + q.h, 0, (int64_t)h);
        r = {{x0, y0}, {(uint32_t)std::max(0, x1 - x0), (uint32_t)std::max(0, y1 - y0)}};
    }
    return r;
}

/// The SPIR-V of a module with its Location 0 output moved to location (masked clears of target n)
std::vector<uint32_t> spirv_location(const uint32_t* w, size_t n, uint32_t location) {
    std::vector<uint32_t> out(w, w + n);
    for (size_t i = 5; i < out.size();) {
        const uint32_t op = out[i] & 0xFFFF, len = out[i] >> 16;
        if (!len) break;
        if (op == 71 && len >= 4 && out[i + 2] == 30) out[i + 3] = location;   // OpDecorate %x Location
        i += len;
    }
    return out;
}

std::unordered_map<uint64_t, VkPipeline> clear_pipes;
struct ClearFailure { int tries = 0, waited = 0; };   // (a key whose pipeline could not be made: its tries, its clears since)
std::unordered_map<uint64_t, ClearFailure> clear_failures;
constexpr int kClearTries = 3;          // (failed this often, a key backs off: no try a frame)
constexpr int kClearRetryEvery = 600;   // (a key that backed off is tried once in this many of its clears)
VkPipelineLayout clear_layout = VK_NULL_HANDLE;

/// (#1787) The pipeline of a masked clear, made on its first use. A layout, module or pipeline the driver did not make is not
/// used and not kept: the key is tried again on its next clears, kClearTries times, then once every kClearRetryEvery of its
/// clears, so a device short of memory for a while gets the clear back and one that never makes it costs no try a frame
VkPipeline clear_pipeline(const Targets& at, int index, uint32_t mask, int kind) {
    uint64_t key = mix((uint64_t)index << 8 | mask << 4 | (uint64_t)kind, (uint64_t)at.samples);
    for (int i = 0; i < at.n; i++) key = mix(key, (uint64_t)at.color_format[i]);
    key = mix(key, (uint64_t)at.depth_format);
    auto it = clear_pipes.find(key);
    if (it != clear_pipes.end()) return it->second;
    ClearFailure& failed = clear_failures[key];
    if (failed.tries >= kClearTries && ++failed.waited < kClearRetryEvery) return VK_NULL_HANDLE;
    failed.waited = 0;
    auto fail = [&](const char* what, VkResult r) -> VkPipeline {
        if (++failed.tries == kClearTries)
            logf("vk: masked clear: no %s (VkResult %d); this clear is left out, tried again every %d clears", what, (int)r,
                 kClearRetryEvery);
        return VK_NULL_HANDLE;
    };
    if (!clear_layout) {
        const VkPushConstantRange r{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16};
        VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        li.pushConstantRangeCount = 1;
        li.pPushConstantRanges = &r;
        VkPipelineLayout made = VK_NULL_HANDLE;
        const VkResult lr = vkCreatePipelineLayout(dev.device, &li, nullptr, &made);
        if (lr != VK_SUCCESS || !made) return fail("pipeline layout", lr);
        clear_layout = made;
    }
    const auto fs = kind == 1 ? BUILTIN_SPV(CLEAR_U_FRAG_SPV) : kind == 2 ? BUILTIN_SPV(CLEAR_I_FRAG_SPV) : BUILTIN_SPV(CLEAR_F_FRAG_SPV);
    const uint32_t* fw = fs.code;
    const size_t fn = fs.size / 4;
    const std::vector<uint32_t> frag = spirv_location(fw, fn, (uint32_t)index);
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    VkShaderModule vm = VK_NULL_HANDLE, fm = VK_NULL_HANDLE;
    VkResult vr = VK_ERROR_UNKNOWN, fr = VK_ERROR_UNKNOWN;
    {
        IntelDriverGate gate;   // (released before cached_graphics, which takes the same lock)
        const auto spv = BUILTIN_SPV(CLEAR_VERT_SPV);
        mi.codeSize = spv.size, mi.pCode = spv.code;
        vr = guarded_shader_module(&mi, &vm);
        if (vr != VK_SUCCESS || !vm) return fail("vertex module", vr);
        mi.codeSize = frag.size() * 4, mi.pCode = frag.data();
        fr = guarded_shader_module(&mi, &fm);
    }
    if (fr != VK_SUCCESS || !fm) {
        vkDestroyShaderModule(dev.device, vm, nullptr);
        return fail("fragment module", fr);
    }
    VkPipelineShaderStageCreateInfo st[2]{{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO},
                                          {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT, st[0].module = vm, st[0].pName = "main";
    st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT, st[1].module = fm, st[1].pName = "main";
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL, rs.cullMode = VK_CULL_MODE_NONE, rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = at.samples;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState cb[8]{};
    for (int i = 0; i < at.n; i++) cb[i].colorWriteMask = i == index ? mask : 0;
    VkPipelineColorBlendStateCreateInfo bs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    bs.attachmentCount = (uint32_t)at.n, bs.pAttachments = cb;
    const VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dy.dynamicStateCount = 2, dy.pDynamicStates = dyn;
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = (uint32_t)at.n;
    ri.pColorAttachmentFormats = at.color_format;
    if (at.depth) {
        if (depth_aspect(at.depth_format)) ri.depthAttachmentFormat = at.depth_format;
        if (has_stencil(at.depth_format)) ri.stencilAttachmentFormat = at.depth_format;
    }
    VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    ci.pNext = &ri;
    ci.stageCount = 2, ci.pStages = st;
    ci.pVertexInputState = &vi, ci.pInputAssemblyState = &ia, ci.pViewportState = &vp, ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms, ci.pDepthStencilState = &ds, ci.pColorBlendState = &bs, ci.pDynamicState = &dy;
    ci.layout = clear_layout;
    VkPipeline pl = VK_NULL_HANDLE;
    const VkResult pr = cached_graphics(&ci, &pl);
    vkDestroyShaderModule(dev.device, vm, nullptr);
    vkDestroyShaderModule(dev.device, fm, nullptr);
    if (pr != VK_SUCCESS || !pl) {
        if (pl) vkDestroyPipeline(dev.device, pl, nullptr);
        return fail("pipeline", pr);
    }
    clear_failures.erase(key);
    clear_pipes[key] = pl;
    return pl;
}

int format_kind(VkFormat f) {   // 0 float, 1 unsigned integer, 2 signed integer
    switch (f) {
    case VK_FORMAT_R8_UINT: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_R16_UINT:
    case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16B16A16_UINT: case VK_FORMAT_R32_UINT: case VK_FORMAT_R32G32_UINT:
    case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_A2B10G10R10_UINT_PACK32: return 1;
    case VK_FORMAT_R8_SINT: case VK_FORMAT_R8G8_SINT: case VK_FORMAT_R8G8B8A8_SINT: case VK_FORMAT_R16_SINT:
    case VK_FORMAT_R16G16_SINT: case VK_FORMAT_R16G16B16A16_SINT: case VK_FORMAT_R32_SINT: case VK_FORMAT_R32G32_SINT:
    case VK_FORMAT_R32G32B32A32_SINT: return 2;
    default: return 0;
    }
}

int64_t st_clears, st_masked_clears;

// doc: docs/design.md#4-the-lessons-from-mkw-as-rules-here (rule 5: clears after draws get a pass of their own)
/// A clear after draws of the open pass: in a pass of its own, after a full barrier (begin_pass makes it). In the pass
/// the draws before it may still read what it clears (a target they sample: the depth the fog and the lighting read):
/// vkCmdClearAttachments is ordered with the attachments' own writes only, and the GPU cleared tiles while a draw
/// before it still sampled them: a band of the picture, below or above a line that moved, for a frame (the fog's flat
/// colour over a Grand Prix intro, the shadows' dark band in its race). RX_VK_CLEAR_IN_PASS=1: in the pass, as before.
void clear_after_draws(VkCommandBuffer cmd) {
    static const bool in_pass = env_on("RX_VK_CLEAR_IN_PASS");
    if (in_pass || !pass().open || pass().draws == 0) return;
    static int logged;
    if (logged++ < 6)
        logf("vk: a clear after %d draws of its pass (%ux%u, %d colour targets%s, last program %016llx): a pass of its own",
             pass().draws, pass().width, pass().height, pass().n, pass().depth ? " + depth" : "", (unsigned long long)pass().prog);
    end_pass(cmd);
}

/// (longshot) The temporal upscalers' reactive mask (vk_reactive.h, RX_VK_REACTIVE=1): before the scene's transparent draws
/// (reactive_policy.h: blended over it, tested against its depth without writing it) the scene's colour is copied, in a
/// break of the pass. The scene is the B10G11R11 target with a depth of the size the upscaler last took, as its jitter is
/// given (temporal_jitter_size, fsr3_inputs::jitter_size: 0 while neither draws). Not while AMD FSR 4 or Intel XeSS draws on
/// the frame chain: neither is given a mask, so nothing is copied for it
void reactive_scene_draw(VkCommandBuffer cmd, const Program& p, const NvnState& s, const Targets& at) {
    if (!reactive::wanted()) return;
    if (!at.n || !at.color[0] || !at.depth || !temporal_scene_format(at.color_format[0])) {
        if (reactive::run_open()) {
            end_pass(cmd);
            reactive::end_run(cmd);
        }
        return;
    }
    const uint64_t now = texture_frame_no();
    struct Seen { uint64_t frame; uint32_t w, h; };
    static thread_local Seen seen{~0ull, 0, 0};
    if (seen.frame != now) {   // (once a frame on each thread, not once a draw)
        const bool chain = temporal_jitter_size(0) != 0;   // (one upscaler at a time: the chain's engine, else FSR 3.1)
        if (chain && (upscaler_rows::is_fsr4(temporal_mode()) || upscaler_rows::is_xess(temporal_mode())))
            seen = {now, 0, 0};
        else
            seen = {now, chain ? temporal_jitter_size(0) : fsr3_inputs::jitter_size(0),
                    chain ? temporal_jitter_size(1) : fsr3_inputs::jitter_size(1)};
    }
    if (!seen.w || at.width != seen.w || at.height != seen.h) {
        if (reactive::run_open()) {
            end_pass(cmd);
            reactive::end_run(cmd);
        }
        return;
    }
    const reactive_policy::Draw kind =
        reactive_policy::classify(target_write_mask(p, s, 0) != 0, (s.color.blend_en & 1) != 0, s.ds.dt != 0, s.ds.dw != 0);
    if (kind == reactive_policy::kTransparent) {
        if (!reactive::run_open_on(at.color[0])) {
            end_pass(cmd);   // (a copy / run-close dispatch cannot run inside a pass)
            reactive::begin_run(cmd, at.color[0], at.color_level[0], at.color_layer[0], at.width, at.height);
        }
        return;
    }
    if (reactive_policy::closes_run(kind) && reactive::run_open()) {
        // Close the open 3D transparent run right before any opaque or full-screen non-depth-tested fog/post draw
        end_pass(cmd);
        reactive::end_run(cmd);
    }
}
// doc: docs/design.md#4-the-lessons-from-mkw-as-rules-here (rule 5: a draw that samples what its pass wrote gets a pass of its own)
/// A draw that samples a target this pass already wrote, or writes a target an earlier draw of this pass sampled: in
/// a pass of its own, after a full barrier (begin_pass makes it), as for the clears above: in one pass the GPU orders
/// the targets' writes with each other only, not with the draws' texture reads of them. (A draw that samples a target
/// it writes itself is left as it is.) Returns the targets the draw writes. RX_VK_NO_PASS_HAZARDS=1: not checked.
/// (DS1) Whether the draw writes its depth/stencil target: its depth writes, or stencil writes with a write mask (the switch off:
/// depth writes alone, as before)
bool depth_writes_enabled(const NvnState& s, const Targets& at) {
    if (!at.depth) return false;
    if (!texture_ds_layouts()) return s.ds.dw;
    const bool depth_w = !sw().no_depth && depth_aspect(at.depth_format) && s.ds.dw;
    const bool stencil_w = has_stencil(at.depth_format) && s.ds.st &&
                           ((s.stencil_mask[0] & 0xFF) != 0 || (s.stencil_mask[1] & 0xFF) != 0);
    return depth_w || stencil_w;
}
uint16_t draw_hazards(VkCommandBuffer cmd, const Program& p, const NvnState& s, const Targets& at, uint16_t& samples) {
    Pass& ps = pass();   // (once: the accessor is a call and a thread-local read at each use. The same object for the thread's life: draw_begin_recording resets it in place)
    uint16_t writes = 0;
    for (int i = 0; i < at.n; i++)
        if (at.color[i] && target_write_mask(p, s, i)) writes |= (uint16_t)(1u << i);
    if (depth_writes_enabled(s, at)) writes |= 1u << 8;
    samples = 0;   // (longshot #1553: the targets the draw samples, one pass over gfx_sampled, for the caller too)
    if (!cmd_fast_on() || !gfx_sampled().empty() || !gfx_depth_sampled().empty()) {   // (Longshot #2949: none sampled, none to find)
        for (const Texture* t : gfx_sampled()) {
            if (!t) continue;
            for (int i = 0; i < at.n; ++i)
                if (at.color[i] == t) samples |= (uint16_t)(1u << i);
            if (at.depth == t) samples |= 1u << 8;
        }
        if (at.depth && !(samples & (1u << 8)))   // (DS1: empty with the switch off)
            for (const Texture* t : gfx_depth_sampled())
                if (at.depth == t) { samples |= 1u << 8; break; }
        const uint16_t feedback = samples & writes;
        static std::atomic<int> self_logged{0};
        if (feedback && self_logged.load(std::memory_order_relaxed) < 12 &&
            self_logged.fetch_add(1, std::memory_order_relaxed) < 12)
            logf("vk: a draw (program %016llx) samples targets it writes (mask %#x, %ux%u)",
                 (unsigned long long)p.key, (unsigned)feedback, at.width, at.height);
    }
    static const bool off = env_on("RX_VK_NO_PASS_HAZARDS");
    if (off || !ps.open) return writes;
    if (cmd_fast_on() && !samples && !ps.sampled_targets) return writes;   // (Longshot #2949: the pass samples none of its targets)
    bool same = false;
    if (cmd_fast_on() && ps.rt_serial != ~0ull && ps.rt_serial == at.rt_serial) {
        same = true;
    } else {
        same = ps.depth == at.depth_view && ps.n == at.n && ps.width == at.width && ps.height == at.height;
        for (int i = 0; i < at.n && same; i++) same = ps.color[i] == at.color_view[i];
    }
    if (!same) return writes;   // (other targets: begin_pass ends this pass with a barrier anyway)
    const char* kind = (samples & ps.written & ~writes) ? "samples a target the pass wrote" : nullptr;
    if (!kind && writes_sampled_target(writes, ps.sampled_targets))
        kind = "writes a target an earlier draw sampled";
    if (!kind) return writes;
    static int logged;
    if (logged++ < 8)
        logf("vk: a draw (program %016llx) %s, after %d draws of the pass (%ux%u): a pass of its own", (unsigned long long)p.key,
             kind, ps.draws, ps.width, ps.height);
    end_pass(cmd);
    return writes;
}

} // namespace

/// (longshot #1763, a3565ac5: only its part ends) whether this recording thread has a render pass open (vk_replay.cpp maybe_split)
bool draw_pass_open() { return pass().open; }

// ---- (CM1, 2026-11-25) RX_VK_CUBEMAP_EVERY=N: the reflection cube's faces drawn on every Nth turn only ----
// OoT repaints one 128x128 face of a reflection cube a frame (two cubes in turn, six faces each: a round is 12 frames), drawing
// the scene around the camera into it again: 400-500 draws a frame in the daytime Market, 60-160 in the field (newest-logs 11
// and 12, RX_VK_PASS_TRACE). With N=2 a face is drawn every other time its turn comes (about every 0.8 s instead of 0.4 s at
// 30 fps) and keeps its last picture in between: the draws and clears of a skipped turn are left out. A face's first turn, and
// the first after its texture is made again, is always drawn (no black faces after a load). Told by the target: one colour
// target, 128x128 at level 0, with depth, in a texture of 6 or more layers. 3 by default since 1.2.0 (0 or 1: off)
static std::atomic<int64_t> cube_turns_drawn{0}, cube_turns_left{0}, cube_draws_left{0};
static bool cubemap_face_skipped(const Targets& at) {
    static const int every = [] {
        const char* e = getenv("RX_VK_CUBEMAP_EVERY");
        const int v = e ? std::max(1, atoi(e)) : 3;   // (3 by default since 1.2.0; RX_VK_CUBEMAP_EVERY=1: every turn, as before)
        if (v > 1) logf("vk: the reflection cube's faces drawn on every %d. turn (RX_VK_CUBEMAP_EVERY)", v);
        return v;
    }();
    if (every <= 1) return false;
    if (at.n != 1 || !at.depth || at.width != 128 || at.height != 128 || !at.color[0] || at.color_level[0] != 0 ||
        at.color[0]->layers < 6)
        return false;
    struct Face { const Texture* tex = nullptr; uint64_t frame = ~0ull, turns = 0; bool skip = false; };
    static std::mutex mu;
    static std::unordered_map<uint64_t, Face> faces;
    const uint64_t key = at.color[0]->gpu * 64 + at.color_layer[0], frame = texture_frame_no();
    std::lock_guard lk(mu);
    if (faces.size() > 512) faces.clear();
    Face& f = faces[key];
    if (f.tex != at.color[0]) f = Face{}, f.tex = at.color[0];
    // (CM1b, 2026-11-25) After a load the cube still shows the area before it (the field's bright sky inside Kokiri's dark woods):
    // with every Nth turn that took up to ~1.2 s to go, the shiny surfaces lit by the old picture, a flash at area changes (the
    // user's video, 32.log). So every turn is drawn for 90 frames (~3 s at 30) after a frame of fewer than 250 draws (a load, a
    // menu, a black transition: as the texture budget's pause frames, RX_VK_EVICT_PAUSE_DRAWS). Told from the draws between
    // two looks at the cube, per frame
    static uint64_t seen_frame = 0, busy_since = 0;
    static int64_t seen_draws = 0;
    if (frame != seen_frame) {
        const int64_t per_frame = seen_frame && frame > seen_frame ? (st_draws - seen_draws) / (int64_t)(frame - seen_frame) : 0;
        if (!seen_frame || per_frame < 250) busy_since = frame;   // (a quiet frame: what follows is a new picture)
        seen_frame = frame, seen_draws = st_draws;
    }
    const bool settling = frame - busy_since < 90;
    // (CM2, 2026-11-26) Rounds, not faces: the game repaints its two cubes in turn, one face a frame, and the water samples
    // them in turn. Skipped face by face, one cube held faces of now and the other faces up to N turns old; under a daytime
    // sky, whose brightness moves, the water's reflection then pulsed darker and lighter every few frames (the user's video
    // of 2026-11-26: the water alone, ~7 of 255 darker every third frame; never at night, and not right after a load, where
    // CM1b draws every turn). Now a whole round of 12 face turns is drawn or left out together, so both cubes always hold
    // the same moment. RX_VK_CUBEMAP_ROUNDS=0: face by face, as in 1.2.0
    // (CM2b, 2026-12-02) Align each round strictly to the first reflection cube's face 0 (first_cube_gpu, layer 0):
    // previously round_turns++ / 12 kept ticking through the 90-frame settling window (90 % 12 = 6 = half a round!),
    // which could split Cube A (6 faces) and Cube B (6 faces) across a draw/skip boundary so Cube A held new lighting
    // while Cube B held old lighting -> 15 Hz water reflection flash. Now Cube A and Cube B always start and finish
    // every drawn or skipped round together. RX_VK_CUBEMAP_ROUNDS=0: face by face, as in 1.2.0
    static const bool rounds = !getenv("RX_VK_CUBEMAP_ROUNDS") || atoi(getenv("RX_VK_CUBEMAP_ROUNDS")) != 0;
    static uint64_t first_cube_gpu = 0, round_index = 0, round_faces = 0;
    static bool round_skip = false;
    if (f.frame != frame) {
        f.frame = frame;
        if (rounds) {
            if (settling) {
                if (at.color_layer[0] == 0 && !first_cube_gpu) first_cube_gpu = at.color[0]->gpu;
                round_skip = false;
                round_faces = 0;
                f.skip = false;
                f.turns++;
            } else {
                const bool at_start = (at.color_layer[0] == 0 &&
                                       (!first_cube_gpu || at.color[0]->gpu == first_cube_gpu || round_faces >= 12));
                if (at_start) {
                    first_cube_gpu = at.color[0]->gpu;
                    round_faces = 0;
                    round_skip = (round_index++ % (uint64_t)every) != 0;
                } else if (round_faces >= 24) {   // (fallback if cube layout ever changed)
                    round_faces = 0;
                    round_skip = (round_index++ % (uint64_t)every) != 0;
                }
                round_faces++;
                f.skip = (f.turns++ != 0) && round_skip;   // (a face's first turn: always drawn)
            }
        } else {
            f.skip = !settling && (f.turns++ % (uint64_t)every) != 0;
        }
        (f.skip ? cube_turns_left : cube_turns_drawn).fetch_add(1);
        const int64_t total = cube_turns_drawn.load() + cube_turns_left.load();
        if (total % 3000 == 0)
            logf("vk: reflection cube faces: %lld turns drawn, %lld left out, %lld draws left out (RX_VK_CUBEMAP_EVERY=%d)",
                 (long long)cube_turns_drawn.load(), (long long)cube_turns_left.load(), (long long)cube_draws_left.load(), every);
    }
    return f.skip;
}

void clear_color_target(VkCommandBuffer cmd, NvnState& s, int index, const float rgba[4], uint32_t mask) {
    ParLock lk;
    mask &= 0xF;
    if (!mask) return;
    const Targets at = targets(s);
    if (index < 0 || index >= at.n || !at.color_view[index]) return;
    if (cubemap_face_skipped(at)) return;   // (CM1)
    clear_after_draws(cmd);
    begin_pass(cmd, at);
    const uint32_t lw = at.width, lh = at.height;
    const VkRect2D rect = clear_rect(s, lw, lh);
    if (!rect.extent.width || !rect.extent.height) return;
    st_clears++, pass().clears++;
    if (mask == 0xF) {
        VkClearAttachment ca{};
        ca.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        ca.colorAttachment = (uint32_t)index;
        std::memcpy(&ca.clearValue.color, rgba, 16);
        const VkClearRect cr{rect, 0, 1};
        vkCmdClearAttachments(cmd, 1, &ca, 1, &cr);
        pass().written |= (uint16_t)(1u << index);
        return;
    }
    pass().written |= (uint16_t)(1u << index);
    pcache_init();
    const int kind = format_kind(at.color_format[index]);
    const VkPipeline pl = clear_pipeline(at, index, mask, kind);
    if (!pl) return;
    st_masked_clears++;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl);
    bound().reset_keeping_index();   // (the clear binds no index buffer: the draws' one stays bound)
    descriptors_disturbed();   // (the next draw pushes all its descriptors, not only those that changed)
    const VkViewport v{0, 0, (float)lw, (float)lh, 0.0f, 1.0f};
    vkCmdSetViewport(cmd, 0, 1, &v);
    vkCmdSetScissor(cmd, 0, 1, &rect);
    vkCmdPushConstants(cmd, clear_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16, rgba);
    vkCmdDraw(cmd, 3, 1, 0, 0);
}

void clear_depth_stencil(VkCommandBuffer cmd, NvnState& s, float depth, bool depth_mask, uint32_t stencil,
                         uint32_t stencil_mask) {
    ParLock lk;
    Targets at = targets(s);
    if (!at.depth) return;
    if (cubemap_face_skipped(at)) return;   // (CM1)
    VkImageAspectFlags aspect = 0;
    if (depth_mask && depth_aspect(at.depth_format)) aspect |= VK_IMAGE_ASPECT_DEPTH_BIT;
    if (stencil_mask && has_stencil(at.depth_format)) aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;
    if (!aspect) return;
    if (stencil_mask && (stencil_mask & 0xFF) != 0xFF) {
        static int logged;
        if (logged++ < 4) logf("vk: stencil clear with write mask %#x: cleared whole", stencil_mask);
    }
    clear_after_draws(cmd);
    const VkRect2D rect = clear_rect(s, at.width, at.height, at.depth_pct);
    const VkClearDepthStencilValue val{std::clamp(depth, 0.0f, 1.0f), stencil & 0xFF};
    if (texture_ds_layouts()) {   // (DS1: cleared in ATTACHMENT_OPTIMAL; a full clear of a pass not open yet: LOAD_OP_CLEAR)
        at.depth_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        if (!rect.extent.width || !rect.extent.height) return;
        Pass& ps = pass();
        bool same_open = ps.open && ps.depth == at.depth_view && ps.depth_layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL &&
                         ps.n == at.n && ps.width == at.width && ps.height == at.height;
        for (int i = 0; i < at.n && same_open; i++) same_open = ps.color[i] == at.color_view[i];
        const bool full_rect = rect.offset.x == 0 && rect.offset.y == 0 && rect.extent.width == at.width &&
                               rect.extent.height == at.height;
        if (!same_open && full_rect && texture_ds_fastclear()) {
            begin_pass(cmd, at, aspect, val);
            pass().written |= 1u << 8;
            st_clears++, pass().clears++;
            return;
        }
    }
    begin_pass(cmd, at);
    if (!rect.extent.width || !rect.extent.height) return;
    VkClearAttachment ca{};
    ca.aspectMask = aspect;
    ca.clearValue.depthStencil = val;
    const VkClearRect cr{rect, 0, 1};
    vkCmdClearAttachments(cmd, 1, &ca, 1, &cr);
    pass().written |= 1u << 8;
    st_clears++, pass().clears++;
}

void clear_stats(int64_t* clears, int64_t* masked) {
    *clears = st_clears, *masked = st_masked_clears;
}
void push_constants_disturbed() { bound().push_valid = false; }

namespace {
} // namespace

void draw_flush_recording(int slot) {
    ParLock lk;
    const RecordingRes& r = res[slot];
    // Earlier descriptors still name streams we outgrew; later retained streams were not used this recording.
    // (none when the slot's first stream could not be made: draw_begin_recording)
    for (size_t i = 0; i <= r.si && i < r.streams.size(); i++) {
        const RecordingRes::Stream& s = r.streams[i];
        if (s.alloc) flush_mapped(s.alloc, i < r.si ? s.size : r.used);
    }
}

namespace {
thread_local bool g_cmd_fast = true;
void cmd_fast_begin_recording() {   // (Longshot #2949, RX_VK_CMD_FAST: on unless 0/off/false/no; read once)
    static const bool env = !(getenv("RX_VK_CMD_FAST") && env_value_off(getenv("RX_VK_CMD_FAST")));
    g_cmd_fast = env;
}
} // namespace
bool cmd_fast_on() { return g_cmd_fast; }
void draw_begin_recording(int slot, VkCommandBuffer cmd, uint64_t value) {
    static const bool fine_read = (g_fine = env_on("RX_VK_PROF_FINE"), true);   // (2026-11-21: see g_fine)
    (void)fine_read;
    rec_cmd = cmd;
    cmd_fast_begin_recording();        // (Longshot #2949, RX_VK_CMD_FAST read for the recording)
    pipe_fast_begin_recording();       // (Longshot #2991, RX_VK_PIPE_FAST read for the recording)
    draw_overhead_lean_begin_recording();   // (Longshot #3048, RX_VK_DRAW_OVERHEAD_LEAN)
    push_words_bulk_begin_recording();      // (Longshot #3328, RX_VK_PUSH_WORDS_BULK)
    tl_reactive_wanted = reactive::wanted();   // (live-toggle-safe per-recording cache for reactive_scene_draw)
    rec_value = value;
    ParLock lk;
    if ((size_t)slot >= res.size()) res.resize((size_t)slot + 1);
    RecordingRes& r = res[slot];
    if (!r.pool) {
        r.pool = make_pool();
    } else {
        {
            rec::OwnSlot own;   // (RX_VK_RECORDER_OWN: the slot's own pools, vk_recorder.h; begin_recording's slot_begin)
            vkResetDescriptorPool(dev.device, r.pool, 0);
            if (desc_pool_keep()) {   // (HeyListen 6ed31109: the extra pools of the last recording reset and kept; idle ones go)
                for (size_t i = 0; i < r.extra_used; i++) vkResetDescriptorPool(dev.device, r.extra[i], 0);
                if (r.extra_used) r.extra_idle = 0;
                else if (!r.extra.empty() && (++r.extra_idle >= kExtraIdle || desc_pool_short())) {
                    for (VkDescriptorPool p : r.extra) vkDestroyDescriptorPool(dev.device, p, nullptr);
                    r.extra.clear(), r.extra_idle = 0;
                }
                // (base PS5: under the reserve the pools the last recording did not reach go at once, the used ones stay)
                if (!r.extra.empty() && desc_pool_short() && r.extra_used < r.extra.size()) {
                    for (size_t i = r.extra_used; i < r.extra.size(); i++) vkDestroyDescriptorPool(dev.device, r.extra[i], nullptr);
                    r.extra.resize(r.extra_used);
                }
                r.extra_used = 0;
            } else {
                for (VkDescriptorPool p : r.extra) vkDestroyDescriptorPool(dev.device, p, nullptr);
                r.extra.clear(), r.extra_used = 0;
            }
        }
        // (the streams the last recording of the slot grew into: given back after 120 recordings that stayed in the first, the
        // slot's last one being done (recording_wait). RX_VK_STREAM_KEEP=1: kept)
        static const bool keep = env_on("RX_VK_STREAM_KEEP");
        if (r.streams.size() > 1 && !keep) {
            if (r.si > 0) r.idle = 0;
            else if (++r.idle >= 120) {
                for (size_t i = 1; i < r.streams.size(); i++) {
                    stream_extra -= r.streams[i].size;
                    destroy_buffer(r.streams[i].buffer, r.streams[i].alloc);
                }
                r.streams.resize(1);
            }
        }
    }
    if (r.streams.empty()) stream_insert(r, 0, stream_initial_bytes());
    if (!r.streams.empty()) {
        const RecordingRes::Stream& s = r.streams[0];
        r.si = 0, r.stream = s.buffer, r.stream_alloc = s.alloc, r.mapped = s.mapped, r.size = s.size;
    } else {
        r.si = 0, r.stream = VK_NULL_HANDLE, r.stream_alloc = nullptr, r.mapped = nullptr, r.size = 0;
    }
    if (r.before + r.used > stream_peak.load(std::memory_order_relaxed)) stream_peak.store(r.before + r.used, std::memory_order_relaxed);
    static int64_t begun;
    static std::atomic<size_t> c1_peak{0};   // (the most c1 stages a recording uploaded: c1_at's size before its reset)
    if (r.c1_at.size() > c1_peak.load(std::memory_order_relaxed)) c1_peak.store(r.c1_at.size(), std::memory_order_relaxed);
    static std::atomic<uint32_t> sets_peak{0}, descs_peak[6]{};   // (longshot #1158: the most a recording took of its pools)
    if (r.pool_sets > sets_peak.load(std::memory_order_relaxed)) sets_peak.store(r.pool_sets, std::memory_order_relaxed);
    for (int i = 0; i < 6; i++)
        if (r.pool_descs[i] > descs_peak[i].load(std::memory_order_relaxed)) descs_peak[i].store(r.pool_descs[i], std::memory_order_relaxed);
    r.pool_sets = 0;
    for (uint32_t& n : r.pool_descs) n = 0;
    if (++begun % 3000 == 0) {
        size_t kept = 0;
        for (const RecordingRes& q : res) kept += q.extra.size();
        logf("vk: the recording streams: %zu of %llu MB, the most one held %llu KB; %llu made on demand (%llu MB kept now); "
             "c1 stages: at most %zu a recording; %llu descriptor pools made when a recording's own ran out, %llu kept ones taken "
             "again, %zu kept now (RX_VK_DESC_POOL_KEEP); a recording's pools took at most %u sets (ub %u, sb %u, cis %u, si %u, "
             "utb %u, stb %u)", res.size(),
             (unsigned long long)(stream_initial_bytes() >> 20), (unsigned long long)(stream_peak.load(std::memory_order_relaxed) >> 10),
             (unsigned long long)stream_grown.load(), (unsigned long long)(stream_extra.load() >> 20),
             c1_peak.load(std::memory_order_relaxed), (unsigned long long)pools_extra.load(std::memory_order_relaxed),
             (unsigned long long)pools_reused.load(std::memory_order_relaxed), kept, sets_peak.load(), descs_peak[0].load(),
             descs_peak[1].load(), descs_peak[2].load(), descs_peak[3].load(), descs_peak[4].load(), descs_peak[5].load());
    }
    r.used = 0, r.before = 0;
    r.c1_at.reset();   // (its array kept: emptied at every recording's start, it fills again to about the same size)
    static std::atomic<uint64_t> ub_snap_epochs{0};   // (every recording a number of its own: ub_snap_slot gives out only its copies)
    r.ub_snap_epoch = ++ub_snap_epochs;   // (the uniform copies of the slot's last recording are no longer given out)
    cur = &r;
    pass() = Pass{};
    work_since_barrier = false;
    bound().reset();
    descriptors_disturbed();
    static thread_local uint64_t hits_value = ~0ull;   // (resolved targets last a submission, through its parts: no CPU write is
    if (value != hits_value) {            // collected between them; resolved handles last while their slot and
        hits_value = value;               // texture do, and are touched again once a submission)
        targets_serial = ~0ull;
        if (handle_hits().size() > 65536) handle_hits().clear();
    }
    for (auto& row : bank_cache())
        for (BankCache& c : row) c = BankCache{}, c.at = UINT64_MAX;
    if (!zero_buffer) {
        void* mapped = nullptr;
        create_buffer(65536, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true, zero_buffer, zero_alloc, &mapped);
        if (mapped) std::memset(mapped, 0, 65536);
        make_dummies();
        make_depth_dummies();
    }
}

// ---- RX_VK_PASS_TRACE=1: the passes and dispatches of the last frames in stream order, logged around a flash (the
// one-frame glitches: what the frame that showed one did differently from its neighbours) ----
bool pass_trace_on() {
    static const bool v = env_on("RX_VK_PASS_TRACE");
    return v;
}
std::mutex trace_mu;
std::map<uint64_t, std::vector<std::pair<uint64_t, std::string>>> pass_traces;   // texture frame -> (order, line)
thread_local uint64_t trace_seq = 0;
void trace_line(const char* fmt, ...) {
    char line[400];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    const uint64_t key = (texture_segment() << 24) | (trace_seq++ & 0xFFFFFF);   // (segments: on several threads)
    std::lock_guard lk(trace_mu);
    auto& v = pass_traces[texture_frame_no()];
    if (v.size() < 6000) v.emplace_back(key, line);
    while (pass_traces.size() > 8) pass_traces.erase(pass_traces.begin());
}

// (longshot) RX_VK_PROBE=1 (replay is serial then): the centre texel of every colour target after each pass and of
// every written image after each dispatch, kept for the last 16 frames. At a flash (RX_VK_FLASH) the entries of that
// frame that differ from both neighbours' are logged in order: the first is the pass that went wrong.
namespace {
constexpr uint32_t kProbeFrames = 16, kProbePerFrame = 1024;
struct ProbeEntry { uint64_t prog, gpu; uint32_t fmt, w, h; char kind; int draws; };
VkBuffer probe_buf = VK_NULL_HANDLE;
VmaAllocation probe_mem = nullptr;
void* probe_map = nullptr;
ProbeEntry probe_meta[kProbeFrames][kProbePerFrame];
uint32_t probe_n[kProbeFrames];
uint64_t probe_frame[kProbeFrames];
} // namespace
bool probe_on() {
    static const bool on = getenv("RX_VK_PROBE") != nullptr;
    return on;
}
// (RX_VK_PROBE=2: at speed: replay stays parallel, big images only, the picture's chain; the frame log's white frames dump
// the last 16 frames, probe_all_<n>.txt)
bool probe_lite() {
    static const bool on = getenv("RX_VK_PROBE") && atoi(getenv("RX_VK_PROBE")) == 2;
    return on;
}
bool probe_serial() { return probe_on() && !probe_lite(); }
std::mutex probe_mu;
void probe_image(VkCommandBuffer cmd, Texture* tex, uint32_t level, uint32_t layer, uint64_t prog, char kind, int draws = -1) {
    if (!probe_on() || !tex || !tex->image || tex->samples != VK_SAMPLE_COUNT_1_BIT || tex->astc || tex->bc ||
        !(tex->aspect & VK_IMAGE_ASPECT_COLOR_BIT))
        return;
    {   // (RX_VK_PROBE_MIN=<pixels>: smaller images too, the ambient cubemap's for one)
        static const uint32_t min_w = getenv("RX_VK_PROBE_MIN") ? (uint32_t)atoi(getenv("RX_VK_PROBE_MIN")) : 384;
        if (probe_lite() && (tex->width >> std::min(level, tex->levels - 1)) < min_w) return;
    }
    std::unique_lock lite_lk(probe_mu, std::defer_lock);
    if (probe_lite()) lite_lk.lock();
    if (!probe_buf && !create_buffer(uint64_t{kProbeFrames} * kProbePerFrame * 16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true,
                                     probe_buf, probe_mem, &probe_map))
        return;
    const uint64_t f = texture_frame_no();
    const uint32_t slot = (uint32_t)(f % kProbeFrames);
    if (probe_frame[slot] != f) probe_frame[slot] = f, probe_n[slot] = 0;
    if (probe_n[slot] >= kProbePerFrame) return;
    const uint32_t i = probe_n[slot]++;
    level = std::min(level, tex->levels - 1);
    const uint32_t w = std::max(1u, tex->width >> level), h = std::max(1u, tex->height >> level);
    probe_meta[slot][i] = {prog, tex->gpu, (uint32_t)tex->format, w, h, kind, draws};
    std::memset((uint8_t*)probe_map + (uint64_t{slot} * kProbePerFrame + i) * 16, 0, 16);
    full_barrier(cmd);
    const VkBufferImageCopy c{(uint64_t{slot} * kProbePerFrame + i) * 16, 0, 0,
                              {VK_IMAGE_ASPECT_COLOR_BIT, level, std::min(layer, tex->layers - 1), 1},
                              {(int32_t)(w / 2), (int32_t)(h / 2), 0}, {1, 1, 1}};
    vkCmdCopyImageToBuffer(cmd, tex->image, VK_IMAGE_LAYOUT_GENERAL, probe_buf, 1, &c);
    full_barrier(cmd);
}
// (the uniform buffers of each pass's first draw: non-finite floats, a global constant gone wrong)
std::vector<std::string> probe_ubos[kProbeFrames];
uint64_t probe_ubo_frame[kProbeFrames];
void probe_draw(const NvnState& s, const Program& p, int pass_draws) {
    if (!probe_on() || pass_draws != 0) return;
    if (probe_lite()) {   // (RX_VK_PROBE_UBO=<key prefix,...>: at speed, those programs' constants only)
        static const char* want = getenv("RX_VK_PROBE_UBO");
        if (!want) return;
        char hex[24];
        snprintf(hex, sizeof hex, "%016llx", (unsigned long long)p.key);
        bool hit = false;
        for (const char* q = want; *q && !hit;) {
            const char* e = q;
            while (*e && *e != ',') e++;
            hit = e > q && !strncmp(hex, q, (size_t)(e - q));
            q = *e ? e + 1 : e;
        }
        if (!hit) return;
    }
    std::lock_guard ubo_lk(probe_mu);
    const uint64_t f = texture_frame_no();
    const uint32_t slot = (uint32_t)(f % kProbeFrames);
    if (probe_ubo_frame[slot] != f) probe_ubo_frame[slot] = f, probe_ubos[slot].clear();
    for (const Stage& st : p.stages) {
        const int ns = std::clamp(st.nvn_stage, 0, kNvnStages - 1);
        for (int i = 0; i < 16; i++) {
            const nvn_p_bind_buf& u = s.ubo[ns][i];
            if (!u.addr || !(i + 3 < Shader::Info::MAX_CBUFS && st.info.constant_buffer_used_sizes[i + 3])) continue;
            static thread_local std::vector<uint8_t> b;
            const uint64_t k = std::min<uint64_t>(u.size ? u.size : 4096, 16384);
            b.resize(k);
            if (!memory_read_as_submitted(u.addr, b.data(), k)) continue;
            int nan = 0, inf = 0, zero = 0, first_bad = -1;
            float big = 0;
            for (uint64_t j = 0; j + 4 <= k; j += 4) {
                uint32_t w;
                std::memcpy(&w, b.data() + j, 4);
                const uint32_t e = w & 0x7f800000u;
                if (e == 0x7f800000u) {
                    ((w & 0x7fffffu) ? nan : inf)++;
                    if (first_bad < 0) first_bad = (int)j;
                }
                else if (e >= 0x5f000000u) big++;
                zero += w == 0;
            }
            char line[200];
            snprintf(line, sizeof line, "U %llu %016llx s%d c%d %#llx +%#llx nan %d inf %d huge %.0f zero %d first %#x", (unsigned long long)f,
                     (unsigned long long)p.key, ns, i + 3, (unsigned long long)u.addr, (unsigned long long)k, nan, inf, big, zero, first_bad);
            probe_ubos[slot].push_back(line);
            static const bool hex = env_on("RX_VK_PROBE_UBO_HEX");   // (the words themselves: which constant went wrong)
            if (hex) {
                std::string h = "H " + std::to_string(f) + " " + std::string(line + 2 + std::to_string(f).size() + 1, 16) + " c" + std::to_string(i + 3) + " ";
                char w8[12];
                for (uint64_t j = 0; j + 4 <= k; j += 4) {
                    uint32_t w;
                    std::memcpy(&w, b.data() + j, 4);
                    snprintf(w8, sizeof w8, "%08x", w);
                    h += w8;
                }
                probe_ubos[slot].push_back(std::move(h));
            }
        }
        // (the storage buffers too: where each is, how long, and what guest memory holds of it)
        for (const auto& d : st.info.storage_buffers_descriptors) {
            for (uint32_t k = 0; k < d.count && k < 8; k++) {
                const uint32_t off = d.cbuf_offset + k * 16;
                // (amd-fix) through the stage's banks as its program reads them: a storage buffer named in c1 (the program's
                // own constants) read 0 from the driver banks and was bound to nothing
                const uint64_t addr = stage_cbuf_word(s, st, d.cbuf_index, off) |
                                      (uint64_t)stage_cbuf_word(s, st, d.cbuf_index, off + 4) << 32;
                const uint64_t size = stage_cbuf_word(s, st, d.cbuf_index, off + 8);
                static thread_local std::vector<uint8_t> sb;
                const uint64_t n = std::min<uint64_t>(size, 4ull << 20);
                sb.resize((size_t)n);
                uint64_t hash = 0xcbf29ce484222325ull, nz = 0;
                const bool read = addr && n && memory_read_as_submitted(addr, sb.data(), n);
                if (read)
                    for (uint64_t j = 0; j < n; j++) nz += sb[j] != 0, hash = (hash ^ sb[j]) * 0x100000001b3ull;
                char line[200];
                snprintf(line, sizeof line, "S %llu %016llx s%d c%u+%#x%s addr %#llx size %#llx read %d nz %llu hash %016llx", (unsigned long long)f,
                         (unsigned long long)p.key, ns, (unsigned)d.cbuf_index, off, d.is_written ? "w" : "r", (unsigned long long)addr,
                         (unsigned long long)size, (int)read, (unsigned long long)nz, (unsigned long long)hash);
                probe_ubos[slot].push_back(line);
            }
        }
    }
}
void probe_dump_all(const char* why) {
    if (!probe_lite() || !probe_map) return;
    static int left = 8, n = 0;
    if (left <= 0) return;
    left--;
    char path[64];
    snprintf(path, sizeof path, "probe_all_%d.txt", n++);
    logf("vk: %s: %s, frame %llu", why, path, (unsigned long long)texture_frame_no());
    std::lock_guard lk(probe_mu);
    if (FILE* o = fopen(path, "w")) {
        const uint64_t now = texture_frame_no();
        for (uint64_t f = now >= 15 ? now - 15 : 0; f <= now; f++) {
            const uint32_t slot = (uint32_t)(f % kProbeFrames);
            if (probe_frame[slot] != f) continue;
            for (uint32_t i = 0; i < probe_n[slot]; i++) {
                const ProbeEntry& e = probe_meta[slot][i];
                uint32_t w[4];
                std::memcpy(w, (uint8_t*)probe_map + (uint64_t{slot} * kProbePerFrame + i) * 16, 16);
                fprintf(o, "%llu %u %c %016llx %#llx %ux%u %u %08x %08x %08x %08x d%d\n", (unsigned long long)f, i, e.kind,
                        (unsigned long long)e.prog, (unsigned long long)e.gpu, e.w, e.h, e.fmt, w[0], w[1], w[2], w[3], e.draws);
            }
        }
        for (uint32_t slot = 0; slot < kProbeFrames; slot++)
            for (const std::string& l : probe_ubos[slot]) fprintf(o, "%s\n", l.c_str());
        fclose(o);
    }
}
void probe_log(uint64_t f) {
    if (!probe_on() || !probe_map) return;
    static int left = 30;
    if (left <= 0) return;
    const uint32_t a = (uint32_t)((f - 1) % kProbeFrames), b = (uint32_t)(f % kProbeFrames), c = (uint32_t)((f + 1) % kProbeFrames);
    if (probe_frame[a] != f - 1 || probe_frame[b] != f || probe_frame[c] != f + 1) {
        logf("vk: probe of frame %llu: its neighbours are gone", (unsigned long long)f);
        return;
    }
    left--;
    logf("vk: probe of flash frame %llu: %u / %u / %u entries", (unsigned long long)f, probe_n[a], probe_n[b], probe_n[c]);
    const auto word = [](uint32_t slot, uint32_t i, int k) {
        uint32_t w;
        std::memcpy(&w, (uint8_t*)probe_map + (uint64_t{slot} * kProbePerFrame + i) * 16 + k * 4, 4);
        return w;
    };
    char path[64];
    snprintf(path, sizeof path, "probe_%llu.txt", (unsigned long long)f);
    if (FILE* o = fopen(path, "w")) {   // (scripts/probe.py aligns the frames by program and target)
        for (const uint32_t slot : {a, b, c})
            for (uint32_t i = 0; i < probe_n[slot]; i++) {
                const ProbeEntry& e = probe_meta[slot][i];
                fprintf(o, "%llu %u %c %016llx %#llx %ux%u %u %08x %08x %08x %08x\n", (unsigned long long)probe_frame[slot], i, e.kind,
                        (unsigned long long)e.prog, (unsigned long long)e.gpu, e.w, e.h, e.fmt, word(slot, i, 0), word(slot, i, 1),
                        word(slot, i, 2), word(slot, i, 3));
            }
        for (const uint32_t slot : {a, b, c})
            for (const std::string& l : probe_ubos[slot]) fprintf(o, "%s%c", l.c_str(), 10);
        fclose(o);
    }
}

// (amd-fix, diagnosis) in a frame dump, the indirect mesh draws' arguments as the GPU has them: noted at the draw (inside
// the pass, where no copy can be recorded) and copied out once the pass ends ("dump buffer ... mesh indirect")
namespace {
TLS_OBJECT(dump_mesh_indirect, std::vector<std::pair<uint64_t, uint64_t>>)   // (program key, indirect address)
} // namespace
void end_pass(VkCommandBuffer cmd) {
    Pass& ps = pass();   // (once: the accessor is a call and a thread-local read at each use. The same object for the thread's life: draw_begin_recording resets it in place)
    if (!ps.open) return;
    vkCmdEndRendering(cmd);
    if (flash_diag::active())
        flash_diag::note_pass(ps.first_prog, ps.width, ps.height, (uint32_t)ps.format0,
                              ps.n > 0 ? ps.tex[0] : nullptr, ps.depth_tex, ps.draws, ps.clears);
    ps.open = false;
    ps.depth_layout = VK_IMAGE_LAYOUT_UNDEFINED;   // (DS1)
    note_pass_end(cmd);   // (before the dumps and probes below: they record work, and the next pass's barrier is then a full one)
    if (ps.has_block_images) {
        full_barrier(cmd, "barrier (before BC slice stores)");
        for (int i = 0; i < ps.n; i++)
            if (ps.block_image[i])
                copy_block_attachment(cmd, *ps.tex[i], ps.block_image[i], ps.level[i], ps.layer[i], false);
        full_barrier(cmd, "barrier (after BC slice stores)");
    }
    if (dump_on() && !dump_mesh_indirect().empty()) {
        for (const auto& [key, addr] : dump_mesh_indirect()) {
            const BufferRef r = gpu_buffer_bind(addr, 16, false);
            char what[80];
            snprintf(what, sizeof what, "mesh indirect prog %016llx at %#llx", (unsigned long long)key, (unsigned long long)addr);
            if (r.buffer) dump_buffer(cmd, r.buffer, r.offset, 16, what);
        }
        dump_mesh_indirect().clear();
    }
    if (probe_on())
        for (int i = 0; i < ps.n; i++)
            if (ps.color[i] && ps.tex[i]) probe_image(cmd, ps.tex[i], ps.level[i], ps.layer[i], ps.prog, 'p', ps.draws);
    if (pass_trace_on()) {
        char sampled[160] = "";
        int k = 0;
        for (size_t i = 0; i < ps.sampled.size() && i < 6 && k < 140; i++)
            k += snprintf(sampled + k, sizeof sampled - k, " %#llx", (unsigned long long)ps.sampled[i]->gpu);
        trace_line("pass %ux%u f%d %dc%s wm%x/%u: %d draws %d clears, c0 %#llx/%u, depth %#llx/%u, progs %016llx..%016llx, "
                   "sampled%s", ps.width, ps.height, (int)ps.format0, ps.n, ps.depth ? "+d" : "", ps.wm_or, ps.wm_n, ps.draws,
                   ps.clears, (unsigned long long)(ps.n && ps.tex[0] ? ps.tex[0]->gpu : 0), ps.layer[0],
                   (unsigned long long)(ps.depth_tex ? ps.depth_tex->gpu : 0), ps.depth_layer,
                   (unsigned long long)ps.first_prog, (unsigned long long)ps.prog, sampled);
    }
    if (gprof_on()) {
        char label[160];
        snprintf(label, sizeof label, "pass %ux%u f%d %dc%s, %s draws, first prog %016llx, last prog %016llx", ps.width, ps.height,
                 (int)ps.format0, ps.n, ps.depth ? "+d" : "", ps.draws > 256 ? ">256" : ps.draws > 32 ? "33-256" : ps.draws > 4 ? "5-32" : "0-4",
                 (unsigned long long)ps.first_prog, (unsigned long long)ps.prog);
        gprof_end(cmd, label, ps.draws);
    }
    if (dump_on())
        for (int i = 0; i < ps.n; i++)
            if (ps.color[i] && ps.tex[i]) {
                char what[64];
                snprintf(what, sizeof what, "pass c%d prog %016llx", i, (unsigned long long)ps.prog);
                dump_image(cmd, ps.tex[i], ps.level[i], ps.layer[i], what);
            }
    if (dump_on() && ps.depth && ps.depth_tex) {
        char what[64];
        snprintf(what, sizeof what, "pass depth prog %016llx", (unsigned long long)ps.prog);
        dump_image(cmd, ps.depth_tex, ps.depth_level, ps.depth_layer, what);
    }
    if (dump_on())
        for (Texture* t : dump_sampled()) {
            char what[64];
            snprintf(what, sizeof what, "sampled by %016llx", (unsigned long long)ps.prog);
            // (RX_VK_DUMP_LAYERS=<n>: up to n layers of each sampled array, or slices of a 3D texture, not 2 layers and one
            // slice: which slices of a light volume hold anything)
            static const uint32_t layers_cap = getenv("RX_VK_DUMP_LAYERS") ? std::max(1, atoi(getenv("RX_VK_DUMP_LAYERS"))) : 2;
            const uint32_t planes = t->type == VK_IMAGE_TYPE_3D ? (getenv("RX_VK_DUMP_LAYERS") ? t->depth : 1u) : t->layers;
            for (uint32_t l = 0; l < std::min<uint32_t>(planes, layers_cap); l++) dump_image(cmd, t, 0, l, what);
            if (t->guest_size >= (8u << 20)) texture_log_guest(t);   // (and what the game's memory holds of it)
            for (uint32_t lv = 1; t->layers == 1 && lv < std::min<uint32_t>(t->levels, 8); lv++) {   // (every level)
                snprintf(what, sizeof what, "sampled by %016llx level %u", (unsigned long long)ps.prog, lv);
                dump_image(cmd, t, lv, 0, what);
            }
        }
    dump_sampled().clear();
    ps.prog = 0;
}

const std::vector<uint64_t>& record_progs();
void record_draw(const NvnState& s, const Program& p, const DrawArgs& d, const Targets& at);
void probe_draw(const NvnState& s, const Program& p, int pass_draws);
/// (RX_VK_DUMP_ARGS=<key>[,<key>...] (hex; 1: every draw): in a dump, each draw of those programs logged with its
/// arguments, its indirect arguments as guest memory holds them, its vertex buffers and the first words of the vertex
/// stage's uniform buffers)
void log_dump_draw(const NvnState& s, const Program& p, const DrawArgs& d) {
    static const std::vector<uint64_t> want = [] {
        std::vector<uint64_t> v;
        for (const char* q = getenv("RX_VK_DUMP_ARGS"); q && *q;) {
            char* end;
            const uint64_t k = strtoull(q, &end, 16);
            if (end == q) break;
            v.push_back(k);
            q = *end ? end + 1 : end;
        }
        return v;
    }();
    if (want.empty() || (want[0] != 1 && std::find(want.begin(), want.end(), p.key) == want.end())) return;
    char line[4096];
    int n = snprintf(line, sizeof line, "vk: dump-draw %03d prog %016llx prim %d count %d first %d inst %d bv %d bi %d idx %d/%d ibuf %#llx",
                     dump_seq(), (unsigned long long)p.key, d.prim, d.count, d.first, d.instances, d.base_vertex, d.base_instance,
                     (int)d.indexed, d.itype, (unsigned long long)d.ibuf);
    if (d.indirect) {
        uint32_t a[5] = {};
        host->gpu_read(d.indirect, a, sizeof a);
        uint32_t c = 0;
        if (d.count_addr) host->gpu_read(d.count_addr, &c, 4);
        n += snprintf(line + n, sizeof line - n, " ind %#llx [%u %u %u %u %u] cnt %#llx=%u max %d stride %d",
                      (unsigned long long)d.indirect, a[0], a[1], a[2], a[3], a[4], (unsigned long long)d.count_addr, c, d.max,
                      d.stride);
    }
    if (d.indexed && d.ibuf && s.nvattr > 0) {   // (the first indices, and attribute 0 of the vertices they take)
        const nvn_va_st a0 = *reinterpret_cast<const nvn_va_st*>(&s.vattr[0]);
        const uint32_t stride = s.vstream[a0.stream & 15].stride;
        const uint64_t isz = d.itype == 0 ? 1 : d.itype == 1 ? 2 : 4;
        uint8_t ib[64] = {};
        host->gpu_read(d.ibuf + (uint64_t)d.first * isz, ib, 12 * isz);
        n += snprintf(line + n, sizeof line - n, " IDX");
        for (int k = 0; k < 12; k++) {
            uint32_t ix = isz == 1 ? ib[k] : isz == 2 ? ((uint16_t*)ib)[k] : ((uint32_t*)ib)[k];
            if (k < 6 && ix != 0xFFFF && ix != 0xFFFFFFFF && s.vbuf[a0.stream & 15].address && stride) {
                float v[2] = {};
                host->gpu_read(s.vbuf[a0.stream & 15].address + (uint64_t)((int64_t)ix + d.base_vertex) * stride + a0.offset, v, 8);
                n += snprintf(line + n, sizeof line - n, " %u(%.4g,%.4g)", ix, v[0], v[1]);
            } else n += snprintf(line + n, sizeof line - n, " %u", ix);
        }
    }
    for (int i : {12, 11}) {   // (the vertex stage's c15 and c14 first: MKW's terrain patches' placement and camera)
        const nvn_p_bind_buf& u = s.ubo[0][i];
        if (!u.addr) continue;
        float f[16] = {};
        const bool upd = ub_overlay(u.addr, sizeof f, (uint8_t*)f, [](uint64_t, uint64_t) { return (uint64_t)0; }, 0) != UINT64_MAX;
        if (!upd) host->gpu_read(u.addr, f, sizeof f);
        n += snprintf(line + n, sizeof line - n, " C%d%s %#llx+%#llx [", i + 3, upd ? "*" : "", (unsigned long long)u.addr,
                      (unsigned long long)u.size);
        for (int k = 0; k < 16; k++) n += snprintf(line + n, sizeof line - n, k ? " %.6g" : "%.6g", f[k]);
        n += snprintf(line + n, sizeof line - n, "]");
    }
    for (int i = 0; i < 4 && n < 1500; i++)
        if (s.vbuf[i].address) n += snprintf(line + n, sizeof line - n, " vb%d %#llx+%#llx", i, (unsigned long long)s.vbuf[i].address,
                                             (unsigned long long)s.vbuf[i].size);
    for (int i = 0; i < s.nvattr && i < 4 && n < 1500; i++) {   // (the attributes: format, offset, stream; the streams' strides)
        const nvn_va_st a = *reinterpret_cast<const nvn_va_st*>(&s.vattr[i]);
        n += snprintf(line + n, sizeof line - n, " va%d f%u+%u s%u/%u", i, (unsigned)a.fmt, (unsigned)a.offset, (unsigned)a.stream,
                      s.vstream[a.stream & 15].stride);
    }
    for (int i = 0; i < 16 && n < 1500; i++) {   // (the vertex stage's storage buffers: their first 8 words)
        const nvn_p_bind_buf& b = s.ssbo[0][i];
        if (!b.addr) continue;
        uint32_t w[8] = {};
        host->gpu_read(b.addr, w, sizeof w);
        n += snprintf(line + n, sizeof line - n, " sb%d %#llx+%#llx [%x %x %x %x %x %x %x %x]", i, (unsigned long long)b.addr,
                      (unsigned long long)b.size, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
    }
    for (int i = 0; i < 16 && n < 1500; i++) {   // (the vertex stage's uniform buffers: their first 16 words)
        const nvn_p_bind_buf& u = s.ubo[0][i];
        if (!u.addr) continue;
        float f[16] = {};
        // (as the draw reads it: guest memory with the stream's uniform updates over it; '*': updated)
        const bool upd = ub_overlay(u.addr, sizeof f, (uint8_t*)f, [](uint64_t, uint64_t) { return (uint64_t)0; }, 0) != UINT64_MAX;
        if (!upd) host->gpu_read(u.addr, f, sizeof f);
        n += snprintf(line + n, sizeof line - n, " c%d%s %#llx+%#llx [", i + 3, upd ? "*" : "", (unsigned long long)u.addr,
                      (unsigned long long)u.size);
        for (int k = 0; k < 16 && n < 1900; k++) n += snprintf(line + n, sizeof line - n, k ? " %.5g" : "%.5g", f[k]);
        n += snprintf(line + n, sizeof line - n, "]");
    }
    logf("%s", line);
    // (base PS5, black props) every vertex attribute with the first vertex's words, and each stage's uniform buffers
    // (vertex 0, fragment 1) as the draw reads them: 32 words each, one line apiece, so nothing is cut off
    {
        int m = snprintf(line, sizeof line, "vk: dump-attr %03d prog %016llx", dump_seq(), (unsigned long long)p.key);
        uint32_t first = 0;
        if (d.indexed && d.ibuf) {
            const uint64_t isz = d.itype == 0 ? 1 : d.itype == 1 ? 2 : 4;
            uint32_t ix = 0;
            host->gpu_read(d.ibuf + (uint64_t)d.first * isz, &ix, isz);
            first = (uint32_t)((int64_t)ix + d.base_vertex);
        }
        for (int i = 0; i < s.nvattr && i < 16 && m < 3800; i++) {
            const nvn_va_st a = *reinterpret_cast<const nvn_va_st*>(&s.vattr[i]);
            const uint32_t stride = s.vstream[a.stream & 15].stride;
            uint32_t w[4] = {};
            if (a.fmt && s.vbuf[a.stream & 15].address)
                host->gpu_read(s.vbuf[a.stream & 15].address + (uint64_t)first * stride + a.offset, w, sizeof w);
            m += snprintf(line + m, sizeof line - m, " a%d:f%#x+%u s%u/%u div%u [%08x %08x %08x %08x]", i, (unsigned)a.fmt,
                          (unsigned)a.offset, (unsigned)a.stream, stride, (unsigned)s.vstream[a.stream & 15].divisor, w[0], w[1], w[2], w[3]);
        }
        logf("%s", line);
        for (int st : {0, 1})
            for (int i = 0; i < 8; i++) {
                const nvn_p_bind_buf& u = s.ubo[st][i];
                if (!u.addr) continue;
                // (up to 1024 words, 64 a line, raw hex: the fragment shaders read the scene bank up to word ~600)
                std::vector<uint32_t> fv(1024, 0u);   // (a diagnostic's, on the heap: no TLS, and parallel recorders each their own)
                uint32_t* f = fv.data();
                const uint64_t want = std::min<uint64_t>(u.size ? u.size : 256, fv.size() * 4) & ~3ull;
                const bool upd = ub_overlay(u.addr, want, (uint8_t*)f, [](uint64_t, uint64_t) { return (uint64_t)0; }, 0) != UINT64_MAX;
                if (!upd) host->gpu_read(u.addr, f, want);
                for (uint64_t w0 = 0; w0 < want / 4; w0 += 64) {
                    m = snprintf(line, sizeof line, "vk: dump-ub %03d prog %016llx %s c%d%s %#llx+%#llx @%llu [", dump_seq(),
                                 (unsigned long long)p.key, st ? "fs" : "vs", i + 3, upd ? "*" : "", (unsigned long long)u.addr,
                                 (unsigned long long)u.size, (unsigned long long)w0);
                    for (uint64_t k = w0; k < std::min<uint64_t>(w0 + 64, want / 4); k++)
                        m += snprintf(line + m, sizeof line - m, k > w0 ? " %x" : "%x", f[k]);
                    logf("%s]", line);
                }
            }
    }
}
extern int64_t presents_now;   // (vk_replay.cpp)
// The last present whose frame drew the world (its lighting composite, 1a7482c0). A pause menu, the map, a loading screen or a
// movie draws none: then ultrawide's sides are blurred or black (vk_framegen.cpp wide_sides)
std::atomic<int64_t> world_drawn_at{0};
// The last present whose frame drew the item wheel's background (02ff9920: the last frame of play, blurred, over the whole picture;
// drawn behind the wheel only, not the pause menu or the map): no sides of ours then (vk_framegen.cpp wide_sides)
std::atomic<int64_t> wheel_drawn_at{0};
uint32_t stage_cbuf_word(const NvnState& s, const Stage& st, uint32_t index, uint32_t offset);   // (vk_shader.cpp)
// (longshot) RX_VK_EXPOSURE_LOG=1: the final pass's exposure (c3+0x38 of its fragment stage, OoT's 73320e720a317817) at each
// frame, kept for exposure_log_dump when the frame log sees a white picture
struct ExposureRing { int64_t present; uint32_t word; };
std::mutex exposure_mu;
ExposureRing exposure_ring[32];
uint32_t exposure_at = 0;
bool exposure_log_on() {
    static const bool on = getenv("RX_VK_EXPOSURE_LOG") != nullptr;
    return on;
}
void exposure_note(const NvnState& s, const Program& p) {
    static std::unordered_map<uint64_t, bool> known;
    bool hit = false;
    {
        std::lock_guard lk(exposure_mu);
        auto it = known.find(s.prog.serial);
        if (it != known.end()) hit = it->second;
        else hit = known[s.prog.serial] = program_code_keys(s).find("73320e720a317817") != std::string::npos;
    }
    if (!hit) return;
    for (const Stage& st : p.stages)
        if (st.nvn_stage == 1) {
            const uint32_t w = stage_cbuf_word(s, st, 3, 0x38);
            std::lock_guard lk(exposure_mu);
            exposure_ring[exposure_at++ % 32] = {presents_now, w};
            static const bool every = getenv("RX_VK_EXPOSURE_LOG") && atoi(getenv("RX_VK_EXPOSURE_LOG")) == 2;
            if (every) {
                float f;
                std::memcpy(&f, &w, 4);
                logf("vk: exposure %llu %g", (unsigned long long)presents_now, f);
            }
        }
}
void exposure_log_dump(const char* why) {
    std::lock_guard lk(exposure_mu);
    char line[900];
    int n = snprintf(line, sizeof line, "vk: %s: exposure by present:", why);
    for (uint32_t i = 0; i < 32 && n < 860; i++) {
        const ExposureRing& e = exposure_ring[(exposure_at + i) % 32];
        float v;
        std::memcpy(&v, &e.word, 4);
        n += snprintf(line + n, sizeof line - n, " %lld:%.3g", (long long)e.present, v);
    }
    logf("%s", line);
}

// ---- (EvilOOT) RX_VK_DRAW_STATS=<dir>: what each program's draws produce on the GPU, for one frame. When <dir>/draw_stats.now
// appears (checked every half second; the file is removed), every draw of the next frame runs inside a pipeline statistics
// query: vertex / task / mesh shader invocations, primitives into and out of clipping, fragment shader invocations. Eight
// frames later the results are read and written to <dir>/draw_stats_<frame>.txt, one line per program, the programs whose
// draws run but output nothing first (a draw whose mesh threads run and whose primitives never reach the clipper is one that
// made no triangles: NaN positions, culled lists, empty records). ----
namespace {
constexpr uint32_t kStatsQueries = 32768;
struct StatsMeta {
    uint64_t prog;
    uint8_t mesh, indirect, indexed, args_read;
    int32_t count, instances, max, stride;
    uint64_t count_addr, args_addr;
    uint32_t guest[4], guest_count;   // (the same words as the game's memory held them when the draw was recorded)
    uint8_t dispatch;                 // (a compute dispatch: its grid, or its indirect arguments as above)
    uint32_t grid[3];
    uint64_t args_vkbuf, args_vkoff;  // (the Vulkan buffer and offset the arguments were read from)
};
VkQueryPool stats_pool = VK_NULL_HANDLE;
// (indirect draws: after the draw, the first 16 bytes of its arguments and its count word as the GPU holds them, 32 bytes a
// query: args[4], count)
VkBuffer stats_args = VK_NULL_HANDLE;
VmaAllocation stats_args_mem = nullptr;
uint32_t* stats_args_map = nullptr;
// (EvilOOT) RX_VK_WATCH_ADDRS=<gpu address>[,...] (hex, at most 4): 16 bytes at each, as the GPU holds them after every
// dispatch of the measured frame; the report lists the dispatches that changed them. Which pass writes a launch count.
constexpr uint32_t kWatchMax = 4;
VkBuffer stats_watch = VK_NULL_HANDLE;
VmaAllocation stats_watch_mem = nullptr;
uint32_t* stats_watch_map = nullptr;
std::vector<uint64_t> parse_hex_list(const char* q, size_t max) {
    std::vector<uint64_t> a;
    while (q && *q && a.size() < max) {
        char* end;
        const uint64_t x = strtoull(q, &end, 16);
        if (end == q) break;
        a.push_back(x);
        q = *end ? end + 1 : end;
    }
    return a;
}
// (RX_VK_WATCH_ARGS_OF=<program>[,<program>]: the launch arguments of those dispatches instead: their addresses differ
// from start to start, and the game alternates two sets frame by frame: the last two each program used, noted at every
// dispatch, watched from the measured frame on)
std::mutex argwatch_mu;
std::vector<std::pair<uint64_t, std::array<uint64_t, 2>>> watch_seen;   // (program -> its last two argument addresses)
std::vector<uint64_t> watch_live;   // (what the measured frame watches: set when it is armed)
void watch_note(uint64_t prog, uint64_t indirect) {
    static const std::vector<uint64_t> progs = parse_hex_list(getenv("RX_VK_WATCH_ARGS_OF"), 2);
    if (progs.empty() || !indirect || std::find(progs.begin(), progs.end(), prog) == progs.end()) return;
    std::lock_guard lk(argwatch_mu);
    for (auto& [p, a] : watch_seen)
        if (p == prog) {
            if (a[0] != indirect) a[1] = a[0], a[0] = indirect;
            return;
        }
    watch_seen.push_back({prog, {indirect, 0}});
}
// (RX_VK_WATCH_SB=<program>:<slot>:<offset>[,...], hex: a compute program's storage buffer slot + offset, as it binds it)
std::vector<uint64_t> watch_sb_seen;
void watch_note_sb(uint64_t prog, const NvnState& s) {
    struct Want { uint64_t prog; uint32_t slot; uint64_t off; };
    static const std::vector<Want> want = [] {
        std::vector<Want> v;
        for (const char* q = getenv("RX_VK_WATCH_SB"); q && *q && v.size() < 2;) {
            char* e;
            Want w{};
            w.prog = strtoull(q, &e, 16);
            if (*e != ':') break;
            w.slot = (uint32_t)strtoul(e + 1, &e, 16);
            if (*e != ':') break;
            w.off = strtoull(e + 1, &e, 16);
            v.push_back(w);
            q = *e ? e + 1 : e;
        }
        return v;
    }();
    for (const Want& w : want) {   // (slot 0x10 and up: uniform buffer slot - 0x10)
        const nvn_p_bind_buf* b = w.slot < 16 ? &s.ssbo[5][w.slot] : w.slot < 32 ? &s.ubo[5][w.slot - 16] : nullptr;
        if (w.prog != prog || !b || !b->addr) continue;
        const uint64_t a = b->addr + w.off;
        std::lock_guard lk(argwatch_mu);
        if (std::find(watch_sb_seen.begin(), watch_sb_seen.end(), a) == watch_sb_seen.end()) {
            watch_sb_seen.insert(watch_sb_seen.begin(), a);
            if (watch_sb_seen.size() > 2) watch_sb_seen.pop_back();
        }
    }
}
void watch_arm() {   // (stats_tick, as a frame is armed)
    static const std::vector<uint64_t> fixed = parse_hex_list(getenv("RX_VK_WATCH_ADDRS"), kWatchMax);
    std::lock_guard lk(argwatch_mu);
    watch_live.clear();
    for (const uint64_t a : fixed) watch_live.push_back(a & ~15ull);
    for (const uint64_t a : watch_sb_seen)
        if (watch_live.size() < kWatchMax) watch_live.push_back(a & ~15ull);
    for (const auto& [p, a] : watch_seen)
        for (const uint64_t x : a)
            if (x && watch_live.size() < kWatchMax) watch_live.push_back(x & ~15ull);
}
const std::vector<uint64_t>& watch_addrs() { return watch_live; }
bool watch_wanted() { return getenv("RX_VK_WATCH_ADDRS") || getenv("RX_VK_WATCH_ARGS_OF") || getenv("RX_VK_WATCH_SB"); }
bool stats_mesh_bits = false;
StatsMeta stats_meta[kStatsQueries];
std::atomic<uint32_t> stats_used{0};
std::atomic<int64_t> stats_frame{-1};   // (the frame measured; -1 none)
std::atomic<bool> stats_written{false};
std::mutex stats_mu;
const char* stats_dir() {
    static const char* d = getenv("RX_VK_DRAW_STATS");
    return d && *d ? d : nullptr;
}
bool stats_frame_now() {
    if (!stats_dir()) return false;
    const int64_t at = stats_frame.load(std::memory_order_relaxed);
    return at >= 0 && (int64_t)texture_frame_no() == at && !stats_written.load(std::memory_order_relaxed);
}
bool stats_make_pool() {
    VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qi.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS;
    qi.queryCount = kStatsQueries;
    const VkQueryPipelineStatisticFlags base = VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT |
                                               VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |
                                               VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT |
                                               VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT |
                                               VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;
    qi.pipelineStatistics = base;
    if (dev.mesh_queries) {   // (not dev.mesh_shader: see where it is set)
        qi.pipelineStatistics = base | VK_QUERY_PIPELINE_STATISTIC_TASK_SHADER_INVOCATIONS_BIT_EXT |
                                VK_QUERY_PIPELINE_STATISTIC_MESH_SHADER_INVOCATIONS_BIT_EXT;
        if (vkCreateQueryPool(dev.device, &qi, nullptr, &stats_pool) == VK_SUCCESS) {
            stats_mesh_bits = true;
            return true;
        }
        qi.pipelineStatistics = base;
    }
    return vkCreateQueryPool(dev.device, &qi, nullptr, &stats_pool) == VK_SUCCESS;
}
/// (the capture armed for a frame: stats_tick's, at the trigger file; or at once, for the frame being recorded: stats_arm_on)
void stats_arm(int64_t at_frame) {
    const char* dir = stats_dir();
    if (!dir) return;
    {
        std::lock_guard lk(stats_mu);
        if (stats_frame.load() >= 0) return;
        if (!stats_pool && !stats_make_pool()) {
            logf("vk: draw stats: no pipeline statistics query pool");
            return;
        }
        if (!stats_args) {
            void* m = nullptr;
            if (create_buffer((uint64_t)kStatsQueries * 32, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, stats_args, stats_args_mem, &m))
                stats_args_map = (uint32_t*)m;
        }
        if (stats_args_map) std::memset(stats_args_map, 0xEE, (size_t)kStatsQueries * 32);   // (0xEEEEEEEE: never copied)
        watch_arm();
        if (watch_wanted() && !stats_watch) {
            void* m = nullptr;
            if (create_buffer((uint64_t)kStatsQueries * kWatchMax * 16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, stats_watch, stats_watch_mem, &m))
                stats_watch_map = (uint32_t*)m;
        }
        if (stats_watch_map) std::memset(stats_watch_map, 0xEE, (size_t)kStatsQueries * kWatchMax * 16);
        vkResetQueryPool(dev.device, stats_pool, 0, kStatsQueries);
        {
            std::lock_guard bl(stats_bind_mu);
            stats_binds.clear();
            stats_ptrs.clear();
            stats_ptrs2.clear();
            stats_dumps.clear();
            stats_gpu_recs.clear();
        }
        {
            std::lock_guard ml(miss_mu);   // (the misses from here on: older frames' in-flight work may still add some)
            if (miss_map) std::memset(miss_map, 0, (size_t)miss_slice_bytes() * miss_slice_count());
        }
        stats_used.store(0);
        stats_written.store(false);
        stats_frame.store(at_frame);
        logf("vk: draw stats: measuring frame %lld%s", (long long)at_frame, stats_mesh_bits ? " (with task and mesh counts)" : "");
    }
}
/// (PS5_Hookshot) RX_VK_DRAW_STATS_ON=<program key>: the capture armed by that compute program's first dispatch, for the frame it is
/// in, from that dispatch on: a chain of passes caught in the frame it first runs in (a scene's first), which no trigger file hits
void stats_arm_on(uint64_t prog) {
    static const uint64_t want = getenv("RX_VK_DRAW_STATS_ON") ? strtoull(getenv("RX_VK_DRAW_STATS_ON"), nullptr, 16) : 0;
    static const int skip = getenv("RX_VK_DRAW_STATS_ON_SKIP") ? atoi(getenv("RX_VK_DRAW_STATS_ON_SKIP")) : 0;   // (its n-th dispatch)
    static std::atomic<int> seen{0};
    if (!want || prog != want || seen.fetch_add(1) != skip) return;
    stats_arm((int64_t)texture_frame_no());
}
/// (each draw) arms a capture when the trigger file is there; writes the results once the measured frame is long done
void stats_tick() {
    const char* dir = stats_dir();
    if (!dir) return;
    const int64_t frame = (int64_t)texture_frame_no();
    const int64_t at = stats_frame.load(std::memory_order_relaxed);
    if (at < 0) {
        static std::atomic<int64_t> next_check{0};
        const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now().time_since_epoch()).count();
        if (now < next_check.load(std::memory_order_relaxed)) return;
        next_check.store(now + 500, std::memory_order_relaxed);
        const std::string trigger = std::string(dir) + "/draw_stats.now";   // ('/': both systems take it; '\\' made a file beside the folder on Linux)
        FILE* f = fopen(trigger.c_str(), "rb");
        if (!f) return;
        fclose(f);
        std::remove(trigger.c_str());
        stats_arm(frame + 2);   // (a frame not yet started on any replay thread)
        return;
    }
    if (frame < at + 8 || stats_written.load()) return;
    std::lock_guard lk(stats_mu);
    if (stats_written.exchange(true)) return;
    const uint32_t n = std::min(stats_used.load(), kStatsQueries);
    const uint32_t words = stats_mesh_bits ? 7 : 5;   // (in bit order: vs, clip in, clip out, fs, cs, [task, mesh])
    std::vector<uint64_t> r((size_t)n * words);
    VkResult res = n ? vkGetQueryPoolResults(dev.device, stats_pool, 0, n, r.size() * 8, r.data(), (VkDeviceSize)words * 8,
                                             VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT)
                     : VK_SUCCESS;
    struct Sum {
        uint64_t draws = 0, vs = 0, clip_in = 0, clip_out = 0, fs = 0, cs = 0, task = 0, mesh = 0;
        bool is_mesh = false, indirect = false, is_dispatch = false;
        std::string args;   // (indirect: the GPU's argument words and count of its first draws)
    };
    std::map<uint64_t, Sum> by;
    for (uint32_t i = 0; i < n && res == VK_SUCCESS; i++) {
        const StatsMeta& m = stats_meta[i];
        Sum& x = by[m.prog];
        const uint64_t* v = &r[(size_t)i * words];
        x.draws++, x.vs += v[0], x.clip_in += v[1], x.clip_out += v[2], x.fs += v[3], x.cs += v[4];
        if (stats_mesh_bits) x.task += v[5], x.mesh += v[6];
        x.is_mesh |= m.mesh != 0, x.indirect |= m.indirect != 0, x.is_dispatch |= m.dispatch != 0;
        if (m.dispatch && x.draws == 1) x.args += " #" + std::to_string(i);   // (its place in the frame's recording)
        if (m.dispatch && !m.indirect && x.args.size() < 200) {
            char b[64];
            snprintf(b, sizeof b, " [grid %u %u %u]", m.grid[0], m.grid[1], m.grid[2]);
            x.args += b;
        }
        if (m.indirect && x.args.size() < 200) {
            char b[160];
            const uint32_t* a = stats_args_map ? stats_args_map + (size_t)i * 8 : nullptr;
            const uint32_t* g = m.guest;
            if (!a || !m.args_read)
                snprintf(b, sizeof b, " [@%llx gpu not read, mem %u %u %u %u]", (unsigned long long)m.args_addr, g[0], g[1], g[2], g[3]);
            else if (m.count_addr)
                snprintf(b, sizeof b, " [@%llx gpu %u %u %u %u cnt=%u | mem %u %u %u %u cnt=%u]", (unsigned long long)m.args_addr, a[0],
                         a[1], a[2], a[3], a[4], g[0], g[1], g[2], g[3], m.guest_count);
            else
                snprintf(b, sizeof b, " [@%llx gpu %u %u %u %u | mem %u %u %u %u]", (unsigned long long)m.args_addr, a[0], a[1], a[2],
                         a[3], g[0], g[1], g[2], g[3]);
            x.args += b;
        }
    }
    std::vector<std::pair<uint64_t, Sum>> rows(by.begin(), by.end());
    // (no output first: shaders ran and nothing reached the clipper, then nothing shaded)
    const auto rank = [](const Sum& x) {
        if (x.is_dispatch) return x.cs ? 5 : 4;   // (dispatches after the draws: those that ran no thread first)
        const bool ran = x.vs || x.mesh || x.task;
        return !ran ? 2 : !x.clip_in ? 0 : !x.fs ? 1 : 3;
    };
    std::stable_sort(rows.begin(), rows.end(), [&](const auto& a, const auto& b) { return rank(a.second) < rank(b.second); });
    const std::string path = std::string(dir) + "/draw_stats_" + std::to_string(at) + ".txt";
    if (FILE* f = fopen(path.c_str(), "wb")) {
        fprintf(f, "# frame %lld: %u draws, %zu programs (query result %d). kind prog draws | vs task mesh | clip_in clip_out | fs | note\n",
                (long long)at, n, rows.size(), (int)res);
        for (const auto& [prog, x] : rows) {
            const int k = rank(x);
            if (x.is_dispatch) {   // (compute: its dispatches, the threads they ran)
                fprintf(f, "comp %016llx %6llu | cs threads %12llu | %s%s\n", (unsigned long long)prog, (unsigned long long)x.draws,
                        (unsigned long long)x.cs, k == 4 ? "NO THREADS" : "", (x.indirect ? " (indirect)" + x.args : x.args).c_str());
                continue;
            }
            fprintf(f, "%s %016llx %6llu | %10llu %8llu %10llu | %10llu %10llu | %11llu | %s%s\n", x.is_mesh ? "mesh" : "draw",
                    (unsigned long long)prog, (unsigned long long)x.draws, (unsigned long long)x.vs, (unsigned long long)x.task,
                    (unsigned long long)x.mesh, (unsigned long long)x.clip_in, (unsigned long long)x.clip_out,
                    (unsigned long long)x.fs, k == 0 ? "RAN, NO PRIMITIVES" : k == 1 ? "primitives, no fragments" : k == 2 ? "no shader work" : "",
                    x.indirect ? (" (indirect)" + x.args).c_str() : "");
        }
        // who binds each indirect draw's argument words in this frame: written (W) or only read (r), by which programs
        std::vector<StatsBind> binds;
        {
            std::lock_guard bl(stats_bind_mu);
            binds = stats_binds;
        }
        // (PS5_Hookshot) RX_VK_DRAW_STATS_ADDRS=<gpu address>,...: every binding of this frame that holds one of them: who reads
        // and who writes a buffer, when the question is which program should have filled it
        if (const char* want = getenv("RX_VK_DRAW_STATS_ADDRS")) {
            for (const char* q = want; *q;) {
                char* end;
                const uint64_t a = strtoull(q, &end, 16);
                if (end == q) break;
                q = *end ? end + 1 : end;
                fprintf(f, "\n# bindings that hold %#llx:\n", (unsigned long long)a);
                std::vector<std::tuple<uint64_t, int, uint64_t, uint64_t, bool>> seen;
                for (const StatsBind& b : binds) {
                    if (!b.addr || a < b.addr || a >= b.addr + b.size) continue;
                    const std::tuple<uint64_t, int, uint64_t, uint64_t, bool> k{b.prog, b.stage, b.addr, b.size, b.written};
                    if (std::find(seen.begin(), seen.end(), k) != seen.end()) continue;
                    seen.push_back(k);
                    fprintf(f, "  %016llx s%d %s %#llx +%#llx  from c%u+%#x%s\n", (unsigned long long)b.prog, b.stage, b.written ? "W" : "r",
                            (unsigned long long)b.addr, (unsigned long long)b.size, b.cbuf, b.off, b.table ? " (table entry)" : "");
                }
            }
        }
        // (RX_VK_DRAW_STATS_PROGS=<key>,...: every storage buffer those programs bound in this frame)
        if (const char* want = getenv("RX_VK_DRAW_STATS_PROGS")) {
            for (const char* q = want; *q;) {
                char* end;
                const uint64_t k = strtoull(q, &end, 16);
                if (end == q) break;
                q = *end ? end + 1 : end;
                fprintf(f, "\n# bindings of %016llx:\n", (unsigned long long)k);
                std::vector<std::pair<uint64_t, uint64_t>> seen;
                for (const StatsBind& b : binds) {
                    const std::pair<uint64_t, uint64_t> slot{b.addr ^ ((uint64_t)b.off << 40) ^ ((uint64_t)b.cbuf << 56), b.size};
                    if (b.prog != k || std::find(seen.begin(), seen.end(), slot) != seen.end()) continue;
                    seen.push_back(slot);
                    fprintf(f, "  s%d %s %#llx +%#llx  from c%u+%#x (raw %#llx)%s%s\n", b.stage, b.written ? "W" : "r",
                            (unsigned long long)b.addr, (unsigned long long)b.size, b.cbuf, b.off, (unsigned long long)b.raw,
                            b.table ? " (table entry)" : "", !b.addr ? "  <-- UNRESOLVED" : "");
                }
            }
        }
        {
            std::lock_guard bl(stats_bind_mu);
            for (const std::string& d : stats_dumps) fprintf(f, "\n%s", d.c_str());
            for (const GpuDumpRec& r : stats_gpu_recs) {   // (as the GPU held them after the wanted draws)
                if (!stats_gpu_map) break;
                const uint32_t* w = (const uint32_t*)(stats_gpu_map + (size_t)r.slot * kGpuDumpSlot);
                uint64_t nonzero = 0;
                uint32_t first = UINT32_MAX;
                for (uint32_t i = 0; i < r.bytes / 4; i++)
                    if (w[i]) nonzero++, first = std::min(first, i);
                fprintf(f, "\n%016llx s%d ssbo%d at %#llx AS THE GPU HELD IT after the %s (%llu of %u words non-zero, first at +%x):\n",
                        (unsigned long long)r.prog, r.stage, r.index, (unsigned long long)r.addr, r.stage == 5 ? "dispatch" : "draw",
                        (unsigned long long)nonzero, r.bytes / 4, first == UINT32_MAX ? 0 : first * 4);
                const uint32_t from = first == UINT32_MAX ? 0 : first & ~3u;
                for (uint32_t i = from; i + 4 <= r.bytes / 4 && i < from + 64; i += 4)
                    fprintf(f, "  +%05x: %08x %08x %08x %08x\n", i * 4, w[i], w[i + 1], w[i + 2], w[i + 3]);
            }
        }
        // (second level) pointers found in compute programs' pointer table regions that no binding or region of theirs covers
        {
            std::lock_guard bl(stats_bind_mu);
            std::map<uint64_t, std::vector<std::pair<uint64_t, uint64_t>>> by;   // program -> (region, pointer)
            for (const StatsPtr& q : stats_ptrs2) by[q.prog].emplace_back(q.in_buffer, q.value);
            fprintf(f, "\n# second-level pointers no binding covers: %zu programs\n", by.size());
            for (auto& [prog, v] : by) {
                std::sort(v.begin(), v.end());
                v.erase(std::unique(v.begin(), v.end()), v.end());
                std::string t;
                for (size_t i = 0; i < v.size() && i < 10; i++) {
                    char b[96];
                    snprintf(b, sizeof b, " %#llx(in %#llx, pool end %#llx)", (unsigned long long)v[i].second,
                             (unsigned long long)v[i].first, (unsigned long long)gpu_pool_end(v[i].second));
                    t += b;
                }
                fprintf(f, "  %016llx %zu pointers:%s\n", (unsigned long long)prog, v.size(), t.c_str());
            }
        }
        // (RX_VK_MISS_LOG) the global memory accesses no binding held, since the capture was armed, by program: how many,
        // and the first addresses with the pool each lies in
        {
            std::lock_guard ml(miss_mu);
            std::vector<std::pair<uint32_t, uint64_t>> rows;   // (misses, program)
            const uint32_t slice_words = miss_slice_bytes() / 4;
            if (miss_map)
                for (const auto& [prog, slot] : miss_slot)
                    if (const uint32_t m = miss_map[(size_t)slot * slice_words]) rows.emplace_back(m, prog);
            std::sort(rows.rbegin(), rows.rend());
            fprintf(f, "\n# global memory misses (RX_VK_MISS_LOG): %zu programs\n", rows.size());
            for (const auto& [m, prog] : rows) {
                const uint32_t* w = miss_map + (size_t)miss_slot[prog] * slice_words;
                std::string addrs;
                std::vector<uint64_t> uniq;
                for (uint32_t i = 0; i < std::min<uint32_t>(m, 63); i++) {
                    const uint64_t a = w[1 + 2 * i] | (uint64_t)w[2 + 2 * i] << 32;
                    if (std::find(uniq.begin(), uniq.end(), a) != uniq.end() || uniq.size() >= 12) continue;
                    uniq.push_back(a);
                    char t[64];
                    snprintf(t, sizeof t, " %#llx(pool end %#llx)", (unsigned long long)a, (unsigned long long)gpu_pool_end(a));
                    addrs += t;
                }
                fprintf(f, "  %016llx %u misses:%s\n", (unsigned long long)prog, m, addrs.c_str());
            }
        }
        if (getenv("RX_VK_BLOCK_PROBE") && miss_map) {   // (EvilOOT) the probed programs' blocks: invocations that entered each
            std::lock_guard ml(miss_mu);
            const uint32_t slice_words = miss_slice_bytes() / 4;
            for (const auto& [prog, slot] : miss_slot) {
                const uint32_t* w = miss_map + (size_t)slot * slice_words;
                fprintf(f, "\n# block probe %016llx (invocations entering IR Block $n, since the frame was armed)\n", (unsigned long long)prog);
                for (uint32_t b = 0; 128 + b < slice_words; b++)
                    if (w[128 + b]) fprintf(f, "  $%u %u\n", b, w[128 + b]);
            }
        }
        if (const std::vector<uint64_t>& w = watch_addrs(); !w.empty() && stats_watch_map) {   // (RX_VK_WATCH_ADDRS)
            fprintf(f, "\n# watched addresses: bindings over them this frame (W written; tables left out)\n");
            for (const uint64_t a : w) {
                std::vector<std::string> seen;
                for (const StatsBind& b : binds) {
                    if (b.table || !b.addr || a < b.addr || a >= b.addr + b.size) continue;
                    char t[96];
                    snprintf(t, sizeof t, "%s%016llx@s%d[%#llx+%#llx]", b.written ? "W:" : "r:", (unsigned long long)b.prog, b.stage,
                             (unsigned long long)b.addr, (unsigned long long)b.size);
                    if (std::find(seen.begin(), seen.end(), t) == seen.end() && seen.size() < 40) seen.push_back(t);
                }
                fprintf(f, "  @%llx:", (unsigned long long)a);
                for (const std::string& s2 : seen) fprintf(f, " %s", s2.c_str());
                fprintf(f, "\n");
            }
            fprintf(f, "\n# watched addresses, after each dispatch (shown where they changed; #n = its place in the frame)\n");
            std::vector<std::array<uint32_t, 4>> last(w.size(), {0xEEEEEEEEu, 0xEEEEEEEEu, 0xEEEEEEEEu, 0xEEEEEEEEu});
            for (uint32_t i = 0; i < n; i++) {
                if (!stats_meta[i].dispatch) continue;
                for (size_t k = 0; k < w.size(); k++) {
                    const uint32_t* v = stats_watch_map + ((size_t)i * kWatchMax + k) * 4;
                    if (v[0] == 0xEEEEEEEEu && v[1] == 0xEEEEEEEEu) continue;   // (not copied)
                    std::array<uint32_t, 4> now{v[0], v[1], v[2], v[3]};
                    if (now == last[k]) continue;
                    fprintf(f, "  #%u %016llx: @%llx = %u %u %u %u (was %u %u %u %u)\n", i, (unsigned long long)stats_meta[i].prog,
                            (unsigned long long)w[k], now[0], now[1], now[2], now[3], last[k][0], last[k][1], last[k][2], last[k][3]);
                    last[k] = now;
                }
            }
        }
        // (census) single storage buffer descriptors that resolved to nothing in this frame, by program and slot: a shader
        // that reads or writes a buffer it was never given. Empty table entries are left out (tables have holes).
        {
            std::map<std::tuple<uint64_t, int, uint32_t, uint32_t>, std::tuple<uint64_t, bool, uint64_t, uint64_t, int>> unresolved;
            for (const StatsBind& b : binds)   // (-> raw, written, the uniform buffer's address and size, times seen)
                if (!b.table && !b.addr) {
                    auto& e = unresolved[{b.prog, b.stage, b.cbuf, b.off}];
                    e = {b.raw, b.written, b.vkbuf, b.vkoff, std::get<4>(e) + 1};
                }
            fprintf(f, "\n# unresolved single descriptors: %zu\n", unresolved.size());
            for (const auto& [k, v] : unresolved)
                fprintf(f, "  %016llx s%d c%u+%#x raw %#llx %s (x%d; from the uniform buffer at %#llx size %#llx)\n",
                        (unsigned long long)std::get<0>(k), std::get<1>(k), std::get<2>(k), std::get<3>(k),
                        (unsigned long long)std::get<0>(v), std::get<1>(v) ? "WRITTEN" : "read", std::get<4>(v),
                        (unsigned long long)std::get<2>(v), (unsigned long long)std::get<3>(v));
        }
        fprintf(f, "\n# indirect arguments: the storage buffers of this frame that hold them (%zu bindings noted)\n", binds.size());
        std::vector<uint64_t> done;
        for (uint32_t i = 0; i < n; i++) {
            const StatsMeta& m = stats_meta[i];
            if (!m.indirect || std::find(done.begin(), done.end(), m.args_addr) != done.end()) continue;
            done.push_back(m.args_addr);
            std::string who;
            std::vector<std::pair<uint64_t, bool>> seen;
            for (const StatsBind& b : binds) {
                if (m.args_addr < b.addr || m.args_addr >= b.addr + b.size) continue;
                const std::pair<uint64_t, bool> k{b.prog, b.written};
                if (std::find(seen.begin(), seen.end(), k) != seen.end()) continue;
                seen.push_back(k);
                char t[160];
                // (vk: the Vulkan buffer and the offset in it this binding gives the argument words; the read's own after the
                // list: different ones mean two copies of the same memory)
                snprintf(t, sizeof t, " %s%016llx@s%d[%#llx+%#llx]%s vk %llx+%#llx", b.written ? "W:" : "r:", (unsigned long long)b.prog,
                         b.stage, (unsigned long long)b.addr, (unsigned long long)b.size, b.table ? "(table)" : "",
                         (unsigned long long)b.vkbuf, (unsigned long long)(b.vkoff + (m.args_addr - b.addr)));
                if (who.size() < 3000) who += t;
            }
            fprintf(f, "args %#llx (draw prog %016llx, read from vk %llx+%#llx):%s\n", (unsigned long long)m.args_addr,
                    (unsigned long long)m.prog, (unsigned long long)m.args_vkbuf, (unsigned long long)m.args_vkoff,
                    who.empty() ? " NO BINDING HOLDS THEM" : who.c_str());
            // (and the dispatches whose small buffers hold a pointer into the buffer around them: 1 MB either side)
            std::string ptr_who;
            std::vector<uint64_t> pseen;
            for (const StatsPtr& q : stats_ptrs) {
                if (q.value + (1ull << 20) < m.args_addr || q.value > m.args_addr + (1ull << 20)) continue;
                if (std::find(pseen.begin(), pseen.end(), q.prog ^ q.value) != pseen.end()) continue;
                pseen.push_back(q.prog ^ q.value);
                char t[96];
                snprintf(t, sizeof t, " %016llx(%#llx in %#llx)", (unsigned long long)q.prog, (unsigned long long)q.value,
                         (unsigned long long)q.in_buffer);
                if (ptr_who.size() < 1200) ptr_who += t;
            }
            if (!ptr_who.empty()) fprintf(f, "     pointed to by:%s\n", ptr_who.c_str());
        }
        fclose(f);
    }
    logf("vk: draw stats: frame %lld, %u draws of %zu programs -> %s", (long long)at, n, rows.size(), path.c_str());
    stats_frame.store(-1);   // (ready for another trigger)
}
/// One draw's query, ended on every way out of draw()
struct StatsQuery {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    uint32_t index = 0;
    alignas(DrawArgs) unsigned char own_buf[sizeof(DrawArgs)];
    const DrawArgs* draw = nullptr;
    StatsQuery(VkCommandBuffer c, uint64_t prog, const DrawArgs& d) { begin(c, prog, d, false, nullptr); }
    /// a compute dispatch: its grid, or its indirect arguments (12 bytes, read back as a draw's)
    StatsQuery(VkCommandBuffer c, uint64_t prog, uint64_t indirect, uint32_t x, uint32_t y, uint32_t z) {
        if (stats_dir()) watch_note(prog, indirect);
        DrawArgs d{};
        d.indirect = indirect;
        const uint32_t grid[3] = {x, y, z};
        begin(c, prog, d, true, grid);
    }
    void begin(VkCommandBuffer c, uint64_t prog, const DrawArgs& d, bool dispatch, const uint32_t* grid) {
        if (!stats_dir() || !stats_pool) return;
        const int64_t at = stats_frame.load(std::memory_order_relaxed);
        if (at < 0 || (int64_t)texture_frame_no() != at || stats_written.load(std::memory_order_relaxed)) return;
        const uint32_t i = stats_used.fetch_add(1);
        if (i >= kStatsQueries) return;
        stats_meta[i] = {prog, (uint8_t)d.mesh, (uint8_t)(d.indirect != 0), (uint8_t)d.indexed, 0, d.count, d.instances, d.max,
                         d.stride, d.count_addr, d.indirect, {}, 0, (uint8_t)dispatch, {}, 0, 0};
        if (grid) std::memcpy(stats_meta[i].grid, grid, sizeof stats_meta[i].grid);
        if (d.indirect) {
            host->gpu_read(d.indirect, stats_meta[i].guest, dispatch ? 12 : 16);
            if (d.count_addr) host->gpu_read(d.count_addr, &stats_meta[i].guest_count, 4);
        }
        DrawArgs* own = ::new (static_cast<void*>(own_buf)) DrawArgs(d);
        draw = own;
        is_dispatch = dispatch;
        if (dispatch) copy_args(c, *own, i);   // (before the dispatch: outside any pass already)
        vkCmdBeginQuery(c, stats_pool, i, 0);
        cmd = c, index = i;
    }
    bool is_dispatch = false;
    const NvnState* state = nullptr;   // (a wanted draw: its mesh stage's storage buffers copied from the GPU after it)
    uint64_t prog = 0;
    ~StatsQuery() {
        if (!cmd) return;
        vkCmdEndQuery(cmd, stats_pool, index);
        if (!is_dispatch) copy_args(cmd, *draw, index);   // (a dispatch's were copied before it ran: begin)
        if (is_dispatch) copy_watch(cmd, index);
        if (state) gpu_dump(cmd, *state, prog, is_dispatch);
    }
    /// (RX_VK_DRAW_STATS_PROGS) the first 1 KB of each storage buffer of the mesh stage, as the GPU holds it after the draw,
    /// once per program: into stats_gpu (host-visible), printed with the report beside the memory view
    static void gpu_dump(VkCommandBuffer cmd, const NvnState& s, uint64_t prog, bool is_dispatch_dump = false);
    static void copy_args(VkCommandBuffer cmd, const DrawArgs& d, uint32_t index);
    static void copy_watch(VkCommandBuffer cmd, uint32_t index);
};
void StatsQuery::copy_watch(VkCommandBuffer cmd, uint32_t index) {
    const std::vector<uint64_t>& w = watch_addrs();
    if (w.empty() || !stats_watch) return;
    end_pass(cmd);
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT, mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1, di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &di);
    for (size_t k = 0; k < w.size(); k++) {
        const BufferRef r = gpu_buffer_bind(w[k], 16, false);
        if (!r) continue;
        VkBufferCopy c{r.offset, ((VkDeviceSize)index * kWatchMax + k) * 16, 16};
        vkCmdCopyBuffer(cmd, r.buffer, stats_watch, 1, &c);
    }
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT, mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_HOST_BIT;
    mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_HOST_READ_BIT;
    vkCmdPipelineBarrier2(cmd, &di);
}
void StatsQuery::gpu_dump(VkCommandBuffer cmd, const NvnState& s, uint64_t prog, bool is_dispatch_dump) {
    std::lock_guard bl(stats_bind_mu);
    for (const GpuDumpRec& r : stats_gpu_recs)
        if (r.prog == prog) return;
    if (!stats_gpu) {
        void* m = nullptr;
        if (!create_buffer((uint64_t)kGpuDumpSlot * kGpuDumpSlots, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, stats_gpu, stats_gpu_mem, &m))
            return;
        stats_gpu_map = (uint8_t*)m;
    }
    end_pass(cmd);
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT, mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1, di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &di);
    for (const int stage : {7, 6, 5})
        for (int i = 0; i < 16; i++) {
            if ((stage == 5) != is_dispatch_dump) continue;   // (EvilOOT: a dispatch's own, stage 5)
            const nvn_p_bind_buf& b = s.ssbo[stage][i];
            if (!b.addr || !b.size || stats_gpu_recs.size() >= kGpuDumpSlots) continue;
            const uint32_t bytes = (uint32_t)std::min<uint64_t>(b.size, kGpuDumpSlot) & ~3u;
            const BufferRef r = gpu_buffer_bind(b.addr, bytes, false);
            if (!r) continue;
            const uint32_t slot = (uint32_t)stats_gpu_recs.size();
            VkBufferCopy c{r.offset, (VkDeviceSize)slot * kGpuDumpSlot, bytes};
            vkCmdCopyBuffer(cmd, r.buffer, stats_gpu, 1, &c);
            stats_gpu_recs.push_back({prog, b.addr, slot, bytes, stage, i});
        }
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT, mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_HOST_BIT;
    mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_HOST_READ_BIT;
    vkCmdPipelineBarrier2(cmd, &di);
}
/// The arguments as the GPU holds them: copied outside the pass, which the next draw opens again, as RX_VK_DUMP_EACH
/// does. A dispatch's before the dispatch (what it launched with: it may reset them itself), a draw's after it.
// (longshot) A draw's occlusion query (vk_replay.cpp, RX_VK_OCC_QUERIES). A query only says something when its draw drew: it
// is begun just before the draw command is recorded (issue), inside the draw's pass, and ended as draw() returns. A draw
// that returns before its command, or whose vertex input could not all be bound (zero_buffer in its place: drop), never
// begins it: the query has no result, and its report stays "visible" (occ_collect). An empty query ended would read 0, an
// object hidden that may be in view. Made after StatsQuery, so it ends first: StatsQuery's end copies outside the pass.
enum OccNotBegun { kOccReturned, kOccVertexInput, kOccTaskBatches };
std::atomic<uint64_t> occ_not_begun[3];
struct OccGuard {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkQueryPool pool = VK_NULL_HANDLE;
    uint32_t q = 0;
    bool begun = false;
    OccGuard(VkCommandBuffer c, const DrawArgs& d) : cmd(c), pool(d.occ_pool), q(d.occ_query) {}
    OccGuard(const OccGuard&) = delete;
    OccGuard& operator=(const OccGuard&) = delete;
    /// the draw command comes next: its query begins
    void issue() {
        if (!pool || begun) return;
        vkCmdBeginQuery(cmd, pool, q, dev.occlusion_precise ? VK_QUERY_CONTROL_PRECISE_BIT : 0);
        begun = true;
    }
    /// the draw's count would not be the game's (why: OccNotBegun): its query is never begun
    void drop(OccNotBegun why) {
        if (!pool || begun) return;
        occ_not_begun[why].fetch_add(1, std::memory_order_relaxed);
        pool = VK_NULL_HANDLE;
    }
    ~OccGuard() {
        if (begun) vkCmdEndQuery(cmd, pool, q);
        else drop(kOccReturned);
    }
};

void StatsQuery::copy_args(VkCommandBuffer cmd, const DrawArgs& d, uint32_t index) {
    {
        if (!d.indirect || !stats_args) return;
        const BufferRef args = gpu_buffer_bind(d.indirect, 16, false);
        const BufferRef cnt = d.count_addr ? gpu_buffer_bind(d.count_addr, 4, false) : BufferRef{};
        if (!args) return;
        stats_meta[index].args_vkbuf = (uint64_t)(uintptr_t)args.buffer, stats_meta[index].args_vkoff = args.offset;
        end_pass(cmd);
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT, mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.memoryBarrierCount = 1, di.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(cmd, &di);
        VkBufferCopy c{args.offset, (VkDeviceSize)index * 32, 16};
        vkCmdCopyBuffer(cmd, args.buffer, stats_args, 1, &c);
        if (cnt) {
            VkBufferCopy cc{cnt.offset, (VkDeviceSize)index * 32 + 16, 4};
            vkCmdCopyBuffer(cmd, cnt.buffer, stats_args, 1, &cc);
        }
        VkMemoryBarrier2 back{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        back.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT, back.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        back.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_HOST_BIT;
        back.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_HOST_READ_BIT;
        di.pMemoryBarriers = &back;
        vkCmdPipelineBarrier2(cmd, &di);
        stats_meta[index].args_read = 1;
    }
}
} // namespace
/// (longshot) the occlusion queries draw() left unbegun since the last call, by why (vk_draw.h)
void occ_draw_counts(uint64_t out[3]) {
    for (int i = 0; i < 3; i++) out[i] = occ_not_begun[i].exchange(0, std::memory_order_relaxed);
}

// ---- (EvilOOT) NVN2's indirect mesh draws in Vulkan's layout ----
// NVN2 keeps an indirect mesh draw as {task count, first task} (as its direct DrawMeshTasks(first, count) and NVIDIA's
// mesh shading always did); vkCmdDrawMeshTasksIndirectEXT reads {x, y, z} workgroups. Read as they were, "7 tasks from 0"
// was 7 x 0 x 1: no work, so every GPU-built mesh draw (OoT's foliage, grass, falling leaves, fireflies) drew nothing even
// once its counts were right. Before each, outside the pass, its records go to a ring as {count, 1, 1} (a fill of 1s,
// then each record's count word copied over x). RX_VK_MESH_IND_COUNT_WORD=1 takes the second word for the count
// instead; RX_VK_MESH_IND_RAW=1 draws from the records as they are, as before. A first task other than 0 has no Vulkan
// counterpart (as for the direct draws: drawn from 0).
namespace {
constexpr uint64_t kMeshRingNative = 4ull << 20;
// (base PS5: with the mesh fallback each draw also keeps its count word and 32 bytes a record for the gate, so the ring is
// four times as large, to come round after as many draws)
uint64_t mesh_ring_bytes() { return dev.mesh_fallback ? kMeshRingNative * 4 : kMeshRingNative; }
VkBuffer mesh_ring = VK_NULL_HANDLE;
VmaAllocation mesh_ring_mem = nullptr;
std::mutex mesh_ring_mu;
uint64_t mesh_ring_at = 0;
thread_local VkBuffer mesh_conv_buf = VK_NULL_HANDLE;   // (the converted records for the draw in progress)
thread_local uint64_t mesh_conv_off = 0;
thread_local uint32_t mesh_conv_n = 0;   // (base PS5: how many records the ring holds for it)
thread_local bool mesh_conv_counted = false;   // (and its count word after them)
} // namespace
/// (base PS5) RX_VK_FB_MULTI=1: the mesh fallback draws an indirect draw record by record (one dispatch pair and one draw
/// each), and one with a count buffer too, its records past the count given 0 workgroups on the GPU (meshfb_gate.comp).
/// Without it the fallback drew only the first record of an indirect draw and left out every draw with a count buffer:
/// most of the GPU-culled foliage on the base console. RX_VK_FB_MAX_DRAWS: the records a draw is taken to (default 16, to be
/// sure on the base console until a run shows how many records the game's draws hold; the log says how many were cut).
bool fb_multi_on() {
    static const bool v = [] {
        const char* e = getenv("RX_VK_FB_MULTI");
        const bool on = e && atoi(e) != 0;
        if (dev.mesh_fallback) logf("vk: mesh fallback: indirect draws record by record, count buffers included %s (RX_VK_FB_MULTI)", on ? "on" : "off");
        return on;
    }();
    return v;
}
uint32_t fb_max_draws() {
    static const uint32_t v = getenv("RX_VK_FB_MAX_DRAWS") ? (uint32_t)std::clamp(atoi(getenv("RX_VK_FB_MAX_DRAWS")), 1, 4096) : 16u;
    return v;
}
std::atomic<uint64_t> fb_st_draws{0}, fb_st_subs{0}, fb_st_counted{0}, fb_st_cut{0}, fb_st_gate_fail{0};
namespace {
VkPipeline fb_gate_pipeline = VK_NULL_HANDLE;
VkPipelineLayout fb_gate_layout = VK_NULL_HANDLE;
std::once_flag fb_gate_once;
bool fb_gate_ready() {
    std::call_once(fb_gate_once, [] {
        const VkPushConstantRange r{VK_SHADER_STAGE_COMPUTE_BIT, 0, 32};
        VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        li.pushConstantRangeCount = 1, li.pPushConstantRanges = &r;
        if (vkCreatePipelineLayout(dev.device, &li, nullptr, &fb_gate_layout) != VK_SUCCESS) return;
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize = sizeof MESHFB_GATE_COMP_SPV, mi.pCode = MESHFB_GATE_COMP_SPV;
        VkShaderModule m = VK_NULL_HANDLE;
        if (vkCreateShaderModule(dev.device, &mi, nullptr, &m) != VK_SUCCESS) return;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT, ci.stage.module = m, ci.stage.pName = "main";
        ci.layout = fb_gate_layout;
        if (vkCreateComputePipelines(dev.device, VK_NULL_HANDLE, 1, &ci, nullptr, &fb_gate_pipeline) != VK_SUCCESS)
            fb_gate_pipeline = VK_NULL_HANDLE;
        vkDestroyShaderModule(dev.device, m, nullptr);
        logf("vk: mesh fallback: record gate %s", fb_gate_pipeline ? "ready" : "could not be made: indirect fallback draws stay as before");
    });
    return fb_gate_pipeline != VK_NULL_HANDLE;
}
uint64_t mesh_ring_address = 0;
bool mesh_indirect_convert(VkCommandBuffer cmd, const DrawArgs& d) {
    mesh_conv_buf = VK_NULL_HANDLE;
    mesh_conv_n = 0, mesh_conv_counted = false;
    static const bool raw = getenv("RX_VK_MESH_IND_RAW") && atoi(getenv("RX_VK_MESH_IND_RAW")) != 0;
    static const uint32_t word = getenv("RX_VK_MESH_IND_COUNT_WORD") ? (uint32_t)atoi(getenv("RX_VK_MESH_IND_COUNT_WORD")) & 3 : 0;
    // (amd-fix: the rewrite with the firsts in the draw does it, RX_VK_MESH_ARGS; this one drew every draw from its first 0)
    static const bool rewrite = getenv("RX_VK_MESH_ARGS") && atoi(getenv("RX_VK_MESH_ARGS")) != 0;   // (sharkiix version: off, as upstream)
    if (raw || rewrite || !d.mesh || !d.indirect) return false;
    PROF_EXACT();   // (a pass ended and three barriers: not one of the cheap per-draw steps PROF_DRAW samples)
    const uint32_t n = (uint32_t)std::clamp(d.max, 1, 4096);
    const uint32_t stride = d.stride > 0 ? (uint32_t)d.stride : 8;
    const BufferRef args = gpu_buffer_bind(d.indirect, (uint64_t)(n - 1) * stride + 4 * (word + 1), false);
    if (!args) return false;
    uint64_t off;
    {
        std::lock_guard lk(mesh_ring_mu);
        if (!mesh_ring) {
            void* unused = nullptr;
            // (base PS5: storage and an address too, for the fallback's count gate, which writes the records in place)
            const VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                             (dev.mesh_fallback ? VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                                                  VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0);
            if (!create_buffer(mesh_ring_bytes(), usage, false, mesh_ring, mesh_ring_mem, &unused))
                return false;
            if (dev.mesh_fallback) {
                VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
                ai.buffer = mesh_ring;
                mesh_ring_address = vkGetBufferDeviceAddress(dev.device, &ai);
            }
        }
        const uint64_t bytes = ((uint64_t)n * 12 + 4 + (dev.mesh_fallback ? (uint64_t)n * 32 : 0) + 15) & ~15ull;   // (base PS5: the count word, then the gate's arguments)
        if (mesh_ring_at + bytes > mesh_ring_bytes()) mesh_ring_at = 0;   // (4 MB, 16 with the fallback: frames of draws before it comes round)
        off = mesh_ring_at;
        mesh_ring_at += bytes;
    }
    end_pass(cmd);
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1, di.pMemoryBarriers = &mb;
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier2(cmd, &di);
    vkCmdFillBuffer(cmd, mesh_ring, off, (uint64_t)n * 12, 1u);
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, mb.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier2(cmd, &di);
    std::vector<VkBufferCopy> regions(n);
    for (uint32_t i = 0; i < n; i++) regions[i] = {args.offset + (uint64_t)i * stride + 4 * word, off + (uint64_t)i * 12, 4};
    vkCmdCopyBuffer(cmd, args.buffer, mesh_ring, n, regions.data());
    // (base PS5, RX_VK_FB_MULTI) a fallback draw with a count buffer: its count word right after the records, for the
    // fallback's gate (fallback_record, meshfb_gate.comp)
    bool counted = false;
    if (d.count_addr && dev.mesh_fallback && fb_multi_on() && mesh_ring_address) {
        const BufferRef cnt = gpu_buffer_bind(d.count_addr, 4, false);
        if (cnt) {
            const VkBufferCopy c{cnt.offset, off + (uint64_t)n * 12, 4};
            vkCmdCopyBuffer(cmd, cnt.buffer, mesh_ring, 1, &c);
            counted = true;
        } else {
            fb_st_gate_fail++;
        }
    }
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | (counted ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : 0ull);
    mb.dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | (counted ? VK_ACCESS_2_SHADER_READ_BIT : 0ull);
    vkCmdPipelineBarrier2(cmd, &di);
    mesh_conv_buf = mesh_ring, mesh_conv_off = off, mesh_conv_n = counted || !d.count_addr ? n : 0, mesh_conv_counted = counted;
    return true;
}
} // namespace
// (longshot) NVN's indirect mesh draws hold (count, first) and Vulkan's (x, y, z): given as they were, every one drew y = first = 0 workgroups,
// with no error. They are most of the game's vegetation: the forest's trees, ferns and grass (GPU culling writes their counts, so they can only
// be moved on the GPU): each count is copied into this buffer of (count, 1, 1) just before its draw. The GPU runs the copies and draws in
// order, so a slot used again is safe. A first other than 0 has no Vulkan counterpart.
constexpr uint32_t kMeshArgs = 1u << 19;   // (a ring: entries are reused 262144 draws on, frames after the GPU read them; ranges start in its first half)
VkBuffer mesh_args_buffer = VK_NULL_HANDLE;
VmaAllocation mesh_args_alloc = nullptr;
uint32_t* mesh_args_words = nullptr;
uint64_t mesh_args_address = 0;   // (its device address: a task program reads its draw's first workgroup at + 12, + 16 per draw)
// (longshot) Indirect mesh draws' arguments, 16 bytes each as Vulkan takes them with the first after: {count, 1, 1, first}. NVN's are
// {count, 0, 0, first}: as they lay, every foliage draw had no workgroups in y and z and drew nothing. Entry 0 stays {0, 1, 1, 0}: the
// first of draws that have none
bool mesh_args_ready() {
    static const bool ok = [] {
        void* mapped = nullptr;
        if (!create_buffer((uint64_t)kMeshArgs * 16,
                           VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, true,
                           mesh_args_buffer, mesh_args_alloc, &mapped))
            return false;
        const auto discard = [] {
            destroy_buffer(mesh_args_buffer, mesh_args_alloc);
            mesh_args_buffer = VK_NULL_HANDLE;
            mesh_args_alloc = nullptr;
            mesh_args_words = nullptr;
            mesh_args_address = 0;
            return false;
        };
        if (!mapped) return discard();
        uint32_t* w = (uint32_t*)mapped;
        mesh_args_words = w;
        for (uint32_t i = 0; i < kMeshArgs; i++) w[i * 4] = 0, w[i * 4 + 1] = 1, w[i * 4 + 2] = 1, w[i * 4 + 3] = 0;
        VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        da.buffer = mesh_args_buffer;
        mesh_args_address = vkGetBufferDeviceAddress(dev.device, &da);
        if (!mesh_args_address) return discard();
        return true;
    }();
    return ok;
}
uint32_t mesh_args_take(uint32_t n) {   // (n entries of the ring, never entry 0; n at most kMeshArgs / 2)
    // (a fixed modulus: with one that changed with n, two draws close together could be given overlapping entries)
    static std::atomic<uint32_t> next{1};
    n = std::clamp<uint32_t>(n, 1, kMeshArgs / 2);
    const uint32_t at = next.fetch_add(n) % (kMeshArgs / 2);
    return at + 1;
}

struct KeptVertex {
    uint64_t addr = 0, size = 0, stamp = 0;
    BufferRef ref{};
    int ok = 0;
};
thread_local KeptVertex kept_vb[16];

// ---- (longshot, issue 640) a GPU without mesh shaders: the task and mesh stages as compute dispatches and a
// generated vertex stage, drawn through an ordinary graphics pipeline. Records and payloads live in two buffers a
// recording thread reuses draw after draw (one pair, not one a program: see below); the commands are ordered, so each
// dispatch runs after the last draw that read them.
namespace {
// (one pair for every fallback program a recording thread draws, not a pair a program: 95 programs' pairs were ~2.2 GB of
// VRAM on an RX 5500M, and when VRAM ran out a program's pair could not be made and its draws stopped for good. Each draw
// clears the slots it runs and a barrier orders it after the draw before, so every program can use the same records.)
struct FallbackBuffers {
    VkBuffer records = VK_NULL_HANDLE, payload = VK_NULL_HANDLE;
    VmaAllocation records_mem = nullptr, payload_mem = nullptr;
    uint64_t records_address = 0, payload_address = 0;
    uint64_t records_bytes = 0, payload_bytes = 0;
};
// (grown pairs stay: a command buffer recorded before the growth may still read them)
TLS_OBJECT(fallback_buffers, std::deque<FallbackBuffers>)
// (ProjectReLink da8b11b, adapted) One set of fallback buffers for every recording thread instead of one a thread: ~64 MB of
// records each (MESH_FALLBACK_RECORD_WORDS), so RX_VK_PARALLEL=3's recorders and the submitting thread held ~256 MB where 64 do.
// Each fallback draw resets and writes them between full barriers (ALL_COMMANDS), which order it after every earlier command
// in submission order, the other threads' command buffers included, so threads can share them as programs already do; a
// deque, so a set another thread holds stays where it is when one is added; grown sets are kept, as before.
// RX_VK_FB_SHARED=0: a set a thread, as before
std::deque<FallbackBuffers> fallback_shared_sets;
std::mutex fallback_shared_mu;
bool fallback_shared() {
    static const bool v = !getenv("RX_VK_FB_SHARED") || atoi(getenv("RX_VK_FB_SHARED")) != 0;
    return v;
}
thread_local VkBuffer fallback_draw_records = VK_NULL_HANDLE;   // (the last fallback_record's: its header is the draw's command)
thread_local uint32_t fallback_sub = 0, fallback_subs = 1;   // (base PS5, RX_VK_FB_MULTI: the record this draw() pass is on, of how many)
thread_local bool fallback_multi = false;

uint32_t fallback_task_groups(const Program& p) {
    return Shader::Backend::SPIRV::MESH_FALLBACK_CAPACITY / std::max(1u, p.fallback_task_threads);
}

uint64_t fallback_buffer_address(VkBuffer buffer) {
    VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    info.buffer = buffer;
    return vkGetBufferDeviceAddress(dev.device, &info);
}

bool fallback_buffers_of(const Program& p, FallbackBuffers*& out) {
    if (!p.fallback_vertices_per_workgroup || !p.fallback_record_words) return false;
    const uint64_t capacity = Shader::Backend::SPIRV::MESH_FALLBACK_CAPACITY;
    // (the header, the draw's command, the allocator and the mesh dispatch, and then a fixed area every program takes records
    // from, a primitive's corners at a time: only the primitives the mesh workgroups output, not a slot's worst case each.
    // Slots a primitive could fill were ~650 MB for the floor grass's ~13900 slots; it outputs ~17 MB)
    const uint64_t records = (uint64_t)(Shader::Backend::SPIRV::MESH_FALLBACK_HEADER_WORDS +
                                        Shader::Backend::SPIRV::MESH_FALLBACK_RECORD_WORDS) * 4;
    // (per thread, not per program: one program needing more than this is left out instead of taking the budget)
    if (records > (128ull << 20)) return false;
    // (the map, a slot a started mesh workgroup, and a payload a task workgroup, its threads' meshlets sharing it)
    const uint64_t threads = std::max(1u, p.fallback_task_threads);
    const uint64_t payload = p.fallback_task ? capacity * 4 + (capacity + threads - 1) / threads * (uint64_t)p.fallback_payload_words * 4 : 0;
    const bool shared_sets = fallback_shared();   // (ReLink da8b11b)
    std::unique_lock<std::mutex> shared_lk(fallback_shared_mu, std::defer_lock);
    if (shared_sets) shared_lk.lock();
    auto& sets = shared_sets ? fallback_shared_sets : fallback_buffers();
    for (auto it = sets.rbegin(); it != sets.rend(); ++it) {
        if (it->records && it->records_bytes >= records && (!payload || (it->payload && it->payload_bytes >= payload))) {
            out = &*it;
            return true;
        }
    }
    FallbackBuffers f;
    void* mapped = nullptr;
    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    // (only the payload outgrown: the newest pair's records, which every program takes from, go with the bigger payload. Made
    // again, each growth left another 64 MB arena on the thread for the session, that no draw used again)
    const bool shared = !sets.empty() && sets.back().records && sets.back().records_bytes >= records;
    const auto drop_records = [&] {
        if (!shared) destroy_buffer(f.records, f.records_mem);
    };
    if (shared) {
        const FallbackBuffers& last = sets.back();
        f.records = last.records, f.records_mem = last.records_mem;
        f.records_address = last.records_address, f.records_bytes = last.records_bytes;
    } else {
        // (the records' header is the vertex stage's indirect draw and the mesh stage's indirect dispatch)
        if (!create_buffer(records, usage | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false, f.records, f.records_mem, &mapped)) return false;
        f.records_address = fallback_buffer_address(f.records);
        f.records_bytes = records;
        if (!f.records_address) {
            drop_records();
            return false;
        }
    }
    if (payload) {
        if (!create_buffer(payload, usage, false, f.payload, f.payload_mem, &mapped)) {
            drop_records();
            return false;
        }
        f.payload_address = fallback_buffer_address(f.payload);
        f.payload_bytes = payload;
        if (!f.payload_address) {
            destroy_buffer(f.payload, f.payload_mem);
            drop_records();
            return false;
        }
    }
    sets.push_back(f);
    out = &sets.back();
    return true;
}

bool fallback_compute_pipelines(Program& p) {
    static std::mutex mu;
    // (the programs whose compute pipeline the driver refused or faulted on, by key and variant: not tried again. Each try
    // was one more driver fault, on every draw of the program: 12,160 faults for one program in a Kokiri Forest run on
    // RADV, the frame down to 2-3 fps (#1001); on a GTX 1070 the replay stopped presenting after the first one. Left out,
    // the program costs its draws, as the first failure already did)
    static std::set<std::pair<uint64_t, uint64_t>> failed;
    {
        // (the lock covers the set and the program's pipelines, not the compiles: on the workers and in the precompile several
        // programs compile at once, which one lock held through AMD's seconds-long compiles made one at a time. One program is
        // built by one caller: fallback_pipelines_ready and precompile_run take its compute_state first)
        std::lock_guard lk(mu);
        if (!p.fallback_compute.empty()) return true;
        if (failed.count({p.key, p.variant})) return false;
    }
    // (longshot) none of its stages given to a compiler that would never finish one: RADV on GCN 1-4 grew past 25 GB on the two
    // biggest mesh programs and kept the memory on its thread (fallback_size_policy.h). Left out, as a refused one is below.
    // RX_VK_FALLBACK_PHI_LIMIT=<n>: another limit, 0 none
    static const uint32_t phi_limit = [] {
        uint32_t limit = fallback_size::kRadvGcnPhiLimit;
        const char* e = getenv("RX_VK_FALLBACK_PHI_LIMIT");
        if (e && !fallback_size::parse_limit(e, limit)) {
            limit = fallback_size::kRadvGcnPhiLimit;
            logf("vk: RX_VK_FALLBACK_PHI_LIMIT=%s is not a number from 0 to 4294967295: ignored", e);
        }
        if (dev.radv_gcn || e)
            logf("vk: mesh fallback compute stages with more than %u phis are not built on RADV GCN 1-4 cards%s", limit,
                 limit ? "" : " (0: none left out)");
        return limit;
    }();
    for (size_t i = 0; i < p.stages.size(); i++) {
        const Stage& st = p.stages[i];
        if (st.vk_stage != VK_SHADER_STAGE_COMPUTE_BIT || !fallback_size::too_big(dev.radv_gcn, st.phis, phi_limit)) continue;
        {
            std::lock_guard lk(mu);
            failed.insert({p.key, p.variant});
        }
        static std::atomic<int> told{0};
        if (told++ < 8)
            logf("vk: fallback: the compute pipeline of %016llx (stage %zu of %zu, %u phis, the most %u) is not built: RADV on this GCN "
                 "card would not finish it (RX_VK_FALLBACK_PHI_LIMIT); its draws are left out",
                 (unsigned long long)p.key, i, p.stages.size(), st.phis, phi_limit);
        return false;
    }
    std::vector<VkPipeline> made(p.stages.size(), VK_NULL_HANDLE);
    bool any = false;
    for (size_t i = 0; i < p.stages.size(); i++) {
        const Stage& st = p.stages[i];
        if (st.vk_stage != VK_SHADER_STAGE_COMPUTE_BIT) continue;
        any = true;
        VkPipelineShaderStageCreateInfo si{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        si.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        si.module = st.module;
        si.pName = "main";
        pin_subgroup(si);
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage = si;
        ci.layout = p.layout;
        if (dev.task_mesh_fallback || env_on("RX_VK_NOOPT"))
            ci.flags |= VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT;
        if (const VkResult r = cached_compute(&ci, &made[i]); r != VK_SUCCESS) {
            {
                std::lock_guard lk(mu);
                failed.insert({p.key, p.variant});   // (#1317: not compiled again at every draw)
            }
            // (what failed and against which limits: a GTX 1080 Ti's black screen after the intro on v2.0.11 had only "could not be
            // made", the result not said. -77: the driver faulted. The workgroup and shared memory are the mesh stage's, against the GPU's)
            static std::atomic<int> told{0};
            if (told++ < 8)
                logf("vk: fallback: the compute pipeline of %016llx (stage %zu of %zu, workgroup %ux%ux%u, shared memory %u bytes, the GPU's "
                     "most %u bytes and %u invocations) could not be made: %d; its draws are left out",
                     (unsigned long long)p.key, i, p.stages.size(), p.workgroup[0], p.workgroup[1], p.workgroup[2], p.shared_memory,
                     dev.props.limits.maxComputeSharedMemorySize, dev.props.limits.maxComputeWorkGroupInvocations, (int)r);
            for (VkPipeline m : made)
                if (m) vkDestroyPipeline(dev.device, m, nullptr);
            return false;
        }
        pcache_built_since_save++;
    }
    if (!any) return false;
    std::lock_guard lk(mu);
    p.fallback_compute = std::move(made);
    return true;
}

/// (longshot) A fallback program's compute pipelines, compiled on a worker as a compute program's are (see dispatch()): made in
/// the draw, AMD's compiler took up to 12 s on one, every recording thread stopped behind it, and the game froze in the first
/// room with foliage (RX 5500M). The draw that starts the build waits up to 50 ms for it, which covers NVIDIA's compiles; a draw
/// while it still compiles is left out, as a dispatch is. compute_state, which only compute programs use otherwise: 0 before, 1
/// while it compiles, 2 after (made, or refused and left out for good: fallback_compute_pipelines)
bool fallback_pipelines_ready(Program& p) {
    if (p.compute_state.load(std::memory_order_acquire) == 2) return !p.fallback_compute.empty();
    int none = 0;
    const bool fresh = p.compute_state.compare_exchange_strong(none, 1);
    if (fresh) {
        { ParLock lk; pcache_init(); }
        Program* job = &p;
        auto build = [job] {
            fallback_compute_pipelines(*job);
            job->compute_state.store(2, std::memory_order_release);
        };
        // (issue 496: one at a time on Intel, as compute programs are: serial_builds_on)
        static const bool serial = serial_builds_on();
        auto failed = [job]() noexcept {
            // fallback_compute is published only after the whole build succeeds; empty means failed.
            job->compute_state.store(2, std::memory_order_release);
        };
        if (serial) jobs_push_serial(std::move(build), failed);
        else jobs_push(std::move(build), true, nullptr, failed);
    }
    const auto t0 = std::chrono::steady_clock::now();
    while (fresh && p.compute_state.load(std::memory_order_acquire) != 2 &&
           std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(50))
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    if (p.compute_state.load(std::memory_order_acquire) != 2) {
        static std::atomic<int> told{0};
        if (told++ < 40) logf_at(log_debug, "vk: fallback draw of %016llx left out: its compute pipelines are still compiling", (unsigned long long)p.key);
        st_pending_skips++;
        return false;
    }
    return !p.fallback_compute.empty();
}

// (2026-12-02, FB2) RX_VK_FB_OPT (default 1, =0: old 4x vkCmdFillBuffer + 5x full_barrier):
// single vkCmdUpdateBuffer for the 32-byte header, targeted compute/transfer/indirect barriers that do not
// flush RDNA2 color/depth (CB/DB) caches on every sub-draw, and no redundant descriptor re-binds on sub > 0.
bool fb_opt_on() {
    static const bool v = [] {
        const char* e = getenv("RX_VK_FB_OPT");
        const bool on = !e || atoi(e) != 0;
        if (on) logf("vk: mesh fallback: targeted barriers, single header update, sub-draw bind reuse on (FB2, RX_VK_FB_OPT=0: off)");
        return on;
    }();
    return v;
}

/// The dispatches of a mesh draw, outside any render pass, and the vertex count its graphics draw then covers.
bool fallback_record(VkCommandBuffer cmd, Program& p, const DrawArgs& d) {
    const bool multi{fallback_multi};   // (RX_VK_FB_MULTI: draw() set it, the gate's arguments are in the ring)
    if (d.count_addr && !multi) {   // (more than one draw in the records: each its own dispatch, not one)
        static std::atomic<int> told{0};
        if (told++ < 2) logf("vk: fallback: a mesh draw with a count buffer is left out (issue 640; RX_VK_FB_MULTI=1 draws it)");
        return false;
    }
    if (dw().prog != &p) {   // (the descriptors built are another program's: draw() rebuilds them for a fallback draw)
        static std::atomic<int> told{0};
        if (told++ < 2) logf("vk: fallback: the descriptors built are not %016llx's: its draw is left out", (unsigned long long)p.key);
        return false;
    }
    FallbackBuffers* f = nullptr;
    if (!fallback_buffers_of(p, f) || !fallback_pipelines_ready(p)) return false;
    // (base PS5, RX_VK_FB_MULTI: the task reads its own record of the draw's, fallback_sub)
    const uint64_t input_at = d.indirect + (multi ? (uint64_t)fallback_sub * (d.stride > 0 ? (uint64_t)d.stride : 8u) : 0);
    const BufferRef input = p.fallback_task && d.indirect ? gpu_buffer_bind(input_at, 8, false) : BufferRef{};
    if (input) {
        if (input.address) fallback_indirect_input = input.address;   // (2026-12-02, BDA1: cached on Pool)
        else {
            const VkDeviceAddress input_base = fallback_buffer_address(input.buffer);
            fallback_indirect_input = input_base ? input_base + input.offset : 0;
        }
    } else {
        fallback_indirect_input = 0;
    }
    fallback_payload_address = f->payload_address;
    fallback_records_address = f->records_address;
    const uint32_t capacity = Shader::Backend::SPIRV::MESH_FALLBACK_CAPACITY;
    const bool fb_opt = fb_opt_on();
    auto fb_barrier = [&](VkPipelineStageFlags2 src_s, VkAccessFlags2 src_a, VkPipelineStageFlags2 dst_s, VkAccessFlags2 dst_a) {
        if (!fb_opt) {
            full_barrier(cmd);
            return;
        }
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = src_s, mb.srcAccessMask = src_a;
        mb.dstStageMask = dst_s, mb.dstAccessMask = dst_a;
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.memoryBarrierCount = 1, di.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(cmd, &di);
    };
    end_pass(cmd);
    // (the shared pair: the last fallback draw on it, of any program of this thread, has read it before it is reset)
    fb_barrier(VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
               VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
               VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
               VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
    if (multi && fallback_sub == 0 && mesh_conv_counted) {   // (RX_VK_FB_MULTI: the records past the count given 0 workgroups, once a draw)
        struct { uint64_t records; uint32_t n, has_count, per_group, vertices, capacity, pad; } push{
            mesh_ring_address + mesh_conv_off, mesh_conv_n, mesh_conv_counted ? 1u : 0u,
            p.fallback_task ? std::max(1u, p.fallback_task_threads) : 1u, p.fallback_vertices_per_workgroup, capacity, 0};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fb_gate_pipeline);
        vkCmdPushConstants(cmd, fb_gate_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
        push_constants_disturbed();   // (Longshot #2949 port: the next draw's push is made again, not taken as the bound one)
        vkCmdDispatch(cmd, (mesh_conv_n + 63) / 64, 1, 1);
        fb_barrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                   VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT);
    }
    const uint32_t groups{(uint32_t)std::clamp(d.groups[0], 0, (int)capacity)};
    // (the records' header: the draw's command with no vertices and one instance, the allocator at 0, and the mesh dispatch
    // with no workgroups, its y and z 1. The records past it need nothing: the draw reaches only those taken this time; nor
    // the payload buffer: the mesh dispatch reads only the map entries and payloads its task wrote. Fills that do not overlap:
    // two over the same bytes have no order between them without a barrier)
    static_assert(Shader::Backend::SPIRV::MESH_FALLBACK_DISPATCH_WORD == 5 && Shader::Backend::SPIRV::MESH_FALLBACK_HEADER_WORDS == 8);
    if (fb_opt) {
        static constexpr uint32_t hdr[8] = {0, 1, 0, 0, 0, 0, 1, 1};
        vkCmdUpdateBuffer(cmd, f->records, 0, sizeof hdr, hdr);
    } else {
        vkCmdFillBuffer(cmd, f->records, 0, 4, 0);    // (vertexCount)
        vkCmdFillBuffer(cmd, f->records, 4, 4, 1);    // (instanceCount)
        vkCmdFillBuffer(cmd, f->records, 8, 16, 0);   // (firstVertex, firstInstance, the allocator, the dispatch's x)
        vkCmdFillBuffer(cmd, f->records, 24, 8, 1);   // (the dispatch's y and z)
    }
    fallback_draw_records = f->records;
    fb_barrier(VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
    const bool reuse_compute_desc = fb_opt && multi && fallback_sub > 0 && p.push &&
                                    pushed()[1].cmd == cmd && pushed()[1].layout == p.layout;
    if (!reuse_compute_desc && !(draw_overhead_lean_mode ? bind_descriptors_lean : bind_descriptors)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p))
        return false;
    push_constants(cmd, p, nullptr, d.first_task);
    size_t stages[2] = {p.stages.size(), p.stages.size()};
    for (size_t i = 0; i < p.stages.size(); i++) {
        if (p.stages[i].vk_stage != VK_SHADER_STAGE_COMPUTE_BIT) continue;
        if (stages[0] == p.stages.size()) stages[0] = i;
        else stages[1] = i;
    }
    const bool indirect{d.indirect && mesh_conv_buf != VK_NULL_HANDLE};
    auto send = [&](size_t stage, bool mesh_stage) {
        if (stage >= p.fallback_compute.size() || !p.fallback_compute[stage]) return false;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.fallback_compute[stage]);
        if (mesh_stage && p.fallback_task) {
            // (the mesh workgroups the task's started threads counted into the records' header, each its slot in the map:
            // direct or indirect, the CPU need not know the task count (DrawMeshTasksIndirect records none))
            vkCmdDispatchIndirect(cmd, f->records, (VkDeviceSize)Shader::Backend::SPIRV::MESH_FALLBACK_DISPATCH_WORD * 4);
        } else if (d.indirect) {
            if (!indirect) {
                static std::atomic<int> told{0};
                if (told++ < 2) logf("vk: fallback: an indirect mesh draw with no converted arguments is left out");
                return false;
            }
            vkCmdDispatchIndirect(cmd, mesh_conv_buf, mesh_conv_off + (multi ? (uint64_t)fallback_sub * 12 : 0));
        } else {
            const uint32_t most{p.fallback_task ? (uint32_t)std::max(1u, capacity / std::max(1u, p.fallback_task_threads))
                                                : groups};
            const uint32_t n{mesh_stage ? groups : std::min(groups, most)};
            if (!n) return true;
            vkCmdDispatch(cmd, n, 1, 1);
        }
        return true;
    };
    if (p.fallback_task) {
        if (!send(stages[0], false)) return false;
        fb_barrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                   VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
        if (!send(stages[1], true)) return false;
    } else {
        if (!send(stages[0], true)) return false;
    }
    fb_barrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
               VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
               VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT);   // (the records and the draw's command, which the draw reads as indirect arguments)
    if (dump_on()) {
        static uint64_t last_frame = ~0ull;
        static uint32_t dumped = 0;
        const uint64_t fno = texture_frame_no();
        if (fno != last_frame) last_frame = fno, dumped = 0;
        if (dumped < 128) {
            dumped++;
            char what[112];
            snprintf(what, sizeof what, "fb records prog %016llx sub %u/%u rwords %u",
                     (unsigned long long)p.key, fallback_sub, fallback_subs, p.fallback_record_words);
            dump_buffer(cmd, f->records, 0, 32, what);
        }
    }
    return true;
}
} // namespace

void bind_index(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, VkIndexType type) {
    const uint64_t b = (uint64_t)(uintptr_t)buffer;
    CmdBound& cb = bound();
    if (index_bind_same(b, (uint64_t)offset, (uint32_t)type, cb.ib.buffer, cb.ib.offset, cb.ib.type, cb.ib.on))
        return;
    vkCmdBindIndexBuffer(cmd, buffer, offset, type);
    cb.ib = {b, (uint64_t)offset, (uint32_t)type, true};
}

/// (longshot, a diagnostic for the temporal upscaler's motion: vk_temporal.cpp) RX_VK_DLSS_TRACE=<frames>: every that many frames, one frame's
/// draws into targets of a size the upscaler can take as the scene (temporal_scene_size), logged: the program, its targets' formats, the geometry and the uniform buffers
static void dlss_trace_draw(const NvnState& s, const Program& p, const DrawArgs& d, const Targets& at) {
    static const int every = getenv("RX_VK_DLSS_TRACE") ? atoi(getenv("RX_VK_DLSS_TRACE")) : 0;
    if (every <= 0 || !temporal_scene_size(at.width, at.height)) return;
    const uint64_t f = texture_frame_no();
    if (f % (uint64_t)every != (uint64_t)every / 2) return;
    char line[3072];
    int n = snprintf(line, sizeof line, "vk: dlss-trace f%llu prog %016llx%s%s %ux%u c[", (unsigned long long)f,
                     (unsigned long long)p.key, d.mesh ? " mesh" : "", p.fallback ? "(fb)" : "", at.width, at.height);
    for (int i = 0; i < at.n && n < 1800; i++) n += snprintf(line + n, sizeof line - n, "%s%d", i ? "," : "", (int)at.color_format[i]);
    n += snprintf(line + n, sizeof line - n, "] d%d %s n%d i%d bv%d inst%d ib%llx g%d,%d,%d ind%llx", (int)at.depth_format,
                  d.indexed ? "idx" : "arr", d.count, d.first, d.base_vertex, d.instances, (unsigned long long)d.ibuf,
                  d.groups[0], d.groups[1], d.groups[2], (unsigned long long)d.indirect);
    for (int v = 0; v < 4 && n < 1800; v++)
        if (s.vbuf[v].address) n += snprintf(line + n, sizeof line - n, " vb%d=%llx/%llu/s%u", v, (unsigned long long)s.vbuf[v].address,
                                             (unsigned long long)s.vbuf[v].size, s.vstream[v].stride);
    n += snprintf(line + n, sizeof line - n, " va");
    for (int i = 0; i < s.nvattr && i < 16 && n < 1800; i++) {
        const nvn_va_st a = *reinterpret_cast<const nvn_va_st*>(&s.vattr[i]);
        n += snprintf(line + n, sizeof line - n, "%s%x@%u:%u", i ? "," : "=", a.fmt, a.offset, a.stream);
    }
    for (const Stage& st : p.stages) {
        const int ns = std::clamp(st.nvn_stage, 0, kNvnStages - 1);
        n += snprintf(line + n, sizeof line - n, " st%d:", ns);
        for (int u = 0; u < 16 && n < 1900; u++)
            if (s.ubo[ns][u].addr) n += snprintf(line + n, sizeof line - n, " u%d=%llx/%llu", u, (unsigned long long)s.ubo[ns][u].addr,
                                                 (unsigned long long)s.ubo[ns][u].size);
        for (int u = 0; u < 16 && n < 1900; u++)
            if (s.ssbo[ns][u].addr) n += snprintf(line + n, sizeof line - n, " s%d=%llx/%llu", u, (unsigned long long)s.ssbo[ns][u].addr,
                                                  (unsigned long long)s.ssbo[ns][u].size);
    }
    logf("%s", line);
}

/// (longshot) A skinned draw into the scene, for the temporal upscaler's actor motion (vk_temporal.cpp: DLSS's and FSR's). OoT's characters and the things that
/// move by themselves are indexed draws of one vertex stream: the position at attribute 0 (RGB32F or RGBA16F), the weights at 4
/// (and 5, RGBA8), the joints at 6 (and 7, RGBA16UI or RGBA8UI), the bone palette in the vertex stage's uniform buffer 6 (NVN's
/// binding 3: 3 x 4 matrices, a whole number of them) and the object's origin in its buffer 4 (binding 1, at 0x40)
// (2026-11-30, CD1: a character's draw never samples a texture left for a later frame. Link turned white, then see-through,
// for about a second the first time he touched water in a run (the user's 2.mp4): his wet look's new textures met a frame
// whose uploads had taken their budget (RX_VK_UPLOAD_BUDGET_MS) and the draws sampled the placeholder. A skinned draw (bones
// bound at the vertex stage's uniform buffer 3, as skin_check reads them) uploads its new textures at once: a few, a frame's
// cost now and then, and never a character with a stand-in. RX_VK_DEFER_CHARACTERS=1: as before)
static bool is_bone_palette(const nvn_p_bind_buf& u) {
    return u.addr && u.size >= 48 && u.size % 48 == 0;
}
static bool character_draw(const NvnState& s, const DrawArgs& d) {
    static const bool defer_them = env_on("RX_VK_DEFER_CHARACTERS");
    if (defer_them || d.mesh || !d.indexed || s.nvattr < 4) return false;
    if (is_bone_palette(s.ubo[0][3])) return true;
    // (2026-12-02, ACT1/CD2: shaders that bind the 16960-byte scene UBO at u3 shift their bone palette to u4;
    // require a joint attribute at va6 when present so static draws with stale u4 do not match)
    if (s.nvattr >= 7) {
        const nvn_va_st j0 = *reinterpret_cast<const nvn_va_st*>(&s.vattr[6]);
        if (j0.fmt != 0 && is_bone_palette(s.ubo[0][4])) return true;
    }
    return false;
}
static void skin_check(const NvnState& s, const Program& p, const DrawArgs& d, const Targets& at) {
    if (!at.n || !at.color[0] || !at.depth || !temporal_scene_size(at.width, at.height) ||
        !temporal_scene_format(at.color_format[0]) || !temporal_wanted())
        return;
    static const bool diag = [] {
        const char* e = getenv("RX_VK_DLSS_ACTOR_DIAG");
        return e && atoi(e) > 0;
    }();
    const auto attr = [&](int i) { return *reinterpret_cast<const nvn_va_st*>(&s.vattr[i]); };
    const auto rej = [&](const char* why) {
        if (!diag) return;
        const bool has_j = s.nvattr >= 7 && attr(6).fmt != 0;
        const bool rgb32_pos = s.nvattr > 0 && attr(0).fmt == NVN_FORMAT_RGB32F;
        // Skip mesh shaders and static RGBA16F scenery without joints so the 48-entry cap never overflows with noise
        if (d.mesh) return;
        if (!has_j && !rgb32_pos) return;
        static std::mutex diag_mu;
        static std::unordered_set<uint64_t> seen;
        const uint64_t tag = p.key ^ ((uint64_t)(uint32_t)d.count << 1) ^ ((uint64_t)d.base_vertex << 24);
        std::lock_guard lk(diag_mu);
        if (seen.size() >= 48 || !seen.insert(tag).second) return;
        const nvn_va_st a0 = s.nvattr > 0 ? attr(0) : nvn_va_st{};
        const nvn_va_st a4 = s.nvattr > 4 ? attr(4) : nvn_va_st{};
        const nvn_va_st a5 = s.nvattr > 5 ? attr(5) : nvn_va_st{};
        const nvn_va_st a6 = s.nvattr > 6 ? attr(6) : nvn_va_st{};
        const nvn_va_st a7 = s.nvattr > 7 ? attr(7) : nvn_va_st{};
        logf("vk: actor-diag REJECT(%s) prog=%016llx prim=%d idx=%d ind=%llx inst=%d n=%d bv=%d nv=%d s0=%u "
             "va0=%x@%u:%u va4=%x@%u:%u va5=%x@%u:%u va6=%x@%u:%u va7=%x@%u:%u u1=%llx/%llu u3=%llx/%llu u4=%llx/%llu",
             why, (unsigned long long)p.key, d.prim, d.indexed ? 1 : 0, (unsigned long long)d.indirect,
             d.instances, d.count, d.base_vertex, s.nvattr, s.vstream[0].stride,
             a0.fmt, a0.offset, a0.stream, a4.fmt, a4.offset, a4.stream, a5.fmt, a5.offset, a5.stream,
             a6.fmt, a6.offset, a6.stream, a7.fmt, a7.offset, a7.stream,
             (unsigned long long)s.ubo[0][1].addr, (unsigned long long)s.ubo[0][1].size,
             (unsigned long long)s.ubo[0][3].addr, (unsigned long long)s.ubo[0][3].size,
             (unsigned long long)s.ubo[0][4].addr, (unsigned long long)s.ubo[0][4].size);
    };
    if (diag && (p.key == 0xe56b2a466be24f0full || p.key == 0x22412f4b555c8582ull ||
                 p.key == 0xddfe4c526b9124e9ull || p.key == 0x99091c56ed670037ull)) {
        static std::mutex info_mu;
        static std::unordered_set<uint64_t> info_seen;
        std::lock_guard lk(info_mu);
        if (info_seen.insert(p.key).second) {
            for (const Stage& st : p.stages)
                if (st.nvn_stage == 0) {
                    logf("vk: actor-diag VS-INFO prog=%016llx prim=%d n=%d bv=%d cbuf_mask=%#x base=%u "
                         "cb_sz=[c0:%u c1:%u c2:%u c3:%u c4:%u c5:%u c6:%u c7:%u] ssbos=%zu",
                         (unsigned long long)p.key, d.prim, d.count, d.base_vertex,
                         (unsigned)st.info.constant_buffer_mask, (unsigned)st.info.nvn_buffer_base,
                         (unsigned)st.info.constant_buffer_used_sizes[0], (unsigned)st.info.constant_buffer_used_sizes[1],
                         (unsigned)st.info.constant_buffer_used_sizes[2], (unsigned)st.info.constant_buffer_used_sizes[3],
                         (unsigned)st.info.constant_buffer_used_sizes[4], (unsigned)st.info.constant_buffer_used_sizes[5],
                         (unsigned)st.info.constant_buffer_used_sizes[6], (unsigned)st.info.constant_buffer_used_sizes[7],
                         st.info.storage_buffers_descriptors.size());
                }
        }
    }
    if (d.mesh) return rej("mesh");
    if (!d.indexed) return rej("not_indexed");
    if (d.indirect) return rej("indirect");
    if (d.instances != 1) return rej("instances");
    // (2026-12-02, ACT1: Link's 47,991-index main mesh (hair/face/arms/boots, progs e56b2a46 / 22412f4b) and
    // several 4-bone skinned draws bind the global 16960-byte UBO at u3 (16960 % 48 != 0) and place the bone
    // palette at u4 (NVN cbuf 7). Skipping them left Link's hair/face/arms/boots with background camera MVs right
    // next to his tracked cap/ear/torso, causing AMD FSR 3.1 FI to rip sky-colored inpainting holes along the seam.
    // RX_VK_DLSS_ACTOR_U4=0 reverts to u3-only for A/B)
    static const bool u4_fallback = [] {
        const char* e = getenv("RX_VK_DLSS_ACTOR_U4");
        return !e || atoi(e) != 0;
    }();
    // (2026-12-02, ACT6: 0-bone rigid props in OoT — held rocks/pots/crates/barrels, doors, moving platforms — have no
    // joint/weight vertex attributes (va4=0, va6=0) and store their 3x4 row-major world transform in u1[0x00..0x2F] (with
    // grid origin at u1[0x40..0x4B]) or in bone 0 of a shader-read u3/u4 palette when u1 is identity. Previously rejected
    // by skin_check, so held rocks/pots kept stationary camera MVs and lagged/ghosted behind Link under FSR 3.1 FG.
    // RX_VK_DLSS_ACTOR_RIGID=0 reverts.)
    static const bool rigid_on = [] {
        const char* e = getenv("RX_VK_DLSS_ACTOR_RIGID");
        return !e || atoi(e) != 0;
    }();
    static const bool ptcl_rigid_small = getenv("RX_VK_DLSS_PARTICLES") && atoi(getenv("RX_VK_DLSS_PARTICLES")) > 0;
    const auto try_rigid = [&] {
        if (!rigid_on || d.prim != NVN_DRAW_PRIMITIVE_TRIANGLES || d.count < (ptcl_rigid_small ? 6 : 12) || s.nvattr < 1) return;
        if (s.nvattr >= 7 && attr(6).fmt != 0) return;   // (has joint attribute: skinned, not 0-bone rigid)
        const nvn_va_st rpos = attr(0);
        if ((rpos.fmt != NVN_FORMAT_RGB32F && rpos.fmt != NVN_FORMAT_RGBA16F) || rpos.stream >= 16) return;
        const uint32_t rstride = s.vstream[rpos.stream].stride;
        const auto& rvb = s.vbuf[rpos.stream];
        if (rstride < 12 || rstride % 4 || rpos.offset % 4 || !rvb.address) return;
        if (!s.ubo[0][1].addr || s.ubo[0][1].size < 0x4c) return;
        uint32_t vs_cbuf_mask = 0;
        for (const Stage& st : p.stages)
            if (st.nvn_stage == 0) {
                vs_cbuf_mask = st.info.constant_buffer_mask;
                break;
            }
        // Only accept draws whose vertex shader actually reads u1 (NVN cbuf 4, OoT's object block).
        if (!(vs_cbuf_mask & (1u << 4))) return;
        SkinnedDraw rk;
        rk.depth = at.depth, rk.vbuf = rvb.address, rk.vsize = rvb.size, rk.stride = rstride, rk.pos = rpos.offset;
        rk.formats = (rpos.fmt == NVN_FORMAT_RGBA16F ? dlss_actor::kHalfPosition : 0) | dlss_actor::kRigid;
        rk.sets = 0;
        rk.ibuf = d.ibuf, rk.itype = d.itype, rk.count = d.count, rk.base_vertex = d.base_vertex;
        rk.object = s.ubo[0][1].addr, rk.object_size = s.ubo[0][1].size;
        // Only attach u3/u4 1-bone fallback when the VS actually reads that cbuf (immune to stale bindings on static terrain).
        if ((vs_cbuf_mask & (1u << 6)) && is_bone_palette(s.ubo[0][3]))
            rk.bones = s.ubo[0][3].addr, rk.bones_size = s.ubo[0][3].size;
        else if (u4_fallback && (vs_cbuf_mask & (1u << 7)) && is_bone_palette(s.ubo[0][4]))
            rk.bones = s.ubo[0][4].addr, rk.bones_size = s.ubo[0][4].size;
        rk.program = p.key;
        temporal_note_rigid_draw(rk);
    };
    if (s.nvattr < 7) { try_rigid(); return rej("nvattr<7"); }
    const nvn_va_st pos = attr(0);
    if ((pos.fmt != NVN_FORMAT_RGB32F && pos.fmt != NVN_FORMAT_RGBA16F) || pos.stream != 0) {
        if (pos.stream != 0) try_rigid();
        return rej("pos");
    }
    const nvn_p_bind_buf& bones = is_bone_palette(s.ubo[0][3])
                                      ? s.ubo[0][3]
                                      : (u4_fallback && is_bone_palette(s.ubo[0][4])) ? s.ubo[0][4] : s.ubo[0][3];
    if (!is_bone_palette(bones)) { try_rigid(); return rej("bones_ubo"); }
    SkinnedDraw k;
    k.formats = pos.fmt == NVN_FORMAT_RGBA16F ? dlss_actor::kHalfPosition : 0;
    for (int set = 0; set < 2 && 6 + set < s.nvattr; set++) {
        const nvn_va_st w = attr(4 + set), j = attr(6 + set);
        // (longshot) a second set of one influence: an R8 weight and an R8UI or R16UI joint (Link's draws: a fifth bone,
        // his cap's among them; left out, those vertices were skinned with part of their weight and their motion was wrong)
        if (set == 1 && w.fmt == NVN_FORMAT_R8 && (j.fmt == NVN_FORMAT_R8UI || j.fmt == NVN_FORMAT_R16UI) && !w.stream && !j.stream) {
            k.formats |= dlss_actor::kSingle << set;
            if (j.fmt == NVN_FORMAT_R8UI) k.formats |= dlss_actor::kByteJoints << set;
            k.weights[set] = w.offset, k.joints[set] = j.offset, k.sets = set + 1;
            break;
        }
        // (longshot) a rigid model on one bone: a joint and no weight (Navi's body, props, held items: a palette of one
        // matrix, sometimes more); and two-bone skinning, RG8 weights with RG8UI joints (Navi's wings among them)
        if (set == 0 && !w.fmt && (j.fmt == NVN_FORMAT_R8UI || j.fmt == NVN_FORMAT_R16UI) && !j.stream) {
            k.formats |= (dlss_actor::kSingle | dlss_actor::kNoWeight) << set;
            if (j.fmt == NVN_FORMAT_R8UI) k.formats |= dlss_actor::kByteJoints << set;
            k.weights[set] = 0, k.joints[set] = j.offset, k.sets = set + 1;
            break;
        }
        if (w.fmt == NVN_FORMAT_RG8 && j.fmt == NVN_FORMAT_RG8UI && !w.stream && !j.stream) {
            k.formats |= (dlss_actor::kPair | dlss_actor::kByteJoints) << set;
            k.weights[set] = w.offset, k.joints[set] = j.offset, k.sets = set + 1;
            continue;
        }
        if (w.fmt != NVN_FORMAT_RGBA8 || (j.fmt != NVN_FORMAT_RGBA16UI && j.fmt != NVN_FORMAT_RGBA8UI) || w.stream || j.stream ||
            w.offset % 4 || j.offset % 4)
            break;
        if (j.fmt == NVN_FORMAT_RGBA8UI) k.formats |= dlss_actor::kByteJoints << set;
        k.weights[set] = w.offset, k.joints[set] = j.offset, k.sets = set + 1;
    }
    const uint32_t stride = s.vstream[0].stride;
    if (!k.sets || !stride || stride % 4 || pos.offset % 4 || !s.vbuf[0].address) {
        if (!k.sets) try_rigid();
        return rej("sets_or_stride");
    }
    k.depth = at.depth, k.vbuf = s.vbuf[0].address, k.vsize = s.vbuf[0].size, k.stride = stride, k.pos = pos.offset;
    k.ibuf = d.ibuf, k.itype = d.itype, k.count = d.count, k.base_vertex = d.base_vertex;
    k.bones = bones.addr, k.bones_size = bones.size, k.object = s.ubo[0][1].addr, k.object_size = s.ubo[0][1].size;
    k.program = p.key;
    k.blended = (s.color.blend_en & 1u) != 0;   // (2026-12-07, G10: faded Link in crawlspaces)
    temporal_note_skinned_draw(k);
}

/// (2026-12-07, G1/G11 + Phase 0.4) Captures nn::vfx (c13+c14) scene particles for RX_VK_DLSS_PARTICLES=1,
/// and optionally logs once-per-program blended scene effects (RX_VK_FG_FX_LOG=1) and post-upscale 2D HUD draws
/// (RX_VK_FG_HUDDRAW_LOG=1). Zero overhead when all three switches are off (3 static bool checks).
static void ptcl_and_diag_check(VkCommandBuffer cmd, const NvnState& s, const Program& p, const DrawArgs& d, const Targets& at) {
    static const bool ptcl_on = getenv("RX_VK_DLSS_PARTICLES") && atoi(getenv("RX_VK_DLSS_PARTICLES")) > 0;
    static const bool fx_log = getenv("RX_VK_FG_FX_LOG") && atoi(getenv("RX_VK_FG_FX_LOG")) > 0;
    static const bool hud_log = getenv("RX_VK_FG_HUDDRAW_LOG") && atoi(getenv("RX_VK_FG_HUDDRAW_LOG")) > 0;
    if (!ptcl_on && !fx_log && !hud_log) return;
    if (!at.n || !at.color[0]) return;
    if (d.mesh) return;
    uint32_t vs_cbuf_mask = 0;
    const Stage* vs_st = nullptr;
    for (const Stage& st : p.stages)
        if (st.nvn_stage == 0) {
            vs_cbuf_mask = st.info.constant_buffer_mask;
            vs_st = &st;
            break;
        }
    const bool is_ptcl = (vs_cbuf_mask & 0x6000u) == 0x6000u;   // (c13 + c14 = NVN VS UBO 10 + 11: 100% of nn::vfx)
    const bool in_scene = at.depth && temporal_scene_size(at.width, at.height) && temporal_scene_format(at.color_format[0]);
    // (2026-12-07, G1/G11) Resolve nn::vfx SSBO1 (particle pool) and SSBO2 (index list, typically c0[128]=0x200) directly from
    // the VS stage's storage_buffers_descriptors, matching Vulkan descriptor binding (not hardcoded s.ssbo[0][1]/[2]!).
    const auto resolve_vs_ssbo = [&](size_t idx, uint64_t& addr, uint64_t& size, uint32_t& off) {
        addr = 0, size = 0, off = 0;
        if (!vs_st || idx >= vs_st->info.storage_buffers_descriptors.size()) return false;
        const auto& sd = vs_st->info.storage_buffers_descriptors[idx];
        off = sd.cbuf_offset;
        addr = stage_cbuf_word(s, *vs_st, sd.cbuf_index, sd.cbuf_offset) |
               (uint64_t)stage_cbuf_word(s, *vs_st, sd.cbuf_index, sd.cbuf_offset + 4) << 32;
        size = stage_cbuf_word(s, *vs_st, sd.cbuf_index, sd.cbuf_offset + 8);
        return addr != 0 && size != 0;
    };
    uint64_t s1_addr = 0, s1_size = 0, s2_addr = 0, s2_size = 0;
    uint32_t s1_off = 0, s2_off = 0;
    const bool have_ptcl_ssbo = is_ptcl && in_scene && resolve_vs_ssbo(1, s1_addr, s1_size, s1_off) &&
                                resolve_vs_ssbo(2, s2_addr, s2_size, s2_off);
    if (ptcl_on && have_ptcl_ssbo && s.ds.dt != 0 && d.instances >= 1 && d.instances <= 64 && !d.indirect &&
        s.ubo[0][11].addr && s.ubo[0][11].size >= 0x170) {
        temporal_ptcl_before(cmd, at.color[0], at.color_level[0], at.color_layer[0], end_pass);
        PtclDraw pd{};
        pd.depth = at.depth;
        pd.program = p.key;
        pd.c14 = s.ubo[0][11].addr, pd.c14_size = s.ubo[0][11].size;
        pd.ssbo1 = s1_addr, pd.ssbo1_size = s1_size;
        pd.ssbo2 = s2_addr, pd.ssbo2_size = s2_size;
        pd.instances = d.instances;
        pd.additive = (s.color.blend_en & 1u) != 0 && blend_factor(s.blend[0].dst_rgb) == VK_BLEND_FACTOR_ONE;
        // (2026-12-07, G1/G11) Verified across 35 live PTCL shaders: cb=0xe001 (uses c15, incl. 7/7 Poe shaders) uses the
        // per-particle 3x4 row-major spawn matrix at ssbo1+0x10..0x3F (FOLLOW_TYPE_NONE); cb=0x6001 uses c14[0..15].
        pd.use_ssbo_mat = (vs_cbuf_mask & 0x8000u) != 0;
        temporal_note_ptcl_draw(pd);
    }
    if (fx_log && in_scene && (s.color.blend_en & 1u) && !s.ds.dw && (s.chmask.mask & 7u)) {
        static std::mutex fx_mu;
        static std::unordered_set<uint64_t> fx_seen;
        std::lock_guard lk(fx_mu);
        if (fx_seen.size() < 64 && fx_seen.insert(p.key).second) {
            logf("vk: fg fx-log prog=%016llx ptcl=%d cb=%#x dt=%d dst=%d n=%d inst=%d idx=%d u11=%llu s1=%llu@%#x s2=%llu@%#x",
                 (unsigned long long)p.key, is_ptcl ? 1 : 0, vs_cbuf_mask, (int)s.ds.dt,
                 (int)blend_factor(s.blend[0].dst_rgb), d.count, d.instances, d.indexed ? 1 : 0,
                 (unsigned long long)s.ubo[0][11].size,
                 (unsigned long long)(have_ptcl_ssbo ? s1_size : s.ssbo[0][1].size), s1_off,
                 (unsigned long long)(have_ptcl_ssbo ? s2_size : s.ssbo[0][2].size), s2_off);
        }
    }
    if (hud_log && !at.depth && at.width >= 1280 && at.height >= 720 &&
        (at.color_format[0] == VK_FORMAT_R8G8B8A8_UNORM || at.color_format[0] == VK_FORMAT_R8G8B8A8_SRGB ||
         at.color_format[0] == VK_FORMAT_B8G8R8A8_UNORM || at.color_format[0] == VK_FORMAT_A2B10G10R10_UNORM_PACK32)) {
        static std::mutex hud_mu;
        static std::unordered_set<uint64_t> hud_seen;
        std::lock_guard lk(hud_mu);
        if (hud_seen.size() < 64 && hud_seen.insert(p.key).second) {
            logf("vk: fg hud-log prog=%016llx %ux%u fmt=%d cb=%#x nv=%d blend=%d n=%d inst=%d idx=%d vb0=%llu u1=%llu",
                 (unsigned long long)p.key, at.width, at.height, (int)at.color_format[0], vs_cbuf_mask, s.nvattr,
                 (int)(s.color.blend_en & 1u), d.count, d.instances, d.indexed ? 1 : 0,
                 (unsigned long long)s.vbuf[0].size, (unsigned long long)s.ubo[0][1].size);
        }
    }
}

/// OoT's tree-shadow pass (3427a1dbefd5e02c: a full-screen draw that writes G and B of an RGBA8 mask at the scene's size, MIN
/// blended) offsets each pixel's shadow-map lookup by a normal it reconstructs from a gather of the neighbouring depths. On
/// grass blades and leaf edges those neighbours flip between the blade and the ground behind it with the camera's sub-pixel
/// shift, so pixels flip between lit and shadowed every frame: fast thin streaks over sunlit ground (the console's TAAU
/// averages them away). The mask is evened out over frames right after that draw (shaders/shadow_stab.comp).
/// RX_VK_MASK_BLEND=<weight> (0.85 was the default; 0: off), RX_VK_MASK_RADIUS=<r> (the history's bound, a (2r+1)^2
/// neighbourhood; default 0: unbounded. A 3x3 bound kept nothing: the streaks move as blocks wider than that).
/// OFF BY DEFAULT since 2026-11-11: with it on, the GPU hung on the mesh draw before this pass (b0b3b40244c71ec7) near Hyrule
/// Castle, device lost after ~8 minutes on the owner's save, twice, and in 2 of the night's route runs. The same build with
/// RX_VK_MASK_BLEND=0 ran 14 minutes there clean, as v2.1.0 (before this pass) did. Opt-in until the hang is found
float mask_weight() {
    static const float w = std::clamp(getenv("RX_VK_MASK_BLEND") ? (float)atof(getenv("RX_VK_MASK_BLEND")) : 0.0f, 0.0f, 0.95f);
    return w;
}
int mask_radius_env() {
    static const int r = std::clamp(getenv("RX_VK_MASK_RADIUS") ? atoi(getenv("RX_VK_MASK_RADIUS")) : 0, 0, 4);
    return r;
}
void mask_stabilize(VkCommandBuffer cmd, Texture* tex, uint32_t level, uint32_t layer, float weight) {
    if (!tex || !tex->image || tex->format != VK_FORMAT_R8G8B8A8_UNORM || !(tex->usage & VK_IMAGE_USAGE_STORAGE_BIT)) return;
    if (!dev.push_descriptor || !vkCmdPushDescriptorSetKHR) return;
    static VkPipeline pipe = VK_NULL_HANDLE;
    static VkPipelineLayout layout = VK_NULL_HANDLE;
    static bool tried = false;
    if (!tried) {
        tried = true;
        VkDescriptorSetLayoutBinding b[3] = {{0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                             {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                             {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        li.bindingCount = 3, li.pBindings = b;
        VkDescriptorSetLayout set{};
        vkCreateDescriptorSetLayout(dev.device, &li, nullptr, &set);
        const VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 24};
        VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pi.setLayoutCount = 1, pi.pSetLayouts = &set, pi.pushConstantRangeCount = 1, pi.pPushConstantRanges = &pr;
        vkCreatePipelineLayout(dev.device, &pi, nullptr, &layout);
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        const auto spv = BUILTIN_SPV(SHADOW_STAB_COMP_SPV);
        mi.codeSize = spv.size, mi.pCode = spv.code;
        VkShaderModule m{};
        IntelDriverGate gate;
        if (guarded_shader_module(&mi, &m) != VK_SUCCESS) m = VK_NULL_HANDLE;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, m, "main", nullptr};
        ci.layout = layout;
        if (!m || guarded_compute(VK_NULL_HANDLE, &ci, &pipe) != VK_SUCCESS) pipe = VK_NULL_HANDLE;
        vkDestroyShaderModule(dev.device, m, nullptr);
        logf("vk: tree-shadow mask blend %s", pipe ? "ready" : "not made");
    }
    if (!pipe) return;
    const uint32_t w = std::max(1u, tex->width >> level), h = std::max(1u, tex->height >> level);
    // (the mask's own storage view at that level and layer, made once a texture and level)
    static std::map<std::tuple<VkImage, uint32_t, uint32_t>, VkImageView> views;
    VkImageView& mv = views[{tex->image, level, layer}];
    if (!mv) {
        VkImageViewCreateInfo vc{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vc.image = tex->image, vc.viewType = VK_IMAGE_VIEW_TYPE_2D, vc.format = VK_FORMAT_R8G8B8A8_UNORM;
        vc.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, level, 1, layer, 1};
        if (vkCreateImageView(dev.device, &vc, nullptr, &mv) != VK_SUCCESS) { mv = VK_NULL_HANDLE; return; }
    }
    static VkImage hist[2] = {};
    static VmaAllocation hist_mem[2] = {};
    static VkImageView hist_view[2] = {};
    static uint32_t hist_w = 0, hist_h = 0, cur = 0;
    static uint64_t hist_frame = 0;
    end_pass(cmd); // History image transitions must be outside dynamic rendering.
    if (hist_w != w || hist_h != h) {
        for (int i = 0; i < 2; i++) {
            VkImageCreateInfo ic{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            ic.imageType = VK_IMAGE_TYPE_2D, ic.format = VK_FORMAT_R8G8B8A8_UNORM;
            ic.extent = {w, h, 1}, ic.mipLevels = 1, ic.arrayLayers = 1, ic.samples = VK_SAMPLE_COUNT_1_BIT;
            ic.tiling = VK_IMAGE_TILING_OPTIMAL, ic.usage = VK_IMAGE_USAGE_STORAGE_BIT;
            if (!create_image(ic, hist[i], hist_mem[i])) { hist_w = hist_h = 0; return; }
            VkImageViewCreateInfo vc{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            vc.image = hist[i], vc.viewType = VK_IMAGE_VIEW_TYPE_2D, vc.format = ic.format;
            vc.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCreateImageView(dev.device, &vc, nullptr, &hist_view[i]);
            VkImageMemoryBarrier2 ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            ib.srcStageMask = VK_PIPELINE_STAGE_2_NONE, ib.srcAccessMask = VK_ACCESS_2_NONE;
            ib.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            ib.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            ib.image = hist[i], ib.subresourceRange = vc.subresourceRange;
            VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            di.imageMemoryBarrierCount = 1, di.pImageMemoryBarriers = &ib;
            vkCmdPipelineBarrier2(cmd, &di);
        }
        hist_w = w, hist_h = h, hist_frame = 0, cur = 0;
    }
    const uint64_t now_frame = texture_frame_no();
    const int valid = hist_frame && now_frame - hist_frame <= 3 ? 1 : 0;
    hist_frame = now_frame;
    const uint32_t prev = cur, nxt = cur ^ 1u;
    cur = nxt;
    const VkDescriptorImageInfo infos[3] = {{VK_NULL_HANDLE, mv, VK_IMAGE_LAYOUT_GENERAL},
                                            {VK_NULL_HANDLE, hist_view[prev], VK_IMAGE_LAYOUT_GENERAL},
                                            {VK_NULL_HANDLE, hist_view[nxt], VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet wr[3]{};
    for (int i = 0; i < 3; i++) {
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, wr[i].dstBinding = (uint32_t)i, wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, wr[i].pImageInfo = &infos[i];
    }
    struct { int32_t size[2]; int32_t valid, mode; float weight; int32_t radius; } pc{{(int32_t)w, (int32_t)h}, valid, 0, weight, mask_radius_env()};
    full_barrier(cmd);   // (after the pass's write of the mask)
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 3, wr);
    descriptors_disturbed();   // (what bind_descriptors remembers pushing is not what is bound now: the next dispatch pushes all again; unmarked, a dispatch of the same layout kept these bindings and read our images: the device lost)
    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cmd, (w + 7) / 8, (h + 7) / 8, 1);
    full_barrier(cmd);
    pc.mode = 1;
    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cmd, (w + 7) / 8, (h + 7) / 8, 1);
    full_barrier(cmd);   // (before the next pass reads or draws the mask)
    static std::atomic<int> told{0};
    if (told++ == 0) logf("vk: tree-shadow mask blend on #%u %ux%u, weight %.2f", tex->id, w, h, weight);
}

static bool writes_memory(const Program& p) {
    for (const Stage& st : p.stages) {
        const auto& info = st.info;
        const auto written = [](const auto& ds) {
            return std::any_of(ds.begin(), ds.end(), [](const auto& d) { return d.is_written; });
        };
        if (info.stores_global_memory || written(info.storage_buffers_descriptors) ||
            written(info.image_buffer_descriptors) || written(info.image_descriptors))
            return true;
    }
    return false;
}

// A mesh fallback's colour draws are left out until their pipelines build (minutes each on an Iris Xe), while the smaller
// depth-only draws of the same culled list (same indirect arguments) are already built. Depth with no colour lets the sky show
// through the grass, so a depth-only draw is held while its list's colour draw is. RX_VK_FALLBACK_DEPTH_HOLD=0 turns this off.
enum class FallbackRole { None, DepthOnly, Colour };
static FallbackRole fallback_role_of(const Program& p, const NvnState& s, const Targets& at, const DrawArgs& d) {
    static const bool on = !getenv("RX_VK_FALLBACK_DEPTH_HOLD") || atoi(getenv("RX_VK_FALLBACK_DEPTH_HOLD")) != 0;
    if (!on || !d.indirect || writes_memory(p)) return FallbackRole::None;
    uint32_t wm = 0;
    for (int i = 0; i < at.n; i++)
        if (at.color[i]) wm |= target_write_mask(p, s, i);
    if (wm) return FallbackRole::Colour;
    return at.depth && s.ds.dw ? FallbackRole::DepthOnly : FallbackRole::None;
}
static std::mutex fallback_held_mu;
// Indirect-argument address -> frame its colour draw was last left out; an address is assumed to stay with one list for the hold.
static std::unordered_map<uint64_t, uint64_t> fallback_held;
/// Marks the list's colour draw as left out (held) or recorded (!held) this frame.
static void fallback_list_hold(uint64_t list, bool held) {
    std::lock_guard lk(fallback_held_mu);
    if (held) fallback_held[list] = texture_frame_no();
    else fallback_held.erase(list);
}
/// True while the list's colour draw was left out in the last 120 frames (so a list no colour draw uses any more is released).
static bool fallback_list_held(uint64_t list) {
    std::lock_guard lk(fallback_held_mu);
    const auto it = fallback_held.find(list);
    if (it == fallback_held.end()) return false;
    if (texture_frame_no() - it->second <= 120) return true;
    fallback_held.erase(it);
    return false;
}

// ---- (2026-11-21, the sky flash) RX_VK_ORDER_WATCH=<writer key>,<reader key> (e.g. a54f19e927d8faef,8a8304edb7bdf4bf) ----
// klog_77: the cloud composite's indirect arguments (0x5775d6000 / 0x5775dc000) are written on the GPU by program a54f19e927d8faef
// (its table entry c4+0x140, a bare entry: bound unmarked, so RX_VK_WATCH_GPU_WRITE never saw it) in the same frame. Whether the
// reader is recorded before the writer in a frame (another queue's work replayed first, or the writer's frame late) is what this
// counts: the order of their first draws or dispatches each frame, in the order the replay records them. A frame where the reader
// came first, or between two of the writer's, is logged (100 lines) with the recording values; a summary every 300 frames.
namespace {
struct OrderFrame { uint64_t frame = ~0ull, a_first = 0, a_last = 0, b_first = 0, a_val = 0, b_val = 0; int na = 0, nb = 0; };
struct { int64_t frames, no_writer, reader_first, between, ok; } order_st;
std::mutex order_mu;
OrderFrame order_cur;
uint64_t order_seq = 0;
const std::pair<uint64_t, uint64_t>& order_keys() {
    static const std::pair<uint64_t, uint64_t> k = [] {
        unsigned long long a = 0, b = 0;
        if (const char* e = getenv("RX_VK_ORDER_WATCH")) sscanf(e, "%llx,%llx", &a, &b);
        if (a && b) logf("vk: RX_VK_ORDER_WATCH: the order of %016llx (writer) and %016llx (reader) a frame", a, b);
        return std::pair<uint64_t, uint64_t>{a, b};
    }();
    return k;
}
void order_close_locked() {
    const OrderFrame& f = order_cur;
    if (f.frame == ~0ull || !f.nb) return;
    order_st.frames++;
    const char* what = nullptr;
    if (!f.na) order_st.no_writer++, what = "no writer this frame";
    else if (f.b_first < f.a_first) order_st.reader_first++, what = "the reader BEFORE the writer";
    else if (f.b_first < f.a_last) order_st.between++, what = "the reader between the writer's";
    else order_st.ok++;
    static int told = 0;
    if (what && told++ < 100)
        logf("vk: order watch: frame %llu: %s (writer x%d first #%llu last #%llu in recording %llu; reader x%d first #%llu in recording "
             "%llu)", (unsigned long long)f.frame, what, f.na, (unsigned long long)f.a_first, (unsigned long long)f.a_last,
             (unsigned long long)f.a_val, f.nb, (unsigned long long)f.b_first, (unsigned long long)f.b_val);
    if (order_st.frames % 300 == 0)
        logf("vk: order watch: %lld frames with the reader: writer first %lld, reader first %lld, reader between %lld, no writer %lld",
             (long long)order_st.frames, (long long)order_st.ok, (long long)order_st.reader_first, (long long)order_st.between,
             (long long)order_st.no_writer);
}
} // namespace
// (2026-11-21, RX_VK_COND_LOG) which program each program object (its serial) was last drawn with: names the draws a condition
// leaves out, which never reach draw()
namespace {
std::mutex serial_mu;
std::unordered_map<uint64_t, uint64_t> serial_keys;
} // namespace
bool serial_note_on() { static const bool v = env_on("RX_VK_COND_LOG") || getenv("RX_VK_COND_REC_CLEAR"); return v; }
void serial_note(uint64_t serial, uint64_t key) {
    std::lock_guard lk(serial_mu);
    if (serial_keys.size() < 65536) serial_keys[serial] = key;
}
uint64_t draw_program_of_serial(uint64_t serial) {
    std::lock_guard lk(serial_mu);
    const auto it = serial_keys.find(serial);
    return it == serial_keys.end() ? 0 : it->second;
}
void order_watch_note(uint64_t key) {
    const auto& k = order_keys();
    if (!k.first || (key != k.first && key != k.second)) return;
    std::lock_guard lk(order_mu);
    const uint64_t frame = texture_frame_no(), seq = ++order_seq;
    if (frame != order_cur.frame) order_close_locked(), order_cur = OrderFrame{}, order_cur.frame = frame;
    if (key == k.first) {
        if (!order_cur.na++) order_cur.a_first = seq, order_cur.a_val = rec_value;
        order_cur.a_last = seq;
    } else if (!order_cur.nb++) {
        order_cur.b_first = seq, order_cur.b_val = rec_value;
    }
}
void draw(VkCommandBuffer cmd, NvnState& s, const DrawArgs& d) {
    const int lean_mode = draw_overhead_lean_mode;
    Pass& ps = pass();   // (once: the accessor is a call and a thread-local read at each use. The same object for the thread's life: draw_begin_recording resets it in place)
    CmdBound& cb = bound();   // (once, as the pass: what the command buffer has bound)
    PROF_HOT(PROF_DRAW);
    FINE_N(FC_DRAWS, 1);
    static const bool kHasStatsDir = stats_dir() != nullptr;
    if (lean_mode == 1) {
        if (kHasStatsDir) [[unlikely]] stats_tick();
    } else {
        if (lean_mode == 2 && !kHasStatsDir) [[unlikely]]
            draw_lean_note_check("stats_tick_guard", stats_dir() == nullptr, true, 0, stats_dir() != nullptr);
        stats_tick();
    }
    if (lean_mode == 1) {
        if (draw_overhead_lean::mesh_indirect_convert_needed(d.mesh, d.indirect)) [[unlikely]]
            mesh_indirect_convert(cmd, d);   // (EvilOOT: before the pass opens; sets mesh_conv_buf for the mesh draw below)
    } else {
        const bool conv_ret = mesh_indirect_convert(cmd, d);
        if (lean_mode == 2 && !draw_overhead_lean::mesh_indirect_convert_needed(d.mesh, d.indirect)) [[unlikely]]
            draw_lean_note_check("mesh_indirect_convert", !conv_ret && mesh_conv_buf == VK_NULL_HANDLE, true, 0,
                                 (uint64_t)(conv_ret || mesh_conv_buf != VK_NULL_HANDLE));
    }
    VkPrimitiveTopology topo = kMeshDrawTopology;
    if (!d.mesh && !topology(d.prim, topo)) {
        static int logged[32];
        if (d.prim >= 0 && d.prim < 32 && logged[d.prim]++ < 2) logf("vk: draws of NVN primitive %d are left out", d.prim);
        SKIP_HERE();
    }
    if (!d.mesh && d.prim == NVN_DRAW_PRIMITIVE_PATCHES) {   // (said here: topology() is draw_key.h's, which logs nothing)
        static int logged;
        if (logged++ < 5) logf("vk: a draw with patches");
    }
    Targets at = bare_targets(s, targets(s));
    if (!at.width || !at.height) SKIP_HERE();
    if (cubemap_face_skipped(at)) {   // (CM1)
        cube_draws_left.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    // (longshot) the scene's camera and depth for the temporal upscalers: NVIDIA DLSS and AMD FSR 4 (vk_temporal.cpp) and AMD
    // FSR 3.1 (vk_fsr3_inputs.cpp). The vertex stage's uniform buffer 3 (NVN's binding 0)
    static const bool kEnvTemporalOrFg =
        (getenv("RX_VK_DLSS") && atoi(getenv("RX_VK_DLSS")) > 0) ||
        (getenv("RX_VK_FSR4") && atoi(getenv("RX_VK_FSR4")) > 0) ||
        (getenv("RX_VK_XESS") && atoi(getenv("RX_VK_XESS")) > 0) ||
        (getenv("RX_VK_FSR") && atoi(getenv("RX_VK_FSR")) > 0) ||
        (getenv("RX_VK_FSR_FG") && atoi(getenv("RX_VK_FSR_FG")) > 0) ||
        (getenv("RX_VK_DLSS_FG") && atoi(getenv("RX_VK_DLSS_FG")) > 0);
    static const bool kEnvFsr3Inputs =
        (getenv("RX_VK_FSR") && atoi(getenv("RX_VK_FSR")) > 0) ||
        (getenv("RX_VK_FSR_FG") && atoi(getenv("RX_VK_FSR_FG")) > 0);
    const bool temporal_scene_on = draw_overhead_lean::temporal_note_scene_needed(kEnvTemporalOrFg, opts.dlss, opts.framegen, false);
    const bool fsr3_scene_on =
        draw_overhead_lean::fsr3_note_scene_needed(kEnvFsr3Inputs, opts.dlss, opts.framegen, upscaler_rows::FSR3);
    if (at.n && at.color[0] && at.depth) {
        if (lean_mode == 1) {
            if (draw_overhead_lean::scene_draw_ubo_ready(s.ubo[0][0].addr, s.ubo[0][0].size)) {
                if (temporal_scene_on) [[unlikely]]
                    temporal_note_scene_draw(at.color[0], at.width, at.height, at.depth, s.ubo[0][0].addr, s.ubo[0][0].size);
                if (fsr3_scene_on) [[unlikely]]
                    fsr3_inputs::note_scene_draw(at.color[0], at.width, at.height, at.depth, s.ubo[0][0].addr, s.ubo[0][0].size);
            }
        } else if (lean_mode == 2) {
            const bool ubo_ok = draw_overhead_lean::scene_draw_ubo_ready(s.ubo[0][0].addr, s.ubo[0][0].size);
            if (!ubo_ok || !temporal_scene_on) {
                const bool leg = ubo_ok && (temporal_wanted() || temporal_off() || fsr3_inputs::fg_wanted());
                const bool after = draw_overhead_lean::temporal_note_scene_needed(kEnvTemporalOrFg, opts.dlss, opts.framegen, false);
                draw_lean_note_check("temporal_note_scene", !leg || (ubo_ok && after), true, 0, leg);
            }
            if (!ubo_ok || !fsr3_scene_on) {
                const bool leg = ubo_ok && fsr3_inputs::wanted();
                const bool after =
                    draw_overhead_lean::fsr3_note_scene_needed(kEnvFsr3Inputs, opts.dlss, opts.framegen, upscaler_rows::FSR3);
                draw_lean_note_check("fsr3_note_scene", !leg || (ubo_ok && after), true, 0, leg);
            }
            temporal_note_scene_draw(at.color[0], at.width, at.height, at.depth, s.ubo[0][0].addr, s.ubo[0][0].size);
            fsr3_inputs::note_scene_draw(at.color[0], at.width, at.height, at.depth, s.ubo[0][0].addr, s.ubo[0][0].size);
        } else {
            temporal_note_scene_draw(at.color[0], at.width, at.height, at.depth, s.ubo[0][0].addr, s.ubo[0][0].size);
            fsr3_inputs::note_scene_draw(at.color[0], at.width, at.height, at.depth, s.ubo[0][0].addr, s.ubo[0][0].size);
        }
    }
    uint8_t types[8];
    color_types_of(at, types);
    const Program* cp;
    ProgramUse use(s.prog, s.has_prog, false);   // (the program's first draw, for the census: vk_programs.h)
    {
        PROF_HOT(PROF_PROGRAM);
        ParLock lk(d.mesh);   // (graphics programs: each thread's picks, program_pick's own lock)
        cp = program_for(s, d.mesh ? ProgramKind::Mesh : ProgramKind::Graphics, types);
    }
    if (use.on) use.program(cp, cp && cp->ready.load(std::memory_order_acquire));
    {   // (longshot, a test) RX_VK_NO_MESH=1: task / mesh draws left out, to see what they draw; =2: the others left out
        static const int no_mesh = getenv("RX_VK_NO_MESH") ? atoi(getenv("RX_VK_NO_MESH")) : 0;
        if ((no_mesh == 1 && d.mesh) || (no_mesh == 2 && !d.mesh)) return;
    }
    if (!cp) {   // (longshot) which draw has no program, 12 times: its stages' native code keys
        static std::atomic<int> told{0};
        if (told++ < 12) logf("vk: a draw without a program (frame %llu); its code:%s", (unsigned long long)texture_frame_no(),
                              program_code_keys(s).c_str());
        SKIP_HERE();
    }
    // (ultrawide's menu sides: the world's lighting composite was asked for, even if a skip or a pipeline not yet made leaves this
    // draw out below: the world is drawn, it is no menu. vk_framegen.cpp wide_sides)
    if (cp->key == 0x1a7482c0ec9991eaULL) world_drawn_at.store(presents_now, std::memory_order_relaxed);
    order_watch_note(cp->key);   // (2026-11-21, RX_VK_ORDER_WATCH)
    if (serial_note_on()) serial_note(s.prog.serial, cp->key);   // (2026-11-21, RX_VK_COND_LOG)
    if (cp->key == 0x02ff9920c2571cc2ULL) wheel_drawn_at.store(presents_now, std::memory_order_relaxed);
    static const bool kHasSkipFile = [] { const char* p = getenv("RX_VK_SKIP_FILE"); return p && *p; }();
    if (lean_mode == 1) {
        if (kHasSkipFile && skip_live(cp->key)) return;   // (EvilOOT, RX_VK_SKIP_FILE)
    } else {
        const bool skip = skip_live(cp->key);   // (EvilOOT, RX_VK_SKIP_FILE)
        if (lean_mode == 2 && !kHasSkipFile) [[unlikely]]
            draw_lean_note_check("skip_live", !skip, true, 0, skip);
        if (skip) return;
    }
    {   // (longshot, RX_VK_SKIP_PROG=<key prefix,...>: draws too, their native code keys logged once; =-: none)
        // (OoT's 53509044401d78d2, by default only while its targets have no view: 128 draws, once while an area loads, that render
        // the slices of two 64^3 BC4 noise volumes through raw RGBA16UI views. Those views were not made (no attachment usage) and
        // the pass ran over no target at the texels' 64 x 64: on about half the first starts the device was lost (7 of 14), and it
        // was left out always. Left out, the volumes stayed zero and the foliage's LOD crossfade left trees bare at mid distance
        // (#1151). Where the driver takes the usage (vk_texture.cpp) the views are made and the pass is sized in blocks
        // (targets()); it runs there, and is still left out where they are not)
        // (base PS5: a list of programs to leave out keeps this default; only RX_VK_SKIP_PROG=- turns it off. Naming one program
        // that hangs the GPU used to bring this one's lost device back)
        static const bool default_list = !getenv("RX_VK_SKIP_PROG") || getenv("RX_VK_SKIP_PROG")[0] != '-';
        if (default_list && cp->key == 0x53509044401d78d2ull && !at.n) {
            static std::atomic<int> told{0};
            if (told++ < 2)
                logf("vk: draws of program %016llx left out: its targets have no view (RX_VK_SKIP_PROG=- runs them anyway)",
                     (unsigned long long)cp->key);
            return;
        }
        // (ProjectReLink 3af2a28, its issues 6 and 7) OoT's 2b37a33d189014a8 and 0948a49a3c3068a8: two small box draws (24
        // indices) into a half-size HDR target that read the 128 x 72 x 96 volume textures, every frame. On an RTX 5070 Ti the
        // device was lost as soon as Link entered water, both of a player's reports naming these two as the only draws in flight;
        // on an RTX 3060 Ti they never hung but were wrong too (Link's skin, hair and belt white in the Market fountain, normal
        // without them), and without them the Market and Kokiri Forest showed no difference beyond the anti-aliasing's jitter.
        // Left out until what they compute is translated right; on the console a GPU hang is the one end that is not the title's
        // alone. RX_VK_FOG_BOXES=1 runs them as before
        static const bool fog_boxes = getenv("RX_VK_FOG_BOXES") && atoi(getenv("RX_VK_FOG_BOXES")) != 0;
        if (!fog_boxes && (cp->key == 0x2b37a33d189014a8ull || cp->key == 0x0948a49a3c3068a8ull)) {
            static std::atomic<int> told_fog{0};
            if (told_fog++ < 2)
                logf("vk: draws of program %016llx left out: a GPU hang in water on RTX 50 cards, Link white in water elsewhere "
                     "(RX_VK_FOG_BOXES=1 runs them)", (unsigned long long)cp->key);
            return;
        }
        // (2026-11-23, SK1: the Kakariko gate hang is in 507e946d64f2d55e, the gate's and crates' mesh-fallback program, drawn
        // twice a frame into the 1536x864 view and once into a 1000x1000 depth-only target. RX_VK_SKIP_PROG_DEPTH=<keys>
        // leaves a listed program's draws out only where the pass has no colour target, RX_VK_SKIP_PROG_COLOR=<keys> only where
        // it has one: which of the two hangs, and a skip that keeps the gate if it is the depth one. Full 16-digit keys)
        {
            static const auto parse = [](const char* e) {
                std::vector<uint64_t> v;
                for (const char* q = e; q && *q;) {
                    char* end;
                    const uint64_t k = strtoull(q, &end, 16);
                    if (end == q) break;
                    v.push_back(k);
                    q = *end ? end + 1 : end;
                }
                return v;
            };
            static const std::vector<uint64_t> depth_keys = parse(getenv("RX_VK_SKIP_PROG_DEPTH"));
            static const std::vector<uint64_t> color_keys = parse(getenv("RX_VK_SKIP_PROG_COLOR"));
            const std::vector<uint64_t>& keys = at.n ? color_keys : depth_keys;
            if (!keys.empty() && std::find(keys.begin(), keys.end(), cp->key) != keys.end()) {
                static std::atomic<int> told{0};
                if (told++ < 4)
                    logf("vk: draws of program %016llx left out in %s passes (%ux%u; RX_VK_SKIP_PROG_%s)", (unsigned long long)cp->key,
                         at.n ? "colour" : "depth-only", at.width, at.height, at.n ? "COLOR" : "DEPTH");
                return;
            }
        }
        // (the list parsed once into key prefixes: it was a snprintf and a string compare on every draw)
        static const std::vector<std::pair<uint64_t, uint64_t>> skip_keys = [] {   // (value, mask) of each prefix
            std::vector<std::pair<uint64_t, uint64_t>> v;
            const char* list = getenv("RX_VK_SKIP_PROG") && strcmp(getenv("RX_VK_SKIP_PROG"), "-") ? getenv("RX_VK_SKIP_PROG") : "";
            for (const char* q = list; *q;) {
                const char* e = q;
                while (*e && *e != ',') e++;
                const size_t n = std::min<size_t>((size_t)(e - q), 16);
                if (n) {
                    const uint64_t value = strtoull(std::string(q, n).c_str(), nullptr, 16) << (4 * (16 - n));
                    const uint64_t mask = n == 16 ? ~0ull : ~(~0ull >> (4 * n));
                    v.push_back({value, mask});
                }
                q = *e ? e + 1 : e;
            }
            return v;
        }();
        for (const auto& [value, mask] : skip_keys)
            if ((cp->key & mask) == value) {
                static std::atomic<int> told{0};
                if (told++ < 8) logf("vk: draws of program %016llx left out (RX_VK_SKIP_PROG); its code:%s", (unsigned long long)cp->key,
                                     program_code_keys(s).c_str());
                return;
            }
    }
    {   // (longshot, RX_VK_SKIP_CODE=<code key prefix,...>: the draws of every program with a stage of that native code left out,
        // decided once a program. RX_VK_SKIP_PROG names whole programs; a shared stage is in many. On the Steam Deck (RADV VANGOGH)
        // the GPU runs for seconds in the task/mesh programs that share the task shader 2c56dc1006942f74, a nested loop over a 2D
        // grid (a culling pass), until the kernel resets it at 10 s, in the Great Deku Tree and Kokiri Forest (issue 817). About
        // 30 programs use it; RX_VK_SKIP_CODE=2c56dc1006942f74 leaves them out and the Deck plays without the hang, but without
        // the models they draw too: a workaround, opt-in)
        static const char* skip_code_list = getenv("RX_VK_SKIP_CODE");
        if (skip_code_list && *skip_code_list) {
            static std::mutex memo_mu;
            static std::unordered_map<uint64_t, bool> memo;
            bool skip;
            {
                std::lock_guard lk(memo_mu);
                const auto it = memo.find(cp->key);
                if (it != memo.end()) {
                    skip = it->second;
                } else {
                    const std::string codes = program_code_keys(s);
                    skip = skip_code::matches(codes, skip_code_list);
                    memo.emplace(cp->key, skip);
                    static int told = 0;
                    if (skip && told++ < 32)
                        logf("vk: draws of program %016llx left out (RX_VK_SKIP_CODE); its code:%s", (unsigned long long)cp->key,
                             codes.c_str());
                }
            }
            if (skip) return;
        }
    }
    // Wait for translation before reading its stages. A pending pipeline may be left out only when no stage writes
    // global memory or storage buffers/images and its targets hold an earlier frame's picture. RX_VK_PIPE_SKIP=0:
    // pipelines are always waited for too.
    // Waiting on unknown translations preserves writes but can restore first-visit pauses (previously 0.2-3 s).
    // RX_VK_PIPE_SKIP=2 restores the old translation skip for persistent targets; after translation, memory-writing pipelines wait.
    static const bool always_wait = getenv("RX_VK_PIPE_SKIP") && atoi(getenv("RX_VK_PIPE_SKIP")) == 0;
    static const bool legacy_translation_skip = getenv("RX_VK_PIPE_SKIP") && atoi(getenv("RX_VK_PIPE_SKIP")) == 2;
    auto wait_for = [&](const std::atomic<bool>& ready, const char* why) {
        PROF_EXACT();
        const auto t0 = std::chrono::steady_clock::now();
        const int queued = jobs_pending();
        const bool here = jobs_wait(ready);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        st_waits++;
        st_wait_ms += ms;
        static std::atomic<int> told{0};
        if (here && told++ < 10)   // (longshot: that the steal ran, with the queue the wait would have stood behind)
            logf("vk: a draw's %s ran where it waited, ahead of the queue (%d other jobs queued or running), in %.1f ms "
                 "(RX_VK_JOB_STEAL=0: waited in turn)",
                 &ready == &cp->ready ? "shader translation" : "pipeline build", queued > 0 ? queued - 1 : 0, ms);
        static std::atomic<int> told_slow{0};
        if (ms >= 20.0 && told_slow.fetch_add(1, std::memory_order_relaxed) < 16)
            logf("vk: slow pwait %.1f ms (%s, %s, %d queued) prog %016llx (%ux%u, %d col%s, %d verts)", ms, why,
                 here ? "stolen" : "worker", queued > 0 ? queued - 1 : 0, (unsigned long long)cp->key, at.width, at.height, at.n,
                 at.depth ? "+D" : "", d.count);
    };
    // (longshot) RX_VK_TRANSLATE_WAIT_MS=<ms> (off unless set): a translation not ready, for a draw whose targets hold an
    // earlier frame's picture, is waited for at most this long a frame in all, on each recording thread, without taking the
    // job onto this thread, and the draw is then left out of the frame. Waiting it out (#1573, the default) can bring back
    // the 0.2-3 s pauses at an area's first new programs on a cold program bank; leaving it out at once (RX_VK_PIPE_SKIP=2)
    // lost the writes of translations that finish in a moment. With the bound, a translation slower than it can still lose a
    // memory write (its writes are not known before it is translated): so it is opt-in until it has been tested on more
    // machines. A target made this frame still waits it out. A value that is not a number is ignored with a warning.
    static const double translate_wait_ms = [] {
        double ms = translate_wait::kOff;
        const char* e = getenv("RX_VK_TRANSLATE_WAIT_MS");
        if (e && !translate_wait::parse(e, ms)) {
            ms = translate_wait::kOff;
            logf("vk: RX_VK_TRANSLATE_WAIT_MS=%s is not a number of milliseconds: ignored", e);
        }
        if (e && ms >= 0)
            logf("vk: a shader still translating is waited for at most %.1f ms a frame on each recording thread, then its draws "
                 "on earlier frames' targets are left out (RX_VK_TRANSLATE_WAIT_MS)", ms);
        else if (e)
            logf("vk: shaders still translating are waited out (RX_VK_TRANSLATE_WAIT_MS off)");
        return ms;
    }();
    // (2026-12-02, FS_WAIT2 + PR_WAIT) Never skip a fullscreen/2D screen-sized pass (with or without read-only depth:
    // deferred lighting, fog, tonemap, post-process, 3D-to-UI composite) or a cached PR1/KR2 pipeline rebuild while
    // its shader/pipeline builds (~0.5-3 ms from driver cache): skipping them caused King Zora's cyan flash and the
    // 1-frame pure-black 3D flash in flash.log / 85.log (confirmed 0 flashes in flash_test.log).
    // RX_VK_FS_PIPE_SKIP=1: allow skipping them, as before.
    static const bool fs_pipe_skip = env_on("RX_VK_FS_PIPE_SKIP");
    const bool fullscreen_pass = !fs_pipe_skip && !d.mesh && !d.indirect && d.count > 0 && d.count <= 6 &&
                                 at.n >= 1 && at.width >= 640 && at.height >= 360;
    // (2026-12-09, CD_PIPE: 252.log L8724-L8779) Never skip a skinned character draw while its pipeline builds: when
    // Link enters water for the first time (or after KR2/PR1 evicted his wet-material pipelines), skipping his wet
    // G-buffer/material pass after RX_VK_PIPE_WAIT_MS=6 while his already-compiled depth/wet-overlay pass draws caused
    // a 1-2 frame white/cyan flash on Link. RX_VK_CHAR_PIPE_SKIP=1 (or RX_VK_DEFER_CHARACTERS=1): allow skipping.
    static const bool char_pipe_skip = env_on("RX_VK_CHAR_PIPE_SKIP");
    const bool char_draw_raw = character_draw(s, d);
    const bool char_draw_wait = !char_pipe_skip && char_draw_raw;
    if (!cp->ready.load(std::memory_order_acquire)) {
        if (!fullscreen_pass && !char_draw_wait && legacy_translation_skip && targets_persistent(at)) return use.skipped(), void(st_pending_skips++);
        if (!always_wait && !fullscreen_pass && !char_draw_wait && translate_wait_ms >= 0 && targets_persistent(at)) {
            static thread_local uint64_t budget_frame = ~0ull;
            static thread_local double budget_left = 0;
            const uint64_t frame = texture_frame_no();
            if (frame != budget_frame) budget_frame = frame, budget_left = translate_wait_ms;
            bool ready;
            if (budget_left > 0) {   // (counted as a wait only when it can wait: the stat #1573 was judged on stays honest)
                PROF_EXACT();
                const auto t0 = std::chrono::steady_clock::now();
                ready = jobs_wait_for(cp->ready, budget_left);
                const double took = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                budget_left -= took;
                st_waits++;
                st_wait_ms += took;
            } else {
                ready = cp->ready.load(std::memory_order_acquire);
            }
            if (!ready) return use.skipped(), void(st_pending_skips++);
        } else {
            wait_for(cp->ready, fullscreen_pass ? "cp_fs" : char_draw_wait ? "cp_char" : "cp");
        }
    }
    static const bool kHasExposureLog = exposure_log_on();
    if (lean_mode == 1) {
        if (kHasExposureLog && cp) [[unlikely]] exposure_note(s, *cp);
    } else {
        const bool exp_on = exposure_log_on();
        if (lean_mode == 2 && !kHasExposureLog) [[unlikely]]
            draw_lean_note_check("exposure_log_on", !exp_on, true, 0, exp_on);
        if (exp_on && cp) exposure_note(s, *cp);
    }
    if (cp->failed) SKIP_HERE();
    Program& p = const_cast<Program&>(*cp);
    if (p.fallback_task && !d.indirect) {
        const int batch_size = (int)fallback_task_groups(p);
        if (!batch_size) SKIP_HERE();
        if (d.groups[0] > batch_size) {
            DrawArgs batch = d;
            // (longshot) one draw of the game's in several: one query cannot be begun in each (and a count of the last batch
            // alone could be 0 while an earlier one drew). Not counted: its report stays "visible"
            if (batch.occ_pool) OccGuard(cmd, batch).drop(kOccTaskBatches), batch.occ_pool = VK_NULL_HANDLE;
            for (int remaining = d.groups[0]; remaining > 0; remaining -= batch.groups[0]) {
                batch.groups[0] = std::min(remaining, batch_size);
                draw(cmd, s, batch);
                batch.first_task += (uint32_t)batch.groups[0];
            }
            return;
        }
    }
    topo = pipeline_topology(p, topo);   // (the mesh fallback's: its mesh program's points, lines or triangles)
    PipeEntry* pe;
    {
        PROF_HOT(PROF_PIPE);
        if (!p.layout) {
            PROF_EXACT();
            ParLock lk;
            ensure_layout(p);
        }
        const int64_t pipes_new = use.on ? use_counters.pipes_new : 0;   // (another file's thread-local: read for the life log only)
        pe = graphics_pipeline(p, s, at, topo, types);
        static const bool pr_on = pr_keep() != 0;
        if (pr_on) {   // (PR1: the area it was last drawn in)
            const uint32_t a = pr_area.load(std::memory_order_relaxed);
            if (pe->area.load(std::memory_order_relaxed) != a) pe->area.store(a, std::memory_order_relaxed);
        }
        if (use.on) use.pipeline(pe->ready.load(std::memory_order_acquire), use_counters.pipes_new != pipes_new);
    }
    if (!pe->ready.load(std::memory_order_acquire)) {
        // (2026-12-03, PR_WAIT_CAP) Evicted 3D mesh pipelines (PR1/KR2, pe->cached_rebuild) previously bypassed
        // PIPE_BRIEF_WAIT (6 ms/frame) and called unbounded wait_for(), causing 106.7 ms (2 pl) and 125.5 ms (10 pl)
        // hitches in 103.log (60 -> 43 FPS drop). Default pr_rebuild OFF so evicted 3D mesh pipelines flow through
        // PIPE_BRIEF_WAIT (1-3 fast cached rebuilds still finish in-frame with zero pop-in, while bursts cap at 6 ms/frame),
        // keeping FS_WAIT2 (fullscreen_pass) unconditionally waiting for zero 1-frame black/cyan flashes.
        static const bool pr_pipe_wait = env_on("RX_VK_PR_PIPE_WAIT");
        const bool pr_rebuild = pr_pipe_wait && !fs_pipe_skip && pe->cached_rebuild;
        const bool may_skip = !always_wait && !fullscreen_pass && !char_draw_wait && !pr_rebuild && targets_persistent(at) && !writes_memory(p);
        if (fullscreen_pass) {
            static std::atomic<int> told_fs{0};
            if (told_fs.fetch_add(1, std::memory_order_relaxed) < 8)
                logf("vk: fullscreen/2D screen-sized pass %016llx (%ux%u, %d verts%s) waited for its pipeline instead of skipping "
                     "(FS_WAIT2; RX_VK_FS_PIPE_SKIP=1: as before)", (unsigned long long)p.key, at.width, at.height, d.count,
                     at.depth ? ", with depth" : "");
        } else if (char_draw_wait) {
            static std::atomic<int> told_cd{0};
            if (told_cd.fetch_add(1, std::memory_order_relaxed) < 8)
                logf("vk: character draw %016llx (%ux%u, %d verts%s) waited for its pipeline instead of skipping "
                     "(CD_PIPE; RX_VK_CHAR_PIPE_SKIP=1: as before)", (unsigned long long)p.key, at.width, at.height, d.count,
                     at.depth ? ", with depth" : "");
        } else if (pr_rebuild) {
            static std::atomic<int> told_pr{0};
            if (told_pr.fetch_add(1, std::memory_order_relaxed) < 8)
                logf("vk: evicted cached pipeline %016llx waited for its rebuild instead of skipping "
                     "(PR_WAIT; RX_VK_PR_PIPE_WAIT=1)", (unsigned long long)p.key);
        }
        // (longshot, from Mako) one to draw with until the full build is done: from the caches, or quick (quick_pipeline). Else a
        // draw that may be left out first waits briefly for its build, moved to the queue's front (RX_VK_PIPE_WAIT_MS, off unless
        // set), and one that may not waits for it, running it here if no worker has (jobs_wait). RX_VK_PIPE_SKIP=0 waits for
        // every full pipeline, as it says: no quick one
        if (always_wait) {
            wait_for(pe->ready, "always");
        } else if (!pe->pipeline.load(std::memory_order_acquire) && !quick_pipeline(*pe, p, s, at, topo, !may_skip)) {
            if (may_skip) {
                static thread_local quick_pipe::FrameBudget wait_budget;
                const auto now_ms = [] {
                    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
                };
                double waited = -1;
                const bool ready = quick_pipe::brief(
                    pe->ready, pipe_wait_budget_ms(), wait_budget, texture_frame_no(), [&] { jobs_hurry(pe->ready); },
                    [&](double ms) {
                        PROF_EXACT();
                        const double t0 = now_ms();
                        const bool ok = jobs_wait_for(pe->ready, ms);
                        waited = now_ms() - t0;
                        return ok;
                    },
                    now_ms);
                if (waited >= 0) st_waits++, st_wait_ms += waited;
                if (!ready) return use.skipped(), void(st_pending_skips++);
            } else {
                const char* why = fullscreen_pass ? "fs" : char_draw_wait ? "char" : pr_rebuild ? "pr" : static_map_target(at) ? "ss2" :
                                  !targets_persistent(at) ? "!persist" : "wmem";
                wait_for(pe->ready, why);
            }
        }
    }
    if (use.on) use.pipeline_made(pe->how.load(std::memory_order_relaxed));
    const VkPipeline pl = pe->pipeline;
    if (!pl) SKIP_HERE();
    static const bool kHasDlssTrace = getenv("RX_VK_DLSS_TRACE") && atoi(getenv("RX_VK_DLSS_TRACE")) > 0;
    if (lean_mode != 1 || kHasDlssTrace) [[unlikely]] dlss_trace_draw(s, p, d, at);
    const bool skin_on = draw_overhead_lean::skin_check_needed(kEnvTemporalOrFg, opts.dlss, opts.framegen, upscaler_rows::OFF);
    if (lean_mode != 1 || skin_on) [[unlikely]] skin_check(s, p, d, at);
    ptcl_and_diag_check(cmd, s, p, d, at);
    draw_is_character = char_draw_raw;   // (CD1, for build_descriptors below)
    // (after OoT's tree-shadow pass has drawn its mask: the mask evened out over frames, at this draw's end: mask_stabilize)
    struct MaskGuard {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        Texture* tex = nullptr;
        uint32_t level = 0, layer = 0;
        float w = 0;
        ~MaskGuard() { if (cmd) mask_stabilize(cmd, tex, level, layer, w); }
    } mask_guard;
    if (p.key == 0x3427a1dbefd5e02cull && at.n > 0 && at.color[0])
        if (const float mw = mask_weight(); mw > 0) {
            // Assign fields without a temporary whose destructor would dispatch early.
            mask_guard.cmd = cmd; mask_guard.tex = at.color[0];
            mask_guard.level = at.color_level[0]; mask_guard.layer = at.color_layer[0]; mask_guard.w = mw;
        }
    if (!record_progs().empty() && std::find(record_progs().begin(), record_progs().end(), p.key) != record_progs().end())
        record_draw(s, p, d, at);
    if (d.indirect && args_watch_any()) args_watch_draw(p.key, d.indirect);   // (2026-11-21, RX_VK_ARGS_WATCH)
    if (d.indirect && !d.mesh) args_hold_draw(p.key, d.indirect);   // (2026-11-21, RX_VK_ARGS_HOLD: the sky flash)
    // (RX_VK_DUMP_EACH=<key>,...: in a dump, the pass ends after each draw of those programs, so every one of them is
    // read back on its own)
    struct EachGuard {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        ~EachGuard() { if (cmd) end_pass(cmd); }
    } each_guard;
    {
        static const std::vector<uint64_t> each = [] {
            std::vector<uint64_t> v;
            if (const char* e = getenv("RX_VK_DUMP_EACH"))
                for (const char* q = e; *q;) {
                    char* end;
                    const uint64_t k = strtoull(q, &end, 16);
                    if (end == q) break;
                    v.push_back(k);
                    q = *end ? end + 1 : end;
                }
            return v;
        }();
        // (a key of 1: every draw into a target at least 2048 wide; 2,<width in hex>: every draw into targets that wide)
        if (!each.empty() && dump_on() &&
            (std::find(each.begin(), each.end(), p.key) != each.end() ||
             (each[0] == 1 && at.width >= 2048) || (each[0] == 2 && each.size() > 1 && at.width == each[1])))
            each_guard.cmd = cmd;
    }
    if (sw().log_draws) {
        static int logged;
        if (logged++ < 40)
            logf("vk: draw: program %016llx, %d stages, %d targets %ux%u, colour 0 %#llx format %d, topology %d, count %d",
                 (unsigned long long)p.key, (int)p.stages.size(), at.n, at.width, at.height,
                 (unsigned long long)(at.color[0] ? at.color[0]->gpu : 0), (int)at.color_format[0], (int)topo, d.count);
    }
    // (the descriptors depend on the program, the bindings, the texture slots and the stream's uniform updates:
    // when none changed since the last draw, the set it pushed or bound stands)
    // (longshot) and no texture went since (texture_destroy_generation: an image evicted, or made again at another size or format,
    // in the same recording): the set it pushed or bound named that texture's old views, which go once the GPU is past the texture's
    // last use, a use the reused set no longer counted. The draws after it sampled freed memory, whatever the driver put there next:
    // plants and fences glowing white on a Legion Go S, which RX_VK_DESC_REUSE=never took away (issue 1126)
    const uint64_t reg_gen = registrations_generation(), ub_gen = ub_generation();
    static const bool no_reuse = desc_reuse_level() == 0;   // (RX_VK_DESC_REUSE=never: every draw builds its own)
    const uint64_t dgen = texture_destroy_generation();
    // (longshot, issue 640: a mesh fallback draw also pushes the writes at the compute bind point, for its task and mesh
    // dispatches, so they must be its own. A dispatch since its last draw built the compute program's over them: pushed
    // with the fallback's layout, its task and mesh stages read another program's buffers, and descriptors the push left
    // as they were: stale addresses, like the one RADV faulted on in Hyrule Field (#792))
    const bool slotgen = desc_slotgen_on();
    // (RX_VK_READBACK_EARLY, once a read of pages written in place has waited: a program that writes a storage buffer builds its
    // descriptors at each draw, so each write is noted
    // with the part it is recorded in (vk_memory.cpp early_in_place_write); a draw that kept the set before noted nothing, and a
    // read could have gone on after an earlier writer's part)
    static const bool early = readback_early_on();
    const bool early_rebind = early && memory_readback_early_active() && [&] {
        for (const Stage& st : p.stages)
            for (const auto& d : st.info.storage_buffers_descriptors)
                if (d.is_written) return true;
        return false;
    }();
    // (DS1: a draw that may sample its own depth target while writing it builds its descriptors again, for their layout)
    const bool depth_w = depth_writes_enabled(s, at);
    const bool prev_depth_fb = cb.desc.valid && cb.desc.depth_feedback;
    const bool may_depth_fb = depth_w && at.depth && !gfx_depth_sampled().empty() &&
                              std::find(gfx_depth_sampled().begin(), gfx_depth_sampled().end(), at.depth) != gfx_depth_sampled().end();
    const bool same_desc = !no_reuse && !early_rebind && !prev_depth_fb && !may_depth_fb &&
                           cb.desc.valid && cb.desc.prog == &p && cb.desc.bind == s.bind_gen &&
                           cb.desc.ub == ub_gen && desc_textures_kept(cb.desc.texs, cb.desc.texs_fragile, cb.desc.dgen, dgen) &&
                           (slotgen ? cb.desc.fp_on && desc_slots_kept(cb.desc, reg_gen) : cb.desc.reg == reg_gen) &&
                           (!p.fallback || dw().prog == &p);
    if (p.fallback && !same_desc && dw().prog != &p && cb.desc.valid && cb.desc.prog == &p) {
        static std::atomic<int> told{0};
        if (told++ < 3) logf("vk: fallback: %016llx's descriptors built again after a dispatch", (unsigned long long)p.key);
    }
    if (same_desc && slotgen && cb.desc.reg != reg_gen) st_desc_slotgen_saves++;   // (the global check would have rebuilt)
    if (same_desc && cb.desc.dgen != dgen) {   // (2026-11-21: kept by the destroy ring; checked once, then as of now)
        st_desc_kept++;
        cb.desc.dgen = dgen;
        if (cb.desc.destroy != dgen && desc_textures_kept(cb.desc.texs, cb.desc.texs_fragile, cb.desc.destroy, dgen)) cb.desc.destroy = dgen;
    }
    if (!same_desc) {
        PROF_HOT(PROF_DESC);
        FINE_N(FC_BUILDS, 1);
        trace_tex_hit = nullptr, trace_tex_mask = 0;
        build_descriptors(s, p);   // (textures first used here are uploaded by the recording's upload command buffer)
        FINE_N(FC_WRITES, (int64_t)dw().writes.size());
        static std::string last_logged;
        if (dump_on()) {
            char head[256];
            int hn = snprintf(head, sizeof head, "prog %016llx %ux%u:", (unsigned long long)p.key, at.width, at.height);
            for (int i = 0; i < at.n && hn < 200; i++)   // (the targets' NVN formats and the views' Vulkan ones)
                if (at.color[i])
                    hn += snprintf(head + hn, sizeof head - hn, " c%d:#%u/n%#x/v%d", i, at.color[i]->id,
                                   s.rt.has_cview[i] && s.rt.cview[i].set_format ? (int)s.rt.cview[i].format
                                                                                 : (int)s.rt.color[i]->d.format,
                                   (int)at.color_format[i]);
            if (last_logged != head + dump_inputs())
                last_logged = head + dump_inputs(), logf("vk: dump-in %03d draw %s", dump_seq(), last_logged.c_str());
        }
    }
    if (dump_on()) log_dump_draw(s, p, d);
    PROF_HOT(PROF_CMDS);
    texture_watch_prog(p.key);
    if (!same_desc) gfx_sampled() = draw_sampled();
    if (!same_desc && texture_ds_layouts()) {   // (DS1)
        cb.desc.valid = false;
        gfx_depth_sampled().clear();
        for (const auto& ds : dw().depth_samples) gfx_depth_sampled().push_back(ds.tex);
    }
    static const bool barrier_every = env_on("RX_VK_BARRIER_EVERY_DRAW");   // (an experiment: a pass each)
    if (barrier_every) end_pass(cmd);
    if (lean_mode == 1) {
        if (tl_reactive_wanted) [[unlikely]] reactive_scene_draw(cmd, p, s, at);
    } else {
        if (lean_mode == 2 && !tl_reactive_wanted) [[unlikely]]
            draw_lean_note_check("reactive_wanted", !reactive::wanted(), true, 0, reactive::wanted());
        reactive_scene_draw(cmd, p, s, at);
    }
    uint16_t writes, samples;
    {
        FINE_SCOPE(FT_HAZARD);
        writes = draw_hazards(cmd, p, s, at, samples);
    }
    bool depth_fb = false;
    if (at.depth && texture_ds_layouts()) {   // (DS1, upstream #2705: the depth target's layout for this draw, and its samples')
        const bool open_ro = ps.open && ps.depth == at.depth_view && ps.depth_layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        at.depth_layout = depth_attachment_layout((samples & (1u << 8)) != 0, (writes & (1u << 8)) != 0, open_ro);
        depth_fb = at.depth_layout == VK_IMAGE_LAYOUT_GENERAL;
        if (depth_fb)
            for (const auto& ds : dw().depth_samples)
                if (ds.tex == at.depth) dw().imgs[ds.img_index].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    }
    if (depth_fb || prev_depth_fb) descriptors_disturbed();
    for (Texture* t : gfx_depth_sampled()) {   // (empty with the switch off)
        if (!is_depth_texture(t)) continue;
        const VkImageLayout want = (depth_fb && t == at.depth) ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        if (t->layout != want) end_pass(cmd);
        texture_transition_layout(cmd, t, want);
    }
    BufferRef mesh_args{};
    uint32_t mesh_args_at = 0;
    // (RX_VK_MESH_ARGS=1: rewritten {count, 1, 1, first}. Off: it did not bring the canopies back, and it ends the pass at each draw)
    // (amd-fix, 11-07: on by default with the firsts (RX_VK_MESH_FIRST), the canopies back; RX_VK_MESH_ARGS=0: off. A single indirect
    // draw has no stride of its own: its entry is NVN's 16 bytes, taken as 8 the first was never copied)
    static const bool mesh_rewrite = getenv("RX_VK_MESH_ARGS") && atoi(getenv("RX_VK_MESH_ARGS")) != 0;   // (sharkiix version: off, as upstream)
    if (mesh_rewrite && d.mesh && d.indirect) {   // (out of the pass: a copy cannot be made in one)
        const uint32_t n = (uint32_t)std::clamp(d.max, 1, (int)(kMeshArgs / 2)), stride = d.stride ? (uint32_t)d.stride : 16u;
        BufferRef src = gpu_buffer_bind(d.indirect, (uint64_t)n * stride, false);
        if (!src) SKIP_HERE();
        if (mesh_args_ready()) {
            static const uint32_t word = getenv("RX_VK_MESH_COUNT_WORD") ? (uint32_t)atoi(getenv("RX_VK_MESH_COUNT_WORD")) : 0;
            end_pass(cmd);
            full_barrier(cmd);
            static thread_local std::vector<VkBufferCopy> copies;
            copies.clear();
            mesh_args_at = mesh_args_take(n);
            static const bool show = env_on("RX_VK_LOG_MESH_INDIRECT");
            if (show && mesh_args_at > 4096 && (mesh_args_at & 4095) < n) {   // (the counts the GPU copied, of the last 4096)
                uint32_t nonzero = 0, most = 0;
                uint64_t sum = 0;
                for (uint32_t i = mesh_args_at - 4096; i < mesh_args_at; i++) {
                    const uint32_t v = mesh_args_words[i * 4];
                    nonzero += v != 0, most = std::max(most, v), sum += v;
                }
                logf("vk: mesh counts: %u of 4096 not zero, largest %u, sum %llu", nonzero, most, (unsigned long long)sum);
            }
            {   // (amd-fix, RX_VK_LOG_MESH_PERPROG=1, diagnosis: per mesh program, the counts and firsts the GPU wrote, 4096 to 8192 entries ago)
                static const bool per_prog = env_on("RX_VK_LOG_MESH_PERPROG");
                if (per_prog) {
                    static std::vector<uint64_t> prog_at(kMeshArgs);
                    static uint32_t last_window = 0;
                    static int windows_told = 0;
                    const uint32_t window = mesh_args_at / 4096;
                    if (window != last_window && mesh_args_at >= 8192 && windows_told < 40) {
                        last_window = window;
                        windows_told++;
                        struct Agg { uint32_t entries = 0, nonzero = 0, most = 0, first_most = 0; uint64_t sum = 0; };
                        std::map<uint64_t, Agg> agg;
                        for (uint32_t i = mesh_args_at - 8192; i < mesh_args_at - 4096; i++) {
                            Agg& a = agg[prog_at[i]];
                            const uint32_t v = mesh_args_words[i * 4];
                            a.entries++, a.nonzero += v != 0, a.most = std::max(a.most, v), a.sum += v;
                            a.first_most = std::max(a.first_most, mesh_args_words[i * 4 + 3]);
                        }
                        for (const auto& [k, a] : agg)
                            logf("vk: mesh perprog window %u prog %016llx: %u entries, %u not zero, largest %u, sum %llu, largest first %u", window,
                                 (unsigned long long)k, a.entries, a.nonzero, a.most, (unsigned long long)a.sum, a.first_most);
                    }
                    for (uint32_t i = 0; i < n; i++) prog_at[(mesh_args_at + i) % kMeshArgs] = p.key;
                }
            }
            for (uint32_t i = 0; i < n; i++) {
                copies.push_back({src.offset + i * stride + word * 4, (VkDeviceSize)(mesh_args_at + i) * 16, 4});
                // (the first: NVN2's entry is {count, first}. Word 3 is the culling pass's own (an atomic max, read back as "70 0 0 70",
                // "60 0 0 950"): taken as the first, it sent the draws past the records. RX_VK_MESH_FIRST_WORD=<n>)
                static const uint32_t first_word = getenv("RX_VK_MESH_FIRST_WORD") ? (uint32_t)atoi(getenv("RX_VK_MESH_FIRST_WORD")) : 1u;
                if (stride >= 8) copies.push_back({src.offset + i * stride + first_word * 4, (VkDeviceSize)(mesh_args_at + i) * 16 + 12, 4});
            }
            vkCmdCopyBuffer(cmd, src.buffer, mesh_args_buffer, (uint32_t)copies.size(), copies.data());
            full_barrier(cmd);
            mesh_args = {mesh_args_buffer, (VkDeviceSize)mesh_args_at * 16, (VkDeviceSize)n * 16, 0};
        }
    }
    // (base PS5, RX_VK_FB_MULTI) a fallback indirect draw, record by record: this part of draw() runs once a record
    fallback_sub = 0, fallback_subs = 1, fallback_multi = false;
    if (p.fallback && d.mesh && d.indirect && mesh_conv_buf && fb_multi_on() && (mesh_conv_n > 1 || d.count_addr)) {
        const uint32_t n = d.count_addr ? mesh_conv_n : (uint32_t)std::clamp(d.max, 1, 4096);
        fallback_subs = std::min(n, fb_max_draws());
        if (!fallback_subs || !fb_gate_ready() || !mesh_ring_address) SKIP_HERE();   // (a count the gate could not read: left out, as before)
        fallback_multi = true;
        fb_st_draws++, fb_st_subs += fallback_subs, fb_st_counted += d.count_addr != 0, fb_st_cut += n > fallback_subs;
    }
fallback_next_record:
    const FallbackRole fallback_role = p.fallback && d.mesh ? fallback_role_of(p, s, at, d) : FallbackRole::None;
    if (fallback_role == FallbackRole::DepthOnly && fallback_list_held(d.indirect)) SKIP_HERE();
    if (p.fallback && d.mesh && !fallback_record(cmd, p, d)) {
        if (fallback_role == FallbackRole::Colour && p.compute_state.load(std::memory_order_acquire) == 1)
            fallback_list_hold(d.indirect, true);
        SKIP_HERE();
    }
    if (fallback_role == FallbackRole::Colour) fallback_list_hold(d.indirect, false);
    twin_carry(cmd, p.key, at);   // (2026-11-21: the cloud map's other buffer, a frame now and then: the sky's clouds)
    // (2026-12-03, LENS_FG1) Snapshot the scene colour immediately before and after OoT's Lens of Truth eye pass
    // (0xd547af983903a518) so temporal_upscale stamps zero motion and near-plane depth on the stationary purple ring &
    // sparkles (fixing both upscaler shimmer and FSR 3.1 FG jumping/double-ring ghosts). Zero cost when unequipped.
    struct LensGuard {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        Texture* tex = nullptr;
        uint32_t level = 0, layer = 0;
        ~LensGuard() {
            if (cmd) {
                end_pass(cmd);
                temporal_lens_after(cmd, tex, level, layer);
            }
        }
    } lens_guard;
    if (p.key == 0xd547af983903a518ull && at.n > 0 && at.color[0] &&
        at.color[0]->samples == VK_SAMPLE_COUNT_1_BIT && temporal_scene_size(at.width, at.height) &&
        temporal_lens_wanted()) {
        end_pass(cmd);
        if (temporal_lens_before(cmd, at.color[0], at.color_level[0], at.color_layer[0]))
            lens_guard.cmd = cmd, lens_guard.tex = at.color[0], lens_guard.level = at.color_level[0],
            lens_guard.layer = at.color_layer[0];
    }
    // (2026-12-03, FX1/FX1c, RX_VK_FG_FX=1: off by default) Additive effects into the scene (blended with the target's colour
    // added whole, depth tested, no depth written: glows, flames, sparkles, a dead Poe's soul): each run of them is bracketed,
    // the scene copied at its first draw and again at the next other draw into the scene (vk_temporal.cpp temporal_fx_draw), so
    // the upscale has the pixels the small effects lit and frame generation shows those from the new frame instead of blending
    // them at two places. Nothing at all while it is off (one static bool)
    if (at.n > 0 && at.color[0] && at.color[0]->samples == VK_SAMPLE_COUNT_1_BIT && temporal_fx_wanted() &&
        temporal_scene_size(at.width, at.height) && temporal_scene_format(at.color[0]->format)) {
        const bool effect = at.depth && (s.color.blend_en & 1u) && s.ds.dt && !s.ds.dw && (s.chmask.mask & 7u) &&
                            blend_factor(s.blend[0].dst_rgb) == VK_BLEND_FACTOR_ONE;
        if (effect || temporal_fx_run_open())
            temporal_fx_draw(cmd, at.color[0], at.color_level[0], at.color_layer[0], effect, p.key, d.count, d.instances,
                             d.indexed, end_pass);
    }
    {
        FINE_SCOPE(FT_HAZARD);
        const bool pass_hit =
            ps.open && (!at.depth || ps.depth_layout == at.depth_layout) &&
            draw_overhead_lean::pass_targets_eq(ps.color, ps.n, ps.depth, ps.width, ps.height,
                                                at.color_view, at.n, at.depth_view, at.width, at.height);
        if (lean_mode == 1) {
            if (!pass_hit) [[unlikely]] begin_pass(cmd, at);
        } else {
            if (lean_mode == 2) [[unlikely]] {
                bool leg_hit = ps.open && ps.depth == at.depth_view && (!at.depth || ps.depth_layout == at.depth_layout) &&
                               ps.n == at.n && ps.width == at.width && ps.height == at.height;
                for (int i = 0; i < at.n && leg_hit; i++) leg_hit = ps.color[i] == at.color_view[i];
                draw_lean_note_check("begin_pass pass_targets_eq", pass_hit == leg_hit, pass_hit, pass_hit, leg_hit);
            }
            begin_pass(cmd, at);
        }
    }
    probe_draw(s, p, ps.draws);   // (longshot: RX_VK_PROBE)
    gprof_run(cmd, p.key);   // (RX_VK_PASS_TIMING=2)
    ps.prog = p.key;
    if (!ps.first_prog) ps.first_prog = p.key;
    if (pass_trace_on() && ps.sampled.size() < 6) {
        for (const Texture* t : gfx_sampled()) {
            if (!t || std::find(ps.sampled.begin(), ps.sampled.end(), t) != ps.sampled.end()) continue;
            ps.sampled.push_back(t);
            if (ps.sampled.size() == 6) break;
        }
    }
    ps.sampled_targets |= samples;
    ps.written |= writes;
    if (pl != cb.pipeline) {
        FINE_SCOPE(FT_BINDPL);
        FINE_N(FC_BIND_PIPE, 1);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl), cb.pipeline = pl;
        if (cb.push_valid && p.push_stages != cb.push_stages) cb.push_valid = false;
        if (p.fallback) {
            // A static-stride pipeline invalidates the dynamic strides, even with no vertex bindings.
            // Drop both bind-skip caches; the resolved buffer references themselves are still reusable.
            cb.vb_valid = false;
            cb.vertex_set.on = false;
        }
    }
    if (!same_desc && !(fb_opt_on() && fallback_multi && fallback_sub > 0)) {   // (FB2: sub 0 already bound graphics descriptors for this draw)
        FINE_SCOPE(FT_BINDDESC);
        if (!(lean_mode ? bind_descriptors_lean : bind_descriptors)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p)) SKIP_HERE();
        cb.desc.valid = true, cb.desc.prog = &p, cb.desc.bind = s.bind_gen, cb.desc.reg = reg_gen;
        cb.desc.ub = ub_gen, cb.desc.dgen = dgen;
        cb.desc.depth_feedback = depth_fb;   // (DS1)
        cb.desc.texs = desc_texs(), cb.desc.texs_fragile = desc_texs_fragile;   // (2026-11-21: assign keeps its storage)
        cb.desc.fp_on = desc_fp_on;
        if (desc_fp_on)   // (Descriptor reuse: what its handles resolved; the next such draw may keep it through other slots' churn)
            cb.desc.fp = desc_fp(), cb.desc.fp_dummy = desc_fp_dummy, cb.desc.samp = desc_samp_seen,
            cb.desc.destroy = desc_destroy_seen;
    } else {
        st_desc_reused++;
    }
    {
        FINE_SCOPE(FT_PUSHC);
        push_constants(cmd, p, &at);
    }
    if (watched(p.key)) {   // (RX_VK_WATCH_PROG: the draw's state, 80 lines)
        static std::atomic<int> n{0};
        if (n++ < 80) {
            char line[600];
            int k = snprintf(line, sizeof line, "vk: watch draw %016llx %ux%u targets %d: blend_en %#x logic %u wm", (unsigned long long)p.key,
                             at.width, at.height, at.n, (unsigned)s.color.blend_en, (unsigned)s.color.logic_op);
            for (int i = 0; i < at.n && k < 500; i++) {
                const nvn_blend_st& b = s.blend[i];
                k += snprintf(line + k, sizeof line - k, " [%d: wm %x src %#x dst %#x eq %u / a %#x %#x %u fmt %d]", i,
                              (unsigned)(s.chmask.mask >> (4 * i) & 15), (unsigned)b.src_rgb, (unsigned)b.dst_rgb, (unsigned)b.eq_rgb,
                              (unsigned)b.src_a, (unsigned)b.dst_a, (unsigned)b.eq_a, (int)at.color_format[i]);
            }
            snprintf(line + k, sizeof line - k, " blendc %.2f %.2f %.2f %.2f depth %d", s.blend_color[0], s.blend_color[1],
                     s.blend_color[2], s.blend_color[3], at.depth ? 1 : 0);
            logf("%s", line);
        }
    }
    {
        FINE_SCOPE(FT_DYN);
        dynamic_state(cmd, s, at, topo, d.mesh && !p.fallback, p);
    }
    if (trace_tex_hit && texture_frame_no() % 30 == 0) {
        static std::atomic<int> told{0};
        if (told++ < 600) {
            char ds[80] = "", poly[40] = "";
            int k = 0;
            for (size_t i = 0; i < sizeof s.ds && k < 70; i++) k += snprintf(ds + k, sizeof ds - k, "%02x", ((const uint8_t*)&s.ds)[i]);
            k = 0;
            for (size_t i = 0; i < sizeof s.poly && k < 30; i++) k += snprintf(poly + k, sizeof poly - k, "%02x", ((const uint8_t*)&s.poly)[i]);
            logf("vk: trace frame %llu tex #%u %ux%u prog %016llx target %ux%u x%d depth %d fmt0 %d wm %x blend_en %x topo %d count %d inst %d first %d base %d "
                 "%s%s%s groups %d ds %s poly %s vp0 %.0f %.0f %.0f %.0f sc %d %d %d %d cull-ish vs0 %#llx",
                 (unsigned long long)texture_frame_no(), trace_tex_hit->id, trace_tex_hit->width, trace_tex_hit->height, (unsigned long long)p.key, at.width,
                 at.height, at.n, at.depth ? 1 : 0, (int)at.color_format[0], (unsigned)s.chmask.mask, (unsigned)s.color.blend_en, (int)topo, d.count,
                 d.instances, d.first, d.base_vertex, d.indexed ? "indexed " : "", d.indirect ? "indirect " : "", d.mesh ? "mesh " : "", d.groups[0], ds, poly,
                 s.viewport[0][0], s.viewport[0][1], s.viewport[0][2], s.viewport[0][3], s.scissor[0], s.scissor[1], s.scissor[2], s.scissor[3],
                 (unsigned long long)s.vbuf[0].address);
            if (d.mesh) {   // (what the task and mesh stages have bound, and the first words of the small tables: pointers)
                for (int st : {6, 7})
                    for (int i = 0; i < 4; i++) {
                        const nvn_p_bind_buf& b = s.ssbo[st][i];
                        if (!b.addr) continue;
                        uint64_t w[10]{};
                        memory_read_as_submitted(b.addr, w, std::min<uint64_t>(sizeof w, b.size));
                        logf("vk: trace   stage %d ssbo %d %#llx size %#llx: %llx %llx %llx %llx %llx %llx %llx %llx", st, i, (unsigned long long)b.addr,
                             (unsigned long long)b.size, (unsigned long long)w[0], (unsigned long long)w[1], (unsigned long long)w[2], (unsigned long long)w[3],
                             (unsigned long long)w[4], (unsigned long long)w[5], (unsigned long long)w[6], (unsigned long long)w[7]);
                    }
            }
        }
    }
    if (d.indexed && s.restart) {   // (RX_VK_LOG_RESTART=1: the restarts draws ask for, by topology, index type and index)
        static const bool log_restart = env_on("RX_VK_LOG_RESTART");
        if (log_restart) {
            static std::mutex m;
            static std::map<uint64_t, int64_t> seen;
            const uint64_t key = (uint64_t)topo << 40 | (uint64_t)d.itype << 32 | s.restart_index;
            std::lock_guard l(m);
            const int64_t n = ++seen[key];
            if ((n == 1 && seen.size() <= 60) || n == 1000 || n == 100000)
                logf("vk: restart (%lld draws so far): prog %016llx topology %d index type %d restart index %#x%s count %d",
                     (long long)n, (unsigned long long)p.key, (int)topo, d.itype, s.restart_index,
                     d.indirect ? " indirect" : "", d.count);
        }
    }
    StatsQuery stats_query(cmd, p.key, d);   // (EvilOOT, RX_VK_DRAW_STATS)
    OccGuard occ(cmd, d);   // (longshot: after stats_query, so it ends first, inside the pass; begun by occ.issue())
    if (stats_frame_now() && stats_prog_wanted(p.key)) {   // (and the wanted programs' buffers: a mesh draw's stages, fragment)
        for (const int stage : {6, 7, 1}) stats_dump_stage(p.key, s, stage);
        // (and as the GPU holds them, after it: RX_VK_GPU_DUMP=1 only; its bindings can sync a pool's mirror mid-frame, and
        // the culling chain then measured as broken)
        static const bool gpu_dump_on = env_on("RX_VK_GPU_DUMP");
        if (stats_query.cmd && gpu_dump_on) stats_query.state = &s, stats_query.prog = p.key;
    }
    if (d.mesh) {
        if (p.fallback) {   // (longshot: the generated vertex stage reads the records; one vertex a corner)
            // (2026-11-24, OQ1: the Kakariko gate GPU hang) a real occlusion query around a mesh-fallback draw hung the console's
            // GPU: 507e946d64f2d55e, the gate's and crates' samples-passed proxy (a flat colour), at one spot by Death Mountain's
            // gate (newlogs19-47; bisected to it, and RX_VK_OCC_QUERIES=0 stopped it, newlogs48). Its query is not begun here, so
            // the game's report for it reads "visible" (occ_collect), as for any query never begun; every other draw keeps its
            // real count. RX_VK_OCC_FALLBACK=1: begun, as before
            static const bool occ_fallback = env_on("RX_VK_OCC_FALLBACK");
            if (occ_fallback) occ.issue();
            else occ.drop(kOccReturned);
            vkCmdDrawIndirect(cmd, fallback_draw_records, 0, 1, sizeof(VkDrawIndirectCommand));   // (its count: the records taken)
            st_mesh++;
            st_draws++, ps.draws++;
            if (++fallback_sub < fallback_subs) goto fallback_next_record;   // (base PS5, RX_VK_FB_MULTI: the next record)
            {   // (every ~20000 such draws: what the record-by-record fallback did)
                static std::atomic<uint64_t> last{0};
                const uint64_t n = fb_st_draws.load();
                if (n && n - last.load() >= 20000) {
                    last = n;
                    logf("vk: mesh fallback: %llu indirect draws as %llu records (%llu with a count buffer, %llu cut at RX_VK_FB_MAX_DRAWS=%u, %llu counts unread)",
                         (unsigned long long)n, (unsigned long long)fb_st_subs.load(), (unsigned long long)fb_st_counted.load(),
                         (unsigned long long)fb_st_cut.load(), fb_max_draws(), (unsigned long long)fb_st_gate_fail.load());
                }
            }
            return;
        }
        {   // (amd-fix, diagnosis) RX_VK_LOG_MESH_PROGS=1: each mesh program's first draw and every 600th, with what its
            // indirect arguments hold in guest memory (0 groups: the culling pass before it left nothing)
            static const bool per_prog = env_on("RX_VK_LOG_MESH_PROGS");
            if (dump_on() && d.indirect && dump_mesh_indirect().size() < 256) dump_mesh_indirect().push_back({p.key, d.indirect});
            if (per_prog) {
                static std::mutex mm;
                static std::unordered_map<uint64_t, uint64_t> seen;
                uint64_t n;
                {
                    std::lock_guard lk(mm);
                    n = seen[p.key]++;
                }
                if (n % 600 == 0 && seen.size() < 400) {
                    uint32_t w[3] = {(uint32_t)d.groups[0], (uint32_t)d.groups[1], (uint32_t)d.groups[2]}, draws = (uint32_t)std::max(d.max, 1);
                    if (d.indirect) host->gpu_read(d.indirect, w, sizeof w);
                    if (d.count_addr) host->gpu_read(d.count_addr, &draws, 4);
                    logf("vk: mesh prog %016llx draw #%llu frame %llu: groups %u %u %u, %u draws (max %d), indirect %#llx count %#llx; codes%s",
                         (unsigned long long)p.key, (unsigned long long)n, (unsigned long long)texture_frame_no(), w[0], w[1], w[2],
                         draws, d.max, (unsigned long long)d.indirect, (unsigned long long)d.count_addr, program_code_keys(s).c_str());
                }
            }
        }
        {   // (RX_VK_LOG_MESH_DRAWS=1: how large each is, the largest so far, 400 lines)
            static const bool log_sizes = env_on("RX_VK_LOG_MESH_DRAWS");
            if (log_sizes) {
                static std::atomic<int> told{0};
                static std::atomic<uint32_t> most{0};
                uint32_t w[3] = {(uint32_t)d.groups[0], (uint32_t)d.groups[1], (uint32_t)d.groups[2]}, draws = (uint32_t)std::max(d.max, 1);
                if (d.indirect) host->gpu_read(d.indirect, w, sizeof w);
                if (d.count_addr) host->gpu_read(d.count_addr, &draws, 4);
                const uint64_t size = (uint64_t)w[0] * w[1] * w[2] * draws;
                uint32_t was = most.load();
                if (size > was && told++ < 400) {
                    most = (uint32_t)std::min<uint64_t>(size, 0xFFFFFFFFu);
                    logf("vk: mesh draw prog %016llx frame %llu: groups %u %u %u, %u draws (max %d, stride %d), indirect %#llx count %#llx", (unsigned long long)p.key,
                         (unsigned long long)texture_frame_no(), w[0], w[1], w[2], draws, d.max, d.stride, (unsigned long long)d.indirect, (unsigned long long)d.count_addr);
                }
            }
        }
        {   // (RX_VK_LOG_MESH_INDIRECT=1: what indirect mesh draws hold, 300 lines)
            static const bool on = env_on("RX_VK_LOG_MESH_INDIRECT");
            static std::atomic<int> told{0};
            if (on && d.indirect && told < 300) {
                uint32_t w[12]{}, cnt = 0;
                host->gpu_read(d.indirect, w, sizeof w);
                if (d.count_addr) host->gpu_read(d.count_addr, &cnt, 4);
                told++;
                logf("vk: mesh indirect prog %016llx: stride %d max %d count %u (at %#llx): %u %u %u %u %u %u %u %u", (unsigned long long)p.key, d.stride, d.max, cnt,
                     (unsigned long long)d.count_addr, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
            }
        }
        if (d.indirect) {
            BufferRef cnt = d.count_addr ? gpu_buffer_bind(d.count_addr, 4, false) : BufferRef{};
            if (mesh_conv_buf) {   // (EvilOOT: the records as {count, 1, 1}, mesh_indirect_convert)
                // (longshot: as many records as mesh_indirect_convert wrote, not the game's maximum)
                const uint32_t conv_n = (uint32_t)std::clamp(d.max, 1, 4096);
                occ.issue();
                if (cnt && vkCmdDrawMeshTasksIndirectCountEXT)
                    vkCmdDrawMeshTasksIndirectCountEXT(cmd, mesh_conv_buf, mesh_conv_off, cnt.buffer, cnt.offset, conv_n, 12);
                else
                    vkCmdDrawMeshTasksIndirectEXT(cmd, mesh_conv_buf, mesh_conv_off, conv_n, 12);
                mesh_conv_buf = VK_NULL_HANDLE;
                st_mesh++;
                st_draws++, ps.draws++;
                return;
            }
            if (d.max < 0 || d.stride < 0) SKIP_HERE();   // (longshot: the game's ints; a negative count was ~4e9 draws)
            if (!mesh_args.buffer) {
                mesh_args = gpu_buffer_bind(d.indirect, (uint64_t)std::max(d.max, 1) * std::max(d.stride, 12), false);
                if (!mesh_args) SKIP_HERE();
            }
            const uint32_t step = mesh_args.buffer == mesh_args_buffer && mesh_args_buffer ? 16u : (uint32_t)std::max(d.stride, 12);
            if (mesh_args.buffer == mesh_args_buffer && mesh_args_buffer) {   // (the task programs' firsts: this draw's entries)
                const uint64_t firsts = mesh_args_address + mesh_args.offset + 12;
                vkCmdPushConstants(cmd, p.layout, p.push_stages, Shader::Backend::SPIRV::MESH_FIRST_PUSH_OFFSET, 8, &firsts);
                cb.push_valid = false;
            }
            occ.issue();
            if (cnt && vkCmdDrawMeshTasksIndirectCountEXT)
                vkCmdDrawMeshTasksIndirectCountEXT(cmd, mesh_args.buffer, mesh_args.offset, cnt.buffer, cnt.offset, d.max, step);
            else
                vkCmdDrawMeshTasksIndirectEXT(cmd, mesh_args.buffer, mesh_args.offset, (uint32_t)std::max(d.max, 1), step);
        } else {
            if (mesh_args_ready()) {   // (a direct draw's first: in an entry of its own, or entry 0's 0)
                uint32_t at = 0;
                if (d.first_task) {
                    at = mesh_args_take(1);
                    mesh_args_words[at * 4 + 3] = (uint32_t)d.first_task;
                }
                const uint64_t firsts = mesh_args_address + (uint64_t)at * 16 + 12;
                vkCmdPushConstants(cmd, p.layout, p.push_stages, Shader::Backend::SPIRV::MESH_FIRST_PUSH_OFFSET, 8, &firsts);
                cb.push_valid = false;
            }
            occ.issue();
            vkCmdDrawMeshTasksEXT(cmd, (uint32_t)std::max(d.groups[0], 0), (uint32_t)std::max(d.groups[1], 1),
                                  (uint32_t)std::max(d.groups[2], 1));
        }
        st_mesh++;
        st_draws++, ps.draws++;
        return;
    }
    // vertex streams (from their pools, strides dynamic) and the zero stream
    // (the same streams are bound for draw after draw: the pool lookup, which was ~8% of a race under the lock, is
    // skipped until the submission or the mirror changes. The whole set, already bound on this command buffer, skips
    // the lookup and the bind)
    const int64_t fine_vertex_t0 = g_fine ? prof_now() : 0;
    uint64_t vaddr[16]{};
    uint64_t vsize[16]{};
    uint32_t vstride_key[16]{};
    for (int i = 0; i < 16; i++) {
        if (i == 15 || !s.vbuf[i].address) continue;
        vaddr[i] = s.vbuf[i].address, vsize[i] = s.vbuf[i].size, vstride_key[i] = s.vstream[i].stride;
    }
    const uint64_t vstamp = gpu_bind_stamp();
    bool vertex_complete = true;   // (longshot: every stream bound; else a zero_buffer stands in, and a count means nothing)
    if (!vertex_set_same(vstamp, vaddr, vsize, vstride_key, cb.vertex_set.stamp, cb.vertex_set.addr, cb.vertex_set.size,
                         cb.vertex_set.stride, cb.vertex_set.on)) {
        VkBuffer vbufs[16];
        VkDeviceSize voffs[16], vsizes[16], vstrides[16];
        bool complete = true;
        for (uint32_t b = 0; b < 16; b++) {
            vbufs[b] = zero_buffer, voffs[b] = 0, vsizes[b] = 65536, vstrides[b] = 0;
            if (b == 15 || !s.vbuf[b].address) continue;
            const uint64_t vb_addr = s.vbuf[b].address, vb_size = std::max<uint64_t>(s.vbuf[b].size, 1);
            const uint64_t vb_stamp = gpu_bind_stamp();
            BufferRef r;
            if (vertex_bind_reuse(vb_addr, vb_size, vb_stamp, kept_vb[b].addr, kept_vb[b].size, kept_vb[b].stamp, kept_vb[b].ok))
                r = kept_vb[b].ref;
            else {
                r = gpu_buffer_bind(vb_addr, vb_size, false);
                kept_vb[b] = {vb_addr, vb_size, gpu_bind_stamp(), r, r ? 1 : 0};
            }
            if (!r) {
                complete = false;
                continue;
            }
            vbufs[b] = r.buffer, voffs[b] = r.offset, vsizes[b] = s.vbuf[b].size ? s.vbuf[b].size : VK_WHOLE_SIZE;
            vstrides[b] = s.vstream[b].stride;
        }
        // (only the bindings that changed: vertex_bind_range. RX_VK_VB_RANGE=0: all 16 at each change, as before)
        static const bool vb_all = getenv("RX_VK_VB_RANGE") && atoi(getenv("RX_VK_VB_RANGE")) == 0;
        uint32_t vb_first = 0, vb_count = 0;
        vertex_bind_range(vbufs, voffs, vsizes, vstrides, cb.vb.b, cb.vb.o, cb.vb.z, cb.vb.s, cb.vb_valid, &vb_first, &vb_count);
        if (vb_count && vb_all) vb_first = 0, vb_count = 16;
        if (vb_count) {
            FINE_N(FC_VBIND, 1);
            vkCmdBindVertexBuffers2(cmd, vb_first, vb_count, vbufs + vb_first, voffs + vb_first, vsizes + vb_first, vstrides + vb_first);
            if (cmd_fast_on()) {
                std::memcpy(cb.vb.b + vb_first, vbufs + vb_first, vb_count * sizeof vbufs[0]);
                std::memcpy(cb.vb.o + vb_first, voffs + vb_first, vb_count * sizeof voffs[0]);
                std::memcpy(cb.vb.z + vb_first, vsizes + vb_first, vb_count * sizeof vsizes[0]);
                std::memcpy(cb.vb.s + vb_first, vstrides + vb_first, vb_count * sizeof vstrides[0]);
            } else {
                std::memcpy(cb.vb.b, vbufs, sizeof vbufs), std::memcpy(cb.vb.o, voffs, sizeof voffs);
                std::memcpy(cb.vb.z, vsizes, sizeof vsizes), std::memcpy(cb.vb.s, vstrides, sizeof vstrides);
            }
            cb.vb_valid = true;
        }
        vertex_complete = complete;
        if (complete && gpu_bind_stamp() == vstamp) {
            cb.vertex_set.stamp = vstamp;
            for (int i = 0; i < 16; i++) {
                const bool used = i != 15 && vaddr[i];
                cb.vertex_set.addr[i] = used ? vaddr[i] : 0;
                cb.vertex_set.size[i] = used ? (vsize[i] ? vsize[i] : 1) : 0;
                cb.vertex_set.stride[i] = used ? vstride_key[i] : 0;
            }
            cb.vertex_set.on = true;
        } else
            cb.vertex_set.on = false;
    }
    if (g_fine) fine_ns[FT_VERTEX] += prof_now() - fine_vertex_t0;
    if (!vertex_complete) occ.drop(kOccVertexInput);
    const VkIndexType itype = d.itype == 0 ? VK_INDEX_TYPE_UINT8_EXT : d.itype == 1 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
    if (d.indexed && d.itype == 0 && !dev.index_uint8) SKIP_HERE();
    if (d.prim == NVN_DRAW_PRIMITIVE_QUADS) {   // (quads as two triangles each: indices made in the stream)
        if (d.indirect || d.count < 4) SKIP_HERE();
        if (d.count > (1 << 24)) SKIP_HERE();   // (longshot: 4M quads at most; the game's count sized host vectors of up to 16 GB)
        const uint32_t quads = (uint32_t)d.count / 4, unit = d.itype == 0 ? 1 : d.itype == 1 ? 2 : 4;
        std::vector<uint32_t> src(d.indexed ? (size_t)quads * 4 : 0);
        if (d.indexed) {
            std::vector<uint8_t> raw((size_t)quads * 4 * unit);
            if (!memory_read_as_submitted(d.ibuf, raw.data(), raw.size())) SKIP_HERE();
            for (size_t i = 0; i < src.size(); i++) {
                uint32_t v = 0;
                std::memcpy(&v, raw.data() + i * unit, unit);
                src[i] = v;
            }
        }
        const uint64_t at6 = stream_alloc((uint64_t)quads * 6 * 4, 16);
        if (at6 == UINT64_MAX) SKIP_HERE();
        uint32_t* out = reinterpret_cast<uint32_t*>(cur->mapped + at6);
        for (uint32_t q = 0; q < quads; q++) {
            const uint32_t b = q * 4;
            const uint32_t v[4] = {d.indexed ? src[b] : (uint32_t)d.first + b, d.indexed ? src[b + 1] : (uint32_t)d.first + b + 1,
                                   d.indexed ? src[b + 2] : (uint32_t)d.first + b + 2, d.indexed ? src[b + 3] : (uint32_t)d.first + b + 3};
            const uint32_t tri[6] = {v[0], v[1], v[2], v[0], v[2], v[3]};
            std::memcpy(out + q * 6, tri, sizeof tri);
        }
        bind_index(cmd, cur->stream, at6, VK_INDEX_TYPE_UINT32);
        occ.issue();
        vkCmdDrawIndexed(cmd, quads * 6, (uint32_t)std::max(1, d.instances), 0, d.indexed ? d.base_vertex : 0,
                         (uint32_t)d.base_instance);
        st_draws++, ps.draws++;
        return;
    }
    if (d.indirect) {
        // (longshot) the records the draw reads, at the stride it reads them with (20 for indexed draws), all bound; a
        // negative count or stride from the game is no draw
        if (d.max < 0 || d.stride < 0) SKIP_HERE();
        const int ind_stride = std::max(d.stride, d.indexed ? 20 : 16);
        BufferRef args = gpu_buffer_bind(d.indirect, (uint64_t)std::max(d.max, 1) * (uint64_t)ind_stride, false);
        BufferRef cnt = d.count_addr ? gpu_buffer_bind(d.count_addr, 4, false) : BufferRef{};
        if (!args) SKIP_HERE();
        if (d.indexed) {
            BufferRef ib = gpu_buffer_bind(d.ibuf, 4, false);
            if (!ib) SKIP_HERE();
            bind_index(cmd, ib.buffer, ib.offset, itype);
            occ.issue();
            if (cnt) vkCmdDrawIndexedIndirectCount(cmd, args.buffer, args.offset, cnt.buffer, cnt.offset, std::max(d.max, 1), ind_stride);
            else vkCmdDrawIndexedIndirect(cmd, args.buffer, args.offset, std::max(d.max, 1), ind_stride);
        } else {
            occ.issue();
            if (cnt) vkCmdDrawIndirectCount(cmd, args.buffer, args.offset, cnt.buffer, cnt.offset, std::max(d.max, 1), ind_stride);
            else vkCmdDrawIndirect(cmd, args.buffer, args.offset, std::max(d.max, 1), ind_stride);
        }
    } else if (d.indexed) {
        const uint32_t unit = d.itype == 0 ? 1 : d.itype == 1 ? 2 : 4;
        BufferRef ib;
        {
            FINE_SCOPE(FT_VERTEX);
            ib = gpu_buffer_bind(d.ibuf, (uint64_t)std::max(d.count, 1) * unit, false);
            if (!ib) SKIP_HERE();
            FINE_N(FC_IBIND, 1);
            bind_index(cmd, ib.buffer, ib.offset, itype);
        }
        FINE_SCOPE(FT_DRAWCALL);
        occ.issue();
        vkCmdDrawIndexed(cmd, (uint32_t)d.count, (uint32_t)std::max(1, d.instances), 0, d.base_vertex, (uint32_t)d.base_instance);
    } else {
        FINE_SCOPE(FT_DRAWCALL);
        occ.issue();
        vkCmdDraw(cmd, (uint32_t)d.count, (uint32_t)std::max(1, d.instances), (uint32_t)d.first, (uint32_t)d.base_instance);
    }
    st_draws++, ps.draws++;
}

/// A dispatch over 2 ms is logged, 60 times, and only while RX_VK_SLOW_DISPATCH is set. Off, the clock is not read.
bool slow_dispatch_timing() {
    static const int on = env_on("RX_VK_SLOW_DISPATCH");
    return on;
}

struct DispatchClock {   // (a dispatch over 2 ms: logged, with where its time went)
    std::chrono::steady_clock::time_point t0 = slow_dispatch_timing() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}, t_prog{}, t_pipe{}, t_desc{};
    uint64_t key = 0;
    bool made_pipeline = false;
    ~DispatchClock() {
        if (!slow_dispatch_timing()) return;
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        static int logged;
        if (ms < 2.0 || logged >= 60) return;
        logged++;
        auto at = [&](std::chrono::steady_clock::time_point t) {
            return t.time_since_epoch().count() ? std::chrono::duration<double, std::milli>(t - t0).count() : -1.0;
        };
        logf("vk: slow dispatch %.1f ms: program %016llx (picked at %.1f), pipeline%s at %.1f, descriptors at %.1f",
             ms, (unsigned long long)key, at(t_prog), made_pipeline ? " made" : "", at(t_pipe), at(t_desc));
    }
};

/// (longshot) OoT's neural upscaler (about 13 tensor-core compute passes a frame over storage-buffer feature maps,
/// 1920x1080 in, 2560x1440 out) does not translate: its matrix multiplies and a few other native opcodes have no
/// lowering. Its last pass reads the network's result, the input colour and a noise texture and writes the output
/// image; left out, the output stays black under the UI drawn over it. Here a rejected compute pass that writes a
/// storage image larger than the largest colour texture it samples (and does not also write) is replaced by a linear
/// blit of that texture into the image: the frame at its full size, without the network's detail. (An image the
/// pass also samples is one of its inputs, never the output.)
/// RX_VK_NO_UPSCALE_STUB=1: left out, as before. The first replacement of each program is logged.
/// (shaders/movie_upscale.comp) The upscale in a shader: it reads and writes the two images as the network's own passes do, where a blit came
/// out black on an RX 9070 XT. False: no way to, the blit is tried
bool movie_upscale(VkCommandBuffer cmd, uint32_t in_handle, uint32_t out_handle, const Texture* out) {
    static const bool off = env_on("RX_VK_MOVIE_BLIT");
    if (off || !dev.push_descriptor || !vkCmdPushDescriptorSetKHR) return false;
    Texture* a = nullptr;
    Texture* b = nullptr;
    uint32_t la = 0, lb = 0;
    const VkImageView in = texture_view_of(in_handle, VK_IMAGE_VIEW_TYPE_2D, ViewUse::Sample, VK_FORMAT_UNDEFINED, &a, &la);
    const VkImageView to = texture_view_of(out_handle, VK_IMAGE_VIEW_TYPE_2D, ViewUse::Storage, VK_FORMAT_R8G8B8A8_UNORM, &b, &lb);
    if (!in || !to || !b) return false;
    static VkPipeline pipe = VK_NULL_HANDLE;
    static VkPipelineLayout layout = VK_NULL_HANDLE;
    static VkSampler linear = VK_NULL_HANDLE;
    static const bool made = [] {
        VkDescriptorSetLayoutBinding bind[2] = {{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                                {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        li.bindingCount = 2, li.pBindings = bind;
        VkDescriptorSetLayout set{};
        vkCreateDescriptorSetLayout(dev.device, &li, nullptr, &set);
        const VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
        VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pi.setLayoutCount = 1, pi.pSetLayouts = &set, pi.pushConstantRangeCount = 1, pi.pPushConstantRanges = &pr;
        vkCreatePipelineLayout(dev.device, &pi, nullptr, &layout);
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        const auto spv = BUILTIN_SPV(MOVIE_UPSCALE_COMP_SPV);
        mi.codeSize = spv.size, mi.pCode = spv.code;
        VkShaderModule m{};
        IntelDriverGate gate;
        if (guarded_shader_module(&mi, &m) != VK_SUCCESS) m = VK_NULL_HANDLE;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, m, "main", nullptr};
        ci.layout = layout;
        if (!m || guarded_compute(VK_NULL_HANDLE, &ci, &pipe) != VK_SUCCESS) pipe = VK_NULL_HANDLE;
        vkDestroyShaderModule(dev.device, m, nullptr);
        VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        si.magFilter = si.minFilter = VK_FILTER_LINEAR;
        si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.maxLod = 0.25f;
        vkCreateSampler(dev.device, &si, nullptr, &linear);
        return pipe != VK_NULL_HANDLE;
    }();
    if (!made) return false;
    const VkDescriptorImageInfo in_info{linear, in, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo out_info{VK_NULL_HANDLE, to, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w[2]{{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
    w[0].dstBinding = 0, w[0].descriptorCount = 1, w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, w[0].pImageInfo = &in_info;
    w[1].dstBinding = 1, w[1].descriptorCount = 1, w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, w[1].pImageInfo = &out_info;
    const uint32_t size[2] = {std::max(1u, out->width >> lb), std::max(1u, out->height >> lb)};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 2, w);
    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, size);
    vkCmdDispatch(cmd, (size[0] + 7) / 8, (size[1] + 7) / 8, 1);
    descriptors_disturbed();
    return true;
}

// (longshot, issue 109) The movie upscaler's networks cost 12 ms a frame on an RTX 3050 and 83-93 ms on an RTX 4060 with a newer
// driver: the intro movie ran at 10 fps and the game never got past it. When a frame of few draws (a movie) takes over 40 ms
// of GPU time (vk_replay.cpp), they are left out from then on, as on AMD: the linear upscale below, the same picture a little
// softer. The gameplay networks are never left out. RX_VK_NETWORK_KEEP=all: never
std::atomic<bool> movie_networks_slow{false};
bool gameplay_network(uint64_t key) { return key == 0xfd029a317a9a4b94ull || key == 0x9dc98871eb7fc101ull; }

static movie_upscale_policy::Mode movie_upscale_mode() {
    // Read on first dispatch, after host/hos_main.c has loaded longshot_env.txt.
    static const auto mode = movie_upscale_policy::parse(getenv("RX_VK_MOVIE_UPSCALE"));
    return mode;
}

static bool movie_keep_all_networks() {
    static const bool keep = getenv("RX_VK_NETWORK_KEEP") && !strcmp(getenv("RX_VK_NETWORK_KEEP"), "all");
    return keep;
}

static bool typed_upscale(VkCommandBuffer cmd, VkImageView input_view, VkImageView output_view,
                          Texture* out, uint32_t level, uint64_t key, const char* keys, bool temporal);
static bool temporal_rejected_network(VkCommandBuffer cmd, uint64_t key, Texture* src, const nvn_tex* in, Texture* dst,
                                      const nvn_tex* out);

thread_local Texture* stub_picture = nullptr;   // (HUD1: upscale_stub's output, when it is the scene's format: framegen_hud_before)
bool upscale_stub(VkCommandBuffer cmd, const NvnState& s, uint64_t key) {
    stub_picture = nullptr;
    static const bool off = env_on("RX_VK_NO_UPSCALE_STUB");
    if (off) return false;
    nvn_tex out{}, in{};
    uint64_t out_area = 0, in_area = 0, in_h = 0, out_h = 0;
    uint64_t img_gpu[32]{}, tex_gpu[128]{};
    int nimg = 0, ntex = 0;
    uint32_t ntex_slots = 0, nimg_slots = 0;   // (the program's own slots: later ones hold other passes' bindings)
    cs_slot_counts(s, &ntex_slots, &nimg_slots);
    ntex_slots = std::min(ntex_slots, 128u), nimg_slots = std::min(nimg_slots, 32u);
    for (uint32_t i = 0; i < ntex_slots; i++) {   // (what the pass samples: an image it also samples is an input, not the output)
        nvn_tex t;
        nvn_view v;
        bool hv = false;
        if (s.tex[5][i] && texture_of((int)(s.tex[5][i] & 0xFFFFF), &t, &v, &hv)) tex_gpu[ntex++] = t.gpu;
    }
    for (uint32_t i = 0; i < nimg_slots; i++) {
        nvn_tex t;
        nvn_view v;
        bool hv = false;
        if (!s.img[5][i] || !texture_of((int)(s.img[5][i] & 0xFFFFF), &t, &v, &hv)) continue;
        img_gpu[nimg++] = t.gpu;
        if (std::find(tex_gpu, tex_gpu + ntex, t.gpu) != tex_gpu + ntex) continue;
        const uint64_t a = (uint64_t)t.d.width * t.d.height;
        if (t.d.depth <= 1 && a > out_area) out = t, out_area = a, out_h = s.img[5][i];
    }
    if (!out_area) return false;
    for (uint32_t i = 0; i < ntex_slots; i++) {
        nvn_tex t;
        nvn_view v;
        bool hv = false;
        if (!s.tex[5][i] || !texture_of((int)(s.tex[5][i] & 0xFFFFF), &t, &v, &hv)) continue;
        if (t.d.depth > 1 || t.d.target != out.d.target) continue;
        if (std::find(img_gpu, img_gpu + nimg, t.gpu) != img_gpu + nimg) continue;   // (the network's own buffers)
        const uint64_t a = (uint64_t)t.d.width * t.d.height;
        if (a > in_area) in = t, in_area = a, in_h = s.tex[5][i];
    }
    if (!in_area || out_area <= in_area) return false;
    Texture* src = texture_get(&in, true);
    Texture* dst = texture_get(&out, false);
    if (!src || !dst || !src->image || !dst->image || (src->aspect | dst->aspect) != VK_IMAGE_ASPECT_COLOR_BIT || src->bc ||
        dst->bc || src->samples != VK_SAMPLE_COUNT_1_BIT || dst->samples != VK_SAMPLE_COUNT_1_BIT)
        return false;
    // (HUD1: the gameplay upscale's picture, for frame generation's HUD-less frames once this returns: the scene's format
    // into the same, larger. framegen_hud_before takes only the picture's formats; the movies' RGBA8 is not one)
    if (src->format == dst->format) stub_picture = dst;
    // (longshot) an upscale network that did not translate here (the Render resolution's fixed shares have one each, and on a
    // GPU without cooperative matrices they are left out): the temporal upscaler is offered it first, as temporal_stand_in
    // offers the networks that did translate, and so is FSR 3.1, as fsr3_stand_in. It takes only the scene into the picture;
    // anything else goes on below
    if ((temporal_wanted() || temporal_off() || fsr3_inputs::wanted()) && temporal_rejected_network(cmd, key, src, &in, dst, &out))
        return true;
    VkFormatProperties fs{}, fd{};
    vkGetPhysicalDeviceFormatProperties(dev.physical, src->format, &fs);
    vkGetPhysicalDeviceFormatProperties(dev.physical, dst->format, &fd);
    if (!(fs.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) || !(fd.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) ||
        !(fs.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT))
        return false;
    end_pass(cmd);
    full_barrier(cmd);
    if (dst->format == VK_FORMAT_R8G8B8A8_UNORM && movie_upscale(cmd, in_h, out_h, dst)) {
        full_barrier(cmd);
        texture_written(dst);
        static std::atomic<bool> logged_movie_upscale{false};
        if (!logged_movie_upscale.exchange(true, std::memory_order_relaxed))
            logf("vk: movie upscaling uses the linear compute path");
        return true;
    }
    // Failed upscales can receive RGB9E5 bits in a shared R11 image, including the 75% gameplay TAAU.
    // Match the observed base-level 2D case only; other fallbacks keep their existing blit.
    const bool gameplay_taau = key == 0xfd029a317a9a4b94ull;
    if (gameplay_taau && scene_tonemap_on() &&
        (src->format == VK_FORMAT_R16G16B16A16_SFLOAT || dst->format == VK_FORMAT_R16G16B16A16_SFLOAT)) {
        if (src->format != VK_FORMAT_R16G16B16A16_SFLOAT || dst->format != VK_FORMAT_R16G16B16A16_SFLOAT ||
            in.d.format != NVN_FORMAT_RGB9E5F || out.d.format != NVN_FORMAT_R11G11B10F ||
            !(fd.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) ||
            src->type != VK_IMAGE_TYPE_2D || dst->type != VK_IMAGE_TYPE_2D || src->depth != 1 || dst->depth != 1 ||
            src->layers != 1 || dst->layers != 1 || src->levels != 1 || dst->levels != 1 || src->skip || dst->skip ||
            in.d.swizzle_r != NVN_TEXTURE_SWIZZLE_R || in.d.swizzle_g != NVN_TEXTURE_SWIZZLE_G ||
            in.d.swizzle_b != NVN_TEXTURE_SWIZZLE_B) return false;
        nvn_tex selected_in{}, selected_out{};
        nvn_view iv{}, ov{};
        bool ihv = false, ohv = false;
        if (texture_of((int)(in_h & 0xFFFFF), &selected_in, &iv, &ihv) &&
            texture_of((int)(out_h & 0xFFFFF), &selected_out, &ov, &ohv) && !ihv && !ohv &&
            selected_in.serial == in.serial && selected_out.serial == out.serial) {
            VkFormat input_format = VK_FORMAT_UNDEFINED, output_format = VK_FORMAT_UNDEFINED;
            const VkImageView input_view = texture_view(src, &in, nullptr, VK_IMAGE_VIEW_TYPE_2D, ViewUse::Sample,
                                                         &input_format, VK_FORMAT_R16G16B16A16_SFLOAT);
            const VkImageView output_view = texture_view(dst, &out, nullptr, VK_IMAGE_VIEW_TYPE_2D, ViewUse::Storage,
                                                          &output_format, VK_FORMAT_R16G16B16A16_SFLOAT);
            if (input_view && output_view && input_format == VK_FORMAT_R16G16B16A16_SFLOAT &&
                output_format == VK_FORMAT_R16G16B16A16_SFLOAT &&
                typed_upscale(cmd, input_view, output_view, dst, 0, key, "PsychoV35 TAAU fallback", true)) {
                full_barrier(cmd);
                texture_written(dst);
                return true;
            }
        }
        return false; // Do not blit perceptually encoded PsychoV35 input into a linear output.
    }
    if ((!gameplay_network(key) || gameplay_taau) && in.d.format == NVN_FORMAT_RGB9E5F && out.d.format == NVN_FORMAT_R11G11B10F &&
        src->format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 && dst->format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 &&
        (fd.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) &&
        src->type == VK_IMAGE_TYPE_2D && dst->type == VK_IMAGE_TYPE_2D && src->depth == 1 && dst->depth == 1 &&
        src->layers == 1 && dst->layers == 1 && src->levels == 1 && dst->levels == 1 && !src->skip && !dst->skip &&
        in.d.swizzle_r == NVN_TEXTURE_SWIZZLE_R && in.d.swizzle_g == NVN_TEXTURE_SWIZZLE_G &&
        in.d.swizzle_b == NVN_TEXTURE_SWIZZLE_B) {
        VkFormatProperties e5{};
        vkGetPhysicalDeviceFormatProperties(dev.physical, VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, &e5);
        const VkFormatFeatureFlags sampled = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
        nvn_tex selected_in{}, selected_out{};
        nvn_view iv{}, ov{};
        bool ihv = false, ohv = false;
        if ((e5.optimalTilingFeatures & sampled) == sampled &&
            texture_of((int)(in_h & 0xFFFFF), &selected_in, &iv, &ihv) &&
            texture_of((int)(out_h & 0xFFFFF), &selected_out, &ov, &ohv) && !ihv && !ohv &&
            selected_in.serial == in.serial && selected_out.serial == out.serial) {
            VkFormat input_format = VK_FORMAT_UNDEFINED, output_format = VK_FORMAT_UNDEFINED;
            const VkImageView input_view = texture_view(src, &in, nullptr, VK_IMAGE_VIEW_TYPE_2D, ViewUse::Sample, &input_format);
            const VkImageView output_view = texture_view(dst, &out, nullptr, VK_IMAGE_VIEW_TYPE_2D, ViewUse::Storage,
                                                         &output_format, VK_FORMAT_B10G11R11_UFLOAT_PACK32);
            if (input_view && output_view && input_format == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 &&
                output_format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 &&
                typed_upscale(cmd, input_view, output_view, dst, 0, key, "generic RGB9E5 fallback", false)) {
                full_barrier(cmd);
                texture_written(dst);
                if (gameplay_taau) {
                    static std::atomic<bool> logged_gameplay_upscale{false};
                    if (!logged_gameplay_upscale.exchange(true, std::memory_order_relaxed))
                        logf("vk: gameplay RGB9E5 upscale uses the typed fallback");
                }
                return true;
            }
        }
    }
    if (gameplay_taau && in.d.format == NVN_FORMAT_RGB9E5F && out.d.format == NVN_FORMAT_R11G11B10F &&
        src->format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 && dst->format == VK_FORMAT_B10G11R11_UFLOAT_PACK32) {
        static std::atomic<bool> warned_gameplay_upscale{false};
        if (!warned_gameplay_upscale.exchange(true, std::memory_order_relaxed))
            logf("vk: gameplay RGB9E5 upscale unavailable; the fallback blit may have incorrect colors");
    }
    VkImageBlit bl{};
    bl.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    bl.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    bl.srcOffsets[1] = {(int32_t)src->width, (int32_t)src->height, 1};
    bl.dstOffsets[1] = {(int32_t)dst->width, (int32_t)dst->height, 1};
    vkCmdBlitImage(cmd, src->image, VK_IMAGE_LAYOUT_GENERAL, dst->image, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, VK_FILTER_LINEAR);
    full_barrier(cmd);
    texture_written(dst);
    if (dump_on()) {   // (in a frame dump: what it read and what it made)
        dump_image(cmd, src, 0, 0, "upscale stub source");
        dump_image(cmd, dst, 0, 0, "upscale stub result");
    }
    static std::mutex mu;
    static std::unordered_set<uint64_t> seen;
    std::lock_guard lk(mu);
    if (seen.size() < 32 && seen.insert(key).second)
        logf("vk: program %016llx does not translate: its dispatch replaced by a linear upscale of %#llx %ux%u (vk %d) "
             "into %#llx %ux%u (vk %d)", (unsigned long long)key, (unsigned long long)in.gpu, in.d.width, in.d.height,
             (int)src->format, (unsigned long long)out.gpu, out.d.width, out.d.height, (int)dst->format);
    (void)in_h, (void)out_h;
    return true;
}

/// (longshot) OoT's gameplay TAAU network (fd029a317a9a4b94) stood in for: its input upscaled into its output
/// (shaders/taau_upscale.comp). The network's translation loses the blue channel, the yellow cast over every
/// scene; with this the picture is right, without the network's temporal anti-aliasing.
/// RX_VK_TAAU_KEYS=<program key prefixes,...> (default fd029a317a9a4b94; "-": none, the network runs)
bool taau_key(uint64_t key) {
    // (the real network where the card runs it as the console does; on the software multiplies it cost most of a frame on AMD's cards, and a
    // locked 60 with this in its place: Longshot issue 52)
    static const char* keys = getenv("RX_VK_TAAU_KEYS") ? getenv("RX_VK_TAAU_KEYS")
                              : Shader::Backend::SPIRV::mma_software || env_on("RX_VK_NO_F16")
                                    ? "fd029a317a9a4b94" : "-";   // (RX_VK_NO_F16: vk_shader.cpp leaves the network out)
    char hex[24];
    snprintf(hex, sizeof hex, "%016llx", (unsigned long long)key);
    bool match = false;
    for (const char* q = keys; *q && !match;) {
        const char* e = q;
        while (*e && *e != ',') e++;
        match = e > q && *q != '-' && !strncmp(hex, q, (size_t)(e - q));
        q = *e ? e + 1 : e;
    }
    return match;
}
static bool typed_upscale(VkCommandBuffer cmd, VkImageView input_view, VkImageView output_view,
                          Texture* out, uint32_t level, uint64_t key, const char* keys, bool temporal) {
    if (!dev.push_descriptor || !vkCmdPushDescriptorSetKHR || !input_view || !output_view || !out) return false;
    const bool rgba = out->format == VK_FORMAT_R16G16B16A16_SFLOAT;
    if (out->format != VK_FORMAT_B10G11R11_UFLOAT_PACK32 && !(rgba && temporal && scene_tonemap_on())) return false;
    struct Pipeline {
        VkPipeline pipe = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkSampler linear = VK_NULL_HANDLE;
        bool tried = false;
    };
    static Pipeline pipelines[2];
    Pipeline& pipeline = pipelines[rgba ? 1 : 0];
    auto& pipe = pipeline.pipe;
    auto& layout = pipeline.layout;
    auto& linear = pipeline.linear;
    auto& tried = pipeline.tried;
    if (!tried) {
        tried = true;
        VkDescriptorSetLayoutBinding b[3] = {{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                             {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                             {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        li.bindingCount = 3, li.pBindings = b;
        VkDescriptorSetLayout set{};
        vkCreateDescriptorSetLayout(dev.device, &li, nullptr, &set);
        const VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 12};
        VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pi.setLayoutCount = 1, pi.pSetLayouts = &set, pi.pushConstantRangeCount = 1, pi.pPushConstantRanges = &pr;
        vkCreatePipelineLayout(dev.device, &pi, nullptr, &layout);
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        const auto spv = rgba ? BUILTIN_SPV(TAAU_UPSCALE_RGBA_COMP_SPV) : BUILTIN_SPV(TAAU_UPSCALE_COMP_SPV);
        mi.codeSize = spv.size, mi.pCode = spv.code;
        VkShaderModule m{};
        IntelDriverGate gate;
        if (guarded_shader_module(&mi, &m) != VK_SUCCESS) m = VK_NULL_HANDLE;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, m, "main", nullptr};
        ci.layout = layout;
        if (!m || guarded_compute(VK_NULL_HANDLE, &ci, &pipe) != VK_SUCCESS) pipe = VK_NULL_HANDLE;
        vkDestroyShaderModule(dev.device, m, nullptr);
        VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        si.magFilter = si.minFilter = VK_FILTER_LINEAR;
        si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.maxLod = 0.25f;
        vkCreateSampler(dev.device, &si, nullptr, &linear);
        logf("vk: typed upscale helper %s, %s output%s", keys, rgba ? "RGBA16F" : "packed",
             pipe ? "" : ": its pipeline was not made");
    }
    if (!pipe) return false;
    uint32_t size[3] = {std::max(1u, out->width >> level), std::max(1u, out->height >> level), 0};
    // (the stand-in's last output, which bounds this one's pixels: shaders/taau_upscale.comp. Made again at a new size,
    // the first frame unbounded; RX_VK_TAAU_NO_CLAMP=1: never bounded)
    struct History {
        VkImage image = VK_NULL_HANDLE;
        VmaAllocation memory = nullptr;
        VkImageView view = VK_NULL_HANDLE;
        uint32_t width = 0, height = 0;
        VkFormat format = VK_FORMAT_UNDEFINED;
        uint64_t frame = 0;
    };
    static History histories[2];
    History& history = histories[temporal ? 0 : 1];
    auto& hist = history.image;
    auto& hist_mem = history.memory;
    auto& hist_view = history.view;
    auto& hist_w = history.width;
    auto& hist_h = history.height;
    auto& hist_frame = history.frame;
    // (off by default: bounding a pixel by the last frame's smeared everything that moves (the user: blurry, warping)
    // and only dimmed the flashes; RX_VK_TAAU_CLAMP=1 turns it on)
    static const bool no_clamp = !env_on("RX_VK_TAAU_CLAMP");
    // (the ones a new size replaced: given back 120 presents later, when no work in flight can use them. They were left, the
    // output's size changing with the dynamic resolution. RX_VK_TAAU_HIST_LEAK=1: as before)
    struct OldHist { VkImage image; VmaAllocation mem; VkImageView view; uint64_t frame; };
    static std::vector<OldHist> old_hist;
    static const bool leak = env_on("RX_VK_TAAU_HIST_LEAK");
    for (size_t i = 0; i < old_hist.size();) {
        if (texture_frame_no() - old_hist[i].frame < 120) { i++; continue; }
        if (old_hist[i].view) vkDestroyImageView(dev.device, old_hist[i].view, nullptr);
        destroy_image(old_hist[i].image, old_hist[i].mem);
        old_hist.erase(old_hist.begin() + (ptrdiff_t)i);
    }
    if (hist_w != size[0] || hist_h != size[1] || history.format != out->format) {
        // (the one before is kept for the while: work in flight may still use it)
        if (hist && !leak) old_hist.push_back({hist, hist_mem, hist_view, texture_frame_no()});
        hist = VK_NULL_HANDLE, hist_view = VK_NULL_HANDLE;
        VkImageCreateInfo ic{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ic.imageType = VK_IMAGE_TYPE_2D, ic.format = out->format;
        ic.extent = {size[0], size[1], 1}, ic.mipLevels = 1, ic.arrayLayers = 1, ic.samples = VK_SAMPLE_COUNT_1_BIT;
        ic.tiling = VK_IMAGE_TILING_OPTIMAL, ic.usage = VK_IMAGE_USAGE_STORAGE_BIT;
        if (!create_image(ic, hist, hist_mem)) { hist = VK_NULL_HANDLE; return false; }
        VkImageViewCreateInfo vc{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vc.image = hist, vc.viewType = VK_IMAGE_VIEW_TYPE_2D, vc.format = ic.format;
        vc.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCreateImageView(dev.device, &vc, nullptr, &hist_view);
        VkImageMemoryBarrier2 ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};   // (UNDEFINED -> GENERAL, once)
        ib.srcStageMask = VK_PIPELINE_STAGE_2_NONE, ib.srcAccessMask = VK_ACCESS_2_NONE;
        ib.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        ib.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.image = hist, ib.subresourceRange = vc.subresourceRange;
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.imageMemoryBarrierCount = 1, di.pImageMemoryBarriers = &ib;
        vkCmdPipelineBarrier2(cmd, &di);
        hist_w = size[0], hist_h = size[1], history.format = out->format, hist_frame = 0;
    }
    // (bounded when the history is last frame's or so: a pause of the TAAU, a menu, starts again unbounded)
    const uint64_t now_frame = texture_frame_no();
    size[2] = temporal && !no_clamp && hist_frame && now_frame - hist_frame <= 3 ? 1u : 0u;
    // (the gameplay stand-in's edges: FXAA in the shader. RX_VK_TAAU_FXAA=0: the plain linear upscale as before; 2: the
    // pixels it changed drawn red)
    static const int fxaa = getenv("RX_VK_TAAU_FXAA") ? atoi(getenv("RX_VK_TAAU_FXAA")) : 1;
    if (temporal && fxaa) size[2] |= fxaa == 2 ? 6u : 2u;
    hist_frame = now_frame;
    const VkDescriptorImageInfo in_info{linear, input_view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo out_info{VK_NULL_HANDLE, output_view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo hist_info{VK_NULL_HANDLE, hist_view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w[3]{{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET},
                              {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
    w[0].dstBinding = 0, w[0].descriptorCount = 1, w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w[0].pImageInfo = &in_info;
    w[1].dstBinding = 1, w[1].descriptorCount = 1, w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    w[1].pImageInfo = &out_info;
    w[2].dstBinding = 2, w[2].descriptorCount = 1, w[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    w[2].pImageInfo = &hist_info;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 3, w);
    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, size);
    vkCmdDispatch(cmd, (size[0] + 7) / 8, (size[1] + 7) / 8, 1);
    descriptors_disturbed();   // (the program's own pushes are gone from the bind point)
    if (temporal) probe_image(cmd, out, level, 0, key, 't');
    return true;
}
/// (longshot) AMD FSR 3.1 in place of the gameplay upscale network (vk_fsr3.cpp), and its frame interpolation's inputs from it
/// (vk_fsr3_inputs.cpp): the same dispatches as temporal_stand_in below, found the same way. true: FSR 3.1 wrote the output
bool fsr3_stand_in(VkCommandBuffer cmd, const NvnState& s, const Program& p) {
    if (p.stages.empty() || !fsr3_inputs::wanted()) return false;
    const Stage& st = p.stages[0];
    if (!gameplay_network(p.key) && !(st.info.uses_cooperative_matrix && st.info.texture_descriptors.size() == 1 &&
                                      st.info.image_descriptors.size() == 1))
        return false;
    if (st.info.texture_descriptors.empty() || st.info.image_descriptors.empty()) return false;
    size_t ntex = 0;   // (build_descriptors' image infos: the textures', then the images')
    for (const auto& d : st.info.texture_descriptors) ntex += d.count;
    if (dw().imgs.size() <= ntex || !dw().imgs[0].imageView || !dw().imgs[ntex].imageView) return false;
    Texture* in = nullptr;
    const uint32_t in_handle = handle_of(s, st, st.info.texture_descriptors[0], 0);
    if (in_handle) texture_view_of(in_handle, VK_IMAGE_VIEW_TYPE_2D, ViewUse::Sample, VK_FORMAT_UNDEFINED, &in);
    const auto& od = st.info.image_descriptors[0];
    Texture* out = nullptr;
    uint32_t level = 0;
    const uint32_t out_handle = handle_of(s, st, od, 0);
    if (out_handle) texture_view_of(out_handle, VK_IMAGE_VIEW_TYPE_2D, ViewUse::Storage, image_format(od.format), &out, &level);
    VkImageView input_view = dw().imgs[0].imageView, output_view = dw().imgs[ntex].imageView;
    if (in && out && fsr3_inputs::colour_pair(in->format, out->format) && out->format == VK_FORMAT_R16G16B16A16_SFLOAT) {
        input_view = texture_view_of(in_handle, VK_IMAGE_VIEW_TYPE_2D, ViewUse::Sample, VK_FORMAT_R16G16B16A16_SFLOAT);
        output_view = texture_view_of(out_handle, VK_IMAGE_VIEW_TYPE_2D, ViewUse::Storage, VK_FORMAT_R16G16B16A16_SFLOAT);
    }
    return fsr3_upscale(cmd, p.key, gameplay_network(p.key), in, input_view, out, output_view, level);
}
/// (longshot) A temporal upscaler (NVIDIA DLSS, AMD FSR 4: vk_temporal.cpp) in place of the gameplay upscale network, when
/// one is on and its inputs are as expected: the network's input as it samples it, its output's storage view
bool temporal_stand_in(VkCommandBuffer cmd, const NvnState& s, const Program& p) {
    // (the 4/3 network and the full-size pass by their keys; the game's other gameplay upscales, one network for each fixed
    // share of the Render resolution row (67%: 6676619641320ba7, 58% f10782f9e58b6a7c, 50% 72ba090c70fe2614, 33%
    // 0775215f8da720e6 at 2048x1152), by their shape: a network sampling one texture into one image. temporal_upscale takes those
    // only when the texture is this frame's scene, in the gameplay networks' input format, and the image the picture)
    if ((!temporal_wanted() && !temporal_off()) || p.stages.empty()) return false;   // (Off: the network's stretch)
    const Stage& st = p.stages[0];
    if (!gameplay_network(p.key) && !(st.info.uses_cooperative_matrix && st.info.texture_descriptors.size() == 1 &&
                                      st.info.image_descriptors.size() == 1))
        return false;
    if (st.info.texture_descriptors.empty() || st.info.image_descriptors.empty()) return false;
    size_t ntex = 0;   // (build_descriptors' image infos: the textures', then the images')
    for (const auto& d : st.info.texture_descriptors) ntex += d.count;
    if (dw().imgs.size() <= ntex || !dw().imgs[0].imageView || !dw().imgs[ntex].imageView) return false;
    Texture* in = nullptr;
    const uint32_t in_handle = handle_of(s, st, st.info.texture_descriptors[0], 0);
    if (in_handle) texture_view_of(in_handle, VK_IMAGE_VIEW_TYPE_2D, ViewUse::Sample, VK_FORMAT_UNDEFINED, &in);
    const auto& od = st.info.image_descriptors[0];
    Texture* out = nullptr;
    uint32_t level = 0;
    const uint32_t out_handle = handle_of(s, st, od, 0);
    if (out_handle) texture_view_of(out_handle, VK_IMAGE_VIEW_TYPE_2D, ViewUse::Storage, image_format(od.format), &out, &level);
    VkImageView in_view = dw().imgs[0].imageView, out_view = dw().imgs[ntex].imageView;
    if (in && out && temporal_colour_pair(in->format, out->format) && out->format == VK_FORMAT_R16G16B16A16_SFLOAT) {
        in_view = texture_view_of(in_handle, VK_IMAGE_VIEW_TYPE_2D, ViewUse::Sample, VK_FORMAT_R16G16B16A16_SFLOAT);
        out_view = texture_view_of(out_handle, VK_IMAGE_VIEW_TYPE_2D, ViewUse::Storage, VK_FORMAT_R16G16B16A16_SFLOAT);
    }
    const bool done = temporal_upscale(cmd, p.key, gameplay_network(p.key), in, in_view, out, out_view, level);
    // (its actor motion may have drawn with a pipeline, viewport and descriptors of its own: the next draw sets all of its again)
    bound().reset();
    return done;
}
/// (HUD1, upstream's #1464) The picture a gameplay upscale writes (its output, found as temporal_stand_in finds it), for frame
/// generation's HUD-less frames (vk_framegen.h framegen_hud_before: copied once the upscale wrote it, whichever drew it).
/// Null unless frame generation asks for it (RX_VK_FG_HUD with frame generation on), or for any other dispatch
static Texture* upscale_picture(const NvnState& s, const Program& p, uint32_t* level) {
    static const bool want = getenv("RX_VK_FG_HUD") && atoi(getenv("RX_VK_FG_HUD")) != 0;
    if (!want || p.stages.empty() || !framegen_on()) return nullptr;
    const Stage& st = p.stages[0];
    const bool known = gameplay_network(p.key);
    if (!known && !(st.info.uses_cooperative_matrix && st.info.texture_descriptors.size() == 1 &&
                    st.info.image_descriptors.size() == 1))
        return nullptr;
    if (st.info.texture_descriptors.empty() || st.info.image_descriptors.empty()) return nullptr;
    Texture* in = nullptr;
    const uint32_t in_handle = handle_of(s, st, st.info.texture_descriptors[0], 0);
    if (in_handle) texture_view_of(in_handle, VK_IMAGE_VIEW_TYPE_2D, ViewUse::Sample, VK_FORMAT_UNDEFINED, &in);
    const auto& od = st.info.image_descriptors[0];
    Texture* out = nullptr;
    const uint32_t out_handle = handle_of(s, st, od, 0);
    if (out_handle) texture_view_of(out_handle, VK_IMAGE_VIEW_TYPE_2D, ViewUse::Storage, image_format(od.format), &out, level);
    if (!in || !out || !temporal_colour_pair(in->format, out->format)) return nullptr;
    // (at 100% render resolution the known gameplay pass writes the picture at the scene's own size)
    const uint32_t width = out->width >> *level;
    if (width <= in->width && !(known && width == in->width && (out->height >> *level) == in->height)) return nullptr;
    return out;
}
/// (longshot) The same for an upscale network that did not translate on this GPU (upscale_stub found its input, the largest
/// texture it samples, and its output, the largest image it writes): the Render resolution row's fixed shares (67%
/// 6676619641320ba7, 58%, 50% 72ba090c70fe2614, 33%) are cooperative-matrix networks, left out on a GPU that is not NVIDIA's or multiplies in
/// software (vk_shader.cpp, RX_VK_NETWORK_KEEP), so
/// without this DLSS and FSR would only ever see the game's 3/4. True: FSR 3.1 or the temporal upscaler wrote the output
static bool temporal_rejected_network(VkCommandBuffer cmd, uint64_t key, Texture* src, const nvn_tex* in, Texture* dst,
                                      const nvn_tex* out) {
    end_pass(cmd);
    VkFormat in_format = VK_FORMAT_UNDEFINED, out_format = VK_FORMAT_UNDEFINED;
    const VkImageView in_view = texture_view(src, in, nullptr, VK_IMAGE_VIEW_TYPE_2D, ViewUse::Sample, &in_format);
    const bool rgba_pair = (temporal_colour_pair(src->format, dst->format) || fsr3_inputs::colour_pair(src->format, dst->format)) &&
                           dst->format == VK_FORMAT_R16G16B16A16_SFLOAT;
    const VkImageView out_view = texture_view(dst, out, nullptr, VK_IMAGE_VIEW_TYPE_2D, ViewUse::Storage, &out_format,
                                              rgba_pair ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_B10G11R11_UFLOAT_PACK32);
    // (the gameplay networks' own formats: their input is the square root of the scene colour, which the fixed shares' networks
    // sample as RGB9E5 from the B10G11R11 image it is kept in (shaders/taau_upscale.comp), the 3/4 one as B10G11R11. Decoded,
    // both are what the temporal upscaler's prep pass takes. The movies' (RGBA8) are not the scene)
    const bool packed_pair = out_format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 &&
                             (in_format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 || in_format == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32);
    if (!in_view || !out_view || (!packed_pair && !temporal_colour_pair(in_format, out_format) &&
                                !fsr3_inputs::colour_pair(in_format, out_format)))
        return false;
    // (FSR 3.1 first, as fsr3_stand_in comes before temporal_stand_in: its upscale, or its frame interpolation's inputs while
    // another upscaler draws. Without it, on a card that leaves these networks out, FSR 3.1's own Render resolution steps
    // were a plain stretch: issue #1829)
    const bool fsr3 = fsr3_upscale(cmd, key, false, src, in_view, dst, out_view, 0);
    const bool done = fsr3 || ((temporal_wanted() || temporal_off()) && temporal_upscale(cmd, key, false, src, in_view, dst, out_view, 0));
    bound().reset();
    if (!done) return false;
    full_barrier(cmd);
    texture_written(dst);
    static std::mutex mu;
    static std::unordered_set<uint64_t> seen;
    std::lock_guard lk(mu);
    if (seen.size() < 32 && seen.insert(key).second)
        logf("vk: network %016llx does not translate here: %s draws its upscale (%ux%u -> %ux%u)", (unsigned long long)key,
             fsr3 ? "FSR 3.1"
                  : temporal_mode() == upscaler_rows::FSR3 ? "FSR 3.1 (on the temporal chain)" : "the temporal upscaler",
             src->width, src->height, dst->width, dst->height);
    return true;
}
bool taau_stand_in(VkCommandBuffer cmd, const NvnState& s, const Program& p) {
    if (!taau_key(p.key) || !dev.push_descriptor || !vkCmdPushDescriptorSetKHR || p.stages.empty()) return false;
    const Stage& st = p.stages[0];
    if (st.info.texture_descriptors.empty() || st.info.image_descriptors.empty()) return false;
    size_t ntex = 0;   // (build_descriptors' image infos: the textures', then the images')
    for (const auto& d : st.info.texture_descriptors) ntex += d.count;
    if (dw().imgs.size() <= ntex || !dw().imgs[0].imageView || !dw().imgs[ntex].imageView) return false;
    const auto& od = st.info.image_descriptors[0];
    Texture* out = nullptr;
    uint32_t level = 0;
    const uint32_t handle = handle_of(s, st, od, 0);
    if (!handle) return false;
    texture_view_of(handle, VK_IMAGE_VIEW_TYPE_2D, ViewUse::Storage, image_format(od.format), &out, &level);
    if (!out) return false;
    VkImageView input_view = dw().imgs[0].imageView, output_view = dw().imgs[ntex].imageView;
    if (out->format == VK_FORMAT_R16G16B16A16_SFLOAT && scene_tonemap_on()) {
        const uint32_t input_handle = handle_of(s, st, st.info.texture_descriptors[0], 0);
        Texture* input = nullptr;
        if (!input_handle) return false;
        texture_view_of(input_handle, VK_IMAGE_VIEW_TYPE_2D, ViewUse::Sample, VK_FORMAT_UNDEFINED, &input);
        if (!input || input->format != VK_FORMAT_R16G16B16A16_SFLOAT) return false;
        input_view = texture_view_of(input_handle, VK_IMAGE_VIEW_TYPE_2D, ViewUse::Sample, VK_FORMAT_R16G16B16A16_SFLOAT);
        output_view = texture_view_of(handle, VK_IMAGE_VIEW_TYPE_2D, ViewUse::Storage, VK_FORMAT_R16G16B16A16_SFLOAT);
        if (!input_view || !output_view) return false;
    } else if (out->format != VK_FORMAT_B10G11R11_UFLOAT_PACK32) {
        return false;
    }
    const char* keys = getenv("RX_VK_TAAU_KEYS") ? getenv("RX_VK_TAAU_KEYS") : "fd029a317a9a4b94";
    return typed_upscale(cmd, input_view, output_view, out, level, p.key, keys, true);
}

bool precompile_wanted() {
#if defined(LONGSHOT_RELEASE)
    bool on = true;
#else
    bool on = false;
#endif
    if (const char* e = getenv("RX_VK_PRECOMPILE")) on = atoi(e) != 0;
    return on;
}
namespace {
std::atomic<bool> prepare_halt{false};
std::atomic<bool> prepare_saving_now{false};   // (precompile_warm: the pipeline cache written out, prepare_saving)
}
void prepare_stop() { prepare_halt.store(true); }
bool prepare_stopped() { return prepare_halt.load(std::memory_order_relaxed); }
bool prepare_saving() { return prepare_saving_now.load(std::memory_order_relaxed); }
std::string prepared_path() { return cache_path("longshot_prepared.bin"); }
// (longshot) What the last prepare here was made for, in longshot_prepared.bin: the translator (program_cache_stamp), and since the
// seed grows apart from it (4221050d: networks, the movie upscaler, the particle sets, 19 compute programs more) the seed it went
// through (longshot_shaders.bin), by a hash of its contents. By the translator alone, a folder prepared before such an update never
// prepared the new programs: each was translated in play when first met, 200-400 ms apiece. The seed is 500 MB and more: its hash is
// taken again only when its size or write time is not the recorded one, and a hash that is still the same records the new time.
// A write time says nothing of a write that came within its resolution of the one recorded (whole seconds from libstdc++'s
// std::filesystem on Windows, 2 s on FAT, a timer tick at best): as git does for its index, the shortcut is only taken for a seed
// written well before the record was (2 s); one written closer to it is hashed
// And "prepared" is two things, so the record has a sixth word. The stamp: every seed program is in the program cache, good for
// this translator. warmed: the driver's part of them was made, good for this driver and for what that part is (warmed_stamp).
// With the stamp alone the driver's part was made only together with translation, so never for a program kept already: a player
// who prepared without stage libraries and then got them had "0 new, 0 stage libraries", and after a driver update, which
// empties the driver's cache, nothing made them again; each was then compiled in the draw that first needed it. A record of
// before the sixth word reads as warmed for nothing
namespace {
struct PreparedFor {
    uint64_t stamp = 0, seed_hash = 0, seed_size = 0;
    int64_t seed_time = 0, recorded_at = 0;   // (Windows: 100 ns FILETIME ticks; elsewhere: filesystem-clock nanoseconds)
    bool timed = false;   // (recorded_at read: records of four words had none)
    uint64_t warmed = 0;   // (what the driver's part was made for: warmed_stamp. 0: not made, or a record of five words)
};
#ifdef _WIN32
constexpr int64_t kSeedTimeSlack = 20'000'000;   // (two seconds in FILETIME ticks)
#else
constexpr int64_t kSeedTimeSlack = 2'000'000'000;
#endif
enum class PrepareWhy { None, First, Translator, Seed };
/// The seed's size and write time (false: there is none). Windows keeps native 100 ns FILETIME ticks: converting that
/// epoch to nanoseconds overflows int64_t. Other platforms keep filesystem-clock nanoseconds
bool seed_file_id(const std::string& path, uint64_t* size, int64_t* time) {
#ifdef _WIN32
    WIN32_FILE_ATTRIBUTE_DATA a;
    if (!GetFileAttributesExA(path.c_str(), GetFileExInfoStandard, &a) || (a.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) return false;
    *size = (uint64_t)a.nFileSizeHigh << 32 | a.nFileSizeLow;
    *time = (int64_t)((uint64_t)a.ftLastWriteTime.dwHighDateTime << 32 | a.ftLastWriteTime.dwLowDateTime);
#else
    std::error_code ec;
    const auto fsize = std::filesystem::file_size(path, ec);
    if (ec) return false;
    const auto ftime = std::filesystem::last_write_time(path, ec);
    if (ec) return false;
    *size = (uint64_t)fsize;
    *time = (int64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(ftime.time_since_epoch()).count();
#endif
    return true;
}
/// Now, on the clock seed_file_id's times are of
int64_t file_clock_now() {
#ifdef _WIN32
    FILETIME t;
    GetSystemTimeAsFileTime(&t);
    return (int64_t)((uint64_t)t.dwHighDateTime << 32 | t.dwLowDateTime);
#else
    return (int64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::filesystem::file_time_type::clock::now().time_since_epoch()).count();
#endif
}
/// The seed's contents, hashed four words at a time: ~0.1 s for its 540 MB read from memory, 0.3-0.6 s from the disk (a byte at a
/// time, as hash_bytes, 0.45 s from memory). Only after the file was written again
bool seed_file_hash(const std::string& path, uint64_t* out) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    constexpr uint64_t p1 = 0x9E3779B185EBCA87ull, p2 = 0xC2B2AE3D27D4EB4Full;
    const auto mix = [](uint64_t h, uint64_t w) {
        h += w * p2;
        return ((h << 31) | (h >> 33)) * p1;
    };
    uint64_t lane[4] = {p1 + p2, p2, 0, 0 - p1}, total = 0, tail = 0xCBF29CE484222325ull;
    std::vector<uint8_t> buf(1 << 20);   // (a multiple of 32: only the last read leaves bytes over)
    for (size_t n; (n = fread(buf.data(), 1, buf.size(), f)) > 0;) {
        total += n;
        size_t at = 0;
        for (; at + 32 <= n; at += 32) {
            uint64_t w[4];
            std::memcpy(w, buf.data() + at, 32);
            for (int k = 0; k < 4; k++) lane[k] = mix(lane[k], w[k]);
        }
        for (; at < n; at++) tail = (tail ^ buf[at]) * 1099511628211ull;
    }
    const bool ok = !ferror(f);
    fclose(f);
    uint64_t h = total * p1 ^ tail;
    for (const uint64_t l : lane) h = mix(h ^ mix(0, l), p1);
    *out = h;
    return ok;
}
/// The record: 0 none, 1 the translator alone (written before the seed was), 2 both. A record without the time it was written
/// at (four words) never takes the shortcut: its seed is hashed, and the record written again with it
int prepared_read(const std::string& path, PreparedFor* had) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return 0;
    uint64_t r[6]{};
    const size_t n = fread(r, 8, 6, f);
    fclose(f);
    had->stamp = r[0], had->seed_hash = r[1], had->seed_size = r[2], had->seed_time = (int64_t)r[3];
    had->recorded_at = (int64_t)r[4], had->timed = n >= 5;
    had->warmed = n >= 6 ? r[5] : 0;
    return n >= 4 ? 2 : n >= 1 ? 1 : 0;
}
void prepared_write(const std::string& path, const PreparedFor& now) {
    const uint64_t r[6] = {now.stamp, now.seed_hash, now.seed_size, (uint64_t)now.seed_time, (uint64_t)file_clock_now(), now.warmed};
    if (FILE* f = fopen(path.c_str(), "wb")) fwrite(r, 8, 6, f), fclose(f);
}
/// Whether to prepare (and why), and what for: *now, written once the prepare is done. No seed: the translator alone, as before.
/// *hash_ms: how long the seed's hash took (0: not taken). now->warmed is the record's, for this translator: the caller's to renew
PrepareWhy prepare_check(const std::string& path, const std::string& seed, uint64_t stamp, PreparedFor* now, double* hash_ms) {
    *hash_ms = 0;
    PreparedFor had;
    const int read = prepared_read(path, &had);
    now->stamp = stamp;
    now->warmed = had.stamp == stamp ? had.warmed : 0;   // (kept where the record is only written again for the seed's new time)
    const bool have_seed = seed_file_id(seed, &now->seed_size, &now->seed_time);
    bool same_seed = !have_seed;
    if (have_seed && read == 2 && had.seed_size == now->seed_size && had.seed_time == now->seed_time &&
        had.timed && had.seed_time < had.recorded_at - kSeedTimeSlack) {
        now->seed_hash = had.seed_hash, same_seed = true;   // (not read again)
    } else if (have_seed) {
        const auto t0 = std::chrono::steady_clock::now();
        const bool hashed = seed_file_hash(seed, &now->seed_hash);
        *hash_ms = std::max(1e-3, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        same_seed = hashed && read == 2 && had.seed_hash == now->seed_hash &&
                    had.seed_size == now->seed_size;
        // (rewritten as it was, by a build: the new time kept, so the next start does not hash it again; a seed written just
        // before the record is hashed again until a record is written 2 s after it)
        if (same_seed && had.stamp == stamp) prepared_write(path, *now);
    }
    if (!read) return PrepareWhy::First;
    if (had.stamp != stamp) return PrepareWhy::Translator;
    return same_seed ? PrepareWhy::None : PrepareWhy::Seed;
}
} // namespace
/// What the driver's part is good for: these programs, this driver on this GPU (its version too: the cache's UUID is the driver's
/// to choose), with the stage libraries or without, and what warm_libraries builds of them (kWarmRecipe, to be counted up when that
/// changes: vk_draw.cpp is not in the translator's stamp)
constexpr uint32_t kWarmRecipe = 2;   // (2: the libraries are in our pipeline cache)
uint64_t warmed_stamp(bool libraries) {
    uint64_t h = program_cache_stamp();
    const auto add = [&h](const void* d, size_t n) {
        for (size_t i = 0; i < n; i++) h = (h ^ ((const uint8_t*)d)[i]) * 1099511628211ull;
    };
    add(dev.props.pipelineCacheUUID, VK_UUID_SIZE);
    const uint32_t v[] = {dev.props.vendorID, dev.props.deviceID, dev.props.driverVersion,
                          libraries ? (gpl_libs_cached() ? 1u : 3u) : 0u, kWarmRecipe};
    add(v, sizeof v);
    return h;
}
/// (longshot) An update: every shader was prepared once here, for another translator. Each release changes the translator, and every
/// update then held the game's start for the whole seed again (116k variants, minutes on most PCs: "shaders need to be prepared every
/// update"). With RX_VK_PREPARE_BACKGROUND=1 only what the notes name is built before the game (precompile_run), the rest in play
/// behind it (prepare_background)
bool prepare_is_update() {
    // (opt-in, RX_VK_PREPARE_BACKGROUND=1: when the translator changed, the program cache is gone too, and the first area then
    // translated thousands of programs in play: 1 fps and black frames for minutes, which looked broken. Before the game is the default)
    if (env_on("RX_VK_PREPARE_AGAIN") || !env_on("RX_VK_PREPARE_BACKGROUND")) return false;
    FILE* f = fopen(prepared_path().c_str(), "rb");
    if (!f) return false;
    uint64_t have = 0;
    const bool read = fread(&have, 8, 1, f) == 1;   // (the record's first word, the translator's stamp: see PreparedFor)
    fclose(f);
    return read && have != program_cache_stamp();
}
/// (longshot) The driver's part of the graphics and mesh programs: the two shader libraries of every kept program variant, whoever
/// made it (the seed, a state list, play), each built once and let go, for the driver's own cache (see prepare_run). It walks the
/// program cache, not the seed, so it needs no translation: the same pass serves a first prepare, stage libraries switched on
/// later and a new driver. The programs the notes name go first (what play is known to use: a pass that is closed, or a driver
/// cache that fills, has those), the rest in the file's order. False: stopped (the window was closed)
/// The pipeline cache written now, and whether the file then holds what the cache did (a warm pass's libraries have to be on disk
/// before the stamp says they are: a start that ended before the save would otherwise find them cold for good)
bool pcache_saved_now() {
    size_t before = 0;
    // (RX_VK_PCACHE_LOAD=0: the save does nothing, and the file left from before, read against the cache that started empty,
    // would pass for it: the record is not written as done)
    if (!pcache || pcache_no_save) return false;
    {
        PcacheFetch fetch(-1);
        if (vkGetPipelineCacheData(dev.device, pcache, &before, nullptr) != VK_SUCCESS) return false;
    }
    pipeline_cache_save(true);
    std::error_code ec;
    const auto size = std::filesystem::file_size(pcache_path, ec);
    return !ec && size >= before;
}
bool warm_libraries(void (*progress)(size_t done, size_t total)) {
    const auto t0 = std::chrono::steady_clock::now();
    pcache_init();   // (before the workers: the libraries are built into it, and the start that only warms has not made it yet)
    // (a state list's programs are in memory by now, state_list_prepare read them in for the precompile: those as they are)
    std::vector<Program*> loaded;
    std::vector<uint64_t> keys = program_cache_keys(&loaded);
    size_t named = loaded.size();
    {
        std::unordered_set<uint64_t> by_notes;
        for (const auto& n : pipe_notes_read()) by_notes.insert(n->prog);
        named += std::stable_partition(keys.begin(), keys.end(), [&](uint64_t k) { return by_notes.count(k) != 0; }) - keys.begin();
    }
    // (a variant a state list made is in memory and has a record too, seed_variant_of: once)
    std::unordered_set<uint64_t> in_memory;
    for (const Program* p : loaded) in_memory.insert(mix(p->key, p->variant));
    auto blank = std::make_unique<NvnState>();
    blank->nvattr = 16;
    const size_t total = loaded.size() + keys.size();
    std::atomic<size_t> next{0}, done{0}, libs{0}, variants{0};
    const auto warm = [&](Program& p) {
        // (a fallback program's pipelines are never linked from libraries: graphics_pipeline)
        if (p.failed || p.compute || p.fallback || p.stages.empty()) return;
        ensure_layout(p);
        Targets at{};
        for (int part = 1; part <= 2; part++)
            if (const VkPipeline lib = build_graphics(p, *blank, at, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, part)) {
                vkDestroyPipeline(dev.device, lib, nullptr);
                libs++;
            }
        variants++;
    };
    const auto worker = [&] {
        ub_thread_off();   // (a background thread: see ub_thread_off)
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);   // (as prepare_run's, and half the CPUs)
        for (;;) {
            if (prepare_stopped()) return;
            const size_t i = next++;
            if (i >= total) return;
            if (i < loaded.size()) warm(*loaded[i]);
            else
                program_cache_borrow(keys[i - loaded.size()], [&](Program& p) {
                    const BorrowTplGuard tpl_guard{p};
                    if (!in_memory.count(mix(p.key, p.variant))) warm(p);
                });
            done++;
        }
    };
    std::vector<std::thread> threads;
    for (unsigned i = 0; i < std::clamp(half_cpus(), 1u, 32u); i++) threads.emplace_back(worker);
    while (done.load() < total && !prepare_stopped()) {
        if (progress) progress(done.load(), total);
        Sleep(100);
        if (next.load() >= total + threads.size()) break;
    }
    for (std::thread& t : threads) t.join();
    if (prepare_stopped()) {   // (what was built is in the driver's cache: the next start goes through those quickly)
        logf("vk: the stage libraries stopped at %zu of %zu programs (the window was closed): the next start makes them again",
             done.load(), total);
        return false;
    }
    logf("vk: warmed %zu stage libraries of %zu kept shader program variants (%zu programs, the %zu the notes name first) in %.1f s",
         libs.load(), variants.load(), total, named, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    if (gpl_libs_cached()) {
        const auto t1 = std::chrono::steady_clock::now();
        const bool saved = pcache_saved_now();
        std::error_code ec;
        const auto size = std::filesystem::file_size(pcache_path, ec);
        logf("vk: the pipeline cache with the stage libraries: %s, %llu MB, in %.1f s", saved ? "saved" : "not saved: warmed again at the next start",
             (unsigned long long)(ec ? 0 : size >> 20), std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count());
        if (!saved) return false;
    }
    return true;
}
/// Every shader of the game, before its first start (vk_shader.cpp, the seed): translated once for this translator, and the
/// driver's part made once for this driver (see PreparedFor). True: prepared now, either of them.
/// background: in play, behind the game: a few workers at idle priority, translation only (the driver's part is left to first use:
/// its compiler crashing in here would take the game with it)
/// refresh_states: Builder preparation also imports state lists when the seed is already prepared
void program_cache_flush();   // (vk_progcache.cpp: what a preparation holds, out to the file; PW1b)
bool prepare_run(void (*progress)(size_t done, size_t total), bool background, bool refresh_states) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::string path = prepared_path();
    PreparedFor prepared_for;
    double hash_ms = 0;
    const PrepareWhy why = prepare_check(path, seed_path(), program_cache_stamp(), &prepared_for, &hash_ms);
    // (longshot) the pipeline cache's files dropped at this start (pcache_drop_stale: another translator's, or a folder from
    // before the stamp file) took the stage libraries the warm pass had kept in them: made again, whatever the record says,
    // once a run, by the start's own preparation (the background one in play leaves the driver's part to first use)
    static std::atomic<bool> rewarm_once{true};
    if (!background && pcache_drop_stale() && rewarm_once.exchange(false)) prepared_for.warmed = 0;   // (read as not made)
    const bool libraries = gpl_wanted() && !env_on("RX_VK_NO_WARM");
    const uint64_t warmed = warmed_stamp(libraries);
    const std::string warming = path + ".warming";
    if (hash_ms > 0)
        logf("vk: the shader list was hashed (%.0f MB in %.0f ms): written since the last check, or too close to it to go by its time",
             prepared_for.seed_size / 1048576.0, hash_ms);
    if (why == PrepareWhy::None && !env_on("RX_VK_PREPARE_AGAIN")) {
        // A Builder run can add pipeline states without changing the shader seed.
        if (env_on("RX_VK_SEED_CHECK")) {
            if (seed_open() && refresh_states) state_list_prepare(progress);
        } else if (refresh_states) {
            state_list_prepare(progress, true);
        }
        if (prepared_for.warmed == warmed || background) return false;
        // (translated, and the driver's part is another driver's, or of before the libraries were wanted: that part alone, no
        // shader translated. Without libraries it is predict_run's pipelines, which follow a prepare that prepared)
        logf("vk: the shaders are prepared, but their driver's part was made for another driver or other settings: made again%s",
             libraries ? "" : " (no stage libraries: the predicted pipelines alone)");
        if (libraries) {
            if (FILE* f = fopen(warming.c_str(), "rb")) {
                fclose(f);
                logf("vk: the last start did not finish the driver's part of the shaders: left out");
            } else {
                crash_markers::begin(warming, 1, crash_markers::none);
                if (!warm_libraries(progress)) {
                    crash_markers::end(warming);
                    return false;
                }
            }
            crash_markers::end(warming);
        }
        prepared_for.warmed = warmed;
        prepared_write(path, prepared_for);
        return true;
    }
    // (the translator is the same: what the program cache keeps stays, and seed_translate and seed_compute leave it out. The
    // programs the seed has gained are what is made)
    if (why == PrepareWhy::Seed)
        logf("vk: the game's shader list (longshot_shaders.bin) is not the one the shaders were prepared from: preparing again "
             "(only the programs not kept yet)");
    const size_t programs = seed_open();
    if (!programs) return false;
    const size_t total = programs * 3;   // (each program for float, one and two integer bone inputs)
    // The driver's part: each program's stage libraries, built once and let go, for the driver's own disk cache. What stays with us is
    // nothing: a kept library costs memory, and our pipeline cache would be read in whole at every start. A driver whose compiler
    // crashes on one of them (it happens: TotK Recomp's issue 30) would crash here at every start: the file says this step began and
    // did not end, and the next start goes without it. Those libraries are then built when a draw first needs them
    bool warm = libraries && !background;
    bool warm_cs = !env_on("RX_VK_NO_WARM") && !background;
    if (background) {
    } else if (FILE* f = fopen(warming.c_str(), "rb")) {
        fclose(f);
        warm = warm_cs = false;
        logf("vk: the last start did not finish the driver's part of the shaders: left out");
    } else if (warm || warm_cs) {   // (a start closed in them leaves no file: crash_markers::close)
        crash_markers::begin(warming, 1, crash_markers::none);
    }
    pcache_init();   // (once, here: the workers below build compute pipelines into it)
    std::atomic<size_t> next{0}, done{0}, made{0}, libs{0}, variants{0}, asking{0}, capped{0};
    // (longshot) The compute programs first: each is its texture variants, up to 64 translations and as many driver compiles, seconds
    // to tens of seconds on one worker, where a graphics program is a few milliseconds. In the seed's order they were spread over its
    // second half, the last of them the seed's very last program: the other workers ran out of work and waited on the last few
    // (~20 s of a ~165 s prepare with fewer and fewer CPUs busy, 12 workers on a 24-thread PC). Taken first, the graphics programs
    // fill in behind them
    std::vector<uint32_t> order(programs);
    {
        size_t at = 0;
        for (size_t k = 0; k < programs; k++)
            if (seed_is_compute(k)) order[at++] = (uint32_t)k;
        for (size_t k = 0; k < programs; k++)
            if (!seed_is_compute(k)) order[at++] = (uint32_t)k;
    }
    // (longshot) compute pipelines too, for the driver's own cache: built in play they stopped the game while the driver compiled
    // them, seconds each for the culling programs (53caac5f: 6.5 s, 41 s inlined), which looked like a hang
    const auto warm_compute = [&](Program& p) {
        if (!warm_cs || taau_key(p.key)) return;
        ensure_layout(p);
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = p.stages[0].module;
        ci.stage.pName = "main";
        pin_subgroup(ci.stage, p.workgroup[0]);
        ci.layout = p.layout;
        if (env_on("RX_VK_NOOPT")) ci.flags |= VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT;
        VkPipeline pl = VK_NULL_HANDLE;
        // (into the app's pipeline cache, saved to longshot_vk_pipelines.bin: without it the next start compiled them again in play
        // where the driver's own cache missed them, AMD's 15 s culling compiles each time)
        IntelDriverGate gate;
        if (guarded_compute_held(pcache, &ci, &pl) == VK_SUCCESS && pl) {
            vkDestroyPipeline(dev.device, pl, nullptr);
            libs++;
            pcache_built_since_save++;
        }
        desc_template_destroy(p);
        if (p.layout) vkDestroyPipelineLayout(dev.device, p.layout, nullptr), p.layout = VK_NULL_HANDLE;
        if (p.set_layout) vkDestroyDescriptorSetLayout(dev.device, p.set_layout, nullptr), p.set_layout = VK_NULL_HANDLE;
    };
    const auto worker = [&] {
        ub_thread_off();   // (a background thread: see ub_thread_off)
        // (below normal, and half the CPUs, below: on all of them at High the driver's compiles froze the whole PC)
        SetThreadPriority(GetCurrentThread(), background ? THREAD_PRIORITY_IDLE : THREAD_PRIORITY_BELOW_NORMAL);
        for (;;) {
            if (prepare_stopped()) return;
            const size_t i = next++;
            if (i >= total) return;
            const size_t k = order[i / 3];
            if (seed_is_compute(k)) {   // (longshot) a compute program with each of its texture variants, each warmed
                if (i % 3 == 0) {
                    // (PW1b: seed_compute reads the program's kept variants straight from the file (vk_shader.cpp, in the
                    // translator stamp, so not changed there): what a preparation holds goes out first)
                    program_cache_flush();
                    const SeedVariants v = seed_compute(k, 64, warm_compute);
                    made += v.variants != 0, variants += v.variants, asking += v.variants > 1, capped += v.capped && v.variants;
                }
                done++;
                continue;
            }
            // (its stage libraries are not built here any more, but by warm_libraries below, from the program cache: here
            // they were built only for a program translated now)
            const auto t_prog = std::chrono::steady_clock::now();
            std::unique_ptr<Program> seeded = seed_program(k, (int)(i % 3));
            {   // (longshot: a program that took over a second to prepare is named, a few dozen times: the no-mesh fallback's first
                // start ran about 100 times slower than a mesh GPU's)
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_prog).count();
                static std::atomic<int> slow_logged{0};
                if (ms > 1000 && slow_logged.fetch_add(1, std::memory_order_relaxed) < 40)
                    logf("vk: preparing program %016llx (part %d) took %.0f ms%s%s",
                         (unsigned long long)(seeded ? seeded->key : 0), (int)(i % 3), ms,
                         seeded && seeded->fallback ? " (mesh fallback)" : "", seeded && seeded->failed ? " (failed)" : "");
            }
            if (std::unique_ptr<Program> p = std::move(seeded)) {
                if (!p->failed) made++;
                for (Stage& st : p->stages)
                    if (st.module) vkDestroyShaderModule(dev.device, st.module, nullptr);
            }
            done++;
        }
    };
    std::vector<std::thread> threads;
    const unsigned cpus = usable_cpus();
    // (in play: a quarter of the CPUs, two to four, the game's own threads before them)
    const unsigned quarter = std::clamp(std::max(1u, std::thread::hardware_concurrency()) / 4, 2u, 4u);
    const unsigned workers = background ? std::min(quarter, cpus) : prepare_cpus();
    if (!background)
        logf("vk: preparation: %u workers for the shader programs (%u CPUs usable; %s)", workers, cpus,
             segment_heap() ? "the segment heap: as many as the free memory allows" : "half the CPUs");
    for (unsigned i = 0; i < workers; i++) threads.emplace_back(worker);
    while (done.load() < total && !prepare_stopped()) {
        if (progress) progress(done.load() / 3, programs);   // (in programs, as the log counts them, not programs times variants)
        Sleep(100);
        if (next.load() >= total + threads.size()) break;
    }
    for (std::thread& t : threads) t.join();
    if (!background) state_list_prepare(nullptr);   // (in play it is too late for the precompile: an update's is state_list_run, before)
    if (!env_on("RX_VK_SEED_CHECK")) seed_close();
    if (prepare_stopped()) {   // (closed: what was made is in the program cache already, the rest is made at the next start)
        logf("vk: shader preparation stopped at %zu of %zu (the window was closed): the next start goes on from there", done.load(),
             total);
        // (the file as the close leaves it, crash_markers::close: a close neither counts as a crash nor clears one)
        return false;
    }
    int64_t translated = 0, failed = 0;
    shader_stats(&translated, &failed);
    logf("vk: prepared %zu shader programs%s (%zu new, %lld failed, %zu compute pipelines; %zu compute variants, %zu programs with "
         "texture variants, %zu at the limit) in %.1f s", programs, background ? " in play" : "", made.load(), (long long)failed, libs.load(), variants.load(),
         asking.load(), capped.load(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    shader_fail_lines();   // (the failed by their "not translated" lines, all of them: those lines stop at 30 programs each)
    if (warm) {
        // (translated, whatever becomes of the libraries: a start that is closed in them goes on with them alone)
        prepared_for.warmed = 0;
        prepared_write(path, prepared_for);
        if (!warm_libraries(progress)) {
            crash_markers::end(warming);
            return false;
        }
    }
    if (!background) crash_markers::end(warming);
    // (the driver's part left out, by a start that ended in it or in play, is not tried again for this driver: as before)
    prepared_for.warmed = warmed;
    prepared_write(path, prepared_for);
    return true;
}
/// (longshot) An update (prepare_is_update): the seed is prepared in play, behind the game, too late for the precompile; the pipelines
/// of the state list are made now, before it, so that precompile_run builds them before the game as on a first start
void state_list_run() {
    state_list_prepare(nullptr, true);
}
void prepare_background() {
    std::thread([] {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_IDLE);
        Sleep(20000);   // (past the title screen's own loading)
        logf("vk: an update: the shaders not met yet are translated in play, behind the game");
        prepare_run(nullptr, true);
    }).detach();
}

/// (longshot) A line every 10 s while the preparation builds pipelines: their count and an estimate of the time left. The
/// pipeline steps wrote nothing to the log for 10-30 minutes on some AMD cards, and players pasted a log whose last lines (the
/// vertex formats) looked like a hang (Discord 2026-11-10, "stuck on preparing shaders"); the Builder's bar moved, the log did not
void prepare_progress_log(const char* what, size_t done, size_t total, std::chrono::steady_clock::time_point t0,
                          std::chrono::steady_clock::time_point& next) {
    const auto now = std::chrono::steady_clock::now();
    if (now < next || !total) return;
    next = now + std::chrono::seconds(10);
    const double s = std::chrono::duration<double>(now - t0).count();
    const double left = done ? s * (double)(total - std::min(done, total)) / (double)done : 0.0;
    if (done) logf("vk: %s: %zu of %zu pipelines in %.0f s, about %.0f s left", what, done, total, s, left);
    else logf("vk: %s: 0 of %zu pipelines in %.0f s (the driver compiles the first ones)", what, total, s);
}
/// (longshot, RX_VK_LOAD=create) The first start after a preparation: every noted pipeline built into the pipeline cache and let
/// go, so that the loads at the programs' create calls find each one there and never meet a pipeline the prepare should have
/// compiled. The precompile does the same by keeping them all ready, which is the memory RX_VK_LOAD=create is there to save
/// and more than a 16 GB PC has (its precompile was killed at 23,407 of 35,870 pipelines under a 12 GB cap). Here each
/// worker borrows one program, builds its notes' pipelines one after the other and destroys each at once: never more
/// pipelines alive than workers (warm_bounded.h). Before the game, with the precompile's progress; a start closed in it begins
/// again at the next one (the close puts the file back as the start found it, crash_markers.h), and after two that crashed in it
/// (or were killed), the notes are taken as they are (what a cache then lacks is made at its first draw, as on an install that
/// was never prepared)
bool precompile_warmed_now = false;   // (PK1: this start built pipelines in the warm pass; vk_internal.h)
void precompile_warm(void (*progress)(size_t done, size_t total)) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::string warming = precompile_built_path() + ".warming";
    int ended_inside = 0;
    if (FILE* f = fopen(warming.c_str(), "rb")) {
        if (fscanf(f, "%d", &ended_inside) != 1) ended_inside = 1;
        fclose(f);
    }
    pcache_init();
    const std::vector<NoteRef> refs = pipe_notes_refs();
    if (ended_inside >= 2) {
        remove(warming.c_str());
        precompile_built_write(refs.size());
        logf("vk: precompile: the last two starts did not get through building the noted pipelines into the cache: left as they "
             "are, a pipeline the caches lack is made when it is first drawn");
        return;
    }
    crash_markers::begin(warming, ended_inside + 1, ended_inside ? ended_inside : crash_markers::none);
    // (by program, in the notes' order: a worker's borrowed program serves all its notes)
    std::vector<uint64_t> progs;
    std::unordered_map<uint64_t, std::vector<const NoteRef*>> by_prog;
    for (const NoteRef& r : refs) {
        auto& list = by_prog[r.prog];
        if (list.empty()) progs.push_back(r.prog);
        list.push_back(&r);
    }
    const size_t total = refs.size();
    // (the compute pipelines after them, every kept compute program's, counted in the progress from the start: reported as the
    // notes' total once those were done, the screen read "32,623 / 32,623", 100%, "a few seconds left" while they were built, #714)
    const std::vector<uint64_t> computes = program_cache_compute_keys();
    const size_t all_n = total + computes.size();
    std::atomic<size_t> done{0}, built{0}, failed{0}, no_program{0};
    std::atomic<size_t> packed_kept{0}, packed_made{0};   // (PK1)
    const std::string notes_path = pipe_notes_path();
    auto log_at = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    const unsigned threads = std::min(usable_cpus(), 16u);
    warm_bounded::run(progs.size(), threads, [&](size_t i) {
        static thread_local bool off = (ub_thread_off(), true);   // (a background thread: see ub_thread_off)
        static thread_local FILE* in = fopen(notes_path.c_str(), "rb");
        static thread_local std::unique_ptr<PipeNote> note = std::make_unique<PipeNote>();
        (void)off;
        const auto& list = by_prog.at(progs[i]);
        // (PK1: with the pipeline pack, a program whose part was built for all these notes is left as it is; another's part is
        // made in a cache of its own, started from its old part where there is one, so that only new notes compile)
        VkPipelineCache own = VK_NULL_HANDLE;
        if (pack::on()) {
            if (pack::notes_of(progs[i]) >= list.size()) {
                packed_kept++;
                done += list.size();
                return;
            }
            static thread_local std::vector<uint8_t> old;
            VkPipelineCacheCreateInfo pci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
            if (pack::read(progs[i], old)) pci.initialDataSize = old.size(), pci.pInitialData = old.data();
            if (vkCreatePipelineCache(dev.device, &pci, nullptr, &own) != VK_SUCCESS) own = VK_NULL_HANDLE;
            pack_build_cache = own;
        }
        size_t found = 0;
        program_cache_borrow(progs[i], [&](Program& p) {
            const BorrowTplGuard tpl_guard{p};
            ensure_layout(p);
            for (const NoteRef* r : list) {
                if (r->variant != p.variant || prepare_stopped() || !pipe_note_at(in, r->at, note.get())) continue;
                found++;
                const VkPipeline made = build_graphics(p, note->s, note_targets(*note), (VkPrimitiveTopology)note->topo);
                if (made) vkDestroyPipeline(dev.device, made, nullptr);   // (it is in the cache now: that is all it was built for)
                (made ? built : failed)++;
            }
        });
        if (own) {   // (PK1: the program's part into the pack; one cut short by a close is left out, to be made again)
            pack_build_cache = VK_NULL_HANDLE;
            if (found && !prepare_stopped()) pack::add(progs[i], own, (uint32_t)list.size()), packed_made++;
            vkDestroyPipelineCache(dev.device, own, nullptr);
        }
        no_program += list.size() - std::min(found, list.size());
        done += list.size();
    }, [] { return prepare_stopped(); }, [&](size_t) {
        if (progress) progress(done.load(), all_n);
        prepare_progress_log("noted pipelines", done.load(), total, t0, log_at);
    });
    // (the compute pipelines too, every kept compute program's: a first start in start mode makes them all, and a load at a
    // create call only asks the caches, so on a new install a first dispatch found none (666 in one first session). Built
    // into the cache and let go, as the noted ones; only once those are all done)
    std::atomic<size_t> computes_done{0}, computes_built{0}, computes_failed{0};
    const auto c0 = std::chrono::steady_clock::now();
    warm_bounded::run(done == total && !prepare_stopped() ? computes.size() : 0, threads, [&](size_t i) {
        static thread_local bool off = (ub_thread_off(), true);
        (void)off;
        program_cache_borrow(computes[i], [&](Program& p) {
            const BorrowTplGuard tpl_guard{p};
            if (!p.compute || p.failed || p.stages.empty() || !p.stages[0].module || prepare_stopped() || taau_key(p.key)) return;
            ensure_layout(p);
            VkComputePipelineCreateInfo ci = compute_pipeline_info(p, true);   // (as a dispatch and a load ask for it)
            precompile_compute_quick(ci);
            VkPipeline made = VK_NULL_HANDLE;
            if (cached_compute(&ci, &made) == VK_SUCCESS && made) {
                vkDestroyPipeline(dev.device, made, nullptr);
                computes_built++;
            } else {
                computes_failed++;
            }
        });
        computes_done++;
    }, [] { return prepare_stopped(); }, [&](size_t) {
        if (progress) progress(total + computes_done.load(), all_n);
        prepare_progress_log("compute pipelines", computes_done.load(), computes.size(), c0, log_at);
    });
    const bool all = done == total && computes_done == computes.size();
    if (pack::on()) {   // (PK1: the held parts and the index written, whether or not the run got to its end)
        const auto k0 = std::chrono::steady_clock::now();
        pack::save();
        logf("vk: precompile: pipeline pack: %zu programs' parts made, %zu kept as they were, written in %.0f ms", packed_made.load(),
             packed_kept.load(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - k0).count());
    }
    static const bool prepare_only = env_on("LONGSHOT_PREPARE_ONLY");   // (a --prepare-shaders run: vk_main.cpp)
    if (all && !prepare_stopped()) {
        // (the whole cache written, a GB and more, with every pipeline counted: the start-up screen says so, not "a few seconds
        // left", #714)
        const auto s0 = std::chrono::steady_clock::now();
        prepare_saving_now.store(true, std::memory_order_relaxed);
        pipeline_cache_save(true);   // (in the file before the marker says they are there)
        prepare_saving_now.store(false, std::memory_order_relaxed);
        logf("vk: precompile: the pipeline cache %s, in %.0f ms", precompile_save::said(pcache_save_outcome).c_str(),
             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count());
        // (not by the preparation's own process: warm_bounded.h leaves_marker)
        if (warm_bounded::leaves_marker(prepare_only, all, prepare_stopped())) precompile_built_write(total);
        crash_markers::end(warming);
        // (PK1: the console closes after a warm pass that made something, as after a preparation, for the heap. Not after one whose
        // pipelines all came from the caches: the start after a preparation runs it again (the preparation leaves no marker) and
        // closed once more for nothing (28.log: 0 pack parts made, its 9,701 compute pipelines cache hits, 18.7 s). Made: a pack
        // part, or a pass of over 2 minutes)
        precompile_warmed_now = packed_made.load() > 0 ||
                                std::chrono::steady_clock::now() - t0 > std::chrono::minutes(2);
    }
    logf("vk: precompile: %zu noted pipelines of %zu programs and %zu compute pipelines of %zu compute programs built into the "
         "pipeline cache and let go (%zu and %zu not made, %zu whose program variant is not kept), on %u threads in %.1f s (the "
         "compute ones %.1f s)%s", built.load(), progs.size(), computes_built.load(), computes.size(), failed.load(),
         computes_failed.load(), no_program.load(), threads,
         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
         std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count(),
         !all || prepare_stopped() ? "; stopped before the end: the next start goes on"
         : prepare_only ? "; the preparation's own process: the first start of the game builds them again, from the driver's "
                          "cache, into the cache it then loads from" : "");
}

/// (longshot, RX_VK_LOAD=create) The start with nothing kept ready by a list: each note is only found, by its place in the file,
/// and its pipeline is made when the game makes its program (vk_programs.cpp); the compute programs the lists name are only
/// named. What a start must still do itself is done: the caches and the two lists opened before play, and on a GPU without
/// mesh shaders the mesh fallback's programs and their compute pipelines, which stay as they were (every one, before the title)
void precompile_at_create() {
    const auto t0 = std::chrono::steady_clock::now();
    pcache_init();
    const auto ms_since = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    };
    const double at_caches = ms_since(t0);
    std::vector<NoteRef> refs = pipe_notes_refs();
    const double at_notes = ms_since(t0);
    if (!env_on("RX_VK_NO_PROGRAM_CACHE")) {
        std::lock_guard lk(note_mu);
        if (!note_file) {
            for (const NoteRef& r : refs) noted.insert(r.key);
            const std::vector<std::unique_ptr<PipeNote>> none;
            notes_open_locked(&none);
        }
    }
    if (!env_on("RX_VK_NO_STATE_LIST")) {
        std::lock_guard lk(state_mu);
        if (!state_file) state_open_locked();
    }
    const ComputePlan plan = computes_plan(getenv("RX_VK_PRECOMPILE_COMPUTES"), !env_on("RX_VK_NO_STATE_LIST"));
    // (every program read in here, kept from now on: its records are taken as they are read, so the load its create call
    // queues finds none and makes none of its noted pipelines. Those are asked of the caches here, as that load would)
    std::vector<Program*> fallbacks, kept;
    program_cache_load_some({}, [&](Program& p) {
        ensure_layout(p);
        kept.push_back(&p);
        if (p.fallback) fallbacks.push_back(&p);
    }, false, true);
    const double at_programs = ms_since(t0);
    std::atomic<size_t> steps{0};
    const size_t steps_n = fallbacks.size() + kept.size();
    std::unordered_map<uint64_t, std::vector<const NoteRef*>> notes_of;
    if (!kept.empty())
        for (const NoteRef& r : refs) notes_of[r.prog].push_back(&r);
    const std::string notes_path = pipe_notes_path();
    std::atomic<size_t> next{0}, next_kept{0}, kept_pipes{0}, kept_cold{0};
    const auto worker = [&] {
        ub_thread_off();
        for (size_t i; (i = next++) < fallbacks.size() && !prepare_stopped();) {
            int none = 0;
            if (fallbacks[i]->compute_state.compare_exchange_strong(none, 1)) {
                fallback_compute_pipelines(*fallbacks[i]);
                fallbacks[i]->compute_state.store(2, std::memory_order_release);
            }
            load_progress(700, 1000, ++steps, steps_n);
        }
        FILE* in = nullptr;
        const std::unique_ptr<PipeNote> note = std::make_unique<PipeNote>();
        for (size_t i; (i = next_kept++) < kept.size() && !prepare_stopped();) {
            load_progress(700, 1000, ++steps, steps_n);
            const Program& p = *kept[i];
            const auto list = notes_of.find(p.key);
            if (p.compute || list == notes_of.end()) continue;
            if (!in) in = fopen(notes_path.c_str(), "rb");
            for (const NoteRef* r : list->second) {
                if (r->variant != p.variant || !pipe_note_at(in, r->at, note.get())) continue;
                bool cold = false;
                // (from the caches alone, as a load at a create call: what none has is made when it is first drawn)
                if (const VkPipeline pl = pipeline_from_caches(p, *note, &cold)) kept_pipes += pipeline_keep_ready(r->key, pl, &p);
                else kept_cold++;
            }
        }
        if (in) fclose(in);
    };
    std::vector<std::thread> threads;
    for (unsigned i = 0; i < std::min<size_t>(usable_cpus(), kept.size()); i++) threads.emplace_back(worker);
    for (std::thread& t : threads) t.join();
    logf("vk: precompile: load at create, by step: the caches opened %.0f ms, the notes found %.0f ms, %zu programs read %.0f ms, "
         "their pipelines %.0f ms", at_caches, at_notes - at_caches, kept.size(), at_programs - at_notes, ms_since(t0) - at_programs);
    const size_t notes_n = refs.size();
    programs_index(std::move(refs), plan.none ? std::unordered_set<uint64_t>{} : plan.keys);
    logf("vk: precompile: load at create (RX_VK_LOAD=create): %zu noted pipelines found, none built; %zu compute programs "
         "named (%zu in the shipped list, %zu dispatched in play here); %zu mesh fallback programs kept ready, %zu of their "
         "noted pipelines with them (%zu in no cache); in %.0f ms. No other program is kept ready by a list: each is loaded "
         "when the game makes it",
         notes_n, plan.keys.size(), plan.shipped, plan.learned, kept.size(), kept_pipes.load(), kept_cold.load(),
         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    predicted_check();
}

/// (longshot) Whether the driver's own shader cache has lost what the notes name, at a start that would load at create calls: a
/// sample of the notes asked without a compile, of the driver alone (an empty scratch pipeline cache: on NVIDIA ours only refers
/// to the driver's). NVIDIA's cache is shared with every other game and evicts what it holds past its size, and a driver update
/// empties it; the marker (precompile_built_write) still said every note had been built, so each listed pipeline was compiled in
/// play with its draws left out (the gate route with NVIDIA's cache pointed at an empty folder: 10,263 in no cache, 702,312 draws
/// left out in 140 s, 21 s of waits), and only the next start built them before the title (load_default's marker, which keeps
/// them all for good). Now the warm pass runs again at this start, behind its progress. RX_VK_COLD_CHECK=0: not asked
bool notes_lost_by_driver() {
    static const bool off = getenv("RX_VK_COLD_CHECK") && atoi(getenv("RX_VK_COLD_CHECK")) == 0;
    if (off || !dev.vk13.pipelineCreationCacheControl) return false;
    // (PK1) With the pipeline pack the noted graphics pipelines are in files of ours that no driver update or eviction takes away,
    // and the warm pass knows a program's part is whole by its count of notes: nothing for this check to find. Asked all the same,
    // a sample of the pack found 19 of 48 (31.log) while play took ~7,800 of them from it and compiled 7 (29.log), and every start
    // ran the warm pass again for nothing (16 s)
    if (pack::on() && pack::has_any()) return false;
    constexpr size_t kSample = 48;
    const std::vector<NoteRef> refs = pipe_notes_refs();
    if (refs.size() < kSample) return false;
    notes_flush();   // (NB1)
    FILE* f = fopen(pipe_notes_path().c_str(), "rb");
    if (!f) return false;
    const auto t0 = std::chrono::steady_clock::now();
    VkPipelineCacheCreateInfo cci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    VkPipelineCache scratch = VK_NULL_HANDLE;
    if (vkCreatePipelineCache(dev.device, &cci, nullptr, &scratch) != VK_SUCCESS) scratch = VK_NULL_HANDLE;
    // (the thread's driver-only asking, the scratch cache and the file put back and let go however this ends: a throw from a
    // borrow or a build would otherwise leave the thread asking the scratch cache's driver alone from then on)
    struct Restore {
        FILE* f;
        VkPipelineCache scratch;
        ~Restore() {
            driver_cache_only = false, driver_ask_cache = VK_NULL_HANDLE;
            if (scratch) vkDestroyPipelineCache(dev.device, scratch, nullptr);
            fclose(f);
        }
    } restore{f, scratch};
#ifdef __PROSPERO__
    // (DC1/PK1: on the console the preparation runs with the driver's own disk cache off, so the noted pipelines are in ours (the
    // pipeline cache, or a program's part of the pipeline pack) and never in the driver's: asked of the driver's alone, every start
    // found them "lost" and ran the warm pass again (28.log, 2 of 48). Here they are asked as the load at create asks, of our caches
    // without compiling: one missing there is really missing)
    const bool ask_ours = true;
#else
    const bool ask_ours = false;
#endif
    if (!ask_ours) driver_cache_only = true, driver_ask_cache = scratch;
    size_t asked = 0, cold_n = 0;
    auto note = std::make_unique<PipeNote>();
    for (size_t i = 0; i < kSample; i++) {
        const NoteRef& r = refs[i * refs.size() / kSample];
        if (!pipe_note_at(f, r.at, note.get())) continue;
        program_cache_borrow(note->prog, [&](Program& p) {
            const BorrowTplGuard tpl_guard{p};
            if (p.variant != note->variant) return;
            ensure_layout(p);
            bool cold = false;
            const VkPipeline pl = build_graphics(p, note->s, note_targets(*note),
                                                 pipeline_topology(p, (VkPrimitiveTopology)note->topo), -1, &cold);
            if (pl) asked++, vkDestroyPipeline(dev.device, pl, nullptr);
            else if (cold) asked++, cold_n++;
        });
    }
    const bool lost = asked >= kSample / 3 && cold_n * 2 > asked;
    logf("vk: the %s has %zu of %zu noted pipelines asked (a sample, in %.0f ms)%s",
         ask_ours ? "start's caches (the pipeline cache and pack)" : "driver's shader cache", asked - cold_n, asked,
         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
         lost ? ": it lost them (a driver update, or evicted): they are built again before the title (RX_VK_COLD_CHECK=0: not asked)"
              : "");
    return lost;
}

void precompile_run(void (*progress)(size_t done, size_t total)) {
    // (longshot, RX_VK_LOAD=create: only once every note has been built into the pipeline cache, so that a load from the
    // caches alone never meets a pipeline the prepare should have compiled. The first start after a preparation builds them
    // there and lets each go, precompile_warm: before the game, and never more of them alive than workers)
    if (programs_load_at_create()) {
        // (the pipeline cache's files dropped at this start, pcache_drop_stale: what the marker says is in them is gone)
        if (pcache_drop_stale()) remove(precompile_built_path().c_str());
        // (and where the driver's own cache lost what the marker says was built: notes_lost_by_driver)
        if (precompile_covers_notes() && !env_on("LONGSHOT_PREPARE_ONLY") && notes_lost_by_driver())
            remove(precompile_built_path().c_str());
        if (!precompile_covers_notes()) precompile_warm(progress);
        if (precompile_covers_notes()) {
            load_progress_fn = progress;
            load_some_progress = [](size_t d, size_t t) { load_progress(250, 700, d, t); };
            precompile_at_create();
            load_some_progress = nullptr, load_progress_fn = nullptr;
            return;
        }
        // (the window was closed in it; or this is the preparation's own process, which leaves no marker: its warm filled
        // the driver's cache, the first start of the game warms again and loads at create calls from then on)
        if (prepare_stopped() || env_on("LONGSHOT_PREPARE_ONLY")) return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    // (a start that dies in here would die in here every time, the notes being what it builds from: a player saw the console reach
    // 542 of 543 and the game close. The file says this step began and did not end: the next start lets the notes go and plays)
    // (two starts in a row, not one: closing the window while it ran counted as a crash, and the next start then skipped the
    // precompile and compiled everything in play: "stuck at 99%, then fine on the second start", 2026-11-08. And a close does
    // not count at all: a quit ends the process before this returns, so two quits in it still dropped the notes. The close puts
    // the file back as the start found it, crash_markers.h)
    const std::string running = pipe_notes_path() + ".running";
    int ended_inside = 0;
    if (FILE* f = fopen(running.c_str(), "rb")) {
        if (fscanf(f, "%d", &ended_inside) != 1) ended_inside = 1;
        fclose(f);
        if (ended_inside >= 2) {
            remove(running.c_str());
            remove(pipe_notes_path().c_str());
            logf("vk: the last two starts did not get through the precompile: its notes are dropped");
            return;
        }
        logf("vk: the last start did not get through the precompile (it crashed there, or was killed): trying it once more");
    }
    crash_markers::begin(running, ended_inside + 1, ended_inside ? ended_inside : crash_markers::none);
    // (stopped: the window was closed, and the close puts the file back, crash_markers::close)
    struct Done { const std::string& path; ~Done() { if (!prepare_stopped()) crash_markers::end(path); } } done_marker{running};
    pcache_init();
    std::vector<std::unique_ptr<PipeNote>> notes = pipe_notes_read();
    // (the notes file and the state list opened now, before play, with the notes just read: pipeline_note and state_record opened
    // them at the first new pipeline in play, on the thread replaying, 150 ms and more)
    if (!env_on("RX_VK_NO_PROGRAM_CACHE")) {
        std::lock_guard lk(note_mu);
        if (!note_file) notes_open_locked(&notes);
    }
    if (!env_on("RX_VK_NO_STATE_LIST")) {
        std::lock_guard lk(state_mu);
        if (!state_file) state_open_locked();
    }
    std::unordered_set<uint64_t> wanted, wanted_variants;
    for (const auto& n : notes) wanted.insert(n->prog), wanted_variants.insert(mix(n->prog, n->variant));
    // (the compute programs: those this install's play dispatched (longshot_computes.bin) and those the shipped state list names,
    // each once; every kept one on a first start, with nothing dispatched yet: computes_plan)
    const ComputePlan plan = computes_plan(getenv("RX_VK_PRECOMPILE_COMPUTES"), !env_on("RX_VK_NO_STATE_LIST"));
    if (!plan.all && !plan.none) wanted.insert(plan.keys.begin(), plan.keys.end());
    std::vector<Program*> computes, fallbacks;
    std::unordered_set<uint64_t> listed_here;   // (the listed keys this install has a program of)
    const size_t programs_n = program_cache_load_some(wanted, [&](Program& p) {
        ensure_layout(p);
#ifdef __linux__
        if (!p.compute && wanted_variants.count(mix(p.key, p.variant))) program_cache_note_built(p);   // (pipeline_cache_play)
#endif
        if (p.compute) {
            computes.push_back(&p);
            if (plan.keys.count(p.key)) listed_here.insert(p.key);
        } else if (p.fallback) fallbacks.push_back(&p);   // (longshot: the mesh fallback's compute pipelines too, before play)
    }, plan.all, true);
    // (a listed key with no program here: another game version's, or a program this install did not keep. Nothing is made of it)
    logf("vk: precompile: compute programs: %s (%zu keys listed: %zu in the shipped list, %zu dispatched in play here, %zu of the "
         "shipped not among those; %zu of the listed have a program here, %zu variants)",
         plan.all ? (plan.learned ? "every kept one" : "every kept one (nothing dispatched in play here yet: a first start)")
                  : plan.none ? "none" : plan.learned_only ? "those play dispatched here" : "those listed",
         plan.keys.size(), plan.shipped, plan.learned, plan.fresh, listed_here.size(), computes.size());
    const double read_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const size_t total = notes.size() + computes.size() + fallbacks.size();
    // (the workers' state on the heap: a start whose last pipelines never finish (two of 4926 on an RX 5700 XT, "stuck at
    // 99%", Discord 11-08) goes on to the game after PRE_STALL_S seconds with no progress, the stragglers left running; it is
    // let go then, never freed. RX_VK_PRECOMPILE_STALL_S=<s>, 0: wait for all, as before)
    struct Pre {
        std::vector<std::unique_ptr<PipeNote>> notes;
        std::vector<Program*> computes, fallbacks;
        std::atomic<size_t> next{0}, done{0};
        std::atomic<size_t> computes_cached{0}, computes_compiled{0}, computes_failed{0};
        std::mutex mu, first_graphics;
        std::atomic<bool> graphics_begun{false};
        bool abandoned = false;
    };
    const size_t graphics_n = notes.size(), computes_n = computes.size(), fallbacks_n = fallbacks.size();
    Pre* pre = new Pre;
    pre->notes = std::move(notes), pre->computes = std::move(computes), pre->fallbacks = std::move(fallbacks);
    auto& next = pre->next;
    auto& done = pre->done;
    const auto worker = [pre, total] {
        ub_thread_off();   // (a background thread: see ub_thread_off)
        auto& notes = pre->notes;
        auto& computes = pre->computes;
        auto& fallbacks = pre->fallbacks;
        for (;;) {
            if (prepare_stopped()) return;
            const size_t i = pre->next++;
            if (i >= total) return;
            if (i < computes.size()) {
                Program& p = *computes[i];
                VkComputePipelineCreateInfo ci = compute_pipeline_info(p, false);
                // (asked of the caches first, as a dispatch asks: the prepare left it there, and the log's line can then say how
                // many were compiled now. Where the driver cannot say, each is just made, and counted as compiled)
                VkPipeline made = compute_pipeline_cached(p, false);
                bool quick = false;
                if (made) {
                    pre->computes_cached++;
                } else {
                    quick = precompile_compute_quick(ci);
                    if (cached_compute(&ci, &made) == VK_SUCCESS && made) pre->computes_compiled++;
                    else made = VK_NULL_HANDLE, pre->computes_failed++;
                }
                std::lock_guard lk(pre->mu);
                if (!pre->abandoned) {
                    __atomic_store_n(&(p.compute_pipeline), made, __ATOMIC_RELEASE);   // (std::atomic_ref: not in the PS5 SDK's C++ library)
                    if (made && quick) p.optimize_owed.store(true, std::memory_order_release);
                } else if (made) vkDestroyPipeline(dev.device, made, nullptr);   // (the game went on: it builds its own)
            } else if (i < computes.size() + fallbacks.size()) {
                // (a program a draw is already building is left to it: compute_state, as in fallback_pipelines_ready)
                Program& p = *fallbacks[i - computes.size()];
                int none = 0;
                if (p.compute_state.compare_exchange_strong(none, 1)) {
                    fallback_compute_pipelines(p);
                    p.compute_state.store(2, std::memory_order_release);
                }
            } else {
                PipeNote& n = *notes[i - computes.size() - fallbacks.size()];
                const Program* p = program_find(n.prog, n.variant);
                if (p) {
                    // (the first graphics pipeline alone, the rest in parallel: after the library warm, NVIDIA's driver (621.14,
                    // RTX 4070 Ti Super) faulted (nvoglv64+0xde2515) when all the workers began theirs at once, in 14 of 100
                    // starts, and the start hung on the lock it held then)
                    std::unique_lock first(pre->first_graphics, std::defer_lock);
                    if (!pre->graphics_begun.load()) {
                        first.lock();
                        if (pre->graphics_begun.load()) first.unlock();
                    }
                    const VkPipeline made = build_graphics(*p, n.s, note_targets(n), (VkPrimitiveTopology)n.topo);
                    pre->graphics_begun = true;
                    if (first.owns_lock()) first.unlock();
                    std::lock_guard lk(note_mu);
                    auto it = pipelines.find(n.key);
                    if (it == pipelines.end()) {
                        auto e = std::make_unique<PipeEntry>();
                        e->pipeline = made;
                        e->prog.store(p, std::memory_order_release);   // (ProjectReLink e894874: whose pipeline it is)
                        e->ready.store(true, std::memory_order_release);
                        pipelines.emplace(n.key, std::move(e));
                    } else if (made) vkDestroyPipeline(dev.device, made, nullptr);   // (unpublished: play or another note already owns the entry)
                }
            }
            pre->done++;
        }
    };
    std::vector<std::thread> threads;
    const unsigned cpus = usable_cpus();
    for (unsigned i = 0; i < std::min(cpus, 64u); i++) threads.emplace_back(worker);
    static const int stall_s = getenv("RX_VK_PRECOMPILE_STALL_S") ? atoi(getenv("RX_VK_PRECOMPILE_STALL_S")) : 30;
    size_t last_done = 0;
    auto last_change = std::chrono::steady_clock::now();
    bool gone_on = false;
    auto log_at = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    const auto built0 = std::chrono::steady_clock::now();
    while (done.load() < total && !prepare_stopped()) {
        if (progress) progress(done.load(), total);
        prepare_progress_log("noted pipelines", done.load(), total, built0, log_at);
        Sleep(100);
        if (next.load() >= total + threads.size()) break;
        const auto now = std::chrono::steady_clock::now();
        if (done.load() != last_done) last_done = done.load(), last_change = now;
        else if (stall_s > 0 && next.load() >= total && now - last_change > std::chrono::seconds(stall_s)) {
            std::lock_guard lk(pre->mu);
            pre->abandoned = true;
            gone_on = true;
            prepare_left_workers_note();
            logf("vk: precompile: %zu of %zu done, nothing finished for %d s: the game starts, the rest go on behind it", done.load(),
                 total, stall_s);
            break;
        }
    }
    size_t cs_cached = 0, cs_compiled = 0, cs_failed = 0;
    const auto compute_counts = [&] {
        cs_cached = pre->computes_cached.load(), cs_compiled = pre->computes_compiled.load(), cs_failed = pre->computes_failed.load();
    };
    if (gone_on) {
        compute_counts();   // (as far as they got: the stragglers go on)
        for (std::thread& t : threads) t.detach();
    } else {
        for (std::thread& t : threads) t.join();
        compute_counts();
        delete pre;
    }
    logf("vk: precompile: %zu programs, %zu graphics and %zu compute pipelines, %zu mesh fallback programs in %.0f ms (%.0f ms "
         "of it the caches opened, the notes and programs read)", programs_n, graphics_n, computes_n, fallbacks_n,
         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), read_ms);
    logf("vk: precompile: compute pipelines: %zu kept ready (%zu from the pipeline caches, %zu compiled now), %zu not made",
         cs_cached + cs_compiled, cs_cached, cs_compiled, cs_failed);
    // (every note built, by a run that got to its end: RX_VK_LOAD=create may load them from the caches from the next start on)
    if (!gone_on && !prepare_stopped()) precompile_built_write(graphics_n);
    // (pipelines that took this long were compiled, not found: written before the title, the start-up screen saying so, as
    // precompile_warm does under RX_VK_LOAD=create; in play it would wait for 64 MB of growth: precompile_save.h)
    static const int save_s = precompile_save::after_s(getenv("RX_VK_PRECOMPILE_SAVE_S"));
    const double build_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - built0).count();
    if (precompile_save::due(build_s, save_s, gone_on, prepare_stopped(), env_on("LONGSHOT_PREPARE_ONLY"))) {
        const auto s0 = std::chrono::steady_clock::now();
        prepare_saving_now.store(true, std::memory_order_relaxed);
        pipeline_cache_save(true);
        prepare_saving_now.store(false, std::memory_order_relaxed);
        logf("vk: precompile: its pipelines took %.0f s (compiled, not found in the caches): the pipeline cache %s, in %.0f ms, "
             "before the title (RX_VK_PRECOMPILE_SAVE_S=0: not)", build_s, precompile_save::said(pcache_save_outcome).c_str(),
             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count());
    }
    predicted_check();
}

// (longshot) The pipelines the notes predict for the programs no note names (vk_predict.cpp), after a prepare that prepared: each built
// once for the driver's own cache and let go. Not into ours (longshot_vk_pipelines.bin, read whole at every start: ~40000 more pipelines made
// it 1.7 GB), nor kept: each program is borrowed from longshot_programs.bin for its pipelines and let go
/// (longshot) The preparation's three parts as the files on disk count them before it runs: PrepareBar's guesses, so that the bar
/// has every part in its total from the start. The seed's programs (its header); the pipelines the notes will predict, about one and
/// a half a seed program (56,588 for 38,809 programs with the shipped list of 25,251 states); the pipelines the notes and state
/// lists name, and the compute programs play dispatched
void prepare_guess(size_t out[3]) {
    out[0] = out[1] = out[2] = 0;
    const auto size_of = [](const std::string& path) -> int64_t {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) return 0;
        _fseeki64(f, 0, SEEK_END);
        const int64_t n = _ftelli64(f);
        fclose(f);
        return n;
    };
    if (FILE* f = fopen(seed_path().c_str(), "rb")) {
        char head[16]{};
        uint32_t programs = 0;
        if (fread(head, 1, 16, f) == 16 && !memcmp(head, "HKSEED01", 8)) std::memcpy(&programs, head + 8, 4);
        fclose(f);
        // (the predicted pipelines: about one and a half a seed program with the shipped list, 56,588 for 38,809 programs, not one;
        // at one the bar ran ahead through the programs and then slowed for minutes. The count replaces the guess once decided)
        out[0] = programs, out[1] = programs + programs / 2;
    }
    const int64_t notes = size_of(pipe_notes_path()), computes = size_of(computes_path());
    const int64_t lists = std::max<int64_t>(0, size_of(state_list_path("longshot_pipeline_states_shipped.bin")) - 12) +
                          std::max<int64_t>(0, size_of(state_list_path("longshot_pipeline_states.bin")) - 12);
    out[2] = (size_t)(std::max<int64_t>(0, notes - 16) / (int64_t)sizeof(PipeNote) + lists / (int64_t)sizeof(StateRec) +
                      std::max<int64_t>(0, computes - 8) / 8);
}

void note_color_types(const PipeNote& n, uint8_t types[8]) {
    color_types_of(note_targets(n), types);
}

void predicted_sample_write(const std::vector<std::unique_ptr<PipeNote>>& predicted);
void predicted_keys_write(std::vector<uint64_t> keys);
// (longshot) The prediction under way: longshot_pipelines.bin.predicting from its start to its end. A start closed (or ended) in it
// left the rest of the predicted pipelines unbuilt for good: the next start found the programs prepared, so it skipped the
// prediction, and play compiled them as they were drawn. With the marker there, the next start runs it again; what the driver
// kept from the first try comes back from its cache at once (a second prediction over a full driver cache: 7.9 s for 43,414)
std::string predict_pending_path() { return pipe_notes_path() + ".predicting"; }
bool predict_pending() {
    FILE* f = fopen(predict_pending_path().c_str(), "rb");
    if (!f) return false;
    fclose(f);
    return true;
}
// (longshot) Compile shaders, the Builder's, make_game.py's and the launcher's choice (compile_shaders= in the game folder's
// longshot_options.ini, where make_game.py writes it: the build's, not the player's settings in the user folder, vk_paths.h
// options_path; 0 Most, the default; 1 All; any other number is Most). All builds the predicted pipelines too: about 50,000 for the driver's own cache, over 40 % more time (a full preparation on an RTX
// 3090 with 24 threads: 415 and 413 s against 292 s without them), for pipelines play almost never draws ("vk: predicted
// pipelines met in play"). RX_VK_COMPILE_SHADERS=all or most over the file (the game's --compile-shaders sets it, host/hos_main.c).
// Asked only where a prediction would run: on Most it says so in the log, and takes away what an earlier preparation on All left
// (the marker of one not finished, its sample and its keys), which would otherwise speak of pipelines this preparation did not
// build
bool compile_all() {
    static const bool all = [] {
        const char* why = "the default";
        int v = 0;
        if (const char* e = getenv("RX_VK_COMPILE_SHADERS")) {
            v = !strcmp(e, "all") || !strcmp(e, "1") ? 1 : 0;
            why = "RX_VK_COMPILE_SHADERS";
        } else {
            char exe[MAX_PATH];
            const DWORD n = game_module_path(exe, MAX_PATH);
            std::string ini(exe, n);
            ini = ini.substr(0, ini.find_last_of("\\/") + 1) + "longshot_options.ini";
            if (FILE* f = fopen(ini.c_str(), "r")) {
                char line[80];
                while (fgets(line, sizeof line, f))
                    if (!strncmp(line, "compile_shaders=", 16)) {
                        v = atoi(line + 16) == 1 ? 1 : 0;
                        why = "compile_shaders in longshot_options.ini";
                        break;
                    }
                fclose(f);
            }
        }
        if (v) {
            logf("vk: Compile shaders: All (%s): the predicted pipelines are built too", why);
        } else {
            logf("vk: Compile shaders: Most (%s): the predicted pipelines are left out; a pipeline no list names is made when it "
                 "is first drawn", why);
            remove(predict_pending_path().c_str());
            remove((pipe_notes_path() + ".predicted").c_str());
            remove((pipe_notes_path() + ".predicted_keys").c_str());
        }
        return v != 0;
    }();
    return all;
}
void predict_run(void (*progress)(size_t done, size_t total)) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::unique_ptr<PipeNote>> notes = pipe_notes_read();
    if (notes.empty() || env_on("RX_VK_NO_PREDICT")) {
        remove(predict_pending_path().c_str());
        return;
    }
    // (the marker counts the starts that began it: two that did not get through it (a driver that hangs or ends the process on one
    // of these pipelines) and it is let go, the rest left to play, as precompile_run does with its notes)
    // A start closed in it has its count written back unchanged by the close (crash_markers::close), whether its workers stopped in
    // time or not: only one that crashed or hung there counts
    int began = 0;
    bool resumed = false;
    if (FILE* f = fopen(predict_pending_path().c_str(), "rb")) {
        if (fscanf(f, "%d", &began) != 1) began = 1;
        fclose(f);
        resumed = true;
    }
    if (began >= 2) {
        remove(predict_pending_path().c_str());
        logf("vk: the last two starts did not get through the predicted pipelines: the rest are built in play");
        return;
    }
    if (resumed) logf("vk: the last start did not finish building the predicted pipelines (%s): they are built again (what the "
                      "driver kept comes from its cache)", began ? "it ended in them" : "closed");
    crash_markers::begin(predict_pending_path(), began + 1, began);
    size_t programs = 0;
    PredictCounts left_out;
    std::vector<std::unique_ptr<PipeNote>> predicted = predict_pipelines(notes, &programs, &left_out);
    const double decide_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const size_t notes_n = notes.size(), predicted_n = predicted.size();
    // (the workers' state on the heap, as precompile_run's: a pipeline the driver never finishes (builds stuck after "vertex format
    // NVN 0xe -> vk 17" on players' cards of all kinds, AMD and NVIDIA, #2107) holds its worker for good, and the preparation goes
    // on without it once nothing has finished for RX_VK_PREDICT_STALL_S. The state is let go then, never freed: that worker still
    // uses it)
    struct Pre {
        std::vector<std::unique_ptr<PipeNote>> notes, predicted;
        std::unordered_map<uint64_t, std::vector<const PipeNote*>> by_program;
        std::vector<uint64_t> keys;
        std::atomic<size_t> next{0}, done{0}, made{0}, same{0};
        std::atomic<bool> out_of_time{false}, abandoned{false}, graphics_begun{false};
        std::mutex first_graphics, keys_mu;
        std::vector<uint64_t> made_keys;   // (each made pipeline's key, as play looks it up: predicted_keys_write)
    };
    Pre* pre = new Pre;
    pre->notes = std::move(notes), pre->predicted = std::move(predicted);
    for (const auto& n : pre->predicted) pre->by_program[n->prog].push_back(n.get());
    for (const auto& kv : pre->by_program) pre->keys.push_back(kv.first);
    auto& next = pre->next;
    auto& done = pre->done;
    auto& made = pre->made;
    auto& out_of_time = pre->out_of_time;
    // (longshot) No time budget by default: every predicted pipeline is built here, in the preparation, under its progress bar (the
    // start-up screen's and the builder's), not in play. RX_VK_PREDICT_S=<seconds> sets one: those not built by then are built in
    // play when first drawn. The budget (90 s) came when #1051 let the prediction find its programs again: ~28,000 pipelines, many
    // minutes before the game's first frame (20 with the CPU busy) with nothing on screen to say so, on half the CPUs below normal
    // priority. Now the bar counts them from the start (PrepareBar), closing the window stops them (prepare_stopped, kept for the
    // next start), and they take every CPU: nothing else runs before the game
    static const int budget_s = getenv("RX_VK_PREDICT_S") ? atoi(getenv("RX_VK_PREDICT_S")) : 0;
    const auto worker = [pre, t0] {
        ub_thread_off();   // (a background thread: see ub_thread_off)
        driver_cache_only = true;
        for (;;) {
            if (prepare_stopped() || pre->abandoned.load()) return;
            if (budget_s > 0 && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(budget_s)) {
                pre->out_of_time = true;
                return;
            }
            const size_t i = pre->next++;
            if (i >= pre->keys.size()) return;
            const auto& list = pre->by_program[pre->keys[i]];
            size_t counted = 0;
            // (each pipeline once, by the key play looks it up by (pipeline_key): the prediction's vertex classes tell apart the
            // exact topology and each stream's stride, which a pipeline takes as dynamic state, and a mesh program takes no vertex
            // layout at all, so several predictions can be the one pipeline. Over the whole key, not each record: a variant kept
            // twice is borrowed twice. The program's form (mesh, mesh fallback) goes with it: pipeline_key does not hold it)
            std::unordered_set<uint64_t> built;
            std::vector<uint64_t> made_keys;
            program_cache_borrow(pre->keys[i], [&](Program& p) {
                const BorrowTplGuard tpl_guard{p};
                ensure_layout(p);
                for (const PipeNote* n : list)
                    if (n->variant == p.variant && !pre->abandoned.load()) {   // (gone on without it: no more of its list)
                        // (a mesh fallback program's own topology: its donor's may be an ordinary draw's, pipeline_topology)
                        const VkPrimitiveTopology topo = pipeline_topology(p, (VkPrimitiveTopology)n->topo);
                        const Targets at = note_targets(*n);
                        if (!built.insert(mix(pipeline_key(p, n->s, at, topo), (uint64_t)p.mesh | (uint64_t)p.fallback << 1)).second) {
                            pre->same++, pre->done++, counted++;
                            continue;
                        }
                        // (the first graphics pipeline alone, the rest in parallel, as in precompile_run: after the library warm,
                        // NVIDIA's driver (621.14, RTX 4070 Ti Super) faulted when all the workers began theirs at once, and the
                        // start hung on the lock it held then. This runs before precompile_run, so its first pipeline is the first)
                        std::unique_lock first(pre->first_graphics, std::defer_lock);
                        if (!pre->graphics_begun.load()) {
                            first.lock();
                            if (pre->graphics_begun.load()) first.unlock();
                        }
                        const VkPipeline pl = build_graphics(p, n->s, at, topo);
                        pre->graphics_begun = true;
                        if (first.owns_lock()) first.unlock();
                        if (pl) vkDestroyPipeline(dev.device, pl, nullptr), pre->made++, made_keys.push_back(pipeline_key(p, n->s, at, topo));
                        pre->done++, counted++;   // (each pipeline as it finishes: the stall check below sees a slow program move)
                    }
            });
            if (!made_keys.empty()) {
                std::lock_guard lk(pre->keys_mu);
                pre->made_keys.insert(pre->made_keys.end(), made_keys.begin(), made_keys.end());
            }
            if (counted < list.size()) pre->done += list.size() - counted;   // (and the notes no kept variant answered)
        }
    };
    // (the driver's faults before this run's workers start: one in their first milliseconds counts as this run's, below)
    const int faults_before = driver_faults();
    std::vector<std::thread> threads;
    const unsigned cpus = usable_cpus();
    for (unsigned i = 0; i < std::min(cpus, 64u); i++) threads.emplace_back(worker);
    // (longshot) Nothing finished for this long, on any worker (each pipeline counts as it finishes): the run goes on, the stuck
    // workers left in the driver, the rest of the predicted pipelines built in play when first drawn. When:
    // - the driver faulted in this run (driver_faults: caught, and a driver can stop answering after one): wherever the run is;
    // - otherwise only once every program has been handed out, as precompile_run's guard: the last stragglers, never the bulk. A
    //   slow driver that still works can sit up to 30 s on one pipeline (#2107), and what is given up here is built in play, at the
    //   game's own start too, where no watchdog is; a real hang before then is the --prepare-shaders watchdog's (vk_main.cpp).
    // Before, it waited for ever. RX_VK_PREDICT_STALL_S=<s>, 0: wait for all
    static const int stall_s = getenv("RX_VK_PREDICT_STALL_S") ? atoi(getenv("RX_VK_PREDICT_STALL_S")) : 30;
    size_t last_done = 0;
    auto last_change = std::chrono::steady_clock::now();
    bool gone_on = false;
    auto log_at = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    const auto built0 = std::chrono::steady_clock::now();
    while (next.load() < pre->keys.size() + threads.size() && !prepare_stopped() && !out_of_time.load()) {
        if (progress) progress(done.load(), predicted_n);
        prepare_progress_log("predicted pipelines", done.load(), predicted_n, built0, log_at);
        Sleep(100);
        const auto now = std::chrono::steady_clock::now();
        if (done.load() != last_done) last_done = done.load(), last_change = now;
        else if (const bool faulted = driver_faults() > faults_before;
                 stall_s > 0 && (faulted || next.load() >= pre->keys.size()) && now - last_change > std::chrono::seconds(stall_s)) {
            pre->abandoned = true;
            gone_on = true;
            prepare_left_workers_note();
            logf("vk: predicted pipelines: %zu of %zu done, nothing finished for %d s (%s): the rest are built in play", done.load(),
                 predicted_n, stall_s, faulted ? "the driver faulted, and is stuck since" : "the last ones stuck in the driver");
            break;
        }
    }
    if (gone_on) {
        for (std::thread& t : threads) t.detach();
    } else {
        for (std::thread& t : threads) t.join();
    }
    if (progress) progress(gone_on ? predicted_n : done.load(), predicted_n);
    const double all_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    logf("vk: predicted %zu pipelines from %zu notes for %zu program variants no note names: %zu made, %zu the same pipeline as "
         "another, in %.1f s (%.1f s deciding them, %.1f s building them on %zu threads); left out as no draw could ask for them: %zu "
         "by their vertex input types, %zu by their colour output types (%zu program variants with none left; %zu notes whose own "
         "types do not fit; %zu took a less common layout or targets that fit)%s", predicted_n, notes_n, programs, made.load(),
         pre->same.load(), all_s, decide_s, all_s - decide_s, threads.size(), left_out.vertex_types, left_out.output_types,
         left_out.variants_unfit, left_out.notes_unfit, left_out.refit,
         gone_on ? " (gone on without the pipelines the driver did not finish)"
         : out_of_time.load() ? " (the time budget, RX_VK_PREDICT_S, ran out: the rest are built in play)"
         : prepare_stopped() ? " (stopped: the window was closed; the driver keeps what was built)" : "");
    if (!prepare_stopped() && !out_of_time.load() && !gone_on) {
        predicted_sample_write(pre->predicted);
        predicted_keys_write(pre->made_keys);
    }
    // (gone on: what is stuck is left to play, as the stall guard says; a start that does it again would only stall again)
    if (!prepare_stopped()) crash_markers::end(predict_pending_path());   // (closed: the close writes `began` back, not counted)
    driver_cache_log("after the prediction");
    if (!gone_on) delete pre;
}

// ---- (longshot) Whether the driver kept the predicted pipelines. predict_run builds them for the driver's own disk cache alone and
// lets them go: on a driver without one, or with one too small (Windows NVIDIA takes its size from the control panel), minutes of the
// preparation leave nothing, and nothing said so. A sample of them (longshot_pipelines.bin.predicted) is asked of the driver at the
// next start, without compiling, as play asks: "the driver kept N of M". Also the driver cache folder's size in the log ----
namespace {
bool predicted_this_run = false;   // (asked in the process that built them, the driver answers from memory: no check then)
std::string predicted_sample_path() { return pipe_notes_path() + ".predicted"; }
}
void predicted_sample_write(const std::vector<std::unique_ptr<PipeNote>>& predicted) {
    predicted_this_run = true;
    constexpr size_t kSample = 32;
    std::vector<PipeNote> pick;
    for (size_t i = 0; i < predicted.size() && pick.size() < kSample; i += std::max<size_t>(1, predicted.size() / kSample))
        pick.push_back(*predicted[i]);
    const std::string path = predicted_sample_path();
    if (FILE* f = fopen(path.c_str(), "wb")) {
        const uint64_t head[3] = {program_cache_stamp(), sizeof(PipeNote), pick.size()};
        const bool ok = fwrite(head, 8, 3, f) == 3 && fwrite(pick.data(), sizeof(PipeNote), pick.size(), f) == pick.size();
        if (fclose(f) != 0 || !ok) remove(path.c_str());
    }
}
// ---- (longshot) How often play meets a pipeline only the prediction made: longshot_pipelines.bin.predicted_keys holds the keys of
// the pipelines the last prediction built (sorted, as graphics_pipeline looks them up). A pipeline play makes that no note named and
// whose key is there is counted once, by how it was made: from the driver's cache (the prediction saved its compile), compiled
// (the driver did not keep it), or from the start's cache. The line "vk: predicted pipelines met in play" follows each play file
// saved, for the session so far. What decides whether the prediction's minutes in the preparation are worth it ----
namespace {
std::string predicted_keys_path() { return pipe_notes_path() + ".predicted_keys"; }
std::atomic<int64_t> predicted_met[4];   // (by UseCounters::made_how: 0 not made, 1 from the driver's cache, 2 the start's, 3 compiled)
}
void predicted_keys_write(std::vector<uint64_t> keys) {
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    const std::string path = predicted_keys_path();
    if (FILE* f = fopen(path.c_str(), "wb")) {
        const uint64_t head[2] = {program_cache_stamp(), keys.size()};
        const bool ok = fwrite(head, 8, 2, f) == 2 && fwrite(keys.data(), 8, keys.size(), f) == keys.size();
        if (fclose(f) != 0 || !ok) remove(path.c_str());
    }
}
/// Read the keys and retain whether the record was valid: a completed prediction can have zero keys.
bool predicted_keys_read(std::vector<uint64_t>& keys) {
    bool ok = false;
    if (FILE* f = fopen(predicted_keys_path().c_str(), "rb")) {
        uint64_t head[2]{};
        if (fread(head, 8, 2, f) == 2 && head[0] == program_cache_stamp() && head[1] <= (64u << 20) &&
            fseek(f, 0, SEEK_END) == 0 && ftell(f) == 16 + (long)head[1] * 8 && fseek(f, 16, SEEK_SET) == 0) {
            keys.resize((size_t)head[1]);
            ok = fread(keys.data(), 8, keys.size(), f) == keys.size();
        }
        fclose(f);
    }
    if (!ok) keys.clear();
    return ok;
}
bool predicted_complete() {
    std::vector<uint64_t> keys;
    return predicted_keys_read(keys);   // Read again: a preparation in this process may have just written it.
}
namespace {   // (declared in the anonymous namespace of graphics_pipeline and the play caches)
/// (read once, at the first pipeline play makes: a few hundred KB)
const std::vector<uint64_t>& predicted_keys() {
    static const std::vector<uint64_t> keys = [] {
        std::vector<uint64_t> k;
        predicted_keys_read(k);
        return k;
    }();
    return keys;
}
bool predicted_key(uint64_t key) {
    const std::vector<uint64_t>& k = predicted_keys();
    return std::binary_search(k.begin(), k.end(), key);
}
void predicted_use(int how) {
    predicted_met[how >= 0 && how < 4 ? how : 0]++;
}
void predicted_use_log() {
    const size_t known = predicted_keys().size();
    if (!known) return;
    logf("vk: predicted pipelines met in play (this session): %lld of the %zu the preparation predicted; %lld from the driver's cache, "
         "%lld compiled, %lld from the start's cache, %lld not made",
         (long long)(predicted_met[0] + predicted_met[1] + predicted_met[2] + predicted_met[3]), known, (long long)predicted_met[1].load(),
         (long long)predicted_met[3].load(), (long long)predicted_met[2].load(), (long long)predicted_met[0].load());
}
}  // namespace
/// The driver's shader cache folders this process uses (NVIDIA's, Mesa's; on Windows NVIDIA's, AMD's, Intel's), in bytes
uint64_t driver_cache_bytes(std::string* where) {
    namespace fs = std::filesystem;
    std::vector<fs::path> dirs;
    const auto env = [](const char* n) -> std::string { const char* v = getenv(n); return v ? v : ""; };
#ifdef _WIN32
    const std::string local = env("LOCALAPPDATA");
    if (!local.empty())
        for (const char* d : {"NVIDIA\\GLCache", "AMD\\VkCache", "Intel\\ShaderCache"}) dirs.push_back(fs::path(local) / d);
#else
    const std::string home = env("HOME"), xdg = env("XDG_CACHE_HOME");
    const fs::path cache = !xdg.empty() ? fs::path(xdg) : fs::path(home) / ".cache";
    dirs.push_back(!env("__GL_SHADER_DISK_CACHE_PATH").empty() ? fs::path(env("__GL_SHADER_DISK_CACHE_PATH")) / "GLCache"
                                                                  : cache / "nvidia" / "GLCache");
    dirs.push_back(!env("MESA_SHADER_CACHE_DIR").empty() ? fs::path(env("MESA_SHADER_CACHE_DIR")) : cache / "mesa_shader_cache_db");
#endif
    uint64_t total = 0;
    for (const fs::path& d : dirs) {
        std::error_code ec;
        if (!fs::is_directory(d, ec)) continue;
        uint64_t n = 0;
        for (auto it = fs::recursive_directory_iterator(d, fs::directory_options::skip_permission_denied, ec);
             !ec && it != fs::recursive_directory_iterator(); it.increment(ec))
            if (it->is_regular_file(ec)) n += it->file_size(ec);
        total += n;
        if (where) *where += (where->empty() ? "" : ", ") + d.string() + " " + std::to_string(n >> 20) + " MB";
    }
    return total;
}
void driver_cache_log(const char* when) {
    std::string where;
    const uint64_t n = driver_cache_bytes(&where);
    logf("vk: driver shader cache %s: %llu MB (%s)", when, (unsigned long long)(n >> 20), where.empty() ? "no folder found" : where.c_str());
}
/// (the start after a preparation, behind the game on a thread of its own) the sample asked of the driver, logged
void predicted_check() {
    if (predicted_this_run || env_on("RX_VK_NO_PREDICT_CHECK")) return;
    // (not in a --prepare-shaders run (vk_main.cpp prepare_only): it exits right after, and a detached thread still asking the
    // driver then would race the process's exit, its static destructors and the driver's teardown; the game's next start checks)
    if (env_on("LONGSHOT_PREPARE_ONLY")) return;
    // (asking without compiling, VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT, needs pipelineCreationCacheControl, as
    // the play caches' and the stage libraries' asks do: without it the flag is invalid and the "ask" would compile every one)
    if (!dev.vk13.pipelineCreationCacheControl) return;
    std::vector<PipeNote> sample;
    if (FILE* f = fopen(predicted_sample_path().c_str(), "rb")) {
        uint64_t head[3]{};
        if (fread(head, 8, 3, f) == 3 && head[0] == program_cache_stamp() && head[1] == sizeof(PipeNote) && head[2] <= 64) {
            sample.resize((size_t)head[2]);
            if (fread(sample.data(), sizeof(PipeNote), sample.size(), f) != sample.size()) sample.clear();
        }
        fclose(f);
    }
    if (sample.empty()) return;
    std::thread([sample] {
        ub_thread_off();   // (a background thread: see ub_thread_off)
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_IDLE);
        const auto t0 = std::chrono::steady_clock::now();
        VkPipelineCacheCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        VkPipelineCache scratch = VK_NULL_HANDLE;
        if (vkCreatePipelineCache(dev.device, &ci, nullptr, &scratch) != VK_SUCCESS) scratch = VK_NULL_HANDLE;
        driver_cache_only = true, driver_ask_cache = scratch;
        size_t asked = 0, kept = 0;
        for (const PipeNote& n : sample)
            program_cache_borrow(n.prog, [&](Program& p) {
                const BorrowTplGuard tpl_guard{p};
                if (p.variant != n.variant) return;
                ensure_layout(p);
                bool cold = false;
                const VkPipeline pl = build_graphics(p, n.s, note_targets(n), pipeline_topology(p, (VkPrimitiveTopology)n.topo), -1, &cold);
                asked++;
                if (pl) kept++, vkDestroyPipeline(dev.device, pl, nullptr);
            });
        driver_cache_only = false, driver_ask_cache = VK_NULL_HANDLE;
        if (scratch) vkDestroyPipelineCache(dev.device, scratch, nullptr);
        logf("vk: the driver's shader cache kept %zu of %zu predicted pipelines asked (a sample of the last preparation's, in %.0f ms)%s",
             kept, asked, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
             asked && !kept ? ": none, so the predicted pipelines are compiled when first drawn on this driver" : "");
    }).detach();
}

/// (longshot) Intel's one-at-a-time compute builds (serial_builds_on): a dispatch's pipeline is made first without the optimizer
/// (the Debug tab's Intel quick compute builds row, RX_VK_COMPUTE_QUICK_FIRST), then with it here, behind the builds queued
/// first. With the optimizer, Intel's compiler took 0.3 s to 6.5 min for each of 37 of the game's dispatches on a UHD Graphics
/// (i3-1115G4), 22 minutes on its one thread, each pass over the scene (its light, its exposure) left out until its turn: the
/// Deku Tree's dialogue drawn blown out. The dispatch binds this one once made; the first stays for the session, as a quick
/// graphics pipeline does (a recording may hold it)
void compute_optimize(Program& q) {
    VkComputePipelineCreateInfo ci = compute_pipeline_info(q, true);
    const auto t0 = std::chrono::steady_clock::now();
    VkPipeline made = VK_NULL_HANDLE;
    if (const VkResult r = cached_compute(&ci, &made); r != VK_SUCCESS || !made) {
        static std::atomic<int> told{0};
        if (told++ < 20)
            logf("vk: compute pipeline of %016llx: the optimized build was not made (%d); the one without the optimizer stays",
                 (unsigned long long)q.key, (int)r);
        return;
    }
    q.compute_optimized.store(made, std::memory_order_release);
    pcache_built_since_save++;
    st_pipelines++;
    const int64_t ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    static std::atomic<int> told{0};
    if (ms >= 200 || told++ < 20)
        logf("vk: compute pipeline of %016llx: optimized in %lld ms, bound from now on", (unsigned long long)q.key, (long long)ms);
}

void dispatch(VkCommandBuffer cmd, NvnState& s, uint32_t x, uint32_t y, uint32_t z, uint64_t indirect) {
    PROF(PROF_DISPATCH);
    DispatchClock dclock;
    s.grid[0] = indirect ? 1 : x, s.grid[1] = indirect ? 1 : y, s.grid[2] = indirect ? 1 : z;
    if (indirect) {   // (the program may read its grid from c0: the counts as the GPU will see them, best effort)
        uint32_t g[3] = {1, 1, 1};
        if (memory_read_as_submitted(indirect, g, 12)) s.grid[0] = g[0], s.grid[1] = g[1], s.grid[2] = g[2];
    }
    const uint8_t types[8]{};
    ProgramUse use(s.prog, s.has_prog, true);   // (the program's first dispatch, for the census: vk_programs.h)
    const Program* cp = program_for(s, ProgramKind::Compute, types);
    if (use.on) use.program(cp, cp && cp->ready.load(std::memory_order_acquire));
    dclock.t_prog = slow_dispatch_timing() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    // (a program still being translated is waited for, as a draw's is: a dispatch left out is work never done again.
    // MKW updates its terrain height clipmaps a region at a time as the camera moves, and makes its sky's tables
    // once; a skipped update left holes and flat patches in the terrain, garbage in the sky)
    if (cp && !cp->ready.load(std::memory_order_acquire)) {
        const auto t0 = std::chrono::steady_clock::now();
        jobs_wait(cp->ready);
        st_waits++;
        st_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    if (cp) stats_arm_on(cp->key);
    if (cp) order_watch_note(cp->key);   // (2026-11-21, RX_VK_ORDER_WATCH)
    {   // (PS5_Hookshot, diagnostics) RX_VK_LOG_PROG=<program key>: that compute program's dispatches, 200 of them: the frame, the
        // grid and where its first storage buffers are, for following a chain of passes from a scene's first frame
        static const uint64_t want = getenv("RX_VK_LOG_PROG") ? strtoull(getenv("RX_VK_LOG_PROG"), nullptr, 16) : 0;
        static std::atomic<int> told{0};
        // (RX_VK_LOG_PROGS_AT=<from>:<to>: every compute program's dispatches in those frames, 12000 lines)
        static const char* at = getenv("RX_VK_LOG_PROGS_AT");
        static const uint64_t at_from = at ? strtoull(at, nullptr, 10) : 0, at_to = at && strchr(at, ':') ? strtoull(strchr(at, ':') + 1, nullptr, 10) : 0;
        static std::atomic<int> told_all{0};
        if (at && cp && texture_frame_no() >= at_from && texture_frame_no() <= at_to && told_all++ < 12000)
            logf("vk: cs frame %llu prog %016llx grid %ux%ux%u%s ssbo0 %#llx ssbo3 %#llx", (unsigned long long)texture_frame_no(),
                 (unsigned long long)cp->key, s.grid[0], s.grid[1], s.grid[2], indirect ? " (indirect)" : "",
                 (unsigned long long)s.ssbo[5][0].addr, (unsigned long long)s.ssbo[5][3].addr);
        if (want && cp && cp->key == want && told++ < 200)
            logf("vk: prog %016llx frame %llu grid %ux%ux%u%s ready %d failed %d ssbo %#llx %#llx %#llx %#llx %#llx", (unsigned long long)want,
                 (unsigned long long)texture_frame_no(), s.grid[0], s.grid[1], s.grid[2], indirect ? " (indirect)" : "",
                 (int)cp->ready.load(), (int)cp->failed, (unsigned long long)s.ssbo[5][0].addr, (unsigned long long)s.ssbo[5][1].addr,
                 (unsigned long long)s.ssbo[5][2].addr, (unsigned long long)s.ssbo[5][3].addr, (unsigned long long)s.ssbo[5][4].addr);
    }
    if (!cp || cp->failed) {   // (longshot) the program's resources, once a control section: what a rejected dispatch reads/writes
        static std::mutex mu2;
        static std::unordered_set<uint64_t> seen2;
        const uint64_t id = s.prog.sd[0].control;
        std::lock_guard lk2(mu2);
        if (seen2.size() < 64 && seen2.insert(id).second) {
            char line[1400];
            int n = snprintf(line, sizeof line, "vk: rejected compute %016llx (control %#llx) grid %ux%ux%u:",
                             (unsigned long long)compute_code_key(s), (unsigned long long)id, s.grid[0], s.grid[1], s.grid[2]);
            auto desc = [&](const char* what, uint64_t h) {
                nvn_tex t;
                nvn_view v;
                bool hv = false;
                if (!h || !texture_of((int)(h & 0xFFFFF), &t, &v, &hv)) return;
                if (n < (int)sizeof line - 96)
                    n += snprintf(line + n, sizeof line - n, " %s %#llx %ux%ux%u fmt %#x;", what,
                                  (unsigned long long)t.gpu, t.d.width, t.d.height, t.d.depth, (unsigned)t.d.format);
            };
            for (int i = 0; i < 8; i++) desc("img", s.img[5][i]);
            for (int i = 0; i < 16; i++) desc("tex", s.tex[5][i]);
            for (int i = 0; i < 16; i++)
                if (s.ssbo[5][i].addr && n < (int)sizeof line - 64)
                    n += snprintf(line + n, sizeof line - n, " ssbo%d %#llx+%#llx;", i, (unsigned long long)s.ssbo[5][i].addr,
                                  (unsigned long long)s.ssbo[5][i].size);
            for (int i = 0; i < 8; i++)
                if (s.ubo[5][i].addr && n < (int)sizeof line - 64)
                    n += snprintf(line + n, sizeof line - n, " ubo%d %#llx+%#llx;", i, (unsigned long long)s.ubo[5][i].addr,
                                  (unsigned long long)s.ubo[5][i].size);
            logf("%s", line);
        }
    }
    if (cp && cp->failed) {   // (longshot) which programs' dispatches are left out, once each, with their grids
        static std::mutex mu;
        static std::unordered_set<uint64_t> seen;
        std::lock_guard lk(mu);
        if (seen.size() < 64 && seen.insert(cp->key).second)
            logf("vk: dispatches of program %016llx are left out (it did not translate): grid %ux%ux%u%s",
                 (unsigned long long)cp->key, s.grid[0], s.grid[1], s.grid[2], indirect ? " (indirect)" : "");
    }
    // (RX_VK_FORCE_UPSCALE_STUB=1, a test: every upscale network takes the fallback, as on a GPU where they do not translate. The
    // neon colours of issue 425/508 come from that path, and an NVIDIA PC never took it)
    // (=1: the networks other than gameplay's, which on AMD take this path; gameplay's has its stand-in there. =2: all)
    static const int force_stub = getenv("RX_VK_FORCE_UPSCALE_STUB") ? atoi(getenv("RX_VK_FORCE_UPSCALE_STUB")) : 0;
    const bool slow_network = cp && !cp->failed && !cp->stages.empty() &&
                              (movie_upscale_policy::use_linear(movie_upscale_mode(),
                                  movie_networks_slow.load(std::memory_order_relaxed), movie_keep_all_networks(),
                                  cp->stages[0].info.uses_cooperative_matrix, gameplay_network(cp->key)) ||
                               (force_stub && cp->stages[0].info.uses_cooperative_matrix &&
                                (force_stub >= 2 || !gameplay_network(cp->key))));
    if ((!cp || cp->failed || slow_network) && upscale_stub(cmd, s, compute_code_key(s))) {
        // (HUD1: a gameplay upscale's picture, as the dispatch below copies its own: frame generation's HUD-less frames)
        if (stub_picture) framegen_hud_before(cmd, stub_picture, 0);
        return void(st_dispatches++);
    }
    if (slow_network) SKIP_HERE();   // (an earlier pass of the network: the stub is its last pass)
    if (!cp || !cp->ready.load(std::memory_order_acquire) || cp->failed) SKIP_HERE();
    {   // (longshot, RX_VK_SKIP_PROG=<key prefix,...>: those programs' dispatches left out, for diagnosis)
        static const char* skip = getenv("RX_VK_SKIP_PROG");
        if (skip) {
            char hex[24];
            snprintf(hex, sizeof hex, "%016llx", (unsigned long long)cp->key);
            for (const char* q = skip; *q;) {
                const char* e = q;
                while (*e && *e != ',') e++;
                if (e > q && !strncmp(hex, q, (size_t)(e - q))) return;
                q = *e ? e + 1 : e;
            }
        }
    }
    dclock.key = cp->key;
    texture_watch_prog(cp->key);
    {   // (longshot, RX_VK_LOG_PUSH=<key prefix>: once, that program's push constants and the c0 words it reads)
        static const char* want = getenv("RX_VK_LOG_PUSH");
        static bool done;
        char hex[24];
        if (want && !done) snprintf(hex, sizeof hex, "%016llx", (unsigned long long)cp->key);   // (only with the switch: once per dispatch)
        if (want && !done && !strncmp(hex, want, strlen(want))) {
            done = true;
            char line[1600];
            int n = snprintf(line, sizeof line, "vk: program %s: %u bytes pushed; c0:", hex, s.cs_push_n);
            for (uint32_t off = 0; off < 0x100 && n < (int)sizeof line - 16; off += 4)
                n += snprintf(line + n, sizeof line - n, " %08x", driver_bank_word(s, 0, 5, off));
            logf("%s", line);
        }
    }
    Program& p = const_cast<Program&>(*cp);
    if (!p.layout) {
        ParLock lk;
        ensure_layout(p);
    }
    // (the compute pipeline is compiled on a worker, not here with the recording lock held: AMD's compiler took 15-23 s on the
    // culling programs, every recording thread stopped behind it and the screen stayed black after the opening (6950 XT, RX 6600,
    // 2026-11-08). The dispatch waits up to 50 ms for it, which covers NVIDIA's compiles; one still compiling after that is left
    // out until it is ready, as graphics draws are. RX_VK_COMPUTE_WAIT=1: waited for, as before)
    static const bool compute_wait = env_on("RX_VK_COMPUTE_WAIT");
    // (compute_pipeline is written by the build worker and the precompile's threads while dispatches read it: always atomically)
    const auto cpipe = [&p] { return __atomic_load_n(&(p.compute_pipeline), __ATOMIC_ACQUIRE); };
    if (use.on) use.pipeline(cpipe() != VK_NULL_HANDLE, false);
    if (!compute_wait && !cpipe() && !taau_key(p.key) && p.compute_state.load(std::memory_order_acquire) != 2) {
        int none = 0;
        // (a program read from the cache without its code, vk_progcache.cpp: its module made now, by the dispatch that starts its
        // pipeline. One whose code does not read is failed, and left out below. On Windows Intel the compiler's gate is only
        // tried for it (program_cache_complete_ask, IntelDriverGate): free, the module is made here and the pipeline asked of
        // the caches below, as on other GPUs; held by a worker's compile, both are left to the worker (on_worker) rather than
        // waited for here. Its code is looked at once the CAS is won, under the cache's lock: before that, a worker started by
        // another dispatch may be clearing it, complete_from)
        bool on_worker = false;
        const bool fresh = p.compute_state.compare_exchange_strong(none, 1) &&
                           (program_cache_complete_ask(p, &on_worker) || on_worker ||
                            (p.compute_state.store(2, std::memory_order_release), false));
        if (on_worker) intel_gate_busy();
        std::shared_ptr<std::atomic<uint8_t>> made_how;   // (on_worker: how the worker made it, for the census)
        if (fresh) {
            { ParLock lk; pcache_init(); }
            const Program* job = &p;
            // (issue 496: one at a time on Intel: serial_builds_on)
            static const bool serial = serial_builds_on();
            // (one the prepare left in our cache is only asked for here: it comes back at once. Queued, it waited for a worker
            // behind their graphics builds, and its dispatch was left out)
            const VkPipeline cached = on_worker ? VK_NULL_HANDLE : compute_pipeline_cached(p, true);
            if (on_worker) made_how = std::make_shared<std::atomic<uint8_t>>(0);
            auto build = [job, on_worker, made_how] {
                Program& q = const_cast<Program&>(*job);
                use_counters.made_how = 0;
                if (on_worker) {
                    if (!program_cache_complete(q)) {
                        q.failed = true;
                        q.compute_state.store(2, std::memory_order_release);
                        return;
                    }
                    if (const VkPipeline c = compute_pipeline_cached(q, true)) {
                        __atomic_store_n(&(q.compute_pipeline), c, __ATOMIC_RELEASE);   // (std::atomic_ref: not in the PS5 SDK's C++ library)
                        st_pipelines++;
                        // (from a cache: the play caches say which, create_cached; before play, the start's, as below)
                        made_how->store(use_counters.made_how ? use_counters.made_how : 2, std::memory_order_relaxed);
                        q.compute_state.store(2, std::memory_order_release);
                        return;
                    }
                }
                VkComputePipelineCreateInfo ci = compute_pipeline_info(q, true);
                // (longshot) on Intel's one-at-a-time builds, without the optimizer first: compute_optimize
                const bool quick = serial && intel_quick_compute() && !(ci.flags & VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT);
                if (quick) ci.flags |= VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT;
                const auto t0 = std::chrono::steady_clock::now();
                VkPipeline made = VK_NULL_HANDLE;
                if (const VkResult r = cached_compute(&ci, &made); r != VK_SUCCESS || !made) {
                    static std::atomic<int> told{0};
                    if (told++ < 20) logf("vk: compute pipeline of %016llx not made (%d)", (unsigned long long)q.key, (int)r);
                    q.failed = true;
                } else {
                    __atomic_store_n(&(q.compute_pipeline), made, __ATOMIC_RELEASE);   // (std::atomic_ref: not in the PS5 SDK's C++ library)
                    if (quick) jobs_push_serial([job] { compute_optimize(const_cast<Program&>(*job)); });
                }
                const int64_t ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
                if (ms >= 200)
                    logf("vk: compute pipeline of %016llx: SLOW compile, %lld ms (on a worker%s)", (unsigned long long)q.key, (long long)ms,
                         quick ? ", without the optimizer" : "");
                st_pipeline_us += ms * 1000;
                st_pipelines++;
                pcache_built_since_save++;
                if (made_how) made_how->store(use_counters.made_how ? use_counters.made_how : 3, std::memory_order_relaxed);
                q.compute_state.store(2, std::memory_order_release);
            };
            // (from a cache, or compiled on a worker; on_worker: as the worker made it, once it has, below)
            if (use.on) use.pipeline(false, true);
            if (use.on && !on_worker) use.pipeline_made(cached ? 2 : 3);
            if (cached) {
                __atomic_store_n(&(p.compute_pipeline), cached, __ATOMIC_RELEASE);   // (std::atomic_ref: not in the PS5 SDK's C++ library)
                st_pipelines++;
                p.compute_state.store(2, std::memory_order_release);
            } else {
                auto failed = [job]() noexcept {
                    Program& q = const_cast<Program&>(*job);
                    __atomic_store_n(&(q.compute_pipeline), VK_NULL_HANDLE, __ATOMIC_RELEASE);   // (std::atomic_ref: not in the PS5 SDK's C++ library)
                    q.failed = true;
                    q.compute_state.store(2, std::memory_order_release);
                };
                // (first: a dispatch is a pass over the scene (its light, its exposure), left out while it builds; the
                // mesh fallback's are a model each. Kokiri Forest's first dispatch on a UHD Graphics waited minutes behind them)
                if (serial) jobs_push_serial(std::move(build), failed, true);
                else jobs_push(std::move(build), true, nullptr, failed);
            }
        }
        // (only the dispatch that started the build waits: later ones while it still compiles are left out at once, not 50 ms
        // each, which stalled every frame by 50 ms per compute program still building)
        const auto t0 = std::chrono::steady_clock::now();
        while (fresh && p.compute_state.load(std::memory_order_acquire) != 2 &&
               std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(50))
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        if (use.on && made_how && p.compute_state.load(std::memory_order_acquire) == 2)
            use.pipeline_made(made_how->load(std::memory_order_relaxed));
        if (p.compute_state.load(std::memory_order_acquire) != 2) {
            static std::atomic<int> told{0};
            if (told++ < 40) logf_at(log_debug, "vk: dispatch of %016llx left out: its compute pipeline is still compiling", (unsigned long long)p.key);
            st_pending_skips++;
            use.skipped();
            return;
        }
        if (p.failed || !cpipe()) SKIP_HERE();
    }
    ParLock plk(!cpipe());
    if (!cpipe() && !taau_key(p.key)) {
        if (!program_cache_complete(p)) SKIP_HERE();   // (read without its code: see above)
        pcache_init();
        VkComputePipelineCreateInfo ci = compute_pipeline_info(p, true);   // (RX_VK_NOOPT=1, as for graphics pipelines above)
        const auto t0 = std::chrono::steady_clock::now();
        {   // (EvilOOT, 11-07: a freeze after Load was the driver's compiler on one compute pipeline, here, on the submit's thread)
            static std::atomic<int> told{0};
            if (told++ < 400) logf_at(log_trace, "vk: compute pipeline of %016llx: compiling", (unsigned long long)p.key);
        }
        VkPipeline built = VK_NULL_HANDLE;   // (published only once made: other threads read it meanwhile)
        if (const VkResult made = cached_compute(&ci, &built); made != VK_SUCCESS) {
            static std::atomic<int> told{0};
            if (told++ < 20) logf("vk: compute pipeline of %016llx not made (%d)", (unsigned long long)p.key, (int)made);
            p.failed = true;
            SKIP_HERE();
        }
        __atomic_store_n(&(p.compute_pipeline), built, __ATOMIC_RELEASE);   // (std::atomic_ref: not in the PS5 SDK's C++ library)
        {
            const int64_t ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
            if (ms >= 200) logf("vk: compute pipeline of %016llx: SLOW compile, %lld ms", (unsigned long long)p.key, (long long)ms);
        }
        st_pipeline_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
        st_pipelines++;
        pcache_built_since_save++;
    }
    if (plk.on) par_mutex().unlock(), plk.on = false;
    dclock.t_pipe = slow_dispatch_timing() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    end_pass(cmd);
    static const bool no_grid_patch = env_on("RX_VK_NO_GRID_PATCH");
    grid_patch_want = indirect && !no_grid_patch, grid_patch_at = UINT64_MAX;
    build_descriptors(s, p);
    for (const auto& ds : dw().depth_samples)   // (DS1: a dispatch samples depth read-only; none with the switch off)
        texture_transition_layout(cmd, ds.tex, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
    grid_patch_want = false;
    dclock.t_desc = slow_dispatch_timing() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (dump_on())
        logf("vk: dump-in %03d dispatch %ux%ux%u prog %016llx:%s", dump_seq(), x, y, z, (unsigned long long)p.key,
             dump_inputs().c_str());
    if (dump_on()) {   // (amd-fix, diagnosis) what a dispatch can reach: its storage and uniform buffers, its pointer table
        char line[1800];
        int n = snprintf(line, sizeof line, "vk: dump-reach %03d prog %016llx%s:", dump_seq(), (unsigned long long)p.key,
                         !p.stages.empty() && p.stages[0].info.stores_global_memory ? " (stores global)" : "");
        for (int i = 0; i < 16 && n < 1700; i++)
            if (s.ssbo[5][i].addr)
                n += snprintf(line + n, sizeof line - n, " sb%d %#llx+%#llx", i, (unsigned long long)s.ssbo[5][i].addr,
                              (unsigned long long)s.ssbo[5][i].size);
        for (int i = 0; i < 16 && n < 1700; i++)
            if (s.ubo[5][i].addr)
                n += snprintf(line + n, sizeof line - n, " ub%d %#llx+%#llx", i, (unsigned long long)s.ubo[5][i].addr,
                              (unsigned long long)s.ubo[5][i].size);
        if (!p.stages.empty()) {   // the translated program's own storage bindings: which constant-buffer word names each
            const auto& sd = p.stages[0].info.storage_buffers_descriptors;
            for (size_t i = 0; i < sd.size() && n < 1700; i++) {
                const uint32_t off = sd[i].cbuf_offset;
                const uint64_t a = stage_cbuf_word(s, p.stages[0], sd[i].cbuf_index, off) |
                                   (uint64_t)stage_cbuf_word(s, p.stages[0], sd[i].cbuf_index, off + 4) << 32;
                n += snprintf(line + n, sizeof line - n, " ssbo%zu=c%u+%#x%s%s->%#llx", i, sd[i].cbuf_index, off,
                              sd[i].is_written ? "w" : "", sd[i].count > 1 ? "[t]" : "", (unsigned long long)a);
            }
        }
        logf("%s", line);
    }
    // (dispatches after other work wait for it: the WebGPU renderer's dispatches were ordered the same way by
    // wgpu's own tracking, and MKW's compute chains read what the one before wrote)
    static const bool no_order = env_on("RX_VK_NO_DISPATCH_ORDER");
    if (work_since_barrier && !no_order) full_barrier(cmd, "barrier (dispatch)");
    work_since_barrier = true;
    {   // (HeyListen 33873659, from hookshot 53eb0441, pixl27; RX_VK_METER_ZERO=0 turns it off) OoT's exposure meter: 435a0138b9013040
        // and 592079442d7129da add a frame's sums into the first 16 bytes of their block, which the game reads and sets back to
        // zero. With the game ahead of the GPU its zeros reach the GPU late, or a write-back lands over them first and the old sums
        // come back: the next frame's are added on top (twice the light). Cleared here right before each program
        if (meter_zero_on() && (p.key == 0x435a0138b9013040ull || p.key == 0x592079442d7129daull) && meter_out.buffer &&
            meter_out.size >= 16 && !(meter_out.offset & 3)) {
            static std::atomic<int64_t> st_zeroed{0};
            full_barrier(cmd, "barrier (exposure sums cleared)");
            vkCmdFillBuffer(cmd, meter_out.buffer, meter_out.offset, 16, 0);
            full_barrier(cmd, "barrier (exposure sums cleared)");
            if (st_zeroed.fetch_add(1) % 4000 == 0)
                logf("vk: exposure sums cleared on the GPU before their programs: %lld so far (RX_VK_METER_ZERO)", (long long)st_zeroed.load());
        }
    }
    if (!p.stages.empty() && p.stages[0].info.uses_cooperative_matrix) {   // (the game's networks, once each: what they read and write)
        static std::mutex mu;
        static std::unordered_map<uint64_t, int> seen;
        std::lock_guard lk(mu);
        if (seen[p.key]++ == 0) {
            char line[900];
            int n = snprintf(line, sizeof line, "vk: network %016llx: dispatch %ux%ux%u, %zu textures %zu images:", (unsigned long long)p.key, x, y, z,
                             p.stages[0].info.texture_descriptors.size(), p.stages[0].info.image_descriptors.size());
            for (const Texture* t : draw_sampled())
                if (t && n < 860) n += snprintf(line + n, sizeof line - n, " %ux%ux%u/%u", t->width, t->height, t->depth, (unsigned)t->format);
            logf("%s", line);
        }
    }
    // (HUD1: a gameplay upscale's picture, copied for frame generation's HUD-less frames once it is written, whoever writes it)
    uint32_t picture_level = 0;
    Texture* const picture = upscale_picture(s, p, &picture_level);
    if (fsr3_stand_in(cmd, s, p)) return framegen_hud_before(cmd, picture, picture_level), void(st_dispatches++);
    if (temporal_stand_in(cmd, s, p)) return framegen_hud_before(cmd, picture, picture_level), void(st_dispatches++);
    if (taau_stand_in(cmd, s, p)) return framegen_hud_before(cmd, picture, picture_level), void(st_dispatches++);
    const VkPipeline pipe = cpipe();
    if (!pipe) SKIP_HERE();
    dump_ssbos(cmd, p, "before");
    if (!p.dispatched.load(std::memory_order_relaxed)) compute_variant_note(p.key, p.variant);   // (which variant: this install's own)
    if (!p.dispatched.exchange(true, std::memory_order_relaxed)) compute_note(p.key), state_record_compute(p.key);
    if (p.optimize_owed.load(std::memory_order_relaxed) && p.optimize_owed.exchange(false, std::memory_order_acq_rel)) {
        Program* q = &p;
        jobs_push_serial([q] { compute_optimize(*q); });
    }
    const VkPipeline optimized = p.compute_optimized.load(std::memory_order_acquire);   // (compute_optimize)
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, optimized ? optimized : pipe);
    push_constants_disturbed();
    if (!(draw_overhead_lean_mode ? bind_descriptors_lean : bind_descriptors)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p)) SKIP_HERE();
    push_constants(cmd, p, nullptr);
    gprof_begin(cmd);
    if (stats_frame_now()) {   // (EvilOOT, RX_VK_DRAW_STATS) the pointers this dispatch's small buffers hold
        const auto scan = [&](const nvn_p_bind_buf& b, uint64_t most) {
            if (!b.addr || !b.size) return;
            const uint64_t n = std::min<uint64_t>(b.size, most) & ~7ull;
            std::vector<uint64_t> w(n / 8);
            if (w.empty() || !memory_read_as_submitted(b.addr, w.data(), n)) return;
            std::lock_guard bl(stats_bind_mu);
            for (const uint64_t v : w)
                if (!(v & 3) && v >= (1ull << 32) && v < (1ull << 40) && host->gpu_guest(v) && stats_ptrs.size() < 400000)
                    stats_ptrs.push_back({p.key, b.addr, v});
        };
        for (const nvn_p_bind_buf& b : s.ssbo[5]) scan(b, 0x400);
        for (const nvn_p_bind_buf& b : s.ubo[5]) scan(b, 0x1000);
        {   // (second level) pointers inside the pointer table's regions that nothing this dispatch has covers
            const PointerEntry* e = pointer_table(s, 5);
            const auto covered = [&](uint64_t v) {
                for (const nvn_p_bind_buf& b : s.ssbo[5])
                    if (b.addr && v >= b.addr && v < b.addr + b.size) return true;
                for (int i = 0; i < 3; i++)
                    if (e[i].addr && v >= e[i].addr && v < e[i].addr + e[i].size) return true;
                return false;
            };
            for (int i = 0; i < 3; i++) {
                if (!e[i].addr || !e[i].size) continue;
                const uint64_t n = std::min<uint64_t>(e[i].size, 256u << 10) & ~7ull;
                std::vector<uint64_t> w(n / 8);
                if (w.empty() || !memory_read_as_submitted(e[i].addr, w.data(), n)) continue;
                uint32_t found = 0;
                std::lock_guard bl(stats_bind_mu);
                for (const uint64_t v : w)
                    if (!(v & 3) && v >= (1ull << 32) && v < (1ull << 40) && host->gpu_guest(v) && gpu_pool_end(v) && !covered(v) &&
                        found++ < 64 && stats_ptrs2.size() < 400000)
                        stats_ptrs2.push_back({p.key, e[i].addr, v});
            }
        }
        if (stats_prog_wanted(p.key)) stats_dump_stage(p.key, s, 5);   // (with each buffer's non-zero words)
    }
    if (stats_dir()) watch_note_sb(p.key, s);   // (RX_VK_WATCH_SB)
    {
        StatsQuery stats_query(cmd, p.key, indirect, x, y, z);   // (EvilOOT, RX_VK_DRAW_STATS)
        {   // (RX_VK_GPU_DUMP=1 with RX_VK_DRAW_STATS_PROGS: the wanted dispatches' storage buffers as the GPU holds them after)
            static const bool gpu_dump_on = env_on("RX_VK_GPU_DUMP");
            if (gpu_dump_on && stats_query.cmd && stats_prog_wanted(p.key)) stats_query.state = &s, stats_query.prog = p.key;
        }
        if (indirect) {
            BufferRef args = gpu_buffer_bind(indirect, 12, false);
            if (!args) SKIP_HERE();
            if (grid_patch_at != UINT64_MAX) {   // (PR 252) the grid as the GPU has it, into the program's c0 (the full barrier
                // above: the pass that wrote the arguments is done)
                const VkBufferCopy gc{args.offset, grid_patch_at, 12};
                vkCmdCopyBuffer(cmd, args.buffer, grid_patch_buf, 1, &gc);
                VkMemoryBarrier2 gb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                gb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT, gb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                gb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, gb.dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT;
                VkDependencyInfo gd{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                gd.memoryBarrierCount = 1, gd.pMemoryBarriers = &gb;
                vkCmdPipelineBarrier2(cmd, &gd);
                grid_patch_at = UINT64_MAX;
            }
            checkpoint(cmd, p, 'i');   // (a device lost's report names it: a grid read from GPU memory)
            if (dump_on() && dump_ssbo_wanted(p.key)) {   // (RX_VK_DUMP_SSBO: the grid as the GPU holds it, and where)
                char what[128];
                snprintf(what, sizeof what, "%03d prog %016llx indirect grid at %#llx", dump_seq(), (unsigned long long)p.key,
                         (unsigned long long)indirect);
                dump_buffer(cmd, args.buffer, args.offset, 12, what);
            }
            vkCmdDispatchIndirect(cmd, args.buffer, args.offset);
        } else {
            vkCmdDispatch(cmd, x, y, z);
        }
    }
    if (dump_on() && dump_ssbo_wanted(p.key)) dump_ssbos(cmd, p, "after");
    if (gprof_on()) {
        char label[96];
        snprintf(label, sizeof label, "dispatch %s prog %016llx", indirect ? "indirect" : "", (unsigned long long)p.key);
        gprof_end(cmd, label);
    }
    framegen_hud_before(cmd, picture, picture_level);   // (HUD1: the game's own network drew the gameplay upscale)
    st_dispatches++;
    if (pass_trace_on())
        trace_line("dispatch %ux%ux%u%s prog %016llx", x, y, z, indirect ? " indirect" : "", (unsigned long long)p.key);
    if (probe_on())
        for (size_t i = 0; i < dump_written().size(); i++) probe_image(cmd, dump_written()[i].tex, dump_written()[i].level, 0, p.key, 'd');
    if (dump_on())
        for (size_t i = 0; i < dump_written().size(); i++) {
            char what[64];
            snprintf(what, sizeof what, "dispatch %ux%ux%u prog %016llx img%zu", x, y, z, (unsigned long long)p.key, i);
            dump_image(cmd, dump_written()[i].tex, dump_written()[i].level, 0, what);
        }
}

// (longshot) In the parallel replay's dry pass, in stream order on the replay thread: the images this draw or dispatch
// writes marked as the GPU's (texture_written) before any worker runs. Workers record out of order, and that mark was
// made as each reached its draw: one ahead of it sampled a render target or compute output as never written and
// uploaded stale guest memory over it, an upload that runs after the earlier segment's work. Targets change address
// and size as the camera moves: flashes of a lit scene gone black or white in motion (22 per 1000 frames moving, 45
// against 2 with serial replay). RX_VK_NO_DRY_MARKS=1: as before
thread_local bool dry_last_valid = false;   // (dry_mark_written's last targets are this dry pass's)
void dry_marks_begin() {
    static const bool kept = env_on("RX_VK_DRY_LAST_KEPT");
    if (!kept) dry_last_valid = false;
}
void dry_mark_written(NvnState& s, bool compute, bool first) {
    static const bool off = env_on("RX_VK_NO_DRY_MARKS");
    if (off) return;
    if (!compute) {
        // (longshot) the targets as the draw before had them are skipped, within one dry pass only: `first` is the pass's first draw OR
        // dispatch, so when a command buffer began with a dispatch its first draw was compared with the last draw of the dry pass
        // before, a frame ago. With the camera still the game's targets come back at the same addresses, the state matched, and
        // a target made again since (its texture retired at the present between) went unmarked: the later segment uploaded
        // stale memory over it and the whole scene was black for a frame. dry_marks_begin() forgets the last targets at each
        // dry pass. RX_VK_DRY_LAST_KEPT=1: kept across passes, as before
        static thread_local decltype(s.rt) last;
        if (!first && dry_last_valid && !std::memcmp(&last, &s.rt, sizeof last)) return;
        dry_last_valid = true;
        std::memcpy((void*)&last, (const void*)&s.rt, sizeof last);
        const Targets at = targets(s);
        for (int i = 0; i < at.n; i++)
            if (at.color[i]) texture_written(at.color[i], "the dry pass (a draw's target)");
        if (at.depth) texture_written(at.depth, "the dry pass (a draw's depth)");
        return;
    }
    const uint8_t types[8]{};
    const Program* p = program_for(s, ProgramKind::Compute, types);
    if (!p || !p->ready.load(std::memory_order_acquire) || p->failed) return;
    for (const Stage& st : p->stages)
        for (const auto& d : st.info.image_descriptors) {
            if (!d.is_written) continue;
            const VkImageViewType vt = view_type(d.type);
            for (uint32_t k = 0; k < d.count; k++) {
                const uint32_t handle = handle_of(s, st, d, k);
                Texture* tex = nullptr;
                uint32_t level = 0;
                if (handle && texture_view_of(handle, vt, ViewUse::Storage, image_format(d.format), &tex, &level) && tex)
                    texture_written(tex, "the dry pass (a dispatch's storage image)");
            }
        }
}

/// (PR1) The new area's sweep (pr_area, above), on the replay thread at its next pipeline lookup. Not with parallel replay (other
/// threads' tables would hold what leaves), nor before the timeline gives a value past every recording made so far
void pipeline_sweep() {
    pr_sweep_req.store(false, std::memory_order_relaxed);
    const int keep = pr_keep();
    const uint32_t g = pr_area.load(std::memory_order_relaxed);
    if (!keep || g < (uint32_t)keep || par_active.load(std::memory_order_relaxed)) return;
    const uint64_t after = vk_retirement_value();
    if (!after) return;
    const size_t before = pipelines.size();
    std::vector<PrDead> out;
    std::unordered_set<const Program*> left;   // (PR2: the programs of what leaves)
    for (auto it = pipelines.begin(); it != pipelines.end();) {
        PipeEntry* e = it->second.get();
        const VkPipeline pl = e->pipeline.load(std::memory_order_acquire);
        if (!pl || e->job_open.load(std::memory_order_acquire) || !e->ready.load(std::memory_order_acquire) ||
            e->quick.load(std::memory_order_relaxed) == quick_pipe::kMaking || e->area.load(std::memory_order_relaxed) + (uint32_t)keep > g) {
            ++it;
            continue;
        }
        try {
            out.push_back({pl, after});
            if (const Program* pp = e->prog.load(std::memory_order_acquire)) left.insert(pp);
            if (pr_gone.size() < 400000) pr_gone.insert(it->first);
        } catch (const std::exception&) {
            break;
        }
        it = pipelines.erase(it);
    }
    if (out.empty()) return;
    // (PR2) a program none of whose pipelines is left: its modules, when it has them made again, are let go again once idle
    size_t programs_gone = 0;
    if (!left.empty()) {
        for (const auto& kv : pipelines)
            if (const Program* pp = kv.second->prog.load(std::memory_order_acquire)) left.erase(pp);
        for (const Program* pp : left) program_cache_pr_release(pp);
        programs_gone = left.size();
    }
    pr_let_go += (int64_t)out.size();
    pr_epoch.fetch_add(1, std::memory_order_acq_rel);
    {
        std::lock_guard lk(pr_dead_mu);
        pr_dead.insert(pr_dead.end(), out.begin(), out.end());
    }
    logf("vk: area %u: %zu pipelines not drawn in the last %d areas let go (%zu programs with none left), %zu kept (%lld let go so "
         "far, %lld of them drawn again and made again, %lld destroyed; RX_VK_PIPE_AREAS)", g, out.size(), keep, programs_gone,
         before - out.size(), (long long)pr_let_go,
         (long long)pr_again, (long long)pr_destroyed.load());
}
/// (PR1) Each present (vk_replay.cpp log_frame_stats): the area count (pr_area) and the let-go pipelines the GPU is done with
extern "C" int hos_oot_menu_pages(void);   // (host/oot_menu.c, MC1: the pause menu or a page opened from it)
void pipeline_area_present() {
    if (!pr_keep()) return;
    static int64_t last_draws = 0, quiet = 0, made_at = 0, check_in = 0;
    const int64_t d = st_draws - last_draws;
    last_draws = st_draws;
    // (2026-12-03, MC1: 106.log, the save files' list opened from the pause menu: its presents, under 250 draws, read as a load's black
    // frames, and the textures made again after it as an area's: "area 33 entered", 238 pipelines let go. A present in the pause menu or
    // a page opened from it is no part of a load. RX_VK_PIPE_AREAS_MENU=1: counted, as before)
    static const bool pr_menu = getenv("RX_VK_PIPE_AREAS_MENU") && atoi(getenv("RX_VK_PIPE_AREAS_MENU")) != 0;
    if (!pr_menu && hos_oot_menu_pages()) {
        quiet = 0;
    } else if (d < 250) {
        if (quiet++ == 0) made_at = (int64_t)texture_made();
    } else {
        if (quiet >= 8) check_in = 60;   // (after a load's black frames: told an area by the textures it makes)
        quiet = 0;
    }
    if (check_in > 0 && --check_in == 0) {
        const int64_t made = (int64_t)texture_made() - made_at;
        if (made >= 32) {
            const uint32_t g = pr_area.fetch_add(1, std::memory_order_acq_rel) + 1;
            pr_sweep_req.store(true, std::memory_order_release);
            logf("vk: area %u entered (%lld new textures since its load began)", g, (long long)made);
        }
    }
    std::vector<VkPipeline> done;
    {
        std::lock_guard lk(pr_dead_mu);
        if (pr_dead.empty()) return;
        const uint64_t completed = vk_timeline_completed();
        std::erase_if(pr_dead, [&](const PrDead& x) {
            if (x.after > completed) return false;
            done.push_back(x.pl);
            return true;
        });
    }
    for (VkPipeline pl : done) vkDestroyPipeline(dev.device, pl, nullptr);
    pr_destroyed += (int64_t)done.size();
}
void draw_stats(int64_t* draws, int64_t* skipped, int64_t* dispatches, int64_t* pipes) {
    *draws = st_draws, *skipped = st_skipped, *dispatches = st_dispatches, *pipes = st_pipelines.load();
}
void draw_stats2(int64_t* passes, int64_t* mesh, double* pipeline_ms) {
    *passes = st_passes, *mesh = st_mesh, *pipeline_ms = st_pipeline_us.load() / 1000.0;
}
void draw_stats3(int64_t* pending_skips, int64_t* waits, double* wait_ms) {
    *pending_skips = st_pending_skips, *waits = st_waits, *wait_ms = st_wait_ms;
}
bool draw_stats4(int64_t* links, double* link_ms, int64_t* lib_hits, int64_t* lib_cold, int64_t* lib_built, double* lib_build_ms) {
    *links = st_links.load(), *link_ms = st_link_us.load() / 1000.0, *lib_hits = st_lib_hits.load(), *lib_cold = st_lib_cold.load();
    *lib_built = st_lib_built.load(), *lib_build_ms = st_lib_build_us.load() / 1000.0;
    return gpl_wanted();
}
std::mutex rec_mu;
std::map<uint64_t, std::vector<std::string>> draw_records;   // texture frame -> its recorded draws
const std::vector<uint64_t>& record_progs() {
    static const std::vector<uint64_t> v = [] {
        std::vector<uint64_t> r;
        if (const char* e = getenv("RX_VK_FLASH_RECORD"))
            for (const char* q = e; *q;) {
                char* end;
                const uint64_t k = strtoull(q, &end, 16);
                if (end == q) break;
                r.push_back(k);
                q = *end ? end + 1 : end;
            }
        return r;
    }();
    return v;
}
// ---- (2026-11-21, the sky flash's fix) RX_VK_ARGS_HOLD (on: the cloud composite 8a8304edb7bdf4bf; =0 off; =<key>[,...] others) ----
// klog_75 (RX_VK_ARGS_WATCH): in play the composite's indirect arguments are set when the replay records the draw in ~99 % of
// frames; in the rest they are still 0 there and at the recording's hand-over to the GPU, and a game thread writes them a few ms
// later (by the present). 2,398 of 2,442 such hand-overs were the batch sent at once because the GPU was idle (Longshot #1993):
// the GPU ran the composite with a draw count of 0 and the clouds came out unlit for that frame. The console's GPU starts at the
// queue's flush, after the game's write. Here: a draw of a listed program whose arguments read 0 while they were set within the
// last 4 frames holds its batch from the idle send and the polls; at a wait, a present or the cap the hand-over waits at most
// RX_VK_ARGS_HOLD_US (default 2000) for the write, then goes. Where the composite has no clouds to draw (its arguments 0 for
// longer than 4 frames: inside, the forest) nothing is held.
namespace {
struct HoldEntry { uint64_t addr; int stage; };   // (stage 0 in its recording, 1 its recording submitted or held)
std::mutex hold_mu;
std::vector<HoldEntry> hold_list;
std::vector<std::pair<uint64_t, uint64_t>> hold_set_at;   // (program, the last frame its arguments read set)
struct { int64_t held, early, waited, timeouts, wait_ns; } hold_st;
std::atomic<bool> hold_any{false};
const std::vector<uint64_t>& hold_progs() {
    static const std::vector<uint64_t> v = [] {
        std::vector<uint64_t> k;
        const char* e = getenv("RX_VK_ARGS_HOLD");
        // (klog_76: it never engaged in Hyrule Field, where the arguments read 0 at the record nearly always, and the writer is
        // not known yet: off by default until RX_VK_ARGS_WATCH says who writes them. RX_VK_ARGS_HOLD=1: the composite)
        if (!e || !*e || !strcmp(e, "0")) return k;
        if (!strcmp(e, "1")) k.push_back(0x8a8304edb7bdf4bfull);
        else
            for (const char* q = e; *q;) {
                char* end;
                const uint64_t x = strtoull(q, &end, 16);
                if (end == q) break;
                k.push_back(x);
                q = *end ? end + 1 : end;
            }
        logf("vk: indirect draws of %zu program(s) whose arguments still read 0 wait for them before the GPU gets them "
             "(RX_VK_ARGS_HOLD=0: off)", k.size());
        return k;
    }();
    return v;
}
bool hold_zero(uint64_t addr) {
    uint32_t w[5]{};
    if (!host->gpu_read(addr, w, sizeof w)) return false;   // (unreadable: nothing to wait for)
    return !(w[0] | w[1] | w[2] | w[3] | w[4]);
}
} // namespace
void args_hold_draw(uint64_t prog, uint64_t addr) {
    const auto& v = hold_progs();
    if (v.empty() || !addr || std::find(v.begin(), v.end(), prog) == v.end()) return;
    const uint64_t frame = texture_frame_no();
    std::lock_guard lk(hold_mu);
    auto it = std::find_if(hold_set_at.begin(), hold_set_at.end(), [&](const auto& e) { return e.first == prog; });
    if (it == hold_set_at.end()) hold_set_at.push_back({prog, 0}), it = hold_set_at.end() - 1;
    if (!hold_zero(addr)) {
        it->second = frame;
        return;
    }
    if (!it->second || frame - it->second > 4 || hold_list.size() >= 16) return;
    hold_list.push_back({addr, 0});
    hold_any.store(true, std::memory_order_release);
    hold_st.held++;
}
void args_hold_closed() {
    if (!hold_any.load(std::memory_order_acquire)) return;
    std::lock_guard lk(hold_mu);
    for (HoldEntry& h : hold_list)
        if (h.stage == 0) h.stage = 1;
}
/// Whether what is about to go to the GPU holds a listed draw whose arguments still read 0 (the written ones drop out)
bool args_hold_blocks() {
    if (!hold_any.load(std::memory_order_acquire)) return false;
    std::lock_guard lk(hold_mu);
    bool any = false;
    for (size_t i = 0; i < hold_list.size();) {
        if (hold_list[i].stage == 1 && !hold_zero(hold_list[i].addr)) {
            hold_st.early++;
            hold_list.erase(hold_list.begin() + (ptrdiff_t)i);
            continue;
        }
        any |= hold_list[i].stage == 1;
        i++;
    }
    if (hold_list.empty()) hold_any.store(false, std::memory_order_release);
    return any;
}
/// A hand-over that must go (a wait, a present, the cap): at most RX_VK_ARGS_HOLD_US for the write first, then what was held is let go
void args_hold_handover() {
    if (!hold_any.load(std::memory_order_acquire)) return;
    static const int64_t us = getenv("RX_VK_ARGS_HOLD_US") ? atoll(getenv("RX_VK_ARGS_HOLD_US")) : 2000;
    if (args_hold_blocks() && us > 0) {
        const auto t0 = std::chrono::steady_clock::now();
        bool still = true;
        while (still && std::chrono::steady_clock::now() - t0 < std::chrono::microseconds(us)) {
            for (int i = 0; i < 64; i++) __builtin_ia32_pause();
            still = args_hold_blocks();
        }
        std::lock_guard lk(hold_mu);
        hold_st.waited++, hold_st.timeouts += still;
        hold_st.wait_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    }
    std::lock_guard lk(hold_mu);
    hold_list.erase(std::remove_if(hold_list.begin(), hold_list.end(), [](const HoldEntry& h) { return h.stage == 1; }), hold_list.end());
    if (hold_list.empty()) hold_any.store(false, std::memory_order_release);
    static int64_t told_at = 0;
    if (hold_st.held >= told_at + 100) {
        told_at = hold_st.held;
        logf("vk: args hold: %lld draws whose arguments read 0 held from an idle GPU's send; %lld written before they went, %lld "
             "hand-overs waited (%.2f ms each), %lld still 0 after RX_VK_ARGS_HOLD_US", (long long)hold_st.held,
             (long long)hold_st.early, (long long)hold_st.waited, hold_st.waited ? hold_st.wait_ns / 1e6 / hold_st.waited : 0.0,
             (long long)hold_st.timeouts);
    }
}
// ---- (2026-11-21, the sky flash) RX_VK_ARGS_WATCH=<program key>[,...] (8a8304edb7bdf4bf: the cloud composite) ----
// The listed programs' indirect draws read their size from guest memory when the GPU runs them. Read here as the CPU sees them:
// at the record, at the recording's hand-over to the GPU (vkQueueSubmit2, and why), and then at each present until they read set
// (8 presents at most), with whether the GPU had finished that recording by then. klog_76: in Hyrule Field looking at the sky 95 %
// read 0 at the record AND at the present, so the first version (one look at the present) could not say who writes them. Set while
// the GPU has not finished the recording: a CPU writer (late). Set only once the GPU has: the GPU writes them (a culling pass).
namespace {
struct ArgsWatch {
    uint64_t prog, addr, frame, value;
    uint32_t at_rec[5], at_hand[5];
    int stage;    // 0 in its recording, 1 its recording submitted (held in a batch or not), 2 handed to the GPU
    int reason;   // (the hand-over's: vk_replay.cpp's flush reasons, -1 a submit without batching)
    bool idle;    // (the batch went because the GPU was idle)
    int presents; // (presents looked at since its hand-over)
};
std::mutex args_mu;
std::vector<ArgsWatch> args_list;
struct { int64_t draws, set_rec, zero_hand, zero_hand_idle, cpu_late, gpu_wrote, never; int64_t at_present[9]; } args_st;
const std::vector<uint64_t>& args_progs() {
    static const std::vector<uint64_t> v = [] {
        std::vector<uint64_t> k;
        for (const char* q = getenv("RX_VK_ARGS_WATCH"); q && *q;) {
            char* e;
            const uint64_t x = strtoull(q, &e, 16);
            if (e == q) break;
            k.push_back(x);
            q = *e ? e + 1 : e;
        }
        if (!k.empty()) logf("vk: RX_VK_ARGS_WATCH: the indirect arguments of %zu program(s) read at the record, the hand-over to "
                             "the GPU and the presents after it", k.size());
        return k;
    }();
    return v;
}
bool args_zero(const uint32_t* w) { return !(w[0] | w[1] | w[2] | w[3] | w[4]); }
} // namespace
void args_watch_draw(uint64_t prog, uint64_t addr) {
    const auto& v = args_progs();
    if (v.empty() || !addr || std::find(v.begin(), v.end(), prog) == v.end()) return;
    ArgsWatch a{};
    a.prog = prog, a.addr = addr, a.frame = texture_frame_no(), a.reason = -2, a.value = rec_value;
    host->gpu_read(addr, a.at_rec, sizeof a.at_rec);
    std::lock_guard lk(args_mu);
    if (args_list.size() < 256) args_list.push_back(a);
}
bool args_watch_any() { return !args_progs().empty(); }
void args_watch_closed() {   // (a recording ended and was submitted or held: what was recorded is in it)
    if (args_progs().empty()) return;
    std::lock_guard lk(args_mu);
    for (ArgsWatch& a : args_list)
        if (a.stage == 0) a.stage = 1;
}
void args_watch_handed(int reason, bool idle) {   // (vkQueueSubmit2 of what was submitted or held)
    if (args_progs().empty()) return;
    std::lock_guard lk(args_mu);
    for (ArgsWatch& a : args_list)
        if (a.stage == 1) {
            a.stage = 2, a.reason = reason, a.idle = idle;
            host->gpu_read(a.addr, a.at_hand, sizeof a.at_hand);
        }
}
void args_watch_present(const char* const* reason_names, int reasons, uint64_t completed) {
    if (args_progs().empty()) return;
    std::lock_guard lk(args_mu);
    size_t keep = 0;
    for (size_t i = 0; i < args_list.size(); i++) {
        ArgsWatch& a = args_list[i];
        if (a.stage != 2) { args_list[keep++] = a; continue; }
        a.presents++;
        uint32_t now[5]{};
        host->gpu_read(a.addr, now, sizeof now);
        const bool set_rec = !args_zero(a.at_rec), zh = args_zero(a.at_hand), zn = args_zero(now);
        if (!set_rec && zn && a.presents < 8) { args_list[keep++] = a; continue; }   // (looked at again at the next present)
        const bool gpu_done = completed >= a.value;
        args_st.draws++;
        if (set_rec) args_st.set_rec++;
        else {
            if (zh) args_st.zero_hand++, args_st.zero_hand_idle += a.idle;
            if (zn) args_st.never++;
            else if (gpu_done) args_st.gpu_wrote++;
            else args_st.cpu_late++;
            if (!zn) args_st.at_present[std::min(a.presents, 8)]++;
        }
        const char* why = a.reason == -1 ? "submit" : a.reason >= 0 && a.reason < reasons ? reason_names[a.reason] : "?";
        static int told = 0, told_cpu = 0;
        const bool cpu = !set_rec && !zn && !gpu_done;
        if ((!set_rec && told < 60) || (cpu && told_cpu < 100)) {
            told++, told_cpu += cpu;
            logf("vk: args watch: %016llx frame %llu at %#llx: record %u %u %u %d %u; hand-over (%s%s) %u %u %u %d %u; %s %u presents "
                 "later (frame %llu): %u %u %u %d %u, the GPU %s that recording", (unsigned long long)a.prog,
                 (unsigned long long)a.frame, (unsigned long long)a.addr, a.at_rec[0], a.at_rec[1], a.at_rec[2], (int)a.at_rec[3],
                 a.at_rec[4], why, a.idle ? ", GPU idle" : "", a.at_hand[0], a.at_hand[1], a.at_hand[2], (int)a.at_hand[3],
                 a.at_hand[4], zn ? "still 0" : "set", a.presents, (unsigned long long)texture_frame_no(), now[0], now[1], now[2],
                 (int)now[3], now[4], gpu_done ? "had finished" : "had NOT finished");
        }
        if (args_st.draws % 300 == 0)
            logf("vk: args watch: %lld draws: %lld set at the record; of the rest %lld still 0 at the hand-over (%lld on an idle GPU); "
                 "set later by the CPU (the GPU not done with the recording) %lld, set once the GPU was done %lld (a GPU writer), "
                 "never in 8 presents %lld; set at present 1/2/3/4+: %lld/%lld/%lld/%lld",
                 (long long)args_st.draws, (long long)args_st.set_rec, (long long)args_st.zero_hand, (long long)args_st.zero_hand_idle,
                 (long long)args_st.cpu_late, (long long)args_st.gpu_wrote, (long long)args_st.never, (long long)args_st.at_present[1],
                 (long long)args_st.at_present[2], (long long)args_st.at_present[3],
                 (long long)(args_st.at_present[4] + args_st.at_present[5] + args_st.at_present[6] + args_st.at_present[7] +
                             args_st.at_present[8]));
    }
    args_list.resize(keep);
}
void record_draw(const NvnState& s, const Program& p, const DrawArgs& d, const Targets& at) {
    char line[1024];
    int n = snprintf(line, sizeof line, "prog %016llx count %d first %d inst %d bv %d bi %d idx %d ibuf %#llx ind %#llx/%#llx",
                     (unsigned long long)p.key, d.count, d.first, d.instances, d.base_vertex, d.base_instance,
                     (int)d.indexed, (unsigned long long)d.ibuf, (unsigned long long)d.indirect,
                     (unsigned long long)d.count_addr);
    n += snprintf(line + n, sizeof line - n, " target %ux%u n%d samples %d c0 %d depth %d vp %g %g %g %g scissor %d %d %d %d", at.width, at.height, at.n,
                  (int)at.samples, (int)at.color_format[0], (int)at.depth_format, s.viewport[0][0], s.viewport[0][1], s.viewport[0][2], s.viewport[0][3],
                  s.scissor[0], s.scissor[1], s.scissor[2], s.scissor[3]);
    n += snprintf(line + n, sizeof line - n, "%s", program_textures(s, p).c_str());
    if (d.indirect) {   // (what the GPU will take the draw's size from)
        uint32_t w[5]{};
        if (host->gpu_read(d.indirect, w, sizeof w))
            n += snprintf(line + n, sizeof line - n, " args %u %u %u %d %u", w[0], w[1], w[2], (int)w[3], w[4]);
    }
    for (const Stage& st : p.stages) {   // (each stage's uniform buffers: address, size, a hash of the first 512 bytes)
        const int ns = std::clamp(st.nvn_stage, 0, kNvnStages - 1);
        for (int i = 0; i < 16 && n < 900; i++) {
            const nvn_p_bind_buf& u = s.ubo[ns][i];
            if (!u.addr || !(i + 3 < Shader::Info::MAX_CBUFS && st.info.constant_buffer_used_sizes[i + 3])) continue;
            uint8_t b[512];
            const uint64_t k = std::min<uint64_t>(sizeof b, u.size ? u.size : sizeof b);
            uint64_t h = 1469598103934665603ull;
            if (host->gpu_read(u.addr, b, k))
                for (uint64_t j = 0; j < k; j++) h = (h ^ b[j]) * 1099511628211ull;
            n += snprintf(line + n, sizeof line - n, " s%d.c%d %#llx+%#llx h%016llx", ns, i + 3, (unsigned long long)u.addr,
                          (unsigned long long)u.size, (unsigned long long)h);
        }
    }
    {
        static std::atomic<int> told{0};
        if (told++ < 300) logf("vk: record: %s", line);
    }
    // (RX_VK_RECORD_FLOATS=<words>: the fragment stage's first uniform buffer as floats, each draw, one line: which constant does what)
    static const int words = getenv("RX_VK_RECORD_FLOATS") ? atoi(getenv("RX_VK_RECORD_FLOATS")) : 0;
    if (words > 0) {
        const nvn_p_bind_buf& u = s.ubo[1][0];
        std::vector<float> f((size_t)std::min(words, 128));
        if (u.addr && host->gpu_read(u.addr, f.data(), f.size() * 4)) {
            std::string o = "vk: floats " + std::to_string(texture_frame_no());
            char b[24];
            for (const float v : f) snprintf(b, sizeof b, " %.4g", v), o += b;
            logf("%s", o.c_str());
        }
    }
    // (2026-11-23, the Kakariko hang: 7417455821baf4f9's fragment loop runs min(ssbo0[cell], c6@452) + 1 times) each stage's
    // storage buffers as the draw's banks name them: address, size, and over their first 64 KB the largest word, the largest
    // signed word and how many words are over 4096; RX_VK_RECORD_WORD=<stage>:<cbuf>:<byte offset>[,...] also logs those
    // bank words (stage 0 vertex, 1 fragment). Only for RX_VK_FLASH_RECORD's programs, so no cost anywhere else
    std::string extra;
    {
        char b[256];
        for (const Stage& st : p.stages) {
            const auto& sbs = st.info.storage_buffers_descriptors;
            for (size_t j = 0; j < sbs.size() && j < 4; j++) {
                const auto& sd = sbs[j];
                const uint64_t base = stage_cbuf_word(s, st, sd.cbuf_index, sd.cbuf_offset) |
                                      (uint64_t)stage_cbuf_word(s, st, sd.cbuf_index, sd.cbuf_offset + 4) << 32;
                const uint32_t size = stage_cbuf_word(s, st, sd.cbuf_index, sd.cbuf_offset + 8);
                uint32_t mx = 0, big = 0, words_read = 0;
                int32_t smx = INT32_MIN;
                if (base && size) {
                    static thread_local std::vector<uint32_t> w;
                    w.assign(std::min<uint32_t>(size, 65536) / 4, 0);
                    if (!w.empty() && host->gpu_read(base, w.data(), w.size() * 4)) {
                        words_read = (uint32_t)w.size();
                        for (const uint32_t v : w) mx = std::max(mx, v), smx = std::max(smx, (int32_t)v), big += v > 4096;
                    }
                }
                snprintf(b, sizeof b, " s%d.ssbo%zu c%u@%#x %#llx+%#x words %u max %u smax %d over4096 %u", st.nvn_stage, j,
                         (unsigned)sd.cbuf_index, (unsigned)sd.cbuf_offset, (unsigned long long)base, size, words_read, mx, smx, big);
                extra += b;
            }
        }
        if (const char* e = getenv("RX_VK_RECORD_WORD"))
            for (const char* q = e; *q;) {
                int stage = -1;
                unsigned cb = 0, off = 0;
                if (sscanf(q, "%d:%u:%u", &stage, &cb, &off) == 3)
                    for (const Stage& st : p.stages)
                        if (st.nvn_stage == stage) {
                            const uint32_t v = stage_cbuf_word(s, st, cb, off);
                            float fv;
                            memcpy(&fv, &v, 4);
                            snprintf(b, sizeof b, " s%d.c%u@%u=%u (%d, %g)", stage, cb, off, v, (int32_t)v, (double)fv);
                            extra += b;
                        }
                while (*q && *q != ',') q++;
                if (*q) q++;
            }
    }
    std::lock_guard lk(rec_mu);
    const uint64_t f = texture_frame_no();
    draw_records[f].push_back(line);
    if (!extra.empty()) draw_records[f].push_back("  buffers:" + extra);
    {   // (2026-11-24, the market tree hang, e38fe3f7f7659776: the draw's fixed-function state, which no other line shows. Only for
        // RX_VK_FLASH_RECORD's programs, as above)
        char b[1400];
        int m = snprintf(b, sizeof b, "  state: blend_en %#x logic %u alpha_func %u chmask %#x blend0 %u/%u/%u %u/%u/%u ms en %u samples %u a2c %u "
                         "raster %u cov_mod %u cull %u front %u mode %u offset_en %u poly_offset %g %g %g depth test %u write %u func %u stencil %u "
                         "sf %u/%u ops %u/%u/%u %u/%u/%u masks %#x/%#x ref %u range %g..%g clamp %u discard %u restart %u/%#x",
                         (unsigned)s.color.blend_en, (unsigned)s.color.logic_op, (unsigned)s.color.alpha_func, s.chmask.mask,
                         (unsigned)s.blend[0].src_rgb, (unsigned)s.blend[0].dst_rgb, (unsigned)s.blend[0].eq_rgb, (unsigned)s.blend[0].src_a,
                         (unsigned)s.blend[0].dst_a, (unsigned)s.blend[0].eq_a, s.ms.enable, s.ms.samples, s.ms.a2c, s.ms.raster_samples,
                         s.ms.cov_mod, (unsigned)s.poly.cull, (unsigned)s.poly.front, (unsigned)s.poly.mode, (unsigned)s.poly.offset_en,
                         s.poly_offset[0], s.poly_offset[1], s.poly_offset[2], (unsigned)s.ds.dt, (unsigned)s.ds.dw, (unsigned)s.ds.df,
                         (unsigned)s.ds.st, (unsigned)s.ds.sf_f, (unsigned)s.ds.sf_b, (unsigned)s.ds.fail_f, (unsigned)s.ds.zfail_f,
                         (unsigned)s.ds.zpass_f, (unsigned)s.ds.fail_b, (unsigned)s.ds.zfail_b, (unsigned)s.ds.zpass_b, s.stencil_mask[0],
                         s.stencil_value_mask[0], s.stencil_ref[0], s.depth_near, s.depth_far, (unsigned)s.depth_clamp, (unsigned)s.raster_discard,
                         (unsigned)s.restart, s.restart_index);
        for (int i = 0; i < s.nvattr && i < 16 && m < 900; i++)
            m += snprintf(b + m, sizeof b - m, " va%d %#x", i, s.vattr[i]);
        for (int i = 0; i < 4 && m < 960; i++)
            if (s.vbuf[i].address)
                m += snprintf(b + m, sizeof b - m, " vb%d %#llx+%#llx/%u", i, (unsigned long long)s.vbuf[i].address,
                              (unsigned long long)s.vbuf[i].size, s.vstream[i].stride);
        if (d.indexed && d.ibuf && d.count > 0 && d.count <= 65536 && m < 990) {   // (the indices' range: what the vertex fetch reads)
            const int isz = d.itype == 0 ? 1 : d.itype == 1 ? 2 : 4;
            static thread_local std::vector<uint8_t> ib;
            ib.assign((size_t)d.count * isz, 0);
            if (host->gpu_read(d.ibuf + (uint64_t)d.first * isz, ib.data(), ib.size())) {
                uint32_t lo = UINT32_MAX, hi = 0;
                for (int i = 0; i < d.count; i++) {
                    uint32_t v = isz == 1 ? ib[i] : isz == 2 ? (uint32_t)ib[2 * i] | ib[2 * i + 1] << 8
                                                             : (uint32_t)ib[4 * i] | ib[4 * i + 1] << 8 | ib[4 * i + 2] << 16 | (uint32_t)ib[4 * i + 3] << 24;
                    lo = std::min(lo, v), hi = std::max(hi, v);
                }
                m += snprintf(b + m, sizeof b - m, " prim %d itype %d indices %u..%u", d.prim, d.itype, lo, hi);
                // (RS2: the vertices those indices reach, stream 0: an RGBA16F attribute's NaN/Inf count and largest magnitude (the
                // tree's position), an RGBA8UI attribute's largest 4th byte (its matrix index), and the vertex stage's c7 bank as floats)
                const uint32_t stride = s.vstream[0].stride;
                const uint64_t first_v = (uint64_t)((int64_t)lo + d.base_vertex), nv = (uint64_t)hi - lo + 1;
                if (lo <= hi && stride && stride <= 256 && nv <= 65536 && s.vbuf[0].address) {
                    static thread_local std::vector<uint8_t> vb;
                    vb.assign(nv * stride, 0);
                    const bool in = (first_v + nv) * stride <= s.vbuf[0].size;
                    if (host->gpu_read(s.vbuf[0].address + first_v * stride, vb.data(), vb.size())) {
                        for (int a = 0; a < s.nvattr && a < 16 && m < 1000; a++) {
                            const uint32_t fmt = s.vattr[a] & 0xff, off = (s.vattr[a] >> 8) & 0x7ffff, stream = s.vattr[a] >> 27;
                            if (stream != 0 || off + 8 > stride) continue;
                            if (fmt == 0x29) {   // RGBA16F
                                uint32_t bad = 0;
                                float big = 0;
                                for (uint64_t v = 0; v < nv; v++)
                                    for (int c = 0; c < 4; c++) {
                                        const uint16_t h = (uint16_t)(vb[v * stride + off + 2 * c] | vb[v * stride + off + 2 * c + 1] << 8);
                                        if ((h & 0x7c00) == 0x7c00) { bad++; continue; }
                                        const int e = (h >> 10) & 0x1f;
                                        const float mag = e ? std::ldexp(1.0f + (h & 0x3ff) / 1024.0f, e - 15) : std::ldexp((h & 0x3ff) / 1024.0f, -14);
                                        big = std::max(big, mag);
                                    }
                                m += snprintf(b + m, sizeof b - m, " va%d f16 naninf %u max %g", a, bad, big);
                            } else if (fmt == 0x27) {   // RGBA8UI
                                uint32_t mx = 0;
                                for (uint64_t v = 0; v < nv; v++) mx = std::max<uint32_t>(mx, vb[v * stride + off + 3]);
                                m += snprintf(b + m, sizeof b - m, " va%d u8w max %u", a, mx);
                            }
                        }
                        m += snprintf(b + m, sizeof b - m, " verts %llu..%llu %s", (unsigned long long)first_v,
                                      (unsigned long long)(first_v + nv - 1), in ? "in vb0" : "PAST vb0");
                    }
                }
                const nvn_p_bind_buf& u7 = s.ubo[0][4];   // (c7 of the vertex stage)
                if (u7.addr && m < 1000) {
                    static thread_local std::vector<float> fw;
                    fw.assign(std::min<uint64_t>(u7.size ? u7.size : 4096, 65536) / 4, 0.0f);
                    if (!fw.empty() && host->gpu_read(u7.addr, fw.data(), fw.size() * 4)) {
                        uint32_t bad = 0;
                        float big = 0;
                        for (const float x : fw) {
                            if (!std::isfinite(x)) bad++;
                            else big = std::max(big, std::fabs(x));
                        }
                        m += snprintf(b + m, sizeof b - m, " c7 %#llx+%#llx naninf %u max %g", (unsigned long long)u7.addr,
                                      (unsigned long long)u7.size, bad, big);
                    }
                }
            }
        }
        draw_records[f].push_back(b);
    }
    while (draw_records.size() > 6) draw_records.erase(draw_records.begin());
}
void pass_traces_log(uint64_t lo, uint64_t hi) {
    std::lock_guard lk(trace_mu);
    for (uint64_t f = lo; f <= hi; f++) {
        auto it = pass_traces.find(f);
        if (it == pass_traces.end()) continue;
        std::vector<std::pair<uint64_t, std::string>> v = it->second;
        std::stable_sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        logf("vk: passes of frame %llu (%zu):", (unsigned long long)f, v.size());
        for (const auto& [key, l] : v) logf("vk:   [%llu] %s", (unsigned long long)(key >> 24), l.c_str());
    }
}
void draw_records_log(uint64_t lo, uint64_t hi) {
    std::lock_guard lk(rec_mu);
    for (uint64_t f = lo; f <= hi; f++) {
        auto it = draw_records.find(f);
        if (it == draw_records.end()) continue;
        logf("vk: draws of frame %llu (%zu):", (unsigned long long)f, it->second.size());
        for (const std::string& l : it->second) logf("vk:   %s", l.c_str());
    }
}
int64_t draw_desc_reused() {
    return st_desc_reused;
}
void draw_ring_kept(int64_t* views, int64_t* sets) { *views = st_view_kept, *sets = st_desc_kept; }
int64_t draw_slotgen_saves() {   // (Descriptor reuse: of those, what the global registrations' generation check would have rebuilt)
    return st_desc_slotgen_saves;
}

void pipeline_cache_play() {
    play_cache_begin();
    programs_play_begin();   // (the census: what is made from here on is made in play)
#ifdef __linux__
    // (longshot) On Linux with <= 20 GB of RAM (the Steam Deck's 16 GB shared memory and 16 GB PCs) or when memory pressure is
    // already active (or RX_VK_DROP_MODULES=1), the VkShaderModules of ready programs whose pipelines were built in precompile_run
    // (~37,000 modules, ~1.5-1.8 GB of uncompressed SPIR-V in the driver's heap) have done their work once precompile_run finishes.
    // Any graphics program whose noted pipelines were built remakes its module from longshot_programs.bin
    // (program_cache_complete_graphics) if play ever builds a new state variant; programs without a built graphics pipeline (not
    // noted by program_cache_note_built) keep their vertex and fragment modules so in-play pipeline builds do not read the disk.
    // 32-64 GB Linux desktops keep their modules by default so new pipeline variants in play never touch the disk.
    // RX_VK_KEEP_MODULES=1 (or RX_VK_DROP_MODULES=0) keeps all
    if (!env_on("LONGSHOT_PREPARE_ONLY") && !prepare_left_workers()) {
        uint64_t avail_bytes = 0, swap_free_bytes = 0, total_bytes = 0;
        bool has_swap = true;
        uint64_t over = 0;
        if (linux_pressure::read_meminfo(&avail_bytes, &swap_free_bytes, nullptr, &total_bytes, &has_swap)) {
            over = linux_pressure::shortfall(avail_bytes, swap_free_bytes,
                                             linux_pressure::avail_reserve(getenv("RX_VK_AVAIL_RESERVE_MB")),
                                             linux_pressure::commit_reserve(getenv("RX_VK_COMMIT_RESERVE_MB")),
                                             has_swap);
        }
        size_t dropped_modules = 0;
        if (linux_pressure::should_drop_modules(total_bytes, over, getenv("RX_VK_KEEP_MODULES"), getenv("RX_VK_DROP_MODULES"))) {
            dropped_modules = program_cache_drop_modules();
            if (dropped_modules)
                logf("vk: programs: %zu shader modules let go after the precompile (RX_VK_KEEP_MODULES=1 keeps them)",
                     dropped_modules);
        }
#if defined(__GLIBC__)
        if (dropped_modules) malloc_trim(0);
#endif
    }
#endif
}

// ---- (longshot) What the programs' loader asks of the pipelines (vk_pipelines.h) ----
bool precompile_covers_notes() {
    uint64_t rec[2] = {0, 0};
    FILE* f = fopen(precompile_built_path().c_str(), "rb");
    if (!f) return false;
    const bool ok = fread(rec, 8, 2, f) == 2 && rec[0] == program_cache_stamp();
    fclose(f);
    return ok;
}
/// (DC1, 2026-11-25) Whether this start is about to prepare: translate (no record, or the shader list's size or time not the
/// record's), take in a shipped pipeline list not marked as prepared, or build notes the pipeline cache was not marked as holding.
/// Asked by vk_main.cpp before the instance, when the driver reads whether to keep its own disk cache. Files only, and never the
/// program cache's stamp: that one reads the device's features and is kept from its first call, so asked before the device it would
/// be wrong for the whole run. A start this misses (a new translator alone) prepares with the driver's cache on, as before
bool driver_cache_off_for_prepare = false;   // (DC1: vk_main.cpp sets it before the instance)
bool preparation_ahead() {
    PreparedFor had;
    if (prepared_read(prepared_path(), &had) < 2) return true;
    uint64_t size = 0;
    int64_t when = 0;
    if (seed_file_id(seed_path(), &size, &when) && (size != had.seed_size || when != had.seed_time)) return true;
    {
        std::error_code ec;
        const std::filesystem::path list(state_list_path("longshot_pipeline_states_shipped.bin"));
        const auto list_size = std::filesystem::file_size(list, ec);
        if (!ec) {
            uint64_t kept[4] = {0, 0, 0, 0};
            FILE* f = fopen(cache_path("longshot_shipped_prepared.bin").c_str(), "rb");
            const bool read = f && fread(kept, 8, 4, f) == 4;
            if (f) fclose(f);
            if (!read || kept[1] != (uint64_t)list_size) return true;   // (the same size, another time: a build's copy, most likely)
        }
    }
    if (FILE* f = fopen(pipe_notes_path().c_str(), "rb")) {
        fclose(f);
        if (FILE* b = fopen(precompile_built_path().c_str(), "rb")) fclose(b);
        else return true;
        // (PK1: the pack asked for and not there yet: this start builds it, see pcache_init)
        if (pack::on()) {
            if (FILE* x = fopen(cache_path("longshot_vk_pipelines.pack.idx").c_str(), "rb")) fclose(x);
            else return true;
        }
    }
    return false;
}
std::string pipe_notes_file() { return pipe_notes_path(); }
std::vector<NoteRef> pipe_notes_refs() {
    std::vector<NoteRef> refs;
    notes_flush();   // (NB1)
    FILE* f = fopen(pipe_notes_path().c_str(), "rb");
    if (!f) return refs;
    uint64_t head[2] = {0, 0};
    if (fread(head, 8, 2, f) == 2 && head[0] == program_cache_stamp() && head[1] == sizeof(PipeNote)) {
        // (what a reference needs lies in two places of a note: its first words, and the vertex formats inside its state)
        constexpr size_t kFront = offsetof(PipeNote, s);
        constexpr size_t kVattr = offsetof(PipeNote, s) + offsetof(NvnState, vattr);
        static_assert(kFront >= 24 + 5 * 4 + 8 * 4, "a note's first words: its keys, targets and formats");
        std::unordered_set<uint64_t> seen;
#ifdef __PROSPERO__
        // (longshot) The same two places of each note, with pread on a few threads: three seeks and reads a note through the C
        // library, one after the other, were 12 s of every start for 38,942 notes, the CPU idle. The notes' order is kept
        _fseeki64(f, 0, SEEK_END);
        const int64_t whole = _ftelli64(f);
        const size_t count = whole > 16 ? (size_t)((whole - 16) / (int64_t)sizeof(PipeNote)) : 0;   // (whole records alone)
        std::vector<NoteRef> found(count);
        std::vector<uint8_t> good(count, 0);
        std::atomic<size_t> next{0};
        std::atomic<bool> read_failed{false};
        const int fd = fileno(f);
        const auto read_at = [fd](void* dst, size_t n, int64_t at) {
            for (size_t got = 0; got < n;) {
                const ssize_t r = ::pread(fd, (uint8_t*)dst + got, n - got, (off_t)(at + (int64_t)got));
                if (r < 0 && errno == EINTR) continue;
                if (r <= 0) return false;
                got += (size_t)r;
            }
            return true;
        };
        const auto reader = [&] {
            const std::unique_ptr<PipeNote> probe = std::make_unique<PipeNote>();   // (its first words alone are filled in)
            for (size_t from; (from = next.fetch_add(128)) < count;) {
                for (size_t i = from; i < std::min(from + 128, count); i++) {
                    const int64_t at = 16 + (int64_t)i * (int64_t)sizeof(PipeNote);
                    NoteRef& r = found[i];
                    if (!read_at((void*)probe.get(), kFront, at) || !read_at(r.vattr, sizeof r.vattr, at + (int64_t)kVattr)) {
                        read_failed = true;
                        return;
                    }
                    if (!targets_ok(probe->n, probe->samples, probe->topo) ||
                        !formats_ok(probe->n, probe->color_format, probe->has_depth, probe->depth_format))
                        continue;
                    r.key = probe->key, r.prog = probe->prog, r.variant = probe->variant, r.at = at;
                    note_color_types(*probe, r.color_types);
                    good[i] = 1;
                }
                load_progress(0, 250, std::min(from + 128, count), count);
            }
        };
        {
            std::vector<std::thread> threads;
            for (unsigned i = 1; i < std::min(usable_cpus(), 8u); i++) threads.emplace_back(reader);
            reader();
            for (std::thread& t : threads) t.join();
        }
        if (!read_failed) {
            refs.reserve(count);
            for (size_t i = 0; i < count; i++)
                if (good[i] && seen.insert(found[i].key).second) refs.push_back(found[i]);
            fclose(f);
            return refs;
        }
        logf("vk: the notes did not read on several threads: one after the other, as before");
        seen.clear();
#endif
        uint8_t front[kFront];
        PipeNote probe{};   // (only its targets are filled in, for note_color_types)
        for (int64_t at = 16;; at += (int64_t)sizeof(PipeNote)) {
            NoteRef r;
            if (_fseeki64(f, at, SEEK_SET) || fread(front, 1, kFront, f) != kFront) break;
            if (_fseeki64(f, at + (int64_t)kVattr, SEEK_SET) || fread(r.vattr, 4, 16, f) != 16) break;
            if (_fseeki64(f, at + (int64_t)sizeof(PipeNote) - 1, SEEK_SET) || fgetc(f) == EOF) break;   // (a whole record)
            std::memcpy((void*)&probe, front, kFront);
            if (!targets_ok(probe.n, probe.samples, probe.topo) ||
                !formats_ok(probe.n, probe.color_format, probe.has_depth, probe.depth_format))
                continue;
            r.key = probe.key, r.prog = probe.prog, r.variant = probe.variant, r.at = at;
            note_color_types(probe, r.color_types);
            if (seen.insert(r.key).second) refs.push_back(r);
        }
    }
    fclose(f);
    return refs;
}
bool pipe_note_at(FILE* f, int64_t at, PipeNote* out) {
    return f && _fseeki64(f, at, SEEK_SET) == 0 && fread((void*)out, sizeof(PipeNote), 1, f) == 1 && note_sane(*out);
}
VkPipeline pipeline_from_caches(const Program& p, const PipeNote& n, bool* cold) {
    ask_start_first = true;
    *cold = false;
    const VkPipeline pl = build_graphics(p, n.s, note_targets(n), (VkPrimitiveTopology)n.topo, -1, cold);
    ask_start_first = false;
    return pl;
}
VkPipeline compute_pipeline_from_caches(const Program& p) {
    ask_start_first = true;
    const VkPipeline pl = compute_pipeline_cached(p, true);
    ask_start_first = false;
    return pl;
}
VkPipeline compute_pipeline_by_module_id(const Program& p, const uint8_t* id, uint32_t size) {
    if (!dev.vk13.pipelineCreationCacheControl || !size) return VK_NULL_HANDLE;
    VkComputePipelineCreateInfo ci = compute_pipeline_info(p, true);
    // (VK_EXT_shader_module_identifier: no module, its identifier in the stage; only ever without compiling, which is all
    // the driver can do with an identifier: it answers from its cache or says a compile would be needed)
    VkPipelineShaderStageModuleIdentifierCreateInfoEXT by{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT};
    by.identifierSize = size, by.pIdentifier = id;
    by.pNext = ci.stage.pNext, ci.stage.pNext = &by, ci.stage.module = VK_NULL_HANDLE;
    ci.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
    VkPipeline pl = VK_NULL_HANDLE;
    ask_start_first = true;
    const bool made = cached_compute(&ci, &pl) == VK_SUCCESS;
    ask_start_first = false;
    return made ? pl : VK_NULL_HANDLE;
}
void pipeline_defer(uint64_t key) {   // (longshot #1564)
    std::lock_guard lk(kept_ready_mu);
    kept_ready.try_emplace(key, KeptPipe{VK_NULL_HANDLE, nullptr});
    kept_ready_n.store(kept_ready.size(), std::memory_order_release);
}
bool pipeline_keep_ready(uint64_t key, VkPipeline pl, const Program* prog) {
    if (!pl) return false;
    {
        std::lock_guard lk(kept_ready_mu);
        const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
        auto [it, inserted] = kept_ready.try_emplace(key, KeptPipe{pl, prog, now});
        if (inserted || !it->second.pl) {
            it->second = KeptPipe{pl, prog, now};
            kept_ready_n.store(kept_ready.size(), std::memory_order_release);
            return true;
        }
    }
    vkDestroyPipeline(dev.device, pl, nullptr);
    return false;
}
/// (KR1, 2026-11-25) The kept-ready pipelines no draw has taken in RX_VK_KEPT_READY_S seconds (0, the default: kept for good, as before)
/// (36.log with 120: free memory median 1,522 MB against 1,083, but the let-go ones a draw asked for again were made on the replay
/// thread, 12.7 ms a frame on average and up to 124, against 0.3: hitches to a few fps and slower transitions. Off until those
/// are made off the replay thread)
/// are let go, and their keys left as the loader's deferred ones: a draw that asks later takes the deferred path, which asks the
/// caches without compiling (with the pipeline pack, that program's part: a hit in memory, a millisecond or two) instead of the
/// worker's build. With the shipped pipeline list the load at a program's create call keeps every noted state of it ready, most of
/// them never drawn by this player: 10,450-10,650 kept against ~3,800 before the list (24, 31, 33.log), the memory the textures
/// then went without (33.log: free median 1,090 MB, textures made at 128 texels). Called once a present (status_tick), looks
/// every 10 s
/// (KR2, 2026-11-26) RX_VK_KEPT_READY_PRESSURE_MB=<MB> (0, off, by default until a console run): while the console has less than
/// that free, every 2 s, the kept-ready pipelines no draw has taken for RX_VK_KEPT_READY_MIN_S (60) are let go, the longest kept
/// first, at most RX_VK_KEPT_READY_BATCH (1000) a time. Not timed like KR1: only under pressure, and a freed one a draw asks for
/// again is built on a worker (kr_freed, graphics_pipeline): a draw that may be left out is left out a frame or two meanwhile, one
/// that writes memory waits as for any new pipeline. Destroyed at once: a kept-ready pipeline was never bound (a draw takes it
/// out of the map before it records with it)
void kept_ready_pressure() {
#ifdef __PROSPERO__
    // (252.log: at 1280, dipping to 1277 MB evicted 11,377 of 12,162 pre-warmed pipelines, causing 656 mid-play rebuilds
    // including Link's wet-water and turn pipelines; 960 keeps pre-warmed pipelines resident during healthy 1.0-1.5 GB play
    // while still releasing unused ones well above HOS_PS5_TEX_RESERVE_MB=768 / HOS_PS5_MEM_LOW_MB=384. 0: off)
    static const uint64_t line = (uint64_t)(getenv("RX_VK_KEPT_READY_PRESSURE_MB") ? std::max(0, atoi(getenv("RX_VK_KEPT_READY_PRESSURE_MB"))) : 960) << 20;
    if (!line || !kept_ready_n.load(std::memory_order_relaxed)) return;
    static const int64_t min_s = getenv("RX_VK_KEPT_READY_MIN_S") ? std::max(0, atoi(getenv("RX_VK_KEPT_READY_MIN_S"))) : 60;
    // (2026-12-02, KR_PACE) 128 every 250 ms instead of 1000 every 2 s: same ~512/s release rate, 8x smaller per-frame spike
    static const size_t batch = getenv("RX_VK_KEPT_READY_BATCH") ? (size_t)std::max(1, atoi(getenv("RX_VK_KEPT_READY_BATCH"))) : 128;
    const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    static int64_t next = 0, told_at = 0;
    static int64_t freed_all = 0, passes = 0;
    if (now < next) return;
    next = now + 250'000'000ll;
    const uint64_t room = hos_ps5_direct_room();
    if (now - told_at > 60'000'000'000ll && freed_all) {   // (a minute's summary while it has let go of any)
        told_at = now;
        logf("vk: kept-ready pipelines let go under %llu MB free: %lld in %lld passes, %lld of them asked for again by a draw (built "
             "on a worker), %zu kept now, %llu MB free (RX_VK_KEPT_READY_PRESSURE_MB)", (unsigned long long)(line >> 20),
             (long long)freed_all, (long long)passes, (long long)kr_asked_again.load(), kept_ready_n.load(),
             (unsigned long long)(room >> 20));
    }
    if (room >= line) return;
    std::vector<std::pair<int64_t, uint64_t>> old;   // (when kept, key)
    std::vector<VkPipeline> gone;
    size_t left = 0;
    {
        std::lock_guard lk(kept_ready_mu);
        for (const auto& [key, k] : kept_ready)
            if (k.pl && now - k.made > min_s * 1'000'000'000ll) old.push_back({k.made, key});
        std::sort(old.begin(), old.end());
        if (old.size() > batch) old.resize(batch);
        for (const auto& [made, key] : old) {
            const auto it = kept_ready.find(key);
            gone.push_back(it->second.pl);
            kept_ready.erase(it);
            kr_freed.insert(key);
        }
        kept_ready_n.store(kept_ready.size(), std::memory_order_release);
        kr_freed_n.store(kr_freed.size(), std::memory_order_release);
        left = kept_ready.size();
    }
    {
        rec::DeadSafe safe;   // (KR_PACE: kept-ready pipelines were never bound; no recorder-thread drain needed)
        for (const VkPipeline pl : gone) vkDestroyPipeline(dev.device, pl, nullptr);
    }
    if (gone.empty()) return;
    freed_all += (int64_t)gone.size(), passes++;
    static int told;
    if (told++ < 30)
        logf("vk: %llu MB free, under %llu: %zu kept-ready pipelines no draw took in %llds let go, %lld in all, %zu still kept "
             "(RX_VK_KEPT_READY_PRESSURE_MB)", (unsigned long long)(room >> 20), (unsigned long long)(line >> 20), gone.size(),
             (long long)min_s, (long long)freed_all, left);
#endif
}
void kept_ready_sweep() {
    kept_ready_pressure();   // (KR2)
    static const int64_t age_s = getenv("RX_VK_KEPT_READY_S") ? std::max(0, atoi(getenv("RX_VK_KEPT_READY_S"))) : 0;   // (off by default: 36.log, the rebuilds on the replay thread hitched)
    if (!age_s || !kept_ready_n.load(std::memory_order_relaxed)) return;
    const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    static int64_t next = 0;
    if (now < next) return;
    next = now + 10'000'000'000ll;
    std::vector<VkPipeline> gone;
    size_t left = 0;
    {
        std::lock_guard lk(kept_ready_mu);
        for (auto& [key, k] : kept_ready) {
            if (!k.pl) continue;
            if (now - k.made > age_s * 1'000'000'000ll) gone.push_back(k.pl), k.pl = VK_NULL_HANDLE;   // (deferred from now on)
            else left++;
        }
    }
    {
        rec::DeadSafe safe;   // (KR_PACE: kept-ready pipelines were never bound; no recorder-thread drain needed)
        for (const VkPipeline pl : gone) vkDestroyPipeline(dev.device, pl, nullptr);
    }
    static int64_t total = 0;
    total += (int64_t)gone.size();
    if (!gone.empty())
        logf("vk: kept-ready pipelines no draw took in %llds let go: %zu now, %lld in all, %zu still kept (RX_VK_KEPT_READY_S)",
             (long long)age_s, gone.size(), (long long)total, left);
}
std::string load_fallback_path() {
    const std::string notes = pipe_notes_path();
    return notes.substr(0, notes.find_last_of("\\/") + 1) + "longshot_load_start.txt";
}
void program_layout(Program& p) { ensure_layout(p); }
std::vector<std::pair<uint64_t, uint64_t>> compute_variants_learned() { return compute_variants_read(); }
void pipeline_cache_close() {
    try {   // (with the fetch lock on, bounded: a build stuck in the driver costs the play file, not the close)
        if (play_cache.load()) play_cache_save(kFetchQueueMs);
    } catch (const std::exception& e) {
        logf("vk: pipeline cache save failed: %s", e.what());
    }
}
/// What play made since the last save, into a play file now (vk_fsr4.cpp: its tuned layers, minutes to build the first time,
/// kept even when the game does not close normally)
void pipeline_cache_save_play() {
    try {
        if (play_cache.load()) play_cache_save();
    } catch (const std::exception& e) {
        logf("vk: pipeline cache save failed: %s", e.what());
    }
}
/// (PS5 heap report, host/ps5/heap_prof.c) the start's pipeline cache as the driver holds it now, and the pipelines held
void pipeline_cache_report() {
    size_t start = 0;
    if (pcache && vkGetPipelineCacheData(dev.device, pcache, &start, nullptr) != VK_SUCCESS) start = 0;
    logf("vk: heap report: the start's pipeline cache %zu KB in the driver, %lld pipelines made, %zu kept ready",
         start >> 10, (long long)st_pipelines.load(), kept_ready_n.load());
    void lazy_modules_report();   // (vk_progcache.cpp)
    lazy_modules_report();
    void program_records_report();   // (PC1, vk_progcache.cpp)
    program_records_report();
}

// (longshot) a save put off for builds under way, owed to the serial builds' thread (pipeline_cache_between_builds), and
// that thread's save there
std::atomic<bool> pcache_save_owed{false};
thread_local bool pcache_save_between = false;
/// (longshot) Intel's compute builds are one at a time (jobs_push_serial), and its compiler took 30 s to 6.5 minutes on some of
/// the game's compute programs on a UHD Graphics: one build or another was under way the whole of a 15-minute run, the queued
/// fetch's 10 s never found a moment without one, and every save in play was put off. Nothing play built was kept, and the next
/// start built it all again (each start read the same 182 KB). Between two of the serial thread's builds, the save runs there:
/// no compute build is under way, and the graphics builds it queues behind take milliseconds
void pipeline_cache_between_builds() {
    if (!pcache_save_owed.exchange(false)) return;
    pcache_save_between = true;
    struct Done { ~Done() { pcache_save_between = false; } } done;
    pipeline_cache_save(false);
}
void pipeline_cache_save(bool force) {
    using Outcome = precompile_save::Outcome;
    pcache_save_outcome = {};
    const bool between = pcache_save_between;
    if (!pcache) pcache_save_outcome.what = Outcome::kNoCache;
    else if (pcache_no_save) pcache_save_outcome.what = Outcome::kOff;
    if (!pcache || pcache_no_save || (!force && !between && pcache_built_since_save < 32)) return;
    const int64_t built = pcache_built_since_save.exchange(0);
    // (on a thread of its own unless forced, at exit: ~100 MB fetched and written took the replay thread 100+ ms at
    // each scene change; the cache is internally synchronized, pipelines go on being built meanwhile)
    static std::atomic<bool> busy{false};
    if (busy.exchange(true)) {
        if (between) {   // (a background save under way: owed again, for after the next build)
            pcache_built_since_save += built;
            pcache_save_owed = true;
            return;
        }
        if (!force) return;
        while (busy.load()) Sleep(1);   // (the one under way, then this one)
        busy = true;
    }
    auto save = [force, between, built] {
        struct Done { ~Done() { busy = false; } } done;
        // (Intel: no build under way while the caches' data is fetched, PcacheFetch, the lock held around each fetch alone. A
        // forced save waits for the builds; the background one polls, and is put off when builds ran throughout; after
        // kFetchPutOffs of those in a row it queues for kFetchQueueMs, so a stretch of back-to-back builds cannot put it off for good.
        // Put off, it is owed to the serial builds' thread, which queues for it between two of its builds)
        static std::atomic<int> put_off{0};
        const bool queue = force || between || put_off.load() >= kFetchPutOffs;
        const int wait_ms = force ? -1 : queue ? kFetchQueueMs : kFetchPollMs;
        bool had = true;
        auto fetch = [&](size_t* n, void* data) {
            PcacheFetch lock(wait_ms, queue);
            had = lock.held();
            return had && vkGetPipelineCacheData(dev.device, pcache, n, data) == VK_SUCCESS;
        };
        try {
            size_t n = 0;
            // (the size last read or written: nothing new, not fetched nor written again; see pcache_saved_size)
            // (in play only once it has grown by a good deal: what play makes is in the play files, and the little pcache still
            // grows by there (a stage library the driver's own cache answered, copied into it) had it written whole at every
            // save all the same, 2.4 GB 25 times in a 10-minute first visit for 9 MB more. Past the threshold it is written,
            // so a folder prepared before the warm pass keeps its libraries through a crash. The window's close does not write it
            // (pipeline_cache_close saves the generation only); a forced save does: Restart now, the prepare. RX_VK_PLAY_SAVE_START_MB=<n>: the growth it is written at in play (64; 0: any, as before))
            static const size_t play_grown = (size_t)(getenv("RX_VK_PLAY_SAVE_START_MB") ? std::max<long long>(0, atoll(getenv("RX_VK_PLAY_SAVE_START_MB"))) : 64) << 20;
            const auto put_off_now = [&] {
                const int times = ++put_off;
                if (times <= 4 || times % 16 == 0)
                    logf("vk: pipeline cache save put off (%d in a row): pipelines were being built throughout%s", times,
                         serial_builds_on() ? "; owed to the serial builds' thread, between two of its builds" : "");
                pcache_built_since_save += built;   // (still to save: the next request writes them, not only after 32 more)
                if (serial_builds_on()) pcache_save_owed = true;
            };
            const bool sized = fetch(&n, nullptr);
            bool write = sized && n && n != pcache_saved_size;
            if (!had) return put_off_now();
            pcache_save_outcome.what = !sized || !n ? Outcome::kFetchFailed : write ? Outcome::kNotRun : Outcome::kSame;
            pcache_save_outcome.bytes = n;
            if (write && !force && play_grown && play_cache_in_use() && n < pcache_saved_size + play_grown) {
                write = false;
                static std::atomic<int> told{0};
                if (told++ < 4)
                    logf("vk: pipeline cache %zu KB larger in play: written once it is %zu MB larger, or by a forced save",
                         (n - std::min<size_t>(n, pcache_saved_size)) >> 10, play_grown >> 20);
            }
            if (write) {
#ifdef __PROSPERO__
                // (PS5: written as the console's port did, a heap copy to a file beside it and a rename: no file mapping on the
                // title's file system, whose behaviour there (a shared writable mapping of /data) is untested)
                std::vector<uint8_t> data(n);
                pcache_save_outcome.what = Outcome::kFetchFailed;
                if (vkGetPipelineCacheData(dev.device, pcache, &n, data.data()) == VK_SUCCESS) {
                    const std::string tmp = pcache_path + ".tmp";
                    pcache_save_outcome.what = Outcome::kWriteFailed, pcache_save_outcome.detail = pcache_path;
                    if (FILE* f = fopen(tmp.c_str(), "wb")) {
                        // (PW1, 2026-11-25: one write() call, not the C library's 4 KB pieces of ~60 ms each into the title
                        // folder: 84 MB took 230 s, 21.log. RX_VK_DISK_STDIO=1: fwrite as before)
                        static const bool stdio = getenv("RX_VK_DISK_STDIO") && atoi(getenv("RX_VK_DISK_STDIO")) != 0;
                        size_t off = 0;
                        if (!stdio) {
                            const int fd = fileno(f);
                            while (off < n) {
                                const ssize_t w = ::write(fd, data.data() + off, n - off);
                                if (w < 0 && errno == EINTR) continue;
                                if (w <= 0) break;
                                off += (size_t)w;
                            }
                        }
                        const bool ok = off == n || fwrite(data.data() + off, 1, n - off, f) == n - off;
                        fclose(f);
                        if (ok && MoveFileExA(tmp.c_str(), pcache_path.c_str(), MOVEFILE_REPLACE_EXISTING)) {
                            pcache_saved_size = n;
                            pcache_save_outcome.what = Outcome::kWritten, pcache_save_outcome.bytes = n;
                            logf("vk: pipeline cache saved (%zu KB)", n >> 10);
                        }
                    }
                }
#else
                auto data = PipelineCacheFile::writable(pcache_path, n);
                const bool fetched = !data.empty() && fetch(&n, data.data());
                if (fetched && data.publish(n)) {
                    pcache_saved_size = n;
                    pcache_save_outcome.what = Outcome::kWritten, pcache_save_outcome.bytes = n;
                    logf("vk: pipeline cache saved (%zu KB)%s", n >> 10, between ? ", between two serial builds" : "");
                } else if (!had) {
                    return put_off_now();   // (the size had, the data not: put off as well, not lost)
                } else {
                    pcache_save_outcome.what = data.empty() || fetched ? Outcome::kWriteFailed : Outcome::kFetchFailed;
                    pcache_save_outcome.detail = pcache_path;
                }
#endif
            }
            put_off = 0;
        } catch (const std::exception& e) {
            pcache_save_outcome.what = Outcome::kError, pcache_save_outcome.detail = e.what();
            logf("vk: pipeline cache save failed: %s", e.what());
        }
        try {
            play_cache_save(wait_ms, queue);   // (what play made since the last save, alone)
        } catch (const std::exception& e) {
            logf("vk: pipeline cache save failed: %s", e.what());
        }
    };
    if (force || between) save();
    else {
        try {
            std::thread([save] { helper_thread_start(), save(); }).detach();   // (do_present asks, inside its ReplayPin)
        } catch (const std::exception& e) {
            busy = false;
            logf("vk: could not start pipeline cache save: %s", e.what());
        }
    }
}

void flash_diag_present(int64_t presents) {
    static const int period = [] {
        const char* e = getenv("RX_VK_FLASH_DIAG");
        if (!e) return 0;
        const int v = atoi(e);
        const int p = v <= 0 ? 0 : v < 30 ? 300 : v;
        if (p) logf("[FLASH_DIAG] enabled (RX_VK_FLASH_DIAG=%s): 4-frame period-2 A<->B capture every %d presents", e, p);
        return p;
    }();
    if (!period) return;
    std::lock_guard lk(flash_diag::g_mu);
    const int s = flash_diag::g_slot.load(std::memory_order_relaxed);
    const int64_t cur_draws = st_draws;
    const int64_t cur_cubes = cube_turns_left.load(std::memory_order_relaxed);
    const int64_t cur_ddummy = st_depth_dummy.load(std::memory_order_relaxed);
    const int64_t cur_dtex = st_dummy_textures;
    if (s < 0) {
        if (presents >= 60 && (presents % period) == 0) {
            for (int i = 0; i < 4; i++) flash_diag::g_f[i].clear();
            flash_diag::g_start_present = presents + 1;
            flash_diag::g_base_draws = cur_draws;
            flash_diag::g_base_cubes = cur_cubes;
            flash_diag::g_base_ddummy = cur_ddummy;
            flash_diag::g_base_dtex = cur_dtex;
            flash_diag::g_slot.store(0, std::memory_order_release);
        }
        return;
    }
    flash_diag::FrameData& f = flash_diag::g_f[s];
    f.draws = cur_draws - flash_diag::g_base_draws;
    f.cube_skips = cur_cubes - flash_diag::g_base_cubes;
    f.ddummy = cur_ddummy - flash_diag::g_base_ddummy;
    f.dummy_tex = cur_dtex - flash_diag::g_base_dtex;
    f.frame_no = texture_frame_no();
    flash_diag::g_base_draws = cur_draws;
    flash_diag::g_base_cubes = cur_cubes;
    flash_diag::g_base_ddummy = cur_ddummy;
    flash_diag::g_base_dtex = cur_dtex;
    if (s < 3) {
        flash_diag::g_slot.store(s + 1, std::memory_order_release);
    } else {
        flash_diag::g_slot.store(-1, std::memory_order_release);
        flash_diag::analyze_and_log();
    }
}

} // namespace mkwvk

namespace mkwvk {
/// (longshot) n bytes copied into the recording's stream, as a buffer binding (vk_memory.cpp gpu_buffer_bind: a read whose pool is
/// still being imported in the background); empty when there is no recording or no room
BufferRef stream_copy(const void* src, uint64_t n) {
    if (!cur || !n) return {};
    const uint64_t align = std::max<uint64_t>({256, dev.props.limits.minUniformBufferOffsetAlignment,
                                               dev.props.limits.minStorageBufferOffsetAlignment});
    const uint64_t at = stream_alloc(n, align);
    if (at == UINT64_MAX) return {};
    std::memcpy(cur->mapped + at, src, n);
    return {cur->stream, at, n, 0};
}

UniformUpload uniform_upload(uint64_t size) {
    ParLock lk;
    if (!cur || !cur->stream || !cur->mapped || !size) return {};
    const uint64_t align = std::max<uint64_t>(256, dev.props.limits.minUniformBufferOffsetAlignment);
    const uint64_t at = stream_alloc(size, align);
    if (at == UINT64_MAX) return {};
    return {{cur->stream, at, size, 0}, cur->mapped + at, cur->stream_alloc};
}

} // namespace mkwvk
