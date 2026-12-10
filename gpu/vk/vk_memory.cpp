// Guest memory for the GPU: each NVN memory pool imported as host memory (VK_EXT_external_memory_host) with one
// buffer over it. The GPU reads the game's memory where it is and its writes land there: no mirrored copies, no
// write-backs, no upload streams. A GPU address (a guest address for the native pools) maps to (buffer, offset).
//
// Pools are imported the first time something on the GPU touches them, not all at once: MKW has ~2,400 pools at the
// title and importing each is a buffer, a memory object and a device address (tens of seconds taken at one submit,
// on the render thread, in the first frame). The table of pools is cheap to keep current (host->gpu_pools: two
// numbers each) and is refreshed when its generation changes, at a submit.
#include <cstring>
#include <algorithm>
#include <array>
#include <chrono>
#include <map>
#include <set>
#include <memory>
#include <new>
#include <mutex>
#include <vector>
#include <condition_variable>
#include "vk_menu.h"
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <thread>

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "vk_internal.h"
#include "readback_early.h"  // (RX_VK_READBACK_EARLY's and RX_VK_LATE_DEFER's rules)
#include "vk_texture.h"   // (upload_command_buffer)
#include "vk_draw.h"      // (linux_pressure_shortfall)
#include "vk_gprof.h"      // (RX_VK_PASS_TIMING)
#include "import_dead.h"   // (imports no game pool covers given back)
#include "import_hold.h"
#include "import_reach.h"
#include "mirror_budget.h"   // (mirror_budget's rule, by the card)
#include "mirror_trim.h"
#include "wb_learn.h"
#include "mirror_inherit.h"
#include "retired_give_back.h"
#include "sparse_mirror.h"
#include "linux_pressure.h"
#include "page_marks.h"   // (wb_ever: invalidate_quick)
#include "page_table_census.h"   // (the page table's windows, and the census of the pools outside them)
#include <atomic>
#include <unordered_set>
#ifdef __linux__
#include <cerrno>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#include "vk_builtin_spv.h"   // (RX_VK_SHADER_DIR)
#include "shaders/wb_diff_comp_spv.h"
#include "shaders/late_fix_comp_spv.h"
#include "vram_pressure.h"
#ifndef LONGSHOT_ENV_H   // (env_on: the switches' one rule)
#include "longshot_env.h"
#endif
#include "vk_draw.h"   // (extern_guarded_shader_module, extern_guarded_compute)
#include "vk_work.h"   // (after the others: counts the commands that do GPU work, for full_barrier)
extern "C" int hos_oot_menu_open(void);   // (2026-12-02, IMPORT_EVICT_FIX: host/oot_menu.c, pause/panel menu)
extern "C" int hos_oot_menu_pages(void);  // (2026-12-03, MC1: that, or a page opened from it: the save files' lists)
#ifdef __PROSPERO__
extern "C" int hos_ps5_commit_now(void* addr, size_t size);   // (host/ps5/win32_ps5.c)
extern "C" uint64_t hos_ps5_direct_room(void);                // (host/ps5/win32_ps5.c: the title's free direct memory)
extern "C" int hos_ps5_mem_emergency(void);                   // (host/ps5/win32_ps5.c: the memory guard's emergency)
namespace mkwvk {
uint64_t ps5_tex_reserve();   // (vk_texture.cpp: what is kept free for the game)
uint64_t ps5_evict_band();    // (vk_texture.cpp: the band over it, BE1)
}
#endif

namespace mkwvk {
namespace {

// Every raw imported-buffer destruction goes through here, including unpublished allocation rollback.
// Published imports reach it only at the existing completion/eviction gates; no additional GPU wait.
void destroy_import_buffer(VkBuffer buffer) {
    release_texel_buffer_views(buffer);
    vkDestroyBuffer(dev.device, buffer, nullptr);
}

struct Pool {
    uint64_t lo = 0, hi = 0;   // guest range imported (aligned outwards)
    uint64_t range_lo = 0, range_hi = 0;   // (the game's pool range it was found for: pool_of's last hit)
    VkDeviceMemory memory = VK_NULL_HANDLE;
    std::vector<VkDeviceMemory> pieces;   // (a pool imported as several dma-bufs: the ones after `memory`)
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceAddress address = 0;
    // its VRAM mirror (see "the VRAM mirror" below)
    enum : uint8_t { MIRROR_NONE, MIRROR_WANTED, MIRROR_ON, MIRROR_REFUSED } mstate = MIRROR_NONE;
    VkBuffer mirror = VK_NULL_HANDLE;
    VmaAllocation mirror_alloc = nullptr;
    VkDeviceAddress mirror_address = 0;   // (2026-12-02, BDA1: cached device address of mirror)
    uint32_t synced_gen = 0;     // every page stamped up to this generation is in the mirror
    uint64_t synced_epoch = 0;   // the submission that last brought it up to date
    uint64_t sync_seg = 0;       // (and the parallel replay's segment whose uploads did)
    uint64_t last_value = 0;     // (the newest submission that bound it: its mirror is in use until that one is done)
    uint64_t last_play = 0;      // (2026-12-02, IMPORT_EVICT_FIX: non-menu submission counter when last bound)
    uint64_t direct_write_epoch = 0;   // (the part that last wrote it in guest memory, before it had a mirror)
    uint64_t retired_value = 0;  // (retired: the submission that may still use it)
    bool was_mirrored = false;   // (its mirror was given back: its pages stay in the captures, for the next one)
    // (longshot) the GPU wrote it past what is copied back (memory_note_gpu_write: a bare entry's guessed range, the pointer
    // table's, a wide binding's): that is in its mirror alone, so the mirror is never given back (mirrors_give_back)
    bool gpu_only = false;
    // (and the GPU wrote it through a binding of its mirror, copied back or not: after a save reload, the mirrors of such pools
    // given back and made again left cyan in play and over the Start menu (RX 5500M, gone with RX_VK_MIRROR_KEEP=1); kept too)
    bool gpu_written = false;
    bool inherit_lost = false;   // (retired, and the pool that took it in made no mirror in time to copy its GPU contents)
    // (EvilOOT) retired with its mirror on: the pool that took it in copies the GPU's contents from it when its own mirror is
    // made (mirror_make), and until then the mirror stays (mirrors_give_back)
    bool inherit_pending = false;
    uint64_t retired_epoch = 0;
    int64_t retired_ms = 0;      // (retired: when, import_now_ms; where its import waits before going back, the wait counts from here)
    bool prefetched = false;     // (amd-fix) imported ahead by the background thread, not bound yet
    // (longshot, mirror_trim.h) mostly outside every game pool since this submission (0: not); how often its range was trimmed
    // before; and, retired by a trim, its mirror's contents wanted by each of the pools made from its live parts
    uint64_t dead_since = 0;
    uint8_t trims = 0;
    uint64_t trim_epoch = 0;   // (the submission its range was last trimmed in)
    bool trimmed = false;
    // (longshot, import_dead.h) outside every game pool since this recording (0: inside one at the last look), and the newest
    // value the game had been handed then
    uint64_t dead_value = 0, dead_pushed = 0;
    // (longshot) the write-back's diff: what guest memory holds of the pool, in VRAM, and the pages of it known to be so
    VkBuffer shadow = VK_NULL_HANDLE;
    VmaAllocation shadow_alloc = nullptr;
    VkDeviceAddress shadow_address = 0;
    std::vector<uint64_t> shadow_known;   // (a bit a page)
    // (longshot, RX_VK_MIRROR_SPARSE: sparse_mirror.h) a sparse mirror: memory only in the blocks a game pool is in
    bool sparse = false;
    bool any_wanted = false;              // (in sparse_wanted: a binding reached a block with none)
    uint64_t sparse_block_bytes = 0, sparse_size = 0;   // (its block, and its buffer's size in whole blocks)
    uint32_t sparse_types = 0;            // (the memory types its blocks can be of)
    std::vector<VmaAllocation> blocks;    // (a block's memory; nullptr: none)
    std::vector<uint8_t> has;             // (1: it has memory. Read without the lock by the bindings' fast path: atomic_ref)
    std::vector<uint8_t> wanted;          // (blocks given memory at the next submission)
    std::vector<uint64_t> block_dead_since;     // (the submission a block with memory was first seen with no game pool in it; 0: one is)
    std::vector<VmaAllocation> released;  // (a block's memory given back but not freed yet: still bound, taken back as it is)
    std::vector<uint32_t> release_gen;    // (a block's releases and take-backs counted: only the latest dead_blocks entry acts)
    std::vector<uint64_t> last_bound;     // (the submission a binding last reached a block: atomic_ref, the bindings' fast path too)
    uint64_t resident_bytes = 0;
    std::vector<std::pair<uint64_t, uint64_t>> refill;   // (offset, size: written in guest memory where blocks had memory)
    bool shadow_wanted = false;   // (its write-back was worth one: one given back under VRAM pressure is made again)
};
uint64_t mem_rec_value = 0, mem_completed = 0, mem_play_value = 0;   // (the recording being made, GPU progress, and non-menu submits)

// (longshot #3435) The game's pools, sorted by lo then hi. They may overlap, so lookups walk the `outer` chain to find an
// enclosing pool around a short nested one while preserving PS5's unrounded `glo`/`ghi` bounds for game_pool_of.
struct GuestPool {
    static constexpr uint32_t kNone = UINT32_MAX;
    uint64_t lo = 0, hi = 0;   // (aligned outwards the same way, so an import covers what the lookup found)
    uint64_t glo = 0, ghi = 0;   // (the game's own pool, as it made it: game_pool_of)
    uint32_t outer = kNone;    // (the index of the last pool before this one in the table whose end is past its start)
    uint64_t reach = UINT64_MAX;   // (the furthest end of this pool and its outers' chain: a lookup stops where it's behind)

    /// Each pool's outer and reach, in a table sorted by lo, then hi
    static void link(std::vector<GuestPool>& pools) {
        std::vector<uint32_t> open;   // (the pools whose end may be past a later one's start, the last one on top)
        for (size_t i = 0; i < pools.size(); i++) {
            while (!open.empty() && pools[open.back()].hi <= pools[i].lo) open.pop_back();   // (and past every later start)
            pools[i].outer = open.empty() ? kNone : open.back();
            pools[i].reach = open.empty() ? pools[i].hi : std::max(pools[i].hi, pools[open.back()].reach);
            open.push_back((uint32_t)i);
        }
    }
    /// The index of the pool holding [a, a + n): the last one starting at or below a when it does, else the nearest one below it
    /// that does; -1 when none does or n is 0
    static long holding(const std::vector<GuestPool>& pools, uint64_t a, uint64_t n) {
        if (!n) return -1;
        const auto at = std::upper_bound(pools.begin(), pools.end(), a, [](uint64_t v, const GuestPool& p) { return v < p.lo; });
        for (uint32_t i = at == pools.begin() ? kNone : (uint32_t)(at - pools.begin() - 1); i != kNone; i = pools[i].outer) {
            if (pools[i].reach <= a || pools[i].reach - a < n) break;   // (no pool left on the chain reaches a + n)
            if (pools[i].hi > a && pools[i].hi - a >= n) return (long)i;
        }
        return -1;
    }
    /// Whether a pool overlaps [a, b)
    static bool overlapping(const std::vector<GuestPool>& pools, uint64_t a, uint64_t b) {
        const auto at = std::lower_bound(pools.begin(), pools.end(), b, [](const GuestPool& p, uint64_t v) { return p.lo < v; });
        for (uint32_t i = at == pools.begin() ? kNone : (uint32_t)(at - pools.begin() - 1); i != kNone && pools[i].reach > a;
             i = pools[i].outer)
            if (pools[i].hi > a) return true;
        return false;
    }
};

std::vector<GuestPool> guest_pools;   // by lo, then hi, from the host, linked (GuestPool::link); they may overlap
std::atomic<uint64_t> guest_pools_gen{1};   // (bumped when that table is replaced: a span cached without the lock goes stale)
std::map<uint64_t, Pool> imported;    // by lo, made on first use
Pool* last_pool = nullptr;            // (the last pool_of hit: draws in a row bind buffers of the same pools)
extern Pool* pool_cache[4096];
void retire_pool(std::map<uint64_t, Pool>::iterator it);
Pool* pool_lookup(uint64_t guest, uint64_t size);
// (longshot) The spans of the imports in `imported`, for the scans down the table by start (import_reach.h): how far below an
// address one that reaches it may start. Kept by imported_add and imported_take, the only ways in and out (pools_mu held)
import_reach::Reach live_reach;
/// An import into the table, counted in live_reach (pools_mu held)
std::map<uint64_t, Pool>::iterator imported_add(const Pool& p) {
    const auto [it, added] = imported.emplace(p.lo, p);
    if (added) it->second.last_play = mem_play_value, live_reach.add(p.hi - p.lo);
    return it;
}
uint64_t imports_taken = 0;   // (longshot #3494: imported_take's count: memory_rb_refresh's kept plan sees one gone)
/// An import out of the table, its node (and the Pool in it) kept where it is, no longer counted (pools_mu held)
std::map<uint64_t, Pool>::node_type imported_take(std::map<uint64_t, Pool>::iterator it) {
    live_reach.remove(it->second.hi - it->second.lo);
    imports_taken++;
    return imported.extract(it);
}
#ifdef _WIN32
struct SrwMutex {   // (a slim reader/writer lock: half std::mutex's cost, taken for every buffer a draw binds)
    SRWLOCK l = SRWLOCK_INIT;
    void lock() { AcquireSRWLockExclusive(&l); }
    void unlock() { ReleaseSRWLockExclusive(&l); }
};
#else
// (off Windows SRWLOCK is a pthread rwlock, host/posix/windows.h: more atomic steps than a mutex for a lock only ever taken whole)
using SrwMutex = std::mutex;
#endif
SrwMutex pools_mu;
uint32_t generation = ~0u;
uint64_t align = 4096;
uint64_t max_import_size = UINT64_MAX;
int failures = 0;
ImportHolds import_holds;          // (issue 218: a failed import is not tried again for ImportHolds::kGapMs)
std::mutex import_holds_mu;
thread_local bool import_cooling = false;
thread_local VkResult import_result = VK_SUCCESS;

int64_t import_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
bool import_on_hold(uint64_t lo, uint64_t hi) {
    std::lock_guard lk(import_holds_mu);
    import_cooling = !import_holds.allow(lo, hi, import_now_ms());
    return import_cooling;
}
void import_remember_failure(uint64_t lo, uint64_t hi) {
    std::lock_guard lk(import_holds_mu);
    import_holds.deny_for(lo, hi, import_now_ms());
}

constexpr VkBufferUsageFlags kUsage =
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
    VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
    VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT;

#ifdef __linux__
// Guest memory handed to the GPU as a dma-buf over the game's own pages: the window is a memfd's (host/hos_main.c),
// and /dev/udmabuf makes a dma-buf of a range of it, which the device imports like any other. The pages are the same ones
// the game reads and writes (nothing is copied), pinned once when it is made. A host-pointer import (VK_EXT_external_memory_host)
// is a userptr buffer object to amdgpu, whose pages the kernel looks up again at every command submission, and RADV puts every
// buffer object in every submission: with ~1.5 GB of pools imported that was 15-45 ms a submission in Kokiri Forest,
// 3-8 fps with 11 ms of GPU work. A pool larger than udmabuf's size limit (/sys/module/udmabuf/parameters/size_limit_mb,
// 64 MB unless raised) is made of several dma-bufs of at most that size, bound one after another into a sparse buffer, so the
// pool is still one buffer with one device address and nobody has to raise the limit. RX_VK_NO_DMABUF=1: host pointers only,
// as before; RX_VK_DMABUF_PIECE_MB=<n>: pieces of at most n MB (to try the sparse path with the limit raised)
struct UdmabufCreate { uint32_t memfd, flags; uint64_t offset, size; };
constexpr unsigned long kUdmabufCreate = (1ul << 30) | (sizeof(UdmabufCreate) << 16) | ('u' << 8) | 0x42;   // (_IOW('u', 0x42, ...))
int dmabuf_memfd = -2, dmabuf_dev = -1, dmabuf_failures = 0;
uint64_t dmabuf_limit = 0;

/// The memory of guest [lo, lo + size) as an imported dma-buf; VK_NULL_HANDLE when udmabuf or the import refused it
VkDeviceMemory dma_buf_memory(uint64_t lo, uint64_t size) {
    UdmabufCreate c{(uint32_t)dmabuf_memfd, 1 /* UDMABUF_FLAGS_CLOEXEC */, lo, size};
    const int fd = ioctl(dmabuf_dev, kUdmabufCreate, &c);
    if (fd < 0) {
        if (dmabuf_failures++ < 8)
            logf("vk: guest %#llx..%#llx: no udmabuf (errno %d)", (unsigned long long)lo, (unsigned long long)(lo + size), errno);
        return VK_NULL_HANDLE;
    }
    static uint32_t type = UINT32_MAX;   // (the same for every dma-buf of the window: asked once)
    if (type == UINT32_MAX) {
        VkMemoryFdPropertiesKHR fp{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
        if (vkGetMemoryFdPropertiesKHR(dev.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &fp) == VK_SUCCESS) {
            for (uint32_t i = 0; i < dev.memory.memoryTypeCount && type == UINT32_MAX; i++)   // (host visible, coherent, first)
                if ((fp.memoryTypeBits >> i & 1) &&
                    (dev.memory.memoryTypes[i].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                        (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
                    type = i;
            for (uint32_t i = 0; i < dev.memory.memoryTypeCount && type == UINT32_MAX; i++)
                if (fp.memoryTypeBits >> i & 1) type = i;
        }
        if (type == UINT32_MAX) {
            close(fd);
            if (dmabuf_failures++ < 8) logf("vk: a dma-buf of guest memory has no memory type");
            return VK_NULL_HANDLE;
        }
    }
    VkImportMemoryFdInfoKHR im{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
    im.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    im.fd = fd;
    VkMemoryAllocateFlagsInfo fl{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    fl.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    im.pNext = &fl;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = &im;
    ai.allocationSize = size;
    ai.memoryTypeIndex = type;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    const VkResult r = vkAllocateMemory(dev.device, &ai, nullptr, &memory);
    if (r != VK_SUCCESS) {   // (the fd is the caller's again when the import fails)
        close(fd);
        if (dmabuf_failures++ < 8)
            logf("vk: guest %#llx..%#llx: its dma-buf not imported (VkResult %d)", (unsigned long long)lo,
                 (unsigned long long)(lo + size), (int)r);
        return VK_NULL_HANDLE;
    }
    return memory;
}

/// A pool larger than a dma-buf may be: a sparse buffer, each `piece` bytes of it bound to its own dma-buf
bool import_dma_buf_pieces(uint64_t lo, uint64_t hi, uint64_t piece, Pool& p) {
    VkExternalMemoryBufferCreateInfo eb{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    eb.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.pNext = &eb;
    bi.flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT;
    bi.size = hi - lo;
    bi.usage = kUsage;
    VkBuffer buffer = VK_NULL_HANDLE;
    if (vkCreateBuffer(dev.device, &bi, nullptr, &buffer) != VK_SUCCESS) {
        if (dmabuf_failures++ < 8) logf("vk: pool %#llx..%#llx: no sparse buffer for its dma-bufs", (unsigned long long)lo, (unsigned long long)hi);
        return false;
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(dev.device, buffer, &req);
    // (each piece starts at a multiple of the sparse block size; the last runs to the end of what the buffer needs, past hi
    // when the size rounds up: the window's next pages, which the buffer never reaches)
    const uint64_t align = std::max<uint64_t>(req.alignment, 4096);
    piece = piece / align * align;
    const uint64_t end = lo + req.size;
    if (!piece || (req.size & 4095) || end > host->guest_size()) {
        destroy_import_buffer(buffer);
        if (dmabuf_failures++ < 8)
            logf("vk: pool %#llx..%#llx: sparse block %llu, size %llu: not in dma-bufs of %llu", (unsigned long long)lo,
                 (unsigned long long)hi, (unsigned long long)req.alignment, (unsigned long long)req.size, (unsigned long long)piece);
        return false;
    }
    std::vector<VkDeviceMemory> memories;
    std::vector<VkSparseMemoryBind> binds;
    for (uint64_t off = 0; off < req.size; off += piece) {
        const uint64_t n = std::min(piece, req.size - off);
        const VkDeviceMemory m = dma_buf_memory(lo + off, n);
        if (!m) break;
        memories.push_back(m);
        binds.push_back({off, n, m, 0, 0});
    }
    VkResult res = VK_ERROR_UNKNOWN;
    if (binds.size() == (req.size + piece - 1) / piece) {
        VkSparseBufferMemoryBindInfo bb{buffer, (uint32_t)binds.size(), binds.data()};
        VkBindSparseInfo si{VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
        si.bufferBindCount = 1;
        si.pBufferBinds = &bb;
        static VkFence fence = VK_NULL_HANDLE;   // (the background importer and the recording thread can both import)
        static std::mutex fence_mu;
        std::lock_guard fk(fence_mu);
        if (!fence) {
            VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            vkCreateFence(dev.device, &fi, nullptr, &fence);
        }
        {   // (on the queue, as the sparse textures' binds: nothing uses the new buffer yet, so no wait for earlier work)
            std::lock_guard qk(dev.present_mu);
            queue_flush_locked();
            res = vkQueueBindSparse(dev.queue, 1, &si, fence);
        }
        if (res == VK_SUCCESS) {
            res = vkWaitForFences(dev.device, 1, &fence, VK_TRUE, UINT64_MAX);
            vkResetFences(dev.device, 1, &fence);
        }
    }
    if (res != VK_SUCCESS) {
        destroy_import_buffer(buffer);
        for (VkDeviceMemory m : memories) vkFreeMemory(dev.device, m, nullptr);
        if (dmabuf_failures++ < 8)
            logf("vk: pool %#llx..%#llx: its %zu dma-bufs not bound (VkResult %d)", (unsigned long long)lo, (unsigned long long)hi,
                 memories.size(), (int)res);
        return false;
    }
    p.lo = lo, p.hi = hi, p.buffer = buffer, p.memory = memories[0];
    p.pieces.assign(memories.begin() + 1, memories.end());
    return true;
}

bool import_dma_buf(uint64_t lo, uint64_t hi, Pool& p) {
    static uint64_t piece = 0;
    if (dmabuf_memfd == -2) {
        dmabuf_memfd = -1;
        typedef int (*MemfdFn)(void);
        const MemfdFn fn = env_on("RX_VK_NO_DMABUF") ? nullptr : (MemfdFn)dlsym(RTLD_DEFAULT, "hos_posix_guest_memfd");
        const int fd = fn ? fn() : -1;
        // (NVIDIA's driver offers a dma-buf of the window two memory types, host visible and coherent (dma_buf_memory's choice)
        // and one with no flags, and refuses the first: VK_ERROR_OUT_OF_DEVICE_MEMORY for every pool, the sparse ones unbound,
        // and its kernel module logs "NVRM: memMap_IMPL: CPU mapping not supported for addressSpace: 0x1" at each start. Every
        // pool was a host-pointer import after all, which on NVIDIA is not slow, so the attempt is not made there. RTX 4090,
        // 615.78.08, Kokiri Forest uncapped, two runs each in turn: 81.3 and 80.4 fps with the attempt, 81.5 and 79.6 without
        // it, no difference beyond the 1 to 2 % between identical runs)
        const bool nvidia = dev.driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY;
        if (fd >= 0 && dev.dma_buf_import && vkGetMemoryFdPropertiesKHR && !nvidia) dmabuf_dev = open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
        if (fd >= 0 && dmabuf_dev >= 0) {
            dmabuf_memfd = fd;
            dmabuf_limit = 64ull << 20;
            if (FILE* f = fopen("/sys/module/udmabuf/parameters/size_limit_mb", "r")) {
                unsigned long long mb = 0;
                if (fscanf(f, "%llu", &mb) == 1 && mb) dmabuf_limit = mb << 20;
                fclose(f);
            }
            piece = dmabuf_limit;
            if (const char* e = getenv("RX_VK_DMABUF_PIECE_MB"))
                if (atoll(e) > 0) piece = std::min<uint64_t>(piece, (uint64_t)atoll(e) << 20);
        }
        logf("vk: guest memory as dma-bufs: %s", dmabuf_memfd >= 0 ? "yes" : !fn ? "no (no memfd window, or RX_VK_NO_DMABUF)"
                 : fd < 0 ? "no (the window is anonymous memory)" : !dev.dma_buf_import ? "no (VK_EXT_external_memory_dma_buf)"
                 : nvidia ? "no (NVIDIA's driver refuses them: host pointers)" : "no (/dev/udmabuf cannot be opened)");
        if (dmabuf_memfd >= 0)
            logf("vk: dma-bufs of at most %llu MB (udmabuf's limit %llu MB); larger pools %s", (unsigned long long)(piece >> 20),
                 (unsigned long long)(dmabuf_limit >> 20),
                 dev.sparse_buffers ? "are several, in a sparse buffer" : "are host-pointer imports (no sparse binding)");
    }
    if (dmabuf_memfd < 0 || (lo & 4095) || (hi & 4095)) return false;
    if (hi - lo > piece) {
        if (!dev.sparse_buffers || !import_dma_buf_pieces(lo, hi, piece, p)) return false;
    } else {
        VkExternalMemoryBufferCreateInfo eb{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        eb.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.pNext = &eb;
        bi.size = hi - lo;
        bi.usage = kUsage;
        VkBuffer buffer = VK_NULL_HANDLE;
        if (vkCreateBuffer(dev.device, &bi, nullptr, &buffer) != VK_SUCCESS) return false;
        const VkDeviceMemory memory = dma_buf_memory(lo, hi - lo);
        // Allocation alone does not make the buffer usable. A failed bind owns both resources,
        // but must leave no partial import for the host-pointer fallback to publish.
        if (!memory || vkBindBufferMemory(dev.device, buffer, memory, 0) != VK_SUCCESS) {
            destroy_import_buffer(buffer);
            if (memory) vkFreeMemory(dev.device, memory, nullptr);
            return false;
        }
        p.lo = lo, p.hi = hi, p.buffer = buffer, p.memory = memory;
    }
    VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    da.buffer = p.buffer;
    p.address = vkGetBufferDeviceAddress(dev.device, &da);
    if (env_on("RX_VK_LOG_ADDR"))   // (as import_pool's: which buffer a device fault's address is in)
        logf("vk: addr dma-buf %#llx..%#llx at gpu %#llx..%#llx", (unsigned long long)lo, (unsigned long long)hi,
             (unsigned long long)p.address, (unsigned long long)(p.address + (hi - lo)));
    static int64_t n = 0, bytes = 0, sparse = 0;
    n++, bytes += (int64_t)(hi - lo), sparse += !p.pieces.empty();
    if (n <= 4 || n % 64 == 0 || (!p.pieces.empty() && sparse <= 4))
        logf("vk: pool %#llx..%#llx a dma-buf%s (%lld so, %lld in pieces, %lld MB)", (unsigned long long)lo, (unsigned long long)hi,
             p.pieces.empty() ? "" : "s in a sparse buffer", (long long)n, (long long)sparse, (long long)(bytes >> 20));
    return true;
}
#endif

bool import_pool(uint64_t lo, uint64_t hi, Pool& p) {
    import_cooling = false;
    import_result = VK_SUCCESS;
    if (import_on_hold(lo, hi)) return false;   // (tried recently and failed: not again until the hold ends)
    if (hi <= lo || hi - lo > max_import_size) {
        logf("vk: import %#llx..%#llx exceeds the device's allocation/buffer limit", (unsigned long long)lo,
             (unsigned long long)hi);
        import_remember_failure(lo, hi);
        return false;
    }
    p.lo = lo;
    p.hi = hi;
    uint8_t* ptr = host->guest_base() + lo;
    const uint64_t bytes = hi - lo;
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    clk::time_point t1, t2, t3, t4;
    struct Report {   // (where an import's time goes: logged for slow ones, 12 times)
        const clk::time_point &a, &b, &c, &d, &e;
        ~Report() {
            if (e.time_since_epoch().count() == 0) return;
            const double total = std::chrono::duration<double, std::milli>(e - a).count();
            static int logged;
            if (total < 2.0 || logged++ >= 12) return;
            auto ms = [](clk::time_point x, clk::time_point y) { return std::chrono::duration<double, std::milli>(y - x).count(); };
            logf("vk: import %.1f ms: commit+properties %.1f, buffer %.1f, allocate %.1f, bind+address %.1f", total, ms(a, b),
                 ms(b, c), ms(c, d), ms(d, e));
        }
    } report{t0, t1, t2, t3, t4};
    // (pages the game has not touched yet may be only reserved: committed now, as the pool's memory is usable)
    // (longshot) One commit avoids the slow query walk, but resets protection on committed pages too. Keep the walk
    // for CPU write watches: commit only reserved pages, leaving the watched pages read-only.
    // ponytail: add new watch switches here; query the host if watches stop requiring a startup switch.
    static const bool page_watches = getenv("RX_NVN_WATCH_TEX") || getenv("RX_NVN_WATCH_TEXELS_SRC") ||
                                     getenv("RX_VK_WATCH_CPU") || getenv("RX_VK_VERIFY_DIM");
#ifdef __PROSPERO__   // (PS5: backed now whatever the size: large commits are otherwise left to first touch, host/ps5/win32_ps5.c)
    hos_ps5_commit_now(ptr, (size_t)bytes);
#endif
    if (page_watches || VirtualAlloc(ptr, (SIZE_T)bytes, MEM_COMMIT, PAGE_READWRITE) != ptr)
        for (uint8_t* q = ptr; q < ptr + bytes;) {
            MEMORY_BASIC_INFORMATION mi{};
            if (VirtualQuery(q, &mi, sizeof mi) != sizeof mi) break;
            uint8_t* end = std::min((uint8_t*)mi.BaseAddress + mi.RegionSize, ptr + bytes);
            if (mi.State == MEM_RESERVE) VirtualAlloc(q, (size_t)(end - q), MEM_COMMIT, PAGE_READWRITE);
            q = end;
        }
#ifdef __linux__
    if (import_dma_buf(lo, hi, p)) {
        t1 = t2 = t3 = t4 = clk::now();
        return true;
    }
#endif
    // (the memory types this pointer can be imported as: asked for each pointer, the driver answers per pointer)
    VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    if (vkGetMemoryHostPointerPropertiesEXT(dev.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, ptr, &hp) !=
        VK_SUCCESS) {
        import_remember_failure(lo, hi);
        return false;
    }
    t1 = clk::now();
    VkExternalMemoryBufferCreateInfo eb{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    eb.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.pNext = &eb;
    bi.size = bytes;
    bi.usage = kUsage;
    if (vkCreateBuffer(dev.device, &bi, nullptr, &p.buffer) != VK_SUCCESS) {
        import_remember_failure(lo, hi);
        return false;
    }
    // (the type must also be one the buffer allows, and the buffer must fit in the imported bytes)
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(dev.device, p.buffer, &req);
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < dev.memory.memoryTypeCount && type == UINT32_MAX; i++)   // (host visible, coherent)
        if ((hp.memoryTypeBits & req.memoryTypeBits) >> i & 1 &&
            (dev.memory.memoryTypes[i].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
            type = i;
    if (type == UINT32_MAX || req.size > bytes) {
        destroy_import_buffer(p.buffer);
        p.buffer = VK_NULL_HANDLE;
        import_remember_failure(lo, hi);
        return false;
    }
    t2 = clk::now();
    VkImportMemoryHostPointerInfoEXT im{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
    im.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    im.pHostPointer = ptr;
    VkMemoryAllocateFlagsInfo fl{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    fl.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    im.pNext = &fl;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = &im;
    ai.allocationSize = bytes;
    ai.memoryTypeIndex = type;
    const VkResult allocated = vkAllocateMemory(dev.device, &ai, nullptr, &p.memory);
    t3 = clk::now();
    const VkResult bound = allocated == VK_SUCCESS ? vkBindBufferMemory(dev.device, p.buffer, p.memory, 0) : allocated;
    if (bound != VK_SUCCESS) {
        import_result = bound;
        destroy_import_buffer(p.buffer);
        if (allocated == VK_SUCCESS) vkFreeMemory(dev.device, p.memory, nullptr);
        p.buffer = VK_NULL_HANDLE, p.memory = VK_NULL_HANDLE;
        import_remember_failure(lo, hi);
        return false;
    }
    VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    da.buffer = p.buffer;
    p.address = vkGetBufferDeviceAddress(dev.device, &da);
    if (env_on("RX_VK_LOG_ADDR"))   // (diagnostics: which buffer a device fault's address is in)
        logf("vk: addr import %#llx..%#llx at gpu %#llx..%#llx", (unsigned long long)lo, (unsigned long long)hi,
             (unsigned long long)p.address, (unsigned long long)(p.address + (hi - lo)));
    t4 = clk::now();
    return true;
}

} // namespace

// (longshot) guest memory's page table, for the pointers shaders follow (spirv_emit_context.cpp): a page's device address, 0 for none. Written as
// pools come and go, before the submissions that can reach them
uint64_t* guest_pages = nullptr;
uint64_t guest_pages_address = 0;
VkBuffer guest_pages_buffer = VK_NULL_HANDLE;
// (longshot, 11-07) A change to the table made while a submission is recorded goes into that submission's upload commands, after
// the mirror copies it records there, instead of into the table at once: the table is read by the GPU, and work submitted
// before (still running, or queued) read the new entries early. A pool's range zeroed at its merge read as unmapped (zero
// counts: the culling's foliage gone for a frame), and a mirror made but not yet filled read as garbage: the foliage
// culling 53caac5f looped on a count from it until Windows reset the driver (the device lost of ~1 start in 5, always
// after pool merges, 2 s after the GPU stopped)
struct TableRun { uint64_t first, count, address; };
thread_local std::vector<TableRun> table_pending;
thread_local bool table_defer = false;
void guest_pages_set(uint64_t lo, uint64_t hi, uint64_t address) {
    if (!guest_pages) return;
    // (on by default since 11-08: 14 of 14 starts without the device lost, against ~1 in 7 written at once; one-frame flashes
    // 0-1 bright / 4 dark in two 40 s Kokiri runs, as many as without it, and the same fps. One earlier run with 21 dark ones was
    // the runs' spread, not this. RX_VK_TABLE_NOW=1: written at once, as before)
    static const bool now = env_on("RX_VK_TABLE_NOW");
    // (two windows, as spirv_emit_context.cpp reads them: page_table_census.h)
    for (const PageWindow& w : kPageWindows) {
        const uint64_t a0 = std::max(lo, w.base) & ~0xFFFull, a1 = std::min(hi, w.base + w.bytes);
        if (a0 >= a1) continue;
        const uint64_t first = w.first + ((a0 - w.base) >> 12), count = (a1 - a0 + 0xFFF) >> 12;
        const uint64_t at = address ? address + (a0 - lo) : 0;
        if (table_defer && !now) {
            table_pending.push_back({first, count, at});
            continue;
        }
        for (uint64_t i = 0; i < count; i++) guest_pages[first + i] = at ? at + (i << 12) : 0;
    }
}
void memory_table_begin() {
    if (!table_pending.empty()) {   // (left by a recording that never ended: written now)
        table_defer = false;
        for (const TableRun& r : table_pending)
            for (uint64_t i = 0; i < r.count; i++) guest_pages[r.first + i] = r.address ? r.address + (i << 12) : 0;
        table_pending.clear();
    }
    table_defer = guest_pages != nullptr;
}
// (at the end of the recording's uploads: the changes, the last one for each page, as transfers into the table; the
// upload command buffer's barriers order them after the work submitted before and before this submission's)
bool memory_table_flush() {
    table_defer = false;
    if (table_pending.empty()) return false;
    // (longshot #1594, 5a28fbb8) the pending ranges streamed straight into the updates: before, each range was expanded into
    // (page, value) pairs, stable-sorted and the overwritten pages dropped (8 MiB of scratch for an overlapping update of
    // 150,000 pages, 7.7 ms; now 64 KiB and 0.03 ms). Overlaps and out-of-order writes go by a sweep of the ranges' starts that
    // keeps the last write's value, as before; vkCmdUpdateBuffer still takes at most 64 KiB (8192 entries) a call.
    // (base PS5: since the page-table window fix every pool is in the table, so its updates can be large)
    VkCommandBuffer cmd = upload_command_buffer();
    GprofSpan gp(cmd, "ptable update (guest page table)");
    gp.items = 0;
    std::vector<uint64_t> batch;
    uint64_t batch_first = 0;
    const auto emit = [&] {
        vkCmdUpdateBuffer(cmd, guest_pages_buffer, batch_first * 8, batch.size() * 8, batch.data());
        gp.items++;
        gp.bytes += batch.size() * 8;
        batch.clear();
    };
    const auto append = [&](const TableRun& r, uint64_t first, uint64_t end) {
        if (!batch.empty() && batch_first + batch.size() != first) emit();
        while (first < end) {
            if (batch.empty()) batch_first = first;
            const size_t n = (size_t)std::min<uint64_t>(8192 - batch.size(), end - first);
            const size_t before = batch.size();
            if (before + n > batch.capacity())
                batch.reserve(std::min<size_t>(8192, std::max(before + n, batch.capacity() * 2)));
            batch.resize(before + n);   // zero mappings stay zero
            if (r.address) {
                const uint64_t address = r.address + ((first - r.first) << 12);
                for (size_t i = 0; i < n; ++i) batch[before + i] = address + ((uint64_t)i << 12);
            }
            first += n;
            if (batch.size() == 8192) emit();   // vkCmdUpdateBuffer takes at most 64 KiB
        }
    };
    const bool ordered = std::adjacent_find(table_pending.begin(), table_pending.end(),
        [](const TableRun& a, const TableRun& b) { return a.first + a.count > b.first; }) == table_pending.end();
    if (ordered) {
        for (const TableRun& r : table_pending) append(r, r.first, r.first + r.count);
    } else {
        // Walk range starts in page order. Among overlapping writes the highest original
        // index owns the pages until it ends or another write starts.
        std::vector<size_t> starts;
        starts.reserve(table_pending.size());
        for (size_t i = 0; i < table_pending.size(); ++i) starts.push_back(i);
        std::sort(starts.begin(), starts.end(), [](size_t a, size_t b) {
            return table_pending[a].first < table_pending[b].first;
        });
        std::vector<size_t> active;
        size_t next = 0;
        uint64_t page = 0;
        while (next < starts.size() || !active.empty()) {
            if (active.empty()) page = table_pending[starts[next]].first;
            while (next < starts.size() && table_pending[starts[next]].first == page) {
                active.push_back(starts[next++]);
                std::push_heap(active.begin(), active.end());
            }
            const TableRun& r = table_pending[active.front()];
            const uint64_t end = r.first + r.count;
            if (end <= page) {
                std::pop_heap(active.begin(), active.end());
                active.pop_back();
                continue;
            }
            const uint64_t until = next == starts.size() ? end : std::min(end, table_pending[starts[next]].first);
            append(r, page, until);
            page = until;
        }
    }
    if (!batch.empty()) emit();
    table_pending.clear();
    return true;
}

uint64_t memory_guest_pages() {
    static std::mutex mu;
    std::lock_guard lk(mu);
    static bool tried = false;
    if (tried) return guest_pages_address;
    tried = true;
    if (env_on("RX_VK_NO_FOLLOW")) return 0;   // (on: Kokiri's lighting. The menus' blank text was the rule in graphics stages, now compute only)
    VkBuffer b = VK_NULL_HANDLE;
    VmaAllocation a = nullptr;
    void* mapped = nullptr;
    const uint64_t bytes = kPageTableEntries * 8;
    if (!create_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       true, b, a, &mapped, true) || !mapped) {
        logf("vk: no page table of guest memory: pointers in no bound buffer read as 0");
        return 0;
    }
    std::memset(mapped, 0, bytes);
    VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    da.buffer = b;
    guest_pages_address = vkGetBufferDeviceAddress(dev.device, &da);
    guest_pages_buffer = b;
    std::lock_guard pk(pools_mu);
    guest_pages = (uint64_t*)mapped;
    for (auto& kv : imported) guest_pages_set(kv.second.lo, kv.second.hi, kv.second.address);
    logf("vk: page table of guest memory at %#llx (%zu pools)", (unsigned long long)guest_pages_address, imported.size());
    return guest_pages_address;
}

bool memory_init() {
    if (!dev.external_memory_host) {
        logf("vk: no VK_EXT_external_memory_host: the guest memory cannot be imported (needed for now)");
        return false;
    }
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT hp{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    VkPhysicalDeviceVulkan11Properties p11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES};
    VkPhysicalDeviceVulkan13Properties p13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
    hp.pNext = &p11;
    p11.pNext = &p13;
    p2.pNext = &hp;
    vkGetPhysicalDeviceProperties2(dev.physical, &p2);
    align = std::max<uint64_t>(hp.minImportedHostPointerAlignment, 4096);
    max_import_size = std::min(p11.maxMemoryAllocationSize, p13.maxBufferSize);
    logf("vk: guest memory imported in place (alignment %llu)", (unsigned long long)align);
    return true;
}

// (longshot) The pools the page table cannot reach (page_table_census.h): refreshed with the pool table, the count at close
namespace {
std::mutex page_census_mu;
PageTableCensus page_census;
} // namespace
void page_table_census_log(const char* when) {
    std::lock_guard lk(page_census_mu);
    logf("%s", page_census.summary(when).c_str());
}

/// Refresh the guest's pool table (no Vulkan work: pools are imported as they are used)
std::atomic<int64_t> memsync_lock_wait_ns{0};
std::atomic<int64_t> memsync_part_ns[3];
void memory_sync() {
    static std::mutex sync_mu;   // (called from every thread that touches memory)
    const auto w0 = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> sync_lk(sync_mu);
    struct Waited {   // (diagnostics: only the lock waits, added up; nothing else changes)
        std::chrono::steady_clock::time_point t;
        ~Waited() {}
    } waited{w0};
    memsync_lock_wait_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - waited.t).count();
    const uint32_t g = host->maps_generation();
    if (g == generation) return;
    generation = g;
    static thread_local std::vector<std::array<uint64_t, 2>> list(8192);
    int n;   // (longshot #3435: a full list left the highest pools out, so it is asked again, twice as long)
    while ((n = host->gpu_pools(reinterpret_cast<uint64_t(*)[2]>(list.data()), (int)list.size())) == (int)list.size())
        list.resize(list.size() * 2);
    // (2026-11-26, HK1, RX_VK_HEAP_KEEP; =0 off) the table made into the one replaced last time, kept: not a new ~140 KB block every
    // change of the mappings and the old one freed (47.log: ~1.1 GB a run made and freed here). Under sync_mu
    static std::vector<GuestPool> spare;
    static const bool keep = [] { const char* e = getenv("RX_VK_HEAP_KEEP"); return !e || atoi(e) != 0;   /* (on since 49.log) */ }();
    std::vector<GuestPool> next;
    if (keep) next.swap(spare), next.clear();
    next.reserve(n > 0 ? (size_t)n : 0);
    for (int i = 0; i < n; i++) {
        if (!list[i][1]) continue;
        GuestPool p;
        p.lo = list[i][0] & ~(align - 1);
        p.hi = (list[i][0] + list[i][1] + align - 1) & ~(align - 1);
        p.glo = list[i][0], p.ghi = list[i][0] + list[i][1];
        next.push_back(p);
    }
    std::sort(next.begin(), next.end(), [](const GuestPool& a, const GuestPool& b) { return a.lo != b.lo ? a.lo < b.lo : a.hi < b.hi; });
    GuestPool::link(next);   // (longshot #3435: the lookups' way past a short pool inside a long one)
    {   // (longshot) a line for each pool that came outside the page table's windows, the first 30 of them
        std::lock_guard ck(page_census_mu);
        for (const std::string& line : page_census.refresh(next)) logf("%s", line.c_str());
    }
    const auto w1 = std::chrono::steady_clock::now();
    std::lock_guard lk(pools_mu);
    memsync_lock_wait_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - w1).count();
    guest_pools.swap(next);
    if (keep) spare.swap(next);   // (the old table, now in next: under pools_mu still, which its readers hold)
    guest_pools_gen.fetch_add(1, std::memory_order_relaxed);
    last_pool = nullptr;
    std::fill(std::begin(pool_cache), std::end(pool_cache), nullptr);
    static int logged;
    if (logged++ < 8) logf_at(log_debug, "vk: %zu pools mapped", guest_pools.size());
}

// ---- page write generations ----
// Two levels over the guest's 512 GB (2^27 pages of 4 KB): chunks of 64K page generations made when a page of the
// chunk is first stamped, and the newest generation of each 2 MB region (512 pages), which lets a check skip a big
// texture's clean regions without looking at their pages. 0: never written.
namespace {
constexpr uint64_t kPageShift = 12, kChunkPages = 1u << 16, kRegionPages = 512;
constexpr uint64_t kPages = 1ull << 27;
std::vector<std::unique_ptr<uint32_t[]>> gen_chunks(kPages / kChunkPages);
std::vector<uint32_t> region_gen(kPages / kRegionPages);
// (and the generation every page of a region was written at, at least: a large stamp (a storage buffer a dispatch may
// write, hundreds of MB) marks whole regions, not 512 pages each; it took dispatches 8-150 ms)
std::vector<uint32_t> region_full(kPages / kRegionPages);
inline uint32_t load_u32(uint32_t& x) {
    return __atomic_load_n(&x, __ATOMIC_ACQUIRE);   // (std::atomic_ref: not in every C++ library, the PS5 SDK's among them)
}
inline void store_u32(uint32_t& x, uint32_t v) {
    __atomic_store_n(&x, v, __ATOMIC_RELEASE);
}
inline uint32_t page_gen(uint64_t p) {
    const auto& c = gen_chunks[p / kChunkPages];
    return std::max(c ? load_u32(c[p % kChunkPages]) : 0u, load_u32(region_full[p / kRegionPages]));
}
uint32_t gen_now = 1;
uint64_t pages_collected = 0;

void stamp_page(uint64_t p, uint32_t g) {
    if (p >= kPages) return;
    auto& c = gen_chunks[p / kChunkPages];
    if (!c) {
        c.reset(new uint32_t[kChunkPages]);
        std::fill(c.get(), c.get() + kChunkPages, 0u);
    }
    store_u32(c[p % kChunkPages], g);
    region_gen[p / kRegionPages] = g;
}
} // namespace

namespace {
/// (longshot) Whether addresses asked in ascending order fall in sorted, disjoint [lo, hi) ranges: a cursor that only
/// moves forward, one pass over the ranges for a whole scan, where a binary search for every page cost log2(ranges)
/// compares each (the collections give their pages in address order: host/rx_backend.c's collect_in walks sorted, merged
/// ranges, hos_gpu_guest_ranges' for memory_collect_written, and capture_make's own `mirrored` list for the pages of a
/// Capture, which capture_make's staging and take_capture walk). An address below the last one asked searches again: any
/// order, the same answer
struct RangeWalk {
    const std::vector<std::pair<uint64_t, uint64_t>>& r;
    size_t next = 0;   // (the first range that starts past the last address asked)
    uint64_t last = 0;
    bool in(uint64_t a) {
        if (a < last) next = (size_t)(std::upper_bound(r.begin(), r.end(), std::make_pair(a, ~uint64_t(0))) - r.begin());
        else
            while (next < r.size() && r[next].first <= a) next++;
        last = a;
        return next && a < r[next - 1].second;
    }
};
void cap_view_bump();   // (defined with cap_view_gen below)
}
const std::vector<std::pair<uint64_t, uint64_t>>& capture_ranges_merged();
void shadow_written(const uint32_t* pages, int64_t n);   // (the write-back's diff, below: pages the captures took)
void shadow_written_collected(const uint32_t* pages, int64_t n);   // (the write-back's diff, below: pages the collection found)
void memory_collect_written() {
    uint32_t* pages = nullptr;
    const uint32_t ec_gen = early_check_collect_begin();   // (longshot #977, RX_VK_LOG_EARLY_CHECK: the CPU's writes, from here on)
    const int64_t n = host->collect_written(&pages);
    if (ec_gen) early_check_cpu_pages(pages, n, true, ec_gen);   // (takes ec_mu)
    if (n > 0) {
        const uint32_t g = ++gen_now;
        // (the captured ranges once a call: a lock, a pool-list refresh and three searches for every dirty page cost the
        // replay thousands of lock cycles a submit, the cost that retired gpu_pages' lock below)
        RangeWalk in_capture{capture_ranges_merged()};
        for (int64_t i = 0; i < n; i++) {
            const uint64_t guest = (uint64_t)pages[i] << kPageShift;
            if (in_capture.in(guest)) {   // (written after its submit's capture: the next capture takes it, as it is then)
                uint64_t avail = 0;
                if (const uint8_t* q = host->gpu_ptr(guest, &avail)) host->mark_written(q, 4096);
                continue;
            }
            stamp_page(pages[i], g);
        }
        pages_collected += (uint64_t)n;
        cap_view_bump();
        // (longshot) every page the CPU wrote, captured later or not: unknown to the write-back diff's shadows before this
        // recording's write-back. With RX_VK_CAPTURE=0 this is the only report of the game's writes (capture_make returns
        // first); with captures, it is the pages written after this submission's capture (PR 1109's review)
        shadow_written_collected(pages, n);
    }
    if (pages) host->free_pages(pages);
}
uint32_t memory_generation() {
    return gen_now;
}
bool memory_written_since(uint64_t guest, uint64_t size, uint32_t gen) {
    if (!size) return false;
    const uint64_t p0 = guest >> kPageShift, p1 = std::min((guest + size - 1) >> kPageShift, kPages - 1);
    for (uint64_t r = p0 / kRegionPages; r <= p1 / kRegionPages; r++) {
        if (region_gen[r] <= gen) continue;
        if (load_u32(region_full[r]) > gen) return true;
        const uint64_t a = std::max(p0, r * kRegionPages), b = std::min(p1, r * kRegionPages + kRegionPages - 1);
        for (uint64_t p = a; p <= b; p++)
            if (page_gen(p) > gen) return true;
    }
    return false;
}
void memory_written_runs(uint64_t guest, uint64_t size, uint32_t gen, std::vector<std::pair<uint64_t, uint64_t>>& out) {
    if (!size) return;
    const uint64_t p0 = guest >> kPageShift, p1 = std::min((guest + size - 1) >> kPageShift, kPages - 1);
    for (uint64_t r = p0 / kRegionPages; r <= p1 / kRegionPages; r++) {
        if (region_gen[r] <= gen) continue;
        const uint64_t a = std::max(p0, r * kRegionPages), b = std::min(p1, r * kRegionPages + kRegionPages - 1);
        for (uint64_t p = a; p <= b; p++) {
            if (page_gen(p) <= gen) continue;
            const uint64_t lo = std::max(p << kPageShift, guest) - guest;
            const uint64_t hi = std::min((p + 1) << kPageShift, guest + size) - guest;
            if (!out.empty() && out.back().second == lo) out.back().second = hi;
            else out.push_back({lo, hi});
        }
    }
}
void memory_drop_shadow(uint64_t guest, uint64_t size);
// (a GPU write: RX_VK_GPU_PAGES=1 notes the pages, and the mirror syncs that copy the CPU's version of one over the
// mirror are counted (the GPU's bytes in that page replaced by what guest memory or a capture held: a page the CPU
// and the GPU both write). ~1M a race, no effect seen; off by default: its lock on every dirty page cost the replay)
std::mutex gpu_pages_mu;
std::unordered_map<uint32_t, uint32_t> gpu_pages;   // page -> the generation of the GPU's last write
int64_t st_sync_gpu_pages, st_sync_gpu_live;
bool gpu_pages_on() {
    static const bool v = env_on("RX_VK_GPU_PAGES");
    return v;
}
// (longshot, RX_VK_UB_SNAPSHOT's guard) The GPU writes this thread's recordings have noted that guest memory may not have
// yet: memory_stamp_gpu's (storage buffers a draw or a dispatch writes, buffer copies and fills, texture-to-buffer copies)
// and memory_note_gpu_write's (bare and wide storage ranges). A uniform range among them is bound in place, where the GPU
// reads it after that write in the queue's order, and not copied from guest memory and the captures, which do not have
// the GPU's bytes (uniform_range). The submission being recorded keeps its own in all its parts: split_part runs
// memory_begin_submission at every part, and a part's GPU work has not necessarily run when the next part is recorded; a
// burst's next submit goes on in the same recording. At a submission's start (memory_gpu_writes_begin: run_submit's new
// recording, the present's, bench_replay's) the last one's take its timeline value, and each is let go once the GPU has
// done its submission (mem_completed, as of the part being recorded): its bytes are in guest memory by then, copied back
// from the mirrors at each part's end or written there in place. Not covered: a range memory_note_gpu_write noted where
// the GPU writes past what is copied back (its pool keeps its mirror: gpu_only), once its submission is done. Kept for good,
// such a range would bind in place memory the game fills again itself, the rewritten uniforms the snapshot is for. Noted
// only with the snapshot on (uniform_snapshot_on: nothing else asks). A parallel replay is not made then (RX_VK_PARALLEL,
// off by default: par_snapshot_serial in vk_replay.cpp records each command buffer on the replay thread); a segment's
// thread notes nothing all the same, and the guard is not asked while segments record
struct GpuWrite { uint64_t lo, hi, value; };   // ([lo, hi) in guest memory; its submission's timeline value: UINT64_MAX while it is the one recorded)
thread_local std::vector<GpuWrite> gpu_writes;   // (by lo, apart: merged where they meet, under the later submission's value)
thread_local uint64_t gpu_writes_lo = UINT64_MAX, gpu_writes_hi = 0;   // (all of them within: most uniforms are elsewhere)
thread_local uint64_t gpu_writes_value = 0;   // (the timeline value the notes of the submission being recorded saw)
void memory_gpu_writes_begin() {
    uint64_t lo = UINT64_MAX, hi = 0;
    size_t kept = 0;
    for (GpuWrite w : gpu_writes) {
        if (w.value == UINT64_MAX) w.value = gpu_writes_value;   // (the last submission's own)
        if (w.value <= mem_completed) continue;                  // (done on the GPU: guest memory has the bytes)
        lo = std::min(lo, w.lo), hi = std::max(hi, w.hi);
        gpu_writes[kept++] = w;
    }
    gpu_writes.resize(kept);
    gpu_writes_lo = lo, gpu_writes_hi = hi, gpu_writes_value = 0;
}
void memory_gpu_writes_note(uint64_t guest, uint64_t size) {
    static const bool on = uniform_snapshot_on();
    if (!on || !guest || !size || par_active.load(std::memory_order_relaxed)) return;
    uint64_t lo = guest, hi = guest + size;
    gpu_writes_lo = std::min(gpu_writes_lo, lo), gpu_writes_hi = std::max(gpu_writes_hi, hi);
    gpu_writes_value = std::max(gpu_writes_value, mem_rec_value);
    // (the first that reaches lo, and those after it that begin by hi: one range with it, the submission being recorded's)
    const auto it = std::lower_bound(gpu_writes.begin(), gpu_writes.end(), lo, [](const GpuWrite& w, uint64_t at) { return w.hi < at; });
    auto end = it;
    for (; end != gpu_writes.end() && end->lo <= hi; ++end) lo = std::min(lo, end->lo), hi = std::max(hi, end->hi);
    if (it == end) {
        gpu_writes.insert(it, {lo, hi, UINT64_MAX});
    } else {
        *it = {lo, hi, UINT64_MAX};
        gpu_writes.erase(it + 1, end);
    }
}
/// 0: no GPU write guest memory may not have; 1: one in the submission being recorded; 2: one in an earlier submission the
/// GPU has not done yet
int memory_gpu_written(uint64_t guest, uint64_t size) {
    if (!guest || !size || guest >= gpu_writes_hi || guest + size <= gpu_writes_lo) return 0;
    int got = 0;   // (the first that ends past guest, and those after it that begin before the range's end)
    for (auto it = std::upper_bound(gpu_writes.begin(), gpu_writes.end(), guest, [](uint64_t at, const GpuWrite& w) { return at < w.hi; });
         it != gpu_writes.end() && it->lo < guest + size; ++it) {
        if (it->value == UINT64_MAX) return 1;
        if (it->value > mem_completed) got = 2;
    }
    return got;
}
bool memory_gpu_writes_any() { return !gpu_writes.empty(); }
void memory_stamp_gpu(uint64_t guest, uint64_t size) {
    if (!size) return;
    memory_gpu_writes_note(guest, size);
    memory_stamp(guest, size);
    if (!gpu_pages_on()) return;
    std::lock_guard lk(gpu_pages_mu);
    const uint64_t p0 = guest >> kPageShift, p1 = (guest + size - 1) >> kPageShift;
    if (p1 - p0 > 4096) return;   // (big copies: not tracked)
    for (uint64_t p = p0; p <= p1; p++) gpu_pages[(uint32_t)p] = gen_now;
    if (gpu_pages.size() > 2000000) gpu_pages.clear();
}
bool gpu_page(uint64_t page) {
    if (!gpu_pages_on()) return false;
    std::lock_guard lk(gpu_pages_mu);
    return gpu_pages.count((uint32_t)page) != 0;
}

// (RX_VK_PROTECT_BARE=1, an experiment for the one-frame foliage flicker and the floating trees) The ranges a shader writes
// through a table pointer (vk_draw.cpp: a bare entry, only its first 64 bytes marked written) are GPU-written pages the
// mirror syncs know nothing of: a CPU write anywhere on such a page copied the CPU's whole page over the GPU's records
// (NX2navi found the same: "trees drawn from records lost that way stretched into columns reaching the sky", and culled
// foliage drew garbage for a frame). Pages noted here keep the GPU's version when the CPU also wrote them since the
// pool's last sync. Nothing is copied back to guest memory (that overwrote the CPU's own data beside them once).
std::mutex prot_mu;
std::unordered_map<uint32_t, uint32_t> prot_pages;   // page -> gen_now when a shader last wrote through it
std::atomic<int64_t> st_prot_kept{0};
bool protect_bare_on() {
    static const bool v = getenv("RX_VK_PROTECT_BARE") && getenv("RX_VK_PROTECT_BARE")[0] == '1';
    return v;
}
bool prot_page_since(uint64_t page, uint32_t synced) {
    std::lock_guard lk(prot_mu);
    const auto it = prot_pages.find((uint32_t)page);
    return it != prot_pages.end() && it->second >= synced;
}
void memory_protect_gpu(uint64_t guest, uint64_t size) {
    if (!size || !protect_bare_on()) return;
    const uint64_t p0 = guest >> kPageShift, p1 = (guest + size - 1) >> kPageShift;
    if (p1 - p0 > 16384) return;   // (64 MB at most: a guess past that is not the GPU's records)
    std::lock_guard lk(prot_mu);
    for (uint64_t p = p0; p <= p1; p++) prot_pages[(uint32_t)p] = gen_now;
    if (prot_pages.size() > 4000000) prot_pages.clear();
}

void memory_stamp(uint64_t guest, uint64_t size) {
    if (!size) return;
    {   // (RX_VK_LOG_STAMP=<lo>:<hi> (hex guest addresses): the stamps there, 300 lines, with their callers)
        static const std::pair<uint64_t, uint64_t> range = [] {
            unsigned long long a = 0, b = 0;
            if (const char* e = getenv("RX_VK_LOG_STAMP")) sscanf(e, "%llx:%llx", &a, &b);
            return std::pair<uint64_t, uint64_t>{a, b};
        }();
        static int logged;
        if (range.second && guest < range.second && guest + size > range.first && logged++ < 300)
            logf("vk: stamp %#llx +%#llx (gen %u) from %p", (unsigned long long)guest, (unsigned long long)size, gen_now + 1,
                 __builtin_return_address(0));
    }
    memory_drop_shadow(guest, size);   // (a write the capture did not take: guest memory is newer than its copy)
    const uint32_t g = ++gen_now;
    const uint64_t p0 = guest >> kPageShift, p1 = std::min((guest + size - 1) >> kPageShift, kPages - 1);
    for (uint64_t p = p0; p <= p1;) {
        if (p % kRegionPages == 0 && p + kRegionPages - 1 <= p1) {   // (a whole region)
            store_u32(region_full[p / kRegionPages], g);
            region_gen[p / kRegionPages] = g;
            p += kRegionPages;
            continue;
        }
        stamp_page(p++, g);
    }
    cap_view_bump();   // (a replay read's cached page is this generation's answer, not the one from before the write)
}
uint64_t memory_pages_collected() {
    return pages_collected;
}

// ---- submit-time capture ----
// MKW writes some of a frame's data in place right after its submit (the console's GPU has read it by then). The
// replay records a submit later, and the mirrors were filled from guest memory as it was then: a frame's terrain
// tiles read the next one's constants and flashed as walls. The pages are now copied as they are at the submit.
namespace {
struct Capture {
    std::vector<uint32_t> pages;     // (written since the last submit)
    std::vector<uint32_t> copied;    // (those copied, in order)
    std::vector<uint32_t> slots;     // (and where each is in the buffer: 4 KB a slot, the page's index in pages)
    // (copied by the submitting thread straight into the buffer the GPU copies the mirrors' pages from, in cached host
    // memory: the replay's own copy of them into one was ~0.6 ms a submit once the game's small pools were captured)
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation alloc = nullptr;
    void* map = nullptr;
    uint64_t bsize = 0;
    size_t nbytes = 0;
    std::vector<uint32_t> late;      // (indices into pages: copied again by the replay once late_value is done)
    std::vector<uint64_t> late_pv;   // (each late page's own write-back, beside late: RX_VK_LATE_DEFER, late_defer_split)
    uint64_t late_value = 0;
    uint64_t late_done = 0;          // (the GPU's progress when it was made: the late pages' fix)
    // (longshot) "shadow staging": the texture pages of this capture, copied from guest memory into ordinary cached RAM too, for
    // take_capture's texture shadow to read instead of the buffer above (often write-combined here: CPU reads ~0.3 GB/s).
    // sidx[i] = the staging slot of pages[i] (4 KB a slot), or -1: that page is read from the buffer. Empty sidx: no staging.
    std::unique_ptr<uint8_t[]> stage;
    size_t stage_bytes = 0;
    std::vector<int32_t> sidx;
    bool buf_cached = false;   // (its capture buffer's memory is HOST_CACHED: for the staging log line)
};
// (the staging blocks, kept for the next capture: a fresh 20 MB block is ~5000 page faults on the game's thread)
std::mutex stage_mu;   // (a leaf lock)
std::vector<std::pair<std::unique_ptr<uint8_t[]>, size_t>> stage_free;
size_t stage_free_bytes = 0;
bool stage_on() {   // (RX_VK_SHADOW_STAGE=0 / off / false / no: the shadow reads the capture buffer, as before)
    static const bool on = [] { const char* e = getenv("RX_VK_SHADOW_STAGE"); return !e || !env_value_off(e); }();   // (on unless an off value: env_value_off)
    return on;
}
bool stage_get(Capture& c, size_t need) {   // (a block of at least need bytes into c: a kept one, else a new one)
    {
        std::lock_guard lk(stage_mu);
        size_t best = stage_free.size();
        for (size_t i = 0; i < stage_free.size(); i++)
            if (stage_free[i].second >= need && (best == stage_free.size() || stage_free[i].second < stage_free[best].second)) best = i;
        if (best < stage_free.size()) {
            c.stage = std::move(stage_free[best].first), c.stage_bytes = stage_free[best].second;
            stage_free_bytes -= c.stage_bytes;
            stage_free.erase(stage_free.begin() + best);
            return true;
        }
    }
    const size_t sz = (need + (1u << 20) - 1) & ~size_t((1u << 20) - 1);   // (rounded to 1 MB: blocks of near sizes fit each other)
    c.stage.reset(new (std::nothrow) uint8_t[sz]);
    c.stage_bytes = c.stage ? sz : 0;
    return c.stage != nullptr;
}
void stage_put(Capture& c) {   // (the block back to the kept ones, at most four and 96 MB; else freed)
    c.sidx.clear();
    if (!c.stage) return;
    std::lock_guard lk(stage_mu);
    static const bool low_spec = env_on("RX_VK_LOW_SPEC");   // (RAM the tight resource there: no block kept)
    if (!low_spec && stage_free.size() < 4 && stage_free_bytes + c.stage_bytes <= (96ull << 20)) {
        stage_free_bytes += c.stage_bytes;
        stage_free.emplace_back(std::move(c.stage), c.stage_bytes);
    }
    c.stage.reset(), c.stage_bytes = 0;
}
std::mutex cap_mu;
std::deque<std::unique_ptr<Capture>> captures;
std::vector<std::unique_ptr<Capture>> spare;   // (taken ones, their buffers kept)
// ---- the captures' pages, for the mirror syncs ----
// A capture takes the pages written since the last submit; a pool its submission does not bind is synced at a later
// one, whose capture does not have those pages: copied from guest memory as it was at that replay, by when MKW had
// rewritten them for a later frame (it writes several submits ahead of the replay), a frame's objects drew with
// another one's transforms and instance data (the one-frame flashes). Each page a capture took is in a table by page:
// the capture (the generation its take stamped the pages with) and the page's slot in that capture's buffer. The
// entry holds while the page's generation is still that one (a later capture re-takes the page, a write the captures
// did not take (memory_stamp) makes guest memory newer) and the capture's buffer is kept (the last kKeep captures, and
// until the work that copies from it is done); a sync copies a dirty page from there, else from guest memory.
// (A flat table and generations: the hash maps' node allocations took ~0.7 ms a submit, the replay's.)
// (RX_VK_SYNC_LIVE=1: dirty pages not in their submission's capture read from guest memory, as before)
struct CapEntry { uint32_t gen, slot; };
constexpr uint64_t kCapChunkPages = 1u << 16;   // (a chunk of the table: 256 MB of guest memory, made when first used)
std::vector<std::unique_ptr<CapEntry[]>> cap_table;
inline CapEntry cap_entry(uint64_t page) {
    const uint64_t c = page / kCapChunkPages;
    if (c >= cap_table.size() || !cap_table[c]) return {0, 0};
    return cap_table[c][page % kCapChunkPages];
}
inline void cap_entry_set(uint64_t page, CapEntry e) {
    const uint64_t c = page / kCapChunkPages;
    if (c >= cap_table.size()) cap_table.resize(c + 1);
    if (!cap_table[c]) {
        cap_table[c].reset(new CapEntry[kCapChunkPages]);
        std::memset(cap_table[c].get(), 0, kCapChunkPages * sizeof(CapEntry));
    }
    cap_table[c][page % kCapChunkPages] = e;
}
// (each kept capture's copy on the GPU, by its generation)
struct CapBuf { uint64_t value; VkBuffer buffer; VmaAllocation alloc; uint64_t size; void* map; uint64_t last_use = 0; };
std::map<uint32_t, CapBuf> cap_bufs;
uint64_t cap_bytes = 0;
constexpr size_t kKeep = 24;
constexpr uint64_t kCapBytesMax = 768ull << 20;   // (and no more than this in them: loads capture hundreds of MB)
// (2026-11-29, CG1: the capture on the base PS5, for the render thread, RX_VK_ASYNC. The kept captures' 768 MB and the spares sat
// on top of a title that runs at 400-900 MB free (lsfg12, declogs/1.log). Here the kept captures' bytes follow free memory:
// 768 MB with reserve + band + 512 free, 256 over reserve + band, 128 over the reserve, 32 under it, none in the memory guard's
// emergency; the spares at most a quarter of that. A capture past it is retired once the GPU is done with it, as past 768 before.
// Only with RX_VK_CAPTURE=1: off, nothing here runs)
uint64_t cap_kept_max() {
#ifdef __PROSPERO__
    if (hos_ps5_mem_emergency()) return 0;
    const uint64_t room = hos_ps5_direct_room(), r = ps5_tex_reserve(), band = ps5_evict_band();
    // (CG1b, declogs/2.log: free memory sat at 1,470-1,690 and the level went 768 / 256 / 768 every few seconds: a level is left
    // downward at its line, upward only 128 MB over it)
    static uint64_t level = kCapBytesMax;
    const uint64_t up = 128ull << 20;
    const auto line_of = [&](uint64_t lv) { return lv == kCapBytesMax ? r + band + (512ull << 20) : lv == (256ull << 20) ? r + band : r; };
    const uint64_t want = room >= r + band + (512ull << 20) ? kCapBytesMax : room >= r + band ? 256ull << 20
                        : room >= r ? 128ull << 20 : 32ull << 20;
    if (want < level || (want > level && room >= line_of(want) + up)) level = want;
    const uint64_t v = level;
    static uint64_t told = ~0ull;
    static int told_n = 0;
    if (v != told && told_n < 200) {
        told = v, told_n++;
        logf("vk: free memory %llu MB: kept captures at most %llu MB, spares %llu MB (CG1)", (unsigned long long)(room >> 20),
             (unsigned long long)(v >> 20), (unsigned long long)(v / 4 >> 20));
    }
    return v;
#else
    return kCapBytesMax;
#endif
}
// (retired buffers, for the next captures: making and freeing a 5 MB buffer every submit cost the replay too)
struct FreeBuf { VkBuffer buffer; VmaAllocation alloc; void* map; uint64_t size; };
std::vector<FreeBuf> cap_free;
uint64_t cur_cap_value = 0;   // (the submission being recorded: what its syncs' copies wait for)
uint32_t cur_cap_gen = 0;     // (its capture's generation)
bool sync_live() {
    static const bool v = env_on("RX_VK_SYNC_LIVE");
    return v;
}
std::atomic<bool> cap_shutting_down{false};     // (set under cap_free_mu when the process starts to exit: after it no worker touches cap_free)
std::mutex cap_free_mu;   // (the submitting threads take buffers from cap_free, the replay gives them back)
// The worker owns its reservation until it has published or discarded its buffer.
int cap_prewarm_busy = 0;   // (cap_free_mu, also the class flags and reserved bytes)
bool cap_prewarm_class_busy[4]{};
uint64_t cap_reserved_bytes = 0;
#ifndef _WIN32
std::condition_variable cap_workers_done;
#endif
uint64_t cap_free_bytes = 0;   // (cap_free_mu)
// (the spare buffers: 12 and, on a card of 6 GB or less, 32 MB of them; RX_VK_CAP_SPARE_MB=<n>: that many, 0: as before.
// After a load the retired ones, 40-60 MB each, stayed as spares for good)
uint64_t cap_spare_max() {
    static const uint64_t v = [] {
        if (const char* e = getenv("RX_VK_CAP_SPARE_MB")) return e[0] && atoll(e) ? (uint64_t)atoll(e) << 20 : ~0ull;
        uint64_t used = 0, allowed = 0;
        return vram_usage(&used, &allowed) && allowed <= (6ull << 30) + (512ull << 20) ? 32ull << 20 : ~0ull;
    }();
    return v;
}
void cap_buf_free(VkBuffer buffer, VmaAllocation alloc, void* map, uint64_t size, bool from_worker = false) {
    {
        std::lock_guard lk(cap_free_mu);
        if (from_worker && cap_shutting_down.load()) return;
        const bool pressure = linux_pressure_shortfall() != 0;
        const uint64_t limit = std::min<uint64_t>(std::min<uint64_t>(cap_spare_max(), (pressure ? 32ull : 768ull) << 20),
#ifdef __PROSPERO__
                                                  cap_kept_max() / 4);   // (CG1)
#else
                                                  ~0ull);
#endif
        const uint64_t pending = cap_reserved_bytes - (from_worker ? size : 0);
        const int workers = cap_prewarm_busy - (from_worker ? 1 : 0);
        if (!(from_worker && pressure) && cap_free.size() + workers < 12 && size <= (256ull << 20) &&
            cap_free_bytes + size + pending <= limit) {
            cap_free.push_back({buffer, alloc, map, size});
            cap_free_bytes += size;
            return;
        }
    }
    destroy_buffer(buffer, alloc);
}
void cap_buf_retire(std::map<uint32_t, CapBuf>::iterator it) {
    cap_bytes -= it->second.size;
    cap_buf_free(it->second.buffer, it->second.alloc, it->second.map, it->second.size);
    cap_bufs.erase(it);
}
void cap_free_trim(uint64_t keep_bytes) {
    std::lock_guard lk(cap_free_mu);
    while (!cap_free.empty() && cap_free_bytes > keep_bytes) {
        const FreeBuf f = cap_free.back();
        cap_free.pop_back();
        cap_free_bytes -= std::min(cap_free_bytes, f.size);
        destroy_buffer(f.buffer, f.alloc);
    }
}
// (a capture's buffer by its size class: 2, 4, 8, then 16 MB and up to the MB. It was never under 16 MB, for captures of ~1 MB:
// 25 kept ones were 413 MB of host-cached system memory, all resident, and three to a 64 MB block left 14 MB of each unused.
// RX_VK_CAP_MIN_MB=<n>: the smallest (2), 16: as before. From 16 MB each has a memory object of its own: RX_VK_CAP_BLOCKS=1: not)
uint64_t cap_buf_size(uint64_t need) {
    static const uint64_t min = (getenv("RX_VK_CAP_MIN_MB") ? (uint64_t)std::max(1, atoi(getenv("RX_VK_CAP_MIN_MB"))) : 2u) << 20;
    uint64_t s = min;
    while (s < need && s < (16ull << 20)) s <<= 1;
    if (s >= need) return s;
    // (longshot: above 16 MB in classes of 32, 64, 128 and 256 MB, so that a buffer given back fits the next capture)
    static const bool keep_old = env_on("RX_VK_CAPTURE_KEEP_OLD");
    if (!keep_old)
        for (const uint64_t cm : {32, 64, 128, 192, 256})   // (stutter: 192 added, a 130-158 MB capture took the 256 MB class)
            if ((uint64_t)cm << 20 >= need) return (uint64_t)cm << 20;
    return (need + (1u << 20) - 1) & ~((1ull << 20) - 1);
}
// (longshot, RX_VK_CAP_PREWARM, on by default since the stutter fix; =0: off) The big capture buffers made ahead, on a worker thread. A capture of a scene load holds
// 16 to 256 MB of the pages the game wrote (texture storage), and its buffer was made on the game's thread, inside capture_make:
// AMD's driver commits and clears a host-visible memory object when it is allocated, ~0.8 ms a MB, and the log's isolated spikes
// ("memory sync ... capture 66.8", "capture 107.7", "capture 22.6", "capture 17.4": 5 in a session, each at a load, none in steady
// play) are that, in proportion to the class (128, 64 and 32 MB classes, and 128, 64 MB). The spares only come back from a capture
// retired past the 24 kept ones, of whatever size that one was, so a big class is rarely there when a load asks for it. With this
// a spare of each class of 32, 64 and 128 MB is made in the background once, and again as soon as one is taken.
bool cap_prewarm_on() {
    // (stutter: on by default now; RX_VK_CAP_PREWARM=0 turns it off. The log at the scene loads: "capture ... the buffer of 32/64/256 MB 13-41 ms")
    static const bool v = [] {
        const char* e = getenv("RX_VK_CAP_PREWARM");
        const bool on = !e || atoi(e) != 0;
        logf("vk: capture buffer prewarm (32, 64, 128 MB spares made on a worker) %s (RX_VK_CAP_PREWARM)", on ? "on" : "off");
        return on;
    }();
    return v;
}
bool late_fix_on();   // (below)
// (longshot: storage and an address too with the late pages' fix, which writes the write-backs' words into a capture's buffer)
VkBufferUsageFlags cap_usage() {
    static const VkBufferUsageFlags u = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        (late_fix_on() ? VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0);
    return u;
}
void cap_exit_note() {
#ifdef _WIN32
    // ExitProcess has already terminated the DLL's other threads, possibly inside this mutex.
    cap_shutting_down = true;
#else
    std::unique_lock lk(cap_free_mu);
    cap_shutting_down = true;
    cap_workers_done.wait(lk, [] { return cap_prewarm_busy == 0; });
#endif
}
int cap_prewarm_index(uint64_t size) { return size <= (32ull << 20) ? 0 : size <= (64ull << 20) ? 1 : size <= (128ull << 20) ? 2 : size <= (192ull << 20) ? 3 : -1; }
void cap_spare_make(uint64_t size, int index) {
    VkBuffer b = VK_NULL_HANDLE;
    VmaAllocation a = nullptr;
    void* m = nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    if (!cap_shutting_down.load() && create_buffer_cached(size, cap_usage(), b, a, &m, !env_on("RX_VK_CAP_BLOCKS")) && m) {
        static std::atomic<int> told{0};
        if (told++ < 8)
            logf("vk: a %llu MB capture buffer made ahead in %.1f ms, off the game's thread", (unsigned long long)(size >> 20),
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        // (a spare, within the same limits as any other: past them it is let go. Not once the process is exiting: the list and the device
        // may be going, and the memory goes with the process)
        cap_buf_free(b, a, m, size, true);
    }
    std::lock_guard lk(cap_free_mu);
    cap_reserved_bytes -= size;
    cap_prewarm_class_busy[index] = false;
    --cap_prewarm_busy;
#ifndef _WIN32
    if (!cap_prewarm_busy) cap_workers_done.notify_all();
#endif
}
/// A spare of at least `size` (32, 64 or 128 MB classes only) is there, or one of its class is being made (cap_free_mu held)
void cap_prewarm_class(uint64_t size) {
    const int index = cap_prewarm_index(size);
    if (index < 0 || cap_shutting_down.load() || linux_pressure_shortfall()) return;
    static const uint64_t kCls[4] = {32, 64, 128, 192};
    const uint64_t cls = kCls[index];
    const uint64_t bytes = cls << 20;
    for (const FreeBuf& f : cap_free)
        if (f.size >= bytes) return;
    if (cap_prewarm_class_busy[index] || cap_prewarm_busy >= 3 || cap_free.size() + cap_prewarm_busy >= 12) return;
    if (cap_free_bytes + cap_reserved_bytes + bytes > std::min<uint64_t>(cap_spare_max(), 768ull << 20)) return;
    static const bool exit_hook = [] { return std::atexit(cap_exit_note) == 0; }();
    if (!exit_hook) return;
    cap_reserved_bytes += bytes;
    ++cap_prewarm_busy;
    cap_prewarm_class_busy[index] = true;
    try {
        std::thread(cap_spare_make, bytes, index).detach();
    } catch (...) {   // (no thread: no spare, the capture goes on)
        cap_prewarm_class_busy[index] = false;
        --cap_prewarm_busy;
        cap_reserved_bytes -= bytes;
    }
}
bool cap_buf_get(uint64_t need, VkBuffer& buffer, VmaAllocation& alloc, void*& map, uint64_t& size) {
    const uint64_t wanted = cap_buf_size(need);
    auto take_spare = [&](bool any_size) {
        std::lock_guard lk(cap_free_mu);
        static bool first = true;
        if (first) {
            first = false;
            for (uint64_t c : {32ull << 20, 64ull << 20, 128ull << 20, 192ull << 20}) cap_prewarm_class(c);
        }
        size_t best = cap_free.size();
        for (size_t i = 0; i < cap_free.size(); ++i) {
            const uint64_t bytes = cap_free[i].size;
            // The load's large spare would be tied up for another 24 submissions.
            if (!any_size && bytes >= (32ull << 20) && bytes > 2 * wanted) continue;
            if (bytes >= need && (best == cap_free.size() || bytes < cap_free[best].size)) best = i;
        }
        if (best == cap_free.size()) return false;
        const FreeBuf f = cap_free[best];
        buffer = f.buffer, alloc = f.alloc, map = f.map, size = f.size;
        cap_free_bytes -= size;
        cap_free.erase(cap_free.begin() + (ptrdiff_t)best);
        if (!any_size && wanted >= (32ull << 20)) cap_prewarm_class(wanted);
        return true;
    };
    // Reuse any suitable buffer immediately on a tight budget, including while Linux is reclaiming RAM.
    if (take_spare(linux_pressure_shortfall() || cap_spare_max() <= (32ull << 20))) return true;
    size = wanted;
    map = nullptr;
    // Retirements can add a suitable spare while the driver is allocating.
    if (create_buffer_cached(size, cap_usage(), buffer, alloc, &map,
                             size >= (16ull << 20) && !env_on("RX_VK_CAP_BLOCKS"))) return true;
    if (take_spare(true)) return true;
    if (size == need) return false;
    size = need;
    return create_buffer_cached(size, cap_usage(), buffer, alloc, &map, false);
}
std::vector<std::pair<uint64_t, uint64_t>> cap_ranges;   // (the mirrored pools the captures take, as of the last one)
std::mutex cap_ranges_mu;
uint64_t cap_ranges_ver = 1;   // (any of the captures' range lists changed: cap_ranges_mu)
// doc: docs/design.md#4-the-lessons-from-mkw-as-rules-here (rule 2: nothing the replay reads comes from live guest memory)
// (and the game's pools up to RX_VK_CAPTURE_POOL_MB (default 64; 0: none) from when they are made, mirrored or not:
// pools are imported, and mirrored, at the replay's first binding of them, two presents behind the game, and the
// captures taken before that left them out. MK World moves its per-frame data to a new pool every so many frames:
// the new pool's mirror was filled and synced from the game's memory as it was at the replay, its next frames' data
// in it already, until a mirror made the slow way published the list again (seconds): shadows dark below a line,
// the picture cyan below one, in bursts every 30 or 60 frames. The bigger pools hold textures, whose storage the
// capture takes anyway.)
// (RX_VK_CAPTURE_EAGER=<n>: only for their first n captures. Off: pools made at the load are bound by the menus much
// later, and they flashed (30 in the main menu); and the pages the captures copy are almost all the mirrored pools'
// anyway)
std::vector<std::pair<uint64_t, uint64_t>> pool_cap_ranges;   // (merged; cap_ranges_mu)
uint32_t pool_cap_gen = 0;
uint64_t captures_made = 0, pool_cap_built = 0;              // (cap_ranges_mu)
// (longshot) how many captures have been begun (capture_make, before it collects the written pages), for any thread to
// read: what a thread wrote before it read N is in capture N+1, or in an older one (memory_captures_begun)
std::atomic<uint64_t> captures_begun{0};
std::unordered_map<uint64_t, uint64_t> pool_first_seen;     // (a pool's start -> the capture it was first seen at)
uint64_t capture_pool_max() {
    static const uint64_t v = (getenv("RX_VK_CAPTURE_POOL_MB") ? (uint64_t)atoll(getenv("RX_VK_CAPTURE_POOL_MB")) : 64) << 20;
    return v;
}
uint64_t eager_captures() {
    static const uint64_t v = getenv("RX_VK_CAPTURE_EAGER") ? (uint64_t)atoll(getenv("RX_VK_CAPTURE_EAGER")) : 0;
    return v;
}
void refresh_pool_ranges_locked() {   // (cap_ranges_mu held)
    if (!capture_pool_max()) return;
    const uint32_t g = host->maps_generation();
    const uint64_t expiry = eager_captures();
    static bool initialized = false;
    if (initialized && g == pool_cap_gen && (!expiry || captures_made - pool_cap_built < 64)) return;
    initialized = true;
    pool_cap_gen = g, pool_cap_built = captures_made;
    static std::vector<std::array<uint64_t, 2>> list(8192);
    int n;   // (longshot #3435: a full list left the highest pools out, so it is asked again, twice as long)
    while ((n = host->gpu_pools(reinterpret_cast<uint64_t(*)[2]>(list.data()), (int)list.size())) == (int)list.size())
        list.resize(list.size() * 2);
    std::vector<std::pair<uint64_t, uint64_t>> v;
    std::unordered_map<uint64_t, uint64_t> seen;
    v.reserve((size_t)std::max(n, 0));
    if (expiry) seen.reserve((size_t)std::max(n, 0));
    for (int i = 0; i < n; i++) {
        if (!list[i][1] || list[i][1] > capture_pool_max() || list[i][0] >= (1ull << 40)) continue;
        if (expiry) {
            const auto it = pool_first_seen.find(list[i][0]);
            const uint64_t first = it != pool_first_seen.end() ? it->second : captures_made;
            seen[list[i][0]] = first;
            if (captures_made - first >= expiry) continue;
        }
        v.push_back({list[i][0] & ~4095ull, (list[i][0] + list[i][1] + 4095) & ~4095ull});
    }
    if (expiry) pool_first_seen.swap(seen);
    std::sort(v.begin(), v.end());
    std::vector<std::pair<uint64_t, uint64_t>> m;
    for (const auto& r : v) {
        if (!m.empty() && r.first <= m.back().second) m.back().second = std::max(m.back().second, r.second);
        else m.push_back(r);
    }
    if (m != pool_cap_ranges) {
        pool_cap_ranges.swap(m);
        cap_ranges_ver++;
    }
}
bool capture_on() {
    static const bool on = [] {
        const char* e = getenv("RX_VK_CAPTURE");
        const bool v = e ? atoi(e) != 0 : true;
        logf("vk: submit-time capture of written pages %s", v ? "on" : "off");
        return v;
    }();
    return on;
}
std::atomic<bool> captures_seen{false};
std::atomic<uint64_t> cap_view_gen{1};   // (bumped when a capture is published or a page is stamped: cached reads go stale)
void cap_view_bump() { cap_view_gen.fetch_add(1, std::memory_order_release); }
double st_tk_all, st_tk_stamp, st_tk_copy, st_tk_late, st_tk_lock;   // (memory_take_capture's parts, ms)
int64_t st_tk_late_n;   // (the takes that waited for the GPU for their late pages)   // (a capture was ever made: the replay thread's; without it nothing owns pages)

// ---- texture storage in the capture ----
// The textures' storage the replay uploads from joins the capture, and what the capture took of it is kept (the
// shadow) for the uploads to read instead of guest memory: the storage as it was at its submit. MKW writes its terrain's
// height tiles (68 x 68 RGBA16, at new addresses every frame) for a frame and then rewrites them right after the
// submit; uploaded when the replay recorded the submit, from guest memory as it was by then, a frame's tiles could take
// another's heights. Measured at a snowy spot it is rare: of 107,000 pages the uploads read from the copies, 13 had
// been rewritten since their submit. In a Grand Prix it is what flashed: ~100 one-frame flashes a minute (giant
// stretched shapes over most of the picture, black or fog-coloured bands, a 30-frame rhythm), 9-18 rewritten pages of
// 800,000, and none with it on. On by default now that the guarded copy holds (a call, not inlined). (A page the game
// wrote and then freed is still marked: the copy commits it again, zeros, on first touch (commit_on_touch), which is
// what the mirrors must see of it; clearing the marks at the free lost that, and a Grand Prix loaded to a black
// screen.) RX_VK_TEX_CAPTURE=0: off.
bool tex_capture_on() {
    static const bool on = [] {
        const char* e = getenv("RX_VK_TEX_CAPTURE");
#ifdef __PROSPERO__
        // (CG1: off by default on the PS5: its shadow holds up to 256 MB of page copies, for MKW's terrain tiles rewritten after their
        // submit; RX_VK_TEX_CAPTURE=1: on)
        const bool v = (e ? atoi(e) != 0 : false) && capture_on();
#else
        const bool v = (e ? atoi(e) != 0 : true) && capture_on();
#endif
        logf("vk: texture storage in the submit-time capture %s", v ? "on" : "off");
        return v;
    }();
    return on;
}
std::vector<std::pair<uint64_t, uint64_t>> tex_cap_ranges;   // (texture storage the capture takes, merged; cap_ranges_mu)
std::mutex shadow_mu;   // (after pools_mu, before cap_ranges_mu)
struct ShadowPage {
    std::unique_ptr<uint8_t[]> b;
    uint64_t seq = 0;   // (the capture that took it)
};
std::unordered_map<uint32_t, ShadowPage> shadow;   // guest page -> its 4 KB as the last capture taken had it
std::unordered_map<uint32_t, uint32_t> shadow_regions;   // (2 MB region -> its pages in the shadow)
std::atomic<size_t> shadow_n{0};
uint64_t shadow_seq = 0;   // (captures taken)
// (256 MB: past it the pages no capture took in the last 64 go, the oldest first: those the game rewrites every frame
// stay; if none can go, a page is read from guest memory as before)
constexpr size_t kShadowMax = 65536;
std::map<uint64_t, std::pair<uint64_t, uint64_t>> tex_spans;   // lo -> (hi, the present a texture was last uploaded from it)
std::vector<std::pair<uint64_t, uint64_t>> tex_merged;          // (tex_spans merged; shadow_mu)
bool tex_spans_changed = false;
uint64_t tex_merged_bytes = 0;

void shadow_erase(uint32_t page) {   // (shadow_mu held)
    if (!shadow.erase(page)) return;
    auto r = shadow_regions.find(page >> 9);
    if (r != shadow_regions.end() && --r->second == 0) shadow_regions.erase(r);
    shadow_n--;
}
void shadow_drop_range(uint64_t lo, uint64_t hi) {   // (shadow_mu held)
    if (hi <= lo) return;
    for (uint64_t r = lo >> 21; r <= (hi - 1) >> 21; r++) {
        if (!shadow_regions.count((uint32_t)r)) continue;
        const uint64_t p0 = std::max(lo >> 12, r << 9), p1 = std::min((hi + 4095) >> 12, (r + 1) << 9);
        for (uint64_t p = p0; p < p1; p++) shadow_erase((uint32_t)p);
    }
}
/// (the spans unused for 1800 presents dropped with their shadow pages; the rest published for the capture)
void publish_tex_spans(uint64_t frame) {
    std::lock_guard lk(shadow_mu);
    // (a span ages by the present: looked over once a present, not at each of its ~20 submissions, which walked
    // the ~300 spans every time, 1 ms a frame on a Steam Deck)
    static uint64_t swept = ~0ull;
    if (frame != swept) {
        swept = frame;
        for (auto it = tex_spans.begin(); it != tex_spans.end();) {
            if (frame > it->second.second + 1800) {
                shadow_drop_range(it->first, it->second.first);
                it = tex_spans.erase(it);
                tex_spans_changed = true;
            } else {
                ++it;
            }
        }
    }
    if (!tex_spans_changed) return;
    tex_spans_changed = false;
    std::vector<std::pair<uint64_t, uint64_t>> v;
    for (const auto& [lo, e] : tex_spans) {
        if (!v.empty() && lo <= v.back().second) v.back().second = std::max(v.back().second, e.first);
        else v.push_back({lo, e.first});
    }
    tex_merged = v;
    tex_merged_bytes = 0;
    for (const auto& r : v) tex_merged_bytes += r.second - r.first;
    std::lock_guard lk2(cap_ranges_mu);
    tex_cap_ranges.swap(v);
    cap_ranges_ver++;
}
} // namespace

void memory_note_texture_upload(uint64_t guest, uint64_t size) {
    if (!size || guest >= (1ull << 40) || size > (1ull << 40) || !tex_capture_on()) return;   // (longshot: no wrap below)
    uint64_t lo, hi;
    {   // (the pool it is in, when that is at most 256 MB; else the 2 MB regions it spans)
        std::lock_guard lk(pools_mu);
        const long at = GuestPool::holding(guest_pools, guest, size);
        if (at >= 0 && guest_pools[at].hi - guest_pools[at].lo <= (256ull << 20)) {
            lo = guest_pools[at].lo, hi = guest_pools[at].hi;
        } else {
            lo = guest & ~((2ull << 20) - 1), hi = (guest + size + (2ull << 20) - 1) & ~((2ull << 20) - 1);
        }
    }
    const uint64_t frame = texture_frame_no();
    std::lock_guard lk(shadow_mu);
    auto [it, fresh] = tex_spans.try_emplace(lo, hi, frame);
    if (!fresh) {
        it->second.second = frame;
        if (it->second.first >= hi) return;
        it->second.first = hi;
    }
    tex_spans_changed = true;
}

/// A replay read of one page can reuse what the last read of that page decided, while the page's write generation and
/// the capture table are the ones that decision was made from.
bool submitted_page_reuse(uint64_t page, uint32_t page_gen, uint64_t view, uint64_t cached_page, uint32_t cached_gen,
                          uint64_t cached_view) {
    return cached_view != 0 && page == cached_page && page_gen == cached_gen && view == cached_view;
}
struct SubmittedPage {   // (a page no capture holds, as of pgen and view: the read from guest memory stands)
    uint64_t page = ~0ull;
    uint32_t pgen = 0;
    uint64_t view = 0;
};
// (longshot) 32 of them a thread, by page: a handle program reads a uniform word on one page and a storage buffer word on
// another, and with one page kept nearly every read missed and took pools_mu (program_for's answer handles). A page a
// capture holds is not kept: its words are copied from the capture under pools_mu at each read, not the whole 4 KB page
// into a copy of the thread's own (that copy was a third of the replay's thread in Kokiri Forest on NVIDIA Linux)
constexpr int kSubmittedPages = 32;
thread_local SubmittedPage submitted_pages[kSubmittedPages];
// (RX_VK_SUBMITTED_PAGES=1: one slot, every page in it, as before #1762)
inline SubmittedPage& submitted_page_for(uint64_t page) {   // (a page and its neighbours, and pages 32 apart, in different slots)
    static const bool one = getenv("RX_VK_SUBMITTED_PAGES") && atoi(getenv("RX_VK_SUBMITTED_PAGES")) == 1;
    return submitted_pages[one ? 0 : (page + (page >> 5) * 13) & (kSubmittedPages - 1)];
}

void late_fix_cpu_read(uint32_t page, VkBuffer buffer, uint8_t* slot);   // (pools_mu held: the late pages' fix, below)
bool late_defer_any();   // (pools_mu held: RX_VK_LATE_DEFER, below)
void late_defer_cpu_read(uint32_t page, uint32_t gen, uint32_t slot, VmaAllocation alloc, uint8_t* map);
namespace {
/// 0: unreadable, 1: already read, 2: look in the capture under pools_mu. For a validated
/// single physical page, live points to the fallback and the destination has not been touched.
int submitted_read_unlocked(uint64_t gpu, void* dst, uint64_t n, uint64_t& guest, const uint8_t*& live) {
    live = nullptr;
    if (!n || !capture_on() || !captures_seen.load(std::memory_order_relaxed)) return host->gpu_read(gpu, dst, n);
    guest = gpu < (1ull << 40) ? gpu : host->gpu_guest(gpu);
    const uint64_t limit = std::min<uint64_t>(host->guest_size(), kPages << kPageShift);
    if (!guest || guest >= limit || (gpu < (1ull << 40) && n > limit - guest))
        return host->gpu_read(gpu, dst, n);
    const uint64_t page0 = guest >> kPageShift;
    const bool one_page = n <= 4096 - (guest & 4095);
    const uint64_t view = cap_view_gen.load(std::memory_order_acquire);
    const SubmittedPage& submitted_page = submitted_page_for(page0);
    if (one_page && submitted_page_reuse(page0, page_gen(page0), view, submitted_page.page, submitted_page.pgen,
                                               submitted_page.view))
        return host->gpu_read(gpu, dst, n);
    // The host maps these GPU addresses directly into its fixed guest window. Validate the
    // address as gpu_read does. Sparse virtual mappings and partial reads keep its normal path.
    if (one_page && gpu < (1ull << 40) && host->gpu_guest(gpu) == guest) {
        live = host->guest_base() + guest;
        return 2;
    }
    return host->gpu_read(gpu, dst, n) ? 2 : 0;
}
/// (pools_mu held) the pages of that read a capture holds, copied over what guest memory gave: how many
int64_t submitted_read_locked(uint64_t guest, void* dst, uint64_t n) {
    const uint64_t page0 = guest >> kPageShift, page1 = (guest + n - 1) >> kPageShift;
    int64_t from = 0;
    for (uint64_t page = guest >> kPageShift; page < (guest + n + 4095) >> kPageShift; page++) {
        const CapEntry e = cap_entry(page);
        if (!e.gen || e.gen != page_gen(page)) continue;
        auto b = cap_bufs.find(e.gen);
        if (b == cap_bufs.end() || !b->second.map) continue;
        late_fix_cpu_read((uint32_t)page, b->second.buffer, (uint8_t*)b->second.map + (uint64_t)e.slot * 4096);
        if (late_defer_any()) late_defer_cpu_read((uint32_t)page, e.gen, e.slot, b->second.alloc, (uint8_t*)b->second.map);
        const uint64_t a = std::max(page << kPageShift, guest), z = std::min((page + 1) << kPageShift, guest + n);
        std::memcpy((uint8_t*)dst + (a - guest), (const uint8_t*)b->second.map + (uint64_t)e.slot * 4096 + (a - (page << kPageShift)), z - a);
        from++;
    }
    if (page0 == page1 && from == 0) {   // (in no capture: guest memory stands for its next words too)
        SubmittedPage& submitted_page = submitted_page_for(page0);
        submitted_page.page = page0;
        submitted_page.pgen = page_gen(page0);
        submitted_page.view = cap_view_gen.load(std::memory_order_relaxed);
    }
    return from;
}
// Virtual neighbours can map to unrelated physical pages. The full live read has
// already succeeded. Only overlay segments whose physical page has a current capture.
int64_t mapped_submitted_read_locked(uint64_t gpu, uint64_t guest, void* dst, uint64_t n) {
    if (gpu < (1ull << 40) || n <= 4096 - (gpu & 4095))
        return submitted_read_locked(guest, dst, n);
    const uint64_t limit = std::min<uint64_t>(host->guest_size(), kPages << kPageShift);
    int64_t from = 0;
    for (uint64_t at = 0; at < n;) {
        const uint64_t bytes = std::min<uint64_t>(n - at, 4096 - ((gpu + at) & 4095));
        const uint64_t physical = at ? host->gpu_guest(gpu + at) : guest;
        if (physical && physical < limit && bytes <= limit - physical)
            from += submitted_read_locked(physical, static_cast<uint8_t*>(dst) + at, bytes);
        at += bytes;
    }
    return from;
}
void submitted_read_counted(int64_t looked_up, int64_t from) {
    static std::atomic<int64_t> reads{0}, pages_from{0};
    pages_from += from;
    const int64_t before = reads.fetch_add(looked_up);
    if (before / 20000 != (before + looked_up) / 20000)
        logf("vk: replay reads of guest memory as submitted: %lld (%lld pages from the captures)", (long long)(before + looked_up),
             (long long)pages_from.load());
}
}  // namespace
bool memory_read_as_submitted(uint64_t gpu, void* dst, uint64_t n) {
    uint64_t guest = 0;
    const uint8_t* live;
    const int r = submitted_read_unlocked(gpu, dst, n, guest, live);
    if (r != 2) return r != 0;
    int64_t from = 0;
    {
        std::lock_guard lk(pools_mu);
        from = mapped_submitted_read_locked(gpu, guest, dst, n);
    }
    if (!from && live) std::memcpy(dst, live, n);
    submitted_read_counted(1, from);
    return true;
}
/// Several replay reads at once (a draw's uniform ranges, uniform_range): each as memory_read_as_submitted, with pools_mu
/// taken once for all of them that need the captures, not once for each. The lock and its release were two thirds of a
/// uniform snapshot's time on an Arc B580 (about 10,000 a frame in the Market, 4 a draw)
void memory_read_as_submitted_many(const SubmittedRead* reads, size_t count) {
    constexpr size_t kMost = 64;
    uint64_t guests[kMost];
    const uint8_t* live[kMost];
    size_t late[kMost], nlate = 0;
    for (size_t i = 0; i < count; i++) {
        if (i >= kMost) {
            memory_read_as_submitted(reads[i].gpu, reads[i].dst, reads[i].n);
            continue;
        }
        if (submitted_read_unlocked(reads[i].gpu, reads[i].dst, reads[i].n, guests[i], live[i]) == 2) late[nlate++] = i;
    }
    if (!nlate) return;
    size_t missing = 0;
    int64_t from = 0;
    {
        std::lock_guard lk(pools_mu);
        for (size_t k = 0; k < nlate; k++) {
            const size_t i = late[k];
            const auto& read = reads[i];
            const int64_t captured = mapped_submitted_read_locked(read.gpu, guests[i], read.dst, read.n);
            if (!captured && live[i]) late[missing++] = i;
            from += captured;
        }
    }
    for (size_t k = 0; k < missing; k++) {
        const size_t i = late[k];
        std::memcpy(reads[i].dst, live[i], reads[i].n);
    }
    submitted_read_counted((int64_t)nlate, from);
}

uint64_t memory_capture_view() { return cap_view_gen.load(std::memory_order_acquire); }
uint32_t memory_page_stamp(uint64_t gpu) {
    const uint64_t guest = gpu < (1ull << 40) ? gpu : host->gpu_guest(gpu);
    const uint64_t page = guest >> kPageShift;
    if (!guest || page >= kPages || guest >= host->guest_size()) return 0;
    return page_gen(page);
}

bool memory_has_shadow(uint64_t guest, uint64_t n) {
    if (!n || !shadow_n.load(std::memory_order_relaxed)) return false;
    std::lock_guard lk(shadow_mu);
    for (uint64_t r = guest >> 21; r <= (guest + n - 1) >> 21; r++) {
        if (!shadow_regions.count((uint32_t)r)) continue;
        const uint64_t p0 = std::max(guest >> 12, r << 9), p1 = std::min((guest + n + 4095) >> 12, (r + 1) << 9);
        for (uint64_t p = p0; p < p1; p++)
            if (shadow.count((uint32_t)p)) return true;
    }
    return false;
}

/// (RX_VK_TEX_CAPTURE_OFF_FILE=<path> (A/B): while that file exists the uploads read guest memory as before)
bool overlay_off() {
    static const char* path = getenv("RX_VK_TEX_CAPTURE_OFF_FILE");
    if (!path) return false;
    static std::atomic<int64_t> next{0};
    static std::atomic<bool> off{false};
    const int64_t now = GetTickCount64();
    if (now >= next.load(std::memory_order_relaxed)) {
        next.store(now + 200, std::memory_order_relaxed);
        const bool v = GetFileAttributesA(path) != INVALID_FILE_ATTRIBUTES;
        if (v != off.exchange(v)) logf("vk: texture storage as submitted: %s (A/B file)", v ? "OFF" : "on");
    }
    return off.load(std::memory_order_relaxed);
}
std::atomic<int64_t> st_overlaid{0}, st_differed{0};   // (pages read from the shadow; of them, ones guest memory had changed)

const uint8_t* memory_as_submitted(uint64_t guest, const uint8_t* live, uint64_t n, std::vector<uint8_t>& scratch) {
    if (!n || !shadow_n.load(std::memory_order_relaxed) || overlay_off()) return live;
    std::lock_guard lk(shadow_mu);
    bool any = false;
    for (uint64_t r = guest >> 21; r <= (guest + n - 1) >> 21; r++) {
        if (!shadow_regions.count((uint32_t)r)) continue;
        const uint64_t p0 = std::max(guest >> 12, r << 9), p1 = std::min((guest + n + 4095) >> 12, (r + 1) << 9);
        for (uint64_t p = p0; p < p1; p++) {
            auto it = shadow.find((uint32_t)p);
            if (it == shadow.end()) continue;
            if (!any) {
                any = true;
                if (scratch.data() != live) scratch.assign(live, live + n);
            }
            const uint64_t a = std::max(p << 12, guest), b = std::min((p + 1) << 12, guest + n);
            st_overlaid++;
            if (std::memcmp(scratch.data() + (a - guest), it->second.b.get() + (a - (p << 12)), b - a)) st_differed++;
            std::memcpy(scratch.data() + (a - guest), it->second.b.get() + (a - (p << 12)), b - a);
        }
    }
    static std::atomic<int64_t> served{0};
    if (any && served.fetch_add(1) % 2000 == 0)
        logf("vk: texture storage read as submitted (%lld times; %lld pages from the copies, %lld of them rewritten in "
             "guest memory since their submit; %zu pages kept, %zu spans, %llu MB)", (long long)served.load(),
             (long long)st_overlaid.load(), (long long)st_differed.load(), shadow.size(), tex_spans.size(),
             (unsigned long long)(tex_merged_bytes >> 20));
    return any ? scratch.data() : live;
}

void memory_drop_shadow(uint64_t guest, uint64_t size) {
    if (!size || !shadow_n.load(std::memory_order_relaxed)) return;
    std::lock_guard lk(shadow_mu);
    shadow_drop_range(guest, guest + size);
}

// ---- (EvilBoyce) GPU results by page: the submission that last wrote a page into guest memory ----
// For invalidate (vk_replay.cpp): a CPU read of GPU results waits until the submission that writes them there is done, as
// the console's coherent memory has them once that work is. Guest page number -> the recording's timeline value (write-backs
// from a mirror, and small bindings written in place). RX_VK_NO_READBACK_WAIT=1: none
namespace {
std::mutex wb_pages_mu;
// (each page's value: the timeline value of its last write-back, 0 for never, in chunks of kChunkPages made when a page of
// the chunk is first written back, as the page generations above. Write-backs are of imported pools only, which lie in the
// GPU's windows, so few chunks are ever made. Values are never lowered or dropped: the readers (memory_writeback_value's
// "ever written back" and its value against the GPU's progress, and the capture's wait, the same compare) read one the GPU
// is past as "written back, nothing to wait for", whatever it is. tests/test_wb_pages.py)
struct WbPages {
    std::vector<std::unique_ptr<uint64_t[]>> chunks = std::vector<std::unique_ptr<uint64_t[]>>(kPages / kChunkPages);
    bool any = false;
    void set(uint64_t page, uint64_t value) {
        if (page >= kPages) return;
        auto& c = chunks[page / kChunkPages];
        if (!c) {
            c.reset(new uint64_t[kChunkPages]);
            std::fill(c.get(), c.get() + kChunkPages, 0ull);
        }
        c[page % kChunkPages] = value;
        any = true;
    }
    uint64_t get(uint64_t page) const {
        if (page >= kPages) return 0;
        const auto& c = chunks[page / kChunkPages];
        return c ? c[page % kChunkPages] : 0;
    }
    /// the largest value of pages first..last (0: none), and whether any had one; a chunk never made is skipped whole
    uint64_t max_in(uint64_t first, uint64_t last, bool* ever) const {
        uint64_t v = 0;
        for (uint64_t p = first; p <= last && p < kPages;) {
            const uint64_t end = (p / kChunkPages + 1) * kChunkPages;   // (the first page past p's chunk)
            const auto& c = chunks[p / kChunkPages];
            if (!c) {
                p = end;
                continue;
            }
            for (; p <= last && p < end; p++)
                if (const uint64_t pv = c[p % kChunkPages]) {
                    if (ever) *ever = true;
                    v = std::max(v, pv);
                }
        }
        return v;
    }
    bool empty() const { return !any; }
} wb_pages;
// (longshot) and the part of that submission the write-back was recorded in (vk_replay.cpp's Recording::part), for a page
// written back from its mirror: a submission is recorded in parts of ~120 draws (maybe_split), each part's end copies back
// what the GPU wrote in it, and the CPU's read needs that part done, not the submission's last one. Hyrule Field: the
// readbacks waited 5.5 ms a frame for last parts, the GPU's whole frame. 0 for a page written in place (note_direct_write:
// no mirror; the later parts of its submission may still read or write it in guest memory, so the read waits for all of it).
// A page's part is replaced with its value, by every note: the two are of the same write
WbPages wb_parts;
// (longshot) the pages' last write in place (part 0: note_direct_write), for the late pages' fix: no record of which words,
// so a capture with such a page late waits, as before, whatever else writes it back
WbPages wb_direct;
// (longshot #1150) and whether a page was ever written back, read without wb_pages_mu: wb_pages' "ever" for invalidate_quick
// (vk_replay.cpp), on the game's thread with its virtual core held. Marked under wb_pages_mu before the pages' values, which
// are never dropped either (page_marks.h: the order)
PageMarks<kPages, kChunkPages> wb_ever;
// (RX_VK_LOG_RB_WRITERS, diagnostics: set once it is on) each range noted, to rb_page_note (below, with the writers it keeps)
void (*wb_writers_hook)(uint64_t lo, uint64_t hi, uint64_t value, uint64_t part) = nullptr;
// (WS1, 2026-11-24: Longshot #2366, nightly-786) The bytes a write-back covers on a page it covers only in part, for a CPU
// read's wait (memory_writeback_value). OoT keeps its culling tables double-buffered, two slots back to back of 0x9b040,
// 0x44b040, 0x8b040 and 0x1b580 bytes, none a whole number of pages: the slots' seam is one page. The GPU's write of this
// frame's slot noted that page with the current part, and the CPU's read of the other slot, last frame's and long written,
// waited for it (upstream, the Market at 4K: ~10,700 reads of each table each waited, not one byte changed by the wait,
// 1-8 ms where the GPU ran behind, the game's job threads stopped meanwhile). On the PS5 the replay is the frame's limit, so
// a wait for the current part is a wait for the replay and the GPU behind it: the same stall (PERF-AUDIT / RESEARCH-DRAWS 7a).
// Only a read's first and last page can name a note that wrote none of its bytes: every page between lies wholly inside it.
// So a page that its last note covered only in part keeps that note's bytes (wb_ext: lo | hi << 32; 0, the whole page) and
// what the page held before it (wb_rest_v / wb_rest_p, the rest), beside wb_pages and wb_parts as they are. A read that
// covers its first or last page only in part takes the last note if it touches its bytes and the rest if it touches others;
// every other page as before. A read never waits longer than before. Memory: three page tables like wb_pages, made only
// for the 256 MB chunks where a partial write lands (512 KB a table a chunk). RX_VK_WB_SPANS=0: the page rule only
bool wb_spans_on() {
    static const bool on = [] { const char* e = getenv("RX_VK_WB_SPANS"); return !(e && env_value_off(e)); }();
    return on;
}
WbPages wb_ext;                  // (lo | hi << 32 of the page's last note when it covered the page in part; 0: the whole page)
WbPages wb_rest_v, wb_rest_p;    // (the page's value and part before that note: its other bytes' newest at most)
/// A note over [lo, hi) of page p only, before the page takes its value
void wb_edge_note(uint64_t p, uint32_t lo, uint32_t hi) {
    const uint64_t old = wb_ext.get(p);
    if (!old || lo > (uint32_t)old || (uint32_t)(old >> 32) > hi) {   // (not all the last note's bytes written again)
        const uint64_t rv = wb_pages.get(p);
        wb_rest_v.set(p, rv), wb_rest_p.set(p, rv ? wb_parts.get(p) : 0);
    }
    wb_ext.set(p, lo | (uint64_t)hi << 32);
}
/// Pages [fl, fh) written whole: their extents cleared (in the chunks that exist)
void wb_full_pages(uint64_t fl, uint64_t fh) {
    if (wb_ext.empty()) return;
    for (uint64_t p = fl; p < fh && p < kPages;) {
        auto& c = wb_ext.chunks[p / kChunkPages];
        const uint64_t end = std::min<uint64_t>(fh, (p / kChunkPages + 1) * kChunkPages);
        if (c) std::fill(c.get() + p % kChunkPages, c.get() + p % kChunkPages + (end - p), 0ull);
        p = end;
    }
}
/// A read of bytes [ra, rb) of page p, by its extent: false, the page's last note covered it whole (by the page, as before)
template <class F> bool wb_edge_take(uint64_t p, uint32_t ra, uint32_t rb, F&& take, bool* ever) {
    const uint64_t x = wb_ext.get(p);
    if (!x) return false;
    const uint32_t lo = (uint32_t)x, hi = (uint32_t)(x >> 32);
    const uint64_t pv = wb_pages.get(p);
    if (pv && ever) *ever = true;
    const uint64_t pp = pv ? wb_parts.get(p) : 0;
    if (ra < hi && lo < rb) take(pv, pp);   // (the read touches the last note's bytes)
    if (ra < lo || hi < rb) {               // (and others: the rest)
        // (a rest written in place by the submission that then wrote the page back by part waits for that part, as the
        // page rule would: never longer than before)
        const uint64_t rv = wb_rest_v.get(p), rp = wb_rest_p.get(p);
        take(rv, !rp && rv == pv ? pp : rp);
    }
    return true;
}
void wb_pages_note(uint64_t guest_lo, uint64_t guest_hi, uint64_t value, uint64_t part) {
    static const bool off = env_on("RX_VK_NO_READBACK_WAIT");
    if (off || !value || guest_hi <= guest_lo) return;
    std::lock_guard lk(wb_pages_mu);
    if (wb_spans_on()) {   // (WS1; before the pages' values: what a page held is its rest)
        constexpr uint64_t kBytes = 1ull << kPageShift;
        const uint64_t first = guest_lo >> kPageShift, last = (guest_hi - 1) >> kPageShift;
        const uint32_t a = (uint32_t)(guest_lo & (kBytes - 1)), b = (uint32_t)(((guest_hi - 1) & (kBytes - 1)) + 1);
        wb_full_pages(first + (a != 0), last + 1 - (b != kBytes));
        if (first == last) {
            if ((a || b != kBytes) && first < kPages) wb_edge_note(first, a, b);
        } else {
            if (a && first < kPages) wb_edge_note(first, a, (uint32_t)kBytes);
            if (b != kBytes && last < kPages) wb_edge_note(last, 0, b);
        }
    }
    wb_ever.mark(guest_lo >> kPageShift, (guest_hi - 1) >> kPageShift);
    for (uint64_t p = guest_lo >> kPageShift; p <= (guest_hi - 1) >> kPageShift; p++) {
        wb_pages.set(p, value);
        if (part || !wb_parts.empty()) wb_parts.set(p, part);
        if (!part) wb_direct.set(p, value);
    }
    if (wb_writers_hook) wb_writers_hook(guest_lo, guest_hi, value, part);
}
} // namespace
/// (longshot) Whether any page of [guest, guest + size) was ever written back: memory_writeback_value's *ever, without its lock
/// (invalidate_quick, on the game's thread with its virtual core held)
bool memory_writeback_ever(uint64_t guest, uint64_t size) {
    return size && wb_ever.any(guest >> kPageShift, (guest + size - 1) >> kPageShift);
}
/// The newest write-back value of the range's pages (0: none; *ever: whether any page was ever written back). With part
/// and whole: *part is the newest part that wrote any of them back from a mirror (0: none), *whole the newest value among
/// the pages with no part (written in place: their whole submission is what a read waits for; 0: none)
uint64_t memory_writeback_value(uint64_t guest, uint64_t size, bool* ever, uint64_t* part, uint64_t* whole) {
    uint64_t v = 0;
    if (ever) *ever = false;
    if (part) *part = 0;
    if (whole) *whole = 0;
    if (!size) return 0;
    std::lock_guard lk(wb_pages_mu);
    if (wb_pages.empty()) return 0;
    const uint64_t first = guest >> kPageShift, last = (guest + size - 1) >> kPageShift;
    uint64_t newest = 0, in_place = 0;
    const auto take = [&](uint64_t pv, uint64_t pp) {
        v = std::max(v, pv);
        if (pp) newest = std::max(newest, pp);
        else if (pv) in_place = std::max(in_place, pv);
    };
    uint64_t lo = first, hi = last;   // (the pages taken by the page, inclusive)
    if (wb_spans_on() && !wb_ext.empty()) {   // (WS1: the first and last page, where the read covers them in part: by extent)
        constexpr uint64_t kBytes = 1ull << kPageShift;
        const uint32_t a = (uint32_t)(guest & (kBytes - 1)), b = (uint32_t)(((guest + size - 1) & (kBytes - 1)) + 1);
        if ((a || (first == last && b != kBytes)) && first < kPages &&
            wb_edge_take(first, a, first == last ? b : (uint32_t)kBytes, take, ever))
            lo++;
        if (first != last && b != kBytes && last < kPages && wb_edge_take(last, 0, b, take, ever)) hi--;
    }
    if (lo <= hi) {
        const uint64_t pv = wb_pages.max_in(lo, hi, ever);
        v = std::max(v, pv);
        if (pv && (part || whole)) {
            for (uint64_t p = lo; p <= hi && p < kPages;) {
                if (!wb_pages.chunks[p / kChunkPages]) {   // (a chunk never made: none of its pages, as max_in)
                    p = (p / kChunkPages + 1) * kChunkPages;
                    continue;
                }
                const uint64_t pv2 = wb_pages.get(p), pp = pv2 ? wb_parts.get(p) : 0;
                take(pv2, pp);
                p++;
            }
        }
    }
    if (part) *part = newest;
    if (whole) *whole = in_place;
    return v;
}

/// A copy that fails instead of faulting on a page unmapped meanwhile (structured exception handling: the common case
/// costs a memcpy; ReadProcessMemory per page was ~2.3 us each). Not inlined, and the copy a call: without
/// -fasync-exceptions clang catches a fault in a __try block only across a call, and a 4 KB memcpy inlined into the
/// block (the per-page retry) faulted past the handler: the crash that kept the texture storage out of the capture.
/// (longshot) The capture's copy with non-temporal stores (x86-64; opt-in, RX_VK_CAPTURE_NT=1; memcpy otherwise). A capture's
/// buffer comes from a pool that cycles through some thirty buffers (cap_bufs, cap_free): memory last written several
/// frames ago, in no cache by now. A plain store reads each line before it overwrites it (the read for ownership: the
/// copy asks for twice the memory traffic it needs), and the copy then stays in the caches, where nothing reads it
/// again: the GPU takes the buffer from memory, and ~28 MB a frame (Kokiri Forest: ~5 MB a submit, six submits) went
/// through the L3, pushing the game's own data out of it. A non-temporal store writes the line straight to memory
/// through the write-combining buffers: no read, nothing in the caches. Whole 64-byte lines only: the head up to the
/// destination's next line and the tail are plain copies. A fault on the source (a page unmapped meanwhile) leaves
/// through guarded_copy's handler as memcpy's does: not inlined, a call inside the __try block.
#if defined(__x86_64__) || defined(_M_X64)
__attribute__((noinline)) void* copy_nt(void* dst, const void* src, size_t n) {
    uint8_t* d = (uint8_t*)dst;
    const uint8_t* s = (const uint8_t*)src;
    if (n < 256) return std::memcpy(dst, src, n);
    if (const size_t head = (size_t)(0 - (uintptr_t)d) & 63) {
        std::memcpy(d, s, head);
        d += head, s += head, n -= head;
    }
    for (size_t lines = n >> 6; lines; lines--, d += 64, s += 64) {
        // (the source: written by the game this frame, read in order: a page ahead of the hardware's prefetch, which
        // stops at a page's end)
        _mm_prefetch((const char*)s + 512, _MM_HINT_T0);
#ifdef __AVX2__
        const __m256i a = _mm256_loadu_si256((const __m256i*)s), b = _mm256_loadu_si256((const __m256i*)(s + 32));
        _mm256_stream_si256((__m256i*)d, a);
        _mm256_stream_si256((__m256i*)(d + 32), b);
#else
        const __m128i a = _mm_loadu_si128((const __m128i*)s), b = _mm_loadu_si128((const __m128i*)(s + 16)),
                      c = _mm_loadu_si128((const __m128i*)(s + 32)), e = _mm_loadu_si128((const __m128i*)(s + 48));
        _mm_stream_si128((__m128i*)d, a);
        _mm_stream_si128((__m128i*)(d + 16), b);
        _mm_stream_si128((__m128i*)(d + 32), c);
        _mm_stream_si128((__m128i*)(d + 48), e);
#endif
    }
    _mm_sfence();   // (the stores in memory before whoever reads the buffer next: the replay's thread, the GPU)
    if (n & 63) std::memcpy(d, s, n & 63);
    return dst;
}
// (opt-in since 2026-11-10: four interleaved field runs on an RTX desktop (main + #1619) showed no lower capture time with
// it, 0.41-0.44 ms a submit either way, and more stutters: 3.43% and 4.22% of frames over 39-41 ms with it, 3.08% and 2.89%
// without; p99 61.9/65.8 ms against 58.5/54.7. RX_VK_CAPTURE_NT=1 turns it on, for CPUs where it helps)
bool capture_nt() {
    static const bool on = getenv("RX_VK_CAPTURE_NT") && atoi(getenv("RX_VK_CAPTURE_NT")) != 0;
    return on;
}
void* (*volatile guarded_memcpy)(void*, const void*, size_t) = capture_nt() ? copy_nt : std::memcpy;
/// (a copy that left at a fault did not reach its fence, and the next reader is another thread)
inline void copy_fence() {
    if (capture_nt()) _mm_sfence();
}
#else
void* (*volatile guarded_memcpy)(void*, const void*, size_t) = std::memcpy;
inline void copy_fence() {}
#endif
#ifdef _WIN32
__declspec(noinline) bool guarded_copy(void* dst, const void* src, size_t n) {
    __try {
        guarded_memcpy(dst, src, n);
    } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        return false;
    }
    return true;
}
#else
// (linux: the guest window is one mapping that stays readable, decommitted pages read as zero: nothing to fault on)
bool guarded_copy(void* dst, const void* src, size_t n) {
    guarded_memcpy(dst, src, n);
    return true;
}
#endif
// ---- a capture's copies: on the submitting thread and two helpers, four from 12 CPU threads (RX_VK_CAPTURE_THREADS=<n>, 0-4): ~9 MB of the
// game's dynamic data a submit, four submits a frame, ~1.4 ms on the game's thread each with one ----
// (a page written and then unmapped before the submit faulted a plain copy: ReadProcessMemory fails on it instead.
// VirtualQuery per page took ~1 ms each in this address space: 22 ms a submit for 18 pages) (runs of adjacent pages
// in one copy each, page by page only where a run fails; page i into slot i)
struct CopyPair { uint8_t* dst; const uint8_t* src; };   // (a 4 KB copy between two of our own buffers: copy_pairs)
struct CopyPart {
    const uint32_t* pages;
    int64_t i0, i1;
    uint8_t* out;
    uint8_t* ok;
    const CopyPair* pairs = nullptr;
    int* left = nullptr;   // (the caller's parts not done yet (copy_helpers.mu): a caller waits for its own, not another's too)
    uint8_t* stage = nullptr;       // (guest copies only: the pages with sidx[i] >= 0 are copied into stage + sidx[i] * 4096 first, and out from there)
    const int32_t* sidx = nullptr;
};
void copy_part(const CopyPart& w) {
    if (w.pairs) {
        for (int64_t i = w.i0; i < w.i1; i++) std::memcpy(w.pairs[i].dst, w.pairs[i].src, 4096);
        return;
    }
    uint8_t* const base = (uint8_t*)host->guest_base();   // (guest addresses: no GPU translation per page)
    const uint64_t gsize = host->guest_size();
    for (int64_t i = w.i0; i < w.i1;) {
        const uint64_t ga = (uint64_t)w.pages[i] << kPageShift;
        if (ga + 4096 > gsize) { i++; continue; }
        int64_t j = i + 1;
        while (j < w.i1 && w.pages[j] == w.pages[j - 1] + 1 && ((uint64_t)w.pages[j] << kPageShift) + 4096 <= gsize) j++;
        // (a run in out alone; a run of staged pages: guest memory into the staging first, then out from the staging, so the two
        // hold the same bytes even if the game writes the page meanwhile; a page that fails is ok = 0 in both and not used)
        auto plain = [&](int64_t a, int64_t b) {
            if (guarded_copy(w.out + (uint64_t)a * 4096, base + ((uint64_t)w.pages[a] << kPageShift), (SIZE_T)(b - a) * 4096)) {
                std::memset(w.ok + a, 1, (size_t)(b - a));
            } else {
                for (int64_t q = a; q < b; q++)
                    w.ok[q] = guarded_copy(w.out + (uint64_t)q * 4096, base + ((uint64_t)w.pages[q] << kPageShift), 4096);
                copy_fence();
            }
        };
        auto staged = [&](int64_t a, int64_t b) {
            uint8_t* const st = w.stage + (uint64_t)w.sidx[a] * 4096;
            if (guarded_copy(st, base + ((uint64_t)w.pages[a] << kPageShift), (SIZE_T)(b - a) * 4096)) {
                std::memcpy(w.out + (uint64_t)a * 4096, st, (size_t)(b - a) * 4096);
                std::memset(w.ok + a, 1, (size_t)(b - a));
            } else {
                for (int64_t q = a; q < b; q++) {
                    uint8_t* const sq = w.stage + (uint64_t)w.sidx[q] * 4096;
                    const bool good = guarded_copy(sq, base + ((uint64_t)w.pages[q] << kPageShift), 4096);
                    if (good) std::memcpy(w.out + (uint64_t)q * 4096, sq, 4096);
                    w.ok[q] = good;
                }
                copy_fence();
            }
        };
        if (!w.sidx) {
            plain(i, j);
        } else {
            for (int64_t q = i; q < j;) {   // (split at the staged / not staged edges; staged slots are consecutive for adjacent pages)
                int64_t r = q + 1;
                if (w.sidx[q] >= 0) {
                    while (r < j && w.sidx[r] == w.sidx[r - 1] + 1) r++;
                    staged(q, r);
                } else {
                    while (r < j && w.sidx[r] < 0) r++;
                    plain(q, r);
                }
                q = r;
            }
        }
        i = j;
    }
}
struct CopyHelpers {
    std::mutex mu;
    std::condition_variable cv, done;
    std::deque<CopyPart> parts;
    bool started = false;
} copy_helpers;
void copy_helper_main() {
    SetThreadDescription(GetCurrentThread(), L"mkw_vk capture copy");
    for (;;) {
        CopyPart w;
        {
            std::unique_lock lk(copy_helpers.mu);
            copy_helpers.cv.wait(lk, [] { return !copy_helpers.parts.empty(); });
            w = copy_helpers.parts.front();
            copy_helpers.parts.pop_front();
        }
        copy_part(w);
        std::lock_guard lk(copy_helpers.mu);
        if (--*w.left == 0) copy_helpers.done.notify_all();
    }
}
int capture_copy_helpers() {   // (copy_pages and copy_pairs share one pool of helpers, started by the first call that splits)
    static const int helpers = getenv("RX_VK_CAPTURE_THREADS")
        ? std::clamp(atoi(getenv("RX_VK_CAPTURE_THREADS")), 0, 4)
        : (env_on("RX_VK_LOW_SPEC") ? 0 : std::thread::hardware_concurrency() >= 12 ? 4 : 2);   // (four where the threads are spare)
    return helpers;
}
/// (longshot) whole's n copies in helpers + 1 parts: the first on the calling thread, the others queued for the helpers.
/// Under 128 copies (512 KB) all on the calling thread: waking the helpers costs more than they save. Its own parts no
/// helper has taken yet the caller runs itself once its first is done, rather than waiting behind what another caller
/// queued before them (copy_pairs runs with pools_mu and shadow_mu held, copy_pages' guest copies can take milliseconds)
void copy_split(CopyPart whole, int64_t n) {
    const int helpers = capture_copy_helpers();
    if (!helpers || n < 128) { whole.i0 = 0, whole.i1 = n; return copy_part(whole); }
    const int k = helpers + 1;
    int left = k - 1;
    auto part = [&](int i) {
        CopyPart w = whole;
        w.i0 = n * i / k, w.i1 = n * (i + 1) / k, w.left = &left;
        return w;
    };
    {
        std::lock_guard lk(copy_helpers.mu);
        if (!copy_helpers.started) {
            copy_helpers.started = true;
            for (int i = 0; i < helpers; i++) std::thread(copy_helper_main).detach();
        }
        for (int i = 1; i < k; i++) copy_helpers.parts.push_back(part(i));
    }
    copy_helpers.cv.notify_all();
    copy_part(part(0));
    std::unique_lock lk(copy_helpers.mu);
    for (;;) {
        auto it = std::find_if(copy_helpers.parts.begin(), copy_helpers.parts.end(), [&](const CopyPart& w) { return w.left == &left; });
        if (it == copy_helpers.parts.end()) break;
        const CopyPart w = *it;
        copy_helpers.parts.erase(it);
        lk.unlock();
        copy_part(w);
        lk.lock();
        --left;
    }
    copy_helpers.done.wait(lk, [&] { return left == 0; });
}
void copy_pages(const uint32_t* pages, int64_t n, uint8_t* out, uint8_t* ok, uint8_t* stage = nullptr, const int32_t* sidx = nullptr) {   // (one capture at a time: submit_order_mu)
    CopyPart w{pages, 0, n, out, ok};
    w.stage = stage, w.sidx = sidx;
    copy_split(w, n);
}
/// (longshot) n 4 KB copies on the capture's copy helpers too: the texture shadow's (take_capture), thousands of pages a submit
/// for OoT's game thread, which copied them one after another
void copy_pairs(const CopyPair* pairs, int64_t n) {
    CopyPart w{nullptr, 0, n, nullptr, nullptr};
    w.pairs = pairs;
    copy_split(w, n);
}

std::unique_ptr<Capture> capture_make();
void shadow_free(Pool& p);
void shadow_forget(Pool& p, uint64_t at, uint64_t len);   // (the write-back's diff, below: a range its shadow no longer knows)
void memory_capture_submit() {
    std::unique_ptr<Capture> c = capture_make();
    if (!c) return;
    std::lock_guard lk(cap_mu);
    captures.push_back(std::move(c));
}
/// (the pages the CPU wrote since the last capture, copied now: a submit's capture, or memory_capture_now's)
uint64_t memory_captures_begun() { return captures_begun.load(std::memory_order_acquire); }
std::unique_ptr<Capture> capture_make() {
    if (!capture_on()) return nullptr;
    captures_begun.fetch_add(1, std::memory_order_release);   // (before the written pages are collected: memory_captures_begun)
    const auto t0 = std::chrono::steady_clock::now();
    std::unique_ptr<Capture> c;
    {
        std::lock_guard lk(cap_mu);
        if (!spare.empty()) c = std::move(spare.back()), spare.pop_back();
    }
    if (!c) c = std::make_unique<Capture>();
    c->pages.clear(), c->copied.clear(), c->slots.clear(), c->nbytes = 0, c->late.clear(), c->late_pv.clear(), c->late_value = 0,
    c->late_done = 0;
    if (c->map) cap_buf_free(c->buffer, c->alloc, c->map, c->bsize), c->buffer = VK_NULL_HANDLE, c->map = nullptr;
    stage_put(*c);
    // (only the pools mirrored in VRAM, the ones the mirrors are filled from, and only their part of the write marks:
    // every written page was taken at first (hundreds of MB a submit where the game streams its world), and the whole
    // collection, over every GPU range, is ~20 ms: 4 of them a frame on the game's thread made it crawl. The replay's
    // collection takes the rest, as before)
    // (the list the replay publishes when it makes mirrors: pools_mu here waited ~40 ms a submit for the replay)
    static thread_local std::vector<std::pair<uint64_t, uint64_t>> mirrored;
    static thread_local std::vector<std::pair<uint64_t, uint64_t>> texr;   // (tex_cap_ranges, sorted and merged: the staged pages)
    {   // (and the texture storage the replay uploads from: see "texture storage in the capture"; and the small pools)
        std::lock_guard lk(cap_ranges_mu);
        captures_made++;
        refresh_pool_ranges_locked();
        static thread_local uint64_t ver = 0;
        if (ver != cap_ranges_ver) {   // (the three lists overlap: their union, sorted, once each time one changes)
            ver = cap_ranges_ver;
            std::vector<std::pair<uint64_t, uint64_t>> all = cap_ranges;
            all.insert(all.end(), tex_cap_ranges.begin(), tex_cap_ranges.end());
            all.insert(all.end(), pool_cap_ranges.begin(), pool_cap_ranges.end());
            std::sort(all.begin(), all.end());
            mirrored.clear();
            for (const auto& r : all) {
                if (!mirrored.empty() && r.first <= mirrored.back().second)
                    mirrored.back().second = std::max(mirrored.back().second, r.second);
                else
                    mirrored.push_back(r);
            }
            texr = tex_cap_ranges;
            std::sort(texr.begin(), texr.end());
            size_t m = 0;
            for (const auto& r : texr) {
                if (m && r.first <= texr[m - 1].second) texr[m - 1].second = std::max(texr[m - 1].second, r.second);
                else texr[m++] = r;
            }
            texr.resize(m);
        }
    }
    captures_seen.store(true, std::memory_order_relaxed);
    const auto t_lock = std::chrono::steady_clock::now();
    uint32_t* pages = nullptr;
    const int64_t n = mirrored.empty() || !host->collect_written_in ? 0
                    : host->collect_written_in(reinterpret_cast<const uint64_t(*)[2]>(mirrored.data()), (int)mirrored.size(), &pages);
    if (n > 0) early_check_cpu_pages(pages, n, false, 0);   // (longshot #977, RX_VK_LOG_EARLY_CHECK: the CPU's writes)
    const auto t_scan = std::chrono::steady_clock::now();
    // (longshot) A page the CPU wrote that a submission still on the GPU writes back: the copy waits for that write-back.
    // OoT's exposure meter page is written by both: the GPU adds the frame's light into it and the CPU sets the sums back to
    // 0 and fills in the rest. The CPU runs a frame ahead, and a copy taken before the write-back had landed had the GPU's
    // words from the frame before; the mirror sync of the page put them back over the GPU's newer ones, and the exposure
    // stepped for a frame (one-frame flashes, 40-120 a minute in Kokiri Forest). Only the copies of such pages wait, for the
    // last submission writing them back: not every frame's present. That wait held the game's thread (~8% of its time at a
// ~2150-draw scene), so those pages are copied again by the replay, before it uses this capture, once the submission is
// done: the replay waits instead, while the game goes on. RX_VK_CAPTURE_WAIT=1: the game's thread waits, 0: no wait
    if (n > 0) {
        static const int cap_wait = getenv("RX_VK_CAPTURE_WAIT") ? atoi(getenv("RX_VK_CAPTURE_WAIT")) : 2;
        uint64_t v = 0;
        if (cap_wait) {
            const uint64_t done = vk_timeline_completed();
            c->late_done = done;
            std::lock_guard lk(wb_pages_mu);
            if (!wb_pages.empty())
                for (int64_t i = 0; i < n; i++) {
                    const uint64_t pv = wb_pages.get(pages[i]);
                    if (pv > done) {
                        v = std::max(v, pv);
                        if (cap_wait == 2) c->late.push_back((uint32_t)i), c->late_pv.push_back(pv);
                    }
                }
        }
        if (v && cap_wait == 2) c->late_value = v;
        else if (v) vk_timeline_wait(v);
    }
    if (n > 0) shadow_written(pages, n);
    if (n > 0) {
        c->pages.assign(pages, pages + n);
        if ((uint64_t)n * 4096 <= (256ull << 20) &&   // (a load writes more: those are read later, as before)
            cap_buf_get((uint64_t)n * 4096, c->buffer, c->alloc, c->map, c->bsize)) {
            static thread_local std::vector<uint8_t> ok;
            ok.assign((size_t)n, 0);
            // (shadow staging: the pages in the texture ranges are also copied into c->stage, from guest memory first and the buffer
            // from there. Not the late pages: take_capture copies those again into the buffer after the GPU wait, so the buffer is
            // where their newer bytes are, and they stay unstaged (sidx -1: the shadow reads them from the buffer; a few a take))
            // (only where the capture buffer is not cached memory: a cached one the shadow reads as fast as the staging, and the
            // extra copy would be the game thread's for nothing)
            c->buf_cached = host_cached(c->alloc);
            if (stage_on() && !texr.empty() && !c->buf_cached) {
                c->sidx.assign((size_t)n, -1);
                int32_t tn = 0;
                size_t lj = 0;
                RangeWalk in_texr{texr};   // (pages in address order: collect_in over `mirrored`)
                for (int64_t i = 0; i < n; i++) {
                    while (lj < c->late.size() && c->late[lj] < (uint32_t)i) lj++;
                    if (lj < c->late.size() && c->late[lj] == (uint32_t)i) continue;
                    const uint64_t g = (uint64_t)pages[i] << kPageShift;
                    if (in_texr.in(g)) c->sidx[(size_t)i] = tn++;
                }
                if (!tn || !stage_get(*c, (size_t)tn * 4096)) c->sidx.clear();
            }
            copy_pages(pages, n, (uint8_t*)c->map, ok.data(), c->sidx.empty() ? nullptr : c->stage.get(),
                       c->sidx.empty() ? nullptr : c->sidx.data());
            for (int64_t i = 0; i < n; i++)
                if (ok[i]) c->copied.push_back(pages[i]), c->slots.push_back((uint32_t)i);
            c->nbytes = (size_t)n * 4096;
            flush_mapped(c->alloc, c->nbytes);
        }
    }
    if (pages) host->free_pages(pages);
    {   // (what it cost, every 600 submits)
        static int64_t subs, written, copied;
        static double ms, ms_lock, ms_scan;
        static uint64_t span;
        subs++, written += n > 0 ? n : 0, copied += (int64_t)c->copied.size();
        const auto now = std::chrono::steady_clock::now();
        ms += std::chrono::duration<double, std::milli>(now - t0).count();
        ms_lock += std::chrono::duration<double, std::milli>(t_lock - t0).count();
        ms_scan += std::chrono::duration<double, std::milli>(t_scan - t_lock).count();
        if (subs % 600 == 0) {
            span = 0;
            for (const auto& r : mirrored) span += r.second - r.first;
            logf("vk: capture: a submit %.2f ms (lock %.2f, scan %.2f over %zu ranges, %llu MB), %.0f pages written, %.0f "
                 "copied (%.1f MB)", ms / 600, ms_lock / 600, ms_scan / 600, mirrored.size(),
                 (unsigned long long)(span >> 20), written / 600.0, copied / 600.0, copied * 4096.0 / 600 / 1048576);
            ms = ms_lock = ms_scan = 0, written = copied = 0;
        }
    }
    return c;
}

/// The ranges the captures take (the mirrored pools, the texture storage, the small pools): their union, sorted and
/// merged, as of now; empty while no capture was made (memory_collect_written: a page in them written after its
/// submit's capture is left for the next capture). Built again only when one of the three lists changed, as
/// capture_make keeps its own union; the reference is the calling thread's until its next call
const std::vector<std::pair<uint64_t, uint64_t>>& capture_ranges_merged() {
    static const std::vector<std::pair<uint64_t, uint64_t>> none;
    static thread_local std::vector<std::pair<uint64_t, uint64_t>> merged;
    static thread_local uint64_t ver = ~uint64_t(0);
    // (no capture is ever made without the replay thread (RX_VK_ASYNC=0): the mirrored pools' writes were left for one
    // that never came, and the pools kept their first contents: a grey world)
    if (!capture_on() || !captures_seen.load(std::memory_order_relaxed)) return none;
    std::lock_guard lk(cap_ranges_mu);
    refresh_pool_ranges_locked();   // (a pool made since the last capture: the next one takes its pages, not this)
    if (ver != cap_ranges_ver) {
        ver = cap_ranges_ver;
        std::vector<std::pair<uint64_t, uint64_t>> all = cap_ranges;
        all.insert(all.end(), tex_cap_ranges.begin(), tex_cap_ranges.end());
        all.insert(all.end(), pool_cap_ranges.begin(), pool_cap_ranges.end());
        std::sort(all.begin(), all.end());
        merged.clear();
        for (const auto& r : all) {
            if (!merged.empty() && r.first <= merged.back().second)
                merged.back().second = std::max(merged.back().second, r.second);
            else
                merged.push_back(r);
        }
    }
    return merged;
}
// (longshot) see vk_internal.h. Raised where a recording gets a read of guest memory itself, at the GPU's time: a pool
// bound with no mirror (gpu_buffer_bind), a mirror's dirty pages no capture holds (mirror_sync), a mirror's first copy,
// and the pool handed out whole (gpu_buffer: a large texture unswizzled on the GPU, a texel buffer's view). With all
// pools mirrored and captured (the usual case on a card with room) it stays 0. outside: a binding made outside a
// recording's uploads belongs to no part begun yet: counted for the next one, so every part begun so far is older.
// Two reads of guest memory at the GPU's time are not noted:
//  - memory_rb_refresh's copies of the readback pages into their mirrors, in every part's uploads. They are how a write
//    of the CPU's to a page it reads back reaches the mirror at all, so a part after the readback's taking that write is
//    what they are for (and what the console's one memory does); a part that writes such a page again has it noted with
//    its own part, which the read then waits for. Noted, they would be in every part and no read would ever wait for
//    less than its whole submission. What they do carry along is whatever else shares a 4 KB page with a readback range;
//  - the shaders' own pointers into a pool that was never bound and so has no mirror (the page table's entry is the
//    pool's own address): no call of ours is made for those reads.
// Both are as they were before a value's recording became its last part's (v2.0.14 and before)
namespace {
std::atomic<uint64_t> mem_rec_part{0}, mem_in_place_part{0};
void note_in_place_read(bool outside = false) {
    const uint64_t part = mem_rec_part.load() + (outside ? 1 : 0);
    uint64_t seen = mem_in_place_part.load();
    while (seen < part && !mem_in_place_part.compare_exchange_weak(seen, part)) {}
}
} // namespace
void memory_recording_part(uint64_t part) { mem_rec_part.store(part); }
uint64_t memory_in_place_part() { return mem_in_place_part.load(); }

// ---- (longshot) Who wrote a page the CPU reads back, as the replay records: RX_VK_READBACK_EARLY and RX_VK_LOG_RB_WRITERS ----
// (vk_internal.h) The writer the replay is recording now (its thread's: memory_writer_note) and its draws and dispatches counted.
//  - RX_VK_READBACK_EARLY: the guest ranges whose reads waited for a write-back (memory_rb_waited, at most kEarlyRanges, the
//    oldest let go first), and for each of their pages the last write in place (no mirror: the Steam Deck's every page): its
//    submission and the part it was recorded in (early_in_place_write, from note_direct_write, whatever its size). A read of
//    such a range then waits for that part (memory_in_place_writer_part), and a write to it by a draw, a dispatch, a copy or a
//    clear asks for its part to end right after it (memory_split_wanted).
//  - RX_VK_LOG_RB_WRITERS (diagnostics, through wb_pages_note's hook): each page's first and last writer in its newest
//    submission (memory_rb_writers).
namespace {
thread_local uint32_t wr_what = 0;
thread_local uint64_t wr_key = 0;
std::atomic<uint64_t> wr_work{0};
bool mirror_on();   // (below: the buffer pools' VRAM mirror, which readback_early_on's default asks)
struct PageWriters { RbWriter first, last; };
std::unordered_map<uint64_t, PageWriters> page_writers;
constexpr size_t kEarlyRanges = 64;
struct EarlyPage { uint64_t value = 0, part = 0; };
std::deque<std::pair<uint64_t, uint64_t>> early_ranges;   // (wb_pages_mu)
std::unordered_map<uint64_t, EarlyPage> early_pages;       // (wb_pages_mu)
std::atomic<bool> early_any{false}, split_wanted{false};
void rb_page_note(uint64_t lo, uint64_t hi, uint64_t value, uint64_t part) {   // (wb_pages_mu held)
    if (!rb_writers_on()) return;
    RbWriter w;
    w.value = value, w.part = part ? part : mem_rec_part.load(std::memory_order_relaxed);
    w.work = wr_work.load(std::memory_order_relaxed), w.key = wr_key, w.what = wr_what;
    if (part) w.what = kRbWriterWb, w.key = 0;   // (a mirror's write-back at its part's end: when the CPU can have it)
    if (page_writers.size() > (1u << 20)) page_writers.clear();   // (a diagnostic's memory, bounded)
    for (uint64_t p = lo >> kPageShift; p <= (hi - 1) >> kPageShift; p++) {
        PageWriters& pw = page_writers[p];
        if (pw.last.value != value) pw.first = w;
        pw.last = w;
    }
}
} // namespace
bool rb_writers_on() {
    static const bool on = env_on("RX_VK_LOG_RB_WRITERS");
    return on;
}
/// RX_VK_READBACK_EARLY (vk_replay.cpp's invalidate): a read of pages written in place waits for their writer's part. On by
/// default where the pools have no mirror (readback_early.h), =0 off.
/// Not with a parallel replay (RX_VK_PARALLEL=2 or more): its segments' recordings are numbered as parts but never put on the
/// recordings' timeline (vk_replay.cpp begin_segment_recording), so a read of a page a segment wrote would wait for a part that
/// never comes (250 ms); and the part a command buffer's segments follow had its write-back late there (ballotstomper, the team
/// room). The reads then wait for their whole submission, as without the switch
/// Nor with the render thread (readback_early.h: the rule and its numbers)
bool readback_early_on() {
    static const bool on = [] {
        readback_early::Facts f;
        f.env = getenv("RX_VK_READBACK_EARLY"), f.parallel = getenv("RX_VK_PARALLEL");
        f.render_thread = replay_render_thread_on(), f.mirrors = mirror_on();
        const readback_early::Why w = readback_early::choose(f);
        if (w == readback_early::OFF_PARALLEL)
            logf("vk: RX_VK_READBACK_EARLY left off: RX_VK_PARALLEL=%s records segments whose parts a read cannot wait for", f.parallel);
        else if (w == readback_early::OFF_RENDER_THREAD)
            logf("vk: RX_VK_READBACK_EARLY left off: the render thread is on (RX_VK_ASYNC, Threaded rendering), which it was not "
                 "measured with; reads of GPU results wait for their whole submission");
        else if (w == readback_early::ON_SWITCH)
            logf("vk: reads of GPU results written in place wait for their writer's part (RX_VK_READBACK_EARLY)");
        else if (w == readback_early::ON_DEFAULT)
            logf("vk: reads of GPU results written in place wait for their writer's part (the default without mirrors; "
                 "RX_VK_READBACK_EARLY=0: off)");
        return readback_early::on(w);
    }();
    return on;
}
void memory_writer_note(uint32_t what, uint64_t key) {
    if (!rb_writers_on() && !readback_early_on()) return;
    wr_what = what, wr_key = key;
    static const bool hooked = [] {
        if (!rb_writers_on()) return false;
        std::lock_guard lk(wb_pages_mu);
        wb_writers_hook = rb_page_note;
        return true;
    }();
    (void)hooked;
}
void memory_writer_key(uint64_t key) {
    if (rb_writers_on()) wr_key = key;
}
void memory_count_work() {
    if (rb_writers_on()) wr_work.fetch_add(1, std::memory_order_relaxed);
}
uint64_t memory_work_count() { return wr_work.load(std::memory_order_relaxed); }
/// (RX_VK_READBACK_EARLY) a GPU write in place of [lo, hi) in the submission value, recorded now: each page of it that a range
/// whose read waited reaches keeps it, whichever bytes of the page it writes (a read of the page's other bytes, or a range widened
/// over them later, must not take an earlier part of the same submission: memory_in_place_writer_part), and a write of those
/// ranges' bytes by anything but the uniform updates (written at their part's end already) asks for its part to end after it
thread_local int ec_kind = 0;   // (RX_VK_LOG_EARLY_CHECK: 2 while memory_note_gpu_write notes a bare or wide storage range)
void early_in_place_write(uint64_t lo, uint64_t hi, uint64_t value) {
    if (!readback_early_on() || hi <= lo || !early_any.load(std::memory_order_relaxed)) return;
    const uint64_t part = mem_rec_part.load(std::memory_order_relaxed);
    early_check_gpu_write(lo, hi, value, part, ec_kind ? ec_kind : hi - lo > (1u << 20) ? 1 : 0);   // (RX_VK_LOG_EARLY_CHECK)
    constexpr uint64_t kPageMask = (1ull << kPageShift) - 1;
    bool hit = false;
    {
        std::lock_guard lk(wb_pages_mu);
        for (const auto& [a, b] : early_ranges) {
            const uint64_t x = std::max(a & ~kPageMask, lo), y = std::min(((b - 1) | kPageMask) + 1, hi);
            if (x >= y) continue;
            hit = hit || std::max(a, lo) < std::min(b, hi);
            for (uint64_t pg = x >> kPageShift; pg <= (y - 1) >> kPageShift; pg++) early_pages[pg] = {value, part};
        }
    }
    if (hit && wr_what != kRbWriterUb) split_wanted.store(true, std::memory_order_relaxed);
}
uint64_t memory_in_place_writer_part(uint64_t guest, uint64_t size, uint64_t whole) {
    if (!size || !whole || !readback_early_on()) return 0;
    std::lock_guard lk(wb_pages_mu);
    uint64_t part = 0;
    // (every page of the range that whole's submission wrote in place, as memory_writeback_value found it, must have that write
    // seen here: one written before its range's read waited (a range widened since, or a page tracked later) has no part known,
    // and the read waits for the whole submission, as before. The pages an older submission wrote are done with any part of
    // this one: the recordings' timeline is in order. A mirror's pages: the caller's part)
    // (a write over 1 MiB is noted in early_pages but not in wb_pages (note_direct_write): its page's early entry counts even where
    // wb_pages names an older submission, or a later part of the same submission is missed. zeldaootr's review of
    // https://git.magicbean.dev/MagicBeanDev/Longshot/pulls/303, finding 1)
    for (uint64_t pg = guest >> kPageShift; pg <= (guest + size - 1) >> kPageShift; pg++) {
        const auto it = early_pages.find(pg);
        if (it != early_pages.end() && it->second.value == whole) { part = std::max(part, it->second.part); continue; }
        if (wb_pages.get(pg) == whole && !wb_parts.get(pg)) return 0;
    }
    return part;
}
void memory_rb_waited(uint64_t guest, uint64_t size) {
    if (!size || !readback_early_on()) return;
    const uint64_t lo = guest, hi = guest + size;
    std::lock_guard lk(wb_pages_mu);
    for (const auto& [a, b] : early_ranges)
        if (a <= lo && hi <= b) return;
    early_ranges.push_back({lo, hi});
    if (early_ranges.size() > kEarlyRanges) {
        const auto [a, b] = early_ranges.front();
        early_ranges.pop_front();
        for (uint64_t pg = a >> kPageShift; pg <= (b - 1) >> kPageShift; pg++) {
            bool kept = false;
            for (const auto& [c, d] : early_ranges) kept = kept || (pg >= (c >> kPageShift) && pg <= ((d - 1) >> kPageShift));
            if (!kept) early_pages.erase(pg);
        }
    }
    early_any.store(true, std::memory_order_relaxed);
}
bool memory_rb_waited_range(uint64_t guest, uint64_t size) {
    if (!size || !readback_early_on() || !early_any.load(std::memory_order_relaxed)) return false;
    std::lock_guard lk(wb_pages_mu);
    for (const auto& [a, b] : early_ranges)
        if (a < guest + size && guest < b) return true;
    return false;
}
bool memory_split_wanted() {   // (asked at every op the replay records: a load, the exchange only when one was asked for)
    return split_wanted.load(std::memory_order_relaxed) && split_wanted.exchange(false, std::memory_order_relaxed);
}
bool memory_readback_early_active() { return early_any.load(std::memory_order_relaxed); }
/// (RX_VK_LOG_RB_WRITERS) the writers of a range's pages in the newest submission any of them was written in: the earliest first
/// writer and the latest last one (by part, then by draw count), and how many of its pages that submission wrote
bool memory_rb_writers(uint64_t guest, uint64_t size, RbWriter& first, RbWriter& last, int* pages) {
    first = last = RbWriter{};
    if (pages) *pages = 0;
    if (!size || !rb_writers_on()) return false;
    std::lock_guard lk(wb_pages_mu);
    const uint64_t lo = guest >> kPageShift, hi = (guest + size - 1) >> kPageShift;
    uint64_t newest = 0;
    for (uint64_t p = lo; p <= hi; p++)
        if (auto it = page_writers.find(p); it != page_writers.end()) newest = std::max(newest, it->second.last.value);
    if (!newest) return false;
    const auto later = [](const RbWriter& a, const RbWriter& b) { return a.part != b.part ? a.part > b.part : a.work > b.work; };
    bool any = false;
    for (uint64_t p = lo; p <= hi; p++) {
        auto it = page_writers.find(p);
        if (it == page_writers.end() || it->second.last.value != newest) continue;
        if (pages) (*pages)++;
        if (!any || later(first, it->second.first)) first = it->second.first;
        if (!any || later(it->second.last, last)) last = it->second.last;
        any = true;
    }
    return any;
}
// (longshot #3438) the newest recording value so far: a held submission resumed later (resume_queue) records with its own, older value
uint64_t mem_rec_high = 0;
// (longshot #3438) the newest value up to which every submission is replayed whole: a queue stopped at an event wait holds it back
// while other queues record on (vk_replay.cpp's signaled; import_dead.h)
uint64_t mem_replayed = 0;
void memory_replayed_through(uint64_t value) {
    if (value > mem_replayed) mem_replayed = value;
}
void memory_recording_value(uint64_t value, uint64_t completed) {
    mem_rec_value = value;
    if (value > mem_rec_high) mem_rec_high = value;
    if (completed > mem_completed) mem_completed = completed;
    if (!hos_oot_menu_pages()) mem_play_value++;   // (IMPORT_EVICT_FIX: pause/panel menus do not age live buffer imports; MC1: nor their pages)
}
/// (longshot, RX_VK_FRAME_TRACE) The time the replay has waited for the GPU in take_capture, for the pages a submission still
/// on the GPU writes back: part of the trace's memsync_ms, and the part that is a wait. Frames of 36-201 ms of memory sync in a
/// played session could not be told from a slow copy
std::atomic<int64_t> st_late_wait_ns{0};
int64_t memory_late_wait_ns() { return st_late_wait_ns.load(std::memory_order_relaxed); }
// ---- the late pages' fix (longshot, 2026-11-13) ----
// A capture's page that a submission still on the GPU writes back is late (capture_make). The replay waited for that
// submission and copied those pages again from guest memory (RX_VK_CAPTURE_WAIT=2): ~4.8 ms of a 17.8 ms frame at Lon Lon
// Ranch by day (an i7-14700K and an RTX 4070 SUPER: ~190 late pages a capture, the wait most of a frame's memory sync), for
// what was almost always nothing: across 2,400 captures one page changed while they waited (~1 word: GPU events), and 32
// others once each. Now the late pages are copied again with no wait, and a small pass (shaders/late_fix.comp), recorded in
// the uploads before anything copies out of the capture's buffer on the GPU, writes into that copy the words the write-backs
// still running wrote to guest memory: the wait's copy, word by word. Which words: the diff pass's stamps (a uint a word, the
// submission's value, in 64 KB blocks made where late pages are found, 64 MB at most, counting for one shadow and for the
// write-backs recorded after the block was filled); their values: the pool's write-back shadow, which holds what each
// write-back wrote. (Not the mirror: the GPU writes some of it through pointers no written binding covers, words no
// write-back ever puts in guest memory: a newer float, or scratch.) Every reader of the buffer on the GPU (mirror_sync,
// mirror_make) then reads what the wait gave. The other readers: the texture shadow forgets a fixed page (textures read
// it from guest memory, as any page with no copy); a read of one on the CPU (memory_read_as_submitted: none measured) waits
// and copies it again, as before, and its fix is dropped. Pages written back whole (a pool with no shadow) take their
// words from a 4 KB snapshot each whole copy also writes (from the second time the page is late); a pool of 16 MB or less
// is given a shadow instead. A capture waits as before when any of its late pages was written in place by the GPU, has no
// stamps or snapshot yet (the first time it is found), or is late for an earlier capture whose fix is not recorded yet.
// RX_VK_LATE_FIX=0: the wait, as before
namespace {
bool late_fix_on() {   // (not with the parallel replay: its segments' workers record copies out of the captures in any order)
    static const bool on = [] {   // (on unless an off value: env_value_off)
        const char* e = getenv("RX_VK_LATE_FIX");
        return (!e || !env_value_off(e)) && !(getenv("RX_VK_PARALLEL") && atoi(getenv("RX_VK_PARALLEL")) > 1);
    }();
    return on;
}
} // namespace
// (longshot) The late pages' fix (see take_capture) needs to know what wrote a late page back: the diff pass (its stamps say
// which words) or a whole copy (no record of which words: the capture waits). A page late for another write-back (the GPU's
// writes in place, note_direct_write) has neither, and its capture waits, as before. wb_pages_mu
WbPages wb_diff_pages, wb_whole_pages;
enum WbKind { WB_DIFF, WB_WHOLE };
void wb_kind_note(WbKind kind, uint64_t guest_lo, uint64_t guest_hi, uint64_t value) {
    if (!value || guest_hi <= guest_lo || !late_fix_on()) return;
    std::lock_guard lk(wb_pages_mu);
    WbPages& pages = kind == WB_DIFF ? wb_diff_pages : wb_whole_pages;
    for (uint64_t pg = guest_lo >> kPageShift; pg <= (guest_hi - 1) >> kPageShift; pg++) pages.set(pg, value);
}
// (whole copies' page snapshots: a page late for a whole copy gets a 4 KB slot; each whole copy over it from then on also
// copies its part of the page there, in the same command buffer, and its range is kept with the copy's value. pools_mu)
// When the 256 slots are taken, the slots of pages not late for a whole copy in kSnapIdle recordings, with nothing on the GPU
// still writing or reading them, are given back (snap_pages_reclaim); with none such, a new page waits as before
constexpr uint32_t kSnapSlots = 256;
constexpr uint64_t kSnapIdle = 1024;   // (recordings)
// (a small pool, 16 MB or less, whose late page was written back whole: given a shadow at its next write-back, so its pages
// take the diff pass's exact stamps; a whole copy writes words the program never wrote too, older than the CPU's. A pool
// gone leaves the set (late_fix_reap): a new pool at its address starts over. pools_mu)
constexpr uint64_t kLateShadowPoolMax = 16ull << 20;
std::unordered_set<uint64_t> late_shadow_pools;
bool late_shadow_wanted(uint64_t pool_lo) { return !late_shadow_pools.empty() && late_shadow_pools.count(pool_lo); }
struct SnapPage {
    uint32_t slot = 0;
    uint64_t since = 0;   // (the first recording whose whole copies are snapped)
    uint64_t used = 0;    // (the last recording that writes its slot (a whole copy) or reads it (a fix): given back only once done)
    uint64_t late = 0;    // (the recording when a capture last found it late for a whole copy)
    std::vector<std::array<uint64_t, 3>> ranges;   // (lo, hi in the page, the copy's value)
};
std::unordered_map<uint32_t, SnapPage> snap_pages;
std::vector<uint32_t> snap_free;   // (slots given back: snap_pages_reclaim)
VkBuffer snap_buf = VK_NULL_HANDLE;
VmaAllocation snap_alloc = nullptr;
VkDeviceAddress snap_address = 0;
uint32_t snap_used = 0;
void snap_pages_reclaim();
bool snap_page_make(uint32_t pg) {
    if (snap_pages.count(pg)) return false;
    if (snap_used >= kSnapSlots && snap_free.empty()) snap_pages_reclaim();
    if (snap_used >= kSnapSlots && snap_free.empty()) return false;
    if (!snap_buf) {
        if (!create_device_buffer((uint64_t)kSnapSlots * 4096, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                                                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, snap_buf, snap_alloc)) {
            snap_buf = VK_NULL_HANDLE, snap_alloc = nullptr;
            return false;
        }
        VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        da.buffer = snap_buf;
        snap_address = vkGetBufferDeviceAddress(dev.device, &da);
    }
    SnapPage s;
    if (!snap_free.empty()) s.slot = snap_free.back(), snap_free.pop_back();   // (no range of it kept: the old page's words are never read)
    else s.slot = snap_used++;
    s.since = mem_rec_value + 1, s.late = mem_rec_value;
    snap_pages.emplace(pg, std::move(s));
    return true;
}
// (pools_mu held) a whole copy of [off, off + size) of the pool, just recorded into cmd: the snapped pages' parts copied too
void late_snap_whole(VkCommandBuffer cmd, const Pool& p, uint64_t off, uint64_t size) {
    if (snap_pages.empty() || !size || !p.mirror || !snap_buf) return;
    const uint64_t lo = p.lo + off, hi = lo + size;
    for (uint64_t pg = lo >> kPageShift; pg <= (hi - 1) >> kPageShift; pg++) {
        const auto it = snap_pages.find((uint32_t)pg);
        if (it == snap_pages.end() || mem_rec_value < it->second.since) continue;
        const uint64_t a = std::max(lo, pg << kPageShift), b = std::min(hi, (pg + 1) << kPageShift);
        const VkBufferCopy c{a - p.lo, (uint64_t)it->second.slot * 4096 + (a - (pg << kPageShift)), b - a};
        vkCmdCopyBuffer(cmd, p.mirror, snap_buf, 1, &c);
        it->second.used = std::max(it->second.used, mem_rec_value);
        std::vector<std::array<uint64_t, 3>>& rs = it->second.ranges;   // (the done ones go: else one a whole copy, for good)
        if (rs.size() >= 32) std::erase_if(rs, [](const std::array<uint64_t, 3>& r) { return r[2] <= mem_completed; });
        rs.push_back({a - (pg << kPageShift), b - (pg << kPageShift), mem_rec_value});
    }
}
// (longshot) The shadow follows the mirror's sync: a mirror sync of a pool with a shadow copies the same bytes (a capture's
// page, or guest memory as the GPU gets there) into the shadow, and the next write-back counts those pages as known again
// after forgetting the pages the CPU wrote. Before, such a page was filled again from guest memory at the write-back, with
// the CPU's writes made after the capture: where the GPU wrote nothing the mirror still held the capture's words, which
// differed, and the diff wrote them over the CPU's newer ones (the per-character animation program's output: 0x4800-byte
// bindings written whole by their descriptor, padding the program never stores holding 0x6f6f6f6f, put back over floats the
// CPU had written, every frame). Now the diff writes only what the GPU changed since the sync. RX_VK_SHADOW_FOLLOWS_SYNC=0: as before
bool shadow_follows_sync_on() {
    static const bool on = [] { const char* e = getenv("RX_VK_SHADOW_FOLLOWS_SYNC"); return !e || !env_value_off(e); }();
    return on;
}
// (longshot) Always-on counts for the late pages' summary line, one for each way a late page's words or a CPU read of them go
// (plain counters, pools_mu held; read and reset with the 600-recording line): reads on the CPU by branch, pages fixed by kind,
// pages a mirror sync copied into a shadow, made known by it, and the ones left unknown because the replay or the collection
// wrote them since (shadow_forgotten_last, set by the write-back's forget: pages the capture did not take)
struct LateStats {
    int64_t rd_fixed = 0, rd_earlier_rec = 0, rd_not_recorded = 0, rd_this_part = 0, fix_diff_pages = 0, fix_whole_pages = 0,
            sync_pages = 0, sync_known = 0, sync_left_unknown = 0;
} st_lfx;
std::vector<uint32_t> shadow_forgotten_last;   // (as the forget's lists gave them, in no order: shadow_synced_known walks it)
bool shadow_forgotten_all = false;   // (the forget's lists overflowed: no page synced since is known to equal guest memory)
struct ShadowSynced { uint64_t lo, page; VkBuffer shadow; };
std::vector<ShadowSynced> shadow_synced;   // (synced since the last write-back's forget, into that shadow; pools_mu)
void shadow_sync_copy(VkCommandBuffer up, VkBuffer src, Pool& p, const std::vector<VkBufferCopy>& rs) {
    if (!p.shadow || rs.empty() || !shadow_follows_sync_on()) return;
    if (shadow_synced.size() > (1u << 20)) {   // (no write-back for very long: those pages are filled from guest memory, as before)
        shadow_synced.clear();
        return;
    }
    vkCmdCopyBuffer(up, src, p.shadow, (uint32_t)rs.size(), rs.data());
    for (const VkBufferCopy& r : rs)
        for (uint64_t pg = r.dstOffset >> kPageShift; r.size && pg <= (r.dstOffset + r.size - 1) >> kPageShift; pg++)
            shadow_synced.push_back({p.lo, pg, p.shadow}), st_lfx.sync_pages++;
}
// (after the write-back's forget: the pages synced since, known as the sync left them. Not after a forget whose lists overflowed
// (shadow_written_all: the pages written are not known, so none of the synced ones is), and not the ones the forget has just cleared
// because the replay's own writes or the collection reported them since the capture: guest memory has newer words there than the
// shadow, which holds the capture's. Known, they were not read into the shadow again at the write-back, and the diff pass wrote
// the mirror's words of a span whole over guest memory's newer ones, which the late pages' fix then read as stamped words.
// Left unknown they are read from guest memory at the next write-back that writes the page back)
void shadow_synced_known() {
    if (shadow_synced.empty()) return;
    // (which of the synced pages the forget's list holds. That list is in the order its pages were reported, thousands of
    // them at a write-back, and was sorted at every part's end only to be searched here for these few: with the forget's own
    // sorts, 0.36 ms a frame of the render thread in Castle Town's market. Now the synced pages are the ones sorted, and the
    // list is walked once: each page is asked of a filter of the synced pages' low 12 bits, then searched for among them)
    static thread_local std::vector<uint32_t> want;
    static thread_local std::vector<uint8_t> late;
    const auto page_of = [](const ShadowSynced& s) { return (uint32_t)((s.lo >> kPageShift) + s.page); };
    want.clear();
    for (const ShadowSynced& s : shadow_synced) want.push_back(page_of(s));
    std::sort(want.begin(), want.end());
    want.erase(std::unique(want.begin(), want.end()), want.end());
    late.assign(want.size(), 0);
    if (!shadow_forgotten_all && !shadow_forgotten_last.empty()) {
        uint64_t filter[64]{};
        for (const uint32_t w : want) filter[(w & 4095) >> 6] |= 1ull << (w & 63);
        for (const uint32_t f : shadow_forgotten_last) {
            if (!(filter[(f & 4095) >> 6] >> (f & 63) & 1)) continue;
            const auto at = std::lower_bound(want.begin(), want.end(), f);
            if (at != want.end() && *at == f) late[(size_t)(at - want.begin())] = 1;
        }
    }
    for (const ShadowSynced& s : shadow_synced) {   // (a shadow made since has not had the copy: shadow_synced_freed)
        const auto it = imported.find(s.lo);
        if (it == imported.end() || !it->second.shadow || it->second.shadow != s.shadow) continue;
        std::vector<uint64_t>& known = it->second.shadow_known;
        if ((s.page >> 6) >= known.size()) continue;
        if (shadow_forgotten_all || late[(size_t)(std::lower_bound(want.begin(), want.end(), page_of(s)) - want.begin())]) {
            st_lfx.sync_left_unknown++;
            continue;
        }
        known[s.page >> 6] |= 1ull << (s.page & 63);
        st_lfx.sync_known++;
    }
    shadow_synced.clear();
}
constexpr unsigned kStampShift = 16;   // (a block: 64 KB of guest memory, 64 KB of stamps)
constexpr uint64_t kStampBlock = 1ull << kStampShift, kStampMask = kStampBlock - 1, kStampMax = 64ull << 20;
struct StampBlock {
    VkBuffer buf = VK_NULL_HANDLE;
    VmaAllocation alloc = nullptr;
    VkDeviceAddress address = 0;
    uint64_t pool = 0;                  // (the pool's lo: the stamps say which guest words a write-back of it wrote)
    VkBuffer shadow = VK_NULL_HANDLE;   // (the shadow they are for: the fixes read the words there)
    uint64_t since = 0;                 // (the first recording whose write-backs stamp it; 0 until filled)
};
std::unordered_map<uint64_t, StampBlock> stamp_blocks;   // (guest >> kStampShift; pools_mu)
std::unordered_map<uint64_t, int> stamp_pools;           // (a pool's lo -> its blocks)
std::vector<uint64_t> stamp_unfilled;                    // (made: filled first in the next recording)
struct DeadStamp { VkBuffer buf; VmaAllocation alloc; uint64_t value; };
std::deque<DeadStamp> dead_stamps;
uint64_t stamp_bytes = 0;
bool stamps_in(const Pool& p) {
    const auto it = stamp_pools.find(p.lo);
    return it != stamp_pools.end() && it->second > 0;
}
uint64_t stamp_address(const Pool& p, uint64_t guest) {   // (0: none, or not filled yet)
    const auto it = stamp_blocks.find(guest >> kStampShift);
    if (it == stamp_blocks.end() || !it->second.since || it->second.pool != p.lo || it->second.shadow != p.shadow) return 0;
    return it->second.address + (guest & kStampMask);
}
// (pools_mu held) the blocks of a pool gone, or whose shadow is gone (its write-backs are whole copies then: no stamps),
// let go once the recordings so far are done (a write-back recorded before may still stamp them)
void stamps_drop_unused() {
    for (auto it = stamp_blocks.begin(); it != stamp_blocks.end();) {
        const auto pi = imported.find(it->second.pool);
        if (pi != imported.end() && pi->second.shadow) { ++it; continue; }
        dead_stamps.push_back({it->second.buf, it->second.alloc, mem_rec_value});
        stamp_bytes -= kStampBlock;
        if (--stamp_pools[it->second.pool] <= 0) stamp_pools.erase(it->second.pool);
        it = stamp_blocks.erase(it);
    }
}
void stamp_block_make(Pool& p, uint64_t guest) {
    const uint64_t key = guest >> kStampShift;
    if (!p.shadow || stamp_blocks.count(key) || stamp_bytes + kStampBlock > kStampMax) return;
    StampBlock b;
    if (!create_device_buffer(kStampBlock, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, b.buf, b.alloc))
        return;
    VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    da.buffer = b.buf;
    b.address = vkGetBufferDeviceAddress(dev.device, &da);
    b.pool = p.lo, b.shadow = p.shadow;
    stamp_blocks.emplace(key, b);
    stamp_pools[p.lo]++;
    stamp_bytes += kStampBlock;
    stamp_unfilled.push_back(key);
    static int logged;
    if (logged++ < 8 || stamp_blocks.size() % 64 == 0)
        logf("vk: late pages' fix: stamps for %#llx (pool %#llx; %zu blocks, %llu KB)", (unsigned long long)(key << kStampShift),
             (unsigned long long)p.lo, stamp_blocks.size(), (unsigned long long)(stamp_bytes >> 10));
}
struct LateFix { uint64_t dst, src, stamps; uint32_t count, after; };   // (shaders/late_fix.comp's Fix)
static_assert(sizeof(LateFix) == 32, "late_fix.comp's Fix");
std::vector<LateFix> late_fixes;   // (of the captures taken, for the next recording; pools_mu)
struct LatePage {   // (a page with fixes: until they are done, a read of it on the CPU waits as before)
    uint64_t pool = 0, stamp_key = UINT64_MAX;   // (what its fixes read: the pool's shadow, its stamp block)
    VkBuffer shadow = VK_NULL_HANDLE, stamp_buf = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation alloc = nullptr;
    uint8_t* slot = nullptr;
    uint64_t nbytes = 0, late_value = 0, fix_value = 0;   // (fix_value: the recording that fixes it; 0: not recorded yet)
    uint64_t cap_value = 0;                                 // (its capture's value: the buffer kept under it, cap_bufs)
    size_t first = 0, n = 0;                                // (its fixes in late_fixes, then in fix_map)
    LateFix* fix_map = nullptr;
    VmaAllocation fix_alloc = nullptr;                      // (fix_map's table)
    uint64_t fix_part = 0, fix_end = 0;                     // (fix_part: the recording part it was recorded in; fix_end: the table's bytes up to its last fix)
};
std::unordered_map<uint32_t, LatePage> late_pages;
// (pools_mu held; the slots all taken) the snapshots of pages not late for a whole copy in kSnapIdle recordings given back:
// none whose slot a recording not done yet writes or reads (used: its whole copies, and the fixes late_fix_emit recorded), and
// none with a late page whose fix is not recorded yet or not done (late_fixes still to be recorded read its slot)
void snap_pages_reclaim() {
    for (auto it = snap_pages.begin(); it != snap_pages.end();) {
        const SnapPage& s = it->second;
        const auto lp = late_pages.find(it->first);
        const bool fixing = lp != late_pages.end() && (!lp->second.fix_value || lp->second.fix_value > mem_completed);
        if (fixing || s.used > mem_completed || s.late + kSnapIdle > mem_rec_value) {
            ++it;
            continue;
        }
        snap_free.push_back(s.slot);
        it = snap_pages.erase(it);
    }
}
std::vector<uint32_t> late_built;   // (the pages of the last late_fix_build, until late_fix_kept)
size_t late_built_mark = 0;
struct LateFixTable { VkBuffer buf = VK_NULL_HANDLE; VmaAllocation alloc = nullptr; uint8_t* map = nullptr; VkDeviceAddress address = 0; uint64_t bytes = 0, value = 0; };
LateFixTable late_fix_tables[16];
int late_fix_next = 0;
struct { bool tried = false; VkPipelineLayout layout = VK_NULL_HANDLE; VkPipeline pipe = VK_NULL_HANDLE; } late_fix_pipe;
int64_t st_lf_takes, st_lf_fixed, st_lf_fell[8], st_lf_fixes, st_lf_pages, st_lf_cpu_reads, st_lf_no_table, st_lf_moved, st_lf_part_waits, st_lf_part_fell;
bool late_fix_pipe_ready() {
    if (late_fix_pipe.tried) return late_fix_pipe.pipe != VK_NULL_HANDLE;
    late_fix_pipe.tried = true;
    const VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    li.pushConstantRangeCount = 1;
    li.pPushConstantRanges = &pr;
    if (vkCreatePipelineLayout(dev.device, &li, nullptr, &late_fix_pipe.layout) == VK_SUCCESS) {
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        const auto spv = BUILTIN_SPV(LATE_FIX_COMP_SPV);
        mi.codeSize = spv.size;
        mi.pCode = spv.code;
        VkShaderModule m = VK_NULL_HANDLE;
        IntelDriverGate gate;   // (as wbd_pipe_ready's: Intel's compiler on Windows, one thread at a time, and the fault guard)
        if (extern_guarded_shader_module(&mi, &m) == VK_SUCCESS) {
            VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            ci.stage.module = m;
            ci.stage.pName = "main";
            ci.layout = late_fix_pipe.layout;
            if (extern_guarded_compute(VK_NULL_HANDLE, &ci, &late_fix_pipe.pipe) != VK_SUCCESS)
                late_fix_pipe.pipe = VK_NULL_HANDLE;
            vkDestroyShaderModule(dev.device, m, nullptr);
        }
    }
    const bool ok = late_fix_pipe.pipe != VK_NULL_HANDLE;
    logf("vk: late pages' fix %s", ok ? "on (RX_VK_LATE_FIX=0: the wait, as before)" : "off: its pipeline was not made");
    return ok;
}
LateFixTable* late_fix_table_get(uint64_t bytes) {   // (a ring: one is taken again once the recording that read it is done)
    LateFixTable& t = late_fix_tables[late_fix_next];
    if (t.value > mem_completed) return nullptr;
    if (t.bytes < bytes) {
        if (t.buf) destroy_buffer(t.buf, t.alloc);
        t = {};
        const uint64_t n = std::max<uint64_t>(64u << 10, (bytes + 65535) & ~65535ull);
        void* map = nullptr;
        if (!create_buffer(n, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, true, t.buf, t.alloc, &map) || !map) {
            if (t.buf) destroy_buffer(t.buf, t.alloc);
            t = {};
            return nullptr;
        }
        VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        da.buffer = t.buf;
        t.address = vkGetBufferDeviceAddress(dev.device, &da);
        t.map = (uint8_t*)map, t.bytes = n;
    }
    late_fix_next = (late_fix_next + 1) % 16;
    t.value = mem_rec_value;
    return &t;
}
// (pools_mu held) the fixes of a capture's late pages, or false: it waits, as before
bool late_fix_build(Capture& c) {
    st_lf_takes++;
    if (!late_fix_pipe_ready() || !c.buffer) return false;
    VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    da.buffer = c.buffer;
    const VkDeviceAddress cap = vkGetBufferDeviceAddress(dev.device, &da);
    // (the GPU's progress now, not at the capture: the late pages are copied again below from guest memory, which has every
    // write-back done by now, as the wait's copy had; the fixes are for the ones not done yet)
    const uint64_t D = std::max(c.late_done, vk_timeline_completed());
    late_built_mark = late_fixes.size();
    late_built.clear();
    static thread_local std::vector<uint8_t> copied;
    copied.assign(c.pages.size(), 0);
    for (uint32_t s : c.slots) copied[s] = 1;
    static thread_local std::vector<std::pair<uint32_t, LatePage>> pages;
    pages.clear();
    int why = cap ? -1 : 0;
    const auto fail = [&](int k) { if (why < 0) why = k; };
    {
        std::lock_guard wl(wb_pages_mu);
        Pool* p = nullptr;
        for (uint32_t i : c.late) {
            if (why >= 0 && why != 2 && why != 3 && why != 4 && why != 5) break;   // (no stamps or shadow yet: the rest looked at, to make them)
            if (!copied[i]) continue;
            const uint64_t pg = c.pages[i], a = pg << kPageShift;
            if (const auto lp = late_pages.find((uint32_t)pg); lp != late_pages.end() && !lp->second.fix_value) {
                fail(2);   // (an earlier capture's fix of it not recorded yet: one entry a page, so this one waits)
                continue;
            }
            if (!p || a < p->lo || a >= p->hi) {
                p = nullptr;
                auto it = imported.upper_bound(a);
                if (it != imported.begin() && a < std::prev(it)->second.hi) p = &std::prev(it)->second;
            }
            if (!p || (p->hi - a) & 3) { fail(1); continue; }
            const uint64_t end = std::min(a + 4096, p->hi);
            const uint64_t dst = cap + (uint64_t)i * 4096, src = p->shadow_address + (a - p->lo);   // (src: the diff fixes')
            const size_t first = late_fixes.size();
            bool any = false;
            uint64_t stamp_key = UINT64_MAX;
            VkBuffer stamp_buf = VK_NULL_HANDLE;
            if (wb_direct.get(pg) > D) { fail(6); continue; }   // (written in place by a submission not done: which words, unknown)
            const bool whole = wb_whole_pages.get(pg) > D, diffed = wb_diff_pages.get(pg) > D;
            if (whole && diffed) { fail(5); continue; }   // (both pending: the fix's workgroups have no order between them)
            if (whole && p->hi - p->lo <= kLateShadowPoolMax) late_shadow_pools.insert(p->lo);   // (its next write-backs: the diff pass)
            if (whole) {   // (from its snapshot: the pending copies' ranges, as they wrote them)
                const auto sit = snap_pages.find((uint32_t)pg);
                if (sit == snap_pages.end()) {
                    snap_page_make((uint32_t)pg);
                    fail(3);
                    continue;
                }
                SnapPage& s = sit->second;
                s.late = mem_rec_value;   // (kept from snap_pages_reclaim for kSnapIdle recordings, and its fixes with it)
                std::erase_if(s.ranges, [](const std::array<uint64_t, 3>& r) { return r[2] <= mem_completed; });
                if (D + 1 < s.since) { fail(4); continue; }
                bool odd = false;
                for (const auto& r : s.ranges) {
                    if (r[2] <= D) continue;
                    if ((r[0] | r[1]) & 3 || a + r[1] > end) { odd = true; break; }
                    late_fixes.push_back({dst + r[0], snap_address + (uint64_t)s.slot * 4096 + r[0], 0, (uint32_t)((r[1] - r[0]) / 4), 0});
                    any = true;
                }
                if (odd || !any) { late_fixes.resize(first); fail(5); continue; }
            }
            if (diffed) {
                if (!p->shadow || !p->shadow_address) { fail(3); continue; }
                const auto it = stamp_blocks.find(a >> kStampShift);
                if (it == stamp_blocks.end()) {
                    stamp_block_make(*p, a);
                    fail(3);
                    continue;
                }
                if (it->second.pool != p->lo || it->second.shadow != p->shadow) {   // (another shadow since: filled again, counts from then)
                    if (it->second.pool != p->lo) {   // (another pool's: its write-backs stamp it from now on, stamps_in)
                        if (--stamp_pools[it->second.pool] <= 0) stamp_pools.erase(it->second.pool);
                        stamp_pools[p->lo]++;
                    }
                    it->second.pool = p->lo, it->second.shadow = p->shadow, it->second.since = 0;
                    stamp_unfilled.push_back(it->first);
                    fail(3);
                    continue;
                }
                if (!it->second.since || D + 1 < it->second.since) { fail(4); continue; }
                late_fixes.push_back({dst, src, it->second.address + (a & kStampMask), (uint32_t)((end - a) / 4), (uint32_t)D});
                stamp_key = it->first, stamp_buf = it->second.buf;
                any = true;
            }
            if (!any && wb_pages.get(pg) <= D) continue;   // (its write-backs done by now: the copy below is all it needs)
            if (!any) {   // (late, with no write-back of these kinds pending: unknown, so as before)
                static int told;
                if (told++ < 12)
                    logf("vk: late pages' fix: page %#llx late with no write-back of a known kind: written back %llu, the capture saw "
                         "%llu done, diff %llu, whole %llu (pool %#llx%s)", (unsigned long long)a,
                         (unsigned long long)wb_pages.get(pg), (unsigned long long)D, (unsigned long long)wb_diff_pages.get(pg),
                         (unsigned long long)wb_whole_pages.get(pg),
                         (unsigned long long)p->lo, p->shadow ? ", shadow" : "");
                fail(6);
                continue;
            }
            LatePage lp;
            lp.buffer = c.buffer, lp.alloc = c.alloc, lp.slot = (uint8_t*)c.map + (uint64_t)i * 4096, lp.nbytes = c.nbytes;
            lp.late_value = c.late_value, lp.first = first, lp.n = late_fixes.size() - first;
            lp.pool = p->lo, lp.shadow = p->shadow, lp.stamp_key = stamp_key, lp.stamp_buf = stamp_buf;
            pages.push_back({(uint32_t)pg, lp});
        }
    }
    if (why >= 0) {
        late_fixes.resize(late_built_mark);
        st_lf_fell[why]++;
        return false;
    }
    {   // (every late page copied again, with no wait: the write-backs done by D are in it, the fixes give the rest)
        uint8_t* const base = (uint8_t*)host->guest_base();
        for (uint32_t i : c.late)
            if (copied[i]) guarded_copy((uint8_t*)c.map + (uint64_t)i * 4096, base + ((uint64_t)c.pages[i] << kPageShift), 4096);
        flush_mapped(c.alloc, c.nbytes);
    }
    for (auto& [pg, lp] : pages) {
        late_pages[pg] = lp, late_built.push_back(pg);
        (lp.stamp_key != UINT64_MAX ? st_lfx.fix_diff_pages : st_lfx.fix_whole_pages)++;
    }
    st_lf_fixed++, st_lf_pages += (int64_t)pages.size(), st_lf_fixes += (int64_t)(late_fixes.size() - late_built_mark);
    return true;
}
void late_fix_reap();
void late_fix_shadows_freed();   // (defined with the write-back's diff, where its freed shadows are known)
bool late_fix_take(Capture& c) {   // (take_capture; pools_mu not held)
    if (!late_fix_on()) return false;
    std::lock_guard lk(pools_mu);
    late_fix_shadows_freed();
    late_fix_reap();
    return late_fix_build(c);
}
// (pools_mu held) the last build's buffer kept with the captures, or not: then nothing reads it and its fixes go
void late_fix_kept(bool kept, uint64_t value) {
    if (kept) {
        for (uint32_t pg : late_built)
            if (const auto it = late_pages.find(pg); it != late_pages.end()) it->second.cap_value = value;
        return;
    }
    late_fixes.resize(late_built_mark);
    for (uint32_t pg : late_built) late_pages.erase(pg);
    late_built.clear();
}
// (pools_mu held) a read on the CPU of a page in a capture's buffer whose late page has a fix: it reads what the GPU's copies
// out of the buffer read. Fixed already: the buffer as the fix left it. Recorded in a submission before this one: that one
// waited for, then the same. Recorded in an earlier part of this submission (parts go to the GPU while the later ones are
// recorded: that part's fix may be running, or run after this read): that part waited for (it is submitted, so the wait
// cannot be for work nobody sends), then the same, and nothing is written to the capture. A fix left to run over a page
// copied again here would put the write-backs' words back over the words the game's thread wrote after they landed
// (late_fix_cpu_read of the PR 248 nightlies did). Not recorded yet, or recorded in this part (not submitted: the GPU has not
// read its table): its fix dropped (the table's counts 0), and the page waits and is copied again, as before. The same for
// an earlier part that cannot be waited for: vk_part_wait says so only when the recordings have no timeline of their own or
// RX_VK_PER_QUEUE_FENCES=0 (no device and no OS decides it), and then the table's counts are zeroed while the GPU may be
// reading it: that is the race this way has, and the log's late-fix line counts those reads ("after the wait of an earlier
// part" and "of them copied again, not waited for"). A wait that ran past kPartWaitGuard (a hang guard, logged) is not
// repeated for that part
constexpr uint64_t kPartWaitGuard = 5000000000ull;   // (ns)
void late_fix_cpu_read(uint32_t page, VkBuffer buffer, uint8_t* slot) {
    if (late_pages.empty()) return;
    const auto it = late_pages.find(page);
    if (it == late_pages.end() || it->second.buffer != buffer || it->second.slot != slot) return;
    LatePage& lp = it->second;
    static uint64_t part_wait_failed = 0;   // (a part waited for past the guard is not waited for again)
    bool fixed = lp.fix_value && lp.fix_value <= mem_completed;   // (the buffer is as the fix left it)
    if (fixed) st_lfx.rd_fixed++;
    if (!fixed && lp.fix_value && lp.fix_value < mem_rec_value) vk_timeline_wait(lp.fix_value), fixed = true, st_lfx.rd_earlier_rec++;
    if (!fixed && lp.fix_value && lp.fix_part && lp.fix_part != mem_rec_part.load()) {   // (an earlier part of this recording)
        const int waited = lp.fix_part == part_wait_failed ? 0 : vk_part_wait(lp.fix_part, kPartWaitGuard);
        if (waited > 0) fixed = true, st_lf_part_waits++;
        else {
            st_lf_part_fell++;
            if (waited == 0 && lp.fix_part != part_wait_failed) {
                part_wait_failed = lp.fix_part;
                logf("vk: late pages' fix: part %llu not done after %llu s: its pages are copied again", (unsigned long long)lp.fix_part,
                     (unsigned long long)(kPartWaitGuard / 1000000000ull));
            }
        }
    }
    if (fixed) {
        invalidate_mapped(lp.alloc, lp.nbytes);
    } else {
        if (!lp.fix_value) {
            st_lfx.rd_not_recorded++;
            for (size_t k = lp.first; k < lp.first + lp.n && k < late_fixes.size(); k++) late_fixes[k].count = 0;
        } else if (lp.fix_map) {
            if (lp.fix_part == mem_rec_part.load()) st_lfx.rd_this_part++;
            for (size_t k = 0; k < lp.n; k++) lp.fix_map[k].count = 0;
            flush_mapped(lp.fix_alloc, lp.fix_end);
        }
        vk_timeline_wait(lp.late_value);
        guarded_copy(slot, (uint8_t*)host->guest_base() + ((uint64_t)page << kPageShift), 4096);
        flush_mapped(lp.alloc, lp.nbytes);
    }
    st_lf_cpu_reads++;
    late_pages.erase(it);
}
// (pools_mu held) the stamps given back and the fixes known done, let go
void late_fix_reap() {
    static uint64_t reaps;
    if (++reaps % 64 == 0) {
        stamps_drop_unused();
        std::erase_if(late_shadow_pools, [](uint64_t lo) { return !imported.count(lo); });   // (pools gone: their shadow no longer wanted)
    }
    while (!dead_stamps.empty() && dead_stamps.front().value <= mem_completed) {
        destroy_buffer(dead_stamps.front().buf, dead_stamps.front().alloc);
        dead_stamps.pop_front();
    }
    for (auto it = late_pages.begin(); it != late_pages.end();)
        it = it->second.fix_value && it->second.fix_value <= mem_completed ? late_pages.erase(it) : std::next(it);
}
// (pools_mu held) the stamps' new blocks filled and the taken captures' fixes recorded, in the recording's uploads: right
// before anything copies out of a capture's buffer on the GPU (mirror_sync, mirror_make) and before its write-back.
// Not at a recording's start: in a burst the captures of its later pieces are taken while its recording goes on, and
// memory_begin_submission gives mirrors back after begin_recording. The upload command buffer runs after every recording
// before it, so after the write-backs the fixes wait for; and before this recording's own work
void late_fix_emit() {
    if (stamp_unfilled.empty() && late_fixes.empty()) return;
    late_built.clear();
    VkCommandBuffer up = upload_command_buffer();   // (its full barrier: after the submissions before, their write-backs)
    for (uint64_t key : stamp_unfilled) {
        const auto it = stamp_blocks.find(key);
        if (it == stamp_blocks.end()) continue;
        vkCmdFillBuffer(up, it->second.buf, 0, VK_WHOLE_SIZE, (uint32_t)(mem_rec_value - 1));
        it->second.since = mem_rec_value + 1;   // (the recording's parts before this one wrote back with no stamps: from the next)
    }
    stamp_unfilled.clear();
    if (!late_fixes.empty()) {
        // (each page's shadow and stamps still what its fixes read: else its fixes go, and it waits and is copied again, as before)
        bool all_gone = true;
        for (auto& [pg, lp] : late_pages) {
            if (lp.fix_value) continue;
            const auto pi = imported.find(lp.pool);
            const Pool* p = pi != imported.end() ? &pi->second : nullptr;
            bool ok = p && p->shadow == lp.shadow;
            if (ok && lp.stamp_key != UINT64_MAX) {
                const auto sb = stamp_blocks.find(lp.stamp_key);
                ok = sb != stamp_blocks.end() && sb->second.buf == lp.stamp_buf && sb->second.shadow == lp.shadow;
            }
            if (ok) { all_gone = false; continue; }
            for (size_t k = lp.first; k < lp.first + lp.n && k < late_fixes.size(); k++) late_fixes[k].count = 0;
            lp.fix_value = UINT64_MAX;   // (marked: waited for below)
            st_lf_moved++;
        }
        const uint64_t bytes = late_fixes.size() * sizeof(LateFix);
        LateFixTable* t = all_gone ? nullptr : late_fix_table_get(bytes);
        if (!t && !all_gone) {   // (no table free: what the fixes do, done by the wait, as before)
            st_lf_no_table++;
            for (auto& [pg, lp] : late_pages)
                if (!lp.fix_value) lp.fix_value = UINT64_MAX;
        }
        if (t) {
            memcpy(t->map, late_fixes.data(), bytes);
            flush_mapped(t->alloc, bytes);
            // (after what this upload command buffer wrote since its last barrier: this emit can run several times in one
            // recording, and between two runs shadow_sync_copy writes a pool's shadow, which the diff fixes read; the stamps'
            // fills above too. Left out when nothing came in between: the dedupe)
            full_barrier(up, "late pages' fix (before)");
            GprofSpan gp(up, "late pages' fix (shadows, snapshots -> capture buffers)");
            gp.items = (int)late_fixes.size();
            vkCmdBindPipeline(up, VK_PIPELINE_BIND_POINT_COMPUTE, late_fix_pipe.pipe);
            const struct { uint64_t table; uint32_t count, pad; } pc{t->address, (uint32_t)late_fixes.size(), 0};
            vkCmdPushConstants(up, late_fix_pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            const uint32_t n = (uint32_t)late_fixes.size();
            vkCmdDispatch(up, std::min<uint32_t>(n, 65535u), (n + 65534u) / 65535u, 1);
            for (auto& [pg, lp] : late_pages)
                if (!lp.fix_value) {
                    lp.fix_value = mem_rec_value, lp.fix_map = (LateFix*)t->map + lp.first;
                    lp.fix_alloc = t->alloc, lp.fix_part = mem_rec_part.load(), lp.fix_end = (lp.first + lp.n) * sizeof(LateFix);
                    if (!snap_pages.empty())   // (its snapshot's slot read by this recording: not given back before it is done)
                        if (const auto sp = snap_pages.find(pg); sp != snap_pages.end()) sp->second.used = std::max(sp->second.used, mem_rec_value);
                    for (auto& [g, cb] : cap_bufs)   // (its buffer kept until this recording is done: it writes there)
                        if (cb.buffer == lp.buffer && cb.value == lp.cap_value) cb.last_use = std::max(cb.last_use, mem_rec_value);
                }
        }
        uint64_t v = 0;   // (the pages whose fixes went: the wait and the copy, as before)
        for (const auto& [pg, lp] : late_pages)
            if (lp.fix_value == UINT64_MAX) v = std::max(v, lp.late_value);
        if (v) {
            vk_timeline_wait(v);
            for (auto it = late_pages.begin(); it != late_pages.end();) {
                if (it->second.fix_value != UINT64_MAX) { ++it; continue; }
                guarded_copy(it->second.slot, (uint8_t*)host->guest_base() + ((uint64_t)it->first << kPageShift), 4096);
                flush_mapped(it->second.alloc, it->second.nbytes);
                it = late_pages.erase(it);
            }
        }
        late_fixes.clear();
    }
    full_barrier(up);   // (the stamps filled and the capture buffers fixed before anything copies from them)
    static int64_t emits;
    if (++emits % 600 == 0) {
        logf("vk: late pages' fix (600 recordings with one): of %lld captures with late pages %lld fixed (%.1f pages, %.1f fixes "
             "a capture), waited as before: %lld no pool, %lld no stamps or shadow yet, %lld stamps too new, %lld "
             "whole copies, %lld in place or unknown, %lld a page's earlier fix not recorded yet, %lld other; %lld read on the CPU first, %lld with no table, %lld pages whose shadow changed "
             "first; stamps %zu blocks (%llu KB); of the reads on the CPU, %lld waited for an earlier part's fix, %lld copied the page "
             "again instead (that part not waited for); the paths: reads on the CPU with the fix done %lld, of an earlier recording %lld, "
             "not recorded yet %lld, of this part %lld; pages fixed from stamps %lld, from snapshots %lld; the shadows: %lld pages "
             "synced from captures, %lld made known by it, %lld left unknown because the replay or the collection wrote them since",
             (long long)st_lf_takes, (long long)st_lf_fixed, st_lf_fixed ? (double)st_lf_pages / st_lf_fixed : 0.0,
             st_lf_fixed ? (double)st_lf_fixes / st_lf_fixed : 0.0, (long long)st_lf_fell[1],
             (long long)st_lf_fell[3], (long long)st_lf_fell[4], (long long)st_lf_fell[5], (long long)st_lf_fell[6],
             (long long)st_lf_fell[2], (long long)st_lf_fell[0], (long long)st_lf_cpu_reads, (long long)st_lf_no_table, (long long)st_lf_moved, stamp_blocks.size(),
             (unsigned long long)(stamp_bytes >> 10), (long long)st_lf_part_waits, (long long)st_lf_part_fell,
             (long long)st_lfx.rd_fixed, (long long)st_lfx.rd_earlier_rec, (long long)st_lfx.rd_not_recorded, (long long)st_lfx.rd_this_part,
             (long long)st_lfx.fix_diff_pages, (long long)st_lfx.fix_whole_pages, (long long)st_lfx.sync_pages, (long long)st_lfx.sync_known,
             (long long)st_lfx.sync_left_unknown);
        st_lf_takes = st_lf_fixed = st_lf_pages = st_lf_fixes = st_lf_cpu_reads = st_lf_no_table = st_lf_moved = st_lf_part_waits = st_lf_part_fell = 0;
        st_lfx = LateStats{};
        for (int64_t& f : st_lf_fell) f = 0;
    }
}
// ---- the late pages left to their reads (RX_VK_LATE_DEFER, 2026-11-14) ----
// A capture's late page (capture_make: a page the CPU wrote that a submission still on the GPU writes back) is copied again
// once that submission is done, and take_capture waited for it, on the replay's thread, at every capture that had one. Where
// the buffer pools have no mirror in VRAM (an integrated GPU: the Steam Deck), nothing on the GPU reads a capture's copy of a
// page: the draws bind guest memory in place, and the mirrors' syncs, the only GPU copies out of a capture's buffer, have no
// mirror to fill. Its readers are the CPU's: the replay's reads as submitted (memory_read_as_submitted) and the texture shadow.
// So a late page outside the texture storage is left as the capture copied it, noted, and copied again at the first read of
// it, after its own write-back, as the wait would have done; the texture storage's late pages wait as before. Once the game's
// reads of GPU results stop waiting (RX_VK_READBACK_LATE=newest), the game writes those pages again while their submission
// runs, and on the Steam Deck LCD at 1280x720 (Kokiri Forest) the capture's wait was 69-94 of 600 takes, 2.5-3.5 ms a take
// on average, about 17 ms a frame of the replay's "memory sync". RX_VK_LATE_DEFER=0: the wait, as before. Off where pools
// have mirrors (their syncs copy out of the captures) and with the parallel replay (its workers read the captures too)
namespace {
bool mirror_on();   // (below)
struct LateDefer {
    uint32_t gen = 0, slot = 0;   // (the capture's generation and the page's slot in its buffer: the copy that is stale)
    uint64_t value = 0;           // (the write-back the copy missed)
};
std::unordered_map<uint32_t, LateDefer> late_defer;   // (by page; pools_mu)
int64_t st_ld_takes, st_ld_pages, st_ld_kept, st_ld_reads, st_ld_read_waits;   // (pools_mu; logged with a capture's take, every 600)
int64_t st_ld_tex;   // (late pages in a texture's storage, which wait: the replay's thread, logged with the rest)
double st_ld_read_wait_ms;
} // namespace
bool late_defer_on() {   // (readback_early.h's defer: where no pool has a mirror, as RX_VK_READBACK_EARLY unless given)
    static const bool on = [] {
        const char* e = getenv("RX_VK_LATE_DEFER");
        const char* par = getenv("RX_VK_PARALLEL");
        const bool v = readback_early::defer(e, mirror_on(), par, readback_early_on());
        logf("vk: late pages left to their reads %s", v ? (e ? "on (RX_VK_LATE_DEFER)" : "on, with the early reads (RX_VK_LATE_DEFER=0: off)")
             : mirror_on() ? "off: the pools have mirrors" : readback_early::parallel(par) ? "off: the parallel replay"
             : e ? "off (RX_VK_LATE_DEFER)" : "off, as the early reads (RX_VK_LATE_DEFER=1: on)");
        return v;
    }();
    return on;
}
bool late_defer_any() { return !late_defer.empty(); }
/// (pools_mu held) A read on the CPU of a page whose kept copy is late (late_defer_split): after the write-back it missed, the
/// copy taken again from guest memory, as take_capture's wait did, then no longer late
void late_defer_cpu_read(uint32_t page, uint32_t gen, uint32_t slot, VmaAllocation alloc, uint8_t* map) {
    const auto it = late_defer.find(page);
    if (it == late_defer.end()) return;
    const LateDefer d = it->second;
    late_defer.erase(it);
    if (d.gen != gen || d.slot != slot) return;   // (another capture's copy: that one is not late)
    st_ld_reads++;
    if (d.value > vk_timeline_completed()) {
        const auto tw = std::chrono::steady_clock::now();
        vk_timeline_wait(d.value);
        st_ld_read_waits++;
        st_ld_read_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw).count();
    }
    guarded_copy(map + (uint64_t)slot * 4096, (uint8_t*)host->guest_base() + ((uint64_t)page << kPageShift), 4096);
    flush_mapped_range(alloc, (uint64_t)slot * 4096, 4096);
}
/// The late pages of c that are left to their reads (indices into c.pages, into `out`), and the write-back the rest wait for (0:
/// none). A page in a texture's own storage waits: the shadow copies it at the take, for that texture's uploads. The shadow's
/// spans are the whole pools (up to 256 MB) textures were uploaded from, and OoT's GPU results (the camera block, the
/// meters) share pools with textures: a page in a span but in no texture's storage is left to its reads, and the shadow lets
/// its stale copy go (take_capture's late_index). One whose write-back that wait covers anyway is copied again with the rest
uint64_t late_defer_split(const Capture& c, std::vector<uint32_t>& out, std::vector<uint64_t>& out_pv) {
    out.clear(), out_pv.clear();
    uint64_t wait = 0;
    {
        std::lock_guard sk(shadow_mu);
        RangeWalk in_tex{tex_merged};   // (c.late in address order: an ordered subset of c.pages)
        for (size_t k = 0; k < c.late.size(); k++) {
            const uint64_t a = (uint64_t)c.pages[c.late[k]] << kPageShift;
            if (in_tex.in(a) && texture_storage_any(a, 4096)) wait = std::max(wait, c.late_pv[k]), st_ld_tex++;
        }
    }
    for (size_t k = 0; k < c.late.size(); k++)
        if (c.late_pv[k] > wait) out.push_back(c.late[k]), out_pv.push_back(c.late_pv[k]);
    return wait;
}
bool take_capture(std::unique_ptr<Capture> c, uint64_t value, uint64_t completed) {
    const auto tk0 = std::chrono::steady_clock::now();
    bool fixed = false;   // (the late pages fixed on the GPU, no wait: late_fix_take)
    static thread_local std::vector<uint32_t> deferred;   // (indices into c->pages: late pages left to their reads)
    static thread_local std::vector<uint64_t> deferred_pv;   // (and the write-back each missed)
    deferred.clear(), deferred_pv.clear();
    if (c->late_value && c->map) {   // (the pages a submission still on the GPU writes back: see capture_make)
      if (!(fixed = late_fix_take(*c))) {
        uint64_t wait = c->late_value;
        if (late_defer_on() && c->late_pv.size() == c->late.size()) wait = late_defer_split(*c, deferred, deferred_pv);
        // (timed apart: the replay thread waits here for the GPU, the more often the fewer pools have a mirror. With
        // RX_VK_MIRROR_MB=1024 on an 8 GB card it was most of a capture's 2.4-3 ms, six submits a frame: Hyrule Field at
        // 35-45 fps instead of 55, issue 995)
        if (wait) {
            const auto tw = std::chrono::steady_clock::now();
            vk_timeline_wait(wait);
            st_tk_late += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw).count();
            st_late_wait_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - tw).count(),
                                      std::memory_order_relaxed);   // (longshot: the frame trace's late_wait_ms)
            st_tk_late_n++;
            uint8_t* const base = (uint8_t*)host->guest_base();
            size_t d = 0;   // (deferred: in c->late's order)
            for (uint32_t i : c->late) {
                if (d < deferred.size() && deferred[d] == i) { d++; continue; }
                guarded_copy((uint8_t*)c->map + (uint64_t)i * 4096, base + ((uint64_t)c->pages[i] << kPageShift), 4096);
            }
            flush_mapped(c->alloc, c->nbytes);
        }
      }
    }
    const auto tl = std::chrono::steady_clock::now();
    std::lock_guard lk(pools_mu);
    const auto tk_locked = std::chrono::steady_clock::now();
    st_tk_lock += std::chrono::duration<double, std::milli>(tk_locked - tl).count();
    cur_cap_value = value;
    cur_cap_gen = 0;
    // (captures past the last kKeep, or past the byte budget, retired once the work that read them is done)
    const uint64_t kept_max = cap_kept_max();   // (CG1: by free memory on the PS5)
#ifdef __PROSPERO__
    if (kept_max < kCapBytesMax) cap_free_trim(kept_max / 4);   // (the spares down to their share at once)
#endif
    while (!cap_bufs.empty()) {
        auto oldest = cap_bufs.begin();
        const bool over = cap_bufs.size() > kKeep || cap_bytes > kept_max;
        if (!over || std::max(oldest->second.value, oldest->second.last_use) > completed) break;
        cap_buf_retire(oldest);
    }
    uint32_t g = 0;
    if (!c->pages.empty()) {
        g = ++gen_now;
        for (uint32_t p : c->pages) stamp_page(p, g);
        pages_collected += c->pages.size();
    }
    static thread_local std::vector<uint8_t> late_index;   // (by index in pages: a late page the GPU fixes)
    if (fixed) {
        late_index.assign(c->pages.size(), 0);
        for (uint32_t i : c->late) late_index[i] = 1;
    } else if (!deferred.empty()) {   // (a late page left to its reads, in the texture storage since the split)
        late_index.assign(c->pages.size(), 0);
        for (uint32_t i : deferred) late_index[i] = 1;
    }
    if (!c->pages.empty() && tex_capture_on()) {   // (the texture storage it took: the shadow, as of this submit)
        std::lock_guard sk(shadow_mu);
        shadow_seq++;
        // (the copies of pages no capture took in the last 256 submits go, over 32 MB of them, every 256 captures: such a page is what guest
        // memory holds (a write drops its copy), and the cap's sweep below came only at 256 MB. RX_VK_SHADOW_SWEEP_OFF=1: the cap's alone)
        static const bool sweep_off = env_on("RX_VK_SHADOW_SWEEP_OFF");
        if (!sweep_off && shadow_seq % 256 == 0 && shadow_n.load(std::memory_order_relaxed) > 8192)
            for (auto it = shadow.begin(); it != shadow.end();) {
                if (it->second.seq + 256 >= shadow_seq) { ++it; continue; }
                auto r = shadow_regions.find(it->first >> 9);
                if (r != shadow_regions.end() && --r->second == 0) shadow_regions.erase(r);
                it = shadow.erase(it);
                shadow_n--;
            }
        if (!tex_merged.empty()) {
            // (every page written since the last capture: its old copy is stale; the ones copied now replace it)
            // (longshot: those copied now are overwritten in place below, their buffers kept: erasing every written page and
            // inserting the copied ones again was a free, an allocation and two hash operations a page, for the pages the
            // game rewrites every frame. c->slots[i] is the index in c->pages of c->copied[i], in order)
            {
                RangeWalk in_tex{tex_merged};
                size_t j = 0;
                for (size_t i = 0; i < c->pages.size(); i++) {
                    if (j < c->slots.size() && c->slots[j] == i) {
                        j++;
                        continue;
                    }
                    const uint32_t p = c->pages[i];
                    if (in_tex.in((uint64_t)p << 12)) shadow_erase(p);
                }
            }
            bool swept = false;
            static int64_t st_takes, st_from_stage, st_from_map, st_cached;   // (the shadow copies by source and the takes whose buffer was cached, logged every 600 takes; shadow_mu)
            int64_t from_stage = 0, from_map = 0;
            static thread_local std::vector<CopyPair> pairs;   // (the copies, made together once the slots are known)
            pairs.clear();
            size_t i = 0;
            RangeWalk in_tex{tex_merged};   // (c->copied in address order too: a subset of c->pages)
            for (; i < c->copied.size(); i++) {
                const uint32_t p = c->copied[i];
                if (!in_tex.in((uint64_t)p << 12)) continue;
                if ((fixed || !deferred.empty()) && late_index[c->slots[i]]) {   // (its bytes are fixed on the GPU, or are to come: read from guest memory instead)
                    shadow_erase(p);
                    continue;
                }
                if (shadow_n.load(std::memory_order_relaxed) >= kShadowMax && !shadow.count(p)) {
                    if (swept) break;
                    swept = true;
                    for (auto it = shadow.begin(); it != shadow.end();) {
                        if (it->second.seq + 64 >= shadow_seq) { ++it; continue; }
                        auto r = shadow_regions.find(it->first >> 9);
                        if (r != shadow_regions.end() && --r->second == 0) shadow_regions.erase(r);
                        it = shadow.erase(it);
                        shadow_n--;
                    }
                    if (shadow_n.load(std::memory_order_relaxed) >= kShadowMax) break;
                }
                ShadowPage& slot = shadow[p];
                if (!slot.b) {
                    slot.b.reset(new uint8_t[4096]);
                    shadow_regions[p >> 9]++;
                    shadow_n++;
                }
                slot.seq = shadow_seq;
                // (the staging, ordinary RAM, when it holds the page; else the capture buffer, maybe write-combined)
                const int32_t sx = c->sidx.empty() ? -1 : c->sidx[c->slots[i]];
                if (sx >= 0) pairs.push_back({slot.b.get(), (const uint8_t*)c->stage.get() + (uint64_t)sx * 4096}), from_stage++;
                else pairs.push_back({slot.b.get(), (const uint8_t*)c->map + (uint64_t)c->slots[i] * 4096}), from_map++;
            }
            // (shadow_mu still held: no slot taken here goes before its copy; the sweep above drops only older ones)
            if (!pairs.empty()) copy_pairs(pairs.data(), (int64_t)pairs.size());
            st_from_stage += from_stage, st_from_map += from_map, st_cached += c->buf_cached ? 1 : 0;
            if (++st_takes % 600 == 0) {
                logf("vk: shadow staging (600 takes): %lld shadow copies from staging, %lld from the capture buffer; capture buffers: %lld "
                     "host-cached, %lld not (write-combined: staged)%s", (long long)st_from_stage, (long long)st_from_map,
                     (long long)st_cached, (long long)(600 - st_cached), stage_on() ? "" : " (RX_VK_SHADOW_STAGE=0)");
                st_from_stage = st_from_map = 0, st_cached = 0;
            }
            for (; i < c->copied.size(); i++)   // (the shadow full: the copied pages not replaced lose their old copies)
                if (in_tex.in((uint64_t)c->copied[i] << 12)) shadow_erase(c->copied[i]);
        }
    }
    const auto tk1 = std::chrono::steady_clock::now();
    if (!c->copied.empty() && g && c->map) {   // (its buffer kept with the captures, for the mirror syncs)
        CapBuf b{value, c->buffer, c->alloc, c->bsize, c->map};
        c->buffer = VK_NULL_HANDLE, c->alloc = nullptr, c->map = nullptr, c->bsize = 0;
        cap_bufs.emplace(g, b);
        cap_bytes += b.size;
        cur_cap_gen = g;
        if (!late_defer.empty())   // (a page this capture took again is no longer late in an older one)
            for (uint32_t p : c->copied) late_defer.erase(p);
        for (size_t i = 0; i < c->copied.size(); i++) cap_entry_set(c->copied[i], CapEntry{g, c->slots[i]});
        for (size_t k = 0; k < deferred.size(); k++) {   // (its late pages left to their reads: late_defer_cpu_read)
            const uint32_t p = c->pages[deferred[k]];
            const CapEntry e = cap_entry(p);
            if (e.gen == g && e.slot == deferred[k]) late_defer[p] = {g, deferred[k], deferred_pv[k]}, st_ld_kept++;
        }
    }
    if (!deferred.empty()) st_ld_takes++, st_ld_pages += (int64_t)deferred.size();
    if (fixed) late_fix_kept(c->buffer == VK_NULL_HANDLE, value);   // (the buffer kept with the captures: else nothing reads the pages)
    cap_view_bump();
    stage_put(*c);   // (the shadow's copies from it are done: copy_pairs returned)
    if (c->map) cap_buf_free(c->buffer, c->alloc, c->map, c->bsize), c->buffer = VK_NULL_HANDLE, c->map = nullptr;
    {
        std::lock_guard lk(cap_mu);
        if (spare.size() < 8) spare.push_back(std::move(c));
    }
    {   // (every 600 takes: where a take's time went)
        const auto tk2 = std::chrono::steady_clock::now();
        static int64_t n;
        st_tk_stamp += std::chrono::duration<double, std::milli>(tk1 - tk_locked).count();
        st_tk_all += std::chrono::duration<double, std::milli>(tk2 - tk0).count();
        if (++n % 600 == 0) {
            logf("vk: a capture taken (ms): all %.3f; GPU wait for late pages %.3f (%lld of 600 takes), pools lock %.3f, retires "
                 "and stamps %.3f, bytes copied %.3f; %zu kept (%llu MB), %zu spare buffers, %zu texture pages copied (%llu MB)",
                 st_tk_all / 600, st_tk_late / 600, (long long)st_tk_late_n, st_tk_lock / 600, st_tk_stamp / 600, st_tk_copy / 600,
                 cap_bufs.size(), (unsigned long long)(cap_bytes >> 20), cap_free.size(), shadow_n.load(std::memory_order_relaxed),
                 (unsigned long long)(shadow_n.load(std::memory_order_relaxed) >> 8));
            st_tk_all = st_tk_stamp = st_tk_copy = st_tk_late = st_tk_lock = 0, st_tk_late_n = 0;
            if (late_defer_on()) {   // (and the late pages left to their reads; a copy no read came for, gone with its capture)
                std::erase_if(late_defer, [](const auto& kv) { return !cap_bufs.count(kv.second.gen); });
                logf("vk: late pages left to their reads (600 takes): %lld pages in %lld takes (%lld kept with their capture), %lld "
                     "read on the CPU, %lld of them waited (%.2f ms in all); %zu still late; %lld late pages in a texture's storage "
                     "waited at the take", (long long)st_ld_pages, (long long)st_ld_takes, (long long)st_ld_kept, (long long)st_ld_reads,
                     (long long)st_ld_read_waits, st_ld_read_wait_ms, late_defer.size(), (long long)st_ld_tex);
                st_ld_pages = st_ld_takes = st_ld_kept = st_ld_reads = st_ld_read_waits = st_ld_tex = 0, st_ld_read_wait_ms = 0;
            }
        }
    }
    return true;
}
bool memory_take_capture(uint64_t value, uint64_t completed) {
    if (completed > mem_completed) mem_completed = completed;
    if (!capture_on()) return false;
    std::unique_ptr<Capture> c;
    {
        std::lock_guard lk(cap_mu);
        if (captures.empty()) return false;
        c = std::move(captures.front());
        captures.pop_front();
    }
    return take_capture(std::move(c), value, completed);
}
/// (longshot) A capture made and taken at once, for a submission going on from a wait the CPU's signal met
/// (vk_replay.cpp resume_queue): the CPU's writes up to that signal, which the console's GPU reads after its wait
bool memory_capture_now(uint64_t value, uint64_t completed) {
    if (completed > mem_completed) mem_completed = completed;
    std::unique_ptr<Capture> c = capture_make();
    return c && take_capture(std::move(c), value, completed);
}

namespace {

/// The imported pool holding [guest, guest + size) (imported now if it was not yet); null outside the pools.
/// pools_mu held.
Pool* pool_cache[4096];   // (by 64 KB page: the pools buffer bindings hit lately)
std::atomic<uint64_t> pools_gen{1};   // (bumped when a pool leaves the table: the recording threads' caches go stale)
struct TlPool {
    Pool* p;
    uint64_t gen;
};
// (a parallel replay thread's: by 64 KB page, read without the lock. Base PS5: made on a thread's first use and freed with
// it: as a plain thread_local array it was 16 KB of every thread's static TLS block with native TLS, PS5_NATIVE_TLS)
thread_local std::unique_ptr<TlPool[]> tl_pools_own;
inline TlPool* tl_pools() {
    TlPool* p = tl_pools_own.get();
    if (!p) tl_pools_own.reset(p = new TlPool[1024]());
    return p;
}

Pool* pool_of(uint64_t guest, uint64_t size) {
    if (!size || size > UINT64_MAX - guest) return nullptr;
    if (last_pool && guest >= last_pool->lo && guest + size <= last_pool->hi) return last_pool;
    Pool*& slot = pool_cache[(guest >> 16) & 4095];
    if (slot && guest >= slot->lo && guest + size <= slot->hi) return last_pool = slot;
    Pool* found = pool_lookup(guest, size);
    if (found) slot = found;
    return found;
}

// ---- pools imported in the background: an import took 5-45 ms (the driver locks the pages; the game's threads keep
// the address space busy committing theirs), and the game makes ~13 pools a second. The host says when the game makes
// one (memory_pool_created), a thread of ours imports it, and a lookup that finds one under way waits for it rather
// than importing it again. Imports made are handed over in a list (the lookup holds pools_mu, the thread never). ----
std::mutex bg_mu;
std::condition_variable bg_cv, bg_done_cv;
std::deque<std::pair<uint64_t, uint64_t>> bg_queue;
std::map<uint64_t, uint64_t> bg_inflight;   // [lo, hi) queued or being imported, under bg_mu
std::vector<std::pair<uint64_t, Pool>> bg_ready;
int64_t st_bg_imports, st_bg_waits, st_prefetch_sent, st_prefetch_used, st_prefetch_dropped;
void bg_main();
void bg_start() {   // (bg_mu held)
    static bool started;
    if (!started) {
        started = true;
        std::thread(bg_main).detach();
    }
}

void bg_main() {
    SetThreadDescription(GetCurrentThread(), L"mkw_vk imports");
    for (;;) {
        std::pair<uint64_t, uint64_t> r;
        {
            std::unique_lock lk(bg_mu);
            bg_cv.wait(lk, [] { return !bg_queue.empty(); });
            r = bg_queue.front();
            bg_queue.pop_front();
        }
        Pool p;
        const bool ok = import_pool(r.first, r.second, p);
        std::lock_guard lk(bg_mu);
        p.prefetched = true;
        if (ok) bg_ready.push_back({r.first, p}), st_bg_imports++;
        bg_inflight.erase(r.first);
        bg_done_cv.notify_all();
    }
}

/// The imports the thread made, into the table (pools_mu held); one already there makes the new one redundant
void bg_drain() {
    std::vector<std::pair<uint64_t, Pool>> ready;
    {
        std::lock_guard lk(bg_mu);
        if (bg_ready.empty()) return;
        ready.swap(bg_ready);
    }
    for (auto& [lo, p] : ready) {
        auto imp = imported.find(lo);
        if (imp != imported.end() && imp->second.hi >= p.hi) {
            destroy_import_buffer(p.buffer);
            vkFreeMemory(dev.device, p.memory, nullptr);
            for (VkDeviceMemory m : p.pieces) vkFreeMemory(dev.device, m, nullptr);
            continue;
        }
        bool overlap = false;   // (amd-fix: a chunk imported ahead that an import made since covers in part: the pools stay disjoint)
        for (auto o = imported.lower_bound(p.hi); o != imported.begin();) {
            --o;
            if (o == imp) continue;
            if (o->second.hi <= p.lo) {
                if (import_reach::beyond(live_reach, o->second.lo, p.lo)) break;   // (none further down reaches p.lo)
                continue;
            }
            overlap = true;
            break;
        }
        if (overlap) {
            st_prefetch_dropped++;
            destroy_import_buffer(p.buffer);
            vkFreeMemory(dev.device, p.memory, nullptr);
            for (VkDeviceMemory m : p.pieces) vkFreeMemory(dev.device, m, nullptr);
            continue;
        }
        if (imp != imported.end()) retire_pool(imp);
        imported_add(p);
        guest_pages_set(p.lo, p.hi, p.address);
    }
}

/// (amd-fix) An import on the replay thread stalled it 20-75 ms on an RX 9060 XT (the driver locks the chunk's pages, the
/// commit of fresh ones), a tiny uniform buffer's binding as long, ~40 times entering Kokiri: hitches. The chunks next to
/// one imported on demand, inside the game's pools, are imported ahead by the background thread; a lookup that needs one
/// still under way waits for it (less than importing it), and a chunk imported ahead and first bound sends for its own
/// neighbours. RX_VK_PREFETCH_CHUNKS: how many on each side (default 0: off, the background imports slowed the replay thread's own to 80-127 ms on AMD). (pools_mu held)
void prefetch_chunks(uint64_t lo, uint64_t hi, uint64_t chunk) {
    static const int n = getenv("RX_VK_PREFETCH_CHUNKS") ? std::max(0, atoi(getenv("RX_VK_PREFETCH_CHUNKS"))) : 0;
    if (n <= 0 || !chunk || !dev.external_memory_host || hi <= lo) return;
    auto in_game_pool = [](uint64_t a, uint64_t b) { return GuestPool::overlapping(guest_pools, a, b); };
    auto imported_over = [](uint64_t a, uint64_t b) {
        for (auto o = imported.lower_bound(b); o != imported.begin();) {
            --o;
            if (o->second.hi > a) return true;
            if (import_reach::beyond(live_reach, o->second.lo, a)) break;
        }
        return false;
    };
    std::vector<std::pair<uint64_t, uint64_t>> want;
    for (int k = 0; k < n; k++) {
        const uint64_t up = hi + (uint64_t)k * chunk;
        if (up < UINT64_MAX - chunk) want.push_back({up, up + chunk});
        const uint64_t down = (uint64_t)(k + 1) * chunk;
        if (lo >= down) want.push_back({lo - down, lo - down + chunk});
    }
    std::lock_guard lk(bg_mu);
    for (const auto& [a, b] : want) {
        if (b > (1ull << 40) || !in_game_pool(a, b) || imported_over(a, b)) continue;
        if (bg_inflight.contains(a)) continue;
        if (bg_inflight.size() >= 16) break;
        bg_start();
        bg_inflight.emplace(a, b);
        bg_queue.push_back({a, b});
        st_prefetch_sent++;
    }
    bg_cv.notify_one();
}

/// (imports by chunk (RX_VK_IMPORT_CHUNK_MB), not by pool: each import cost 5-45 ms in the driver, more as their number grew,
/// and the game makes ~13 pools a second; a chunk covers the pools after it at no cost)
/// (longshot) 4 MB, not 16: a pool's VRAM mirror is its import's whole range, and with 16 MB chunks 28-39% of the mirrors'
/// bytes were outside every game pool (DLAA 2560 x 1440: 459 of 1,666 MB in a Hyrule Field walk, up to 925 MB after Castle
/// Town to the field). At 4 MB the mirrors were 1,236-1,268 MB against 1,645-1,657 in the same walk, at the same frame rate
/// (58.1-58.6 against 58.2-59.0 fps); in Kokiri Forest 843 MB against 1,154; with a 6 GB allowance the VRAM peak stayed under
/// it (5,865-5,887 MB against 6,129-6,135) and the GPU's longest frame was 12.5-13.5 ms against 21.7-24.1 (the frame rate
/// went either way: 53.0 / 52.4 fps against 50.3 / 54.9). It takes ~50% more imports (91-94 against 59-65 in five minutes,
/// 0.8 s of driver time in all against 0.7, each one shorter): span_game_pools still takes a pool across a chunk's end into
/// one import. Only where the pools have mirrors (mirror_on): without them a chunk's padding costs no VRAM, and smaller chunks
/// would only mean more imports. RX_VK_IMPORT_CHUNK_MB=16: as before
bool mirror_on();
uint64_t import_chunk() {
    static const uint64_t chunk =
        (uint64_t)(getenv("RX_VK_IMPORT_CHUNK_MB") ? std::max(0, atoi(getenv("RX_VK_IMPORT_CHUNK_MB")))
#ifdef __PROSPERO__   // (2026-11-26, IC2: 4 on the PS5, where an import pins its units: 53.log, 1.1-1.3 GB imported against 2.0-2.9 with 16)
                                                   : 4
#else
                                                   : mirror_on() ? 4 : 16
#endif
                   ) << 20;
    return chunk;
}
/// (longshot) A game pool across a chunk's end had each chunk imported on its own, at the first binding in it, and a later
/// binding across the end imported the two again as one, on the replay thread: OoT's 16 MB pool at 0x1021745000 bound at
/// 0x1021ffff00+0x160 across 0x1022000000, 130-147 ms, the one hitch of a panning run in Kokiri. Up to this size an import
/// takes the chunks of the game pools across its ends too (RX_VK_IMPORT_SPAN_MB, default 64; 0: not)
uint64_t import_span() {
    static const uint64_t span = (uint64_t)(getenv("RX_VK_IMPORT_SPAN_MB") ? std::max(0, atoi(getenv("RX_VK_IMPORT_SPAN_MB"))) : 64) << 20;
    return span;
}
/// [lo, hi), chunk-aligned, grown over the game pools that run across its ends, while it stays within import_span (pools_mu held)
// (PS5 memory; the idea from HeyListen 5b66200, HOS_NOACCESS_RAM, docs/native-engine/memory-boundary.md section 6) The game's
// CPU_NO_ACCESS pools (NVN flag 0x1: render targets 0x0a1, and 0x021) are never written by the CPU: on PC 417 MB of their pages in
// RAM were zeros, taken in by the 16 MB chunk imports made for bindings of NEIGHBOURING pools (the driver locks an import's
// pages). On the console the same: an import's units are committed and pinned (hos_ps5_commit_now), which the zero reclaim then
// never gives back (klog: ~490 MiB of zero units backed for GPU imports). An import made for a binding leaves out the no-access
// pools the binding is not in, cut at the import alignment, never into the binding; a binding inside such a pool imports it as
// before. RX_VK_NOACCESS_CLIP=0: off (default on on the PS5, off elsewhere)
std::mutex noaccess_mu;
std::map<uint64_t, uint64_t> noaccess_pools;   // (lo -> hi: the game's CPU_NO_ACCESS pools alive, from nvn_native.c)
std::atomic<int64_t> noaccess_clipped{0};
bool noaccess_clip_on() {
    static const bool on = [] {
        if (const char* e = getenv("RX_VK_NOACCESS_CLIP")) return atoi(e) != 0;
#ifdef __PROSPERO__
        return true;
#else
        return false;
#endif
    }();
    return on;
}
void clip_noaccess(uint64_t& lo, uint64_t& hi, uint64_t blo, uint64_t bhi) {
    if (!noaccess_clip_on() || hi <= lo) return;
    const uint64_t a = align ? align : 4096;
    auto down = [a](uint64_t v) { return v / a * a; };
    auto up = [a](uint64_t v) { return (v + a - 1) / a * a; };
    const uint64_t was = hi - lo;
    std::lock_guard lk(noaccess_mu);
    auto it = noaccess_pools.upper_bound(lo);
    if (it != noaccess_pools.begin()) --it;
    for (; it != noaccess_pools.end() && it->first < hi; ++it) {
        const uint64_t plo = it->first, phi = it->second;
        if (phi <= lo) continue;
        if (phi <= blo) lo = std::max(lo, std::min(up(phi), down(blo)));        // (below the binding)
        else if (plo >= bhi) hi = std::min(hi, std::max(down(plo), up(bhi)));   // (above it)
    }
    if (hi - lo < was) {
        const int64_t total = noaccess_clipped.fetch_add((int64_t)(was - (hi - lo))) + (int64_t)(was - (hi - lo));
        static std::atomic<int> told{0};
        if (told++ < 8 || (told.load() % 256) == 0)
            logf("vk: an import made for a binding leaves out %llu KB of render-target pools the CPU never touches (%lld MB so far; "
                 "RX_VK_NOACCESS_CLIP=0: taken in)", (unsigned long long)((was - (hi - lo)) >> 10), (long long)(total >> 20));
    }
}
void span_game_pools(uint64_t& lo, uint64_t& hi, uint64_t chunk) {
    const uint64_t span = import_span();
    if (!chunk || hi - lo >= span) return;
    for (bool grew = true; grew;) {
        grew = false;
        for (const uint64_t e : {lo, hi}) {
            // (a pool across e that fits starts above e - span: the pools from there to e, as the host's may overlap)
            auto g = std::upper_bound(guest_pools.begin(), guest_pools.end(), e, [](uint64_t v, const GuestPool& p) { return v < p.lo; });
            while (g != guest_pools.begin()) {
                --g;
                if (g->lo + span <= e) break;
                if (g->lo >= e || g->hi <= e) continue;
                const uint64_t nlo = std::min(lo, g->lo / chunk * chunk), nhi = std::max(hi, (g->hi + chunk - 1) / chunk * chunk);
                if (nhi - nlo > span || (nlo == lo && nhi == hi)) continue;
                lo = nlo, hi = nhi, grew = true;
            }
        }
    }
}

Pool* pool_lookup(uint64_t guest, uint64_t size) {
    if (guest_pools.empty()) return nullptr;
    bg_drain();
    const long held = GuestPool::holding(guest_pools, guest, size);   // (longshot #3435: the game pool holding the range)
    if (held < 0) return nullptr;
    const auto it = guest_pools.begin() + held;
    const uint64_t chunk = import_chunk();
    const GuestPool range = chunk ? GuestPool{guest, guest + size} : *it;
    auto covering = [&]() {   // (the import holding the whole range: the last one starting at or below it, or one further down)
        for (auto c = imported.upper_bound(range.lo); c != imported.begin();) {
            --c;
            if (c->second.hi >= range.hi) return c;
            if (import_reach::beyond(live_reach, c->second.lo, range.hi)) break;   // (none further down reaches range.hi)
        }
        return imported.end();
    };
    auto imp = chunk ? covering() : imported.find(range.lo);
    if (chunk && range.hi > UINT64_MAX - (chunk - 1)) return nullptr;
    const uint64_t want_lo = chunk ? range.lo / chunk * chunk : range.lo;
    const uint64_t want_hi = chunk ? (range.hi + chunk - 1) / chunk * chunk : range.hi;
    if (chunk && imp == imported.end()) imp = imported.find(want_lo);   // (a smaller one there: made again, larger)
    if (imp == imported.end() || imp->second.hi < range.hi) {   // (under way in the background: waited for)
        bool waited = false;
        {
            std::unique_lock lk(bg_mu);
            auto under_way = [&] {   // (the pool's own import, or a chunk of the range imported ahead)
                for (const auto& [x, end] : bg_inflight)
                    if (x == range.lo || (chunk && x >= want_lo && x < want_hi)) return true;
                return false;
            };
            if (under_way()) {
                bg_done_cv.wait(lk, [&] { return !under_way(); });
                waited = true;
                st_bg_waits++;
            }
        }
        if (waited) {
            bg_drain();
            imp = chunk ? covering() : imported.find(range.lo);
            if (chunk && imp == imported.end()) imp = imported.find(want_lo);
        }
    }
    if (imp == imported.end() || imp->second.hi < range.hi || imp->second.lo > range.lo) {
        // (the new pool takes in every imported pool its range overlaps, and they are retired: the imported pools stay
        // disjoint. A range crossing a chunk's end made the chunk's pool again, larger, over the next chunk, whose own
        // pool stayed: two mirrors of the same memory. MKW's GPU culling wrote its instance data (a 2.4 MB storage
        // buffer) through one, the draws read it through the other, synced from guest memory before the submission's
        // write-back: the instances of a frame before or older, objects popping in and out, one-frame flashes.)
        uint64_t lo = 0, hi = 0;
        std::vector<uint64_t> overlapped;
        auto plan = [&](bool spanned) {   // (the range, the imported pools it takes in; spanned: span_game_pools's chunks too)
            bool touches_neighbour = false;
            lo = want_lo, hi = std::max(want_hi, imp != imported.end() ? imp->second.hi : 0);
            if (spanned && chunk) span_game_pools(lo, hi, chunk);
            if (chunk) clip_noaccess(lo, hi, range.lo, range.hi);   // (PS5 memory: not the no-access pools around the binding)
            for (bool grew = true; grew;) {
                grew = false;
                overlapped.clear();
                auto it = imported.lower_bound(hi);   // (the pools starting below hi, the last ones first)
                while (it != imported.begin()) {
                    --it;
                    if (it->second.hi <= lo) {
                        if (import_reach::beyond(live_reach, it->second.lo, lo)) break;   // (none further down reaches lo)
                        continue;
                    }
                    // A larger span anticipates future bindings. If only that padding reaches a live
                    // import, keep the neighbour and plan just the chunks this binding needs. A real
                    // crossing still merges the imports and inherits their GPU-written contents.
                    if (spanned && (it->second.hi <= want_lo || it->second.lo >= want_hi)) touches_neighbour = true;
                    overlapped.push_back(it->first);
                    if (it->second.lo < lo) lo = it->second.lo, grew = true;
                    if (it->second.hi > hi) hi = it->second.hi, grew = true;
                }
            }
            if (hi - lo > (1ull << 30)) {   // (no larger than 1 GB: then as before, the chunk's pool alone, overlaps logged)
                static int logged_big;
                if (logged_big++ < 8)
                    logf("vk: pool %#llx..%#llx would take in %zu pools, %llu MB: left overlapping", (unsigned long long)lo,
                         (unsigned long long)hi, overlapped.size(), (unsigned long long)((hi - lo) >> 20));
                lo = want_lo, hi = std::max(want_hi, imp != imported.end() ? imp->second.hi : 0);
                overlapped.clear();
                if (imp != imported.end()) overlapped.push_back(imp->first);
            }
            return touches_neighbour;
        };
        const bool prefer_narrow = plan(true);
        if (prefer_narrow) plan(false);
        const uint64_t first_lo = lo, first_hi = hi;
        Pool p;
        bool ok = false;
        for (int pass = 0; pass < 2 && !ok; pass++) {
            if (pass) {   // Retry the alternate range once if its address or size differs.
                plan(prefer_narrow);
                if (lo == first_lo && hi == first_hi) break;
            }
            const auto t0 = std::chrono::steady_clock::now();
            ok = import_pool(lo, hi, p);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            static double total_ms;
            static int n, logged;
            total_ms += ms, n++;
            if ((ms >= 2.0 && logged++ < 200) || n % 256 == 0)
                logf("vk: pool %#llx+%#llx imported in %.1f ms as %#llx..%#llx (%d imports, %.0f ms in all)",
                     (unsigned long long)range.lo, (unsigned long long)(range.hi - range.lo), ms, (unsigned long long)lo,
                     (unsigned long long)hi, n, total_ms);
        }
        if (!ok) {
            if (!import_cooling && failures++ < 16) {
                if (import_result != VK_SUCCESS)
                    logf("vk: pool %#llx+%#llx not imported (VkResult %d)", (unsigned long long)range.lo,
                         (unsigned long long)(range.hi - range.lo), (int)import_result);
                else
                    logf("vk: pool %#llx+%#llx not imported", (unsigned long long)range.lo,
                         (unsigned long long)(range.hi - range.lo));
            }
            return nullptr;
        }
        for (uint64_t k : overlapped) {   // (the pools it took in)
            auto o = imported.find(k);
            if (o != imported.end())   // (their mirrors' contents come with them; and how often the range was trimmed: mirror_trim.h)
                p.gpu_only |= o->second.gpu_only, p.gpu_written |= o->second.gpu_written, p.trims = std::max(p.trims, o->second.trims),
                    p.trim_epoch = std::max(p.trim_epoch, o->second.trim_epoch), retire_pool(o);
        }
        imp = imported_add(p);
        guest_pages_set(p.lo, p.hi, p.address);
        if (chunk) prefetch_chunks(p.lo, p.hi, chunk);
        if (overlapped.size() > 1) {
            static int logged_merge;
            if (logged_merge++ < 16)
                logf("vk: pool %#llx..%#llx took in %zu pools", (unsigned long long)p.lo, (unsigned long long)p.hi,
                     overlapped.size());
        }
        static int logged;
        if (logged++ < 8 || imported.size() % 256 == 0) logf("vk: %zu pools imported", imported.size());
    }
    if (imp->second.prefetched) {   // (first bound: its neighbours ahead in turn)
        imp->second.prefetched = false;
        st_prefetch_used++;
        prefetch_chunks(imp->second.lo, imp->second.hi, chunk);
        static int64_t logged_at;
        if (st_prefetch_used / 16 != logged_at) {
            logged_at = st_prefetch_used / 16;
            logf("vk: chunks imported ahead: %lld sent, %lld bound, %lld dropped; %lld waits", (long long)st_prefetch_sent,
                 (long long)st_prefetch_used, (long long)st_prefetch_dropped, (long long)st_bg_waits);
        }
    }
    imp->second.range_lo = range.lo, imp->second.range_hi = range.hi;
    return last_pool = &imp->second;
}

// ---- the VRAM mirror (after totk-pc-recomp's vk_memory.c) ----
// An imported pool keeps vertices, indices, constants and storage buffers in system memory, so a discrete GPU reads
// them over PCIe on every draw (TOTK measured ~110 ms of GPU time a frame on a 3090 Ti). A pool bound as a buffer
// gets a device-local copy, made at the start of the next submission, and from then on its bindings use the copy at
// the same offsets:
// - CPU -> mirror: at a submission's first use of a mirror, the pages the CPU wrote since its last sync (the page
//   write generations) are copied in, in the recording's upload command buffer (submitted right before it).
// - GPU -> guest: what the submission's shaders and copies may write into a mirror is copied back into the imported
//   pool at the submission's end, so the CPU (and everything that reads guest memory) sees it.
// RX_VK_MIRROR=0: no mirrors; RX_VK_MIRROR_MB: their budget (default by the card: mirror_budget.h auto_bytes).
bool mirror_on() {
    static const int on = [] {
        const char* e = getenv("RX_VK_MIRROR");
        const bool discrete = dev.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
        // (k10) off by default on GCN (no stage pinned to 32 lanes, 64-lane waves: RX 400/500, Vega): an RX 580 ran Kokiri Forest
        // at 20 fps with them and 24.5 without, and an RX 590 (#1001) played with them off
        const bool gcn = dev.sg32_stages == 0 && dev.subgroup_size > 32;
        const int v = e ? atoi(e) != 0 : discrete && !gcn;
        logf("vk: VRAM mirror of buffer pools %s%s", v ? "on" : "off", !e && discrete && gcn ? " (GCN)" : "");
        return v;
    }();
    return on != 0;
}

/// (longshot, smoothness) A read binding in a chunk not imported yet: its import goes to the background thread and the binding is
/// served from a copy in the recording's stream, rather than the replay waiting for the import. Imports on the replay thread were
/// the main hitch left in play (54-61 a run of the verification walks, 5-380 ms each, 2026-11-09). True: an import of the range is
/// under way (sent now or before) and nothing covers it yet; false: the synchronous path as before (covered, outside the game's
/// pools, or next to an import that would have to grow). RX_VK_ASYNC_IMPORT=1 (opt-in: background imports slowed AMD before) (pools_mu held)
int64_t st_async_sent, st_async_copies;
bool import_in_background(uint64_t guest, uint64_t size) {
    if (guest_pools.empty() || !size || !dev.external_memory_host) return false;
    bg_drain();
    if (GuestPool::holding(guest_pools, guest, size) < 0) return false;
    const uint64_t chunk = import_chunk();
    if (!chunk || guest + size > UINT64_MAX - chunk) return false;
    for (auto c = imported.upper_bound(guest); c != imported.begin();) {   // (covered: by the last one at or below it, or further down)
        --c;
        if (c->second.hi >= guest + size) return false;
        if (import_reach::beyond(live_reach, c->second.lo, guest + size)) break;
    }
    const uint64_t lo = guest / chunk * chunk, hi = (guest + size + chunk - 1) / chunk * chunk;
    for (auto o = imported.lower_bound(hi); o != imported.begin();) {   // (an import there: the synchronous path grows it)
        --o;
        if (o->second.hi <= lo) {
            if (import_reach::beyond(live_reach, o->second.lo, lo)) break;
            continue;
        }
        return false;
    }
    std::lock_guard lk(bg_mu);
    for (const auto& [x, end] : bg_inflight)
        if (x >= lo && x < hi) return true;   // (under way)
    if (bg_inflight.size() >= 16) return false;
    bg_start();
    bg_inflight.emplace(lo, hi);
    bg_queue.push_back({lo, hi});
    bg_cv.notify_one();
    if (st_async_sent++ % 32 == 0)
        logf("vk: imports in the background: %lld sent, %lld bindings served from a copy meanwhile", (long long)st_async_sent,
             (long long)st_async_copies);
    return true;
}
} // namespace
bool pools_mirrored() { return mirror_on(); }
uint64_t device_vram_bytes() {
    uint64_t vram = 0;
    for (uint32_t h = 0; h < dev.memory.memoryHeapCount; h++)
        if (dev.memory.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) vram = std::max(vram, (uint64_t)dev.memory.memoryHeaps[h].size);
    return vram;
}
namespace {
uint64_t mirror_budget() {
    // (a quarter of the card, at most 2 GB under 15 GB, else 3 GB; at most 256 MB on cards of 4.5 GB or less: mirror_budget.h.
    // No menu row or Quality preset sets it; RX_VK_MIRROR_MB=<MB> for a test)
    static const uint64_t b = [] {
        if (const char* e = getenv("RX_VK_MIRROR_MB")) return (uint64_t)atoi(e) << 20;
        return mirror_rule::auto_bytes(device_vram_bytes());
    }();
    return b;
}
uint64_t mirror_bytes = 0, mirror_epoch = 0;
bool mirror_upload = false;   // (a submission is being recorded: its upload command buffer takes the syncs)
std::vector<Pool*> mirror_wanted, mirror_synced;
struct WriteBack {
    Pool* pool;
    uint64_t lo, hi;   // offsets in the pool
};
std::vector<WriteBack> writebacks;

// ---- (longshot) sparse mirrors (RX_VK_MIRROR_SPARSE, on by default, sparse_mirror.h): memory only in the blocks a game
// pool is in. The mirrors held 243-533 MB of blocks outside every game pool, of 1.1-1.6 GB (DLAA 2560 x 1440, 4 MB import
// chunks; the most after an area change): chunk padding, and pools the game let go. Such a block's pages point at guest
// memory in the page table, so the shaders' pointers reach the game's memory itself there, as in a pool with no mirror; a
// binding that reaches one is served from guest memory too, and the block gets memory at the next submission
// (sparse_grow), filled as mirror_make fills a mirror; unless every such block it reaches is outside every game pool (a
// binding with a guessed size that runs past a pool's end): the mirror serves that one as it is. A block every game pool
// has left is given back (sparse_release) once the GPU is past the work that may have reached it. Needs sparse residency
// for buffers with strict non-resident access (reads 0, writes dropped), which nothing of the game's reaches. On by
// default (the maintainer's call; measured on an RTX 4070 SUPER with 6 and 8 GB allowances and an RTX 3060 Ti 8 GB);
// RX_VK_MIRROR_SPARSE=0 (or off, false, no: longshot_env.h's rule): whole mirrors, as before. Off on its own, and logged,
// where the device lacks strict sparse residency for buffers ----
bool mirror_sparse_on() {
    static const bool on = [] {
        const char* v = getenv("RX_VK_MIRROR_SPARSE");
        const bool asked = !v || !env_value_off(v);
        const bool can = dev.sparse_buffers && dev.features.sparseResidencyBuffer &&
                         dev.props.sparseProperties.residencyNonResidentStrict;
        if (asked)
            logf("vk: sparse VRAM mirrors (RX_VK_MIRROR_SPARSE): %s",
                 can ? "on" : "not on this device (no strict sparse residency for buffers): whole mirrors");
        return asked && can;
    }();
    return on;
}
uint64_t mirror_size(const Pool& p) {
    return p.sparse ? p.resident_bytes : p.hi - p.lo;
}
uint64_t sparse_block(const Pool& p) {
    return p.sparse_block_bytes;
}
VkMemoryRequirements sparse_req_of(const Pool& p) {
    VkMemoryRequirements r{};
    r.size = p.sparse_size, r.alignment = p.sparse_block_bytes, r.memoryTypeBits = p.sparse_types;
    return r;
}
bool block_has(const Pool& p, size_t i) {
    return __atomic_load_n(&p.has[i], __ATOMIC_ACQUIRE) != 0;   // (std::atomic_ref: not in the PS5 SDK's C++ library)
}
void block_has_set(Pool& p, size_t i, bool v) {
    __atomic_store_n(&p.has[i], (uint8_t)(v ? 1 : 0), __ATOMIC_RELEASE);
}
/// Whether every block [off, off + size) reaches has memory (always, for a mirror that is not sparse)
bool sparse_has(const Pool& p, uint64_t off, uint64_t size) {
    if (!p.sparse) return true;
    size_t a = 0, e = 0;
    sparse_mirror::block_span(off, size, sparse_block(p), p.has.size(), &a, &e);
    for (size_t i = a; i < e; i++)
        if (!block_has(p, i)) return false;
    return true;
}
std::vector<Pool*> sparse_wanted;   // (pools a binding found a block with no memory in: given it at the next submission)
std::unordered_set<VkBuffer> sparse_live;   // (the sparse mirrors not destroyed: a released block's unbinding skips the others)
struct DeadBlock { VkBuffer buffer; Pool* pool; size_t index; VmaAllocation alloc; uint64_t value; uint32_t gen = 0; };   // (pool null: its mirror freed)
std::deque<DeadBlock> dead_blocks;
struct DeadSparse { VkBuffer buffer; uint64_t value; std::vector<VmaAllocation> blocks; uint64_t binds = 0; };   // (a freed sparse mirror; binds: the binds' value then)
std::deque<DeadSparse> dead_sparse;
int64_t st_sparse_mixed = 0, st_sparse_past = 0, st_sparse_in_place = 0, st_sparse_grown = 0, st_sparse_released = 0, st_sparse_binds = 0, st_sparse_refused = 0;
double st_sparse_bind_ms = 0;
// (the binds' own timeline: a bind signals the next value, every submission of recordings waits for the latest one on the GPU
// (memory_sparse_wait), and memory an unbind let go is freed once the GPU's count has passed it. Each bind waited for on the
// CPU waited for the whole queue, ~3 ms; ~170-390 of them in a run made the load's longest frame 1.0-1.2 s against 0.6-0.9)
VkSemaphore sparse_tl = VK_NULL_HANDLE;
std::atomic<uint64_t> sparse_tl_value{0};   // (the latest value a bind signals; written under dev.present_mu)
std::deque<std::pair<uint64_t, std::vector<VmaAllocation>>> sparse_frees;   // (unbound memory, freed once the count passes)
uint64_t sparse_tl_done() {
    uint64_t v = 0;
    if (sparse_tl) vkGetSemaphoreCounterValue(dev.device, sparse_tl, &v);
    return v;
}
/// Several sparse buffers' binds (memory or none) in one call, on the queue (pools_mu held, as an import's). *signaled: the
/// value the binds' timeline reaches when they are done. Not waited for, but with RX_VK_SPARSE_WAIT=1 (as before)
bool sparse_bind_infos(std::vector<VkSparseBufferMemoryBindInfo>& infos, uint64_t* signaled = nullptr) {
    if (infos.empty()) return true;
    const auto t0 = std::chrono::steady_clock::now();
    static const bool cpu_wait = env_on("RX_VK_SPARSE_WAIT");
    VkResult res;
    uint64_t next = 0;
    {   // (as the sparse textures' and the dma-buf pools' binds, on the queue under its lock. The blocks bound are reached by no
        // work submitted before: a block with no memory was left to guest memory in the page table and in bindings, one given
        // back and wanted again takes back the memory it still has, one unbound is past its GPU work; and every submission of
        // recordings after this waits for it)
        std::lock_guard qk(dev.present_mu);
        if (!sparse_tl) {   // (made under dev.present_mu, which memory_sparse_wait reads it under on the replay's submit paths)
            VkSemaphoreTypeCreateInfo ti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
            ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
            VkSemaphoreCreateInfo ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            ci.pNext = &ti;
            VkSemaphore made = VK_NULL_HANDLE;
            if (vkCreateSemaphore(dev.device, &ci, nullptr, &made) != VK_SUCCESS) return false;
            sparse_tl = made;
        }
        queue_flush_locked();
        next = sparse_tl_value.load(std::memory_order_relaxed) + 1;
        VkTimelineSemaphoreSubmitInfo tsi{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        tsi.signalSemaphoreValueCount = 1;
        tsi.pSignalSemaphoreValues = &next;
        VkBindSparseInfo si{VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
        si.pNext = &tsi;
        si.bufferBindCount = (uint32_t)infos.size();
        si.pBufferBinds = infos.data();
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &sparse_tl;
        res = vkQueueBindSparse(dev.queue, 1, &si, VK_NULL_HANDLE);
        if (res == VK_SUCCESS) sparse_tl_value.store(next, std::memory_order_relaxed);
    }
    if (res == VK_SUCCESS && cpu_wait) {
        VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        wi.semaphoreCount = 1;
        wi.pSemaphores = &sparse_tl;
        wi.pValues = &next;
        vkWaitSemaphores(dev.device, &wi, UINT64_MAX);
    }
    if (signaled) *signaled = res == VK_SUCCESS ? next : 0;
    st_sparse_binds++;
    st_sparse_bind_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (res != VK_SUCCESS) {
        static int logged;
        if (logged++ < 8) logf("vk: sparse mirrors: %zu buffers' blocks not bound (VkResult %d)", infos.size(), (int)res);
    }
    return res == VK_SUCCESS;
}
} // namespace
/// (longshot, RX_VK_MIRROR_SPARSE) The wait a submission of recordings takes for the sparse mirrors' binds before it, on the
/// GPU; false: none yet (dev.present_mu held, as the binds are made)
bool memory_sparse_wait(VkSemaphoreSubmitInfo* w) {
    const uint64_t v = sparse_tl_value.load(std::memory_order_relaxed);
    if (!sparse_tl || !v) return false;
    *w = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    w->semaphore = sparse_tl, w->value = v, w->stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    return true;
}
namespace {
bool sparse_bind(VkBuffer buffer, std::vector<VkSparseMemoryBind>& binds) {
    if (binds.empty()) return true;
    std::vector<VkSparseBufferMemoryBindInfo> infos{{buffer, (uint32_t)binds.size(), binds.data()}};
    return sparse_bind_infos(infos);
}
/// A new sparse mirror's memory, in the blocks live marks; false when VMA has none for one or the binding failed (nothing
/// kept then: the buffer is the caller's)
bool sparse_fill(Pool& p, VkBuffer buffer, const VkMemoryRequirements& req, const std::vector<uint8_t>& live) {
    const uint64_t b = req.alignment;
    const size_t nb = (size_t)((req.size + b - 1) / b);
    std::vector<VmaAllocation> blocks(nb, nullptr);
    std::vector<VkSparseMemoryBind> binds;
    bool ok = true;
    for (size_t i = 0; i < nb && i < live.size(); i++) {
        if (!live[i]) continue;
        VkDeviceMemory m = VK_NULL_HANDLE;
        uint64_t off = 0;
        if (!alloc_sparse_block(req, blocks[i], m, off)) {
            ok = false;
            break;
        }
        const uint64_t at = (uint64_t)i * b;
        binds.push_back({at, std::min(b, req.size - at), m, off, 0});
    }
    if (ok) ok = sparse_bind(buffer, binds);
    if (!ok) {
        for (VmaAllocation a : blocks) free_sparse_block(a);
        return false;
    }
    p.sparse = true;
    p.sparse_block_bytes = req.alignment, p.sparse_size = req.size, p.sparse_types = req.memoryTypeBits;
    p.has.assign(nb, 0);
    p.wanted.assign(nb, 0);
    p.block_dead_since.assign(nb, 0);
    p.released.assign(nb, nullptr);
    p.release_gen.assign(nb, 0);
    p.last_bound.assign(nb, 0);
    p.any_wanted = false;
    p.resident_bytes = 0;
    for (size_t i = 0; i < nb; i++)
        if (blocks[i]) p.has[i] = 1, p.resident_bytes += b;
    p.blocks = std::move(blocks);
    p.mirror = buffer;
    p.mirror_alloc = nullptr;
    sparse_live.insert(buffer);
    return true;
}
/// The page table over a sparse mirror's blocks [first, end): its own pages where a block has memory, guest memory's where
/// it has none (deferred into the recording's uploads, as every change of the table)
void sparse_table(const Pool& p, VkDeviceAddress mirror_address, size_t first, size_t end) {
    const uint64_t b = sparse_block(p);
    for (size_t i = first; i < end;) {
        const bool has = block_has(p, i);
        size_t j = i + 1;
        while (j < end && block_has(p, j) == has) j++;
        const uint64_t lo = p.lo + (uint64_t)i * b, hi = std::min(p.hi, p.lo + (uint64_t)j * b);
        if (hi > lo) guest_pages_set(lo, hi, has ? mirror_address + (lo - p.lo) : p.address + (lo - p.lo));
        i = j;
    }
}
VkDeviceAddress buffer_address(VkBuffer buffer) {
    VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    da.buffer = buffer;
    return vkGetBufferDeviceAddress(dev.device, &da);
}
/// A binding reached blocks [off, off + size): they are in use, whatever game pool is there (a binding with a guessed size
/// runs past a pool's end), and are not given back while bindings keep reaching them (sparse_release). Without the lock too
void sparse_touch(Pool& p, uint64_t off, uint64_t size) {
    if (!p.sparse) return;
    size_t a = 0, e = 0;
    sparse_mirror::block_span(off, size, sparse_block(p), p.last_bound.size(), &a, &e);
    for (size_t i = a; i < e; i++) __atomic_store_n(&p.last_bound[i], (uint64_t)mirror_epoch, __ATOMIC_RELAXED);
}
uint64_t last_bound_of(const Pool& p, size_t i) {
    return __atomic_load_n(&p.last_bound[i], __ATOMIC_RELAXED);
}
/// Whether no block [off, off + size) reaches has memory (one that does too is counted)
bool sparse_none(const Pool& p, uint64_t off, uint64_t size) {
    size_t a = 0, e = 0;
    sparse_mirror::block_span(off, size, sparse_block(p), p.has.size(), &a, &e);
    for (size_t i = a; i < e; i++)
        if (block_has(p, i)) {
            st_sparse_mixed++;
            return false;
        }
    return true;
}
/// Whether every block [off, off + size) reaches that has no memory lies outside every game pool (pools_mu held): the usual
/// mixed binding, one with a guessed size that runs past a pool's end. The mirror serves it as it is then: those blocks read 0
/// and drop writes (residencyNonResidentStrict), and nothing of the game's is there. Within a pool, a block with none holds
/// the game's bytes in guest memory only, and the binding is served from there (sparse_want)
bool sparse_gaps_outside_pools(const Pool& p, uint64_t off, uint64_t size) {
    const uint64_t b = sparse_block(p);
    size_t a = 0, e = 0;
    sparse_mirror::block_span(off, size, b, p.has.size(), &a, &e);
    if (e <= a) return true;
    // (the blocks [a, e) within the pool, block-aligned from p.lo as the mirror's: live[i - a] is block i's)
    const uint64_t lo = p.lo + (uint64_t)a * b, hi = std::min(p.hi, p.lo + (uint64_t)e * b);
    if (hi <= lo) return true;
    thread_local std::vector<uint8_t> live;   // (kept: this runs at each such binding, and at write-backs that reach one)
    sparse_mirror::live_blocks(lo, hi, b, guest_pools.begin(), guest_pools.end(), live);
    for (size_t i = a; i < e; i++)
        if (!block_has(p, i) && i - a < live.size() && live[i - a]) return false;
    return true;
}
/// A binding reached blocks with no memory: they get it at the next submission (pools_mu held)
void sparse_want(Pool& p, uint64_t off, uint64_t size) {
    size_t a = 0, e = 0;
    sparse_mirror::block_span(off, size, sparse_block(p), p.wanted.size(), &a, &e);
    for (size_t i = a; i < e; i++)
        if (!p.blocks[i]) p.wanted[i] = 1;
    if (!p.any_wanted) p.any_wanted = true, sparse_wanted.push_back(&p);
}
void cap_pages_over(Pool& p, uint64_t lo, uint64_t hi, std::map<VkBuffer, std::vector<VkBufferCopy>>& over);   // (below, mirror_make's)
void sparse_grow_all(const std::vector<Pool*>& pools);   // (below)
void sparse_want_live();
void sparse_release();
void sparse_reap();
// (longshot, 11-07) The counter reports the replay writes into guest memory on the CPU (vk_replay.cpp NOP_REPORT_COUNTER), by
// guest address: a mirrored pool's write-back copied the GPU's mirror over them at the end of the submission, the mirror's
// stale words over the replay's newer ones, and the next render condition read those: a lighting pass left out, the whole lit
// scene black for a frame (the one-frame dark flashes, every 15-30 frames; 17 in 40 s of Kokiri, 0 with mirrors off). They are
// left out of the write-back now. RX_VK_WB_REPORTS=1: written back with the rest, as before
std::mutex cpu_words_mu;
// (two sorted sets with no word in both, and the words noted since the last merge: those go into the recent set, which
// goes into the big one only once it is an eighth of its size. A std::set took a node a word and freed 65536 of them at
// once when it filled, ~4% of the replay thread in a Kokiri profile; one sorted vector with every write-back's new words
// merged in moved the whole of it each time, ~2.4% on a 3900X there (11-08): report words come at new addresses all the time)
std::vector<uint64_t> cpu_words, cpu_words_recent, cpu_words_new;
void sorted_merge(std::vector<uint64_t>& into, const uint64_t* b, const uint64_t* e) {
    const size_t mid = into.size();
    into.insert(into.end(), b, e);
    std::inplace_merge(into.begin(), into.begin() + (ptrdiff_t)mid, into.end());
}
void cpu_words_merge() {   // (holding cpu_words_mu)
    if (cpu_words_new.empty()) return;
    std::sort(cpu_words_new.begin(), cpu_words_new.end());
    cpu_words_new.erase(std::unique(cpu_words_new.begin(), cpu_words_new.end()), cpu_words_new.end());
    // (only the words not kept already: the same report words come every frame)
    size_t fresh = 0;
    for (const uint64_t w : cpu_words_new)
        if (!std::binary_search(cpu_words.begin(), cpu_words.end(), w) &&
            !std::binary_search(cpu_words_recent.begin(), cpu_words_recent.end(), w))
            cpu_words_new[fresh++] = w;
    if (fresh) sorted_merge(cpu_words_recent, cpu_words_new.data(), cpu_words_new.data() + fresh);
    if (cpu_words_recent.size() > std::max<size_t>(4096, cpu_words.size() / 8)) {
        sorted_merge(cpu_words, cpu_words_recent.data(), cpu_words_recent.data() + cpu_words_recent.size());
        cpu_words_recent.clear();
    }
    cpu_words_new.clear();
}
} // namespace
void memory_cpu_owned(uint64_t guest, uint64_t size) {
    static const bool off = env_on("RX_VK_WB_REPORTS");
    // (no mirrors: no write-back will ever cut these words out, and they piled up to 65536 to be sorted, merged and dropped)
    if (off || !guest || !mirror_on()) return;
    std::lock_guard lk(cpu_words_mu);
    if (cpu_words.size() + cpu_words_recent.size() + cpu_words_new.size() > 65536) {   // (as before: forgotten when it gets this big)
        cpu_words_merge();   // (which leaves cpu_words_new empty)
        if (cpu_words.size() + cpu_words_recent.size() > 65536) cpu_words.clear(), cpu_words_recent.clear();
    }
    for (uint64_t a = guest & ~7ull; a < guest + size; a += 8) cpu_words_new.push_back(a);
    // (the write itself, guest_cpu_write, has told the write-back diff's shadows)
}
namespace {
// (a write-back's runs with the replay's own words cut out of them: runs of p, offsets in the pool)
void cut_cpu_words(const Pool& p, std::vector<VkBufferCopy>& runs) {
    std::lock_guard lk(cpu_words_mu);
    cpu_words_merge();
    if (cpu_words.empty() && cpu_words_recent.empty()) return;
    std::vector<VkBufferCopy> out;
    for (const VkBufferCopy& r : runs) {
        uint64_t at = r.srcOffset;
        const uint64_t end = r.srcOffset + r.size;
        // A run can start inside an owned word: include that word when cutting the overlap.
        const uint64_t first = (p.lo + at) & ~7ull, last = p.lo + end;
        auto a = std::lower_bound(cpu_words.begin(), cpu_words.end(), first);
        auto b = std::lower_bound(cpu_words_recent.begin(), cpu_words_recent.end(), first);
        for (;;) {   // (both sets' words in the run, in order)
            const bool in_a = a != cpu_words.end() && *a < last, in_b = b != cpu_words_recent.end() && *b < last;
            if (!in_a && !in_b) break;
            const uint64_t w = (in_a && (!in_b || *a < *b) ? *a++ : *b++) - p.lo;
            if (w > at) out.push_back({at, at, w - at});
            at = std::max(at, w + 8);
        }
        if (end > at) out.push_back({at, at, end - at});
    }
    runs.swap(out);
}

// ---- a pool remade larger (a 16 MB chunk the game's next pool runs past): the old one leaves the table but stays
// alive, as this submission's bindings, its mirror syncs and its write-backs still use it. Erasing it left those
// lists pointing into a freed map node: the write-back copied with garbage handles and the device was lost (the
// daytime title scene, whose pools cross chunk ends). Retired pools are kept (a few, never reused). ----
// (Extracted from the table, not erased: the node, and the Pool in it, stay where they were, so the mirror's lists and
// a parallel replay thread's pool cache still point at a live one.)
std::deque<std::map<uint64_t, Pool>::node_type> retired_pools;
// (ProjectReLink d2c3497, adapted) The retired pools nothing needs any more move to retired_done, alive at the same address
// (pointers to them may be kept elsewhere): each area change retires ~30 pools, and each stayed in retired_pools for the whole
// session, walked at every submission, for every range the game frees (memory_guest_imported, under pools_mu), and by the
// mirrors' give-back, trims_settle and the inherit copies: the longer the game ran, the longer each walk. ReLink: 6000 such
// pools cost 3.4 s of the render thread in ~3 minutes of play; set aside, 8 ms. Idle here: no import, no buffer, no mirror
// and none wanted, no shadow, no inherit wait, not a trim waiting to settle, not sparse (its block vectors are read without
// the lock), and the GPU past it. Its vectors are kept (nothing is let go; only the walks are saved). Checked again on the
// newest 256 every 600 submissions: one in use again goes back. RX_VK_RETIRED_COMPACT=0: as before
std::deque<std::map<uint64_t, Pool>::node_type> retired_done;
size_t retired_gone = 0;   // (retired_imports_give_back: the oldest retired_pools entries, their imports gone, passed once)
bool retired_idle(const Pool& p) {
    return !p.memory && p.pieces.empty() && !p.buffer && p.mstate == Pool::MIRROR_NONE && !p.mirror && !p.shadow &&
           !p.inherit_pending && !p.trimmed && !p.sparse && p.retired_value <= mem_completed && p.last_value <= mem_completed;
}
void retired_compact() {   // (pools_mu held)
    static const bool on = !getenv("RX_VK_RETIRED_COMPACT") || atoi(getenv("RX_VK_RETIRED_COMPACT")) != 0;
    if (!on) return;
    {
        static uint64_t checked_at;
        if (mirror_epoch - checked_at >= 600 && !retired_done.empty()) {
            checked_at = mirror_epoch;
            const size_t from = retired_done.size() > 256 ? retired_done.size() - 256 : 0;
            for (size_t i = from; i < retired_done.size();) {
                if (retired_idle(retired_done[i].mapped())) { i++; continue; }
                static int told;
                if (told++ < 4) logf("vk: a retired pool %#llx in use again: walked again", (unsigned long long)retired_done[i].mapped().lo);
                retired_pools.push_back(std::move(retired_done[i]));
                retired_done.erase(retired_done.begin() + (ptrdiff_t)i);
            }
        }
    }
    // (every 64th submission part at most: the scan itself walks the list)
    static uint64_t parts;
    if (parts++ % 64) return;
    bool any = false;
    for (const auto& nh : retired_pools)
        if (retired_idle(nh.mapped())) { any = true; break; }
    if (!any) return;
    std::deque<std::map<uint64_t, Pool>::node_type> keep;
    for (auto& nh : retired_pools) {
        if (!retired_idle(nh.mapped())) { keep.push_back(std::move(nh)); continue; }
        retired_done.push_back(std::move(nh));
    }
    retired_pools.swap(keep);
    retired_gone = 0;   // (indices into retired_pools changed)
}

void retire_pool(std::map<uint64_t, Pool>::iterator it) {
    Pool* old = &it->second;
    shadow_free(*old);   // (its write-backs in this submission, if any, copied whole)
    guest_pages_set(old->lo, old->hi, 0);
    old->retired_value = std::max(old->last_value, mem_rec_value);
    old->retired_ms = import_now_ms();   // (the wait before its import is given back counts from here)
    std::erase(mirror_wanted, old);   // (the new pool gets the mirror)
    if (old->any_wanted) std::erase(sparse_wanted, old), old->any_wanted = false;   // (and the blocks a binding wanted)
    if (old->mstate == Pool::MIRROR_WANTED) old->mstate = Pool::MIRROR_NONE;
    // (EvilOOT, 11-07) what the GPU wrote into its mirror and nowhere else (the culling's bare table entries past their first
    // 64 bytes, stores through the page table) was lost here: the new pool's mirror is filled from guest memory. Kokiri's
    // foliage records, written by the GPU while the scene loaded and its pools were remade larger, came out zero: every
    // count 0, the trees' leaf clusters never drawn. RX_VK_NO_INHERIT=1: as before
    static const bool no_inherit = env_on("RX_VK_NO_INHERIT");
    if (old->mstate == Pool::MIRROR_ON && !no_inherit) old->inherit_pending = true, old->retired_epoch = mirror_epoch;
    pools_gen++;
    retired_pools.push_back(imported_take(it));
    last_pool = nullptr;
    std::fill(std::begin(pool_cache), std::end(pool_cache), nullptr);
    static int logged;
    if (logged++ < 8 || retired_pools.size() % 64 == 0)
        logf("vk: pool %#llx remade larger (%zu retired)", (unsigned long long)old->lo, retired_pools.size());
}
int64_t st_sync_bytes, st_sync_copies, st_wb_bytes, st_mirrors;
int64_t st_mirrors_freed = 0;   // (with st_mirrors: equal while no pool has a mirror)
int64_t st_sync_live_pages, st_sync_cap_pages, st_sync_old_pages;   // (mirror syncs' dirty pages: live / this submit's capture / an earlier one's)
std::unordered_map<uint64_t, int64_t> live_by_pool;
std::unordered_map<uint64_t, std::pair<int64_t, int>> direct_by_pool;   // (bindings the GPU reads in guest memory: count, state)
std::unordered_map<uint64_t, uint64_t> direct_bytes_by_pool;           // (and the bytes of those bindings: what the GPU may read over PCIe, a binding's whole range)
int64_t live_seen = 0;   // (pool -> pages its syncs read live, since the last report)

void transfer_barrier(VkCommandBuffer cmd) {
    full_barrier(cmd, "barrier (write-back or sync)");   // (the same barrier; one right after another is left out)
}

// Captured pages in a run are copied from one buffer to one mirror. Combining only contiguous source and
// destination bytes leaves gaps, overlaps and the order of the remaining regions unchanged.
void append_capture_copy(std::vector<VkBufferCopy>& runs, const VkBufferCopy& next) {
    if (!runs.empty()) {
        VkBufferCopy& last = runs.back();
        if (last.size && next.size && last.size <= UINT64_MAX - last.srcOffset &&
            last.size <= UINT64_MAX - last.dstOffset && next.size <= UINT64_MAX - last.size &&
            next.size <= UINT64_MAX - next.srcOffset && next.size <= UINT64_MAX - next.dstOffset &&
            last.srcOffset + last.size == next.srcOffset && last.dstOffset + last.size == next.dstOffset) {
            last.size += next.size;
            return;
        }
    }
    runs.push_back(next);
}

/// The pages of the pool the CPU wrote since its mirror's sync, copied in (the upload command buffer)
void mirror_sync(Pool& p) {
    late_fix_emit();   // (the late pages' fix, before this copies out of a capture's buffer)
    p.synced_epoch = mirror_epoch;
    p.sync_seg = texture_segment();
    mirror_synced.push_back(&p);
    std::vector<VkBufferCopy> runs;   // (from guest memory)
    std::map<VkBuffer, std::vector<VkBufferCopy>> cap_runs;   // (from the captures' copies)
    uint64_t run_lo = 0, run_hi = 0;
    const uint64_t end_page = (p.hi + 4095) >> kPageShift;
    const bool note_writes = memory_wb_followed(p.lo, p.hi);   // (wb_learn.h: once a pool, not a page)
    for (uint64_t page = p.lo >> kPageShift; page < end_page;) {
        if (region_gen[page / kRegionPages] <= p.synced_gen) {   // (a clean 2 MB region, or its rest when the pool starts in it)
            page = std::min(end_page, (page / kRegionPages + 1) * kRegionPages);
            continue;
        }
        const uint32_t pg = page_gen(page);
        const bool dirty = pg > p.synced_gen;
        if (dirty && gpu_page(page)) {   // (diagnostic: see memory_stamp_gpu)
            st_sync_gpu_pages++;
            const CapEntry e0 = cap_entry(page);
            const bool live = !(e0.gen && e0.gen == pg && cap_bufs.count(e0.gen));
            st_sync_gpu_live += live;
            static int logged;
            if (logged++ < 40)
                logf("vk: a mirror sync copies the CPU's version of page %#llx over the GPU's (pool %#llx, %s, page gen %u, "
                     "pool synced at %u, gen now %u)", (unsigned long long)(page << kPageShift), (unsigned long long)p.lo,
                     live ? "live" : "from a capture", pg, (unsigned)p.synced_gen, gen_now);
        }
        // (longshot) the CPU wrote this page: in a large binding whose write-back may be left out, the copy below would bring
        // guest memory's stale rest of the page over the GPU's: that binding is written back from now on (wb_learn.h)
        if (dirty && note_writes) memory_note_cpu_access(page << kPageShift, 1ull << kPageShift, true);
        if (dirty && protect_bare_on() && prot_page_since(page, p.synced_gen)) {   // (the GPU's records kept: see prot_pages)
            st_prot_kept++;
            page++;
            continue;
        }
        if (dirty && !sync_live()) {   // (as a capture took it, if the page was not written since)
            const CapEntry e = cap_entry(page);
            if (e.gen && e.gen == pg) {
                auto b = cap_bufs.find(e.gen);
                if (b != cap_bufs.end()) {
                    const uint64_t ga = std::max(page << kPageShift, p.lo), gb = std::min((page + 1) << kPageShift, p.hi);
                    append_capture_copy(cap_runs[b->second.buffer],
                        {(uint64_t)e.slot * 4096 + (ga - (page << kPageShift)), ga - p.lo, gb - ga});
                    b->second.last_use = std::max(b->second.last_use, cur_cap_value);
                    (e.gen == cur_cap_gen ? st_sync_cap_pages : st_sync_old_pages)++;
                    page++;
                    continue;
                }
            }
        }
        if (dirty) {
            st_sync_live_pages++;   // (dirty, not in this submit's capture: guest memory as it is now)
            live_by_pool[p.lo]++;
            {   // (RX_VK_LOG_LIVE=1: why, 300 lines: the page's generation, its entry's, the newest capture's)
                static const bool log_live = env_on("RX_VK_LOG_LIVE");
                static int logged;
                if (log_live && logged < 300 && (++live_seen % 97) == 0) {
                    logged++;
                    const CapEntry e = cap_entry(page);
                    logf("vk: live page %#llx: gen %u, entry gen %u (buffer %s), current capture %u, pool synced at %u, gen now %u",
                         (unsigned long long)(page << kPageShift), pg, e.gen,
                         e.gen ? (cap_bufs.count(e.gen) ? "kept" : "gone") : "-", cur_cap_gen, (unsigned)p.synced_gen, gen_now);
                }
            }
            const uint64_t a = std::max(page << kPageShift, p.lo) - p.lo, b = std::min((page + 1) << kPageShift, p.hi) - p.lo;
            if (run_hi == a && run_hi) run_hi = b;
            else {
                if (run_hi) runs.push_back({run_lo, run_lo, run_hi - run_lo});
                run_lo = a, run_hi = b;
            }
        }
        page++;
    }
    if (run_hi) runs.push_back({run_lo, run_lo, run_hi - run_lo});
    for (const auto& [buf, rs] : cap_runs) {
        GprofSpan gp(upload_command_buffer(), "msync copies (CPU pages from a capture -> mirror)");
        gp.items = (int)rs.size();
        vkCmdCopyBuffer(upload_command_buffer(), buf, p.mirror, (uint32_t)rs.size(), rs.data());
        shadow_sync_copy(upload_command_buffer(), buf, p, rs);   // (the shadow as the mirror: see shadow_follows_sync_on)
        for (const VkBufferCopy& r : rs) st_sync_bytes += (int64_t)r.size, gp.bytes += r.size;
        st_sync_copies += (int64_t)rs.size();
    }
    if (runs.empty()) return;
    checkpoint_mark(upload_command_buffer(), p.lo, 'm');
    GprofSpan gp(upload_command_buffer(), "msync copies (CPU pages live from guest memory -> mirror)");
    gp.items = (int)runs.size();
    note_in_place_read();   // (these pages as guest memory has them when the GPU gets here)
    vkCmdCopyBuffer(upload_command_buffer(), p.buffer, p.mirror, (uint32_t)runs.size(), runs.data());
    shadow_sync_copy(upload_command_buffer(), p.buffer, p, runs);
    for (const VkBufferCopy& r : runs) st_sync_bytes += (int64_t)r.size, gp.bytes += r.size;
    st_sync_copies += (int64_t)runs.size();
}

} // namespace

// ---- (longshot) Large written bindings the CPU does not read: no write-back (RX_VK_WB_MAX_KB, wb_learn.h) ----
// The table is fed from the bindings (wb_leave_out, the replay's threads, pools_mu held), the CPU's reads (memory_note_cpu_read,
// invalidate on the game's threads) and the CPU's writes that a mirror sync copies (mirror_sync); its own mutex, taken last.
// RX_VK_WB_MAX_KB=<KB>: the size from which a binding may be left out (unset or 0: every written binding written back, the
// default); RX_VK_WB_PROBATION=<submissions>: how many submissions write it whole before it is (8)
std::mutex wb_learn_mu;
wb_learn::Table wb_table;
int64_t st_wb_left, st_wb_left_bytes, st_wb_stale;
uint64_t wb_cap() {
    static const uint64_t v = [] {
        const uint64_t b = wb_learn::max_bytes(getenv("RX_VK_WB_MAX_KB"));
        wb_table.probation = (uint32_t)std::max(1, env_int("RX_VK_WB_PROBATION", (int)wb_table.probation));
        if (b) logf("vk: written bindings over %llu KB are written back only where the CPU reads or writes them, after %u submissions "
                    "whole (RX_VK_WB_MAX_KB)", (unsigned long long)(b >> 10), wb_table.probation);
        return b;
    }();
    return v;
}
// (a written binding [lo, hi): false, write it all back; true, only the guest ranges in keep, the parts the CPU has touched)
bool wb_leave_out(uint64_t lo, uint64_t hi, std::vector<std::pair<uint64_t, uint64_t>>& keep) {
    if (!wb_cap()) return false;
    std::lock_guard lk(wb_learn_mu);
    if (!wb_table.plan(lo, hi, wb_cap(), mirror_epoch, keep)) return false;   // (mirror_epoch: the submission)
    uint64_t kept = 0;
    for (const auto& k : keep) kept += k.second - k.first;
    st_wb_left++, st_wb_left_bytes += (int64_t)(hi - lo - kept);
    return true;
}
void memory_note_cpu_access(uint64_t guest, uint64_t size, bool write) {
    if (!size || !wb_cap()) return;
    bool stale;
    {
        std::lock_guard lk(wb_learn_mu);
        // (only in a large binding followed: the CPU's other reads and writes, all over memory, would only fill the table)
        if (!wb_table.followed(guest, guest + size)) return;
        stale = wb_table.read(guest, guest + size);
        if (stale) st_wb_stale++;
    }
    static std::atomic<int> told{0};
    if (stale && told++ < 20)
        logf("vk: the CPU %s %#llx +%#llx, in a binding whose write-back was left out: written back from now on (RX_VK_WB_MAX_KB=0: "
             "every one)", write ? "wrote" : "read", (unsigned long long)guest, (unsigned long long)size);
}
void memory_note_cpu_read(uint64_t guest, uint64_t size) { memory_note_cpu_access(guest, size, false); }
bool memory_wb_followed(uint64_t lo, uint64_t hi) {
    if (!wb_cap()) return false;
    std::lock_guard lk(wb_learn_mu);
    return wb_table.followed(lo, hi);
}
static void wb_learn_report() {   // (memory_end_submission, every 600 submits)
    if (!wb_cap()) return;
    std::lock_guard lk(wb_learn_mu);
    logf("vk: write-backs left out (600 submits): %lld, %.1f MB; %zu bindings followed, %zu ranges the CPU read, %llu resets; CPU reads "
         "or writes of one left out: %lld so far", (long long)st_wb_left, st_wb_left_bytes / 1048576.0, wb_table.seen(), wb_table.reads(),
         (unsigned long long)wb_table.resets(), (long long)st_wb_stale);
    st_wb_left = st_wb_left_bytes = 0;
}
// (longshot, diagnostics) RX_VK_LOG_WB_SKIPS=1: the written bindings left out, by guest range, every 600 submits
struct WbSkip { uint64_t hi, n, bytes; };
std::mutex wb_skips_mu;
std::map<uint64_t, WbSkip> wb_skips;   // (by guest start)
static bool wb_skips_log() {
    static const bool v = env_on("RX_VK_LOG_WB_SKIPS");
    return v;
}
static void wb_skip_note(uint64_t lo, uint64_t hi) {
    std::lock_guard lk(wb_skips_mu);
    WbSkip& s = wb_skips[lo];
    s.hi = std::max(s.hi, hi), s.n++, s.bytes += hi - lo;
}
static void wb_skips_report() {
    std::vector<std::pair<uint64_t, uint64_t>> top;   // (bytes, lo)
    uint64_t all = 0;
    std::lock_guard lk(wb_skips_mu);
    for (const auto& [lo, s] : wb_skips) top.push_back({s.bytes, lo}), all += s.bytes;
    std::sort(top.rbegin(), top.rend());
    std::string t;
    for (size_t i = 0; i < top.size() && i < 12; i++) {
        const WbSkip& s = wb_skips[top[i].second];
        char b[112];
        snprintf(b, sizeof b, " %#llx+%#llx: %llu, %.1f MB;", (unsigned long long)top[i].second,
                 (unsigned long long)(s.hi - top[i].second), (unsigned long long)s.n, s.bytes / 1048576.0);
        t += b;
    }
    logf("vk: write-backs skipped (RX_VK_WB_MAX_KB, 600 submits): %zu ranges, %.1f MB; the largest:%s", wb_skips.size(),
         all / 1048576.0, t.c_str());
    for (auto& kv : wb_skips) kv.second.bytes = 0, kv.second.n = 0;
}

// (HeyListen 33873659, from hookshot 53eb0441, pixl27: RX_VK_METER_ZERO / RX_VK_METER_HOLD) the starts of the exposure meter's blocks
namespace {
std::mutex meter_mu;
std::unordered_map<uint64_t, uint32_t> meter_bases;
}
bool memory_is_meter(uint64_t guest) {
    std::lock_guard lk(meter_mu);
    return meter_bases.count(guest) != 0;
}
void memory_meter_range(uint64_t guest, uint64_t size) {
    if (!size || !guest || !(meter_hold_on() || meter_zero_on())) return;
    std::lock_guard lk(meter_mu);
    if (meter_bases.size() > 64) meter_bases.clear();
    meter_bases.emplace(guest, 1);
}
// ---- (from PR 430, YunaraDebugs) Readback pages: GPU results the CPU reads (invalidate) and then writes, as OoT's exposure meter (a
// sum the GPU adds into each frame; the CPU reads it and stores 0 back). On the console the GPU adds into that memory as it is when
// its work runs, the CPU's 0 included. Here it adds into the pool's mirror, which takes the CPU's 0 only at a mirror sync of a submit
// made after it: one made just before (the game's threads overlap) added onto the old sum, the CPU read 2x the next frame and 0 the
// one after, and the exposure stepped (the light dimming or flaring for a frame in Kokiri). So each submission first copies those
// pages from guest memory into the mirror, on the GPU as its work starts, last of the uploads: what the CPU wrote by then is what the
// GPU adds to. RX_VK_NO_RB_REFRESH=1: off ----
// (longshot, 11-09) A parallel replay's recordings share one submission (mirror_epoch) and its one write-back at its end: the part
// before the segments, each segment and the recording after them (vk_replay.cpp replay_handle). A refresh in a later one copied the
// guest's page, which has none of the submission's GPU writes, over what the recordings ahead of it had written in the mirror: OoT's
// exposure sum came back ~0 and every frame was too bright (RX_VK_PARALLEL=4). So a recording that joined an open submission
// refreshes a page only when every recording ahead of it in the queue is made and none of them may have written the page: the copy
// then brings the CPU's writes and wipes nothing (and a page first read in the middle of a submission is refreshed ahead of its first
// use, unless the recordings up to that use were all made before it was read). What they may have written are the GPU write
// hazards: every range bound for writing in the mirror, and the ranges a program may write that are not copied back (a bare table
// entry's guessed range past its first 64 bytes, the pointer table's, a wide binding: vk_draw.cpp, memory_note_gpu_write). A
// recording that opens its submission, or comes after its write-back (frame generation's), refreshes every page as before: serial
// replay records the same copies. With RX_VK_FOLLOW_STORES (stores through the page table, bound nowhere) a joining one refreshes
// none. RX_VK_RB_REFRESH_EACH=1: in every recording, as before
namespace {
std::unordered_map<uint32_t, uint64_t> rb_pages;   // (guest page -> mirror_epoch it was last read at)
std::atomic<int64_t> st_rb_refresh{0}, st_rb_held{0};
// (the open submission the recording this thread is making joined; 0: none: it opens one, or comes after one's end)
thread_local uint64_t rb_joined = 0;
// (the GPU write hazards of submission rb_hazards_epoch, by guest address, with their recording's place in the queue
// (texture_segment); kept past its write-back, for the recording that ends it)
struct RbHazard {
    uint64_t lo, hi, seg;
};
std::vector<RbHazard> rb_hazards;
uint64_t rb_hazards_epoch = 0;
// (a parallel replay's segments: the submission, the first one's order (texture_segment) and how many; the ones made, by order)
struct RbSegments {
    uint64_t epoch = 0, base = 0, n = 0, made = 0;
} rb_segs;
void rb_hazard_locked(uint64_t lo, uint64_t hi) {   // (pools_mu held)
    if (rb_hazards_epoch != mirror_epoch) rb_hazards.clear(), rb_hazards_epoch = mirror_epoch;
    rb_hazards.push_back({lo, hi, texture_segment()});
}
}
void memory_note_readback(uint64_t guest, uint64_t size) {
    static const bool off = env_on("RX_VK_NO_RB_REFRESH");
    if (off || !size || size > 0x4000) return;   // (small results only: meters and counters)
    std::lock_guard lk(pools_mu);
    for (uint64_t pg = guest >> kPageShift; pg <= (guest + size - 1) >> kPageShift; pg++) rb_pages[(uint32_t)pg] = mirror_epoch;
}
void memory_note_gpu_write(uint64_t gpu, uint64_t size) {
    if (!size) return;
    uint64_t guest = gpu;
    if (gpu >= (1ull << 40)) {   // (as gpu_buffer_bind)
        uint64_t avail = 0;
        if (!host->gpu_ptr(gpu, &avail) || avail < size) return;
        guest = host->gpu_guest(gpu);
    }
    memory_gpu_writes_note(guest, size);   // (RX_VK_UB_SNAPSHOT's guard: a uniform range among them is bound in place)
    std::lock_guard lk(pools_mu);
    rb_hazard_locked(guest, guest + size);
    // and RX_VK_READBACK_EARLY's writers: a bare storage pointer's guessed range or a wide binding is written in
    // place where pools have no mirror, and no page record held it, so a read let go at an earlier writer's part could come
    // back before it (zeldaootr's review of https://git.magicbean.dev/MagicBeanDev/Longshot/pulls/303, finding 4: on the Steam
    // Deck, Kokiri Forest to the Market, Kakariko and Hyrule Field, 3 of 637 waits for the 0x3980 camera block had 4-21 bytes
    // changed after their writer's part). Only ranges a read waited for are kept (early_in_place_write)
    ec_kind = 2;
    early_in_place_write(guest, guest + size, mem_rec_value);
    ec_kind = 0;
    // (and the pools it reaches keep their mirrors: down the table until none further down can reach guest, import_reach.h)
    for (auto it = imported.upper_bound(guest + size - 1); it != imported.begin();) {
        --it;
        if (it->second.hi > guest) it->second.gpu_only = true;
        else if (import_reach::beyond(live_reach, it->second.lo, guest)) break;
    }
}
void memory_rb_recording_begun() {
    std::lock_guard lk(pools_mu);
    rb_joined = mirror_upload ? mirror_epoch : 0;
}
void memory_rb_segments_begin(uint64_t base, uint64_t n) {
    std::lock_guard lk(pools_mu);
    rb_segs = {mirror_epoch, base, n, 0};
}
namespace {
// (longshot #3494) memory_rb_refresh's plan: the pool each readback page is in and each pool's copies, merged.
// Kept between recordings and rebuilt only when rb_pages, imported pools, or a seen pool's mirror/range changes.
// RX_VK_RB_REFRESH_PLAN: 0 made every refresh, 1 (default) kept, check/2 compared.
struct RbPlan {
    struct Seen { Pool* p; uint64_t lo, hi; bool mirrored; };
    struct Run { Pool* p; int64_t pages; std::vector<VkBufferCopy> rs; };
    bool made = false;
    bool copies = false;
    uint64_t taken = 0, oldest = 0;
    size_t pools = 0, pages = 0;
    int64_t eligible = 0;
    std::vector<Seen> seen;
    std::vector<Run> runs;
};
std::atomic<int64_t> st_rb_plan_made{0}, st_rb_plan_kept{0}, st_rb_plan_checked{0}, st_rb_plan_mismatches{0}, st_rb_plan_copying{0};
int64_t st_rb_plan_ns[2], st_rb_plan_timed[2];
int rb_plan_mode() {
    static const int m = [] {
        const char* e = getenv("RX_VK_RB_REFRESH_PLAN");
        const int v = !e || !*e ? 1 : !strcmp(e, "check") || !strcmp(e, "2") ? 2 : env_value_off(e) ? 0 : 1;
        logf("vk: RX_VK_RB_REFRESH_PLAN=%s: the readback pages' copies %s", v == 2 ? "check" : v ? "1" : "0",
             v == 2 ? "planned at every refresh and compared with the kept plan"
                    : v ? "planned again only when their pages or pools change" : "planned at every refresh");
        return v;
    }();
    return m;
}
void rb_plan_make(RbPlan& plan, bool keep, bool runs = true) {
    std::map<Pool*, std::vector<VkBufferCopy>> by_pool;
    plan.seen.clear(), plan.runs.clear();
    plan.eligible = 0, plan.oldest = mirror_epoch, plan.copies = runs;
    for (auto it = rb_pages.begin(); it != rb_pages.end();) {
        if (it->second + 600 < mirror_epoch) { it = rb_pages.erase(it); continue; }
        plan.oldest = std::min(plan.oldest, it->second);
        const uint64_t g = (uint64_t)it->first << kPageShift;
        ++it;
        auto pit = imported.upper_bound(g);
        if (pit == imported.begin()) continue;
        --pit;
        Pool& p = pit->second;
        const bool copied = g >= p.lo && g < p.hi && p.mstate == Pool::MIRROR_ON && p.mirror;
        plan.eligible += copied;
        if (!keep && !(copied && runs)) continue;
        std::vector<VkBufferCopy>& rs = by_pool[&p];
        if (copied && runs) {
            const uint64_t a = g - p.lo, b = std::min(g + 4096, p.hi) - p.lo;
            rs.push_back({a, a, b - a});
        }
    }
    for (auto& [pp, rs] : by_pool) {
        if (keep) plan.seen.push_back({pp, pp->lo, pp->hi, pp->mstate == Pool::MIRROR_ON && pp->mirror});
        if (rs.empty()) continue;
        const int64_t pages = (int64_t)rs.size();
        std::sort(rs.begin(), rs.end(), [](const VkBufferCopy& x, const VkBufferCopy& y) { return x.srcOffset < y.srcOffset; });
        size_t k = 0;
        for (size_t i = 1; i < rs.size(); i++)
            if (rs[k].srcOffset + rs[k].size == rs[i].srcOffset) rs[k].size += rs[i].size;
            else rs[++k] = rs[i];
        rs.resize(k + 1);
        plan.runs.push_back({pp, pages, std::move(rs)});
    }
    plan.made = true;
    plan.taken = imports_taken, plan.pools = imported.size(), plan.pages = rb_pages.size();
}
bool rb_plan_fresh(RbPlan& plan) {
    if (plan.made && plan.oldest + 600 < mirror_epoch) {
        uint64_t oldest = mirror_epoch;
        for (const auto& kv : rb_pages) oldest = std::min(oldest, kv.second);
        if (oldest + 600 >= mirror_epoch) plan.oldest = oldest;
    }
    if (!plan.made || plan.taken != imports_taken || plan.pools != imported.size() ||
        plan.pages != rb_pages.size() || plan.oldest + 600 < mirror_epoch)
        return false;
    for (const RbPlan::Seen& s : plan.seen)
        if (s.p->lo != s.lo || s.p->hi != s.hi || (s.p->mstate == Pool::MIRROR_ON && s.p->mirror) != s.mirrored) return false;
    return true;
}
bool rb_plan_same(const RbPlan& x, const RbPlan& y) {
    if (x.eligible != y.eligible || x.pages != y.pages) return false;
    if (!x.copies || !y.copies) return true;
    if (x.runs.size() != y.runs.size()) return false;
    for (size_t i = 0; i < x.runs.size(); i++) {
        const RbPlan::Run &a = x.runs[i], &b = y.runs[i];
        if (a.p != b.p || a.pages != b.pages || a.rs.size() != b.rs.size()) return false;
        for (size_t k = 0; k < a.rs.size(); k++)
            if (a.rs[k].srcOffset != b.rs[k].srcOffset || a.rs[k].dstOffset != b.rs[k].dstOffset || a.rs[k].size != b.rs[k].size)
                return false;
    }
    return true;
}
const RbPlan& rb_plan_check(const RbPlan& kept, bool fresh, bool runs) {
    if (!fresh) return kept;
    static RbPlan now;
    rb_plan_make(now, false, runs);
    st_rb_plan_checked++;
    st_rb_plan_copying += !now.runs.empty();
    if (!rb_plan_same(kept, now) && st_rb_plan_mismatches++ == 0)
        logf("vk: RX_VK_RB_REFRESH_PLAN=check: the first mismatch, submission %llu: the kept plan copies %lld pages of %zu "
             "pools, a plan made now %lld pages of %zu", (unsigned long long)mirror_epoch, (long long)kept.eligible,
             kept.runs.size(), (long long)now.eligible, now.runs.size());
    return now;
}
void rb_plan_log() {
    static int64_t logged_ms = 0;
    if (const int64_t ms = import_now_ms(); ms - logged_ms >= 5000) {
        logged_ms = ms;
        logf("vk: RX_VK_RB_REFRESH_PLAN=check: %lld kept plans checked, %lld mismatches (plans made %lld: one a refresh); %lld of "
             "the plans checked copy pages; buffer mirrors %s, %lld made and not freed",
             (long long)st_rb_plan_checked.load(), (long long)st_rb_plan_mismatches.load(), (long long)st_rb_plan_made.load(),
             (long long)st_rb_plan_copying.load(), mirror_on() ? "on" : "off", (long long)(st_mirrors - st_mirrors_freed));
    }
}
}
/// Records the refresh copies into the submission's upload command buffer; true when it recorded any
bool memory_rb_refresh(VkCommandBuffer up) {
    std::lock_guard lk(pools_mu);
    static const bool each = env_on("RX_VK_RB_REFRESH_EACH");
    static const bool follow_stores = env_on("RX_VK_FOLLOW_STORES");
    static const int plan_mode = rb_plan_mode();
    if (plan_mode == 2) rb_plan_log();
    const bool joined = !each && rb_joined && rb_joined == mirror_epoch;
    const uint64_t seg = texture_segment();
    bool ahead_made = !follow_stores;   // (every recording ahead of this one in the queue made, and what they may write known)
    if (joined && rb_segs.epoch == mirror_epoch && seg >= rb_segs.base && seg - rb_segs.base < rb_segs.n) {
        const uint64_t k = seg - rb_segs.base;   // (a segment's: the ones before it made, and this one now)
        const uint64_t below = k < 64 ? (1ull << k) - 1 : ~0ull;
        ahead_made = ahead_made && k < 64 && (rb_segs.made & below) == below;
        if (k < 64) rb_segs.made |= 1ull << k;
    }
    if (rb_pages.empty() || !up) return false;
    // (no pool has a mirror, as on an integrated GPU: no page has one to be copied into, and each was still looked up among the
    // pools at every recording. The pages not read for a while still go, every 64th time)
    static uint32_t unmirrored = 0;
    if (st_mirrors == st_mirrors_freed && (++unmirrored & 63)) return false;   // (made and freed: a sparse mirror may hold no byte yet)
    const bool has_seg_hazards = joined && ahead_made && rb_hazards_epoch == mirror_epoch && !rb_hazards.empty();
    if (!has_seg_hazards) {
        static RbPlan kept, each_plan;
        RbPlan& plan = plan_mode ? kept : each_plan;
        const bool hold = joined && !ahead_made;
        static uint32_t planned = 0;
        const bool timed = (++planned * 0x9E3779B9u) >> 28 == 0;
        const auto t0 = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const bool fresh = plan_mode && rb_plan_fresh(kept) && (kept.copies || hold);
        if (!fresh) rb_plan_make(plan, plan_mode != 0, !hold);
        (fresh && plan_mode == 1 ? st_rb_plan_kept : st_rb_plan_made)++;
        const RbPlan& use = plan_mode == 2 ? rb_plan_check(kept, fresh, !hold) : plan;
        if (timed) {
            const int k = !(fresh && plan_mode == 1);
            st_rb_plan_ns[k] += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
            st_rb_plan_timed[k]++;
        }
        if (hold) {
            st_rb_held += use.eligible;
            return false;
        }
        if (use.runs.empty()) return false;
        full_barrier(up);
        GprofSpan gp(up, "rbrefresh copies (readback pages guest -> mirror)");
        gp.items = 0;
        for (const auto& [pp, pages, rs] : use.runs) {
            st_rb_refresh += pages;
            vkCmdCopyBuffer(up, pp->buffer, pp->mirror, (uint32_t)rs.size(), rs.data());
            gp.items += (int)rs.size();
            for (const VkBufferCopy& r : rs) gp.bytes += r.size;
        }
        static std::atomic<int64_t> n{0};
        if (++n % 3000 == 1)
            logf("vk: readback pages refreshed from guest memory: %lld pages so far (%lld held: may be written ahead in their submission); "
                 "their plan kept %lld times (%.2f us each), made %lld (%.2f us each; about a 16th of each timed) (RX_VK_RB_REFRESH_PLAN)",
                 (long long)st_rb_refresh.load(), (long long)st_rb_held.load(), (long long)st_rb_plan_kept.load(),
                 st_rb_plan_timed[0] ? st_rb_plan_ns[0] / 1e3 / st_rb_plan_timed[0] : 0.0, (long long)st_rb_plan_made.load(),
                 st_rb_plan_timed[1] ? st_rb_plan_ns[1] / 1e3 / st_rb_plan_timed[1] : 0.0);
        return true;
    }
    auto written_ahead = [&](uint64_t lo, uint64_t hi) {   // (may be, by a recording ahead of this one in its submission)
        if (rb_hazards_epoch != mirror_epoch) return false;
        for (const RbHazard& h : rb_hazards)
            if (h.seg < seg && h.lo < hi && lo < h.hi) return true;
        return false;
    };
    std::map<Pool*, std::vector<VkBufferCopy>> by_pool;
    for (auto it = rb_pages.begin(); it != rb_pages.end();) {
        if (it->second + 600 < mirror_epoch) { it = rb_pages.erase(it); continue; }   // (not read for a while)
        const uint64_t g = (uint64_t)it->first << kPageShift;
        ++it;
        auto pit = imported.upper_bound(g);
        if (pit == imported.begin()) continue;
        --pit;
        Pool& p = pit->second;
        if (g < p.lo || g >= p.hi || p.mstate != Pool::MIRROR_ON || !p.mirror) continue;
        const uint64_t a = g - p.lo, b = std::min(g + 4096, p.hi) - p.lo;
        if (joined && (!ahead_made || written_ahead(p.lo + a, p.lo + b))) {   // (not here: see above)
            st_rb_held++;
            continue;
        }
        by_pool[&p].push_back({a, a, b - a});
    }
    if (by_pool.empty()) return false;
    full_barrier(up);   // (after the older submissions' write-backs into guest memory and this one's other uploads)
    GprofSpan gp(up, "rbrefresh copies (readback pages guest -> mirror)");
    gp.items = 0;
    for (auto& [pp, rs] : by_pool) {
        st_rb_refresh += (int64_t)rs.size();
        // (longshot) pages next to each other as one copy (~530 a frame in Hyrule Field, a copy a page)
        std::sort(rs.begin(), rs.end(), [](const VkBufferCopy& x, const VkBufferCopy& y) { return x.srcOffset < y.srcOffset; });
        size_t k = 0;
        for (size_t i = 1; i < rs.size(); i++)
            if (rs[k].srcOffset + rs[k].size == rs[i].srcOffset) rs[k].size += rs[i].size;
            else rs[++k] = rs[i];
        rs.resize(k + 1);
        // (guest memory at the GPU's time, and not noted for the readback's part wait: see note_in_place_read)
        vkCmdCopyBuffer(up, pp->buffer, pp->mirror, (uint32_t)rs.size(), rs.data());
        gp.items += (int)rs.size();
        for (const VkBufferCopy& r : rs) gp.bytes += r.size;
    }
    static std::atomic<int64_t> n{0};
    if (++n % 3000 == 1)
        logf("vk: readback pages refreshed from guest memory: %lld pages so far (%lld held: may be written ahead in their submission)",
             (long long)st_rb_refresh.load(), (long long)st_rb_held.load());
    return true;
}

void memory_census_buffer(uint64_t guest, uint64_t size);   // (IC1, below)
BufferRef gpu_buffer(uint64_t gpu, uint64_t size) {
    uint64_t avail = 0;
    if (!host->gpu_ptr(gpu, &avail) || avail < size) return {};
    const uint64_t guest = host->gpu_guest(gpu);
    memory_census_buffer(guest, size);   // (IC1)
    std::lock_guard lk(pools_mu);
    Pool* p = pool_of(guest, size);
    if (!p) return {};
    if (p->last_value < mem_rec_value) p->last_value = mem_rec_value;   // (in use: not given back under it, imports_give_back)
    if (p->last_play < mem_play_value) p->last_play = mem_play_value;
    note_in_place_read();   // (the pool itself, read by the GPU where the caller's work runs)
    return {p->buffer, guest - p->lo, size, p->address + (guest - p->lo)};
}
// (2026-12-02, ASTC_NO_IMPORT) Look up an already-imported pool covering [gpu, gpu+size) without triggering
// import_pool() / [ps5] guest commit. Used by upload_astc_gpu() so a one-time 80-400 KB ASTC decode falls back
// to a 0.02 ms staging memcpy instead of a 3-30.5 ms synchronous pool import that pins 2 MB of PS5 direct RAM.
BufferRef gpu_buffer_if_imported(uint64_t gpu, uint64_t size) {
    if (!size) return {};
    uint64_t avail = 0;
    if (!host->gpu_ptr(gpu, &avail) || avail < size) return {};
    const uint64_t guest = host->gpu_guest(gpu);
    if (size > UINT64_MAX - guest) return {};
    std::lock_guard lk(pools_mu);
    bg_drain();
    Pool* p = nullptr;
    if (last_pool && guest >= last_pool->lo && guest + size <= last_pool->hi) p = last_pool;
    else {
        Pool* slot = pool_cache[(guest >> 16) & 4095];
        if (slot && guest >= slot->lo && guest + size <= slot->hi) p = last_pool = slot;
        else {
            const uint64_t hi = guest + size;
            for (auto c = imported.upper_bound(guest); c != imported.begin();) {
                --c;
                if (c->second.hi >= hi) { p = last_pool = &c->second; break; }
                if (import_reach::beyond(live_reach, c->second.lo, hi)) break;
            }
        }
    }
    if (!p) return {};
    if (p->last_value < mem_rec_value) p->last_value = mem_rec_value;
    if (p->last_play < mem_play_value) p->last_play = mem_play_value;
    note_in_place_read();
    return {p->buffer, guest - p->lo, size, p->address + (guest - p->lo)};
}

void memory_pool_created(uint64_t gpu, uint64_t size) {
    // (RX_VK_BG_IMPORT=1 only: imported eagerly, every pool the game made, most never used by the GPU, the thread's
    // page locking stalled the game's threads (3-7 fps); chunked imports at first use are the default)
    static const bool on = env_on("RX_VK_BG_IMPORT");
    if (!on || !size || gpu >= (1ull << 40) || !dev.external_memory_host) return;   // (virtual pools are not imported)
    const uint64_t lo = gpu & ~(align - 1), hi = (gpu + size + align - 1) & ~(align - 1);
    std::lock_guard lk(bg_mu);
    bg_start();
    if (bg_inflight.contains(lo)) return;
    bg_inflight.emplace(lo, hi);
    bg_queue.push_back({lo, hi});
    bg_cv.notify_one();
}

struct DeadImport { VkBuffer buffer; VkDeviceMemory memory; uint64_t value; uint64_t lo, bytes; std::vector<VkDeviceMemory> pieces; };
std::deque<DeadImport> dead_imports;

extern std::deque<std::map<uint64_t, Pool>::node_type> evicted_pools;   // (imports_give_back's, below)
int memory_guest_imported(uint64_t lo, uint64_t hi) {
    if (hi <= lo) return 0;
    std::lock_guard lk(pools_mu);
    auto it = imported.lower_bound(hi);   // (pools by lo: those starting below hi, the last ones checked first)
    while (it != imported.begin()) {
        --it;
        if (it->second.hi > lo) return 1;
        if (import_reach::beyond(live_reach, it->second.lo, lo)) break;   // (none further down reaches lo: import_reach.h)
    }
    for (const auto& nh : retired_pools)
        if (nh.mapped().memory && nh.mapped().lo < hi && lo < nh.mapped().hi) return 1;
    // (longshot, 11-13) and the idle pools given back (imports_give_back) whose memory is not freed yet: waiting for the GPU, or
    // for their wait on AMD and Intel. Not counted, the game's freed pages under them were decommitted while the driver still
    // had them imported, which faulted the device (hos_mem.c FreeMemoryPages)
    for (const auto& nh : evicted_pools)
        if (nh.mapped().memory && nh.mapped().lo < hi && lo < nh.mapped().hi) return 1;
    for (const auto& pending : dead_imports)
        if (pending.lo < hi && lo < pending.lo + pending.bytes) return 1;

    // The worker imports outside pools_mu. It moves a range from inflight to ready under bg_mu;
    // bg_drain moves it from ready to the active map while holding pools_mu.
    std::lock_guard bg_lock(bg_mu);
    for (const auto& [start, end] : bg_inflight)
        if (start < hi && lo < end) return 1;
    for (const auto& [start, p] : bg_ready)
        if (start < hi && lo < p.hi) return 1;
    return 0;
}

bool mirror_make(Pool& pool);   // (below)
/// The mirrored pools, for the submit-time capture (memory_capture_submit) (pools_mu held)
void publish_cap_ranges() {
    std::vector<std::pair<uint64_t, uint64_t>> v;
    for (const auto& [lo, pool] : imported)
        if (pool.mstate == Pool::MIRROR_ON || pool.was_mirrored) v.push_back({pool.lo, pool.hi});
    std::lock_guard lk(cap_ranges_mu);
    cap_ranges.swap(v);
    cap_ranges_ver++;
}
// (EvilOOT, 11-07) the game's own memory pool holding a GPU address (below 1 TB, where the address is the guest's), not the
// import that happens to cover it: imports are 16 MB chunks around what was bound, and since upstream 1c7c9c7 only around
// the bound range, so the pool's end was a chunk's end: the pointer tables of the task and mesh stages (whole pools) and the
// bare entries stopped there, the grass's programs read their records 12-18 MB further on as 0 and culled every blade
static bool game_pool_of(uint64_t gpu, uint64_t& lo, uint64_t& hi) {   // (pools_mu held)
    if (gpu >= (1ull << 40) || guest_pools.empty()) return false;
    // (PS5_Hookshot + #3435) the game's own pool (glo..ghi), not the 16 KB rounded span an import takes, walking the outer chain
    // so both adjacent 16 KB rounded overlaps and nested short pools find the exact enclosing pool
    const auto at = std::upper_bound(guest_pools.begin(), guest_pools.end(), gpu, [](uint64_t a, const GuestPool& p) { return a < p.lo; });
    for (uint32_t i = at == guest_pools.begin() ? GuestPool::kNone : (uint32_t)(at - guest_pools.begin() - 1);
         i != GuestPool::kNone && guest_pools[i].reach > gpu; i = guest_pools[i].outer) {
        if (gpu >= guest_pools[i].glo && gpu < guest_pools[i].ghi) {
            lo = guest_pools[i].glo, hi = guest_pools[i].ghi;
            return true;
        }
    }
    const long held = GuestPool::holding(guest_pools, gpu, 1);
    if (held < 0) return false;
    lo = guest_pools[held].lo, hi = guest_pools[held].hi;   // (in the rounding margin only: as before)
    return true;
}
/// True when gpu sits in [lo, hi) and that span was cached from the guest-pool table this generation still is.
bool guest_span_covers(uint64_t gpu, uint64_t lo, uint64_t hi, uint64_t cached_gen, uint64_t gen) {
    return cached_gen == gen && lo < hi && gpu >= lo && gpu < hi;
}
struct GuestSpan { uint64_t lo = 1, hi = 0, gen = 0; };
thread_local GuestSpan guest_span;
bool guest_span_cached(uint64_t gpu, uint64_t* lo, uint64_t* hi) {
    static const bool imported_only = env_on("RX_VK_POOL_END_IMPORTED");   // (A/B: the import's end, as before)
    if (imported_only || gpu >= (1ull << 40)) return false;
    const uint64_t gen = guest_pools_gen.load(std::memory_order_relaxed);
    if (!guest_span_covers(gpu, guest_span.lo, guest_span.hi, guest_span.gen, gen)) return false;
    *lo = guest_span.lo;
    *hi = guest_span.hi;
    return true;
}
void guest_span_store(uint64_t lo, uint64_t hi) {   // (pools_mu held: the generation matches the table just read)
    guest_span = {lo, hi, guest_pools_gen.load(std::memory_order_relaxed)};
}
uint64_t gpu_pool_end(uint64_t gpu) {
    uint64_t lo, hi;
    // (storage-buffer tables ask this per entry, and the entries of one table sit in one pool: the locked lookup of a
    // pool was ~8% of replay time before buffer binds cached it)
    if (guest_span_cached(gpu, &lo, &hi)) return hi;
    ParLock plk;   // (before pools_mu, always)
    std::lock_guard lk(pools_mu);
    static const bool imported_only = env_on("RX_VK_POOL_END_IMPORTED");   // (A/B: the import's end, as before)
    if (!imported_only && game_pool_of(gpu, lo, hi)) {
        guest_span_store(lo, hi);
        return hi;
    }
    const Pool* p = pool_of(gpu, 1);
    return p ? p->hi : 0;
}
uint64_t gpu_pool_start(uint64_t gpu) {   // (EvilOOT) where it begins
    uint64_t lo, hi;
    if (guest_span_cached(gpu, &lo, &hi)) return lo;
    ParLock plk;
    std::lock_guard lk(pools_mu);
    static const bool imported_only = env_on("RX_VK_POOL_END_IMPORTED");
    if (!imported_only && game_pool_of(gpu, lo, hi)) {
        guest_span_store(lo, hi);
        return lo;
    }
    const Pool* p = pool_of(gpu, 1);
    return p ? p->lo : 0;
}
/// (longshot) How much of [gpu, gpu + n) from gpu on one import can hold: up to the end of the game pool holding gpu, since
/// pool_lookup takes a range inside one pool only (and for a virtual pool's address, from 1 TB, only as far as the host maps it
/// on). in_pool false: no pool holds gpu, so no import does, up to the next pool's start. Never 0 for n > 0 (vk_replay.cpp
/// gpu_piece_bind: the replay's own writes go on a piece at a time)
uint64_t gpu_pool_piece(uint64_t gpu, uint64_t n, bool& in_pool) {
    in_pool = false;
    uint64_t guest = gpu;
    if (gpu >= (1ull << 40)) {
        uint64_t avail = 0;
        if (!host->gpu_ptr(gpu, &avail) || !avail) return n;
        n = std::min(n, avail);
        guest = host->gpu_guest(gpu);
    }
    if (!n) return 0;
    ParLock plk;   // (before pools_mu, always)
    std::lock_guard lk(pools_mu);
    // (pool_lookup's pool, GuestPool::holding: a piece up to its end is held by it, so the lookup finds that same pool for it)
    if (const long at = GuestPool::holding(guest_pools, guest, 1); at >= 0) {
        in_pool = true;
        return std::min(n, guest_pools[at].hi - guest);
    }
    const auto it = std::upper_bound(guest_pools.begin(), guest_pools.end(), guest, [](uint64_t a, const GuestPool& p) { return a < p.lo; });
    return it == guest_pools.end() ? n : std::min(n, it->lo - guest);   // (no pool: up to the next one's start)
}

// (pools leaving, a mirror made, or the next submission: a remembered read binding is looked up again)
uint64_t gpu_bind_stamp() {
    return pools_gen.load(std::memory_order_relaxed) ^ (mirror_epoch * 0x9E3779B97F4A7C15ull);
}

uint32_t bind_slot(uint64_t guest, uint64_t size) {
    // (a page-aligned range's low bits are zero: fold the rest in, or every one of them lands in one slot)
    uint64_t h = guest ^ (size * 0x9E3779B97F4A7C15ull);
    h *= 0x9E3779B97F4A7C15ull;
    h ^= h >> 32;
    h ^= h >> 16;
    return (uint32_t)(h & 255u);
}

bool bind_memo_hit(uint64_t guest, uint64_t size, uint64_t stamp, uint64_t cached_guest, uint64_t cached_size,
                   uint64_t cached_stamp, int has_buffer) {
    return has_buffer && size && guest == cached_guest && size == cached_size && stamp == cached_stamp;
}

struct BindMemo {
    uint64_t guest = 0, size = 0, stamp = 0;
    BufferRef ref{};
};
// (base PS5: made on a thread's first use, as tl_pools: 14 KB of every thread's static TLS block otherwise)
thread_local std::unique_ptr<BindMemo[]> bind_memo_own;
inline BindMemo* bind_memo() {
    BindMemo* p = bind_memo_own.get();
    if (!p) bind_memo_own.reset(p = new BindMemo[256]());
    return p;
}

void note_direct_write(Pool& p, uint64_t off, uint64_t size) {   // (pools_mu held)
    p.direct_write_epoch = mirror_epoch;
    early_in_place_write(p.lo + off, p.lo + std::min(off + size, p.hi - p.lo), mem_rec_value);   // (RX_VK_READBACK_EARLY)
    if (size <= (1u << 20))   // (EvilBoyce: GPU results written in place; small ones: the readbacks are)
        wb_pages_note(p.lo + off, p.lo + std::min(off + size, p.hi - p.lo), mem_rec_value, 0);
}

// (2026-11-26, IC1) RX_VK_IMPORT_CENSUS (on; =0 off): what the imports hold, in 64 KB blocks of guest memory: those ever bound
// as a buffer (gpu_buffer_bind, gpu_buffer: the fast paths too) and those ever read as a texture's source (texture uploads).
// The imports are GPU-held, so the cold store can move none of their pages to the SSD (51.log: 3101 MB imported, 94 % of the
// chunks it looked at refused). The census says how much of them no buffer binding ever needed: what importing only the bound
// ranges would let it take. Two bitmaps of the 1 TB below the virtual pools, 2 MB each, made at the first mark
namespace import_census {
constexpr unsigned kShift = 16;
constexpr uint64_t kBlocks = (1ull << 40) >> kShift;
std::atomic<uint64_t>* buf_bits = nullptr;
std::atomic<uint64_t>* tex_bits = nullptr;
std::once_flag made;
bool on() {
    static const bool v = !getenv("RX_VK_IMPORT_CENSUS") || atoi(getenv("RX_VK_IMPORT_CENSUS")) != 0;
    return v;
}
bool ready() {
    std::call_once(made, [] {
        buf_bits = (std::atomic<uint64_t>*)calloc(kBlocks / 64, sizeof(uint64_t));
        tex_bits = (std::atomic<uint64_t>*)calloc(kBlocks / 64, sizeof(uint64_t));
    });
    return buf_bits && tex_bits;
}
inline void mark(std::atomic<uint64_t>* bits, uint64_t guest, uint64_t size) {
    if (!size || guest >= (1ull << 40)) return;
    const uint64_t b0 = guest >> kShift, b1 = std::min((guest + size - 1) >> kShift, kBlocks - 1);
    for (uint64_t b = b0; b <= b1; b++) {
        std::atomic<uint64_t>& w = bits[b >> 6];
        const uint64_t m = 1ull << (b & 63);
        if (!(w.load(std::memory_order_relaxed) & m)) w.fetch_or(m, std::memory_order_relaxed);
    }
}
inline bool test(const std::atomic<uint64_t>* bits, uint64_t b) { return (bits[b >> 6].load(std::memory_order_relaxed) >> (b & 63)) & 1; }
}   // namespace import_census
void memory_census_buffer(uint64_t guest, uint64_t size) {
    if (import_census::on() && import_census::ready()) import_census::mark(import_census::buf_bits, guest, size);
}
void memory_census_texture(uint64_t guest, uint64_t size) {
    if (import_census::on() && import_census::ready()) import_census::mark(import_census::tex_bits, guest, size);
}

BufferRef gpu_buffer_bind(uint64_t gpu, uint64_t size, bool written) {
    if (written) texture_gpu_wrote(gpu, size);
    // (below 1 TB a GPU address is the guest address itself, and a pool holds the whole range or nothing: the host's
    // two translations are for the virtual pools above)
    uint64_t guest = gpu;
    if (gpu >= (1ull << 40)) {
        uint64_t avail = 0;
        if (!host->gpu_ptr(gpu, &avail) || avail < size) return {};
        guest = host->gpu_guest(gpu);
    }
    memory_census_buffer(guest, size);   // (IC1)
    // (the same read, while that stamp still stands: the buffer and the offset are the ones found before. a miss
    // runs the lookup below, including a mirror sync, and remembers what it returned. a write is not remembered)
    auto remember = [&](BufferRef ref) {
        if (!written && ref.buffer != VK_NULL_HANDLE && size)
            bind_memo()[bind_slot(guest, size)] = BindMemo{guest, size, gpu_bind_stamp(), ref};
        return ref;
    };
    if (!written) {
        const BindMemo& m = bind_memo()[bind_slot(guest, size)];
        if (bind_memo_hit(guest, size, gpu_bind_stamp(), m.guest, m.size, m.stamp, m.ref.buffer != VK_NULL_HANDLE))
            return m.ref;
    }
    // (a read binding of a pool this thread found before and whose mirror is in use this submission or that has none,
    // without the lock: every thread's, the replay thread's too (each draw binds several uniform buffers: the pool's
    // lookup under the lock was ~8% of the replay's time in a race); the rest under it, as below)
    const bool par = par_active.load(std::memory_order_relaxed);
    TlPool& tl = tl_pools()[(guest >> 16) & 1023];
    if (!written && tl.p && tl.gen == pools_gen.load(std::memory_order_relaxed) && guest >= tl.p->lo &&
        guest <= tl.p->hi && size <= tl.p->hi - guest) {   // (longshot: no wrap-around for a huge size, as pool_of)
        Pool* p = tl.p;
        const uint64_t off = guest - p->lo;
        if (p->last_value < mem_rec_value) p->last_value = mem_rec_value;
        if (p->last_play < mem_play_value) p->last_play = mem_play_value;
        if (!mirror_on() || !mirror_upload || p->mstate == Pool::MIRROR_REFUSED || p->mstate == Pool::MIRROR_WANTED) {
            note_in_place_read(!mirror_upload);
            return remember({p->buffer, off, size, p->address ? p->address + off : 0});
        }
        if (p->mstate == Pool::MIRROR_ON && p->synced_epoch == mirror_epoch && p->sync_seg <= texture_segment() &&
            sparse_has(*p, off, size)) {   // (a sparse mirror's block with no memory: under the lock, below)
            sparse_touch(*p, off, size);
            return remember({p->mirror, off, size, p->mirror_address ? p->mirror_address + off : 0});
        }
    }
    ParLock plk;   // (before pools_mu, always: a mirror sync records into the shared upload command buffer)
    std::lock_guard lk(pools_mu);
    {   // (longshot, smoothness: import_in_background above. Reads up to 4 MB; not in a parallel replay's segment)
        static const bool async_import = [] { const char* e = getenv("RX_VK_ASYNC_IMPORT"); return e && atoi(e) != 0; }();
        if (async_import && !written && !par && size <= (4u << 20) && guest < (1ull << 40) &&
            !(last_pool && guest >= last_pool->lo && guest + size <= last_pool->hi) && import_in_background(guest, size)) {
            uint64_t avail = 0;
            const uint8_t* src = host->gpu_ptr(gpu, &avail);
            if (src && avail >= size)
                if (const BufferRef r = stream_copy(src, size)) {
                    st_async_copies++;
                    return r;
                }
        }
    }
    Pool* p = pool_of(guest, size);
    if (!p) return {};
    tl = {p, pools_gen.load(std::memory_order_relaxed)};
    if (p->last_value < mem_rec_value) p->last_value = mem_rec_value;
    if (p->last_play < mem_play_value) p->last_play = mem_play_value;
    const uint64_t off = guest - p->lo;
    if (!mirror_on() || !mirror_upload || p->mstate == Pool::MIRROR_REFUSED) {
        if (written) note_direct_write(*p, off, size);
        if (mirror_on()) { auto& e = direct_by_pool[p->lo]; e.first++, e.second = mirror_upload ? (int)p->mstate : 9; direct_bytes_by_pool[p->lo] += size; }
        // (longshot) written by the GPU in guest memory itself, past the mirror (bound outside a recording's uploads): the
        // write-back diff's shadow no longer knows those pages, and reads them again at its next write-back, after this write
        if (written) shadow_forget(*p, off, std::min(size, p->hi - p->lo - off));
        note_in_place_read(!mirror_upload);
        return remember({p->buffer, off, size, p->address ? p->address + off : 0});
    }
    // (a pool's mirror is made at its first binding, in this part's uploads: bound in guest memory until the next
    // submission, the GPU read it there while the game's threads wrote it for their next frames, and a pass that drew
    // over the moment a write landed came out in two (shadows dark below a line for a frame, the line moving; a new
    // pool every so many frames as the per-frame data moves on). Not when this part already wrote it in guest memory:
    // the copy at the part's start would miss that. Not in a parallel replay's segment either: its copy goes into the
    // uploads of the segment whose worker bound the pool first, which need not be the first in the queue. A segment
    // before it found the mirror in the page table and read it unfilled (houses, rocks and bushes missing, geometry
    // torn, the more the segments the worse; #994 with RX_VK_PARALLEL). RX_VK_MIRROR_DEFER=1: at the next submission, as before)
    static const bool defer = env_on("RX_VK_MIRROR_DEFER");
    if (p->mstate == Pool::MIRROR_NONE && !defer && !par && p->direct_write_epoch != mirror_epoch && mirror_make(*p)) {
        publish_cap_ranges();
        static int64_t made_now;
        if (++made_now % 200 == 1)
            logf("vk: pool %#llx (%llu MB): mirror made at its first binding (%lld so)", (unsigned long long)p->lo,
                 (unsigned long long)((p->hi - p->lo) >> 20), (long long)made_now);
    }
    if (p->mstate == Pool::MIRROR_NONE) {   // (made at the next submission's start)
        p->mstate = Pool::MIRROR_WANTED;
        mirror_wanted.push_back(p);
    }
    if (p->mstate != Pool::MIRROR_ON) {
        auto& e = direct_by_pool[p->lo];
        e.first++, e.second = (int)p->mstate;
        direct_bytes_by_pool[p->lo] += size;
        if (written) note_direct_write(*p, off, size);
        note_in_place_read();
        return remember({p->buffer, off, size, p->address ? p->address + off : 0});
    }
    if (p->sparse && !sparse_has(*p, off, size) && sparse_gaps_outside_pools(*p, off, size)) {
        // (longshot, RX_VK_MIRROR_SPARSE) its blocks with no memory are all outside every game pool: a binding with a guessed
        // size that runs past a pool's end. Served from the mirror below, as a mirror with memory everywhere would serve it:
        // what the GPU wrote only into the mirror is read, and a write lands there, written back where a block has memory. Not
        // wanted: no game pool is there (sparse_want_live gives them memory at the submission after one comes)
        st_sparse_past++;
    } else if (p->sparse && !sparse_has(*p, off, size)) {
        // (longshot, RX_VK_MIRROR_SPARSE) blocks of its mirror with no memory where a game pool is (one there since the mirror
        // was made, or let go and back): served from guest memory for this submission, where the page table points those pages
        // too, as a pool with no mirror yet is; they get memory at the next one (sparse_grow). One that reaches blocks with
        // memory too is counted (st_sparse_mixed): GPU-only data in those is missed by it
        sparse_want(*p, off, size);
        sparse_touch(*p, off, size);
        // (counted, read or written; written: the blocks with memory it reached are copied in again from guest memory)
        if (!sparse_none(*p, off, size) && written)
            p->refill.push_back({off, std::min(size, p->hi - p->lo - off)});
        auto& e = direct_by_pool[p->lo];
        e.first++, e.second = 10;   // (state 10 in the log: a sparse mirror's block with no memory yet)
        direct_bytes_by_pool[p->lo] += size;
        if (written) note_direct_write(*p, off, size), shadow_forget(*p, off, std::min(size, p->hi - p->lo - off));
        note_in_place_read();
        st_sparse_in_place++;
        return remember({p->buffer, off, size, p->address ? p->address + off : 0});
    }
    sparse_touch(*p, off, size);   // (its mirror's blocks are in use: all with memory, or those without past every game pool)
    if (p->synced_epoch != mirror_epoch || p->sync_seg > texture_segment()) mirror_sync(*p);
    if (written) {
        p->gpu_written = true;   // (its mirror kept: mirrors_give_back)
        // (longshot) a binding over RX_VK_WB_MAX_KB (off unless set; 1024 is the tested size) that the CPU has not read through its
        // probation queues no write-back: OoT writes tens of MB of culling lists and per-frame buffers through the GPU that
        // the CPU never reads, and copying them back was most of a submit's memory sync (issue 384: 68 MB a frame; Hyrule
        // Field on an RTX 3060 Ti, 68 -> 18 MB written back a frame). Learned, not a plain size cap: the CPU does read
        // some large ones (wb_learn.h)
        const uint64_t wlo = p->lo + off, whi = p->lo + std::min(off + size, p->hi - p->lo);
        static thread_local std::vector<std::pair<uint64_t, uint64_t>> keep;
        if (!wb_leave_out(wlo, whi, keep)) writebacks.push_back({p, off, whi - p->lo});
        else {
            for (const auto& [klo, khi] : keep) writebacks.push_back({p, klo - p->lo, khi - p->lo});
            if (wb_skips_log()) wb_skip_note(wlo, whi);
        }
        rb_hazard_locked(p->lo + off, p->lo + std::min(off + size, p->hi - p->lo));   // (memory_rb_refresh)
    }
    return remember({p->mirror, off, size, p->mirror_address ? p->mirror_address + off : 0});
}

// ---- mirrors given back ----
// A mirror was never freed: the retired pools' stayed (every pool remade larger, or taken in by a larger one, kept
// its VRAM), and pools the game no longer used kept theirs until the mirrors' budget was full; the pools after that
// stayed in system memory for good (the GPU read them over PCIe). Now a retired pool's mirror goes once the GPU is done
// with the submissions that bound it; a mirror not bound for kIdleEpochs submissions goes when a wanted one does not
// fit, or after kLongIdle; and a pool refused for the budget is tried again when it is next bound.
constexpr uint64_t kIdleEpochs = 600, kLongIdle = 6000;
uint64_t st_mirror_bytes_freed = 0;
// (longshot) A freed mirror's buffer is destroyed only once the GPU is past everything recorded until then. Its pool's
// last_value counts the draws and dispatches that bound it, not the shaders that reach it through the guest page table:
// a culling or fog compute pass already running read a mirror destroyed under it (device lost in 53caac5f and ee7764a6,
// issues 132 and 195, AMD after a scene change). The table goes back to guest memory at once, as before
struct DeadMirror { VkBuffer buffer; VmaAllocation alloc; uint64_t value; };
std::deque<DeadMirror> dead_mirrors;
// A retired pool's import, given back the same way. Each import is a userptr buffer object to amdgpu, and RADV lists every
// buffer object in every submission (buffer device addresses): the kernel checks every page of every userptr object at each
// DRM_IOCTL_AMDGPU_CS. Retired pools were never given back, so the pages it checked only grew with each pool merge: in Kokiri
// Forest ~1.3 GB of imports, 15-45 ms a submission (3-4 fps on an RX 7800 XT with 11 ms of GPU time; issues 312, 413). Its
// table entries went at its retirement, and its mirror goes before (mstate), so once the GPU is past retired_value nothing
// reaches it. The node stays (pointers to it are kept elsewhere); only its buffer and memory go. RX_VK_KEEP_RETIRED=1: kept
uint64_t st_retired_imports_freed = 0, st_retired_import_bytes_freed = 0;
uint64_t dead_import_bytes = 0;   // (queued in dead_imports: still in the heap's use until the GPU is past them)
void reap_mirrors() {   // (pools_mu held)
    while (!dead_mirrors.empty() && dead_mirrors.front().value <= mem_completed) {
        if (env_on("RX_VK_LOG_ADDR")) {
            VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
            da.buffer = dead_mirrors.front().buffer;
            logf("vk: addr mirror freed at gpu %#llx (value %llu, completed %llu)", (unsigned long long)vkGetBufferDeviceAddress(dev.device, &da),
                 (unsigned long long)dead_mirrors.front().value, (unsigned long long)mem_completed);
        }
        destroy_buffer(dead_mirrors.front().buffer, dead_mirrors.front().alloc);
        dead_mirrors.pop_front();
    }
    while (!dead_imports.empty() && dead_imports.front().value <= mem_completed) {
        destroy_import_buffer(dead_imports.front().buffer);
        vkFreeMemory(dev.device, dead_imports.front().memory, nullptr);
        for (VkDeviceMemory m : dead_imports.front().pieces) vkFreeMemory(dev.device, m, nullptr);
        st_retired_imports_freed++, st_retired_import_bytes_freed += dead_imports.front().bytes;
        dead_import_bytes -= std::min(dead_import_bytes, dead_imports.front().bytes);
        dead_imports.pop_front();
    }
}
bool system_heap_usage(uint64_t* used, uint64_t* budget);   // (vk_vma.cpp; said here too: the pressure probe below runs before imports_give_back's own forward of it)
/// Whether retired imports are kept, given back at once, or given back after a wait (retired_give_back.h)
retired_give_back::Mode retired_mode() {
    // (longshot) RX_VK_KEEP_RETIRED=1 keeps them for the session and 0, off, false or no gives them back as soon as the
    // GPU is past them, on every OS and vendor. Unset or empty, the defaults are main's but for one: off Windows at once
    // (the amdgpu submit above, issues 312 and 413), on Windows NVIDIA at once too (kept, ~20 areas of play left 6.8 GB
    // of retired pools imported on an RTX 3070 (8 GB) and the next area lost the device, twice; issue 1057), and on
    // Windows AMD and Intel after a wait, where they were kept for the session: an Intel Arc B390 lost the device
    // entering Kokiri every time with the give-back and 1 run in 5 without (issue 17, fuxau), and the AMD device losses
    // on the Ally X (309) and RX 6600 (571) came right after retired pools went back. Kept, those two vendors' retired
    // pools only grew, multi-GB in a long session, until the system heap's budget was passed and new imports failed
#ifdef _WIN32
    constexpr bool windows = true;
#else
    constexpr bool windows = false;
#endif
    static const retired_give_back::Mode m = [] {
        const char* v = getenv("RX_VK_KEEP_RETIRED");
        return retired_give_back::mode(v && *v, env_on("RX_VK_KEEP_RETIRED"), windows, dev.props.vendorID == 0x10DE);
    }();
    return m;
}
// (longshot #3438) the last system-heap probe wanted bytes back: retired_imports_give_back's where retired imports wait, else
// imports_give_back's. It shortens the wait of imports outside every game pool (import_dead.h) and of the idle ones given
// back where they wait (pools_mu)
static bool import_heap_pressed = false;
void retired_imports_give_back() {   // (pools_mu held)
    using retired_give_back::Mode;
    const Mode mode = retired_mode();
    // (longshot) The wait (Windows AMD and Intel, retired_mode): a retired pool's import is given back once the GPU is
    // past it and it has been retired for RX_VK_RETIRE_SECS seconds (default 30), oldest first; while the system heap
    // is past RX_VK_IMPORT_HIGH percent of its budget (default 85; 0: off) the wait is RX_VK_RETIRE_MIN_SECS seconds
    // (default 2), until what brings it down to RX_VK_IMPORT_LOW percent (75) is queued. The free itself still waits
    // for the GPU (dead_imports). Elsewhere those switches are not read and nothing waits. Unlike imports_give_back's
    // valve this one is on by default on Windows AMD and Intel and on any budget, not only under 12 GB: it frees pools nothing
    // uses any more, where that one takes pools still live but idle
    static const uint64_t idle_ms = (uint64_t)std::max(1, env_int("RX_VK_RETIRE_SECS", 30)) * 1000;
    static const uint64_t floor_ms = (uint64_t)std::max(0, env_int("RX_VK_RETIRE_MIN_SECS", 2)) * 1000;
    static const int high = std::clamp(env_int("RX_VK_IMPORT_HIGH", 85), 0, 100);   // (0: off, as in imports_give_back)
    static const int low = std::clamp(env_int("RX_VK_IMPORT_LOW", 75), 10, 95);
    // (the driver asked every 16th submission, as imports_give_back does. What is already queued counts as given back:
    // the heap's use does not go down until the GPU is past it, and the next probe would queue for it again)
    uint64_t want = 0;
    if (mode == Mode::GRACE && high > 0) {
        static uint64_t calls = 0;
        uint64_t used = 0, budget = 0;
        if (++calls % 16 == 0 && system_heap_usage(&used, &budget))
            want = retired_give_back::want(retired_give_back::settled(used, dead_import_bytes), budget, high, low);
        if (calls % 16 == 0) import_heap_pressed = want > 0;
    }
    const int64_t now = mode == Mode::GRACE ? import_now_ms() : 0;
    uint64_t retired_bytes = 0;
    size_t retired_alive = 0;
    // (this runs at every part of a submission. The oldest retired pools, their imports gone, are passed once: the list only
    // grows and a retired pool is never imported again)
    size_t& gone = retired_gone;   // (ReLink d2c3497: reset when retired_compact moves nodes)
    while (gone < retired_pools.size() && !retired_pools[gone].mapped().memory) gone++;
    for (size_t i = gone; i < retired_pools.size(); i++) {   // (in the order they were retired: the oldest first)
        Pool& p = retired_pools[i].mapped();
        if (!p.memory) continue;
        const uint64_t idle = (uint64_t)std::max<int64_t>(0, now - p.retired_ms);
        // (longshot) a pool whose mirror was refused (over 1 GB, or no room in VRAM when it was asked for) has no mirror either:
        // its import goes as a MIRROR_NONE pool's does, as imports_give_back already lets it. Left out here, every such retired
        // pool kept its import, pinned system memory the driver counts as the GPU's shared memory, for the rest of the session;
        // the more of them the fuller VRAM was when they were refused
        if ((p.mstate == Pool::MIRROR_NONE || p.mstate == Pool::MIRROR_REFUSED) && !p.inherit_pending &&
            p.retired_value <= mem_completed &&
            p.last_value <= mem_completed && retired_give_back::due(mode, idle, idle_ms, floor_ms, want > 0)) {
            dead_imports.push_back({p.buffer, p.memory, std::max(mem_rec_value, p.last_value), p.lo, p.hi - p.lo, std::move(p.pieces)});
            dead_import_bytes += p.hi - p.lo;
            p.pieces.clear();
            p.buffer = VK_NULL_HANDLE, p.memory = VK_NULL_HANDLE, p.address = 0;
            pools_gen++;
            want -= std::min(want, p.hi - p.lo);   // (the short wait ends once the low watermark's worth is queued)
            continue;
        }
        retired_alive++, retired_bytes += p.hi - p.lo;
    }
    retired_compact();   // (ReLink d2c3497)
    static uint64_t logged_epoch;
    if (mirror_epoch - logged_epoch >= 1200) {
        logged_epoch = mirror_epoch;
        logf("vk: retired pools: %zu walked, %zu set aside (RX_VK_RETIRED_COMPACT=0: none)", retired_pools.size(), retired_done.size());
        uint64_t live_bytes = 0;   // (only this line reads it: every live pool walked for it at every part, before)
        // (longshot #3438) and of the live ones, those no game pool overlaps any more and those unbound 600+ submissions
        size_t outside_n = 0, idle_n = 0;
        uint64_t outside_bytes = 0, idle_bytes = 0;
        for (auto& [lo, p] : imported) {
            live_bytes += p.hi - p.lo;
            if (!GuestPool::overlapping(guest_pools, p.lo, p.hi)) outside_n++, outside_bytes += p.hi - p.lo;
            if (mem_rec_value - std::min(mem_rec_value, p.last_value) >= 600) idle_n++, idle_bytes += p.hi - p.lo;
        }
        logf("vk: imports: %zu live (%llu MB), %zu retired still imported (%llu MB), %llu retired given back (%llu MB); outside "
             "every game pool %zu (%llu MB); unbound 600+ submissions %zu (%llu MB)",
             imported.size(), (unsigned long long)(live_bytes >> 20), retired_alive, (unsigned long long)(retired_bytes >> 20),
             (unsigned long long)st_retired_imports_freed, (unsigned long long)(st_retired_import_bytes_freed >> 20), outside_n,
             (unsigned long long)(outside_bytes >> 20), idle_n, (unsigned long long)(idle_bytes >> 20));
        if (import_census::on() && import_census::buf_bits && import_census::tex_bits) {   // (IC1)
            uint64_t buf = 0, tex_only = 0, neither = 0, pools_no_buf = 0, bytes_no_buf = 0;
            for (auto& [lo2, p] : imported) {
                uint64_t pb = 0;
                for (uint64_t b = p.lo >> import_census::kShift; b < ((p.hi + 0xffff) >> import_census::kShift) && b < import_census::kBlocks; b++) {
                    if (import_census::test(import_census::buf_bits, b)) buf++, pb++;
                    else if (import_census::test(import_census::tex_bits, b)) tex_only++;
                    else neither++;
                }
                if (!pb) pools_no_buf++, bytes_no_buf += p.hi - p.lo;
            }
            const uint64_t blk = 1ull << import_census::kShift;
            logf("vk: import census: of the %llu MB imported, %llu MB ever bound as buffers, %llu MB only read as textures' sources, "
                 "%llu MB neither; %llu imports (%llu MB) with no buffer binding at all (RX_VK_IMPORT_CENSUS=0: off)",
                 (unsigned long long)(live_bytes >> 20), (unsigned long long)((buf * blk) >> 20), (unsigned long long)((tex_only * blk) >> 20),
                 (unsigned long long)((neither * blk) >> 20), (unsigned long long)pools_no_buf, (unsigned long long)(bytes_no_buf >> 20));
        }
    }
}
void mirror_free(Pool& p) {
    p.was_mirrored = true;
    {   // (the table back to guest memory, for a pool still in use only: a retired one's range is another pool's now, and its
        // address there sent the foliage culling into freed memory, a device lost)
        const auto live = imported.find(p.lo);
        if (live != imported.end() && &live->second == &p) guest_pages_set(p.lo, p.hi, p.address);
    }
    const uint64_t size = mirror_size(p);
    if (p.sparse) {   // (its buffer, then its blocks' memory: sparse_reap. A released block's is in dead_blocks already)
        dead_sparse.push_back({p.mirror, std::max(mem_rec_value, p.last_value), {}, sparse_tl_value.load(std::memory_order_relaxed)});
        for (VmaAllocation& a : p.blocks)
            if (a) dead_sparse.back().blocks.push_back(a), a = nullptr;
        for (VmaAllocation& a : p.released)   // (given back, still bound: freed with the buffer, after it)
            if (a) dead_sparse.back().blocks.push_back(a), a = nullptr;
        for (DeadBlock& d : dead_blocks)   // (and their entries never read this Pool again: a pool with no mirror can be evicted)
            if (d.pool == &p) d.pool = nullptr;
        std::erase(sparse_wanted, &p);
        p.sparse = false, p.any_wanted = false;
        p.blocks.clear(), p.has.clear(), p.wanted.clear(), p.refill.clear(), p.block_dead_since.clear();
        p.released.clear(), p.release_gen.clear(), p.last_bound.clear();
        p.resident_bytes = 0;
    } else {
        dead_mirrors.push_back({p.mirror, p.mirror_alloc, std::max(mem_rec_value, p.last_value)});
    }
    shadow_free(p);
    p.mirror = VK_NULL_HANDLE, p.mirror_alloc = nullptr, p.mirror_address = 0;
    mirror_bytes -= std::min(mirror_bytes, size);
    st_mirror_bytes_freed += size;
    st_mirrors_freed++;
    p.mstate = Pool::MIRROR_NONE;
    pools_gen++;   // (a parallel replay thread's pool cache: looked up again)
}
void mirrors_give_back(uint64_t want_bytes) {   // (pools_mu held)
    static const bool keep = env_on("RX_VK_MIRROR_KEEP");   // (A/B: mirrors kept, as before)
    if (keep) return;
    // (the mirrors still given back, why, and what the GPU did to them: the first 200, to see which went before a picture fault)
    static int logged_frees = 0;
    const auto told = [](const Pool& p, const char* why) {
        if (logged_frees++ < 200)
            logf("vk: mirror of pool %#llx (%llu MB) given back: %s, %llu submissions since its sync%s%s", (unsigned long long)p.lo,
                 (unsigned long long)((p.hi - p.lo) >> 20), why, (unsigned long long)(mirror_epoch - p.synced_epoch),
                 p.gpu_only ? ", GPU-only data" : "", p.gpu_written ? ", GPU-written" : "");
    };
    for (auto& nh : retired_pools) {
        Pool& p = nh.mapped();
        // (EvilOOT: kept while the pool that took it in has not made its mirror, for 600 submissions at most)
        if (p.inherit_pending && mirror_epoch - p.retired_epoch > kIdleEpochs) p.inherit_pending = false, p.inherit_lost = true;
        if (p.mstate == Pool::MIRROR_ON && p.retired_value <= mem_completed && !p.inherit_pending) {
            told(p, p.inherit_lost ? "retired, not inherited in time" : "retired");
            mirror_free(p);
        }
    }
    // (longshot) not a pool the GPU wrote past what is copied back (gpu_only), nor one it wrote through a binding (gpu_written): made
    // again, its mirror came from guest memory without that, and the GPU went on from stale data. Paused 1-2 minutes in the background, the idle pools' mirrors all went,
    // and the game came back with cyan for a few seconds (RX 5500M; gone with RX_VK_MIRROR_KEEP=1). A pool refused a mirror for
    // the budget meanwhile is read in system memory, slower, not wrong
    std::vector<Pool*> idle;
    uint64_t kept_bytes = 0;
    for (auto& [lo, p] : imported)
        if (p.mstate == Pool::MIRROR_ON && mirror_epoch - p.synced_epoch > kIdleEpochs && p.last_value <= mem_completed) {
            if (p.gpu_only || p.gpu_written) kept_bytes += p.hi - p.lo;
            else idle.push_back(&p);
        }
    std::sort(idle.begin(), idle.end(), [](const Pool* a, const Pool* b) { return a->synced_epoch < b->synced_epoch; });
    for (Pool* p : idle) {
        const bool long_idle = mirror_epoch - p->synced_epoch > kLongIdle;
        if (long_idle || mirror_bytes + want_bytes > mirror_budget()) told(*p, long_idle ? "idle" : "idle, for room"), mirror_free(*p);
    }
    static int64_t logged_at;
    if (st_mirrors_freed / 16 != logged_at) {
        logged_at = st_mirrors_freed / 16;
        logf("vk: %lld mirrors given back (%llu MB in all); %llu MB of mirrors now, %llu MB of them idle and kept for what the GPU "
             "wrote there alone", (long long)st_mirrors_freed, (unsigned long long)(st_mirror_bytes_freed >> 20),
             (unsigned long long)(mirror_bytes >> 20), (unsigned long long)(kept_bytes >> 20));
    }
}

// ---- imports given back under pressure. The driver pins every imported pool and counts it in the system heap
// the GPU reaches, whose budget is about half the PC's RAM (7.5 GB of 16, 15.4 GB of 32): imports were kept for the session,
// the heap went past its budget (7758 of 7503 MB on an RTX 3060 with 16 GB) and new imports failed with
// VK_ERROR_OUT_OF_DEVICE_MEMORY: terrain left out, load zones stuck; on 32 GB+ Linux PCs (where the budget is 12 GB or more
// and this valve was off) 200+ idle unmirrored pools piled up over a two-hour session (7.4 GB live), bloating every amdgpu
// submit's buffer list and the submit-time capture scan. Past RX_VK_IMPORT_HIGH percent (85) of the effective budget the pools
// bound least lately give their imports back down to RX_VK_IMPORT_LOW percent (75): only pools without a mirror, not bound for
// kImportIdle submissions and done on the GPU. Under a 12 GB heap budget (16 GB PCs and the Steam Deck) the effective budget is
// the heap's own, as before; at 12 GB and above it is capped at 4500 MB by default (RX_VK_IMPORT_CAP_MB=<MB> sets another cap,
// and RX_VK_IMPORT_CAP_MB=0 turns the >= 12 GB cap off; setting RX_VK_IMPORT_HIGH or RX_VK_IMPORT_LOW explicitly without
// RX_VK_IMPORT_CAP_MB uses the full heap budget instead of the 4500 MB cap). They leave the table as a retired pool does (the
// page table's entries 0, the caches emptied) and are imported again at their next binding; their memory is freed once
// everything recorded until now is done. On by default on Linux and on Windows NVIDIA; off by default on Windows AMD and Intel.
// RX_VK_IMPORT_HIGH=0: off, =85: on anywhere against the full budget. (Caveat: last_value counts bindings, not shaders
// reaching a pool through the page table; a pool only reached that way would read zeros until it is bound again. Not seen in
// play: the pools given back were long unbound.) ----
bool system_heap_usage(uint64_t* used, uint64_t* budget);   // (vk_vma.cpp)
std::deque<std::map<uint64_t, Pool>::node_type> evicted_pools;
uint64_t evicted_import_bytes = 0;
int64_t st_imports_evicted = 0;
uint64_t st_import_bytes_evicted = 0;
constexpr uint64_t kImportIdle = 600;

/// An import out of the table, to be freed once the GPU is past this recording, or (wait) after the wait retired imports have
/// where they wait (imports_give_back): its page-table entries 0 in this recording's uploads, its memory still counted as
/// imported (memory_guest_imported) until it is freed (pools_mu held)
void import_evict(std::map<uint64_t, Pool>::iterator it, bool wait) {
    Pool& p = it->second;
    guest_pages_set(p.lo, p.hi, 0);
    // (this submission's recording is being made: freed once it is done. A held submission resumed records an older value than
    // the newest, but no signal passes a held submission's value before it is recorded (finish_recording signals only as far
    // as no older submission is unfinished), so the GPU at this value has run these uploads, the page table's 0s among them)
    p.retired_value = mem_rec_value;
    if (wait) p.retired_value = ~0ull, p.retired_ms = import_now_ms();   // (AMD, Intel on Windows: after the wait, below)
    evicted_import_bytes += p.hi - p.lo;
    evicted_pools.push_back(imported_take(it));
}
/// After imports left the table: the bindings' caches and the capture's ranges forget them (pools_mu held)
void imports_table_changed() {
    pools_gen++;
    last_pool = nullptr;
    std::fill(std::begin(pool_cache), std::end(pool_cache), nullptr);
    if (mirror_on()) publish_cap_ranges();
}
// (longshot #3438, import_dead.h) The imports no game pool covers any more, given back by import_evict once import_dead's wait
// is over (600 submissions, or 60 under memory pressure): unmirrored only, GPU past its last binding, replay past dead_pushed.
// RX_VK_DEAD_IMPORTS=0: off
int64_t st_dead_imports = 0;
uint64_t st_dead_import_bytes = 0;
/// The memory pressure that shortens the waits of imports given back: PS5 direct-memory pressure, system-heap pressure, or Linux
/// RAM hold shortfall (pools_mu held)
bool imports_pressed() {
#ifdef __PROSPERO__
    if (hos_ps5_mem_emergency() || hos_ps5_direct_room() < ps5_tex_reserve() + (256ull << 20)) return true;
#endif
    return import_heap_pressed || linux_pressure_shortfall() != 0;
}
void imports_dead_give_back() {   // (pools_mu held)
    static const bool on = [] {
        const char* v = getenv("RX_VK_DEAD_IMPORTS");
        return !v || !env_value_off(v);
    }();
    static uint64_t calls = 0;
    const retired_give_back::Mode mode = retired_mode();
    if (!on || mode == retired_give_back::Mode::KEEP || ++calls % 16) return;
    if (guest_pools.empty()) return;   // (no pool table from the host: nothing can be told outside it)
    const uint64_t handed = vk_values_handed();
    const bool pressed = imports_pressed();
    const uint64_t rec = std::max(mem_rec_value, mem_rec_high);
    std::vector<std::map<uint64_t, Pool>::iterator> victims;
    for (auto it = imported.begin(); it != imported.end(); ++it) {
        Pool& p = it->second;
        if ((p.mstate != Pool::MIRROR_NONE && p.mstate != Pool::MIRROR_REFUSED) || GuestPool::overlapping(guest_pools, p.lo, p.hi)) {
            p.dead_value = 0;
            continue;
        }
        if (!p.dead_value) {
            p.dead_value = std::max<uint64_t>(rec, 1), p.dead_pushed = handed;
            continue;
        }
        if (import_dead::due(p.dead_value, p.dead_pushed, rec, mem_replayed, p.last_value, mem_completed, pressed)) victims.push_back(it);
    }
    if (victims.empty()) return;
    const bool wait = mode == retired_give_back::Mode::GRACE;
    uint64_t bytes = 0;
    for (auto it : victims) bytes += it->second.hi - it->second.lo, import_evict(it, wait);
    imports_table_changed();
    st_dead_imports += (int64_t)victims.size(), st_dead_import_bytes += bytes;
    static int logged;
    if (logged++ < 40 || logged % 64 == 0)
        logf("vk: %zu imports outside every game pool given back (%llu MB)%s; %lld (%llu MB) in all (RX_VK_DEAD_IMPORTS)",
             victims.size(), (unsigned long long)(bytes >> 20), pressed ? " under memory pressure" : "", (long long)st_dead_imports,
             (unsigned long long)(st_dead_import_bytes >> 20));
}
void imports_give_back() {   // (pools_mu held)
    while (!evicted_pools.empty() && evicted_pools.front().mapped().retired_value <= mem_completed) {
        Pool& p = evicted_pools.front().mapped();
        evicted_import_bytes -= std::min(evicted_import_bytes, p.hi - p.lo);
        destroy_import_buffer(p.buffer);
        vkFreeMemory(dev.device, p.memory, nullptr);
        for (VkDeviceMemory m : p.pieces) vkFreeMemory(dev.device, m, nullptr);   // (a pool imported as several dma-bufs)
        evicted_pools.pop_front();
    }
    // (longshot) Default by OS and vendor: on off Windows, and on Windows NVIDIA (below); off on Windows AMD and Intel (device
    // losses on Intel Arc and AMD right after imports went back, issues 17, 309 and 571): RX_VK_IMPORT_HIGH=85 turns it on
    // there. Retired imports have their own valve at the same watermarks (retired_imports_give_back), on by default on Windows
    // AMD and Intel whatever the budget: that one frees pools nothing uses any more, this one pools still live that have been idle
    static const char* env_high = getenv("RX_VK_IMPORT_HIGH");
    static const char* env_low = getenv("RX_VK_IMPORT_LOW");
    static const int cap_mb = env_int("RX_VK_IMPORT_CAP_MB", -1);
    // (longshot, 11-13) On on Windows NVIDIA too now. Off there, the live pools only grew: 8 to 150 imports, 0.1 to 2.3 GB, over
    // four areas on an RTX card (none given back), the process's working set with them. On Windows AMD and Intel it stays off by
    // default until it has been run there. The device losses it was turned off for came, as the retired pools' did, right after
    // the memory went back on AMD's and Intel's Windows drivers; those pools are given back after a wait there (retired_mode
    // GRACE) without them, so where RX_VK_IMPORT_HIGH turns this valve on there, the pools it takes wait the same way: held, the
    // table already off them, until RX_VK_RETIRE_SECS (30) have passed since, and only then queued for the GPU (retired_value).
    // What waits is counted as given back, so the valve does not take more for the same bytes. RX_VK_IMPORT_HIGH=0: off
#ifdef _WIN32
    static const int high_default = dev.props.vendorID == 0x10DE ? 85 : 0;
#else
    static const int high_default = 85;
#endif
    static const int high = std::clamp(env_int("RX_VK_IMPORT_HIGH", high_default), 0, 100);
    static const int low = std::clamp(env_int("RX_VK_IMPORT_LOW", 75), 10, 95);
    // (longshot #3438, import_dead.h) With RX_VK_KEEP_RETIRED=1 they wait too; under pressure the wait shortens to floor_ms
    const bool grace = retired_mode() != retired_give_back::Mode::AT_ONCE;
    if (grace) {
        static const uint64_t wait_ms = (uint64_t)std::max(1, env_int("RX_VK_RETIRE_SECS", 30)) * 1000;
        static const uint64_t floor_ms = (uint64_t)std::max(0, env_int("RX_VK_RETIRE_MIN_SECS", 2)) * 1000;
        const int64_t now = import_now_ms();
        const bool pressed = imports_pressed();
        for (auto& nh : evicted_pools) {
            Pool& p = nh.mapped();
            if (p.retired_value == ~0ull && retired_give_back::due(retired_give_back::Mode::GRACE,
                                                                   (uint64_t)std::max<int64_t>(0, now - p.retired_ms), wait_ms,
                                                                   floor_ms, pressed))
                p.retired_value = mem_rec_value;   // (its wait is over)
        }
    }
    const uint64_t evicted_going = grace ? evicted_import_bytes : 0;
    static uint64_t calls = 0;
    if (high <= 0 || ++calls % 16) return;   // (the driver asked every 16 submissions)
    // (2026-12-02, IMPORT_EVICT_FIX) Never evict live world buffer imports while the game's pause/panel menu is open:
    // 80.log showed 101-133 ms menu-exit hitches from re-importing 0x48b361000 (213 MB) & 0x57ba00000 (80 MB) right after
    // sitting in the start menu!
    if (hos_oot_menu_pages()) return;   // (MC1: the save files' lists opened from the pause menu too)
    uint64_t used = 0, budget = 0, want = 0, linux_want = 0;
    bool for_linux = false;
    uint64_t idle_need = kImportIdle;
    bool ps5_direct_mode = false;
    uint64_t ps5_room = 0, ps5_line = 0;
#ifdef __PROSPERO__
    // (2026-12-02, IMPORT_EVICT_FIX) On PS5, system_heap_usage() always reported "64 of 64 MB" (100% full!) once VMA
    // textures filled ps5_render_budget(), even with 1,200-2,400 MB free direct RAM — causing an infinite eviction loop
    // (1,777 active buffer pools / 10.7 GB evicted & re-imported in 80.log on turns and menu exits!). Gate PS5 live-import
    // eviction on real hos_ps5_direct_room() < pressure_line (default ps5_tex_reserve() = 768 MB) and 6000 non-menu submits.
    // RX_VK_IMPORT_PS5_FIX=0: old system_heap_usage() behavior; RX_VK_IMPORT_PRESSURE_MB=<MB>: override threshold (0: off).
    static const bool ps5_fix = !getenv("RX_VK_IMPORT_PS5_FIX") || env_on("RX_VK_IMPORT_PS5_FIX");
    if (ps5_fix) {
        ps5_direct_mode = true;
        static const uint64_t p_line = getenv("RX_VK_IMPORT_PRESSURE_MB")
                                           ? (uint64_t)std::max(0, atoi(getenv("RX_VK_IMPORT_PRESSURE_MB"))) << 20
                                           : ps5_tex_reserve();
        ps5_line = p_line;
        static const bool logged_ps5 = [&] {
            logf("vk: PS5 live-import eviction gated on free direct RAM < %llu MB (idle > 6000 play submits, paused in menus; "
                 "RX_VK_IMPORT_PS5_FIX=0: old)", (unsigned long long)(p_line >> 20));
            return true;
        }();
        (void)logged_ps5;
        if (!p_line) return;
        ps5_room = hos_ps5_direct_room();
        if (ps5_room >= p_line) return;
        want = std::min<uint64_t>(p_line - ps5_room, 64ull << 20);
        idle_need = 6000;
    }
#endif
    if (!ps5_direct_mode) {
        if (!system_heap_usage(&used, &budget)) return;
        const uint64_t cap = retired_give_back::live_budget(budget, (env_high && *env_high) || (env_low && *env_low), cap_mb);
        static const bool logged_cfg = [&] {
            if (!cap)
                logf("vk: imports given back past %d%% of a %llu MB system heap budget: off (RX_VK_IMPORT_CAP_MB=0)", high,
                     (unsigned long long)(budget >> 20));
            else if (cap < budget)
                logf("vk: imports given back past %d%% of a %llu MB cap (%llu MB system heap budget): on", high,
                     (unsigned long long)(cap >> 20), (unsigned long long)(budget >> 20));
            else
                logf("vk: imports given back past %d%% of a %llu MB system heap budget: on", high, (unsigned long long)(budget >> 20));
            return true;
        }();
        (void)logged_cfg;
        if (retired_mode() != retired_give_back::Mode::GRACE) import_heap_pressed = retired_give_back::want(used, cap, high, low) > 0;
        if (retired_mode() == retired_give_back::Mode::GRACE) used = retired_give_back::settled(used, dead_import_bytes);
        used = retired_give_back::settled(used, evicted_going);
        want = retired_give_back::want(used, cap, high, low);
    }
    uint64_t over_seq = 0;
    static uint64_t last_over_seq = 0, episode_deepest = 0, episode_given = 0;
    if (const uint64_t over = linux_pressure_shortfall(&over_seq)) {
        if (over_seq != last_over_seq) {
            last_over_seq = over_seq;
            cap_free_trim(32ull << 20);
            episode_deepest = std::max(episode_deepest, over);
            linux_want = linux_pressure::episode_want(linux_pressure::import_want(over, dead_import_bytes + evicted_import_bytes),
                                                      episode_deepest, episode_given);
        }
    } else {
        episode_deepest = episode_given = 0;
    }
    for_linux = linux_want > want;
    const uint64_t want_bytes = std::max(want, linux_want);
    if (!want_bytes) return;
    std::vector<std::map<uint64_t, Pool>::iterator> idle;
    for (auto it = imported.begin(); it != imported.end(); ++it) {
        const Pool& p = it->second;
        if ((p.mstate == Pool::MIRROR_NONE || p.mstate == Pool::MIRROR_REFUSED) && p.last_value <= mem_completed &&
            mem_play_value > p.last_play + idle_need)
            idle.push_back(it);
    }
    std::sort(idle.begin(), idle.end(), [](auto a, auto b) { return a->second.last_play < b->second.last_play; });
    uint64_t freed = 0;
    int n = 0;
    for (auto it : idle) {
        if (freed >= want_bytes) break;
        freed += it->second.hi - it->second.lo;
        n++;
        import_evict(it, grace);
    }
    if (for_linux) episode_given += freed - std::min(freed, want);
    if (!n) {
        static int logged_none;
        if (logged_none++ < 8) {
            if (for_linux)
                logf("vk: memory pressure on Linux: no idle import to give back for %llu MB (%zu imported)",
                     (unsigned long long)(linux_want >> 20), imported.size());
            else
                logf("vk: system heap %llu of %llu MB: no idle import to give back (%zu imported)", (unsigned long long)(used >> 20),
                     (unsigned long long)(budget >> 20), imported.size());
        }
        return;
    }
    imports_table_changed();
    st_imports_evicted += n, st_import_bytes_evicted += freed;
    if (for_linux) {
        static int logged_linux;
        if (logged_linux++ < 8 || logged_linux % 16 == 0)
            logf("vk: memory pressure on Linux: %d idle imports given back (%llu MB of %llu MB asked; %llu MB in this episode, "
                 "deepest shortfall %llu MB); %lld (%llu MB) in all (RX_VK_AVAIL_RESERVE_MB, RX_VK_COMMIT_RESERVE_MB)",
                 n, (unsigned long long)(freed >> 20), (unsigned long long)(linux_want >> 20),
                 (unsigned long long)(episode_given >> 20), (unsigned long long)(episode_deepest >> 20),
                 (long long)st_imports_evicted, (unsigned long long)(st_import_bytes_evicted >> 20));
    } else if (ps5_direct_mode) {
        static int logged_ps5;
        if (logged_ps5++ < 40 || logged_ps5 % 64 == 0)
            logf("vk: PS5 direct room %llu MB (< %llu MB): %d idle imports given back (%llu MB); %lld (%llu MB) in all",
                 (unsigned long long)(ps5_room >> 20), (unsigned long long)(ps5_line >> 20), n,
                 (unsigned long long)(freed >> 20), (long long)st_imports_evicted, (unsigned long long)(st_import_bytes_evicted >> 20));
    } else {
        static int logged;
        if (logged++ < 40 || logged % 64 == 0)
            logf("vk: system heap %llu of %llu MB: %d idle imports given back (%llu MB); %lld (%llu MB) in all",
                 (unsigned long long)(used >> 20), (unsigned long long)(budget >> 20), n, (unsigned long long)(freed >> 20),
                 (long long)st_imports_evicted, (unsigned long long)(st_import_bytes_evicted >> 20));
    }
}

// ---- (longshot) an import trimmed back to the game's live pools (mirror_trim.h) ----
// Every 64 submissions, while VRAM is short: the mirrored import that has been mostly outside every game pool the longest
// (mirror_trim::wait) is retired, and each of its live parts imported again on its own, with a mirror wanted at once: made in
// this same submission's uploads (memory_begin_submission, right after), each takes what the GPU wrote from the old mirror
// (mirror_make's inherit, as for a pool made again larger), and the page table points at the new mirrors before anything is
// recorded. One import a call: each new part is an import in the driver, on the replay thread. Nothing is done unless the new
// mirrors fit the budget beside the old one and the mirrors already wanted, which come first. The old one goes once every part
// has its own mirror and the GPU is done with it (trims_settle). RX_VK_MIRROR_TRIM=0 (or off, false, no): off
int64_t st_trims = 0;
uint64_t st_trim_bytes = 0;
int trims_waiting = 0;   // (retired by a trim, their mirror still wanted by a part without its own: trims_settle)
bool mirrors_trim() {   // (pools_mu held; true when one was trimmed: its parts are in mirror_wanted)
    static const bool on = [] {
        const char* v = getenv("RX_VK_MIRROR_TRIM");
        return !v || !env_value_off(v);   // (on unless set off: the switches' one rule, longshot_env.h)
    }();
    const uint64_t chunk = import_chunk();
    if (!on || !chunk || mirror_epoch % 64 || par_active.load(std::memory_order_relaxed)) return false;
    uint64_t used = 0, allowed = 0;
    const bool pressed = vram_usage(&used, &allowed) && mirror_trim::pressed(used, allowed);
    Pool* pick = nullptr;
    std::vector<mirror_trim::Range> parts, pick_parts;
    for (auto& [lo, p] : imported) {
        const unsigned trims = mirror_trim::counted(p.trims, mirror_epoch - p.trim_epoch);
        if (!pressed || p.mstate != Pool::MIRROR_ON || !mirror_trim::wait(trims)) {
            p.dead_since = 0;
            continue;
        }
        parts = mirror_trim::live(p.lo, p.hi, chunk, mirror_trim::kJoin, guest_pools);
        if (!mirror_trim::worth(p.hi - p.lo, parts)) {
            p.dead_since = 0;
            continue;
        }
        if (!p.dead_since) p.dead_since = mirror_epoch;
        if (mirror_epoch - p.dead_since < mirror_trim::wait(trims)) continue;
        if (!pick || p.dead_since < pick->dead_since) pick = &p, pick_parts = parts;
    }
    if (!pick) return false;
    const uint64_t kept = mirror_trim::bytes(pick_parts), size = pick->hi - pick->lo;
    // (no room for both yet, beside the mirrors already wanted, which mirror_make takes first: looked at again in 64 submissions.
    // Nor while RX_VK_MIRROR_TIGHT's rule refuses every mirror: the parts would get none)
    uint64_t wanted = 0;
    for (const Pool* w : mirror_wanted) wanted += w->hi - w->lo;
    static const bool tight_rule = env_on("RX_VK_MIRROR_TIGHT");
    if (mirror_bytes + wanted + kept > mirror_budget() || (tight_rule && used > allowed / 100 * 90)) return false;
    std::vector<Pool> made;
    for (const mirror_trim::Range& r : pick_parts) {   // (all of them first: one that fails leaves everything as it was)
        Pool np;
        if (!import_pool(r.lo, r.hi, np)) {
            for (Pool& m : made) {
                destroy_import_buffer(m.buffer);
                vkFreeMemory(dev.device, m.memory, nullptr);
                for (VkDeviceMemory piece : m.pieces) vkFreeMemory(dev.device, piece, nullptr);
            }
            pick->dead_since = mirror_epoch;   // (not again for a while)
            return false;
        }
        made.push_back(std::move(np));
    }
    const uint64_t olo = pick->lo, ohi = pick->hi, waited = mirror_epoch - pick->dead_since;
    const bool gpu_only = pick->gpu_only, gpu_written = pick->gpu_written;
    const uint8_t trims = (uint8_t)(mirror_trim::counted(pick->trims, mirror_epoch - pick->trim_epoch) + 1);
    retire_pool(imported.find(olo));   // (the page table's entries of its range 0, its shadow freed, its mirror kept to inherit)
    retired_pools.back().mapped().trimmed = true;
    trims_waiting++;
    for (Pool& m : made) {
        m.gpu_only = gpu_only, m.gpu_written = gpu_written, m.trims = trims, m.trim_epoch = mirror_epoch;
        auto it = imported_add(m);
        guest_pages_set(it->second.lo, it->second.hi, it->second.address);
        it->second.mstate = Pool::MIRROR_WANTED;
        mirror_wanted.push_back(&it->second);
    }
    st_trims++, st_trim_bytes += size - kept;
    static int logged;
    if (logged++ < 40 || st_trims % 64 == 0)
        logf("vk: pool %#llx..%#llx (%llu MB) trimmed to its %zu live part(s), %llu MB: the rest outside every game pool for %llu "
             "submissions (%lld trims, %llu MB in all; RX_VK_MIRROR_TRIM=0: off)", (unsigned long long)olo, (unsigned long long)ohi,
             (unsigned long long)(size >> 20), made.size(), (unsigned long long)(kept >> 20), (unsigned long long)waited,
             (long long)st_trims, (unsigned long long)(st_trim_bytes >> 20));
    return true;
}

// (pools_mu held, after the submission's mirrors are made) A trimmed import's old mirror waits to be inherited until every pool
// over its range has a mirror of its own. A part refused one (the budget, RX_VK_MIRROR_TIGHT, an allocation that failed) points
// at its import meanwhile; when its mirror is made later, mirror_make still copies in what the GPU wrote there from the old
// mirror, as for a pool made again larger. Let go at once, what the GPU wrote in that part and nowhere else was lost. A part
// refused for a failed allocation is tried again at its next binding while the old mirror waits. kIdleEpochs still bounds the
// wait (mirrors_give_back: inherit_lost)
void trims_settle() {
    if (!trims_waiting) return;
    for (auto& nh : retired_pools) {
        Pool& r = nh.mapped();
        if (!r.trimmed) continue;
        bool all = true;
        if (r.inherit_pending && r.mstate == Pool::MIRROR_ON) {
            auto it = imported.lower_bound(r.lo);
            if (it != imported.begin() && std::prev(it)->second.hi > r.lo) --it;
            for (; it != imported.end() && it->first < r.hi; ++it) {
                Pool& q = it->second;
                if (q.hi <= r.lo || q.mstate == Pool::MIRROR_ON) continue;
                all = false;
                if (q.mstate == Pool::MIRROR_REFUSED && q.hi - q.lo <= (1ull << 30)) q.mstate = Pool::MIRROR_NONE;
            }
        }
        if (!all) {
            static int logged;
            if (logged++ < 16)
                logf("vk: trimmed pool %#llx..%#llx: its mirror kept, a live part has none of its own yet", (unsigned long long)r.lo,
                     (unsigned long long)r.hi);
            continue;
        }
        r.trimmed = false, r.inherit_pending = false;   // (every part has its share, or the wait is over: it goes as any retired one)
        trims_waiting--;
    }
}

void memory_begin_submission() {
    std::lock_guard lk(pools_mu);
    reap_mirrors();
    sparse_reap();   // (longshot, RX_VK_MIRROR_SPARSE: released blocks and freed sparse mirrors the GPU is past)
    retired_imports_give_back();
    mirror_epoch++;
    mirror_upload = true;
    mirror_synced.clear();
    writebacks.clear();
    imports_dead_give_back();   // (before the valve: what it queues counts as given back there, evicted_going)
    imports_give_back();
    if (tex_capture_on()) publish_tex_spans(texture_frame_no());
    if (!mirror_on()) return;
    mirrors_trim();
    {
        uint64_t want = 0;
        for (Pool* p : mirror_wanted) want += p->hi - p->lo;
        if (mirror_epoch % 64 == 0 || mirror_bytes + want > mirror_budget()) mirrors_give_back(want);
    }
    if (mirror_sparse_on()) {   // (longshot, RX_VK_MIRROR_SPARSE: blocks the game's pools left go, blocks bindings wanted come)
        if (mirror_epoch % 64 == 0) sparse_release();
        static uint64_t pools_seen = 0;   // (the game's pools changed: blocks a new one is in get memory before any work reaches them)
        if (const uint64_t g = guest_pools_gen.load(std::memory_order_relaxed); g != pools_seen) pools_seen = g, sparse_want_live();
        if (!sparse_wanted.empty()) {
            std::vector<Pool*> grow;
            grow.swap(sparse_wanted);
            std::erase_if(grow, [](Pool* p) {
                const auto live = imported.find(p->lo);
                if (live == imported.end() || &live->second != p || !p->sparse || p->mstate != Pool::MIRROR_ON) {
                    p->any_wanted = false;
                    if (p->sparse) std::fill(p->wanted.begin(), p->wanted.end(), 0), p->refill.clear();
                    return true;
                }
                return false;
            });
            sparse_grow_all(grow);
        }
        static uint64_t logged_epoch;
        if (mirror_epoch - logged_epoch >= 1200) {
            logged_epoch = mirror_epoch;
            uint64_t whole = 0, held = 0;
            size_t n = 0;
            for (auto& [lo, p] : imported)
                if (p.sparse && p.mstate == Pool::MIRROR_ON) n++, whole += p.hi - p.lo, held += p.resident_bytes;
            logf("vk: sparse mirrors: %zu, %llu MB with memory of %llu MB (%llu MB spared); blocks given memory later %lld, given back "
                 "%lld; bindings served from guest memory meanwhile %lld (%lld reaching blocks with memory too), from the mirror past every game pool %lld; "
                 "%lld binds (%.1f ms); %lld made whole for want of memory",
                 n, (unsigned long long)(held >> 20), (unsigned long long)(whole >> 20),
                 (unsigned long long)((whole - std::min(whole, held)) >> 20), (long long)st_sparse_grown, (long long)st_sparse_released,
                 (long long)st_sparse_in_place, (long long)st_sparse_mixed, (long long)st_sparse_past, (long long)st_sparse_binds, st_sparse_bind_ms, (long long)st_sparse_refused);
        }
    }
    if (mirror_wanted.empty()) {
        trims_settle();   // (a part's mirror made at its binding since)
        return;
    }
    for (Pool* p : mirror_wanted) mirror_make(*p);
    trims_settle();   // (the old mirror waits for no more only once every part has its own)
    mirror_wanted.clear();
    publish_cap_ranges();
    static uint64_t logged_at;
    if (mirror_bytes >> 28 != logged_at) {
        logged_at = mirror_bytes >> 28;
        logf("vk: %lld pools mirrored in VRAM (%llu MB)", (long long)st_mirrors, (unsigned long long)(mirror_bytes >> 20));
    }
}

/// (longshot) Before a command buffer's parallel segments: every mirrored pool synced once, into the replay thread's
/// recording, ahead of all of them. Workers record out of order, so a pool a later segment bound first was synced in
/// that segment's upload, which runs after the earlier segments' work, and put the CPU's pages back over what the GPU
/// had just written in them (one frame of wrong lighting or exposure: 5x the flashes of serial replay). A segment
/// finds its pools synced now (synced_epoch, sync_seg 0). RX_VK_NO_PRESYNC=1: as before
void memory_sync_mirrors_before_segments() {
    static const bool off = env_on("RX_VK_NO_PRESYNC");
    if (off || !mirror_on() || !mirror_upload) return;
    std::lock_guard lk(pools_mu);
    for (auto& kv : imported) {
        Pool& p = kv.second;
        if (p.mstate != Pool::MIRROR_ON || p.synced_epoch == mirror_epoch) continue;
        mirror_sync(p);
        p.sync_seg = 0;
    }
}

/// A pool's mirror made, filled in the recording's upload command buffer: all of it, then the pages a capture holds
/// as they were at their submit (pools_mu held). False over the budget (tried again when next bound, as mirrors are
/// given back) or over 1 GB (never)
bool mirror_make(Pool& pool) {
    Pool* p = &pool;
    {
        const uint64_t n = p->hi - p->lo;
        // (longshot: RX_VK_MIRROR_TIGHT=1, none while VRAM is 90% full. Off: 8 GB cards sit there all the time, and without their mirrors
        // the GPU read game memory over PCIe)
        static const bool tight_rule = env_on("RX_VK_MIRROR_TIGHT");
        uint64_t used = 0, allowed = 0;
        const bool tight = tight_rule && vram_usage(&used, &allowed) && allowed && used > allowed / 100 * 90;
        // (longshot, RX_VK_MIRROR_SPARSE) memory only for the blocks a game pool is in: what it takes is theirs
        VkBuffer sparse_buf = VK_NULL_HANDLE;
        VkMemoryRequirements sparse_req{};
        std::vector<uint8_t> live;
        uint64_t take = n;
        if (mirror_sparse_on() && n <= (1ull << 30) && create_sparse_buffer(n, kUsage, sparse_buf, sparse_req)) {
            live = sparse_req.alignment ? sparse_mirror::live_blocks(p->lo, p->hi, sparse_req.alignment, guest_pools.begin(),
                                                                     guest_pools.end())
                                        : std::vector<uint8_t>{};
            if (live.empty()) {
                destroy_sparse_buffer(sparse_buf);
                sparse_buf = VK_NULL_HANDLE;
            } else {
                take = (uint64_t)std::count(live.begin(), live.end(), (uint8_t)1) * sparse_req.alignment;
            }
        }
        if (mirror_bytes + take > mirror_budget() || n > (1ull << 30) || tight) {
            if (sparse_buf) destroy_sparse_buffer(sparse_buf);
            p->mstate = n > (1ull << 30) ? Pool::MIRROR_REFUSED : Pool::MIRROR_NONE;
            static int logged;
            if (logged++ < 8)
                logf("vk: pool %#llx (%llu MB, its mirror %llu MB) stays in system memory: the mirrors have %llu MB of %llu",
                     (unsigned long long)p->lo, (unsigned long long)(n >> 20), (unsigned long long)(take >> 20),
                     (unsigned long long)(mirror_bytes >> 20),
                     (unsigned long long)(mirror_budget() >> 20));
            return false;
        }
        if (sparse_buf && !sparse_fill(*p, sparse_buf, sparse_req, live)) {
            destroy_sparse_buffer(sparse_buf);   // (a whole one instead, as before, if the budget has room for it)
            sparse_buf = VK_NULL_HANDLE;
            st_sparse_refused++;
            if (mirror_bytes + n > mirror_budget()) {
                p->mstate = Pool::MIRROR_NONE;
                return false;
            }
        }
        if (!sparse_buf && !create_device_buffer(n, kUsage, p->mirror, p->mirror_alloc)) {
            p->mstate = Pool::MIRROR_REFUSED;
            return false;
        }
        {   // (longshot) the page table points at the mirror: what the GPU wrote is there, and guest memory has it only after the write-back
            const uint64_t ma = buffer_address(p->mirror);
            p->mirror_address = ma;   // (BDA1)
            if (p->sparse)
                sparse_table(*p, ma, 0, p->has.size());   // (and at guest memory where a block has no memory)
            else
                guest_pages_set(p->lo, p->hi, ma);
            if (env_on("RX_VK_LOG_ADDR"))
                logf("vk: addr mirror %#llx..%#llx at gpu %#llx..%#llx%s", (unsigned long long)p->lo, (unsigned long long)p->hi,
                     (unsigned long long)ma, (unsigned long long)(ma + n), p->sparse ? " (sparse)" : "");
        }
        {
            GprofSpan gp(upload_command_buffer(), "mmake copy (a whole pool -> its new mirror)");
            if (p->sparse) {   // (the blocks with memory)
                std::vector<VkBufferCopy> parts;
                const uint64_t b = sparse_block(*p);
                sparse_mirror::runs(p->has.size(), [&](size_t i) { return p->has[i]; }, true, [&](size_t first, size_t count) {
                    const uint64_t at = (uint64_t)first * b, end = std::min(n, (uint64_t)(first + count) * b);
                    if (end > at) parts.push_back({at, at, end - at}), gp.bytes += end - at;
                });
                note_in_place_read();
                if (!parts.empty())
                    vkCmdCopyBuffer(upload_command_buffer(), p->buffer, p->mirror, (uint32_t)parts.size(), parts.data());
            } else {
                const VkBufferCopy all{0, 0, n};
                gp.bytes = n;
                note_in_place_read();
                vkCmdCopyBuffer(upload_command_buffer(), p->buffer, p->mirror, 1, &all);   // (all of it, at this generation)
            }
        }
        {   // (EvilOOT) then the mirrors of the pools it took in, over their part: what the GPU wrote there and only there
            // (retire_pool). The captures' pages go over it after, as before: the CPU's newer writes win
            bool barrier_done = false;
            int inherited = 0;
            for (auto& nh : retired_pools) {
                Pool& r = nh.mapped();
                if (!r.inherit_pending || r.mstate != Pool::MIRROR_ON || !r.mirror || r.hi <= p->lo || r.lo >= p->hi) continue;
                if (!barrier_done) {   // (after the full copy, and after the shaders of earlier submissions wrote the old mirror)
                    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                    mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
                    mb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                    mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
                    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                    di.memoryBarrierCount = 1, di.pMemoryBarriers = &mb;
                    vkCmdPipelineBarrier2(upload_command_buffer(), &di);
                    barrier_done = true;
                }
                const uint64_t a = std::max(r.lo, p->lo), b = std::min(r.hi, p->hi);
                // (only the pages not stamped since its last sync: one the CPU wrote after it has the game's newer data in the
                // copy of guest memory above, and the old mirror's over it counted as synced, stale for good (mirror_inherit.h).
                // As mirror_sync, a page a shader wrote through a bare entry keeps the mirror's copy (RX_VK_PROTECT_BARE=1).
                // Synced in this submission: the whole part. Its synced_gen is raised only at the submission's end
                // (memory_end_submission), so what the GPU wrote in this submission's earlier segments (RX_VK_PARALLEL) is
                // stamped above it, and guest memory has that only after the write-back; the CPU's writes were collected
                // before the sync. RX_VK_INHERIT_ALL=1: the whole part always, as before)
                static const bool inherit_all = env_on("RX_VK_INHERIT_ALL");
                std::vector<VkBufferCopy> parts;
                uint64_t from_guest = 0;
                const uint32_t synced = r.synced_gen;
                if (inherit_all || r.synced_epoch == mirror_epoch)
                    parts.push_back({a - r.lo, a - p->lo, b - a});
                else
                    from_guest = mirror_inherit::runs(a, b, r.lo, p->lo, kPageShift, kRegionPages,
                                                      [&](uint64_t region) { return region_gen[region] <= synced; },
                                                      [&](uint64_t page) {
                                                          return page_gen(page) <= synced ||
                                                                 (protect_bare_on() && prot_page_since(page, synced));
                                                      },
                                                      [&](uint64_t src, uint64_t dst, uint64_t size) { parts.push_back({src, dst, size}); });
                if (!parts.empty() && (p->sparse || r.sparse)) {
                    // (sparse: only between blocks with memory on both sides. One with none in the retired mirror read 0, over
                    // what guest memory gave the new one: its truth is guest memory, where its page table pointed. One with none
                    // in the new mirror was lost anyway)
                    std::vector<sparse_mirror::Copy> in, out;
                    for (const VkBufferCopy& c : parts) in.push_back({c.srcOffset, c.dstOffset, c.size});
                    const uint64_t b = p->sparse ? sparse_block(*p) : sparse_block(r);
                    out = sparse_mirror::clip(
                        in, b,
                        [&](uint64_t s) { return !r.sparse || (s / sparse_block(r) < r.has.size() && block_has(r, (size_t)(s / sparse_block(r)))); },
                        [&](uint64_t d) { return !p->sparse || (d / sparse_block(*p) < p->has.size() && block_has(*p, (size_t)(d / sparse_block(*p)))); });
                    if (!r.refill.empty()) {   // (a binding wrote there in guest memory and the refill never came: guest memory is newer)
                        std::vector<std::pair<uint64_t, uint64_t>> pending;
                        for (const auto& [o, l] : r.refill) pending.push_back({o, o + l});
                        out = sparse_mirror::cut_src(out, pending);
                    }
                    parts.clear();
                    for (const sparse_mirror::Copy& c : out) parts.push_back({c.src, c.dst, c.size});
                }
                if (!parts.empty())
                    vkCmdCopyBuffer(upload_command_buffer(), r.mirror, p->mirror, (uint32_t)parts.size(), parts.data());
                if (from_guest) {
                    static int told;
                    if (told++ < 40)
                        logf("vk: pool %#llx..%#llx: %llu KB the CPU wrote since retired pool %#llx's last sync kept from guest memory, "
                             "not its mirror", (unsigned long long)p->lo, (unsigned long long)p->hi, (unsigned long long)(from_guest >> 10),
                             (unsigned long long)r.lo);
                }
                if (!r.trimmed) r.inherit_pending = false;   // (a trimmed one: each of its live parts' pools takes its own, mirrors_trim)
                r.retired_value = std::max(r.retired_value, mem_rec_value);   // (in use by this upload until it is done)
                inherited++;
            }
            if (inherited) {
                static int logged;
                if (logged++ < 16)
                    logf("vk: pool %#llx..%#llx: mirror made with the GPU's contents of %d retired pool(s)", (unsigned long long)p->lo,
                         (unsigned long long)p->hi, inherited);
            }
        }
        {   // (then the pages a capture holds as they were at their submit: guest memory is the game's frame ahead)
            std::map<VkBuffer, std::vector<VkBufferCopy>> over;
            cap_pages_over(*p, p->lo, p->hi, over);
            if (!over.empty()) {
                late_fix_emit();   // (the late pages' fix, before the copies out of a capture's buffer below)
                VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};   // (after the full copy)
                mb.srcStageMask = mb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                mb.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                di.memoryBarrierCount = 1;
                di.pMemoryBarriers = &mb;
                vkCmdPipelineBarrier2(upload_command_buffer(), &di);
                for (const auto& [buf, rs] : over)
                    vkCmdCopyBuffer(upload_command_buffer(), buf, p->mirror, (uint32_t)rs.size(), rs.data());
            }
        }
        p->mstate = Pool::MIRROR_ON;
        pools_gen.fetch_add(1, std::memory_order_relaxed);   // (the binding's buffer changes: guest memory, then this mirror)
        p->synced_gen = gen_now;
        p->synced_epoch = mirror_epoch;
        p->sync_seg = texture_segment();
        mirror_synced.push_back(p);
        mirror_bytes += mirror_size(*p);
        st_mirrors++;
        st_sync_bytes += (int64_t)mirror_size(*p);
    }
    return true;
}

namespace {
/// The pages of guest [lo, hi) (inside p) a capture holds as they were at their submit, as copies into p's mirror by the
/// capture's buffer; a sparse mirror's blocks with no memory left out
void cap_pages_over(Pool& p, uint64_t lo, uint64_t hi, std::map<VkBuffer, std::vector<VkBufferCopy>>& over) {
    for (uint64_t page = lo >> kPageShift; page < (hi + 4095) >> kPageShift; page++) {
        const CapEntry e = cap_entry(page);
        if (!e.gen || e.gen != page_gen(page)) continue;
        auto b = cap_bufs.find(e.gen);
        if (b == cap_bufs.end()) continue;
        const uint64_t ga = std::max(page << kPageShift, lo), gb = std::min((page + 1) << kPageShift, hi);
        if (gb <= ga) continue;
        if (p.sparse) {
            const uint64_t blk = (ga - p.lo) / sparse_block(p);
            if (blk >= p.has.size() || !block_has(p, (size_t)blk)) continue;
        }
        over[b->second.buffer].push_back({(uint64_t)e.slot * 4096 + (ga - (page << kPageShift)), ga - p.lo, gb - ga});
        b->second.last_use = std::max(b->second.last_use, mem_rec_value);
    }
}

/// The blocks wanted in these sparse mirrors get memory, filled as mirror_make fills a mirror: guest memory, then the
/// captured pages over, and the page table points at them; and the ranges a binding wrote in guest memory where the blocks
/// had memory (refill) are copied in again. At a submission's start (pools_mu held): the recordings before it are done
/// with guest memory by the fill (full_barrier), and none of this one's work has run. Every mirror's binds in one call: a
/// sparse bind waits for the queue (~5 ms). A block given back whose memory is not freed yet takes it back, still bound
void sparse_grow_all(const std::vector<Pool*>& pools) {
    struct Got { Pool* p; std::vector<size_t> blocks; std::vector<VkSparseMemoryBind> binds; };
    std::vector<Got> gots;
    uint64_t taking = 0;
    bool short_of_memory = false;
    for (Pool* pp : pools) {
        Pool& p = *pp;
        p.any_wanted = false;
        Got g{&p, {}, {}};
        const uint64_t b = sparse_block(p);
        for (size_t i = 0; i < p.wanted.size(); i++) {
            if (!p.wanted[i]) continue;
            p.wanted[i] = 0;
            if (p.blocks[i]) continue;
            if (p.released[i]) {   // (given back since, its memory not freed yet: still bound, taken back as it is, with no bind)
                p.blocks[i] = p.released[i];
                p.released[i] = nullptr;
                ++p.release_gen[i];   // (its dead_blocks entry no longer acts)
                g.blocks.push_back(i);
                taking += b;
                continue;
            }
            VkDeviceMemory m = VK_NULL_HANDLE;
            uint64_t off = 0;
            if (short_of_memory || mirror_bytes + taking + b > mirror_budget() ||
                !alloc_sparse_block(sparse_req_of(p), p.blocks[i], m, off)) {
                short_of_memory = true;   // (the rest stay in guest memory, read there, and are wanted again when bound)
                p.blocks[i] = nullptr;
                continue;
            }
            const uint64_t at = (uint64_t)i * b;
            g.binds.push_back({at, std::min(b, p.sparse_size - at), m, off, 0});
            g.blocks.push_back(i);
            taking += b;
        }
        if (!g.blocks.empty() || !p.refill.empty()) gots.push_back(std::move(g));
    }
    if (short_of_memory) {
        static int logged;
        if (logged++ < 8)
            logf("vk: sparse mirrors: no memory for more blocks (the mirrors have %llu MB of %llu)", (unsigned long long)(mirror_bytes >> 20),
                 (unsigned long long)(mirror_budget() >> 20));
    }
    if (gots.empty()) return;
    {   // (every mirror's new blocks bound at once)
        std::vector<VkSparseBufferMemoryBindInfo> infos;
        for (Got& g : gots)
            if (!g.binds.empty()) infos.push_back({g.p->mirror, (uint32_t)g.binds.size(), g.binds.data()});
        if (!infos.empty() && !sparse_bind_infos(infos)) {   // (none bound: their new memory back, those blocks left in guest memory)
            for (Got& g : gots)
                for (const VkSparseMemoryBind& bd : g.binds) {
                    const size_t i = (size_t)(bd.resourceOffset / sparse_block(*g.p));
                    free_sparse_block(g.p->blocks[i]);
                    g.p->blocks[i] = nullptr;
                    std::erase(g.blocks, i);
                }
        }
    }
    VkCommandBuffer up = upload_command_buffer();
    full_barrier(up, "barrier (sparse fill: after the work before it wrote guest memory)");
    for (Got& g : gots) {
        Pool& p = *g.p;
        const uint64_t b = sparse_block(p), n = p.hi - p.lo;
        std::sort(g.blocks.begin(), g.blocks.end());
        for (size_t i : g.blocks) block_has_set(p, i, true);
        std::vector<std::pair<uint64_t, uint64_t>> ranges;   // (offsets: the new blocks whole, and the refills)
        for (size_t i : g.blocks) ranges.push_back({(uint64_t)i * b, (uint64_t)i * b + b});
        for (const auto& [off, len] : p.refill) ranges.push_back({off, off + len});
        p.refill.clear();
        std::sort(ranges.begin(), ranges.end());
        std::vector<VkBufferCopy> fill;
        for (const auto& [a, e] : ranges) {   // (only where the mirror has memory: a refill may run into a block with none)
            for (uint64_t at = a; at < std::min(e, n);) {
                const uint64_t blk = at / b, end = std::min({e, n, (blk + 1) * b});
                if (blk < p.has.size() && block_has(p, (size_t)blk)) {
                    if (!fill.empty() && fill.back().srcOffset + fill.back().size >= at)
                        fill.back().size = std::max(fill.back().srcOffset + fill.back().size, end) - fill.back().srcOffset;
                    else
                        fill.push_back({at, at, end - at});
                }
                at = end;
            }
        }
        if (!fill.empty()) {
            {
                GprofSpan gp(up, "sparse fill (guest memory -> a mirror's new blocks)");
                for (const VkBufferCopy& c : fill) gp.bytes += c.size;
                note_in_place_read();
                vkCmdCopyBuffer(up, p.buffer, p.mirror, (uint32_t)fill.size(), fill.data());
            }
            // (guest memory had those pages while the GPU's pointers wrote there: the write-back diff's shadow knew none of that)
            for (const VkBufferCopy& c : fill) shadow_forget(p, c.dstOffset, c.size);
            std::map<VkBuffer, std::vector<VkBufferCopy>> over;
            for (const VkBufferCopy& c : fill) cap_pages_over(p, p.lo + c.dstOffset, p.lo + c.dstOffset + c.size, over);
            if (!over.empty()) {
                late_fix_emit();   // (the late pages' fix, before the copies out of a capture's buffer below: as mirror_make)
                VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};   // (after the fill)
                mb.srcStageMask = mb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                mb.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                di.memoryBarrierCount = 1;
                di.pMemoryBarriers = &mb;
                vkCmdPipelineBarrier2(up, &di);
                for (const auto& [buf, rs] : over) vkCmdCopyBuffer(up, buf, p.mirror, (uint32_t)rs.size(), rs.data());
            }
        }
        const VkDeviceAddress ma = buffer_address(p.mirror);
        for (size_t i : g.blocks) sparse_table(p, ma, i, i + 1);
        p.resident_bytes += g.blocks.size() * b;
        mirror_bytes += g.blocks.size() * b;
        st_sparse_grown += (int64_t)g.blocks.size();
    }
    pools_gen.fetch_add(1, std::memory_order_relaxed);
}

/// Every live sparse mirror's blocks that one of the game's pools reaches and that have no memory: wanted, so that they get
/// it at this submission's start, before any work reaches them (the game made a pool there since; pools_mu held)
void sparse_want_live() {
    for (auto& [lo, p] : imported) {
        if (!p.sparse || p.mstate != Pool::MIRROR_ON || !p.mirror) continue;
        const std::vector<uint8_t> live = sparse_mirror::live_blocks(p.lo, p.hi, sparse_block(p), guest_pools.begin(), guest_pools.end());
        bool any = false;
        for (size_t i = 0; i < live.size() && i < p.blocks.size(); i++)
            if (live[i] && !p.blocks[i]) p.wanted[i] = 1, any = true;
        if (any && !p.any_wanted) p.any_wanted = true, sparse_wanted.push_back(&p);
    }
}

/// Blocks of live sparse mirrors that every game pool has left, and none has come back to for kSparseIdleEpochs submissions:
/// back to guest memory in the page table now, their memory given back once the GPU is past what may have reached them
/// (sparse_reap). The game frees short-lived pools and makes them again at the same addresses: given back the first time
/// none was seen there, ~28,000 blocks a Castle Town to field run were wanted again at once, ~900 binds and 1.8 s of the
/// replay's time in them. pools_mu held
constexpr uint64_t kSparseIdleEpochs = 600;
void sparse_release() {
    for (auto& [lo, p] : imported) {
        if (!p.sparse || p.mstate != Pool::MIRROR_ON || !p.mirror) continue;
        const uint64_t b = sparse_block(p);
        const std::vector<uint8_t> live = sparse_mirror::live_blocks(p.lo, p.hi, b, guest_pools.begin(), guest_pools.end());
        size_t released = 0;
        for (size_t i = 0; i < p.blocks.size(); i++) {
            if (!p.blocks[i] || (i < live.size() && live[i]) || p.wanted[i] || mirror_epoch - last_bound_of(p, i) < kSparseIdleEpochs) {
                p.block_dead_since[i] = 0;
                continue;
            }
            if (!p.block_dead_since[i]) p.block_dead_since[i] = mirror_epoch;
            if (mirror_epoch - p.block_dead_since[i] < kSparseIdleEpochs) continue;
            p.block_dead_since[i] = 0;
            block_has_set(p, i, false);
            const uint64_t a = p.lo + (uint64_t)i * b, e = std::min(p.hi, a + b);
            if (e > a) guest_pages_set(a, e, p.address + (a - p.lo));
            p.released[i] = p.blocks[i];
            dead_blocks.push_back({p.mirror, &p, i, p.blocks[i], std::max(mem_rec_value, p.last_value), ++p.release_gen[i]});
            p.blocks[i] = nullptr;
            p.resident_bytes -= std::min(p.resident_bytes, b);
            mirror_bytes -= std::min(mirror_bytes, b);
            released++;
        }
        if (released) {
            st_sparse_released += (int64_t)released;
            pools_gen.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

/// Released blocks the GPU is past: unbound from their mirror (if it is still alive and the block got no new memory since)
/// and their memory freed. pools_mu held
void sparse_reap() {
    std::map<VkBuffer, std::vector<VkSparseMemoryBind>> unbind;
    std::vector<VmaAllocation> frees;
    while (!dead_blocks.empty() && dead_blocks.front().value <= mem_completed) {
        const DeadBlock d = dead_blocks.front();
        dead_blocks.pop_front();
        // (no pool: its mirror was freed and took the memory along; taken back or given back again since: not this entry's)
        if (!d.pool || d.index >= d.pool->released.size() || d.pool->released[d.index] != d.alloc || d.pool->release_gen[d.index] != d.gen)
            continue;
        d.pool->released[d.index] = nullptr;
        if (sparse_live.count(d.buffer) && d.pool->mirror == d.buffer) {
            const uint64_t b = sparse_block(*d.pool), at = (uint64_t)d.index * b;
            unbind[d.buffer].push_back({at, std::min(b, d.pool->sparse_size - at), VK_NULL_HANDLE, 0, 0});
        }
        frees.push_back(d.alloc);
    }
    uint64_t unbound = 0;
    if (!unbind.empty()) {   // (every mirror's in one call)
        std::vector<VkSparseBufferMemoryBindInfo> infos;
        for (auto& [buf, binds] : unbind) infos.push_back({buf, (uint32_t)binds.size(), binds.data()});
        sparse_bind_infos(infos, &unbound);
    }
    // (the memory goes once the unbind is done on the GPU; the latest bind's value covers memory a destroyed buffer let go too)
    if (!frees.empty()) sparse_frees.push_back({unbound ? unbound : sparse_tl_value.load(std::memory_order_relaxed), std::move(frees)});
    const uint64_t done = sparse_tl_done();
    while (!sparse_frees.empty() && sparse_frees.front().first <= done) {
        for (VmaAllocation a : sparse_frees.front().second) free_sparse_block(a);
        sparse_frees.pop_front();
    }
    while (!dead_sparse.empty() && dead_sparse.front().value <= mem_completed && dead_sparse.front().binds <= done) {   // (freed mirrors, as reap_mirrors, once their binds are done)
        sparse_live.erase(dead_sparse.front().buffer);
        destroy_sparse_buffer(dead_sparse.front().buffer);
        for (VmaAllocation a : dead_sparse.front().blocks) free_sparse_block(a);
        dead_sparse.pop_front();
    }
}
} // namespace

// ---- the write-back's diff (longshot, 2026-11-09) ----
// A mirrored pool's write-back copied every written run whole from the mirror to guest memory: ~69 MB a frame in Hyrule Field
// (an i7-14700K and an RTX 5070 Ti), 4.4 ms of the GPU's ~13, at the end of the frame's last submission, which the pages of the
// next capture wait for (the capture's write-back wait above). The runs are the written bindings' whole ranges: ~82% of what
// they copied was zeros, and of the rest little changed from one frame to the next. Now a pool written back keeps a shadow in
// VRAM, what guest memory holds there as far as it is known, page by page. A compute pass (shaders/wb_diff.comp) copies the
// words of a run that differ from the shadow, into guest memory and the shadow both; a page the CPU wrote since (the captures'
// pages and the replay's own words, shadow_written) is read from guest memory into the shadow first. Guest memory comes out as
// with the whole copy, or, for words the GPU left as they were and the CPU wrote since, with the CPU's words, as on the console:
// the pass only ever writes fewer words than the copy did. The pass takes ~0.7 ms there, the GPU's frame went from ~13.1 to
// ~9.2 ms, and running there the game went from ~53.9 to ~57.9 fps with 4x frame interpolation (from ~55.2 to ~58.7 without).
// (Word by word it was far slower than the copies: the GPU's writes to system memory went at ~1 GB/s; a subgroup's whole span
// written at once goes at the copies' speed or better.)
// RX_VK_WB_DIFF=0: the whole copies, as before. RX_VK_WB_SHADOW_MB: the shadows' VRAM at most (default 1/8 of it)
// What it rests on: a shadow page it knows equals guest memory. So every CPU write of guest memory reaches shadow_written before
// the next write-back reads the list: the captures' pages (capture_make), every page the collection finds (memory_collect_written:
// all of the game's writes with RX_VK_CAPTURE=0), and the replay's own writes, through guest_cpu_write / guest_cpu_wrote: the
// in-stream clears of the counters the game's conditions read, the copies, clears and updates done on the CPU, the textures
// written back into their memory, WriteTexels, the report words (memory_cpu_owned). One the shadows never heard of left the
// CPU's value in guest memory where the whole copy wrote the GPU's, whenever the GPU's result equalled the shadow's old word:
// a counter cleared in the stream and counted to last frame's value again stayed cleared, and what it switched stayed off
// (PR 1109's review). The 600-submit line counts the pages each kind of report made the shadows read again.
// The GPU's own writes of guest memory past the mirror do the same: a written binding given the pool's guest buffer
// (gpu_buffer_bind outside a recording's uploads), and a whole copy in place of the pass, forget the shadow's pages (shadow_forget).
std::mutex shadow_written_mu;
std::vector<uint32_t> shadow_written_pages;   // (guest pages the CPU wrote: unknown to the shadows at the next write-back)
std::vector<uint32_t> shadow_written_collected_list;   // (the same, of the collection: memory_collect_written)
std::vector<uint32_t> shadow_written_by_replay;   // (the same, of the replay's own CPU writes: guest_cpu_wrote)
bool shadow_written_all = false;              // (more than those lists hold: every page unknown at the next write-back)
int64_t st_wbd_known_game = 0, st_wbd_known_collected = 0, st_wbd_known_replay = 0;   // (pages the shadows knew when reported)
struct DeadShadow {
    VkBuffer buffer;
    VmaAllocation alloc;
    uint64_t value;
};
std::deque<DeadShadow> dead_shadows;
uint64_t shadow_bytes = 0;
int64_t st_wbd_runs = 0, st_wbd_bytes = 0, st_wbd_fill_pages = 0;
bool wb_diff_on() {
    // (longshot) On by default again (v2.0.11). v2.0.9 turned it off with the presents' own queue after the device lost on an RTX 4090
    // with NVIDIA's 621 driver (issue 1161); the reporter's A/B then put that on the present queue (black screen with it alone), and the
    // write-back diff alone ran there and on drivers 615 and 621 for others: ~20% fps (an RTX 3080 laptop went 40 -> 25 fps without
    // it). RX_VK_WB_DIFF=0: off
    // (integrated GPUs too: an Ally X's hard reboots stopped with v2.0.8 and came back with v2.0.9's off, issue 997: the whole copies
    // are long submissions there. Its shadows are the system's RAM on them, so at most 512 MB: shadow_room)
    static const bool on = !getenv("RX_VK_WB_DIFF") || atoi(getenv("RX_VK_WB_DIFF")) != 0;
    return on;
}
void shadow_free(Pool& p) {   // (pools_mu held: destroyed once the submissions so far are done)
    if (!p.shadow) return;
    dead_shadows.push_back({p.shadow, p.shadow_alloc, std::max(mem_rec_value, p.last_value)});
    shadow_bytes -= p.hi - p.lo;
    p.shadow = VK_NULL_HANDLE, p.shadow_alloc = nullptr, p.shadow_address = 0;
    p.shadow_known.clear();
}
void shadows_reap() {
    while (!dead_shadows.empty() && dead_shadows.front().value <= mem_completed) {
        destroy_buffer(dead_shadows.front().buffer, dead_shadows.front().alloc);
        dead_shadows.pop_front();
    }
}
// (longshot) The shadows' two rules read what is really allocated (the driver's count less the free space inside VMA's blocks,
// as the texture budget's 90% rule does: vram_pressure.h), not the count alone. By the count alone they went at 95% and
// came back only under 85%. On a 12 GB card the texture cache fills VRAM to 93-98% of what the driver allows within minutes
// of play, gigabytes of it free space inside the blocks that evicting cannot give back, so the shadows went (272-448 MB) and
// never returned: the write-backs were whole copies again for the rest of the session. In a player's log (RTX 4070 SUPER,
// 2560 x 1440, 10,462 of 10,732 MB used, 3.5 GB of it free inside the blocks) "the shadows given back" is where 58 fps
// became 26. Here, on v2.0.11's code with 9.8 GB allowed, five minutes across Hyrule Field, two runs each: 56.6 and 58.8 fps
// with 32 and 8 of 120 two-second windows under 55 fps before, 59.8 and 59.6 fps with 1 and 2 after; the GPU's frame
// 11.7-12.0 -> 9.8-10.1 ms, the capture's wait in a frame 2.1-2.4 -> 1.1 ms. (The free space is of no use to the shadows
// themselves, which are allocations of their own: they are made only under the textures' lines. vram_pressure.h)
// RX_VK_SHADOW_RAW=1: by the count alone, as before
bool shadow_rules_raw() {
    static const bool v = env_on("RX_VK_SHADOW_RAW");
    return v;
}
bool shadow_room(uint64_t n) {   // (the shadows' budget, and room in VRAM: the textures and the mirrors come first)
    static const uint64_t cap = [] {
        if (const char* e = getenv("RX_VK_WB_SHADOW_MB")) return (uint64_t)atoll(e) << 20;
        uint64_t used = 0, allowed = 0;
        const uint64_t eighth = vram_usage(&used, &allowed) && allowed ? allowed / 8 : (uint64_t)512 << 20;   // (unsigned long on Linux)
        // (an integrated GPU's VRAM is the system's RAM: 512 MB at most there)
        return dev.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? std::min<uint64_t>(eighth, (uint64_t)512 << 20) : eighth;
    }();
    if (shadow_bytes + n > cap) return false;
    uint64_t used = 0, allowed = 0, block_free = 0;
    if (!vram_usage(&used, &allowed, &block_free) || !allowed) return true;
    if (shadow_rules_raw()) return used + n <= allowed / 100 * 85;
    return vram_pressure::shadow_fits(n, used, allowed, block_free);
}
bool shadow_make(Pool& p) {
    const uint64_t n = p.hi - p.lo;
    if (!p.mirror || !shadow_room(n)) return false;
    if (!create_device_buffer(n, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, p.shadow, p.shadow_alloc))
        return false;
    VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    da.buffer = p.shadow;
    p.shadow_address = vkGetBufferDeviceAddress(dev.device, &da);
    p.shadow_known.assign((size_t)((n >> kPageShift) + 63) / 64, 0);
    shadow_bytes += n;
    static int logged;
    if (logged++ < 16)
        logf("vk: write-back diff: a shadow for pool %#llx (%llu MB; %llu MB of shadows)", (unsigned long long)p.lo,
             (unsigned long long)(n >> 20), (unsigned long long)(shadow_bytes >> 20));
    return true;
}
// (pools_mu held) every 120 write-back submissions: every shadow given back while VRAM is really 95% full, or the driver's count
// at 99%, and the shadows of the pools that had one made again once there is room. A pool's own write-backs may each stay under
// the 256 KB a shadow is first made at, for good after a scene change, so waiting for one never gave it its shadow back: in a
// player's log (issue 2238) 48 of 352 MB stayed whole copies for the rest of the session while the others were made again.
void shadows_check_room() {
    static int64_t n;
    if (++n % 120) return;
    bool wanted = false;
    for (const auto& [lo, p] : imported) wanted = wanted || (p.shadow_wanted && !p.shadow && p.mirror);
    if (!shadow_bytes && !wanted) return;
    uint64_t used = 0, allowed = 0, block_free = 0;
    if (!vram_usage(&used, &allowed, &block_free) || !allowed) return;
    if (!(shadow_rules_raw() ? used > allowed / 100 * 95 : vram_pressure::shadows_go(used, allowed, block_free))) {
        int made = 0, tries = 0;
        uint64_t made_bytes = 0;   // (what this check made, not what all the shadows are)
        for (auto& [lo, p] : imported) {
            if (!p.mirror || p.shadow || !p.shadow_wanted) continue;   // (mirror_free'd: cannot be made again, not a try)
            const uint64_t n = p.hi - p.lo;
            if (!shadow_room(n)) continue;   // (too big to fit now, or past the budget: no attempt, a later check has room)
            if (tries++ == 8) break;         // (hard cap on attempts per check: each is an allocation of the pool's whole size)
            if (shadow_make(p)) made++, made_bytes += n;
        }
        static int logged;
        if (made && logged++ < 8)
            logf("vk: write-back diff: %d shadows made again (%llu MB)", made, (unsigned long long)(made_bytes >> 20));
        return;
    }
    if (!shadow_bytes) return;
    const uint64_t had = shadow_bytes;
    for (auto& [lo, p] : imported) shadow_free(p);
    for (auto& nh : retired_pools) shadow_free(nh.mapped());
    static int logged;
    if (logged++ < 8)
        logf("vk: write-back diff: VRAM %llu of %llu MB: the shadows given back (%llu MB)", (unsigned long long)(used >> 20),
             (unsigned long long)(allowed >> 20), (unsigned long long)(had >> 20));
}
// (pools_mu held) a range of the pool (offsets) unknown to its shadow again
void shadow_forget(Pool& p, uint64_t at, uint64_t len) {
    if (!p.shadow || !len) return;
    for (uint64_t pg = at >> kPageShift; pg <= (at + len - 1) >> kPageShift; pg++) p.shadow_known[pg >> 6] &= ~(1ull << (pg & 63));
}
// (pools_mu held) the pages written since: unknown to their pools' shadows
void shadows_forget_written() {
    static thread_local std::vector<uint32_t> game, collected, replay;
    bool all;
    {
        std::lock_guard lk(shadow_written_mu);
        game.clear(), collected.clear(), replay.clear();
        game.swap(shadow_written_pages);
        collected.swap(shadow_written_collected_list);
        replay.swap(shadow_written_by_replay);
        all = shadow_written_all, shadow_written_all = false;
    }
    if (all)   // (written for a long while with no write-back to read the list: nothing of guest memory is known)
        for (auto& [lo, pool] : imported)
            if (pool.shadow) std::fill(pool.shadow_known.begin(), pool.shadow_known.end(), 0ull);
    shadow_forgotten_last.clear(), shadow_forgotten_all = all;
    if (!shadow_bytes) return;
    // (in this order, each page counted under the first that reports it: the collection's and the replay's counts are what the
    // captures alone would have left known)
    for (int which = 0; which < 3; which++) {
        std::vector<uint32_t>& pages = which == 0 ? game : which == 1 ? collected : replay;
        int64_t& known = which == 0 ? st_wbd_known_game : which == 1 ? st_wbd_known_collected : st_wbd_known_replay;
        if (pages.empty()) continue;
        // (as the lists were built, not sorted: a page's bit is cleared and counted the same wherever it stands in its list. The
        // pool found for a page is kept for the pages after it, and a capture or a collection reports its pages in ascending
        // order, so the pools are looked up once a run of pages, not once a page. Sorting each list at every part's end for
        // that alone was 0.36 ms a frame of the render thread in Castle Town's market)
        Pool* p = nullptr;
        for (uint32_t pg : pages) {
            const uint64_t a = (uint64_t)pg << kPageShift;
            if (!p || a < p->lo || a >= p->hi) {
                p = nullptr;
                auto it = imported.upper_bound(a);
                if (it == imported.begin()) continue;
                --it;
                if (a < it->second.hi) p = &it->second;
                if (!p) continue;
            }
            if (!p->shadow) continue;
            const uint64_t i = (a - p->lo) >> kPageShift;
            uint64_t& bits = p->shadow_known[i >> 6];
            if (bits & (1ull << (i & 63))) known++;
            bits &= ~(1ull << (i & 63));
        }
    }
    // (the pages the capture did not take that were written since: the replay's own writes and the collection's, for the late
    // pages' summary line: a page synced from a capture and also in these has newer words in guest memory than the shadow)
    // (in the lists' order, not sorted: shadow_synced_known walks it once for the pages it asks about)
    shadow_forgotten_last.clear();
    shadow_forgotten_last.insert(shadow_forgotten_last.end(), collected.begin(), collected.end());
    shadow_forgotten_last.insert(shadow_forgotten_last.end(), replay.begin(), replay.end());
}
// (the pass's pipeline: 24 bytes of push constants and no descriptors, its buffers by address; made once)
struct WbdPipe {
    bool tried = false;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
} wbd_pipe;
bool wbd_pipe_ready() {
    if (wbd_pipe.tried) return wbd_pipe.pipe != VK_NULL_HANDLE;
    wbd_pipe.tried = true;
    // (the pass votes across a subgroup (shaders/wb_diff.comp): a GPU without votes in compute keeps the whole copies)
    VkPhysicalDeviceSubgroupProperties sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &sg;
    vkGetPhysicalDeviceProperties2(dev.physical, &p2);
    if (!(sg.supportedOperations & VK_SUBGROUP_FEATURE_VOTE_BIT) || !(sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT)) {
        logf("vk: write-back diff off: the GPU has no subgroup votes in compute shaders");
        return false;
    }
    const VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 24};
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    li.pushConstantRangeCount = 1;
    li.pPushConstantRanges = &pr;
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreatePipelineLayout(dev.device, &li, nullptr, &wbd_pipe.layout) == VK_SUCCESS) {
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        const auto spv = BUILTIN_SPV(WB_DIFF_COMP_SPV);
        mi.codeSize = spv.size;
        mi.pCode = spv.code;
        IntelDriverGate gate;
        if (extern_guarded_shader_module(&mi, &m) == VK_SUCCESS) {
            VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            ci.stage.module = m;
            ci.stage.pName = "main";
            ci.layout = wbd_pipe.layout;
            if (extern_guarded_compute(VK_NULL_HANDLE, &ci, &wbd_pipe.pipe) != VK_SUCCESS)
                wbd_pipe.pipe = VK_NULL_HANDLE;
            vkDestroyShaderModule(dev.device, m, nullptr);
        }
    }
    const bool ok = wbd_pipe.pipe != VK_NULL_HANDLE;
    logf("vk: write-back diff %s", ok ? "on (RX_VK_WB_DIFF=0: off)" : "off: its pipeline was not made");
    return ok;
}
void shadow_written_to(std::vector<uint32_t>& list, const uint32_t* pages, int64_t n) {
    // (no mirrors: the lists are read by a write-back's diff only, shadows_forget_written, and none is ever made. They grew
    // to 8 million pages, 32 MB, before being dropped, again and again: about 1 % of the replay thread on a Steam Deck)
    if (n <= 0 || !wb_diff_on() || !mirror_on()) return;
    std::lock_guard lk(shadow_written_mu);
    if (shadow_written_pages.size() + shadow_written_collected_list.size() + shadow_written_by_replay.size() > (8u << 20)) {
        shadow_written_all = true;   // (no write-back has read them for a long while: all of them, then)
        shadow_written_pages.clear(), shadow_written_collected_list.clear(), shadow_written_by_replay.clear();
        return;
    }
    list.insert(list.end(), pages, pages + n);
}
void shadow_written(const uint32_t* pages, int64_t n) {
    shadow_written_to(shadow_written_pages, pages, n);
}
void shadow_written_collected(const uint32_t* pages, int64_t n) {
    shadow_written_to(shadow_written_collected_list, pages, n);
}
int guest_cpu_write(uint64_t gpu, const void* src, uint64_t n) {
    const int ok = host->gpu_write(gpu, src, n);
    guest_cpu_wrote(gpu, n);
    return ok;
}
void guest_cpu_wrote(uint64_t gpu, uint64_t n) {
    if (!n || !wb_diff_on() || !mirror_on()) return;   // (as shadow_written_to: nor are the pages looked up)
    uint32_t pages[64];
    int k = 0;
    for (uint64_t a = gpu & ~4095ull; a < gpu + n; a += 4096) {   // (GPU pages are mapped to guest memory page by page)
        const uint64_t g = host->gpu_guest(a);
        if (!g) continue;
        pages[k++] = (uint32_t)(g >> kPageShift);
        if (k == 64) shadow_written_to(shadow_written_by_replay, pages, k), k = 0;
    }
    if (k) shadow_written_to(shadow_written_by_replay, pages, k);
}
// A run of a pool (offsets, in whole words) as the pass's chunks, in order: the words before its first 16-byte vector, the
// vectors 64 KB at most at a time, the words after the last; emit(offset, bytes, vectors). (tests/test_wb_diff_split.py)
template <class F> void wbd_split(uint64_t at, uint64_t size, F&& emit) {
    const uint64_t end = at + size;
    const uint64_t body = std::min<uint64_t>(end, (at + 15) & ~(uint64_t)15), body_end = std::max<uint64_t>(body, end & ~(uint64_t)15);
    if (body > at) emit(at, body - at, false);
    for (uint64_t a = body; a < body_end;) {
        const uint64_t len = std::min<uint64_t>(body_end - a, 64u << 10);
        emit(a, len, true);
        a += len;
    }
    if (end > body_end) emit(body_end, end - body_end, false);
}
// (pools_mu held) the shadow-follows-sync entries of a freed shadow dropped, before shadows_reap destroys it (a shadow made
// after may have its handle: the entries would mark that one's pages known, which never had the copy)
void shadow_synced_freed() {
    if (dead_shadows.empty() || shadow_synced.empty()) return;
    std::erase_if(shadow_synced, [](const ShadowSynced& s) {
        for (const DeadShadow& d : dead_shadows)
            if (d.buffer == s.shadow) return true;
        return false;
    });
}
// (pools_mu held) the late pages' fix: a stamp block whose shadow was freed counts for none: filled again and tied to its
// pool's shadow when a late page is next found there (a new shadow may have the freed one's handle and memory, and the
// stamps were the old one's)
void late_fix_shadows_freed() {
    if (dead_shadows.empty() || stamp_blocks.empty()) return;
    for (auto& [key, b] : stamp_blocks) {
        if (!b.shadow) continue;
        for (const DeadShadow& d : dead_shadows)
            if (d.buffer == b.shadow) {
                b.shadow = VK_NULL_HANDLE, b.since = 0;
                break;
            }
    }
}
struct WbdChunk {   // (shaders/wb_diff.comp's Chunk)
    uint64_t mirror, shadow, guest;
    uint32_t count, vecs;   // (16-byte vectors when bit 0 is set, else words; bit 1: it has stamps, the late pages' fix:
                            // their address in a uint64 a chunk right after the table's chunks, which then has no observations)
};
bool wbd_observe_on() {
    static const bool on = env_on("RX_VK_WB_OBSERVE");
    return on;
}
constexpr uint64_t kWbdObserveChunks = 256u << 10; // At most 1 MiB of optional flags per table.
struct WbdObserved {
    uint64_t batches = 0, chunks = 0, changed = 0, bytes = 0, changed_bytes = 0, missing = 0, last_value = 0;
} wbd_observed;
void wbd_observe_missed(uint64_t chunks, const char* reason) {
    wbd_observed.missing += chunks;
    static unsigned said;
    if (said++ < 8) logf("vk: write-back observations unavailable: %s; ordinary write-back kept", reason);
}
// (the pass's tables, mapped, a ring: one is taken again once the submission that read it is done)
struct WbdTable {
    VkBuffer buf = VK_NULL_HANDLE;
    VmaAllocation alloc = nullptr;
    uint8_t* map = nullptr;
    VkDeviceAddress address = 0;
    uint64_t bytes = 0, value = 0;
    uint64_t observed_offset = 0;
    uint32_t observed_count = 0;
};
WbdTable wbd_tables[64];
int wbd_table_next = 0;
void wbd_observe_collect(WbdTable& t) {
    if (!t.observed_count || t.value > mem_completed) return;
    const uint64_t count = t.observed_count, offset = t.observed_offset;
    t.observed_count = 0; // Consume once, including a failed read. Never turn missing data into clean chunks.
    if (!t.value || !t.map || count > kWbdObserveChunks || offset != count * sizeof(WbdChunk) ||
        offset > t.bytes || count * sizeof(uint32_t) > t.bytes - offset ||
        !invalidate_mapped_checked(t.alloc, offset + count * sizeof(uint32_t))) {
        wbd_observe_missed(count, "result bounds or host visibility");
        return;
    }
    const auto* chunks = reinterpret_cast<const WbdChunk*>(t.map);
    const auto* flags = reinterpret_cast<const uint32_t*>(t.map + offset);
    uint64_t changed = 0, bytes = 0, changed_bytes = 0;
    for (uint64_t i = 0; i < count; ++i) {
        // (vecs 0 or 1 only: a table with the late pages' fix's stamps has no observations)
        const uint64_t size = (uint64_t)chunks[i].count * (chunks[i].vecs ? 16u : 4u);
        if (flags[i] > 1 || chunks[i].vecs > 1 || !size || size > (64u << 10)) {
            wbd_observe_missed(count, "incomplete or invalid GPU result");
            return;
        }
        bytes += size;
        if (flags[i]) ++changed, changed_bytes += size;
    }
    ++wbd_observed.batches;
    wbd_observed.chunks += count;
    wbd_observed.changed += changed;
    wbd_observed.bytes += bytes;
    wbd_observed.changed_bytes += changed_bytes; // Bytes covered by changed chunks, not exact changed-byte counts.
    wbd_observed.last_value = std::max(wbd_observed.last_value, t.value);
}
bool wbd_table_make(uint64_t bytes, WbdTable& t) {
    if (!bytes || bytes > UINT64_MAX - 65535) return false;
    const uint64_t n = std::max<uint64_t>(128u << 10, (bytes + 65535) & ~65535ull);
    void* map = nullptr;
    if (create_buffer(n, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                      true, t.buf, t.alloc, &map) && map) {
        VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        da.buffer = t.buf;
        t.address = vkGetBufferDeviceAddress(dev.device, &da);
        if (t.address) {
            t.map = (uint8_t*)map;
            t.bytes = n;
            return true;
        }
    }
    if (t.buf) destroy_buffer(t.buf, t.alloc);
    t = {};
    return false;
}
// (stamps: the bytes after the chunks that the late pages' fix's stamp addresses take; a table with them has no observations)
WbdTable* wbd_table_get(uint64_t chunk_bytes, uint64_t stamps = 0) {
    WbdTable& t = wbd_tables[wbd_table_next];
    if (t.value > mem_completed) return nullptr;   // (still read by a submission the GPU has not done)
    wbd_observe_collect(t); // Before its input table or its trailing flags can be overwritten or freed.
    if (stamps > UINT64_MAX - chunk_bytes) return nullptr;
    const uint64_t bytes = chunk_bytes + stamps;
    const uint64_t count = chunk_bytes / sizeof(WbdChunk);
    const uint64_t extra = !stamps && wbd_observe_on() && mem_rec_value && chunk_bytes % sizeof(WbdChunk) == 0 &&
                           count <= kWbdObserveChunks ? count * sizeof(uint32_t) : 0;
    const uint64_t wanted = bytes <= UINT64_MAX - extra ? bytes + extra : bytes;
    if (t.bytes < wanted) {
        WbdTable next;
        if (wbd_table_make(wanted, next)) {
            if (t.buf) destroy_buffer(t.buf, t.alloc);
            t = next;
        } else if (t.bytes < bytes) {
            // Optional growth failed. Keep an existing input table when it fits; otherwise retry the ordinary
            // size after releasing the retired old buffer, as the old growth path did.
            const bool retry = t.buf || wanted != bytes;
            if (t.buf) destroy_buffer(t.buf, t.alloc);
            t = {};
            if (!retry || !wbd_table_make(bytes, t)) return nullptr;
        }
    }
    wbd_table_next = (wbd_table_next + 1) % 64;
    t.value = mem_rec_value;
    return &t;
}
VkDeviceAddress wbd_observe_begin(WbdTable& t, uint64_t count) {
    if (!wbd_observe_on()) return 0;
    const uint64_t offset = count * sizeof(WbdChunk);
    if (!count || count > kWbdObserveChunks || !t.value || !t.map || !t.address ||
        offset > t.bytes || count * sizeof(uint32_t) > t.bytes - offset || t.address > UINT64_MAX - offset) {
        wbd_observe_missed(count, "result capacity");
        return 0;
    }
    // Sentinel detects missing stores too. Input and results share this slot's existing allocation and lifetime.
    memset(t.map + offset, 0xff, (size_t)count * sizeof(uint32_t));
    if (!flush_mapped_checked(t.alloc, offset + count * sizeof(uint32_t))) {
        wbd_observe_missed(count, "host flush");
        return 0;
    }
    t.observed_offset = offset;
    t.observed_count = (uint32_t)count;
    return t.address + offset;
}

void memory_end_submission(VkCommandBuffer cmd, uint64_t part) {
    std::lock_guard lk(pools_mu);
    late_fix_shadows_freed();
    late_fix_reap();
    late_fix_emit();   // (the late pages' fix: the stamps' new blocks filled before this write-back stamps them)
    {   // (every 600 submissions: how the mirror syncs' dirty pages were read)
        static int64_t n, l_live, l_cap;
        if (++n % 600 == 0) {
            wb_learn_report();
            if (wb_skips_log()) wb_skips_report();
            static int64_t l_old;
            logf("vk: mirror syncs (600 submits): %lld dirty pages from their submits' captures, %lld from earlier ones', "
                 "%lld from guest memory as it was at the replay; %zu captures kept; %lld pages the GPU wrote copied over "
                 "(%lld live); %lld kept for the GPU (RX_VK_PROTECT_BARE)", (long long)(st_sync_cap_pages - l_cap),
                 (long long)(st_sync_old_pages - l_old), (long long)(st_sync_live_pages - l_live), cap_bufs.size(),
                 (long long)st_sync_gpu_pages, (long long)st_sync_gpu_live, (long long)st_prot_kept.load());
            l_cap = st_sync_cap_pages, l_live = st_sync_live_pages, l_old = st_sync_old_pages;
            if (shadow_bytes || st_wbd_runs)
                logf("vk: write-back diff (600 submits): %lld runs, %.1f MB compared; %lld pages read into the shadows; %llu MB of shadows; "
                     "pages the shadows knew that the CPU wrote: %lld in captures, %lld only in the collection, %lld only by the replay itself",
                     (long long)st_wbd_runs, st_wbd_bytes / 1048576.0, (long long)st_wbd_fill_pages, (unsigned long long)(shadow_bytes >> 20),
                     (long long)st_wbd_known_game, (long long)st_wbd_known_collected, (long long)st_wbd_known_replay);
            st_wbd_runs = st_wbd_bytes = st_wbd_fill_pages = 0;
            st_wbd_known_game = st_wbd_known_collected = st_wbd_known_replay = 0;
            if (wbd_observe_on()) {
                logf("vk: write-back observations (completed since last report): %llu batches, %llu chunks, %llu changed; "
                     "%.1f MB compared, %.1f MB covered by changed chunks; %llu unavailable chunks; last completed value %llu",
                     (unsigned long long)wbd_observed.batches, (unsigned long long)wbd_observed.chunks,
                     (unsigned long long)wbd_observed.changed, wbd_observed.bytes / 1048576.0,
                     wbd_observed.changed_bytes / 1048576.0, (unsigned long long)wbd_observed.missing,
                     (unsigned long long)wbd_observed.last_value);
                wbd_observed = {};
            }
            std::vector<std::pair<int64_t, uint64_t>> top;
            for (const auto& [lo, k] : live_by_pool) top.push_back({k, lo});
            std::sort(top.rbegin(), top.rend());
            std::string s;
            for (size_t i = 0; i < top.size() && i < 8; i++) {
                const auto it = imported.find(top[i].second);
                char b[160];
                bool captured = false;
                {
                    std::lock_guard ck(cap_ranges_mu);
                    for (const auto& r : cap_ranges) captured |= top[i].second >= r.first && top[i].second < r.second;
                }
                snprintf(b, sizeof b, " %#llx (%llu MB%s, state %d): %lld;", (unsigned long long)top[i].second,
                         it != imported.end() ? (unsigned long long)((it->second.hi - it->second.lo) >> 20) : 0ull,
                         captured ? ", captured" : ", NOT captured", it != imported.end() ? (int)it->second.mstate : -1,
                         (long long)top[i].first);
                s += b;
            }
            logf("vk:   read live, by pool:%s", s.c_str());
            live_by_pool.clear();
            // (and the bindings the GPU read in guest memory itself: pools with no mirror yet, or none (state 9: bound
            // outside a recording))
            std::vector<std::pair<int64_t, uint64_t>> dtop;
            for (const auto& [lo, e] : direct_by_pool) dtop.push_back({e.first, lo});
            std::sort(dtop.rbegin(), dtop.rend());
            std::string ds;
            for (size_t i = 0; i < dtop.size() && i < 8; i++) {
                const auto it = imported.find(dtop[i].second);
                char b[160];
                snprintf(b, sizeof b, " %#llx (%llu MB, state %d): %lld binds, %.0f MB;", (unsigned long long)dtop[i].second,
                         it != imported.end() ? (unsigned long long)((it->second.hi - it->second.lo) >> 20) : 0ull,
                         direct_by_pool[dtop[i].second].second, (long long)dtop[i].first,
                         direct_bytes_by_pool[dtop[i].second] / 1048576.0);
                ds += b;
            }
            if (!dtop.empty()) {
                double all = 0;
                for (const auto& [lo, bytes] : direct_bytes_by_pool) all += (double)bytes;
                logf("vk:   bound in guest memory, by pool (the GPU reads these over PCIe; binds and the bytes of their ranges over these 600 submits, "
                     "%.1f MB in all, a range counted once a submit): %s", all / 1048576.0, ds.c_str());
            }
            direct_by_pool.clear(), direct_bytes_by_pool.clear();
        }
    }
    static const bool no_writeback = env_on("RX_VK_NO_WRITEBACK");   // (an experiment: none)
    if (no_writeback) writebacks.clear();
    if (!writebacks.empty()) {
        // per pool, the ranges merged, one copy each (mirror -> the guest's pool)
        std::sort(writebacks.begin(), writebacks.end(), [](const WriteBack& a, const WriteBack& b) {
            return a.pool != b.pool ? a.pool < b.pool : a.lo < b.lo;
        });
        GprofSpan gp(cmd, "wb copies (mirror -> guest memory, with its two barriers)");   // (RX_VK_PASS_TIMING)
        gp.items = 0;
        transfer_barrier(cmd);
        std::vector<VkBufferCopy> runs;
        // (the write-back's diff: the runs of pools with a shadow, as chunks of 64 KB at most, for one pass after the loop)
        const bool diff = wb_diff_on() && wbd_pipe_ready();
        if (diff) shadows_forget_written(), shadow_synced_freed(), shadows_reap(), shadows_check_room(), late_fix_shadows_freed(), shadow_synced_known();
        static thread_local std::vector<WbdChunk> chunks;
        struct ChunkSrc { Pool* p; uint64_t at, len; };
        static thread_local std::vector<ChunkSrc> chunk_src;   // (for the whole copy, when no table is free)
        static thread_local std::vector<uint64_t> chunk_stamps;   // (the late pages' fix: a chunk's stamps, or 0)
        bool any_stamps = false;
        static thread_local std::vector<VkBufferCopy> fills, odd;
        chunks.clear(), chunk_src.clear(), chunk_stamps.clear();
        bool filled = false;
        for (size_t i = 0; i < writebacks.size();) {
            Pool* p = writebacks[i].pool;
            runs.clear();
            for (; i < writebacks.size() && writebacks[i].pool == p; i++) {
                const WriteBack& w = writebacks[i];
                if (!runs.empty() && w.lo <= runs.back().srcOffset + runs.back().size)
                    runs.back().size = std::max(runs.back().size, w.hi - runs.back().srcOffset);
                else
                    runs.push_back({w.lo, w.lo, w.hi - w.lo});
            }
            cut_cpu_words(*p, runs);
            if (p->sparse) {   // (longshot: never from a sparse mirror's block with no memory, which reads 0. A written binding
                               // that ran past every game pool into one, served from the mirror, has its part there dropped)
                std::vector<sparse_mirror::Copy> in;
                for (const VkBufferCopy& r : runs) in.push_back({r.srcOffset, r.dstOffset, r.size});
                const auto has = [&](uint64_t o) { return o / sparse_block(*p) < p->has.size() && block_has(*p, (size_t)(o / sparse_block(*p))); };
                const std::vector<sparse_mirror::Copy> out = sparse_mirror::clip(in, sparse_block(*p), has, has);
                uint64_t before = 0, after = 0;
                for (const auto& c : in) before += c.size;
                for (const auto& c : out) after += c.size;
                if (after != before) {
                    // (expected where those blocks are all outside every game pool, a binding served from the mirror past a
                    // pool's end: nothing of the game's there. Told only where a game pool is: not expected)
                    bool in_pool = false;
                    for (const auto& c : in)
                        if (!sparse_gaps_outside_pools(*p, c.src, c.size)) {
                            in_pool = true;
                            break;
                        }
                    static int logged;
                    if (in_pool && logged++ < 8)
                        logf("vk: sparse mirror of pool %#llx: %llu bytes of a write-back reached blocks with no memory where a game "
                             "pool is: left out", (unsigned long long)p->lo, (unsigned long long)(before - after));
                    runs.clear();
                    for (const auto& c : out) runs.push_back({c.src, c.dst, c.size});
                }
            }
            if (runs.empty()) continue;
            checkpoint_mark(cmd, p->lo, 'b');
            uint64_t run_bytes = 0;
            for (const VkBufferCopy& r : runs) run_bytes += r.size;
            if (diff && !p->shadow && (run_bytes >= (256u << 10) || late_shadow_wanted(p->lo))) {   // (or one the late pages' fix wants)
                // (a pool whose write-back is worth one, as VRAM allows; wanted stays after VRAM takes it, for shadows_check_room)
                p->shadow_wanted = true;
                shadow_make(*p);
            }
            if (diff && p->shadow && p->address && p->mirror) {
                VkBufferDeviceAddressInfo mda{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
                mda.buffer = p->mirror;
                const VkDeviceAddress mirror_address = vkGetBufferDeviceAddress(dev.device, &mda);
                // (a run not in whole words, as a copy of the game's may be: copied whole, its pages then unknown to the shadow)
                odd.clear();
                for (const VkBufferCopy& r : runs)
                    if ((r.dstOffset | r.size) & 3) odd.push_back(r);
                // the pages of the runs the shadow does not know: from guest memory, whole, first
                fills.clear();
                const uint64_t pool_n = p->hi - p->lo;
                for (const VkBufferCopy& r : runs)
                    for (uint64_t pg = r.dstOffset >> kPageShift; !((r.dstOffset | r.size) & 3) && pg <= (r.dstOffset + r.size - 1) >> kPageShift; pg++) {
                        uint64_t& bits = p->shadow_known[pg >> 6];
                        if (bits & (1ull << (pg & 63))) continue;
                        bits |= 1ull << (pg & 63);
                        const uint64_t at = pg << kPageShift, len = std::min<uint64_t>(4096, pool_n - at);
                        if (!fills.empty() && fills.back().srcOffset + fills.back().size == at)
                            fills.back().size += len;
                        else
                            fills.push_back({at, at, len});
                        st_wbd_fill_pages++;
                    }
                if (!fills.empty()) {
                    vkCmdCopyBuffer(cmd, p->buffer, p->shadow, (uint32_t)fills.size(), fills.data());
                    filled = true;
                }
                if (!odd.empty()) {
                    vkCmdCopyBuffer(cmd, p->mirror, p->buffer, (uint32_t)odd.size(), odd.data());
                    for (const VkBufferCopy& r : odd) shadow_forget(*p, r.dstOffset, r.size);
                }
                const bool stamped = stamps_in(*p);   // (the late pages' fix: chunks cut at its 64 KB stamp blocks)
                for (const VkBufferCopy& r : runs) {
                    if ((r.dstOffset | r.size) & 3) {
                        wb_kind_note(WB_WHOLE, p->lo + r.dstOffset, p->lo + r.dstOffset + r.size, mem_rec_value);
                        late_snap_whole(cmd, *p, r.dstOffset, r.size);   // (copied whole above, with the odd ones)
                        continue;
                    }
                    wb_kind_note(WB_DIFF, p->lo + r.dstOffset, p->lo + r.dstOffset + r.size, mem_rec_value);
                    wbd_split(r.dstOffset, r.size, [&](uint64_t at, uint64_t len, bool vecs) {
                        while (len) {
                            uint64_t piece = len, st = 0;
                            if (stamped) {
                                const uint64_t g = p->lo + at;
                                piece = std::min<uint64_t>(len, (((g >> kStampShift) + 1) << kStampShift) - g);
                                st = stamp_address(*p, g);
                            }
                            chunks.push_back({mirror_address + at, p->shadow_address + at, p->address + at,
                                              (uint32_t)(piece / (vecs ? 16 : 4)), (vecs ? 1u : 0u) | (st ? 2u : 0u)});
                            chunk_src.push_back({p, at, piece});
                            chunk_stamps.push_back(st);
                            any_stamps |= st != 0;
                            at += piece, len -= piece;
                        }
                    });
                }
                st_wbd_runs += (int64_t)runs.size(), st_wbd_bytes += (int64_t)run_bytes;
            } else {
                vkCmdCopyBuffer(cmd, p->mirror, p->buffer, (uint32_t)runs.size(), runs.data());
                for (const VkBufferCopy& r : runs) {
                    wb_kind_note(WB_WHOLE, p->lo + r.dstOffset, p->lo + r.dstOffset + r.size, mem_rec_value);
                    late_snap_whole(cmd, *p, r.dstOffset, r.size);
                }
            }
            for (const VkBufferCopy& r : runs) st_wb_bytes += (int64_t)r.size, gp.bytes += r.size;
            gp.items += (int)runs.size();
            for (const VkBufferCopy& r : runs) wb_pages_note(p->lo + r.dstOffset, p->lo + r.dstOffset + r.size, mem_rec_value, part);   // (EvilBoyce)
            {   // (longshot) RX_VK_LOG_WRITEBACK=1: the pools written back the most, every 600 write-back submissions
                static const bool log_wb = env_on("RX_VK_LOG_WRITEBACK");
                if (log_wb) {
                    static std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>> by_pool;   // lo -> bytes, runs
                    static int64_t subs;
                    auto& e = by_pool[p->lo];
                    for (const VkBufferCopy& r : runs) e.first += r.size;
                    e.second += runs.size();
                    if (i == writebacks.size() && ++subs % 600 == 0) {
                        std::vector<std::pair<uint64_t, std::pair<uint64_t, uint64_t>>> v(by_pool.begin(), by_pool.end());
                        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second.first > b.second.first; });
                        std::string s;
                        for (size_t k = 0; k < v.size() && k < 8; k++) {
                            char b[120];
                            const auto it = imported.find(v[k].first);
                            snprintf(b, sizeof b, " %#llx (%llu MB pool): %.1f MB in %.0f runs;", (unsigned long long)v[k].first,
                                     it != imported.end() ? (unsigned long long)((it->second.hi - it->second.lo) >> 20) : 0ull,
                                     v[k].second.first / 600.0 / 1048576.0, v[k].second.second / 600.0);
                            s += b;
                        }
                        logf("vk: write-back a submission, by pool:%s", s.c_str());
                        by_pool.clear();
                    }
                }
            }
        }
        if (!chunks.empty()) {
            WbdTable* t = wbd_table_get(chunks.size() * sizeof(WbdChunk), any_stamps ? chunks.size() * sizeof(uint64_t) : 0);
            if (!t) {   // (no table free: the whole copies, the shadows forgotten for those pages)
                if (wbd_observe_on()) wbd_observe_missed(chunks.size(), "chunk table busy or unavailable");
                for (const ChunkSrc& c : chunk_src) {
                    const VkBufferCopy r{c.at, c.at, c.len};
                    vkCmdCopyBuffer(cmd, c.p->mirror, c.p->buffer, 1, &r);
                    shadow_forget(*c.p, c.at, c.len);
                    wb_kind_note(WB_WHOLE, c.p->lo + c.at, c.p->lo + c.at + c.len, mem_rec_value);
                    late_snap_whole(cmd, *c.p, c.at, c.len);
                }
                static int logged;
                if (logged++ < 8) logf("vk: write-back diff: no chunk table free (%zu chunks): this one copied whole", chunks.size());
            }
            if (filled) transfer_barrier(cmd);   // (the shadows' pages from guest memory before the pass reads them)
            if (t) {
                memcpy(t->map, chunks.data(), chunks.size() * sizeof(WbdChunk));
                if (any_stamps) {   // (the stamps' addresses after the chunks: shaders/wb_diff.comp reads them there)
                    if (wbd_observe_on()) wbd_observe_missed(chunks.size(), "a table with stamps");
                    memcpy(t->map + chunks.size() * sizeof(WbdChunk), chunk_stamps.data(), chunks.size() * sizeof(uint64_t));
                }
                const VkDeviceAddress observations = any_stamps ? 0 : wbd_observe_begin(*t, chunks.size());
                if (!observations) flush_mapped(t->alloc, chunks.size() * (sizeof(WbdChunk) + (any_stamps ? sizeof(uint64_t) : 0)));
                GprofSpan gd(cmd, "wb diff (mirror -> guest memory where it differs from the shadow)");
                gd.items = (int)chunks.size();
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, wbd_pipe.pipe);
                const struct { uint64_t table; uint32_t count, pad; uint64_t observations; }
                    pc{t->address, (uint32_t)chunks.size(), (uint32_t)mem_rec_value, observations};
                vkCmdPushConstants(cmd, wbd_pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
                descriptors_disturbed();   // (Longshot #2949 port: the draw path's push-constant cache forgets its last push)
                const uint32_t n = (uint32_t)chunks.size();
                // (its own marker: without one a fault in it read as the last pool's copy, "write-back of pool", in the
                // device-lost logs of an RTX 5060 and a GTX 1660 Ti, issues 899 and 1008)
                checkpoint_mark(cmd, n, 'w');
                vkCmdDispatch(cmd, std::min<uint32_t>(n, 65535u), (n + 65534u) / 65535u, 1);
                if (observations) {
                    VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                    barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                    barrier.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
                    barrier.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
                    barrier.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
                    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                    dependency.memoryBarrierCount = 1;
                    dependency.pMemoryBarriers = &barrier;
                    vkCmdPipelineBarrier2(cmd, &dependency);
                }
            }
        }
        transfer_barrier(cmd);
        writebacks.clear();
    }
    // (what this submission synced is current as of now: the GPU's own writes, stamped while it was recorded, are
    // in the mirror and written back; CPU writes collected at the next submission get a newer generation)
    for (Pool* p : mirror_synced) p->synced_gen = gen_now;
    mirror_synced.clear();
    mirror_upload = false;
}

void memory_stats(int64_t* mirrors, uint64_t* mirror_mb, int64_t* sync_bytes, int64_t* sync_copies, int64_t* wb_bytes) {
    *mirrors = st_mirrors, *mirror_mb = mirror_bytes >> 20, *sync_bytes = st_sync_bytes, *sync_copies = st_sync_copies;
    *wb_bytes = st_wb_bytes;
}
/// (frame overlap, vk_replay.cpp: counters) the mirror syncs' dirty pages so far that came from the capture taken last, and
/// those copied from guest memory as it was at the replay (mirror_sync)
void memory_sync_sources(int64_t* capture, int64_t* live) { *capture = st_sync_cap_pages, *live = st_sync_live_pages; }
/// (the same) The capture the next memory_take_capture takes, looked at and left: its pages (written since the capture before
/// it) and how many pools they lie in (pages in no imported pool count as one more)
void memory_capture_peek(int64_t* pages, int64_t* pools) {
    static thread_local std::vector<uint32_t> pg;
    pg.clear();
    {
        std::lock_guard lk(cap_mu);
        if (!captures.empty()) pg = captures.front()->pages;
    }
    *pages = (int64_t)pg.size(), *pools = 0;
    if (pg.empty()) return;
    std::lock_guard lk(pools_mu);
    static thread_local std::vector<uint64_t> seen;
    seen.clear();
    uint64_t lo = 1, hi = 0;
    for (uint32_t page : pg) {
        const uint64_t g = (uint64_t)page << kPageShift;
        if (g >= lo && g < hi) continue;
        uint64_t key = 0;
        lo = 1, hi = 0;
        auto it = imported.upper_bound(g);
        if (it != imported.begin() && (--it, g >= it->second.lo && g < it->second.hi)) key = lo = it->second.lo, hi = it->second.hi;
        if (std::find(seen.begin(), seen.end(), key) == seen.end()) seen.push_back(key);
    }
    *pools = (int64_t)seen.size();
}
} // namespace mkwvk

// (PS5 memory, host/nvn_native.c) the game's pools as they are made and finalized: the CPU_NO_ACCESS ones (NVN flag 0x1) noted
// for clip_noaccess. A virtual pool has no storage here and is not passed
extern "C" void mkwvk_pool_flags(uint64_t gpu, uint64_t size, uint32_t flags, int alive) {
    if (!(flags & 0x1) || !size) return;
    std::lock_guard lk(mkwvk::noaccess_mu);
    if (alive) mkwvk::noaccess_pools[gpu] = gpu + size;
    else mkwvk::noaccess_pools.erase(gpu);
}
