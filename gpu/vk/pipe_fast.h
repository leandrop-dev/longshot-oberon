#pragma once
// Per-thread EDS3-aware L1 graphics pipeline cache, vertex-loads/write-mask cache,
// and direct pipeline key computation for graphics_pipeline() (gpu/vk/vk_draw.cpp).

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "flat_map.h"

namespace mkwvk::pipe_fast {

inline constexpr size_t kLoadsSets = 128;
inline constexpr size_t kLoadsWays = 2;
inline constexpr size_t kPipeSets = 256;
inline constexpr size_t kPipeWays = 2;

inline constexpr uint32_t kVkStageVertexBit = 0x00000001u;
inline constexpr uint32_t kVkStageFragmentBit = 0x00000010u;

enum : uint8_t {
    kEdsBlend = 1u << 0,
    kEdsPolygon = 1u << 1,
    kEdsClamp = 1u << 2,
    kEdsA2c = 1u << 3,
};

[[gnu::always_inline]] inline uint8_t make_eds_mask(bool eds3_blend, bool eds3_polygon, bool eds3_clamp, bool eds3_a2c) {
    return (uint8_t)((eds3_blend ? (uint32_t)kEdsBlend : 0u) | (eds3_polygon ? (uint32_t)kEdsPolygon : 0u) |
                     (eds3_clamp ? (uint32_t)kEdsClamp : 0u) | (eds3_a2c ? (uint32_t)kEdsA2c : 0u));
}

// Bit-exact equivalent of mkwvk::mix() in draw_key.h (kept self-contained so pipe_fast.h needs no Vulkan headers).
[[gnu::always_inline]] inline uint64_t key_mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h * 0xff51afd7ed558ccdull;
}

[[gnu::always_inline]] inline uint16_t nvattr_mask(int nvattr, uint16_t vloads_mask) {
    const uint32_t full = nvattr <= 0 ? 0u : (nvattr >= 16 ? 0xFFFFu : ((1u << nvattr) - 1u));
    return (uint16_t)(full & vloads_mask);
}

[[gnu::always_inline]] inline uint32_t prog_set_index(uint64_t prog_ptr, uint64_t prog_key, uint64_t prog_variant,
                                                        uint32_t mask) {
    uint64_t h = (prog_ptr >> 4) ^ prog_key ^ (prog_variant * 0x9E3779B97F4A7C15ull);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ull;
    return (uint32_t)((h >> 32) & mask);
}

[[gnu::always_inline]] inline uint32_t l1_set_index(
    uint64_t prog_ptr, uint64_t prog_key, uint64_t prog_variant, uint8_t topo_c, uint32_t samples, uint8_t n,
    uint32_t depth_format, uint8_t eds_mask, uint8_t vertex_input, uint32_t color0, uint32_t blend_en,
    uint32_t poly_mode, uint8_t depth_clamp, uint8_t a2c) {
    uint64_t h = (prog_ptr >> 4) ^ prog_key ^ (prog_variant * 0x9E3779B97F4A7C15ull);
    h ^= (((uint64_t)topo_c << 56) | ((uint64_t)n << 48) | ((uint64_t)eds_mask << 40) |
          ((uint64_t)vertex_input << 39) | ((uint64_t)samples << 16)) ^ (uint64_t)depth_format;
    h ^= (uint64_t)color0 * 0xbf58476d1ce4e5b9ull;
    if (!(eds_mask & kEdsBlend)) h ^= (uint64_t)blend_en * 0x94d049bb133111ebull;
    if (!(eds_mask & kEdsPolygon)) h ^= (uint64_t)poly_mode << 12;
    if (!(eds_mask & kEdsClamp)) h ^= (uint64_t)depth_clamp << 19;
    if (!(eds_mask & kEdsA2c)) h ^= (uint64_t)a2c << 24;
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ull;
    return (uint32_t)((h >> 32) & (kPipeSets - 1));
}

struct LoadsEntry {
    uint64_t prog_ptr = 0;
    uint64_t prog_key = 0;
    uint64_t prog_variant = 0;
    uint32_t fs_write_mask = 0;
    uint16_t vloads_mask = 0;
    uint8_t valid = 0;
    uint8_t vertex_input = 0;
};
static_assert(sizeof(LoadsEntry) == 32);

template <class PipeEntryT = void>
struct PipeL1EntryT {
    uint64_t prog_ptr = 0;
    uint64_t prog_key = 0;
    uint64_t prog_variant = 0;
    PipeEntryT* pe = nullptr;
    uint32_t samples = 0;
    uint32_t depth_format = 0;
    uint8_t valid = 0;
    uint8_t topo_c = 0;
    uint8_t n = 0;
    uint8_t eds_mask = 0;
    uint8_t vertex_input = 0;
    uint8_t depth_clamp = 0;
    uint8_t a2c = 0;
    uint8_t pad0 = 0;
    uint32_t color_format[8]{};
    uint16_t vloads_mask = 0;
    uint16_t vattr_en_mask = 0;
    uint32_t poly_mode = 0;
    uint32_t blend_en = 0;
    uint32_t write_masks = 0;
    uint32_t fs_write_mask = 0;
    uint32_t pad1 = 0;
    uint64_t blend[8]{};
    uint32_t vattr[16]{};
    uint32_t divisor[16]{};
};
struct Stats {
    uint64_t calls = 0;
    uint64_t l1_hits = 0;
    uint64_t l1_misses = 0;
    uint64_t mine_hits = 0;
    uint64_t loads_hits = 0;
    uint64_t loads_misses = 0;
    uint64_t checks = 0;
    uint64_t key_mismatches = 0;
    uint64_t mismatches = 0;
};

template <class PipeEntryT = void>
struct StateT {
    LoadsEntry loads[kLoadsSets][kLoadsWays]{};
    uint8_t loads_mru[kLoadsSets]{};
    PipeL1EntryT<PipeEntryT> l1[kPipeSets][kPipeWays]{};
    uint8_t l1_mru[kPipeSets]{};
    FlatMap<uint64_t, PipeEntryT*> mine;
    Stats stats{};
};

template <class ProgramT>
[[gnu::noinline]] inline void resolve_program_masks_slow(const ProgramT& p, uint16_t& vloads_out, uint32_t& fs_wm_out) {
    const auto* vs = p.stages.empty() ? nullptr : &p.stages[0];
    bool vs_found = false;
    decltype(vs) fs = nullptr;
    for (const auto& st : p.stages) {
        if (!vs_found && (uint32_t)st.vk_stage == kVkStageVertexBit) {
            vs = &st;
            vs_found = true;
        }
        if ((uint32_t)st.vk_stage == kVkStageFragmentBit) fs = &st;
    }
    uint16_t vloads = 0;
    if (!p.mesh && !p.fallback && vs) {
        for (int i = 0; i < 16; i++) {
            if (vs->info.loads.Generic((size_t)i)) vloads |= (uint16_t)(1u << i);
        }
    }
    uint32_t fs_wm = 0;
    if (fs) {
        for (int i = 0; i < 8; i++) {
            if (fs->info.stores_frag_color[(size_t)i]) {
                const uint32_t written = (uint32_t)fs->info.frag_color_components[(size_t)i];
                fs_wm |= (!written ? 0xFu : (written & 0xFu)) << (4 * i);
            }
        }
    }
    vloads_out = vloads;
    fs_wm_out = fs_wm;
}

template <class PipeEntryT, class ProgramT>
[[gnu::always_inline]] inline void get_program_masks(StateT<PipeEntryT>& st, const ProgramT& p, uint16_t& vloads_out,
                                                     uint32_t& fs_wm_out) {
    const uint64_t prog_ptr = (uint64_t)(uintptr_t)&p;
    const uint64_t prog_key = p.key;
    const uint64_t prog_variant = p.variant;
    const uint8_t vi = (!p.mesh && !p.fallback) ? 1u : 0u;
    const uint32_t set = prog_set_index(prog_ptr, prog_key, prog_variant, (uint32_t)(kLoadsSets - 1));
    const uint8_t w0 = st.loads_mru[set] & 1u;
    const LoadsEntry& e0 = st.loads[set][w0];
    if (e0.valid && e0.prog_ptr == prog_ptr && e0.prog_key == prog_key && e0.prog_variant == prog_variant &&
        e0.vertex_input == vi) {
        st.stats.loads_hits++;
        vloads_out = e0.vloads_mask;
        fs_wm_out = e0.fs_write_mask;
        return;
    }
    const uint8_t w1 = w0 ^ 1u;
    const LoadsEntry& e1 = st.loads[set][w1];
    if (e1.valid && e1.prog_ptr == prog_ptr && e1.prog_key == prog_key && e1.prog_variant == prog_variant &&
        e1.vertex_input == vi) {
        st.stats.loads_hits++;
        st.loads_mru[set] = w1;
        vloads_out = e1.vloads_mask;
        fs_wm_out = e1.fs_write_mask;
        return;
    }
    st.stats.loads_misses++;
    resolve_program_masks_slow(p, vloads_out, fs_wm_out);
    LoadsEntry& dst = st.loads[set][w1];
    dst.prog_ptr = prog_ptr;
    dst.prog_key = prog_key;
    dst.prog_variant = prog_variant;
    dst.fs_write_mask = fs_wm_out;
    dst.vloads_mask = vloads_out;
    dst.valid = 1;
    dst.vertex_input = vi;
    st.loads_mru[set] = w1;
}

template <class PipeEntryT, class NvnStateT, class TargetsT>
[[gnu::always_inline]] inline bool matches(
    const PipeL1EntryT<PipeEntryT>& e, uint64_t prog_ptr, uint64_t prog_key, uint64_t prog_variant, uint8_t topo_c,
    uint32_t samples, uint8_t n, uint32_t depth_format, uint8_t eds_mask, uint8_t vi, const NvnStateT& s,
    const TargetsT& at, uint32_t blend_en, uint32_t poly_mode, uint8_t depth_clamp, uint8_t a2c) {
    if (!e.valid || !e.pe || e.prog_ptr != prog_ptr || e.prog_key != prog_key || e.prog_variant != prog_variant ||
        e.topo_c != topo_c || e.samples != samples || e.n != n || e.depth_format != depth_format ||
        e.eds_mask != eds_mask || e.vertex_input != vi) {
        return false;
    }
    for (int i = 0; i < (int)n; i++) {
        if ((uint32_t)at.color_format[i] != e.color_format[i]) return false;
    }
    if (vi) {
        if (nvattr_mask(s.nvattr, e.vloads_mask) != e.vattr_en_mask) return false;
        uint32_t m = e.vloads_mask;
        while (m) {
            const int i = std::countr_zero(m);
            m &= m - 1u;
            if (s.vattr[i] != e.vattr[i]) return false;
        }
        for (int i = 0; i < 16; i++) {
            if (s.vstream[i].divisor != e.divisor[i]) return false;
        }
    }
    if (!(eds_mask & kEdsBlend)) {
        if (blend_en != e.blend_en) return false;
        const uint32_t n_mask = n >= 8 ? 0xFFFFFFFFu : ((1u << (4 * n)) - 1u);
        if ((s.chmask.mask & e.fs_write_mask & n_mask) != e.write_masks) return false;
        uint32_t bm = blend_en & ((1u << n) - 1u);
        while (bm) {
            const int i = std::countr_zero(bm);
            bm &= bm - 1u;
            uint64_t b = 0;
            std::memcpy(&b, &s.blend[i], 8);
            if (b != e.blend[i]) return false;
        }
    }
    if (!(eds_mask & kEdsPolygon) && poly_mode != e.poly_mode) return false;
    if (!(eds_mask & kEdsClamp) && depth_clamp != e.depth_clamp) return false;
    if (!(eds_mask & kEdsA2c) && a2c != e.a2c) return false;
    return true;
}

template <class PipeEntryT, class ProgramT, class NvnStateT, class TargetsT>
[[gnu::always_inline]] inline PipeEntryT* lookup(StateT<PipeEntryT>& st, const ProgramT& p, const NvnStateT& s, const TargetsT& at,
                                                 int topo_c, uint8_t eds_mask) {
    if (at.n < 0 || at.n > 8) return nullptr;
    const uint8_t n = (uint8_t)at.n;
    const uint64_t prog_ptr = (uint64_t)(uintptr_t)&p;
    const uint64_t prog_key = p.key;
    const uint64_t prog_variant = p.variant;
    const uint32_t samples = (uint32_t)at.samples;
    const uint32_t depth_format = (uint32_t)at.depth_format;
    const uint8_t vi = (!p.mesh && !p.fallback) ? 1u : 0u;
    const uint32_t color0 = n ? (uint32_t)at.color_format[0] : 0u;
    const uint32_t blend_en = !(eds_mask & kEdsBlend) ? (uint32_t)s.color.blend_en : 0u;
    const uint32_t poly_mode = !(eds_mask & kEdsPolygon) ? (uint32_t)s.poly.mode : 0u;
    const uint8_t depth_clamp = !(eds_mask & kEdsClamp) ? (s.depth_clamp ? 1u : 0u) : 0u;
    const uint8_t a2c = !(eds_mask & kEdsA2c) ? (uint8_t)s.ms.a2c : 0u;

    const uint32_t set = l1_set_index(
        prog_ptr, prog_key, prog_variant, (uint8_t)topo_c, samples, n, depth_format,
        eds_mask, vi, color0, blend_en, poly_mode, depth_clamp, a2c);
    const uint8_t w0 = st.l1_mru[set] & 1u;
    if (matches(st.l1[set][w0], prog_ptr, prog_key, prog_variant, (uint8_t)topo_c, samples, n,
                depth_format, eds_mask, vi, s, at, blend_en, poly_mode, depth_clamp, a2c)) {
        return st.l1[set][w0].pe;
    }
    const uint8_t w1 = w0 ^ 1u;
    if (matches(st.l1[set][w1], prog_ptr, prog_key, prog_variant, (uint8_t)topo_c, samples, n,
                depth_format, eds_mask, vi, s, at, blend_en, poly_mode, depth_clamp, a2c)) {
        st.l1_mru[set] = w1;
        return st.l1[set][w1].pe;
    }
    return nullptr;
}

template <class PipeEntryT, class ProgramT, class NvnStateT, class TargetsT>
[[gnu::always_inline]] inline PipeEntryT* store(StateT<PipeEntryT>& st, PipeEntryT* pe, const ProgramT& p, const NvnStateT& s,
                                                const TargetsT& at, int topo_c, uint8_t eds_mask,
                                                uint16_t vloads_mask, uint32_t fs_write_mask) {
    if (!pe || at.n < 0 || at.n > 8) return pe;
    const uint8_t n = (uint8_t)at.n;
    const uint64_t prog_ptr = (uint64_t)(uintptr_t)&p;
    const uint64_t prog_key = p.key;
    const uint64_t prog_variant = p.variant;
    const uint32_t samples = (uint32_t)at.samples;
    const uint32_t depth_format = (uint32_t)at.depth_format;
    const uint8_t vi = (!p.mesh && !p.fallback) ? 1u : 0u;
    const uint32_t color0 = n ? (uint32_t)at.color_format[0] : 0u;
    const uint32_t blend_en = !(eds_mask & kEdsBlend) ? (uint32_t)s.color.blend_en : 0u;
    const uint32_t poly_mode = !(eds_mask & kEdsPolygon) ? (uint32_t)s.poly.mode : 0u;
    const uint8_t depth_clamp = !(eds_mask & kEdsClamp) ? (s.depth_clamp ? 1u : 0u) : 0u;
    const uint8_t a2c = !(eds_mask & kEdsA2c) ? (uint8_t)s.ms.a2c : 0u;

    const uint32_t set = l1_set_index(
        prog_ptr, prog_key, prog_variant, (uint8_t)topo_c, samples, n, depth_format,
        eds_mask, vi, color0, blend_en, poly_mode, depth_clamp, a2c);
    const uint8_t w0 = st.l1_mru[set] & 1u;
    const uint8_t w1 = w0 ^ 1u;
    uint8_t dst_w = w1;
    if (matches(st.l1[set][w0], prog_ptr, prog_key, prog_variant, (uint8_t)topo_c, samples, n,
                depth_format, eds_mask, vi, s, at, blend_en, poly_mode, depth_clamp, a2c)) {
        st.l1[set][w0].pe = pe;
        return pe;
    }
    if (matches(st.l1[set][w1], prog_ptr, prog_key, prog_variant, (uint8_t)topo_c, samples, n,
                depth_format, eds_mask, vi, s, at, blend_en, poly_mode, depth_clamp, a2c)) {
        st.l1[set][w1].pe = pe;
        st.l1_mru[set] = w1;
        return pe;
    }
    if (!st.l1[set][w0].valid) dst_w = w0;

    PipeL1EntryT<PipeEntryT>& e = st.l1[set][dst_w];
    e.prog_ptr = prog_ptr;
    e.prog_key = prog_key;
    e.prog_variant = prog_variant;
    e.pe = pe;
    e.samples = samples;
    e.depth_format = depth_format;
    e.valid = 1;
    e.topo_c = (uint8_t)topo_c;
    e.n = n;
    e.eds_mask = eds_mask;
    e.vertex_input = vi;
    for (int i = 0; i < (int)n; i++) e.color_format[i] = (uint32_t)at.color_format[i];
    if (vi) {
        e.vloads_mask = vloads_mask;
        e.vattr_en_mask = nvattr_mask(s.nvattr, vloads_mask);
        uint32_t m = vloads_mask;
        while (m) {
            const int i = std::countr_zero(m);
            m &= m - 1u;
            e.vattr[i] = s.vattr[i];
        }
        for (int i = 0; i < 16; i++) e.divisor[i] = s.vstream[i].divisor;
    }
    if (!(eds_mask & kEdsBlend)) {
        e.blend_en = blend_en;
        e.fs_write_mask = fs_write_mask;
        const uint32_t n_mask = n >= 8 ? 0xFFFFFFFFu : ((1u << (4 * n)) - 1u);
        e.write_masks = s.chmask.mask & fs_write_mask & n_mask;
        uint32_t bm = blend_en & ((1u << n) - 1u);
        while (bm) {
            const int i = std::countr_zero(bm);
            bm &= bm - 1u;
            std::memcpy(&e.blend[i], &s.blend[i], 8);
        }
    }
    if (!(eds_mask & kEdsPolygon)) e.poly_mode = poly_mode;
    if (!(eds_mask & kEdsClamp)) e.depth_clamp = depth_clamp;
    if (!(eds_mask & kEdsA2c)) e.a2c = a2c;
    st.l1_mru[set] = dst_w;
    return pe;
}

template <class PipeEntryT, class ProgramT, class NvnStateT, class TargetsT>
[[gnu::always_inline]] inline uint64_t compute_pipeline_key(
    StateT<PipeEntryT>& st, const ProgramT& p, const NvnStateT& s, const TargetsT& at, int topo_c, uint8_t eds_mask,
    uint16_t* vloads_out = nullptr, uint32_t* fs_wm_out = nullptr) {
    if (at.n < 0 || at.n > 8) {
        if (vloads_out) *vloads_out = 0;
        if (fs_wm_out) *fs_wm_out = 0;
        return 0;
    }
    uint16_t vloads = 0;
    uint32_t fs_wm = 0;
    get_program_masks(st, p, vloads, fs_wm);
    if (vloads_out) *vloads_out = vloads;
    if (fs_wm_out) *fs_wm_out = fs_wm;

    uint64_t key = key_mix(key_mix(p.key, p.variant), ((uint64_t)topo_c << 8) | (uint64_t)at.samples);
    if (!p.mesh && !p.fallback) {
        uint32_t m = vloads;
        while (m) {
            const int i = std::countr_zero(m);
            m &= m - 1u;
            key = key_mix(key, ((uint64_t)s.vattr[i] << 8) | (uint64_t)(i < s.nvattr ? 1 : 0));
        }
        for (int i = 0; i < 16; i++) key = key_mix(key, (uint64_t)s.vstream[i].divisor);
    }
    const bool eds3_blend = (eds_mask & kEdsBlend) != 0;
    const uint32_t blend_en = (uint32_t)s.color.blend_en;
    for (int i = 0; i < at.n; i++) {
        key = key_mix(key, (uint64_t)at.color_format[i]);
        if (!eds3_blend) {
            uint64_t b = 0;
            if ((blend_en >> i) & 1u) std::memcpy(&b, &s.blend[i], 8);
            key = key_mix(key, b);
        }
    }
    key = key_mix(key, (uint64_t)at.depth_format);
    if (!eds3_blend) {
        const uint32_t n_mask = at.n >= 8 ? 0xFFFFFFFFu : ((1u << (4 * at.n)) - 1u);
        const uint64_t write_masks = (uint64_t)(s.chmask.mask & fs_wm & n_mask);
        key = key_mix(key, (write_masks << 8) | (uint64_t)blend_en);
    }
    if (!(eds_mask & kEdsPolygon)) key = key_mix(key, (uint64_t)s.poly.mode);
    if (!(eds_mask & kEdsClamp)) key = key_mix(key, (uint64_t)s.depth_clamp);
    if (!(eds_mask & kEdsA2c)) key = key_mix(key, (uint64_t)s.ms.a2c);
    return key;
}

} // namespace mkwvk::pipe_fast
