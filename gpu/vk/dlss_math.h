/* (longshot) NVIDIA DLSS's camera math, as plain functions: the jitter's sequence (host/rx_backend.c, in C) and the motion
   vectors' reprojection (gpu/vk/vk_dlss.cpp). No Vulkan, no NGX: tests/test_dlss_math.cpp checks them. */
#pragma once

#ifdef __cplusplus
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#endif

/* The radical inverse of index in base: the Halton sequence's index-th value, in [0, 1) */
static inline float dlss_halton(int index, int base) {
    float f = 1.0f, r = 0.0f;
    for (int i = index; i > 0; i /= base) {
        f /= (float)base;
        r += f * (float)(i % base);
    }
    return r;
}

/* The frame's sub-pixel jitter, in pixels, each in [-0.5, 0.5): the Halton (2, 3) sequence over `phases` frames (from 1: its
   first value, 0, would put every phase's start on the pixel's corner) */
static inline void dlss_jitter_pixels(unsigned frame, int phases, float out[2]) {
    const int i = (int)(frame % (unsigned)(phases > 0 ? phases : 1)) + 1;
    out[0] = dlss_halton(i, 2) - 0.5f;
    out[1] = dlss_halton(i, 3) - 0.5f;
}

/* The frame's jitter for a projection matrix p (row major, as the game fills its views' uniform buffers: nx2/oot_jitter.py),
   in clip space (what p[0][2] and p[1][2] get) into out, for a scene of w x h pixels; 0 (none) when p is not one of the
   picture's: not perspective (its w row is not 0 0 -1 0: a shadow map's, the HUD's) or not of 16:9 or the window's ratio
   wide (0: 16:9 only), or when there is no scene size (DLSS not drawing) */
static inline int dlss_jitter_clip(const float p[16], float wide, unsigned frame, int phases, float w, float h, float out[2]) {
    if (!(w >= 1.0f) || !(h >= 1.0f)) return 0;
    if (p[12] != 0.0f || p[13] != 0.0f || p[14] != -1.0f || p[15] != 0.0f || !(p[0] > 0.0f)) return 0;
    const float r = p[5] / p[0], d = r - 16.0f / 9.0f, e = wide > 0.0f ? r - wide : 1.0f;
    if (!((d <= 0.01f && d >= -0.01f) || (e <= 0.01f && e >= -0.01f))) return 0;
    float px[2];
    dlss_jitter_pixels(frame, phases, px);
    out[0] = 2.0f * px[0] / w, out[1] = 2.0f * px[1] / h;
    return 1;
}

/* How many frames the jitter's sequence takes: NVIDIA's guide, 8 times the share of pixels DLSS fills in, (output / render)
   squared, so each output pixel is covered about 8 times; 8 at least (DLAA), 64 at most (a long sequence is seen less of
   before the camera moves) */
static inline int dlss_jitter_phases(unsigned render_w, unsigned render_h, unsigned out_w, unsigned out_h) {
    if (!render_w || !render_h) return 8;
    const double area = (double)out_w * (double)out_h / ((double)render_w * (double)render_h);
    const int n = (int)(8.0 * area + 0.5);
    return n < 8 ? 8 : n > 64 ? 64 : n;
}

#ifdef __cplusplus
namespace mkwvk::dlss_math {

/// This frame's clip space to the frame before's: previous * inverse(current), both row major (clip = M * position); false
/// when either input is not finite, current is singular, or the result cannot be represented as finite floats
inline bool reprojection(const float* current, const float* previous, float out[16]) {
    for (int i = 0; i < 16; i++)
        if (!std::isfinite(current[i]) || !std::isfinite(previous[i])) return false;
    double a[4][8];
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 8; c++) a[r][c] = c < 4 ? current[r * 4 + c] : (c - 4 == r ? 1.0 : 0.0);
    for (int c = 0; c < 4; c++) {   // (Gauss-Jordan with partial pivoting)
        int p = c;
        for (int r = c + 1; r < 4; r++)
            if (std::fabs(a[r][c]) > std::fabs(a[p][c])) p = r;
        if (std::fabs(a[p][c]) < 1e-12) return false;
        if (p != c)
            for (int k = 0; k < 8; k++) std::swap(a[p][k], a[c][k]);
        const double inv = 1.0 / a[c][c];
        for (int k = 0; k < 8; k++) a[c][k] *= inv;
        for (int r = 0; r < 4; r++) {
            if (r == c || a[r][c] == 0.0) continue;
            const double f = a[r][c];
            for (int k = 0; k < 8; k++) a[r][k] -= f * a[c][k];
        }
    }
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++) {
            double v = 0;
            for (int k = 0; k < 4; k++) v += previous[r * 4 + k] * a[k][c + 4];
            if (!std::isfinite(v) || std::fabs(v) > std::numeric_limits<float>::max()) return false;
            out[r * 4 + c] = (float)v;
        }
    return true;
}

/// A view-projection's jitter taken off (row major): a jitter moves clip x and y by jitter * w, so jitter times the w row
/// comes off the first two rows
inline void unjitter(float m[16], const float jitter[2]) {
    for (int c = 0; c < 4; c++) {
        m[0 * 4 + c] -= jitter[0] * m[3 * 4 + c];
        m[1 * 4 + c] -= jitter[1] * m[3 * 4 + c];
    }
}

/// A jitter in clip space as DLSS takes it: in render pixels, x right and y down (clip y is up)
inline void jitter_to_pixels(const float clip[2], unsigned width, unsigned height, float out[2]) {
    out[0] = clip[0] * 0.5f * (float)width;
    out[1] = -clip[1] * 0.5f * (float)height;
}

/// (2026-12-07, FG_HOLD_LOG) Exact reason and metric for camera-cut detection (RX_VK_FG_HOLD_LOG=1).
struct CutDetail {
    int kind = 0;        // 0=none, 1=fov, 2=rot, 3=pos, 4=singular
    float fov_ratio = 1.0f;
    float rot_val = 0.0f;  // legacy: max(|fx/fw|,|fy/fw|); smart: angle in degrees
    float pos_val = 0.0f;  // legacy: max(|mx/mw|,|my/mw|); smart: position jump in world units
};

/// (2026-12-07, CAM_CUT2) Previous-frame camera velocity for RX_VK_CAM_CUT_SMART=1 so continuous
/// high-speed motion (hookshot pull, Epona gallop, fast pitch/orbit) never triggers a false cut.
struct SmartCamState {
    float prev_dp[3]{};
    bool has_vel = false;
    void reset() { prev_dp[0] = prev_dp[1] = prev_dp[2] = 0.0f, has_vel = false; }
};

/// Extract camera world position and unit forward vector from row-major VP and unjittered perspective P.
inline bool extract_camera_pose(const float vp[16], const float proj[16], float pos_out[3], float fwd_out[3]) {
    if (!(proj[0] > 1e-6f) || !(proj[5] > 1e-6f)) return false;
    if (proj[12] != 0.0f || proj[13] != 0.0f || proj[14] != -1.0f || proj[15] != 0.0f) return false;
    for (int i = 0; i < 16; i++)
        if (!std::isfinite(vp[i]) || !std::isfinite(proj[i])) return false;
    float v[3][4];
    for (int c = 0; c < 4; c++) {
        v[0][c] = (vp[0 * 4 + c] - proj[2] * vp[3 * 4 + c]) / proj[0];
        v[1][c] = (vp[1 * 4 + c] - proj[6] * vp[3 * 4 + c]) / proj[5];
        v[2][c] = -vp[3 * 4 + c];
    }
    float inv_n[3];
    for (int r = 0; r < 3; r++) {
        const float n2 = v[r][0] * v[r][0] + v[r][1] * v[r][1] + v[r][2] * v[r][2];
        if (!std::isfinite(n2) || n2 < 1e-6f || n2 > 1e6f) return false;
        inv_n[r] = 1.0f / n2;
    }
    const float fn = std::sqrt(v[2][0] * v[2][0] + v[2][1] * v[2][1] + v[2][2] * v[2][2]);
    if (!(fn > 1e-6f)) return false;
    fwd_out[0] = -v[2][0] / fn;
    fwd_out[1] = -v[2][1] / fn;
    fwd_out[2] = -v[2][2] / fn;
    for (int k = 0; k < 3; k++) {
        pos_out[k] = -(v[0][k] * v[0][3] * inv_n[0] + v[1][k] * v[1][3] * inv_n[1] + v[2][k] * v[2][3] * inv_n[2]);
        if (!std::isfinite(pos_out[k])) return false;
    }
    return true;
}

/// (2026-12-03, CAM_CUT1) Detects hard camera cuts, room/position teleports, and sudden FOV snaps directly from
/// this frame's and the previous frame's camera matrices (`reproject = previous * inverse(current)`).
/// Returns true only on unmistakable discontinuities (> 30 deg single-frame rotation / flip, > 67% screen teleport
/// at 4 m, or > 35% instant FOV snap) — well above running, Epona, hookshot, or fast stick turns.
inline bool is_camera_cut_detail(const float reproject[16], const float proj_now[16], const float proj_prev[16],
                                 CutDetail* detail = nullptr) {
    CutDetail d{};
    // 1. Sudden FOV / projection zoom snap
    if (proj_now[0] > 0.0f && proj_prev[0] > 0.0f && proj_now[5] > 0.0f && proj_prev[5] > 0.0f) {
        const float rx = proj_now[0] / proj_prev[0];
        const float ry = proj_now[5] / proj_prev[5];
        const float mr = std::max(std::max(rx, 1.0f / rx), std::max(ry, 1.0f / ry));
        d.fov_ratio = mr;
        if (rx > 1.35f || rx < 1.0f / 1.35f || ry > 1.35f || ry < 1.0f / 1.35f) {
            d.kind = 1;
            if (detail) *detail = d;
            return true;
        }
    }
    const float p22 = proj_now[10], p23 = proj_now[11];
    // 2. Pure rotation cut: reproject far-plane screen centre (0, 0, far_z, 1) -> previous clip space
    {
        const float far_z = p23 < 0.0f ? 1.0f : -1.0f;
        const float fx = reproject[2] * far_z + reproject[3];
        const float fy = reproject[6] * far_z + reproject[7];
        const float fw = reproject[14] * far_z + reproject[15];
        if (!std::isfinite(fw) || fw <= 1e-4f) {
            d.kind = 4;
            if (detail) *detail = d;
            return true;
        }
        d.rot_val = std::max(std::fabs(fx / fw), std::fabs(fy / fw));
        if (d.rot_val > 0.85f) {
            d.kind = 2;
            if (detail) *detail = d;
            return true;
        }
    }
    // 3. Position teleport / room cut: reproject a point 4 m ahead of the camera (ndc_z = -p22 + p23 / 4.0)
    if (std::isfinite(p22) && std::isfinite(p23) && std::fabs(p23) > 1e-6f) {
        const float nz = -p22 + p23 * 0.25f;
        if (std::isfinite(nz) && nz >= -1.0f && nz <= 1.0f) {
            const float mx = reproject[2] * nz + reproject[3];
            const float my = reproject[6] * nz + reproject[7];
            const float mw = reproject[14] * nz + reproject[15];
            if (!std::isfinite(mw) || mw <= 1e-4f) {
                d.kind = 4;
                if (detail) *detail = d;
                return true;
            }
            d.pos_val = std::max(std::fabs(mx / mw), std::fabs(my / mw));
            if (d.pos_val > 1.35f) {
                d.kind = 3;
                if (detail) *detail = d;
                return true;
            }
        }
    }
    if (detail) *detail = d;
    return false;
}

inline bool is_camera_cut(const float reproject[16], const float proj_now[16], const float proj_prev[16]) {
    return is_camera_cut_detail(reproject, proj_now, proj_prev, nullptr);
}

/// (2026-12-07, CAM_CUT2, RX_VK_CAM_CUT_SMART=1) Pose- and velocity-aware camera cut detector.
/// Uses exact world-space forward angle (> 45 deg symmetric in yaw & pitch), FOV snap (> 1.45x),
/// and position/acceleration jump (> 6 m jump with > 4 m velocity change, or > 5 m velocity impulse,
/// or > 15 m single-frame warp) so hookshot pulls, fast vertical pitch, and close-up orbits never
/// trigger false resets while real cuts still reset cleanly.
inline bool is_camera_cut_smart(const float vp_now[16], const float proj_now[16], const float vp_prev[16],
                                const float proj_prev[16], const float reproject[16], SmartCamState& state,
                                CutDetail* detail = nullptr) {
    float p_now[3], f_now[3], p_prev[3], f_prev[3];
    if (!extract_camera_pose(vp_now, proj_now, p_now, f_now) ||
        !extract_camera_pose(vp_prev, proj_prev, p_prev, f_prev)) {
        state.reset();
        return is_camera_cut_detail(reproject, proj_now, proj_prev, detail);
    }
    CutDetail d{};
    // 1. Instant FOV snap (> 1.45x)
    if (proj_now[0] > 0.0f && proj_prev[0] > 0.0f && proj_now[5] > 0.0f && proj_prev[5] > 0.0f) {
        const float rx = proj_now[0] / proj_prev[0];
        const float ry = proj_now[5] / proj_prev[5];
        const float mr = std::max(std::max(rx, 1.0f / rx), std::max(ry, 1.0f / ry));
        d.fov_ratio = mr;
        if (mr > 1.45f) {
            d.kind = 1;
            state.reset();
            if (detail) *detail = d;
            return true;
        }
    }
    // 2. Symmetric 3D view-direction snap (> 45 deg in a single frame)
    const float cos_a = std::max(-1.0f, std::min(1.0f, f_now[0] * f_prev[0] + f_now[1] * f_prev[1] + f_now[2] * f_prev[2]));
    d.rot_val = std::acos(cos_a) * 57.2957795f;
    if (cos_a < 0.70710678f) {
        d.kind = 2;
        state.reset();
        if (detail) *detail = d;
        return true;
    }
    // 3. Position teleport / velocity discontinuity
    const float dp[3] = {p_now[0] - p_prev[0], p_now[1] - p_prev[1], p_now[2] - p_prev[2]};
    const float dist = std::sqrt(dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]);
    const float dv = state.has_vel
                         ? std::sqrt((dp[0] - state.prev_dp[0]) * (dp[0] - state.prev_dp[0]) +
                                     (dp[1] - state.prev_dp[1]) * (dp[1] - state.prev_dp[1]) +
                                     (dp[2] - state.prev_dp[2]) * (dp[2] - state.prev_dp[2]))
                         : dist;
    d.pos_val = dist;
    if (dist > 15.0f || (dist > 6.0f && dv > 4.0f) || (state.has_vel && dv > 5.0f)) {
        d.kind = 3;
        state.reset();
        if (detail) *detail = d;
        return true;
    }
    state.prev_dp[0] = dp[0], state.prev_dp[1] = dp[1], state.prev_dp[2] = dp[2];
    state.has_vel = true;
    if (detail) *detail = d;
    return false;
}

} // namespace mkwvk::dlss_math
#endif
