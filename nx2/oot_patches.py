"""Changes to the lifted C for Ocarina of Time, applied by lift.py after it writes the code (and by hand: python -I nx2/oot_patches.py).

Each is a runtime switch where it can be, so the game's own path stays reachable.

- Dynamic resolution (Lichii's built-in "Max Resolution" patch, main+0x805BD0): the engine's config flag at +0x94 picks the path that
  follows the GPU-time controller; with hos_fixed_resolution set it takes the other path, the 3D at full scale. The controller made
  a new set of render targets at each size, ~11 images a frame at times, and held the GPU near its budget.
- Text speed (the Insert menu's "Text speed"): f_80b1e140 (main+0xafe140) steps a text pane's letter animation, the
  LetterAnimControl of the panes with "LetterAnimOn" user data (dialogue, Navi, signs). Its time argument (s0) moves the
  letters' clock (+0x60 += rate +0x4c * time, the rate from the message's speed tag) and the pauses' timer (+0x58 -= time);
  hos_text_scale multiplies it, 1.0 as shipped. The auto-advance timer (+0x5c, before) keeps the game's time. A huge
  scale shows a page at once (one frame per pause), as the game's own skip on A (+0x72 = 2, f_80794b00) without its flags.
- The fixed path's scale (hos_fixed_scale_bits: the Insert menu's Resolution) reaching the 3D, in the caller f_831f3200
  (main+0x31d3200). It recomputes the 3D's scale (+0xe5c = scale * +0xe58 / +0xe50) only while +0xe2c bit 3 is set. The dynamic
  path sets it on a level change; the fixed path's flag 1 calls f_831f41d0, whose bit 3 the apply block clears in the same frame,
  before any recompute. So the fixed path kept the dynamic path's last scale (0.75 docked: 1536x864 at every setting). Flag 1 now
  also asks for the recompute, and on the fixed path the flags +0xe20 bits 3/4 (a hardcoded 0.75 / 0.5 in place of the scale)
  are not looked at.
- Camera speed (the Insert menu's "Camera speed", the supported build only): the player camera's update (f_80644c80) turns the
  camera each frame by the speeds the right stick's turn functions return in s0; hos_camera_scale multiplies them at each of
  their returns, 1.0 as shipped. Even the fastest of the game's own camera speeds turned slowly for players.
- The OptimizeChangeBank thread's allocations tried again when their heap is full (host/oot_heap_retry.c): f_804566e0's two
  calls of f_80522050, its GPU memory (GPU_ALLOC_SITES), its two tryAllocs of CPU buffers (HEAP_ALLOC_SITES), and (Longshot
  #2452) the tryAllocs of the objects and buffers made for it further down (OBJECT_ALLOC_SITES). They went on with a null
  pointer and crashed writing through it (issues 1697, 2437). One that came from a parent hands the rest of its build to that
  parent, and f_804566e0's two reads of its heap get the build's own (REST_OWN_SITES, REST_END_SITES). The supported build only.
- The Voice Language option kept after a restart (host/oot_voice.c): the voice resource's update (f_80a9ca30) asks
  GameDataMgr whether the option was written (f_80a9d1c0) and applies it only then; option.sav's value replaces the
  option without a write, so a saved choice was never applied (issue 430). The call goes through hos_oot_voice_option,
  which also says yes when the option's value is not the one of the update before. The supported build only.
- Sprint (host/oot_sprint.c; Longshot #2038, ported 2026-11-24): two places load Link's input flags, whose bit 4 is the dash
  input, the game's own run after a roll: his movement update (f_804caa80, at 0x804ce798, for the sprint's start and keep tests)
  and his stance and camera update (f_80c225d0, at 0x80c27f3c). A call right after each load (hos_sprint_link,
  hos_sprint_stance) ORs the bit in while Sprint runs. A and the game's buttons are left alone.
- Ocarina note controls: the note-wait action's start (f_828a9190) and tick (f_828a9280) report the wait to the host (hos_oc_wait, hos_oc_beat), which swaps the five notes for its own controls (host/nn_hid.c); a tick whose gates refuse reports no wait, so a dialogue keeps its buttons.
- (longshot #1814, c88f7044) The neighbouring map the OptimizeChangeBank thread preloads, kept while the game's choice only
  flickers (host/oot_ocb_hold.h): the preload manager's update (f_832b9880) picks one of the map's neighbours each frame and
  a change cancels the one loading or loaded; a choice flickering between two (Castle Town's market) reloaded them over and
  over with Link on one spot. Its choice goes through hos_oot_ocb_pick, which takes another neighbour only once it stays the
  choice HOS_OCB_HOLD_MS (2000; 0 or off: the game's own at every frame).
- (longshot #1478) The texture data heap's compaction asked for once in a while (host/oot_tex_compact.h): the manager's
  per-frame step (f_80797240) asks the Compaction thread for a round whenever none runs, and each texture a round moved is
  made again; hos_oot_tex_compact_due says whether it may ask now (HOS_TEX_COMPACT_MS: once a second as shipped, 0 at every
  frame, the game's own). The round itself is untouched.
- (longshot #1662) The game's job barriers waiting for their work (host/oot_barrier.h): three parallel-for jobs (f_800998a0,
  f_800738e0, f_8007e200) sleep 20 us and look again while the masks they poll are not full; the sleep is hos_oot_barrier_wait,
  which ends when a polled word moves, and each OR into such a word wakes the waiters (hos_oot_barrier_wake). On by default;
  HOS_OOT_BARRIER_WAIT=0, the sleeps as lifted.
"""
import collections
import glob
import os
import re
import sys
import whole_write   # (rewrites written beside and moved over: issue 1197)

DECL = "extern volatile int hos_fixed_resolution;\nextern volatile int hos_dynres_runs;\nextern volatile uint32_t hos_fixed_scale_bits;\n"
OLD = "if (!((c->x[8] >> 0) & 1)) { goto L_8082640c; }"
NEW = "if (hos_fixed_resolution || !((c->x[8] >> 0) & 1)) { goto L_8082640c; }\n    hos_dynres_runs++;"
LABEL = "L_8082640c:;"
SCALE_OLD = "c->x[9] = 0x3f800000ULL;"
SCALE_NEW = "c->x[9] = hos_fixed_scale_bits;"   # (the fixed path's scale, 1.0 as shipped)
DECL2 = "extern volatile int hos_fixed_resolution;\nextern volatile uint64_t hos_res_module;\nextern volatile uint32_t hos_fixed_scale_bits;\n"
APPLY_OLD = "L_831f3efc:;\n    c->x[9]=recomp_load32(c,c->x[20] + 3628);"
APPLY_NEW = "L_831f3efc:;\n    if (hos_fixed_resolution) {   /* (only while +0xe5c is not the chosen scale: a recompute every frame remade the targets) */\n        union { uint32_t u; float f; } now = {(uint32_t)recomp_load32(c,c->x[20] + 3676)}, want = {hos_fixed_scale_bits},\n            e50 = {(uint32_t)recomp_load32(c,c->x[20] + 3664)}, e58 = {(uint32_t)recomp_load32(c,c->x[20] + 3672)};\n        const float d = now.f - (e50.f != 0 ? want.f * e58.f / e50.f : want.f);\n        if (d > 1e-4f || d < -1e-4f) c->x[8] |= 8;\n    }\n    c->x[9]=recomp_load32(c,c->x[20] + 3628);"
FLAGS_OLD = "L_831f3f08:;\n    c->x[8]=recomp_load64(c,c->x[20] + 3616);\n"
FLAGS_NEW = FLAGS_OLD + "    hos_res_module = c->x[20];\n    if (hos_fixed_resolution) c->x[8] &= ~0x18ULL;\n"


def fixed_scale(t):
    """The fixed path's scale reaching the 3D (the Resolution row). (t, 1) when applied here"""
    if APPLY_OLD not in t or FLAGS_OLD not in t:
        return t, 0
    t = t.replace(APPLY_OLD, APPLY_NEW, 1).replace(FLAGS_OLD, FLAGS_NEW, 1)
    return t.replace('#include "a64.h"\n', '#include "a64.h"\n' + DECL2, 1), 1

TEXT_DECL = "extern volatile float hos_text_scale;\nextern void hos_oot_text_pane(Ctx *c, uint64_t anim);\n"
LIFE_BUILD_ID = "e0f3ccfaf50065ae4ea01eb5aeb13b1a45da3348"
LIFE_HEAD = "void f_804bd8c0(Ctx *__restrict A64_NOESC c) {\n"
MOVE_HEAD = "void f_82c415e0(Ctx *__restrict A64_NOESC c) {\n"
# The new-game opening (host/hos_main.c hos_oot_opening), this build's functions only. The request is still sent.
# The two movies are not started, and the opening's skip query is answered yes.
OPENING_REQUEST_HEAD = "void f_80d9a820(Ctx *__restrict A64_NOESC c) {\n"
OPENING_TIMELINE_HEAD = "void f_83b5bfb0(Ctx *__restrict A64_NOESC c) {\n"
OPENING_QUERY_HEAD = "void f_80de6cb0(Ctx *__restrict A64_NOESC c) {\n"
OPENING_REQUEST = "    hos_oot_opening(c, 0);   /* (nx2/oot_patches.py: skip the new-game opening) */\n"
OPENING_TIMELINE = "    if (hos_oot_opening(c, 1)) return;   /* (nx2/oot_patches.py: the opening's movies) */\n"
OPENING_QUERY = "    if (hos_oot_opening(c, 2)) return;   /* (nx2/oot_patches.py: the opening's skip edge) */\n"
OPENING_DECL = "extern int hos_oot_opening(Ctx *c, int mode);\n"
MOVE_ANCHOR = ("if (((c->x[8] >> 1) & 1)) { goto L_82c41748; }\n")
MOVE_MATRIX = "L_82c41778:;\n"
WARP_HEAD = "void f_806d2530(Ctx *__restrict A64_NOESC c) {\n"
WARP_ANCHOR = "{ uint64_t _t = c->x[8]; c->x[30] = 0x806d25c8ULL; A64_ICALL(c, _t); }\n"
VIEW_HEAD = "void f_804e48c0(Ctx *__restrict A64_NOESC c) {\n"
# (the head of the view's loop: a bare label, since nx2/poll.py puts the interrupt poll before each backward goto; with the
# poll after the label in C lifted before that)
VIEW_ANCHORS = ("L_804e5068:;\n", "L_804e5068:; A64_POLL(c);\n")
LIFE_CAS = ("{ uint64_t _a = c->x[13]; uint32_t _e = (uint32_t)c->x[11]; "
            "__atomic_compare_exchange_n((uint32_t *)A64_PTR(_a), &_e, (uint32_t)c->x[12], "
            "0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); A64_MARK(_a, 4); c->x[11] = (uint64_t)_e; }")


def patch_life(source):
    start = source.find(LIFE_HEAD)
    if start < 0:
        return None
    end = source.find("\n}", start)
    if end < 0 or source[start:end].count(LIFE_CAS) != 2:
        return None
    if "hos_oot_damage(" in source[start:end]:
        return source
    # x19 is the actor. Confirm its type and life pointer before scaling this write.
    guard = ("    if ((uint32_t)c->x[12] < (uint32_t)c->x[11] &&\n"
             "        hos_oot_is_player(c, c->x[19]) &&\n"
             "        c->x[13] == recomp_load64(c,c->x[19] + 7184) + 8)\n"
             "        c->x[12] = hos_oot_damage((uint32_t)c->x[11], (uint32_t)c->x[12], {hit});\n")
    # The first CAS is damage: x9 still holds the full hit, before life was clamped.
    # The second is healing: x9 has another meaning there; keep its guarded delta.
    sites = source[start:end].split(LIFE_CAS)
    body = (sites[0] + guard.replace("{hit}", "(uint32_t)c->x[9]") + LIFE_CAS + sites[1] +
            guard.replace("{hit}", "(uint32_t)c->x[11] - (uint32_t)c->x[12]") + LIFE_CAS + sites[2])
    return (source[:start] + body + source[end:]).replace(
        '#include "a64.h"\n', '#include "a64.h"\nextern uint32_t hos_oot_damage(uint32_t old, uint32_t next, uint32_t hit);\n'
        'extern int hos_oot_is_player(Ctx *c, uint64_t actor);\n', 1)


def patch_movement(source):
    start = source.find(MOVE_HEAD)
    if start < 0:
        return None
    end = source.find("\n}", start)
    if end < 0 or source[start:end].count(MOVE_ANCHOR) != 1 or source[start:end].count(MOVE_MATRIX) != 1:
        return None
    bypass = ("    hos_oot_lift_player(c, c->x[19]);\n"
              + MOVE_ANCHOR)
    body = source[start:end].replace(MOVE_ANCHOR, bypass, 1).replace(
        MOVE_MATRIX, MOVE_MATRIX + "    hos_oot_flight_pose(c, c->x[19], c->x[25]);\n", 1)
    source = source[:start] + body + source[end:]
    return source.replace('#include "a64.h"\n', '#include "a64.h"\n'
                          'extern void hos_oot_lift_player(Ctx *c, uint64_t actor);\n'
                          'extern void hos_oot_flight_pose(Ctx *c, uint64_t actor, uint64_t matrix);\n', 1)


def patch_flight_rotation(source):
    start = source.find(WARP_HEAD)
    if start < 0:
        return None
    end = source.find("\n}", start)
    body = source[start:end]
    if end < 0 or body.count(WARP_ANCHOR) != 1:
        return None
    body = body.replace(WARP_ANCHOR, "    hos_oot_flight_rotation(c, c->x[0], c->x[1]);\n" + WARP_ANCHOR)
    return (source[:start] + body + source[end:]).replace(
        '#include "a64.h"\n', '#include "a64.h"\n'
        'extern void hos_oot_flight_rotation(Ctx *c, uint64_t controller, uint64_t matrix);\n', 1)


def patch_view(source):
    start = source.find(VIEW_HEAD)
    if start < 0:
        return None
    end = source.find("\n}", start)
    body = source[start:end]
    if end < 0:
        return None
    for anchor in VIEW_ANCHORS:
        if body.count(anchor) == 1:
            break
    else:
        return None
    body = body.replace(anchor, anchor + "    hos_oot_free_view(c, c->x[20]);\n")
    return (source[:start] + body + source[end:]).replace(
        '#include "a64.h"\n', '#include "a64.h"\nextern void hos_oot_free_view(Ctx *c, uint64_t view);\n', 1)

# Movement speed (the Debug tab's row, host/hos_main.c hos_oot_cct_speed): a character controller's forward speed (s0), on its way
# to *(controller+40)+472, which the physics step moves the body by with its collisions. The host scales it for Link's controller
# while the row is above 1x. Three places set it: f_809552f0, the move Link's own walk, run and swim go through (a direction at
# x1, the speed in metres a frame), at its two calls of the setter, each after it took the controller into x0; and the setter
# itself, f_80559df0 (the controller's vtable +0x70), with f_80964bf0, which takes the CCT component and inlines that setter
# (OneShotPhysicsCctSetForwardSpeedMpf and others). The first inlines the setter too, so no speed is scaled twice. Only a walk's,
# run's or swim's speed is scaled: a climb up a ledge goes through f_809552f0 too, at some 55 m/s for a frame, and scaled it threw
# Link past the ledge.
SPEED_HOOK = ("    hos_oot_cct_speed(c, c->x[0], %d);   /* (nx2/oot_patches.py: movement speed; x0 the controller, s0 the speed, "
              "in metres a %s) */\n")
SPEED_PLACES = (   # (the function's head, the text in it the hook follows, and 1 when s0 is a second's speed, 0 a frame's)
    ("void f_809552f0(Ctx *__restrict A64_NOESC c) {\n", "L_80955424:;\n    c->x[0]=recomp_load64(c,c->x[8] + 8);\n", 0),
    ("void f_809552f0(Ctx *__restrict A64_NOESC c) {\n", "L_809554dc:;\n    c->x[0]=recomp_load64(c,c->x[8] + 8);\n", 0),
    ("void f_80559df0(Ctx *__restrict A64_NOESC c) {\n", "void f_80559df0(Ctx *__restrict A64_NOESC c) {\n", 1),
    ("void f_80964bf0(Ctx *__restrict A64_NOESC c) {\n", "void f_80964bf0(Ctx *__restrict A64_NOESC c) {\n    c->x[0]=recomp_load64(c,c->x[0] + 8);\n", 1),
)


def patch_cct_speed(source):
    """The forward speed's places in this file hooked: (source, how many are hooked now), None when none of them is here"""
    if not any(head in source for head, _, _ in SPEED_PLACES):
        return None
    n = 0
    for head, anchor, per_second in SPEED_PLACES:
        hook = SPEED_HOOK % (per_second, "second" if per_second else "frame")
        start = source.find(head)
        if start < 0:
            continue
        end = source.find("\n}", start)
        body = source[start:end]
        if body.count(anchor + hook) == 1:
            n += 1
        elif end >= 0 and body.count(anchor) == 1:
            source = source[:start] + body.replace(anchor, anchor + hook, 1) + source[end:]
            n += 1
    if n and "extern void hos_oot_cct_speed(" not in source:
        source = source.replace('#include "a64.h"\n', '#include "a64.h"\nextern void hos_oot_cct_speed(Ctx *c, uint64_t controller, int per_second);\n', 1)
    return source, n


# Native mouse look (host/mouse_native.c): the player camera's update, f_80644c80 (a virtual method, the camera in x0), hands
# its camera to the host before anything else, on the game's thread, once a frame; with the menu's Mouse camera on the mouse's
# motion turns the camera's yaw (+0x1a4) and pitch (+0x18c) there, before the camera reads its input.
CAM_HEAD = "void f_80644c80(Ctx *__restrict A64_NOESC c) {\n"


def patch_opening(source):
    """The supported build's three functions (a request, the timeline start, the skip query). None when this file has
    none of them. A file patched before is left as it is."""
    heads = ((OPENING_REQUEST_HEAD, OPENING_REQUEST), (OPENING_TIMELINE_HEAD, OPENING_TIMELINE),
             (OPENING_QUERY_HEAD, OPENING_QUERY))
    found = 0
    for head, line in heads:
        start = source.find(head)
        if start < 0:
            continue
        found += 1
        if line not in source:
            at = start + len(head)
            source = source[:at] + line + source[at:]
    if not found:
        return None
    if OPENING_DECL not in source:
        source = source.replace('#include "a64.h"\n', '#include "a64.h"\n' + OPENING_DECL, 1)
    return source


def patch_mouse_camera(source):
    start = source.find(CAM_HEAD)
    if start < 0:
        return None
    if "hos_mouse_camera(c->x[0]);" in source:   # (made before: a lift patched again)
        return source
    at = start + len(CAM_HEAD)
    source = source[:at] + "    hos_mouse_camera(c->x[0]);   /* (nx2/oot_patches.py: native mouse look) */\n" + source[at:]
    return source.replace('#include "a64.h"\n', '#include "a64.h"\nextern void hos_mouse_camera(uint64_t camera);\n', 1)


# The camera's state-3 yaw follow: after f_80642c80's authored heading override (the branch to 0x806492c4), the block at
# 0x8064720c derives a heading from Link's movement and eases yaw (+0x1a4) through f_80642410 at 0x806475e4. Skip only
# the movement path, restoring x25's parameter base as that path does, and join the other yaw paths at 0x80645ad8.
# State 4's stick, state 2's explicit recenter and authored heading overrides stay intact; pitch and collision follow.
CAM_FOLLOW_ANCHOR = "L_8064720c:;\nif (!c->z) { goto L_806492c4; }\n"
CAM_FOLLOW_JOIN = "L_80645ad8:;"
CAM_FOLLOW_HOOK = ("    if (hos_disable_camera_centering()) { c->x[25] = c->x[26]; goto L_80645ad8; }"
                   "   /* (nx2/oot_patches.py: disable camera centering) */\n")


def patch_camera_centering(source):
    start = source.find(CAM_HEAD)
    if start < 0:
        return None
    end = source.find("\n}", start)
    if end < 0:
        return None
    body = source[start:end]
    if body.count(CAM_FOLLOW_ANCHOR) != 1 or body.count(CAM_FOLLOW_JOIN) != 1:
        return None
    if CAM_FOLLOW_HOOK in body:
        return source
    body = body.replace(CAM_FOLLOW_ANCHOR, CAM_FOLLOW_ANCHOR + CAM_FOLLOW_HOOK, 1)
    return (source[:start] + body + source[end:]).replace(
        '#include "a64.h"\n', '#include "a64.h"\nextern int hos_disable_camera_centering(void);\n', 1)


MENU_FOCUS_HEAD = "void f_802ed660(Ctx *__restrict A64_NOESC c) {\n"


def patch_menu_focus(source):
    """f_802ed660, a menu screen's handler of a pane getting the focus (host/oot_menu.c), calls
    hos_oot_menu_focus first, with the screen, the pane and its caller's return address"""
    start = source.find(MENU_FOCUS_HEAD)
    if start < 0:
        return None
    if "hos_oot_menu_focus(c," in source:   # (made before: a lift patched again)
        return source
    at = start + len(MENU_FOCUS_HEAD)
    hook = "    hos_oot_menu_focus(c, c->x[0], c->x[1], c->x[30]);   /* (nx2/oot_patches.py: the menus' focus) */\n"
    return (source[:at] + hook + source[at:]).replace(
        '#include "a64.h"\n', '#include "a64.h"\nextern void hos_oot_menu_focus(Ctx *c, uint64_t screen, uint64_t pane, uint64_t lr);\n', 1)


MENU_TICK_HEAD = "void f_802f1380(Ctx *__restrict A64_NOESC c) {\n"


def patch_menu_tick(source):
    """f_802f1380, a menu screen's update (each frame, before the screen's UI controller: +56, its vtable's
    +16), calls hos_oot_menu_tick first with the screen: the game's menus' mouse (host/oot_menu.c)"""
    start = source.find(MENU_TICK_HEAD)
    if start < 0:
        return None
    if "hos_oot_menu_tick(c," in source:   # (made before: a lift patched again)
        return source
    at = start + len(MENU_TICK_HEAD)
    hook = "    hos_oot_menu_tick(c, c->x[0]);   /* (nx2/oot_patches.py: the menus' mouse) */\n"
    return (source[:at] + hook + source[at:]).replace(
        '#include "a64.h"\n', '#include "a64.h"\nextern void hos_oot_menu_tick(Ctx *c, uint64_t screen);\n', 1)


TEXT_DRAW_HEAD = "void f_8152b670(Ctx *__restrict A64_NOESC c) {\n"
TEXT_LAYOUT_HEAD = "void f_8152aec0(Ctx *__restrict A64_NOESC c) {\n"
GLYPH_HEAD = "void f_81680c60(Ctx *__restrict A64_NOESC c) {\n"


def _hook_head(source, head, call, decl):
    """call put first in the function that starts with head, once, and decl declared; None without the function"""
    start = source.find(head)
    if start < 0:
        return None
    if call.split("(")[0] + "(" in source:   # (made before: a lift patched again)
        return source
    at = start + len(head)
    return (source[:at] + call + source[at:]).replace('#include "a64.h"\n', '#include "a64.h"\n' + decl, 1)


def patch_text_draw(source):
    """f_8152b670, a text box's draw (x0 the box: each time the game shows it), calls hos_prompts_text_draw first with the box: the
    button prompts changed while the game runs, the box's codes for them rewritten and the box marked to be laid out again
    (host/prompts.c)"""
    return _hook_head(source, TEXT_DRAW_HEAD,
                      "    hos_prompts_text_draw(c->x[0]);   /* (nx2/oot_patches.py: the button prompts changed) */\n",
                      "extern void hos_prompts_text_draw(uint64_t box);\n")


def patch_text_layout(source):
    """f_8152aec0, a text box's layout (x0 the box: it lays its text out again when its status says so, at +8: bit 0x20000),
    calls hos_prompts_text_layout first with the box: the button prompts changed while the game runs, the box's codes for them
    rewritten and the box laid out again (host/prompts.c)"""
    return _hook_head(source, TEXT_LAYOUT_HEAD,
                      "    hos_prompts_text_layout(c->x[0]);   /* (nx2/oot_patches.py: the button prompts changed) */\n",
                      "extern void hos_prompts_text_layout(uint64_t box);\n")


def patch_glyph(source):
    """f_81680c60, FreeType's ft_smooth_render (x1 the glyph slot), calls hos_prompts_glyph first with the slot: where the game
    keeps the button prompts' font, for a change while it runs (host/prompts.c)"""
    return _hook_head(source, GLYPH_HEAD,
                      "    hos_prompts_glyph(c->x[1]);   /* (nx2/oot_patches.py: where the button prompts' font is) */\n",
                      "extern void hos_prompts_glyph(uint64_t slot);\n")


ZSTD_HEAD = "void f_80115c80(Ctx *__restrict A64_NOESC c) {\n"
ZSTD_CALL = "    if (hos_zstd_stream(c)) return;   /* (nx2/oot_patches.py: HOS_NATIVE_ZSTD, the host's libzstd) */\n"


def patch_zstd_stream(source):
    """f_80115c80, the game's zstd stream decode of one compressed chunk (x0 the stream object, x1 and x2 the chunk, x3 the
    DDict or 0; its job loop f_80115bf0 calls it for each chunk read), returns at once when hos_zstd_stream did the call:
    with HOS_NATIVE_ZSTD on, the host's libzstd decodes the stream (host/hos_zstd.c); off, the function runs as lifted"""
    start = source.find(ZSTD_HEAD)
    if start < 0:
        return None
    if ZSTD_CALL in source:   # (made before: a lift patched again)
        return source
    at = start + len(ZSTD_HEAD)
    return (source[:at] + ZSTD_CALL + source[at:]).replace('#include "a64.h"\n', '#include "a64.h"\nint hos_zstd_stream(Ctx *c);\n', 1)


ZSTD_FRAMES_HEAD = "void f_8010b380(Ctx *__restrict A64_NOESC c) {\n"
ZSTD_FRAMES_CALL = ("    if (hos_zstd_frames(c)) return;   /* (nx2/oot_patches.py: HOS_NATIVE_ZSTD_FRAMES, the host's libzstd) */\n")


def patch_zstd_frames(source):
    """f_8010b380, zstd's decompressMultiFrame in the game (x0 the context, x1 and x2 the output and its room, x3 and x4 the
    frames, x5 and x6 a raw dictionary, x7 the DDict or 0; the resource loaders' whole-buffer decode), returns at once when
    hos_zstd_frames did the call: with HOS_NATIVE_ZSTD_FRAMES on, the host's libzstd decodes the frames (host/hos_zstd.c);
    off, the function runs as lifted"""
    start = source.find(ZSTD_FRAMES_HEAD)
    if start < 0:
        return None
    if ZSTD_FRAMES_CALL in source:   # (made before: a lift patched again)
        return source
    at = start + len(ZSTD_FRAMES_HEAD)
    return (source[:at] + ZSTD_FRAMES_CALL + source[at:]).replace('#include "a64.h"\n',
                                                                  '#include "a64.h"\nextern int hos_zstd_frames(Ctx *c);\n', 1)


TEXT_HEAD = "void f_80b1e140(Ctx *__restrict A64_NOESC c) {"
# (the letters' block: past the early returns, the auto-advance timer and the hidden / no-text checks; reached once a call)
TEXT_OLD = ("L_80b1e1b4:;\n"
            "    c->x[9]=recomp_load16(c,c->x[19] + 110);\n"
            "if ((uint32_t)c->x[9] == 0) { goto L_80b1e18c; }\n")
# (the same block in a build with interrupt polls: nx2/poll.py puts the poll before each backward goto, as a block)
TEXT_OLD_POLLED = TEXT_OLD.replace("{ goto L_80b1e18c; }", "{ { A64_POLL(c); goto L_80b1e18c; } }")
TEXT_ADD = ("    if (hos_text_scale != 1.0f) { float _t; uint32_t _u; memcpy(&_t,c->vreg[0],4); _t *= hos_text_scale; "
            "memcpy(&_u,&_t,4); a64_vset64(c->vreg[0],_u); }   /* (nx2/oot_patches.py: text speed) */\n"
            "    hos_oot_text_pane(c, c->x[19]);   /* (nx2/oot_patches.py: text size; x19 the LetterAnimControl) */\n")
TEXT_NEW = TEXT_OLD + TEXT_ADD


def patch_dynres(s):
    if OLD not in s:
        return None
    s = s.replace(OLD, NEW, 1)
    at = s.index(LABEL)
    scale = s.index(SCALE_OLD, at)
    s = s[:scale] + SCALE_NEW + s[scale + len(SCALE_OLD):]
    return s.replace('#include "a64.h"\n', '#include "a64.h"\n' + DECL, 1)


# The frame's real time in place of the nominal rate, for a Frame rate cap above 60 (host/nn_vi.c hos_frame_seconds_bits; 0, as
# at a cap of 60: the game's own divide, nothing changes). The engine has two places where its integer nominal rate (+0x2c8 of
# the graphics module) becomes a time step, both a float divide "base / nominal":
# - f_80706be0: the frame's step, base 60.0 (30.0 in the half-rate mode), added to the game clock (the double at
#   [x19+0xd58], in 1/60 s) and handed on as the frame's seconds;
# - f_83b6ea90: the global step (60.0 / nominal, a float in .data) the rest of the engine reads.
# The engine's own rate is 60 / <whole display intervals>, never above 60, and its controller puts 60 back over a higher value
# written from outside before either divide runs: above 60 fps every frame still stepped 1/60 s and the game ran fps / 60 times
# too fast. With the host's measured frame time the step is base * seconds, whatever the rate. hos_step_probe: f_80706be0's
# x19, which tells the host the hook is in this build and gives it the game clock for its log (HOS_FPS_LOG=1).
STEP_SITES = (("void f_80706be0(Ctx *__restrict A64_NOESC c) {\n", 8, "\n    hos_step_probe = c->x[19];"),
              ("void f_83b6ea90(Ctx *__restrict A64_NOESC c) {\n", 0, ""))
STEP_OLD = "    _v=a64_fpx_div32_div32(c,_a,_b);\n    a64_vset64(c->vreg[%d],_v);}"
STEP_HOOK = ("    _v=a64_fpx_div32_div32(c,_a,_b);\n"
             "    { const uint32_t _hs = hos_frame_seconds_bits; if (_hs) { float _base, _secs; uint32_t _w; memcpy(&_base,&_a,4); "
             "memcpy(&_secs,&_hs,4); _base *= _secs; memcpy(&_w,&_base,4); _v = _w; } }   /* (base * the frame's seconds: nx2/oot_patches.py) */\n"
             "    a64_vset64(c->vreg[%d],_v);}")
STEP_MARK = "hos_frame_seconds_bits; if (_hs)"   # (once per divide with the hook)
STEP_DECL = "extern volatile uint32_t hos_frame_seconds_bits;\nextern volatile uint64_t hos_step_probe;\n"


def patch_frame_seconds(s):
    """The host's frame time at the step divides of f_80706be0 and f_83b6ea90: (s, the sites patched here). A site whose
    function is not in the file, is patched already, or whose code differs (another game version) is left as it is."""
    done = 0
    for head_text, reg, extra in STEP_SITES:
        head = s.find(head_text)
        if head < 0:
            continue
        end = s.find("\nvoid f_", head + len(head_text))
        body = s[head:end if end >= 0 else len(s)]
        old, new = STEP_OLD % reg, STEP_HOOK % reg + extra
        if new in body or body.count(old) != 1 or body.count("a64_fpx_div32_div32") != 1:
            continue
        at = head + body.index(old)
        s = s[:at] + new + s[at + len(old):]
        done += 1
    if done and STEP_DECL not in s:
        s = s.replace('#include "a64.h"\n', '#include "a64.h"\n' + STEP_DECL, 1)
    return s, done


def unpatch_frame_seconds(s):
    """s without the hook, as the lift wrote it: for a lift where only one of the two divides was found (apply)"""
    for _, reg, extra in STEP_SITES:
        s = s.replace(STEP_HOOK % reg + extra, STEP_OLD % reg)
    return s if STEP_MARK in s else s.replace(STEP_DECL, "", 1)   # (a hook of another shape stays, with its declarations)


# A movie's frame count above a 60 cap. The game's movie player counts its updates while a movie plays (f_83b7c710: one more
# at +760 of the player each frame), and a cutscene that shows a movie takes that count as its timeline's frame (f_83b5ec10,
# f_83b5e9a0): the narration, the rumble and the cutscene's end are placed by it. The movie itself follows the clock, so above
# 60 fps those cues ran ahead of the picture, fps / 60 times too fast (issue 1742). The count now grows by the frames' time, as
# the game's clock does (hos_movie_frames, host/nn_vi.c: 1 as before while the host gives no frame time).
MOVIE_HEAD = "void f_83b7c710(Ctx *__restrict A64_NOESC c) {\n"
# (the load and the add alone: the store after them is rewritten by the page marks' pass, which runs after these edits)
MOVIE_OLD = ("    c->x[8]=recomp_load32(c,c->x[20] + 760);\n"
             "    { uint64_t _a=c->x[8], _b=1ULL; uint64_t _r=_a+_b; _r&=0xFFFFFFFFULL; c->x[8]=_r; }\n")
MOVIE_NEW = MOVIE_OLD.replace("_b=1ULL", "_b=hos_movie_frames(c->x[20])")
MOVIE_DECL = "uint32_t hos_movie_frames(uint64_t player);\n"


def patch_movie_frames(s):
    """The movie player's count by the frames' time; None when the file has no such function, s unchanged when the function is
    there but its code differs (another game version) or has the patch already."""
    head = s.find(MOVIE_HEAD)
    if head < 0:
        return None
    end = s.find("\nvoid f_", head + len(MOVIE_HEAD))
    body = s[head:end if end >= 0 else len(s)]
    if body.count(MOVIE_OLD) != 1:
        return s
    at = head + body.index(MOVIE_OLD)
    s = s[:at] + MOVIE_NEW + s[at + len(MOVIE_OLD):]
    return s if MOVIE_DECL in s else s.replace('#include "a64.h"\n', '#include "a64.h"\n' + MOVIE_DECL, 1)


# Counters that add the frame step, or the step times a whole number, cut to whole frames (host/frame_whole.h). At 60 fps the step
# is 1; under a Frame rate cap above 60 it is the frame's own time, under 1 (0.42 at 144 fps), and the cut is 0 every frame:
# - f_80a87e50, the pick-up indicator above Link's head (a rupee, a Deku Stick): the count it shows (+864) moves toward the
#   wallet's (+860) by (int)(step * max(distance / 50, 1)) and the indicator fades when they meet. Cut to 0, it stayed at the old
#   count until a door or a talk replaced it (issue 1832).
# - f_800672e0, the water renderer: its ripple simulation runs (int)step times the water's substeps (+76 of the pass) each frame.
#   Cut to 0, the rings Link and the actors make in water stood still above 60 fps. Found by atk3001 for Lichii (zortos293/
#   Lichii#1152), as ported to Fritchii (Frizti/Fritchii d389685a4, 063dbb741): its remainder is kept per water object (x21).
# - f_803edf70, the time of day: each frame it adds (int)(2 * step) game seconds (+60) to the seconds of the day (+40, a day of
#   86400, then the day count +44). Cut, it added 1 a frame below 120 fps (the day slower: 83% at 100) and 0 above 120, where
#   the clock stood still and the sun swung back and forth over the frozen hour.
# - f_832b32b0, Scarecrow's Song playback: elapsed frames (+0x265fc) advance the saved note delays. Cut to 0, the song
#   waits on the same note until a slow frame lets the counter move (issue 2668).
# - f_832b6840, the eight-note recording (mode 10): the same elapsed counter is reset between notes and gaps, then saved
#   as their lengths. Cut to 0, their timing is lost even though the eight pitches are recorded. The mode-13 cut is separate.
# - f_832b2690, recording completion: after the eighth note starts, it times that note and writes its final delay into
#   the same recording. Its unsigned cut must carry too, or the saved eighth note has zero length and is not played.
# - f_80652cb0, the floor web (the Great Deku Tree's): it runs (int)step simulation steps a frame, clamped to 0..3.
#   Cut to 0, the web stayed rigid when Link landed on it above 60 fps, though it still held him
#   (https://github.com/NotRexed/Hookshot/issues/2667). Its remainder is kept per web (+2296), before the clamp.
# hos_frame_whole carries the fractions per counter while the frames' own time is the step, so each moves at the game's rate;
# otherwise it cuts as the game does. A site is added here once it is seen to misbehave in game. (A site's function, its code to
# replace, and the counter's address for its remainder.)
WHOLE_SITES = (
    # (the cut alone, the function's one: the multiply before it is a64_fpx_hot_mul32_fma32 in a lift where the function is
    # among A64_HOT_FUNCS)
    ("void f_80a87e50(Ctx *__restrict A64_NOESC c) {@",
     "    c->x[12]=recomp_fp_to_int(c->vreg[0][0]&UINT64_C(0xffffffff),32,32,1,3,c->fpcr,&c->fpsr);@",
     "c->x[19] + 864"),
    # (the cut alone, the function's one)
    ("void f_800672e0(Ctx *__restrict A64_NOESC c) {@",
     "    c->x[9]=recomp_fp_to_int(c->vreg[0][0]&UINT64_C(0xffffffff),32,32,1,3,c->fpcr,&c->fpsr);@",
     "c->x[21]"),
    # (the cut with the store after it: the function cuts into x8 the same way once more, in the branch that sets
    #  the time from another source)
    ("void f_803edf70(Ctx *__restrict A64_NOESC c) {@",
     "    c->x[8]=recomp_fp_to_int(c->vreg[0][0]&UINT64_C(0xffffffff),32,32,1,3,c->fpcr,&c->fpsr);@"
     "    recomp_store32(c,c->x[19] + 60,c->x[8]);@",
     "c->x[19] + 60"),
    ("void f_832b32b0(Ctx *__restrict A64_NOESC c) {@",
     "    c->x[8]=recomp_fp_to_int(c->vreg[0][0]&UINT64_C(0xffffffff),32,32,0,3,c->fpcr,&c->fpsr);@",
     "c->x[19] + 0x265fc"),
    # (the unsigned cut with the x10 addition: the other recording mode uses the same cut followed by an x12 addition)
    ("void f_832b6840(Ctx *__restrict A64_NOESC c) {@",
     "    c->x[8]=recomp_fp_to_int(c->vreg[0][0]&UINT64_C(0xffffffff),32,32,0,3,c->fpcr,&c->fpsr);@"
     "    { uint64_t _a=c->x[10],_b=((uint64_t)(uint32_t)(((uint32_t)(c->x[8])) << 0)),_r=_a+_b; _r&=0xFFFFFFFFULL; c->x[8]=_r; }@",
     "c->x[9]"),
    ("void f_832b2690(Ctx *__restrict A64_NOESC c) {@",
     "    c->x[8]=recomp_fp_to_int(c->vreg[0][0]&UINT64_C(0xffffffff),32,32,0,3,c->fpcr,&c->fpsr);@",
     "c->x[19] + 0x265fc"),
    # (the floor web's simulation steps: keep each object's fraction before the existing 0..3 clamp, issues 2667/2271)
    ("void f_80652cb0(Ctx *__restrict A64_NOESC c) {@",
     "    c->x[22]=recomp_fp_to_int(c->vreg[0][0]&UINT64_C(0xffffffff),32,32,1,3,c->fpcr,&c->fpsr);@",
     "c->x[19] + 2296"),
)
WHOLE_SITES = tuple((h.replace("@", "\n"), o.replace("@", "\n"), k) for h, o, k in WHOLE_SITES)
WHOLE_MARK = "/* (the step's whole frames: nx2/oot_patches.py) */"
WHOLE_DECL = "extern uint32_t hos_frame_whole(uint64_t at, uint32_t amount_bits);\n"


def whole_new(old, key):
    """old with its cut to whole frames (the one recomp_fp_to_int) made hos_frame_whole's for the counter at key"""
    lines = old.split("\n")
    for i, line in enumerate(lines):
        if "recomp_fp_to_int(c->vreg[0][0]" in line:
            reg = line.split("=", 1)[0]
            lines[i] = "%s=hos_frame_whole(%s, (uint32_t)c->vreg[0][0]);   %s" % (reg, key, WHOLE_MARK)
    return "\n".join(lines)


def patch_whole_frames(s):
    """The counters of WHOLE_SITES take hos_frame_whole's whole frames: (s, the sites patched here). A file without the function,
    one patched before, or one whose code differs (another game version) is left as it is."""
    done = 0
    for head_text, old, key in WHOLE_SITES:
        head = s.find(head_text)
        if head < 0:
            continue
        end = s.find("\n}\n", head)
        body = s[head:end if end >= 0 else len(s)]
        new = whole_new(old, key)
        if new in body or body.count(old) != 1:
            continue
        at = head + body.index(old)
        s = s[:at] + new + s[at + len(old):]
        done += 1
    if done and WHOLE_DECL not in s:
        s = s.replace('#include "a64.h"\n', '#include "a64.h"\n' + WHOLE_DECL, 1)
    return s, done


# Above a Frame rate cap of 60, two places that need whole 60 fps frames (host/oot_high_fps.h has why and the logic; at a cap of
# 60 the host hands back what the game computed):
# - the sound manager's job, f_80435300 (phase in w2; phase 0 loads the game step, [[slot]]+0x10, and hands it to the sound
#   engine): its head asks hos_oot_sound_gate whether to run now (60 Hz above 60 fps, the other phases following phase 0), and
#   the step it loads goes through hos_oot_sound_step (a whole one while the gate holds the job). After zortos293/Lichii PR #1289
#   (auz466), which does the same as a code patch for the emulator.
# - the physics solver's step count, set each update from the frame step in f_838ceb80 and f_838cfc10 (the same code in both):
#   hos_oot_solver_steps rounds it up instead of down, at least 1, so Link stays on moving platforms (issue 1798).
SOUND_HEAD = "void f_80435300(Ctx *__restrict A64_NOESC c) {\n"
SOUND_SLOT = "g_module_base + 0x80435000ULL + (int64_t)75927552"   # (the page of the step's pointer, whose +2192 holds it)
SOUND_OLD = ("    c->x[8]=" + SOUND_SLOT + ";\n"
             "    { uint64_t _r = ((uint64_t)0 | ((c->x[0]) << 0)); c->x[19] = _r; }\n"
             "    c->x[8]=recomp_load64(c,c->x[8] + 2192);\n"
             "    c->x[8]=recomp_load64(c,c->x[8] + 0);\n"
             "    { { uint64_t _v=recomp_load32(c,(c->x[8]+16ULL)); a64_vset64(c->vreg[0],_v); } }\n")
SOUND_NEW = SOUND_OLD.replace("uint64_t _v=recomp_load32(c,(c->x[8]+16ULL));",
                              "uint64_t _v=hos_oot_sound_step((uint32_t)recomp_load32(c,(c->x[8]+16ULL)));")
SOUND_GATE = ("    if (!hos_oot_sound_gate(c, (uint32_t)c->x[2], " + SOUND_SLOT + " + 2192)) return;"
              "   /* (nx2/oot_patches.py: the sound job at 60 Hz above 60 fps) */\n")
SOUND_DECL = "extern int hos_oot_sound_gate(Ctx *c, uint32_t phase, uint64_t slot);\nextern uint32_t hos_oot_sound_step(uint32_t step_bits);\n"
SOLVER_HEADS = ("void f_838ceb80(Ctx *__restrict A64_NOESC c) {\n", "void f_838cfc10(Ctx *__restrict A64_NOESC c) {\n")
# (the cut of frame step * steps a frame + 0.001, then its store into the solver: vreg 0 the float cut, vreg 1 the steps a frame)
SOLVER_OLD = ("    c->x[1]=recomp_fp_to_int(c->vreg[0][0]&UINT64_C(0xffffffff),32,32,1,3,c->fpcr,&c->fpsr);\n"
              "    recomp_store32(c,c->x[0] + 712,c->x[1]);\n")
SOLVER_NEW = SOLVER_OLD.replace(
    "    recomp_store32(", "    c->x[1]=hos_oot_solver_steps((uint32_t)c->x[1], (uint32_t)c->vreg[0][0], (uint32_t)c->vreg[1][0]);"
    "   /* (nx2/oot_patches.py: solver steps rounded up above 60 fps) */\n    recomp_store32(", 1)
SOLVER_DECL = "extern uint32_t hos_oot_solver_steps(uint32_t game, uint32_t scaled_bits, uint32_t per_frame_bits);\n"


def _function(s, head_text):
    """(start, end) of the function whose head is head_text, or None"""
    head = s.find(head_text)
    if head < 0:
        return None
    end = s.find("\nvoid f_", head + len(head_text))
    return head, end if end >= 0 else len(s)


def patch_sound_job(s):
    """The sound job's gate and step: (s, 1) when the job is in s with them (made now or before), (s, 0) when it is not here or
    its code differs (another game version: left as it is)"""
    at = _function(s, SOUND_HEAD)
    if at is None:
        return s, 0
    head, end = at
    body = s[head:end]
    if body.count(SOUND_NEW) == 1 and body.count(SOUND_GATE) == 1:
        return s, 1
    if body.count(SOUND_OLD) != 1 or SOUND_GATE in body:
        return s, 0
    body = body.replace(SOUND_OLD, SOUND_NEW, 1)
    body = SOUND_HEAD + SOUND_GATE + body[len(SOUND_HEAD):]
    s = s[:head] + body + s[end:]
    if SOUND_DECL not in s:
        s = s.replace('#include "a64.h"\n', '#include "a64.h"\n' + SOUND_DECL, 1)
    return s, 1


# (longshot #1662, 10fab152) The game's job barriers waiting for their masks instead of sleeping 20 us (host/oot_barrier.h has
# the protocol and why; HOS_OOT_BARRIER_WAIT, on by default). Three parallel-for jobs are run by several threads over one job
# block P: every pass over the job's items takes an item by an atomic OR into a claim mask in P and, the item done, ORs it into
# a done mask; a thread with nothing to take sleeps (SleepThread of the tick frequency / 50000: 20 us) and goes back to its
# loop, until the masks it polls are full. With the switch on the sleep is hos_oot_barrier_wait(P, the polled words' offsets,
# the values the loop's pass saw, the full mask), and each OR into a polled word is followed by hos_oot_barrier_wake(P) (P:
# the OR's own address less the word's offset); off (=0), the sleep runs as lifted and the wakes do nothing. What was matched,
# read from the lift of the supported build with every path followed back from each sleep:
#   f_800998a0 (P in x24 at each sleep, reloaded from its frame slot x29-96 only; the full mask stored at x29-100 once):
#     - sleep LR 0x8009a478, back to the outer loop's head 0x80099a00: polls the claim masks P+0x1f4 (after the yield at
#       0x8009a420) and P+0x1fc (at 0x8009a6f0) against x22, both read after the passes: the hook reads them at the call;
#     - sleep LR 0x8009b234, back to 0x8009a768: polls P+0x200 through its value at that loop's head (x25, or its copy at
#       sp+104 put back after the pass), against x22;
#     - sleep LR 0x8009aff0, back to 0x8009aa1c: polls P+0x208 through its value at that loop's head (x19, or its copy at
#       sp+72), against the full mask read again from x29-100;
#     - the ORs into P+0x1f4, P+0x1fc, P+0x200 (the pass that ends at the yield at 0x8009a420) and P+0x208 (the pass that
#       ends at 0x8009aa00): the only writes of those words in the function.
#   f_800738e0 (P in x19, the entry's x0: no other write of x19 reaches the sleep): sleep LR 0x800747ac, back to
#     0x80073e38, polls P+0x210 and P+0x218 through their values at that loop's head (x25, x28) against the full mask at
#     sp+16 (stored once); the ORs into them are in the two passes before the loop.
#   f_8007e200 (P in x26, put back from x23 after each item): sleep LR 0x8007e90c, back to 0x8007e6c0, polls P+0x220
#     through its value at that loop's head (x21) against ~x28 (x28: the inverted full mask, stored at sp+68 at entry); the
#     OR into it is in the pass before the loop, which can reach the sleep without a yield: so the wakes are at the ORs.
# A function is hooked only where every one of its places and marks is there once (another game version, or another lifter's
# text: left as it is, and the report warns), and then at all its places: a sleep never waits for a wake that is not there.
# (base PS5: checked against this tree's own rc.4 lift, work/lift/sa/gen code_000.c, before it was taken: see CHANGES-2026-11-19)
def _barrier_or(base, off, addr, value, between=""):
    """(the lifted OR into P+off, its address made from register base into register addr; the same with the wake after it)"""
    head = "    { uint64_t _a=c->x[%d], _b=%dULL; uint64_t _r=_a+_b; c->x[%d]=_r; }\n%s" % (base, off, addr, between)
    rmw = ("{ uint64_t _a = c->x[%d]; uint32_t *_p = (uint32_t *)A64_PTR(_a); uint32_t _o = __atomic_fetch_or(_p, (uint32_t)c->x[%d], "
           "__ATOMIC_SEQ_CST); A64_MARK(_a, 4); c->x[8] = (uint64_t)_o;" % (addr, value))
    return (head + rmw + " }\n",
            head + rmw + " if (hos_oot_barrier_on()) hos_oot_barrier_wake(_a - %dULL); }   /* (nx2/oot_patches.py: "
                         "HOS_OOT_BARRIER_WAIT) */\n" % off)


def _barrier_sleep(lr, then, wait):
    """(the sleep at its return address and the lines after it; the same with the wait in front of it)"""
    return ("c->x[30] = 0x%xULL; f_85106220(c);\n%s" % (lr, then),
            "c->x[30] = 0x%xULL; if (!hos_oot_barrier_on() || !hos_oot_barrier_wait(%s)) f_85106220(c);"
            "   /* (nx2/oot_patches.py: HOS_OOT_BARRIER_WAIT) */\n%s" % (lr, wait, then))


BARRIER_SITES = (   # (the function's head, the marks its code must have, its places: (lifted text, the text in its place))
    ("void f_800998a0(Ctx *__restrict A64_NOESC c) {\n",
     ("    c->x[8]=recomp_load32(c,c->x[24] + 500);\n    recomp_barrier();\n"
      "    { uint64_t _b=c->x[29]; int64_t _o=-100; c->x[22]=recomp_load32(c,(_b+_o)); }\n",
      "L_8009a6f0:;\n    c->x[8]=recomp_load32(c,c->x[24] + 508);\n",
      "L_8009a768:;\n    c->x[25]=recomp_load32(c,c->x[24] + 512);\n", "recomp_store32_sp(c,c->x[31] + 104,c->x[25]);",
      "c->x[25]=recomp_load32(c,c->x[31] + 104);",
      "L_8009aa1c:;\n    c->x[19]=recomp_load32(c,c->x[24] + 520);\n", "recomp_store32_sp(c,c->x[31] + 72,c->x[19]);",
      "c->x[19]=recomp_load32(c,c->x[31] + 72);",
      "c->x[30] = 0x8009afa4ULL; f_85106210(c);\n    { uint64_t _b=c->x[29]; int64_t _o=-100; c->x[8]=recomp_load32(c,(_b+_o)); }\n"),
     (_barrier_sleep(0x8009a478, "{ A64_POLL(c); goto L_80099a00; }\n",
                     "c->x[24], 500, (uint32_t)recomp_load32(c,c->x[24] + 500), 508, (uint32_t)recomp_load32(c,c->x[24] + 508), "
                     "(uint32_t)c->x[22]"),
      _barrier_sleep(0x8009b234, "    c->x[11] = 0x1ULL;\n    c->x[11] &= 0xFFFFFFFFULL;\n{ A64_POLL(c); goto L_8009a768; }\n",
                     "c->x[24], 512, (uint32_t)c->x[25], 512, (uint32_t)c->x[25], (uint32_t)c->x[22]"),
      _barrier_sleep(0x8009aff0, "{ A64_POLL(c); goto L_8009aa1c; }\n",
                     "c->x[24], 520, (uint32_t)c->x[19], 520, (uint32_t)c->x[19], (uint32_t)recomp_load32(c,c->x[29] - 100)"),
      _barrier_or(24, 500, 8, 23), _barrier_or(24, 508, 8, 23), _barrier_or(24, 512, 8, 23),
      _barrier_or(24, 520, 8, 9, "    c->x[11] = 0x1ULL;\n    c->x[11] &= 0xFFFFFFFFULL;\n    c->x[9]=recomp_load32(c,c->x[31] + 112);\n"))),
    ("void f_800738e0(Ctx *__restrict A64_NOESC c) {\n",
     ("    { uint64_t _r = ((uint64_t)0 | ((c->x[0]) << 0)); c->x[19] = _r; }\n",
      "L_80073e38:;\n    c->x[25]=recomp_load32(c,c->x[19] + 528);\n    recomp_barrier();\n    c->x[28]=recomp_load32(c,c->x[19] + 536);\n",
      "recomp_store32_sp(c,c->x[31] + 16,c->x[8]);", "c->x[9]=recomp_load32(c,c->x[31] + 16);"),
     (_barrier_sleep(0x800747ac, "{ A64_POLL(c); goto L_80073e38; }\n",
                     "c->x[19], 528, (uint32_t)c->x[25], 536, (uint32_t)c->x[28], (uint32_t)recomp_load32(c,c->x[31] + 16)"),
      _barrier_or(19, 528, 27, 26, "c->x[30] = 0x80073958ULL; f_80279140(c);\n    recomp_barrier();\n"),
      _barrier_or(19, 536, 8, 9, "    { c->x[9]=(uint64_t)(uint32_t)((uint32_t)c->x[3]<<(c->x[21]&31)); }\n    recomp_barrier();\n"))),
    ("void f_8007e200(Ctx *__restrict A64_NOESC c) {\n",
     ("recomp_store32_sp(c,c->x[31] + 68,c->x[9]);",
      "L_8007e6c0:;\n    c->x[21]=recomp_load32(c,c->x[26] + 544);\n",
      "    c->x[28]=recomp_load32(c,c->x[31] + 68);\n",
      "{ uint64_t _r = (c->x[21] ^ ((uint64_t)(uint32_t)(((uint32_t)(c->x[28])) << 0))); _r &= 0xFFFFFFFFULL; c->x[8] = _r; }"),
     (_barrier_sleep(0x8007e90c, "{ A64_POLL(c); goto L_8007e6c0; }\n",
                     "c->x[26], 544, (uint32_t)c->x[21], 544, (uint32_t)c->x[21], ~(uint32_t)c->x[28]"),
      _barrier_or(26, 544, 8, 9, "    { c->x[9]=(uint64_t)(uint32_t)((uint32_t)c->x[23]<<(c->x[21]&31)); }\n    recomp_barrier();\n"))),
)
BARRIER_DECL = ("extern int hos_oot_barrier_on(void);\n"
                "extern int hos_oot_barrier_wait(uint64_t p, uint32_t off1, uint32_t seen1, uint32_t off2, uint32_t seen2, "
                "uint32_t full);\n"
                "extern void hos_oot_barrier_wake(uint64_t p);\n")
# (the texts above are the lift's own, as the patches meet them: before a64_lift.mark_groups, the lift's last step, and with
# the loops' polls in. Two other forms of a text are let through, each kept as it was found:
#   - a group's shared page mark (a64_lift.MG_MARK) on a line of its own after any line end inside it;
#   - a loop's back-edge `goto L_x;` without its `{ A64_POLL(c); ... }`)
_BARRIER_MARKS = r"((?:    A64_MARK\(\(c->x\[\d+\] \+ \(uint64_t\)\(int64_t\)\(-?\d+\)\), \d+\);\n)*)"
_BARRIER_POLLED = re.compile(r"\{ A64_POLL\(c\); (goto L_[0-9a-f]{8};) \}")


class _BarrierText:
    """A text of BARRIER_SITES as a pattern: its fixed pieces with a slot between two of them after each line end inside it
    (group marks) and at each polled back-edge (the goto with or without its poll)"""

    def __init__(self, text):
        self.pieces, self.slots = [""], []
        parts = _BARRIER_POLLED.split(text)   # (each polled goto at an odd index)
        for k, part in enumerate(parts):
            if k % 2:
                goto = re.escape(part)
                self.slots.append(r"(\{ A64_POLL\(c\); %s \}|%s)" % (goto, goto))
                self.pieces.append("")
                continue
            lines = part.split("\n")
            for i, line in enumerate(lines):
                if i:
                    self.pieces[-1] += "\n"
                    if line or i < len(lines) - 1 or k < len(parts) - 1:   # (none after the text's own last line end)
                        self.slots.append(_BARRIER_MARKS)
                        self.pieces.append("")
                self.pieces[-1] += line
        self.re = re.compile("".join(re.escape(p) + s for p, s in zip(self.pieces, self.slots + [""])))

    def count(self, body):
        return sum(1 for _ in self.re.finditer(body))

    def put(self, body, old):
        """body with the first place old finds made this text, what old's slots found kept in this text's slots (body as it
        is where old finds none, as str.replace)"""
        m = old.re.search(body)
        if m is None:
            return body
        return body[:m.start()] + "".join(p + f for p, f in zip(self.pieces, m.groups() + ("",))) + body[m.end():]


def _barrier_forms():
    forms = []
    for head_text, marks, places in BARRIER_SITES:
        made = [(_BarrierText(old), _BarrierText(new)) for old, new in places]
        if any(old.slots != new.slots for old, new in made):   # (a place and its text in its place, slot for slot)
            raise ValueError("oot_patches: a barrier place and its hooked text differ in their lines or loops")
        forms.append((head_text, [_BarrierText(m) for m in marks], made))
    return tuple(forms)


BARRIER_FORMS = _barrier_forms()


def patch_barrier_wait(s):
    """The job barriers' sleeps and ORs through the host: (s, how many of BARRIER_SITES' functions are in s with all their
    places hooked, made now or before). A function whose code differs (another game version) is left as it is"""
    done = 0
    for head_text, marks, places in BARRIER_FORMS:
        at = _function(s, head_text)
        if at is None:
            continue
        head, end = at
        body = s[head:end]
        if all(new.count(body) == 1 and not old.count(body) for old, new in places):
            done += 1
            continue
        if not all(m.count(body) == 1 for m in marks) or not all(old.count(body) == 1 for old, _ in places):
            continue
        for old, new in places:
            body = new.put(body, old)
        s = s[:head] + body + s[end:]
        done += 1
    if done and BARRIER_DECL not in s:
        s = s.replace('#include "a64.h"\n', '#include "a64.h"\n' + BARRIER_DECL, 1)
    return s, done


# (longshot #1478, 7b229f66) The texture data heap's compaction, asked for once in a while (host/oot_tex_compact.h has why).
# f_80797240 is the texture data manager's per-frame step: with no round asked for (+776) and its flag bit 1 set (+960, set once
# at its setup) it asks for one (+776 = 1), and with one asked for it sends the Compaction thread its message. The second test
# also asks the host. (base PS5: checked against this tree's rc.4 lift, code_006_1.c: the place found once)
TEXC_HEAD = "void f_80797240(Ctx *__restrict A64_NOESC c) {\n"
TEXC_OLD = ("    c->x[8]=recomp_load8(c,c->x[19] + 960);\n"
            "if (!((c->x[8] >> 1) & 1)) { goto L_80797288; }\n")
TEXC_NEW = ("    c->x[8]=recomp_load8(c,c->x[19] + 960);\n"
            "if (!((c->x[8] >> 1) & 1) || !hos_oot_tex_compact_due()) { goto L_80797288; }"
            "   /* (nx2/oot_patches.py: the texture heap's compaction once in a while) */\n")
TEXC_DECL = "extern int hos_oot_tex_compact_due(void);\n"


def patch_tex_compact(s):
    """The texture data manager's request for a compaction round through the host: (s, 1) when its step is in s with it (made
    now or before), (s, 0) when it is not here or its code differs (another game version: left as it is)"""
    at = _function(s, TEXC_HEAD)
    if at is None:
        return s, 0
    head, end = at
    body = s[head:end]
    if body.count(TEXC_NEW) == 1:
        return s, 1
    if body.count(TEXC_OLD) != 1:
        return s, 0
    s = s[:head] + body.replace(TEXC_OLD, TEXC_NEW, 1) + s[end:]
    if TEXC_DECL not in s:
        s = s.replace('#include "a64.h"\n', '#include "a64.h"\n' + TEXC_DECL, 1)
    return s, 1


# (longshot #1814, c88f7044) The neighbouring map the OptimizeChangeBank thread preloads, kept while the game's choice only
# flickers (host/oot_ocb_hold.h has why). f_832b9880 is the preload manager's update: at 0x832b9dc8 the unit it chose is in
# w21 (bit 31: none) and the manager in x19; from there it asks for that unit and lets the others go. The choice goes through
# the host first. Checked against our lift (11-21): code_038.c, the label and its test once, registers in the context.
OCBH_HEAD = "void f_832b9880(Ctx *__restrict A64_NOESC c) {\n"
OCBH_LABEL = "L_832b9dc8:;\n"
OCBH_RE = re.compile(r"L_832b9dc8:;\nif \(\(\((x21_|c->x\[21\]) >> 31\) & 1\)\) \{ goto L_832b9e0c; \}\n")
OCBH_MARK = "/* (nx2/oot_patches.py: HOS_OCB_HOLD_MS, the preloaded neighbour kept while the choice flickers) */"
OCBH_DECL = "extern uint64_t hos_oot_ocb_pick(Ctx *c, uint64_t mgr, uint64_t chosen);\n"


def patch_ocb_hold(s):
    """The preload manager's choice of a neighbouring map through the host: (s, 1) when its update is in s with it (made now
    or before), (s, 0) when it is not here or its code differs (another game version: left as it is)"""
    at = _function(s, OCBH_HEAD)
    if at is None:
        return s, 0
    head, end = at
    body = s[head:end]
    if body.count(OCBH_MARK) == 1:
        return s, 1
    found = OCBH_RE.findall(body)
    if len(found) != 1 or OCBH_MARK in body:
        return s, 0
    w21 = found[0]
    x19 = "c->x[19]"
    if w21 == "x21_":
        # (registers as locals: the manager is x19's local; without that local on the first line, left as it is)
        if not re.search(r"\bx19_ = c->x\[19\]", body[:body.find("\n", len(OCBH_HEAD)) + 1]):
            return s, 0
        x19 = "x19_"
    call = "    %s = hos_oot_ocb_pick(c, %s, %s);   %s\n" % (w21, x19, w21, OCBH_MARK)
    body = OCBH_RE.sub(lambda m: OCBH_LABEL + call + m.group(0)[len(OCBH_LABEL):], body, count=1)
    s = s[:head] + body + s[end:]
    if OCBH_DECL not in s:
        s = s.replace('#include "a64.h"\n', '#include "a64.h"\n' + OCBH_DECL, 1)
    return s, 1


LIGHT_HEAD = "void f_80365f00(Ctx *__restrict A64_NOESC c) {\n"
LIGHT_RE = re.compile(r"(    c->x\[8\]=recomp_load32\(c,c->x\[21\] \+ 5440\);\n(?:.*\n){1,3}?)(if \(!c->z\) \{ goto L_803660d0; \}\n)")
LIGHT_MARK = "/* (nx2/oot_patches.py: HOS_LIGHT_LAG, a light's record one frame late taken, not the light left out) */"
LIGHT_DECL = "extern int hos_oot_light_late(uint32_t stamp, uint32_t want);\n"


def patch_light_stamp(s):
    """(2026-11-21) The light update's test of a record's frame stamp through the host (host/oot_light_stamp.c): (s, 1) when
    it is in s with the hook, made now or before; (s, 0) when it is not here or its code differs (left as it is)"""
    at = _function(s, LIGHT_HEAD)
    if at is None:
        return s, 0
    head, end = at
    body = s[head:end]
    if body.count(LIGHT_MARK) == 1:
        return s, 1
    found = LIGHT_RE.findall(body)
    if len(found) != 1 or LIGHT_MARK in body:
        return s, 0
    call = "    if (!c->z) c->z = hos_oot_light_late((uint32_t)c->x[8], (uint32_t)c->x[9]);   %s\n" % LIGHT_MARK
    body = LIGHT_RE.sub(lambda m: m.group(1) + call + m.group(2), body, count=1)
    s = s[:head] + body + s[end:]
    if LIGHT_DECL not in s:
        s = s.replace('#include "a64.h"\n', '#include "a64.h"\n' + LIGHT_DECL, 1)
    return s, 1


def patch_solver_steps(s):
    """The solver step count's two places: (s, how many of them are in s with the hook, made now or before)"""
    done = 0
    for head_text in SOLVER_HEADS:
        at = _function(s, head_text)
        if at is None:
            continue
        head, end = at
        body = s[head:end]
        if body.count(SOLVER_NEW) == 1:
            done += 1
        elif body.count(SOLVER_OLD) == 1:
            s = s[:head] + body.replace(SOLVER_OLD, SOLVER_NEW, 1) + s[end:]
            done += 1
    if done and SOLVER_DECL not in s:
        s = s.replace('#include "a64.h"\n', '#include "a64.h"\n' + SOLVER_DECL, 1)
    return s, done


def patch_text_speed(s):
    """The scale at the head of the letters' block of f_80b1e140 (Text speed), and the call to hos_oot_text_pane after it
    (Text size: host/oot_text_size.c); None when the file has no such function, s unchanged when the
    function is there but its code differs (another game version)."""
    head = s.find(TEXT_HEAD)
    if head < 0:
        return None
    end = s.find("\nvoid f_", head + len(TEXT_HEAD))
    body = s[head:end if end >= 0 else len(s)]
    for old in (TEXT_OLD_POLLED, TEXT_OLD):   # (with the interrupt poll before the block's backward goto, or without: a lift run by hand with nx2/lift.py --no-polls)
        if old + TEXT_ADD in body:   # (applied already: a second run)
            return s
        if body.count(old) == 1:
            break
    else:
        return s
    if body.count("goto L_80b1e1b4;") != 1:
        return s
    at = head + body.index(old)
    s = s[:at] + old + TEXT_ADD + s[at + len(old):]
    return s.replace('#include "a64.h"\n', '#include "a64.h"\n' + TEXT_DECL, 1)


# Camera speed (host/nn_vi.c hos_camera_scale: the Insert menu's Camera speed, 1.0 as shipped). The player camera's update
# (f_80644c80) multiplies the right stick into the turn of each frame by a speed each of these returns in s0:
# - f_80643f10: the yaw's, the entry of the game's own camera speed option (options +0x254) in its speed table, times a factor;
# - f_80643b60: the pitch's, the same option's entry in the other table;
# - f_82ea21f0, f_82ea2220: the same two at level 2, the path taken while the stick's actor has the flag at +0x218.
# None of them calls another, so each turn is scaled once. Only the supported build's functions have these names (apply).
CAMERA_SPEED_HEADS = tuple("void f_%x(Ctx *__restrict A64_NOESC c) {" % a for a in (0x80643f10, 0x80643b60, 0x82ea21f0, 0x82ea2220))
CAMERA_SPEED_DECL = "extern volatile float hos_camera_scale;\n"
CAMERA_SPEED_RETURN = ("{ if (hos_camera_scale != 1.0f) { float _t; uint32_t _u; memcpy(&_t,c->vreg[0],4); _t *= hos_camera_scale; "
                       "memcpy(&_u,&_t,4); a64_vset64(c->vreg[0],_u); } return; }   /* (nx2/oot_patches.py: camera speed) */")


def patch_camera_speed(s):
    """Each return of the camera's turn-speed functions scales s0 by hos_camera_scale: (s, the functions of s that do, made now
    or by an earlier run). A function without a return is left as it is."""
    found = 0
    for head_text in CAMERA_SPEED_HEADS:
        head = s.find(head_text)
        if head < 0:
            continue
        end = s.find("\nvoid f_", head + len(head_text))
        end = end if end >= 0 else len(s)
        body = s[head:end]
        if CAMERA_SPEED_RETURN not in body:   # (not made before: a lift patched again keeps its scale once)
            body, n = re.subn(r"\breturn;", lambda _: CAMERA_SPEED_RETURN, body)
            if not n:
                continue
            s = s[:head] + body + s[end:]
        found += 1
    if found and CAMERA_SPEED_DECL not in s:
        s = s.replace('#include "a64.h"\n', '#include "a64.h"\n' + CAMERA_SPEED_DECL, 1)
    return s, found


# Scene format (host/nn_vi.c hos_scene_rgba16f: the Insert menu's HDR set to Native with the PsychoV35 tone mapper). f_80672260 picks the format of the scene
# buffer the game tone maps into (main+0x652340: RGBA16F, 44, under two of its flags, else R11G11B10F, 26) and makes the buffer
# again when the one it has differs (+440). R11G11B10F has no sign and 6 bits of mantissa, so the native HDR banded; with the
# switch on both choices are RGBA16F (RenoDX's zelda-oot-oz patch of main+0x65234C, github.com/clshortfuse/renodx, MIT).
SCENE_FORMAT_HEAD = "void f_80672260(Ctx *__restrict A64_NOESC c) {\n"
SCENE_FORMAT_OLD = "    c->x[10] = 0x2cULL;\n    c->x[10] &= 0xFFFFFFFFULL;\n"
SCENE_FORMAT_PICK = "    c->x[9] = 0x1aULL;\n    c->x[9] &= 0xFFFFFFFFULL;\n    { uint64_t _r = (!c->z) ? c->x[10] : c->x[9];"
SCENE_FORMAT_NEW = ("    c->x[9] = hos_scene_rgba16f ? 0x2cULL : 0x1aULL;\n    c->x[9] &= 0xFFFFFFFFULL;\n"
                    "    { uint64_t _r = (!c->z) ? c->x[10] : c->x[9];")
SCENE_FORMAT_DECL = "extern volatile int hos_scene_rgba16f;\n"


def patch_scene_format(s):
    """The scene buffer's format by hos_scene_rgba16f in f_80672260; None when the file has no such function, s unchanged when the
    function is there but its code differs (another game version)."""
    head = s.find(SCENE_FORMAT_HEAD)
    if head < 0:
        return None
    end = s.find("\nvoid f_", head + len(SCENE_FORMAT_HEAD))
    end = end if end >= 0 else len(s)
    body = s[head:end]
    if SCENE_FORMAT_NEW in body:   # (applied already: a second run)
        return s
    if body.count(SCENE_FORMAT_OLD) != 1 or body.count(SCENE_FORMAT_PICK) != 1 or \
            body.index(SCENE_FORMAT_OLD) > body.index(SCENE_FORMAT_PICK):
        return s
    s = s[:head] + body.replace(SCENE_FORMAT_PICK, SCENE_FORMAT_NEW, 1) + s[end:]
    return s.replace('#include "a64.h"\n', '#include "a64.h"\n' + SCENE_FORMAT_DECL, 1)


# (from TomShafford/Hookshot 55d68e8cd6 and 65c1998222) f_804566e0's two calls of f_80522050, the GPU memory a model's material
# block is made with, made through host/oot_heap_retry.c hos_oot_gpu_alloc, which calls the game's own and tries a full heap's
# failure again in the heap's parents. f_80522050's other callers stay as they are.
GPU_ALLOC_SITES = (0x80456f1c, 0x80457098)   # (the calls' return addresses)
GPU_ALLOC_OLD = "c->x[30] = %#xULL; f_80522050(c);"
GPU_ALLOC_NEW = "c->x[30] = %#xULL; hos_oot_gpu_alloc(c, f_80522050);   /* (nx2/oot_patches.py: host/oot_heap_retry.c) */"
GPU_ALLOC_DECL = "void hos_oot_gpu_alloc(Ctx *A64_NOESC c, A64Fn game);\n"
# (2026-11-25, Longshot #2452, nightly-805) The CPU allocations of a material block's build, each a heap's tryAlloc (x0 the
# heap, x1 the size, x2 the alignment) whose result the game does not check: a null one is tried in the heap's parents
# (hos_oot_heap_retry), and the parent that had room is written to the heaps' holder, so what the build takes afterwards comes
# from it. A place is its call's return address and the way it reads the holder (the +8 of which is the heap it has just
# loaded); hos_oot_heap_refuse is the test switches' (HOS_GPU_ALLOC_TEST_FAIL, HOS_GPU_ALLOC_TEST_FILL). The call's text is
# the same at each.
# f_804566e0's two buffers, at its MatBlock's +200 (its bump allocator's memory) and +168, each sized for the model; the
# holder is its second argument, kept at sp+56
HEAP_ALLOC_SITES = ((0x80456910, "recomp_load64(c, c->x[31] + 56)"), (0x80456da4, "recomp_load64(c, c->x[31] + 56)"))
HEAP_ALLOC_OLD = "{ uint64_t _t = c->x[8]; c->x[30] = %#xULL; A64_ICALL(c, _t); }\n"
HEAP_ALLOC_NEW = ("{ const uint64_t _hh = c->x[0], _hn = c->x[1], _ha = c->x[2], _ho = %s;   /* (nx2/oot_patches.py: host/oot_heap_retry.c) */\n"
                  "  if (hos_oot_heap_test_enabled && hos_oot_heap_refuse(c, _hh, _ho, %#xULL)) c->x[0] = 0;\n"
                  "  else { uint64_t _t = c->x[8]; c->x[30] = %#xULL; A64_ICALL(c, _t); }\n"
                  "  if (!c->x[0]) hos_oot_heap_retry(c, _hh, _hn, _ha, %#xULL, _ho); }\n")
HEAP_ALLOC_DECL = ("extern int hos_oot_heap_test_enabled;\n"
                   "int hos_oot_heap_refuse(Ctx *c, uint64_t heap, uint64_t holder, uint64_t lr);\n"
                   "void hos_oot_heap_retry(Ctx *c, uint64_t heap, uint64_t size, uint64_t align, uint64_t lr, uint64_t holder);\n")
# (PS5 port) The text the version before #2452 wrote at the two buffers, and its declarations: a lift patched by it is
# upgraded in place (HEAP_ALLOC_V1 -> HEAP_ALLOC_NEW), so this file can run again over that lift without a new lift
HEAP_ALLOC_V1 = ("{ const uint64_t _hh = c->x[0], _hn = c->x[1], _ha = c->x[2];   /* (nx2/oot_patches.py: host/oot_heap_retry.c) */\n"
                 "  if (hos_oot_heap_refuse()) c->x[0] = 0;\n"
                 "  else { uint64_t _t = c->x[8]; c->x[30] = %#xULL; A64_ICALL(c, _t); }\n"
                 "  if (!c->x[0]) hos_oot_heap_retry(c, _hh, _hn, _ha, %#xULL); }\n")
HEAP_ALLOC_V1_DECL = "int hos_oot_heap_refuse(void);\nvoid hos_oot_heap_retry(Ctx *c, uint64_t heap, uint64_t size, uint64_t align, uint64_t lr);\n"
# What f_804566e0 reaches through f_8044cb30 and f_8044db80, each handing the holder down as its last argument:
# f_8044f420's 0x238-byte object for each entry of its list (0x8044f66c; the holder is x21), cleared at once (Longshot issue
# 2437: write guest 0x20, thread OptimizeChangeBanc, lr 0x8044f684); the two buffers f_8044ed60 takes for that object (the
# holder is x22 there); f_80443000's buffer and its 0x310-byte object (the holder is its fourth argument, kept at sp+0)
OBJECT_ALLOC_SITES = ((0x8044f670, "c->x[21]"), (0x8044efc8, "c->x[22]"), (0x8044f074, "c->x[22]"),
                      (0x80443200, "recomp_load64(c, c->x[31] + 0)"), (0x80443e30, "recomp_load64(c, c->x[31] + 0)"))
# f_804566e0's two reads of its heap, the heap's getFreeSize before and after for the MatBlock's count of the memory the
# build took (0x80456928 and 0x80457188): a build handed to a parent has its own heap read both times
# (hos_oot_heap_rest_own, hos_oot_heap_rest_end, which also puts it back in the holder). The call's text is
# HEAP_ALLOC_OLD's again, kept as it is with one line before it
REST_OWN_SITES = (0x8045692c,)
REST_END_SITES = (0x8045718c,)
REST_NEW = ("    hos_oot_heap_rest_%s(c, recomp_load64(c, c->x[31] + 56));   /* (nx2/oot_patches.py: host/oot_heap_retry.c) */\n"
            + HEAP_ALLOC_OLD)
REST_DECL = "void hos_oot_heap_rest_own(Ctx *c, uint64_t holder);\nvoid hos_oot_heap_rest_end(Ctx *c, uint64_t holder);\n"


def patch_heap_retry(s):
    """The places above in one file's text: (text, [GPU sites, the two buffers, the other allocations, the two reads] made
    now or found made). apply() wants [2, 2, 5, 2] over the whole lift and warns otherwise"""
    found = [0, 0, 0, 0]
    decls = []
    # (PS5 port) the two buffers as the version before #2452 patched them: brought to today's text first
    for lr, holder in HEAP_ALLOC_SITES:
        v1 = HEAP_ALLOC_V1 % (lr, lr)
        if s.count(v1) == 1:
            s = s.replace(v1, HEAP_ALLOC_OLD % lr, 1)
            if HEAP_ALLOC_V1_DECL in s:
                s = s.replace(HEAP_ALLOC_V1_DECL, "", 1)
    places = [(0, GPU_ALLOC_OLD % lr, GPU_ALLOC_NEW % lr, GPU_ALLOC_DECL) for lr in GPU_ALLOC_SITES]
    places += [(kind, HEAP_ALLOC_OLD % lr, HEAP_ALLOC_NEW % (holder, lr, lr, lr), HEAP_ALLOC_DECL)
               for kind, sites in ((1, HEAP_ALLOC_SITES), (2, OBJECT_ALLOC_SITES)) for lr, holder in sites]
    places += [(3, HEAP_ALLOC_OLD % lr, REST_NEW % (which, lr), REST_DECL)
               for which, sites in (("own", REST_OWN_SITES), ("end", REST_END_SITES)) for lr in sites]
    for kind, o, n, decl in places:
        if n in s:
            found[kind] += 1
        elif s.count(o) == 1 and s.count('#include "a64.h"\n') == 1:
            s = s.replace(o, n, 1)
            found[kind] += 1
            if decl not in decls:
                decls.append(decl)
    for decl in decls:
        if decl not in s:
            s = s.replace('#include "a64.h"\n', '#include "a64.h"\n' + decl, 1)
    return s, found


# The voice resource's update (f_80a9ca30) asks GameDataMgr whether OptionData.VoiceLanguage was written (f_80a9d1c0, its one
# call there, by its return address) and reads and applies the option only then. Made through host/oot_voice.c
# hos_oot_voice_option, which calls the game's own and also answers yes when the option's value changed without a write
# (option.sav read after the start: issue 430). f_80a9d1c0's other callers stay as they are.
VOICE_OPTION_OLD = "c->x[30] = 0x80a9ca9cULL; f_80a9d1c0(c);"
VOICE_OPTION_NEW = "c->x[30] = 0x80a9ca9cULL; hos_oot_voice_option(c, f_80a9d1c0);   /* (nx2/oot_patches.py: host/oot_voice.c) */"
VOICE_OPTION_DECL = "void hos_oot_voice_option(Ctx *A64_NOESC c, A64Fn game);\n"


def patch_voice_option(s):
    """The voice resource's question in one file's text: (text, 1 when made now or found made, else 0)"""
    if VOICE_OPTION_NEW in s:
        return s, 1
    if s.count(VOICE_OPTION_OLD) != 1 or s.count('#include "a64.h"\n') != 1:
        return s, 0
    s = s.replace(VOICE_OPTION_OLD, VOICE_OPTION_NEW, 1)
    return s.replace('#include "a64.h"\n', '#include "a64.h"\n' + VOICE_OPTION_DECL, 1), 1


# (the wait action's start and tick, code_033.c; the anchors carry call-return PC literals, so each is once in its function)
OC_DECL = ("extern volatile int hos_oc_wait;\nextern volatile int hos_oc_last_kind;\n"
           "extern volatile unsigned hos_oc_beat;\n"
           "#define HOS_OC_BUTTONS(k) ((k) == 1 || (k) == 2 || (k) == 3 || (k) == 7 || (k) == 10 || (k) == 11)\n")
OC_ENTRY_HEAD = "void f_828a9190(Ctx *__restrict A64_NOESC c) {"
OC_ENTRY_OLD = ("    c->x[1]=recomp_load32(c,c->x[19] + 32);\n"
                "    { uint64_t _r = ((uint64_t)0 | ((c->x[0]) << 0)); c->x[20] = _r; }\n"
                "c->x[30] = 0x828a91e4ULL; f_832b35d0(c);")
OC_ENTRY_NEW = ("    c->x[1]=recomp_load32(c,c->x[19] + 32);\n"
                "    hos_oc_last_kind = (int)c->x[1], hos_oc_wait = HOS_OC_BUTTONS(c->x[1]) ? 1 : 2, hos_oc_beat++;"
                "   /* (nx2/oot_patches.py: the note wait began; 1 and 3 are the field ocarina, 2 a song lesson, "
                "7 the Lost Woods skull kids' songs, 10 the scarecrow's recording, 11 the scarecrow's recall of it, "
                "13 a dialogue's, which stays the game's) */\n"
                "    { uint64_t _r = ((uint64_t)0 | ((c->x[0]) << 0)); c->x[20] = _r; }\n"
                "c->x[30] = 0x828a91e4ULL; f_832b35d0(c);")
OC_TICK_HEAD = "void f_828a9280(Ctx *__restrict A64_NOESC c) {"
OC_TICK_OLD = ("    c->x[8]=recomp_load8(c,c->x[0] + 24);\n"
               "if (!((c->x[8] >> 1) & 1)) { goto L_828a92e4; }")
OC_TICK_NEW = ("    c->x[8]=recomp_load8(c,c->x[0] + 24);\n"
               "if (!((c->x[8] >> 1) & 1)) { hos_oc_wait = 0; goto L_828a92e4; }"
               "   /* (nx2/oot_patches.py: this action stopped running: no wait) */\n"
               "    hos_oc_wait = HOS_OC_BUTTONS(hos_oc_last_kind) ? 1 : 2, hos_oc_beat++;"
               "   /* (nx2/oot_patches.py: re-armed every running tick: the input resets between note windows end "
               "one wait without ending the action; the beat tells the host the wait is alive) */")
# (the tick's own gates sit after the re-arm: while any of them refuses, the game is not asking for notes, say a
# dialogue took the buttons; the host must hear that, or its pad swap eats the buttons the dialogue wants)
OC_TICK_GATES = (
    ("if (!c->z) { goto L_828a92e4; }",
     "if (!c->z) { hos_oc_wait = 0; goto L_828a92e4; }"
     "   /* (nx2/oot_patches.py: the action's mode check refused: no wait) */"),
    ("c->x[30] = 0x828a92e0ULL; f_806aac40(c);\n"
     "if (c->x[0] != 0) { goto L_828a92f8; }",
     "c->x[30] = 0x828a92e0ULL; f_806aac40(c);\n"
     "if (c->x[0] != 0) { goto L_828a92f8; }\n"
     "hos_oc_wait = 0;   /* (nx2/oot_patches.py: the input context is gone: no wait) */"),
    ("c->x[30] = 0x828a9318ULL; f_82856760(c);\n"
     "if (c->x[0] == 0) { { A64_POLL(c); goto L_828a92e4; } }",
     "c->x[30] = 0x828a9318ULL; f_82856760(c);\n"
     "if (c->x[0] == 0) { { A64_POLL(c); hos_oc_wait = 0; goto L_828a92e4; } }"
     "   /* (nx2/oot_patches.py: the wait's owner refused: no wait, and the pads are the game's again) */"),
)
OC_DONE_OLD = "recomp_store32(c,c->x[19] + 24,c->x[9]);"
OC_DONE_NEW = (OC_DONE_OLD + "\n    hos_oc_wait = 0;"
               "   /* (nx2/oot_patches.py: the wait action finished) */")
OC_RESET_OLD = "c->x[30] = 0x828a93e4ULL; f_832b35d0(c);"
OC_RESET_NEW = (OC_RESET_OLD + "\n    hos_oc_wait = 0;"
                "   /* (nx2/oot_patches.py: the input reset: this window's wait is over) */")


def patch_ocarina_wait(s):
    """The wait action reports itself to the host; None when the lift has no such functions, s unchanged when an anchor drifted or it is applied already (never a half-patch)."""
    splices, hits = [], 0
    for head, pairs in ((OC_ENTRY_HEAD, [(OC_ENTRY_OLD, OC_ENTRY_NEW)]),
                        (OC_TICK_HEAD, [(OC_TICK_OLD, OC_TICK_NEW)] + [p for p in OC_TICK_GATES] +
                                       [(OC_DONE_OLD, OC_DONE_NEW), (OC_RESET_OLD, OC_RESET_NEW)])):
        at = s.find(head)
        if at < 0:
            return None
        end = s.find("\nvoid f_", at + len(head))
        body = s[at:end if end >= 0 else len(s)]
        out = body
        for old, new in pairs:
            if new in out:
                continue
            if out.count(old) != 1:
                return s
            out = out.replace(old, new, 1)
        if out != body:
            splices.append((at, end, out))
            hits = 1
    if not hits:
        return s
    for at, end, out in reversed(splices):   # (later functions first: earlier splices keep the earlier offsets valid)
        s = s[:at] + out + (s[end:] if end >= 0 else "")
    if OC_DECL not in s:
        s = s.replace('#include "a64.h"\n', '#include "a64.h"\n' + OC_DECL, 1)
    return s


# Sprint (host/oot_sprint.c; Longshot #2038, ported 2026-11-24): two places load Link's input flags, whose bit 4 is the dash
# input that makes him sprint. Link's movement update, f_804caa80, loads them into x10 at 0x804ce798 for the sprint's start and
# keep tests; the stance and camera update, f_80c225d0, loads their low byte into x8 at 0x80c27f3c. Link is in x19 at both. A
# call right after each load ORs the bit in while Sprint runs. (Not behind protect_hearts here, unlike upstream: build.sh's
# second run over a lift made before has them too. The anchors are 1.1.1's exact code, so another build is left alone.)
SPRINT_LINK_HEAD = "void f_804caa80(Ctx *__restrict A64_NOESC c) {\n"
# Match the loads and their surrounding landmarks as patterns, not excerpts from lifted game code.
# The named group ends at the instruction whose result the host hook changes.
_SPRINT_LOAD = r"c->x\[%d\]\s*=\s*recomp_load%d\(c,\s*c->x\[%d\]\s*\+\s*%d\);\s*"
SPRINT_LINK_AT = (r"L_804ce790:;\s*" + _SPRINT_LOAD % (10, 64, 19, 80) +
                  _SPRINT_LOAD % (9, 32, 19, 44) +
                  r"(?P<site>" + _SPRINT_LOAD % (10, 64, 10, 0) + r")")
SPRINT_LINK_CALL = "    hos_sprint_link(c);   /* (nx2/oot_patches.py: Sprint) */\n"
SPRINT_STANCE_HEAD = "void f_80c225d0(Ctx *__restrict A64_NOESC c) {\n"
SPRINT_STANCE_AT = (_SPRINT_LOAD % (8, 64, 19, 80) +
                    r"(?P<site>" + _SPRINT_LOAD % (8, 8, 8, 0) + r")" +
                    r"if\s*\(\(\(c->x\[8\]\s*>>\s*4\)\s*&\s*1\)\)\s*\{\s*goto\s+L_80c27f54;\s*\}")
SPRINT_STANCE_CALL = "    hos_sprint_stance(c);   /* (nx2/oot_patches.py: Sprint) */\n"
SPRINT_DECL = "extern void hos_sprint_link(Ctx *c);\nextern void hos_sprint_stance(Ctx *c);\n"


def _sprint_hook(source, head, pattern, call):
    """Put call after the unique matching site in the function, or leave differing code alone."""
    start = source.find(head)
    if start < 0:
        return source, 0
    end = source.find("\nvoid f_", start + len(head))
    end = end if end >= 0 else len(source)
    body = source[start:end]
    if call in body:
        return source, 1
    matches = list(re.finditer(pattern, body))
    if len(matches) != 1:
        return source, 0
    at = matches[0].end("site")
    body = body[:at] + call + body[at:]
    source = source[:start] + body + source[end:]
    if SPRINT_DECL not in source:
        source = source.replace('#include "a64.h"\n', '#include "a64.h"\n' + SPRINT_DECL, 1)
    return source, 1


def patch_sprint_link(source):
    """f_804caa80 calls hos_sprint_link right after it loads Link's input flags into x10 (0x804ce798): (source, found)"""
    return _sprint_hook(source, SPRINT_LINK_HEAD, SPRINT_LINK_AT, SPRINT_LINK_CALL)


def patch_sprint_stance(source):
    """f_80c225d0 calls hos_sprint_stance right after it loads the flags' low byte into x8 (0x80c27f3c): (source, found)"""
    return _sprint_hook(source, SPRINT_STANCE_HEAD, SPRINT_STANCE_AT, SPRINT_STANCE_CALL)


# (PG1, 2026-11-27, PS5 port) Null guards in the actor-processing jobs' loops. Two crashes on the base PS5 in the game's job threads
# while an area loaded (66.log BaseProcExecutor0, read guest 0x108; 69.log BaseProcExecutor1, read guest 0xd0), both under
# f_800b73d0 > f_82c3d740 > f_800eb9c0, with virtual cores off (HOS_VCORES=0: the game's per-core job data shared by threads):
# - f_800f9cb0 walks a list of entries (x20, 8 bytes each, to x24); each entry's +160 (x23) was tested for null once, and then read
#   through at +256, +264 and handed to f_83227280: x23 was null at the +264 read. A null x23 now takes the loop's next entry
#   (L_800fa10c) at each of those places;
# - f_800fb340 walks an array of pointers (x24 to x26): the entry (x22) and its +208 (x19) were read with no test, and an entry was
#   null. A null one now takes the next entry (L_800fc0a0).
# The game refills these lists each frame: an entry skipped once is processed at the next. hos_oot_proc_guard counts and logs them.
PG_DECL = "extern void hos_oot_proc_guard(int site);\n"
PG_MARK = "/* (nx2/oot_patches.py PG1) */"
PG_SITES = [
    ("void f_800f9cb0(Ctx *__restrict A64_NOESC c) {\n", [
        ("L_800fa11c:;\nif (!((c->n == c->v) && !c->z)) { { A64_POLL(c); goto L_800fa004; } }\n",
         "    if (!c->x[23]) { hos_oot_proc_guard(1); goto L_800fa10c; }   %s\n"),
        ("L_800fa16c:;\n", "    if (!c->x[23]) { hos_oot_proc_guard(2); goto L_800fa10c; }   %s\n"),
        ("L_800fa198:;\n", "    if (!c->x[23]) { hos_oot_proc_guard(3); goto L_800fa10c; }   %s\n"),
        # (2026-12-02, PG1b: declogs/34.log BaseProcExecutor SIGSEGV reading null+0x108 at L_800fa270; skips to existing null branch L_800fa3d8)
        ("    c->x[8] = recomp_load64(c,(c->x[8] + c->x[9]));\n",
         "    if (!c->x[8]) { hos_oot_proc_guard(6); goto L_800fa3d8; }   %s\n"),
    ]),
    ("void f_800fb340(Ctx *__restrict A64_NOESC c) {\n", [
        ("L_800fc0ac:;\n    c->x[22]=recomp_load64(c,c->x[24] + 0);\n",
         "    if (!c->x[22]) { hos_oot_proc_guard(4); goto L_800fc0a0; }   %s\n"),
        ("    if (!c->x[22]) { hos_oot_proc_guard(4); goto L_800fc0a0; }   " + "/* (nx2/oot_patches.py PG1) */" + "\n    c->x[19]=recomp_load64(c,c->x[22] + 208);\n",
         "    if (!c->x[19]) { hos_oot_proc_guard(5); goto L_800fc0a0; }   %s\n"),
        # (2026-12-03, PG1c: sibling ObjArray freelist pop null deref guard, matching f_83226b50 / declogs/101.log)
        ("L_800fc4f0:;\n",
         "    if (!c->x[24]) { hos_oot_proc_guard(12); goto L_800fc5c8; }   %s\n"),
    ]),
    # (2026-12-02, PG1b: declogs/50.log + 52/56.log Resource Control SIGSEGV reading null vtable + 0x10 during save/area load)
    ("void f_836e4b00(Ctx *__restrict A64_NOESC c) {\n", [
        ("    c->x[8]=recomp_load64(c,c->x[2] + 0);\n    c->x[11]=g_module_base + 0x836e4000ULL + (int64_t)23027712;\n",
         "    if (!c->x[8]) { hos_oot_proc_guard(7); goto L_836e4c18; }   %s\n"),
        ("    c->x[10]=recomp_load64(c,c->x[2] + 0);\n    c->x[11]=g_module_base + 0x836e4000ULL + (int64_t)23027712;\n",
         "    if (!c->x[10]) { hos_oot_proc_guard(8); goto L_836e4b2c; }   %s\n"),
    ]),
    # (2026-12-03, PG1c: declogs/101.log BaseProcExecutor SIGSEGV writing null+0x10 in f_83226b50 under f_800f9cb0,
    #  plus its sibling ObjArray freelist pops in f_83228c90 and f_800fad00: the inlined pop checked node == 0 only to
    #  skip advancing free_list_head, then fell through and wrote through the null node under HOS_VCORES=0 concurrency)
    ("void f_83226b50(Ctx *__restrict A64_NOESC c) {\n", [
        ("L_83226ba4:;\n",
         "    if (!c->x[22]) { hos_oot_proc_guard(9); c->x[20] = c->x[21]; goto L_83226c90; }   %s\n"),
    ]),
    ("void f_83228c90(Ctx *__restrict A64_NOESC c) {\n", [
        ("L_83228e68:;\n",
         "    if (!c->x[27]) { hos_oot_proc_guard(10); c->x[20] = 0; goto L_83228f80; }   %s\n"),
    ]),
    ("void f_800fad00(Ctx *__restrict A64_NOESC c) {\n", [
        ("L_800fad9c:;\n",
         "    if (!c->x[27]) { hos_oot_proc_guard(11); goto L_800fae68; }   %s\n"),
    ]),
]


def patch_proc_guard(s):
    """PG1's guards: (s, how many of the 5 places are in s with one, made now or before). A place whose text differs is left out"""
    found = 0
    for head, places in PG_SITES:
        at = _function(s, head)
        if at is None:
            continue
        start, end = at
        body = s[start:end]
        for old, guard in places:
            line = guard % PG_MARK
            if old + line in body:
                found += 1
                continue
            if body.count(old) != 1:
                continue
            body = body.replace(old, old + line, 1)
            found += 1
        s = s[:start] + body + s[end:]
    if found and PG_DECL not in s:
        s = s.replace('#include "a64.h"\n', '#include "a64.h"\n' + PG_DECL, 1)
    return s, found


# (2026-12-03, HK1) Independent opt-in handheld LOD / foliage / volumetric-fog env switches on Docked (HOS_HANDHELD=0):
# - HOS_HANDHELD_LOD=1: f_831f3200 (code_040.c) takes Handheld LodStartDistCoefForHandheld + 720p LOD ref height + 0.667/1.333 scales
# - HOS_HANDHELD_FOLIAGE=1: f_82c02a80 (code_036.c) + f_80587c80 (code_hot_6.c) take HandheldAggressive foliage / LowTree(Impostor) / undergrowth LOD
# - HOS_HANDHELD_FOG=1: f_80491580 (code_002.c) selects VolumeFogResScaleHandheld (0x118c) instead of Docked (0x1180)
# Resolution, NVN swapchain, HUD, and FSR 3.1 Frame Generation remain 100% Docked (host/nn_applet.c).
HK_DECL = "extern int hos_handheld_lod(void);\nextern int hos_handheld_foliage(void);\nextern int hos_handheld_fog(void);\n"
HK_MARK = "/* (nx2/oot_patches.py HK1) */"
HK_SITES = (
    ("void f_831f3200(Ctx *__restrict A64_NOESC c) {", (
        ("    c->x[8]=recomp_load64(c,c->x[8] + 0);\n    c->x[8]=recomp_load32(c,c->x[8] + 32);\n    A64_MARK((c->x[20] + (uint64_t)(int64_t)(3464)), 1932);\n",
         "    if (hos_handheld_lod()) c->x[8] = 0;   %s\n"),
    )),
    ("void f_82c02a80(Ctx *__restrict A64_NOESC c) {", (
        ("    c->x[10]=recomp_load64(c,c->x[10] + 0);\n    c->x[10]=recomp_load32(c,c->x[10] + 32);\n",
         "    if (hos_handheld_foliage()) c->x[10] = 0;   %s\n"),
    )),
    ("void f_80587c80(Ctx *__restrict A64_NOESC c) {", (
        ("    c->x[8]=recomp_load64(c,c->x[8] + 3584);\n    c->x[8]=recomp_load64(c,c->x[8] + 0);\n    c->x[8]=recomp_load32(c,c->x[8] + 32);\n",
         "    if (hos_handheld_foliage()) c->x[8] = 0;   %s\n"),
    )),
    ("void f_80491580(Ctx *__restrict A64_NOESC c) {", (
        ("    c->x[8]=recomp_load64(c,c->x[8] + 3584);\n    { { uint64_t _v=recomp_load32(c,(c->x[19]+4468ULL)); a64_vset64(c->vreg[0],_v); } }\n    c->x[8]=recomp_load64(c,c->x[8] + 0);\n    c->x[8]=recomp_load32(c,c->x[8] + 32);\n",
         "    if (hos_handheld_fog()) c->x[8] = 0;   %s\n"),
    )),
)


def patch_handheld_knobs(s):
    """HK1's per-subsystem handheld overrides: (s, matched count out of 4)."""
    found = 0
    for head, places in HK_SITES:
        at = _function(s, head)
        if at is None:
            continue
        start, end = at
        body = s[start:end]
        for old, inject in places:
            line = inject % HK_MARK
            if old + line in body:
                found += 1
                continue
            if body.count(old) != 1:
                continue
            body = body.replace(old, old + line, 1)
            found += 1
        s = s[:start] + body + s[end:]
    if found and HK_DECL not in s:
        s = s.replace('#include "a64.h"\n', '#include "a64.h"\n' + HK_DECL, 1)
    return s, found


# (longshot #3474) Adult Lost Woods sound-stop queue crash: f_833316a0 (sound-stop queue add on x0 = module) pops the
# module's free list (+0x138) and appends to its queue array (+0x130 / +0x128) without holding the module's nn::os mutex
# at x0 + 0x30, racing with f_83330fc0 (queue update) which locks x0 + 0x30. Under rapid sound-stop requests, +0x138 is
# read as NULL and L_8333170c stores through NULL. Wrap f_833316a0 so BOTH its normal return and TAILCALL(f_83331480)
# execute under module + 0x30 and always unlock on exit (host/nn_os_sync.c hos_sound_stop_queue_lock / hos_guest_mutex_unlock).
SOUND_STOP_ADD_HEAD = "void f_833316a0(Ctx *__restrict A64_NOESC c) {\n"
SOUND_STOP_ADD_MARK = "hos_sound_stop_queue_lock("
SOUND_STOP_ADD_DECL = ("extern int hos_sound_stop_queue_lock(uint64_t module, uint64_t lr);\n"
                       "extern void hos_guest_mutex_unlock(uint64_t guest, uint64_t lr);\n")


def patch_sound_stop_queue(s):
    """Wrap f_833316a0 with module+0x30 guest mutex (longshot #3474): (text, found)."""
    if SOUND_STOP_ADD_MARK in s:
        return s, 1
    at = _function(s, SOUND_STOP_ADD_HEAD)
    if at is None:
        return s, 0
    start, end = at
    body = "static void f_833316a0_body(Ctx *__restrict A64_NOESC c) {\n" + s[start + len(SOUND_STOP_ADD_HEAD):end]
    wrapper = (
        "\nvoid f_833316a0(Ctx *__restrict A64_NOESC c) {\n"
        "    const uint64_t _mod = c->x[0], _lr = c->x[30];\n"
        "    const int _locked = hos_sound_stop_queue_lock(_mod, _lr);   /* (nx2/oot_patches.py, #3474: sound-stop queue lock) */\n"
        "    f_833316a0_body(c);\n"
        "    if (_locked) hos_guest_mutex_unlock(_mod + 0x30ull, _lr);\n"
        "}"
    )
    out = s[:start] + body + wrapper + s[end:]
    if SOUND_STOP_ADD_DECL not in out:
        out = out.replace('#include "a64.h"\n', '#include "a64.h"\n' + SOUND_STOP_ADD_DECL, 1)
    return out, 1


def patch_file(s, name, protect_hearts=False):
    """One lifted file's patches (apply(), and nx2/chunks.py edit_c, a process per file): (its text, the places counted in it, the
    lines to print). The counts add up over the files; report() decides from the sums"""
    counts = collections.Counter()
    lines = []
    out = s
    d = patch_dynres(out)
    if d is not None:
        out = d
        counts["dynamic resolution branch"] += 1
        lines.append("oot_patches: dynamic resolution switch in " + name)
    t = patch_text_speed(out)
    if t is not None and t != out:
        out = t
        counts["text speed block"] += 1
        lines.append("oot_patches: text speed scale and text size in " + name)
    focus = patch_menu_focus(out) if protect_hearts else None
    if focus is not None:
        out = focus
        counts["menu focus hook"] += 1
        lines.append("oot_patches: the menus' focus hook in " + name)
    tick = patch_menu_tick(out) if protect_hearts else None
    if tick is not None:
        out = tick
        counts["menu tick hook"] += 1
        lines.append("oot_patches: the menus' update hook in " + name)
    draw = patch_text_draw(out) if protect_hearts else None
    if draw is not None:
        out = draw
        counts["text draw hook"] += 1
        lines.append("oot_patches: the text boxes' draw hook in " + name)
    glyph = patch_glyph(out) if protect_hearts else None
    if glyph is not None:
        out = glyph
        counts["glyph hook"] += 1
        lines.append("oot_patches: the glyphs' hook in " + name)
    zs = patch_zstd_stream(out) if protect_hearts else None
    if zs is not None:
        if zs != out:
            lines.append("oot_patches: the zstd stream decode's host hook in " + name)
        out = zs
        counts["zstd stream hook"] += 1
    zf = patch_zstd_frames(out) if protect_hearts else None
    if zf is not None:
        if zf != out:
            lines.append("oot_patches: the zstd whole-buffer decode's host hook in " + name)
        out = zf
        counts["zstd frames hook"] += 1
    layout = patch_text_layout(out) if protect_hearts else None
    if layout is not None:
        out = layout
        counts["text layout hook"] += 1
        lines.append("oot_patches: the text boxes' layout hook in " + name)
    movie = patch_movie_frames(out)
    if movie is not None:
        if MOVIE_NEW in movie:   # (made now, or by an earlier run over this file)
            counts["movie's frame count"] += 1
        if movie != out:
            lines.append("oot_patches: the movie's frame count by the frames' time in " + name)
        out = movie
    ocw = patch_ocarina_wait(out)
    if ocw is not None:
        if OC_ENTRY_NEW in ocw:   # (made now, or by an earlier run over this file)
            counts["ocarina note wait"] += 1
        if ocw != out:
            lines.append("oot_patches: the ocarina note wait in " + name)
        out = ocw
    for what, patch in (("sprint link", patch_sprint_link), ("sprint stance", patch_sprint_stance)):
        sprint, n = patch(out)
        counts[what] += n
        if sprint != out:
            lines.append("oot_patches: Sprint's %s site in %s" % (what.split()[1], name))
        out = sprint
    out, n = fixed_scale(out)
    if n:
        counts["fixed path's scale"] += 1
        lines.append("oot_patches: the fixed path's scale in " + name)
    life = patch_life(out) if protect_hearts else None
    if life is not None:
        out = life
        counts["player heart protection"] += 1
        lines.append("oot_patches: player heart protection in " + name)
    move = patch_movement(out) if protect_hearts else None
    if move is not None:
        out = move
        counts["player flight"] += 1
        lines.append("oot_patches: player flight in " + name)
    rotation = patch_flight_rotation(out) if protect_hearts else None
    if rotation is not None:
        out = rotation
        counts["player flight rotation"] += 1
        lines.append("oot_patches: player flight rotation in " + name)
    mouse = patch_mouse_camera(out) if protect_hearts else None
    if mouse is not None:
        out = mouse
        counts["mouse camera"] += 1
        lines.append("oot_patches: native mouse camera in " + name)
    center = patch_camera_centering(out) if protect_hearts else None
    if center is not None:
        out = center
        counts["disable camera centering"] += 1
        lines.append("oot_patches: disable camera centering switch in " + name)
    if protect_hearts and "if (hos_oot_trace_save(c)) return;" not in out:
        signature = "void f_80bc72d0(Ctx *__restrict A64_NOESC c) {\n"
        if signature in out:
            out = out.replace(signature, signature + "    if (hos_oot_trace_save(c)) return;\n", 1)
            out = out.replace('#include "a64.h"\n', '#include "a64.h"\nextern int hos_oot_trace_save(Ctx *c);\n', 1)
            lines.append("oot_patches: save request trace in " + name)
    opening = patch_opening(out) if protect_hearts else None
    if opening is not None:
        n = opening.count(OPENING_REQUEST) + opening.count(OPENING_TIMELINE) + opening.count(OPENING_QUERY)
        counts["opening skip"] += n
        if opening != out:
            lines.append("oot_patches: the opening skip at %d function(s) in %s" % (n, name))
        out = opening
    speed = patch_cct_speed(out) if protect_hearts else None
    if speed is not None:
        if speed[0] != out:
            lines.append("oot_patches: movement speed in " + name)
        out = speed[0]
        counts["speed hooks"] += speed[1]
    view = patch_view(out) if protect_hearts else None
    if view is not None:
        out = view
        counts["free camera"] += 1
        lines.append("oot_patches: free camera in " + name)
    scene = patch_scene_format(out) if protect_hearts else None
    if scene is not None and SCENE_FORMAT_NEW in scene:
        counts["scene format"] += 1
        if scene != out:
            lines.append("oot_patches: the scene buffer's format for native HDR in " + name)
        out = scene
    if protect_hearts:   # (found by name alone: in another build these addresses are other functions)
        made, n = patch_camera_speed(out)
        counts["camera speed"] += n
        if made != out:
            out = made
            lines.append("oot_patches: camera speed at %d function(s) in %s" % (n, name))
    out, sites = patch_frame_seconds(out)
    counts["step sites"] += out.count(STEP_MARK)   # (made now, or by an earlier run over this file)
    if sites:
        lines.append("oot_patches: the frame's time at %d step divide(s) in %s" % (sites, name))
    heap, found = patch_heap_retry(out) if protect_hearts else (out, [0, 0, 0, 0])
    counts["heap GPU sites"] += found[0]
    counts["heap CPU sites"] += found[1]
    counts["heap object sites"] += found[2]
    counts["heap rest sites"] += found[3]
    if heap != out:
        lines.append("oot_patches: heap-full retries of the OptimizeChangeBank allocations in " + name)
    out = heap
    voice, found = patch_voice_option(out) if protect_hearts else (out, 0)
    counts["voice option check"] += found
    if voice != out:
        lines.append("oot_patches: the Voice Language option followed after option.sav is read in " + name)
    out = voice
    out, whole = patch_whole_frames(out)
    counts["whole sites"] += out.count(WHOLE_MARK)   # (made now, or by an earlier run over this file)
    if whole:
        lines.append("oot_patches: %d frame counter(s) with the step's whole frames in %s" % (whole, name))
    sound, found = patch_sound_job(out)
    counts["sound jobs"] += found
    if sound != out:
        lines.append("oot_patches: the sound job at 60 Hz above 60 fps in " + name)
    out = sound
    solver, found = patch_solver_steps(out)
    counts["solver sites"] += found
    if solver != out:
        lines.append("oot_patches: the solver steps rounded up above 60 fps in " + name)
    out = solver
    texc, found = patch_tex_compact(out)   # (longshot #1478)
    counts["texture compaction"] += found
    if texc != out:
        lines.append("oot_patches: the texture heap's compaction asked for through the host in " + name)
    out = texc
    ocbh, found = patch_ocb_hold(out)   # (longshot #1814)
    counts["preload choice"] += found
    if ocbh != out:
        lines.append("oot_patches: the preload manager's choice of a neighbouring map through the host in " + name)
    out = ocbh
    light, found = patch_light_stamp(out)   # (2026-11-21: Rekarina 1.2.8's light records, our way)
    counts["light stamp"] += found
    if light != out:
        lines.append("oot_patches: the light records' frame-stamp test through the host in " + name)
    out = light
    barrier, found = patch_barrier_wait(out)   # (longshot #1662)
    counts["job barrier waits"] += found
    if barrier != out:
        lines.append("oot_patches: the job barriers' sleeps and mask ORs through the host in " + name)
    out = barrier
    guard, found = patch_proc_guard(out)   # (PG1)
    counts["proc guards"] += found
    if guard != out:
        lines.append("oot_patches: null guards in the actor jobs' loops (PG1) in " + name)
    out = guard
    hk, found = patch_handheld_knobs(out)   # (HK1)
    counts["handheld knobs"] += found
    if hk != out:
        lines.append("oot_patches: per-subsystem handheld LOD/foliage/fog env switches (HK1) in " + name)
    out = hk
    ssq, found = patch_sound_stop_queue(out)   # (longshot #3474)
    counts["sound stop queue"] += found
    if ssq != out:
        lines.append("oot_patches: sound-stop queue mutex wrap (#3474) in " + name)
    out = ssq
    return out, counts, lines


def report(paths, counts, protect_hearts=False):
    """The warnings from the files' counts (each file's patch_file counts, in the order of paths), and the step divides' rule:
    both or neither, so a file of paths that has the hook is put back"""
    done = {"dynamic resolution branch": 0, "text speed block": 0, "fixed path's scale": 0, "movie's frame count": 0,
            "ocarina note wait": 0}
    if protect_hearts:   # (the supported build's: these places are its functions)
        done["menu focus hook"] = 0
        done["menu tick hook"] = 0
        done["text draw hook"] = 0
        done["glyph hook"] = 0
        done["text layout hook"] = 0
        done["player heart protection"] = 0
        done["player flight"] = 0
        done["player flight rotation"] = 0
        done["free camera"] = 0
        done["mouse camera"] = 0
        done["disable camera centering"] = 0
        done["scene format"] = 0
        done["zstd stream hook"] = 0
        done["zstd frames hook"] = 0
        done["voice option check"] = 0
    total = collections.Counter()
    for c in counts:
        total.update(c)
    for what in done:
        done[what] = total[what]
    speed_hooks = total["speed hooks"]   # (SPEED_PLACES', in one file or several)
    camera_speed = total["camera speed"]   # (the turn-speed functions that scale by hos_camera_scale: patch_camera_speed)
    # (patch_heap_retry, the supported build only: its functions)
    heap_sites = [total["heap GPU sites"], total["heap CPU sites"], total["heap object sites"], total["heap rest sites"]]
    if total["preload choice"] != 1:   # (longshot #1814: without it HOS_OCB_HOLD_MS does nothing: a flickering choice reloads the neighbours)
        print("oot_patches: WARNING: the preload manager's choice was found %d times, not once" % total["preload choice"])
    if total["light stamp"] != 1:   # (2026-11-21: without it HOS_LIGHT_LAG does nothing: a light whose record is late goes out)
        print("oot_patches: WARNING: the light records' frame-stamp test was found %d times, not once" % total["light stamp"])
    if total["texture compaction"] != 1:   # (longshot #1478: without it HOS_TEX_COMPACT_MS does nothing: the game compacts at every frame)
        print("oot_patches: WARNING: the texture heap's compaction request was found %d times, not once" % total["texture compaction"])
    if total["proc guards"] != 12:   # (PG1/PG1b/PG1c: without them a null entry/freelist pop crashes, as in 66/69.log and declogs/34/50/101.log)
        print("oot_patches: WARNING: the actor jobs' null guards were found at %d of 12 places" % total["proc guards"])
    if total["handheld knobs"] != 4:   # (HK1: HOS_HANDHELD_LOD / HOS_HANDHELD_FOLIAGE / HOS_HANDHELD_FOG)
        print("oot_patches: WARNING: the handheld LOD/foliage/fog env switches were found at %d of 4 places" % total["handheld knobs"])
    if total["sound stop queue"] != 1:   # (longshot #3474: without it Adult Lost Woods can crash on sound-stop queue overflow)
        print("oot_patches: WARNING: the sound-stop queue add f_833316a0 was found %d times, not once" % total["sound stop queue"])
    if total["job barrier waits"] != len(BARRIER_SITES):   # (longshot #1662: without them the job barriers sleep 20 us, as before)
        print("oot_patches: WARNING: the job barriers were found in %d of %d functions"
              % (total["job barrier waits"], len(BARRIER_SITES)))
    if protect_hearts and heap_sites != [len(GPU_ALLOC_SITES), len(HEAP_ALLOC_SITES), len(OBJECT_ALLOC_SITES),
                                         len(REST_OWN_SITES) + len(REST_END_SITES)]:
        print("oot_patches: WARNING: the OptimizeChangeBank allocations were found %s times, not once each: a full heap is "
              "not tried again" % heap_sites)
    step_sites = total["step sites"]   # (the divides with the hook)
    step_files = [p for p, c in zip(paths, counts) if c["step sites"]]   # (the files that have it)
    whole_sites = total["whole sites"]   # (the counters of WHOLE_SITES with the whole frames: patch_whole_frames)
    if total["sound jobs"] != 1:   # (without it, above 60 fps sounds and then the music can stop after a few loading zones)
        print("oot_patches: WARNING: the sound job was found %d times, not once" % total["sound jobs"])
    if total["solver sites"] != len(SOLVER_HEADS):   # (without them, above 60 fps moving platforms can drop Link)
        print("oot_patches: WARNING: the solver step count was found at %d of %d places" % (total["solver sites"], len(SOLVER_HEADS)))
    for what, n in done.items():
        if n != 1:
            print("oot_patches: WARNING: the %s was found %d times" % (what, n))
    if protect_hearts and speed_hooks != len(SPEED_PLACES):
        print("oot_patches: WARNING: the movement speed's places were found %d times, not %d" % (speed_hooks, len(SPEED_PLACES)))
    if (total["sprint link"], total["sprint stance"]) != (1, 1):   # (without them Sprint does nothing: host/oot_sprint.c)
        print("oot_patches: WARNING: Sprint's sites were found %d and %d times of 1 each (movement, stance): Sprint does "
              "nothing" % (total["sprint link"], total["sprint stance"]))
    if protect_hearts and total["opening skip"] != 3:
        print("oot_patches: WARNING: the opening skip was found at %d of 3 functions" % total["opening skip"])
    if protect_hearts and camera_speed != len(CAMERA_SPEED_HEADS):
        print("oot_patches: WARNING: the camera's turn speed was found in %d of %d functions (the Camera speed row turns only "
              "those)" % (camera_speed, len(CAMERA_SPEED_HEADS)))
    if step_sites != len(STEP_SITES):
        # (both or neither: with one divide timed and the other stepping 1/60 s the two clocks of the game would run apart. Without
        # the hook the host keeps the rate up to the cap, as before: host/nn_vi.c, hos_step_probe)
        for path in step_files:
            with open(path, encoding="utf-8", newline="") as f:
                s = f.read()
            whole_write.write_whole(path, unpatch_frame_seconds(s), newline="")
        print("oot_patches: WARNING: the frame's time was found at %d of %d step divides, none patched (a Frame rate cap above 60 "
              "keeps the game's own step)" % (step_sites, len(STEP_SITES)))
    elif whole_sites != len(WHOLE_SITES):   # (the frames' own time without them: the pick-up indicator stays above 60 fps)
        print("oot_patches: WARNING: %d of %d frame counters found for the step's whole frames (above 60 fps a counter can stop: "
              "the pick-up indicator, the water ripples, the time of day, Scarecrow's Song, the floor web)" % (whole_sites, len(WHOLE_SITES)))


def apply(gen, *, protect_hearts=False, required=False):
    """required: the lift of the supported build (LIFE_BUILD_ID), whole: a missing output-size edit stops it (apply_output_size).
    The other patches only warn when their place is not found once. (nx2/chunks.py edit_c makes the same edits, a process per
    file)"""
    paths = sorted(glob.glob(os.path.join(glob.escape(gen), "code_*.c")))
    counts = []
    for path in paths:
        with open(path, encoding="utf-8", newline="") as f:
            s = f.read()
        out, c, lines = patch_file(s, os.path.basename(path), protect_hearts)
        counts.append(c)
        if lines:
            print("\n".join(lines))
        if out != s:
            whole_write.write_whole(path, out, newline="")
    report(paths, counts, protect_hearts)
    apply_output_size(gen, required=required)


# Output size (host/nn_applet.c hos_output_size: the Insert menu's Output resolution, 2560 x 1440 as shipped):
# - nnMain (f_81222ce0) puts the display size in the framework's create arg (+20/+24, the framework's +156/+160); the window
#   textures are made at it.
# - f_810a7b70 sets up the display-size object (B = [[0x84ca29c0]+216]) from a config (x1): its docked size list (+8, first
#   2560 x 1440) is the frame's base (B+244; the frame is the base times the graphics scale's factor, f_806702e0, capped by the
#   scale's display class: docked 3840 x 2160 at scale 0). Its first entry asks the host when it differs.
OUT_DECL = "uint32_t hos_output_size(int height);\nuint64_t hos_rt_pool_size(uint64_t game);\n"
OUT_EDITS = [
    # (the picture's 2560 x 1440 at 0x81202ee4, not f_831f3200's copy at +0xb68; nx2/oot_wide.py's widescreen size, after it,
    # stays over it: host/hos_main.c makes that one at this height)
    ("    c->x[8] = 0xa00ULL;\n    c->x[8] = (c->x[8] & ~(0xFFFFULL<<32)) | (0x5a0ULL<<32);\n"
     "{ extern volatile uint64_t hos_wide_out; const uint64_t _s = hos_wide_out; if (_s) c->x[8] = _s; }   /* (nx2/oot_wide.py: hos_wide_out) */\n"
     "    { uint64_t _b=c->x[21]; int64_t _o=20; recomp_store64(c,(_b+_o),c->x[8]); }",
     "    c->x[8] = hos_output_size(0) | ((uint64_t)hos_output_size(1) << 32);\n"
     "{ extern volatile uint64_t hos_wide_out; const uint64_t _s = hos_wide_out; if (_s) c->x[8] = _s; }   /* (nx2/oot_wide.py: hos_wide_out) */\n"
     "    { uint64_t _b=c->x[21]; int64_t _o=20; recomp_store64(c,(_b+_o),c->x[8]); }"),
    ("    { uint64_t _a=c->x[0], _b=724ULL; uint64_t _r=_a+_b; c->x[21]=_r; }\n"
     "    { uint64_t _r = ((uint64_t)0 | ((c->x[1]) << 0)); c->x[20] = _r; }\n",
     "    { uint64_t _a=c->x[0], _b=724ULL; uint64_t _r=_a+_b; c->x[21]=_r; }\n"
     "    { uint64_t _r = ((uint64_t)0 | ((c->x[1]) << 0)); c->x[20] = _r; }\n"
     "    if ((hos_output_size(0) != 2560 || hos_output_size(1) != 1440) && recomp_load32(c, c->x[20] + 8) == 2560) { recomp_store32(c, c->x[20] + 8, hos_output_size(0)); recomp_store32(c, c->x[20] + 12, hos_output_size(1)); }\n"),
    # - f_80ea2f30: the 3D's largest size, ResolutionParam's BaseResolution (or 1920 x 1080 as constants), 3/4 of 2560 x 1440;
    #   above it the game takes a smaller upscale network (1/3: 1280 x 720 at 4K). Scaled with the output.
    ("c->x[30] = 0x80ea2ffcULL; f_831cca50(c);\n"
     "    { uint64_t _b=c->x[0]; int64_t _o=0; { uint64_t _p0,_p1; recomp_ldp32(c,(_b+_o),&_p0,&_p1); c->x[24]=_p0; c->x[25]=_p1; } }\n",
     "c->x[30] = 0x80ea2ffcULL; f_831cca50(c);\n"
     "    { uint64_t _b=c->x[0]; int64_t _o=0; { uint64_t _p0,_p1; recomp_ldp32(c,(_b+_o),&_p0,&_p1); c->x[24]=_p0; c->x[25]=_p1; } }\n"
     "    if (hos_output_size(0) != 2560 || hos_output_size(1) != 1440) { c->x[24] = (uint32_t)c->x[24] * hos_output_size(0) / 2560; c->x[25] = (uint32_t)c->x[25] * hos_output_size(1) / 1440; }\n"),
    ("    c->x[8] = 0x44f00000ULL;\n    c->x[8] &= 0xFFFFFFFFULL;\n    recomp_store32(c,c->x[19] + 3668,c->x[8]);\n"
     "    c->x[8] = 0x44870000ULL;\n    c->x[8] &= 0xFFFFFFFFULL;\n",
     "    c->x[8] = hos_output_size(0) * 3 / 4;\n    { float _f = (float)c->x[8]; uint32_t _u; memcpy(&_u, &_f, 4); c->x[8] = _u; }\n"
     "    recomp_store32(c,c->x[19] + 3668,c->x[8]);\n"
     "    c->x[8] = hos_output_size(1) * 3 / 4;\n    { float _f = (float)c->x[8]; uint32_t _u; memcpy(&_u, &_f, 4); c->x[8] = _u; }\n"),
    # - The render targets' GPU pool: 0x13100000 bytes (the graphics config's +1464, read in f_836ce9d0, which takes its storage from
    #   the "Graphics" heap and makes a physical pool and a virtual one over it: f_80c4a1c0 -> f_80c49070 -> f_80c49380 -> f_811c9ba0).
    #   Sized for 2560 x 1440: a 3840x2160 3D at the 4K output ran out of it and the next target came back null (crash in f_8005ed00,
    #   the pool's allocator, its +0x28 0x13100000). Scaled with the output's pixels (host/nn_applet.c
    #   hos_rt_pool_size: 687 MB at 3840 x 2160), at the config, so the storage and the pool agree.
    ("L_836cea54:;\n",
     "L_836cea54:;\n"
     "    if (recomp_load64(c, c->x[19] + 1464) == 0x13100000ULL) recomp_store64(c, c->x[19] + 1464, hos_rt_pool_size(0x13100000ULL));\n"),
    # - The "Graphics" heap holds it, made by f_83b7b340 with the other module heaps (twice: 0x34900000 bytes in f_83b7a2c0's first
    #   pass, then the heap kept, 0x348ffe20; it had under 16 MB to spare): grown by as much as the pool.
    ("c->x[30] = 0x83b7b440ULL; f_809df710(c);\n",
     "if (c->x[0] == 0x34900000ULL || c->x[0] == 0x348ffe20ULL) c->x[0] += hos_rt_pool_size(0x13100000ULL) - 0x13100000ULL;\n"
     "c->x[30] = 0x83b7b440ULL; f_809df710(c);\n"),
    # - f_83b7b340 then takes each module heap's use (its vtable +120) off the module's budget (the configured size, a table of slots)
    #   and aborts below zero (f_8351c280): the Graphics heap's use counts as the shipped one.
    ("{ uint64_t _t = c->x[8]; c->x[30] = 0x83b7b4e0ULL; A64_ICALL(c, _t); }\n",
     "{ uint64_t _t = c->x[8]; c->x[30] = 0x83b7b4e0ULL; A64_ICALL(c, _t); }\n"
     "{ const uint64_t _b = recomp_load64(c, c->x[21] + (c->x[22] << 3)), _g = hos_rt_pool_size(0x13100000ULL) - 0x13100000ULL; "
     "if ((_b == 0x34900000ULL || _b == 0x348ffe20ULL) && c->x[0] > _g) c->x[0] -= _g; }\n"),
    # - f_80b72340 (from the graphics init f_836cf4b0) makes a heap of what the Graphics heap can still give, which took the growth as
    #   well (0x1b6cb48 bytes as shipped, 0x1996cb48 grown) and left too little for the pool: it keeps its shipped size.
    ("c->x[30] = 0x80b723acULL; f_809df700(c);\n",
     "if (c->x[0] > hos_rt_pool_size(0x13100000ULL) - 0x13100000ULL) c->x[0] -= hos_rt_pool_size(0x13100000ULL) - 0x13100000ULL;\n"
     "c->x[30] = 0x80b723acULL; f_809df700(c);\n"),
]


def output_size_file(s, name):
    """One lifted file's output-size edits: (its text, each place's count in it, the lines to print). apply_output_size(), and
    nx2/chunks.py edit_c, a process per file"""
    found = [0] * len(OUT_EDITS)
    hit = False
    for i, (old, new) in enumerate(OUT_EDITS):
        # (every place: each made one, and each old text outside a made one; a new text can hold its old one. A file with
        # both is counted for both, and its old ones are left: a second made place or a stray raw one is not once)
        made = s.count(new)
        raw = (s.replace(new, "\0") if made else s).count(old)
        found[i] += made + raw
        if raw and not made:
            s = s.replace(old, new)
            hit = True
    if hit:
        if OUT_DECL not in s:
            s = s.replace('#include "a64.h"\n', '#include "a64.h"\n' + OUT_DECL, 1)
        return s, found, ["oot_patches: output size in " + name]
    return s, found, []


def check_output_size(found, required=False):
    """found: each place's count over all the files"""
    if found != [1] * len(OUT_EDITS):
        if required:
            raise SystemExit("oot_patches: the output size places were found %s times, not once each (OUT_EDITS %s): the "
                             "lifted C no longer has the text they match" % (found, [i for i, n in enumerate(found) if n != 1]))
        print("oot_patches: WARNING: the output size places were found %s times" % found)


def apply_output_size(gen, required=False):
    """required (the supported build's whole lift): each edit must be made, or found made, exactly once, else SystemExit: without
    one the Insert menu's Output resolution is ignored, or a 4K output runs out of the render targets' pool. Elsewhere (another
    build, part of a lift, by hand) a warning"""
    found = [0] * len(OUT_EDITS)
    for path in sorted(glob.glob(os.path.join(glob.escape(gen), "code_*.c"))):
        with open(path, encoding="utf-8", newline="") as f:
            s = f.read()
        out, here, lines = output_size_file(s, os.path.basename(path))
        found = [a + b for a, b in zip(found, here)]
        if out != s:
            whole_write.write_whole(path, out, newline="")
            print("\n".join(lines))
    check_output_size(found, required)


def touches(text):
    """(longshot #1576, LF1: nx2/guest_locals.py) Whether the edits here would change this text: one lifted function, written with
    its registers and flags in the context, which is the text the patches find their places in and the context the host code
    they call reads. Such a function is left that way by the lift; the rest get locals. Asked of every function as it is
    written, so no list of patched functions is kept by hand"""
    text = '#include "a64.h"' + "\n" + text   # (as a file of its own: some edits want the line their declaration goes under)
    return patch_file(text, "", True)[0] != text or output_size_file(text, "")[0] != text


# (a function by its own head, a label, a hex address; not a function merely called: "f_80522050(c)" names the callee,
# and the call's place is its return address, which is named too)
_ADDRESS = re.compile(r"(?:void f_|L_|0x)(8[0-9a-fA-F]{7})(?![0-9a-fA-F])")


def mentioned_addresses():
    """(longshot #1576, LF1: nx2/guest_locals.py) Every guest code address this file names: a function's head (void f_8...), a
    label (L_8...), a hex address (a call's return address 0x8...ULL, the tables of sites, an entry given as a number). An
    edit here pins its place by such an address, so a function that holds one is a function an edit may change: the lift
    leaves each such function as the edits expect it. An address named for another reason costs one function its locals"""
    with open(os.path.abspath(__file__[:-1] if __file__.endswith(".pyc") else __file__), encoding="utf-8") as f:
        return {int(a, 16) for a in _ADDRESS.findall(f.read())}


if __name__ == "__main__":
    apply(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "work", "sa", "gen"))
