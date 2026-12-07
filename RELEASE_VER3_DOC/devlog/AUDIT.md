# Longshot Oberon: codebase and log audit (2026-11-29, late)

Read-only audit against lsfg12.log and every MD file, plus two small code changes (BE1b, FGT1). Goal as stated by the user:
a 30 fps hard lock with zero drops at full fidelity, then 60 through frame generation, with native 60 where the scene allows.
Earlier audits are not repeated here: PERF-AUDIT-2026-11-23, RESEARCH-DRAWS-2026-11-23 (T1-T7), RDNA2-NOTES-2026-11-24,
ON-THE-TABLE-2026-11-27. Section 5 lists what was re-checked and found fine, so it is not looked at again.

## 1. Where a busy frame goes (lsfg12, first launch, steady play, ~2,000 draws, 30.0 fps)

| Thread / unit | Per game frame | Source line |
| --- | --- | --- |
| Game logic (`sead::MainThread`) | ~20 % busy = ~7 ms | `busy: over 10.0 s, CPU 20%` |
| The game's render thread (`hos Presentation Thread`) | ~17-19 ms wall inside our submits (the replay), ~5 ms of its own | `in the renderer's submits 52% (1197, 17.21 ms a present)` |
| Replay breakdown (nested: draw contains descriptors, programs, pipelines, texture lookups) | submit 17-21: draw 11-13 (descriptors 4-5, programs 2, pipelines 0.5), commands 2.5-3.2, dispatch 1.7, memory sync 0.5-1.7, queue submit 1.3-2.9 | `a frame's replay time (ms)` |
| GPU | 18.8-20.8 ms | `GPU time 19.3 ms a frame` |

**Finding F1 (corrects the handover).** Handover §3 says "the game itself is CPU-limited to 30 in busy areas". In lsfg12 the
game's logic thread is ~20 % busy. What limits a busy frame is the **replay running inline on the game's render thread
(17-21 ms)** and the **GPU (19-21 ms)**. Both fit a 30 lock on average (that is why 30 holds); neither fits 16.7 ms. Native 60
in busy scenes is a replay and GPU question, not a game-logic question.

## 2. Strategic findings (largest first)

### S1. Threaded rendering has never been run on the console
`RX_VK_ASYNC=1` (Longshot's "Threaded rendering", `vk_replay.cpp` `render_thread_mode`/`async_on`) puts the replay on its own
thread with the game one frame ahead, so a frame costs the **larger** of game render thread / replay / GPU instead of the
replay plus the render thread's own work in series. Every log since 11-18 says
`Threaded rendering: Auto: off (not safe on this run: RX_VK_CAPTURE)`. The A1-test (ANALYSIS-2026-11-21, CHANGES-2026-11-22)
was proposed and never run.
- Why it was off: it needs the submit-time capture (`RX_VK_CAPTURE=1`: written pages copied at each submit, because OoT
  rewrites double-buffered data right after a submit with no fence). The cost was estimated at "1-2 GB" on 11-17, **assuming
  VRAM mirrors**; the console has unified memory and reports no pool mirrors (`mirrors 0 (0 MB)`), so the real cost is the
  pages written per submit, kept about one frame. Nobody has measured it.
- Potential: busy frames bounded by the GPU (~20 ms, ~50 fps) instead of replay + render thread; a 30 lock with a frame of
  slack for spikes; light scenes at native 60. Cost: about one frame more latency (FG's LL1/CU1 pacing then matters).
- Upstream: nightly-894 #2281 "capture sizes admitted while keeping loading spares" is a memory change in exactly this
  area: read it when nightly-920 is pulled.
- **Rule 2 applies:** capture raises memory, so a guard comes first. Next steps: (a) read the capture's size path and add a
  per-frame byte cap with fallback to the inline replay for that submit, plus a log of capture MB per frame and peak; (b) one
  console run with `RX_VK_CAPTURE=1` alone (memory and fps only); (c) then `RX_VK_CAPTURE=1` + `RX_VK_ASYNC=1` for a few
  minutes, watching for one-frame glitches. Not a default until both pass.

### S2. The GPU is now a co-bottleneck and has never been profiled per pass
GPU 19-21 ms in busy play (FG-V2-REPORT assumed 11-14). `RX_VK_PASS_TIMING=1` (vk_gprof) gives GPU ms by pass and has never
been run on the console. **FGT1 (built tonight):** frame generation's whole recording is now one span, "framegen (FGT1)",
in that report; its GPU cost was never measured (handover estimate: HB1 "well under 1 ms", the rest unknown).
- One diagnostic run with `RX_VK_PASS_TIMING=1` (not for normal play) gives: FG's cost, FSR 3.1's, the shadow passes', the
  mesh fallback's compute, and the scene's.
- Then, by size: **FG on an async compute queue** (QF1: family 1 has 4 compute+transfer queues; FG reads two finished frames
  and writes a made one, independent of the next frame's graphics work: an ideal async job); **`RX_VK_PASS_BARRIER=game`**
  (PERF-AUDIT E4, deferred "until the CPU frame is under ~13 ms": GPU time matters now); **shadow map 50 %** (Q6);
  RESEARCH-DRAWS T3 (fallback dispatch batching, also cuts GPU barriers).
- FG-V2-REPORT's "async compute would save nothing" rested on 11-14 ms GPU; it does not hold for busy scenes.

### S3. Hitches, the obstacle to zero drops (lsfg12: 153 slow submits, ~45 over 33 ms)
Led by (largest nested part other than draw): descriptors 92, queue submit/slot wait 43, programs 4, dispatch 1.
- **Descriptors → texture lookups → uploads** (20-110 ms): textures made and uploaded on first sight. Known (ON-THE-TABLE #3:
  creation cost per texture whatever its size; upstream #2330 async ASTC chunks). The upload budget (20 ms) is already tuned:
  8 ms made the ground flicker (placeholder). Direction stays: cheaper or off-thread texture creation.
- **Slot wait 40-140 ms**: the replay waiting for the GPU (ASTC decode bursts after the frames above). Same root.
- **programs 40-124 ms** in a few frames (8805, 8937, 9200, 3403): programs or pipelines made again on re-entry. Check against
  `RX_VK_PIPE_AREAS=3` (areas left behind let go) on the next run: if the spikes line up with returning to an area, the
  trade (memory against re-entry hitches) can be tuned (4 areas, or keep modules longer).
- With S1, part of each spike is absorbed by the frame of slack.

## 3. Stale or wrong in docs and comments (fix the text; no behaviour change)

| # | Where | What | Truth (lsfg12 / code) |
| --- | --- | --- | --- |
| D1 | HANDOVER-MASTER §3, §10.2 M2, MASTER-PLAN | Walk-in slowdown blamed partly on "~2 ms/frame CPU unswizzle on the presentation thread" | CPU unswizzle averages **0.10 ms**/frame, worst 1.13 ms (138 lines); big textures already go to the GPU (`upload_unswizzle_gpu`, 8 MB+). M2 step (a) is worth far less than stated |
| D2 | HANDOVER-MASTER §3 | "The game itself is CPU-limited to 30 in busy areas" | F1 above |
| D3 | FG-V2-REPORT §async | Dismissed on 11-14 ms GPU | 19-21 ms busy (S2) |
| D4 | vk_texture.cpp ~95-99 | Reserve "(1024)" | Default table sets 768 (`ps5_env_defaults`); 1024 is only the fallback. Same in the TH1 comment ("the reserve (1024)", "memory short line (1024)") |
| D5 | vk_texture.cpp, emergency comment | "under 512 MiB free" | `HOS_PS5_MEM_LOW_MB=384` (log: "emergency under 384 MiB") |
| D6 | host/hos_main.c `base_profile` | `RX_VK_VRAM_MB=768`, `HOS_PS5_TEX_RESERVE_MB=2048`, `HOS_RES_SCALE=0.75` | Dead: `ps5_env_defaults` (or the env file) sets them first and `setenv(...,0)` keeps the first. The known precedence issue, left by choice; worth a comment so nobody tunes the dead line |
| D7 | BE1 (fixed tonight as BE1b) | "every third present" | Was every 30th: the pass runs only every 10th (`dead_targets::pass_due`) |

## 4. Longshot nightly-877 → nightly-920 (all 11-28/29), what matters for the PS5
Local clone: `sources\LongshotN876` = a845154d. Newest: nightly-920-01d6878b. Compare once pulled (commands in the reply):

| PR | Nightly | What | For us |
| --- | --- | --- | --- |
| #2281 | 894 | Capture sizes admitted while keeping loading spares (memory) | **Read first**: S1's capture memory |
| #2666 | 884 | Reused box light starts neutral (Ganon's Castle dark squares) | Correctness: take |
| #2736 | 900 | Foliage impostor views blended on the performance path | Check: visual/perf, foliage is our heaviest path |
| #2743 | 900 | Lens eye pass finds the multiply before mapping program uses | Small perf: take if clean |
| #2778 | 912 | Shared SPIR-V store compacted during preparation | Check (memory: ON-THE-TABLE #7 "packed SPIR-V ~240 MB"); must not touch stamped files |
| #2684 | 877 | Float ops with NaN lanes answered inline (lifter, CPU) | Game-logic CPU: low value (F1), needs a re-lift |
| #2036 | 894 | Havok cloth solver/collisions/skinning on host kernels (CPU) | Game-side CPU: low value (F1), check effort |
| #2182 | 895 | RX_VK_PRESENT_PROBE / RX_VK_QUEUE_PRIORITY diagnostics | Maybe: queue priority for the graphics queue (S2) |
| #2760 | 904 | Doubled slash in a RomFS path finds the mod's file | Cheap: take if host romfs matches |
| others | | DLSS/Streamline FG, HDR10, Maxwell, builder, launcher, queue, audio pause, debug tab, logo | PC only |

## 5. Checked and fine (do not redo)
- Env switches on hot paths are read once (static lambdas); no per-draw getenv found.
- Per-draw profiling is sampled (`ProfScopeHot`, clock read only on picked draws).
- Native TLS (local-exec) for host and renderer since 11-18; only the RADV archive keeps the wrapper's emulated TLS (RADV's
  command recording uses little TLS: not worth a driver rebuild for this alone).
- Descriptor reuse, push descriptors, slot generations: in place; ~300 of ~2,000 draws a frame keep their neighbour's set,
  which matches OoT's texture changes (RESEARCH-DRAWS T5 conclusion holds).
- GPU unswizzle on for big textures; readback waits ~0.28 ms/frame.
- Parallel replay: measured on the console (mixed, crashed once), removed upstream, refused by the recorder thread: leave.

## 6. Code changes tonight (dev tree, not committed)
| Tag | File | sha1 | Backup | What |
| --- | --- | --- | --- | --- |
| BE1b | gpu/vk/vk_texture.cpp | e8146144 | `_port1125b\before_be1b` | BE1 on every pass; "armed" and "nothing let go, why" lines |
| FGT1 | gpu/vk/vk_framegen.cpp | b269fb34 | `_port1125b\before_fgt1` | FG's recording as one GPU span under RX_VK_PASS_TIMING=1; nothing otherwise |
BE1b is in the user's lsfg13 (declogs\1.log) build; FGT1 came after it and needs the next build.

## 7. Suggested order
1. declogs\1.log: read UI1b and BE1b lines (no change needed).
2. Next build (FGT1): one short diagnostic run with `RX_VK_PASS_TIMING=1` → the per-pass GPU table (S2).
3. S1 step (a) in code (capture byte cap + log), then the capture-only run, then capture + async.
4. Port #2666/#2743/#2760 and read #2281/#2736/#2778 from nightly-920.

## 8. declogs\1.log (11-29 late): build with BE1b + UI1b + FGT1; env adds RX_VK_PASS_TIMING=1 and RX_VK_ASYNC=1, DLSS_LOD_OFFSET -1.2
**Threaded rendering ran WITHOUT the capture** (`submit-time capture of written pages off`): RX_VK_ASYNC=1 forces the render
thread on even though Auto calls that unsafe. Results against the earlier runs (all FG, 30 lock):

| | late frames | hand-over → shown | 12-17 ms apart | 17-25 ms apart | over 25 |
| --- | --- | --- | --- | --- | --- |
| lsfg11 (sync) | 1.27 % | 30.5 ms | 80.4 % | 17.5 % | 1.4 % |
| lsfg12 (sync) | 1.70 % | 34.1 ms | 86.9 % | 11.3 % | 1.2 % |
| 1.log (render thread) | **0.58 %** | 30.5 ms | 60.5 % | 36.7 % | 2.0 % |

- The game's render thread fell to ~1 % CPU (submits 0.11 ms a present); the render thread replays in 17-20 ms with
  **14-17 ms idle a frame**: S1's headroom, measured. Busy scenes 1,900-2,500 draws at 30.0 fps.
- "Rough": shown-apart spread around 16.7 ms widened (bucket edge 17 ms: mostly 15-18 ms, ±1 ms jitter), plus about one
  game frame more input latency that the hand-over→shown number does not count (the game runs a frame ahead). And without
  the capture, OoT's rewrites after a submit can land in a frame being replayed (one-frame wrong data): ask the user.
- Host heap ~1,750 MB against ~1,450-1,560 in lsfg12 (the render thread's queues: 127-181 jobs queued at a present).
- Next for S1: capture on with a small spare ceiling (`RX_VK_CAP_SPARE_MB`, Longshot #2281: the capture's spare pool has a
  byte ceiling, their default the card's 768 MiB; on the console start at 128-256), first alone, then with RX_VK_ASYNC=1;
  try `RX_VK_FG_LOWLAT=0` with the render thread (LL1 chases GPU-done times that now jitter more).

**GPU pass timing (busy play, per game frame; timestamps serialise the GPU, so read shares):** timeline 13-19 ms;
draw passes 4.58 ms (24 %), **compute dispatches 4.25 ms (22 %, ~194 a frame, ~22 us each)**, **frame generation 2.5-3.1 ms
(14 %; 0.4 on the title)**, barriers ~1.3 ms (~600 a frame), FSR 3.1 ~1.2 ms (accumulate 0.58), 5.1 ms between spans.
Conclusions: FG on an async compute queue takes ~2.7 ms off the graphics queue; the dispatches (mostly the mesh fallback's and
OoT's culling) cost as much GPU as every draw pass: RESEARCH-DRAWS T3 (batch them at the game's barriers) is a GPU lever too.

**BE1b works:** armed at 872 MB free and let go of 12 textures at once. When due with nothing to do, every old texture is
GPU-drawn (the TH1 pass already took the uploaded ones): the lsfg12 silence was the 30-present gate plus that.
**UI1b works:** only 1x1, 1-level textures spared.

## 9. Upstreams pulled 11-29 (sources\LongshotN920 = 01d6878b, sources\Rekarina201 = v2.0.1)
Note: both clones were made with --reference from WSL; their alternates point at /mnt/z/...; in the device VM use
`GIT_ALTERNATE_OBJECT_DIRECTORIES=$HOME/mnt/OOTremake/sources/LongshotN876/.git/objects` (or Rekarina127's).

**Longshot 876→920 (44 commits), verdicts:** #2281 capture spare admission (vk_memory.cpp, 35 lines): **take with S1**.
#2182 RX_VK_QUEUE_PRIORITY / PRESENT_PROBE (vk_main, vk_replay +397): maybe, for async compute priority. #2743 lens eye pass:
**no** (gpu/vk/eden: stamped). #2778 SPIR-V store compaction (spirv_pack.h format): no for now (re-preparation risk).
#2666 box light, #2736 foliage impostors: game "site" patches (game/oot_sites.c, sites.toml): our tree has no game/ sites
mechanism (nx2 lifter): would need re-expressing as nx2 patches and a re-lift; #2666 is a Ganon's Castle correctness fix,
worth it at the next re-lift. #2684 (Rust builder), #2036 (Havok cloth, 91 files, game CPU): no. The rest: PC only.

**Rekarina 1.2.8→2.0.1** (own C runtime: ideas, not patches; docs/oot-notes.md +2,058 lines is the record):
- *Room for the next map* (11-25 night): the left map's textures go behind the loading screen when free room is under
  LOAD_ALL_ROOM_MB (1,536) whatever the budget, because the next map adds 1.3-1.45 GiB. Ours (ZP2/ZP3) acts after the load
  and 30 presents later; lsfg12 arrived at 568 MB and fell to 419. **Candidate ZP4: purge during the dark run when room <
  1,536 MB.** Lowers memory: allowed on by default after one console run.
- *BC7 and exact alpha* (mode 6's shared p-bit): already fixed in our bc7_encoder.comp (HeyListen issue 16); BC2C's view is
  sRGB (vk_texture.cpp:226): **both ruled out for the BC2C shadow bug**. Remaining lead: "disappears up close" = the finest
  mip or the near shadow cascade (an alpha-tested caster pass reading the colour texture): needs a per-texture dump.
- Also worth reading next: "a 4 GB card: evictions that come back soon", "the far shadow map's size (farshadow)",
  "Shadow resolution (sunfit)", "RX 6600 to 6950 lose the device at their task draws" (mesh emulation on RDNA2),
  "staging blocks kept through an arrival", "shader code the in-game preparation read stayed pinned".
- Memory priorities (VK_EXT_memory_priority): Windows paging only: n/a.

## 10. Built 11-29 near midnight (dev tree, compile-checked, not linked or run)
| Tag | File | What | Switch |
| --- | --- | --- | --- |
| CG1 | vk_memory.cpp | Capture guard (PS5, only with RX_VK_CAPTURE=1): kept captures' bytes follow free memory: 768 MB at reserve+band+512 free, 256 over reserve+band, 128 over the reserve, 32 under, 0 in the emergency; spares at most a quarter (trimmed at once); the texture-storage shadow (up to 256 MB) off by default on the PS5 (RX_VK_TEX_CAPTURE=1: on). Log `(CG1)` when the level changes | with the capture only |
| ZP4 | vk_texture.cpp | During a load's dark run, while free < 1536 MB, uploaded textures last used ≥90 presents before the load go, 512 a pass; those used just before the load stay. Log `during a load: ... (ZP4)` per load | `RX_VK_ZONE_LOAD=0` off; `_ROOM_MB` 1536, `_KEEP` 90, `_N` 512 |
Backups `_port1125b\before_cg1`, `before_zp4`; tarball `zp4_cg1_1129.tgz`.

1.log hitch counts against lsfg12 (per 1000 presents): slow submits 9.5 vs 16.6, over 33 ms 2.5 vs 4.7; but every 20 s window
had one over 50 ms (11/11 vs 22/27), and the presents waited for the render thread's signal at ~550 of 600, 5-7 ms each:
fewer drops, less even. Fidelity note (user, 11-29): no fidelity loss is acceptable; floors want more detail. Anisotropy is
already 16x ("made with 16"); TEX_MAX_DIM stays 1024 (rule 3); the remaining lever is colour BC1 → BC7 (BC2C), which waits on
its shadow bug (two causes ruled out tonight, §9); BE1/ZP4/CG1 keep the memory that pays for it.

## 11. declogs\2.log (render thread + capture, CG1/ZP4 build) and the user's three issues (11-30, ~00:40)
**2.log:** late frames 0.26 % (best of any run), hand-over→shown 30.3 ms; capture cheap: 13-25 buffers kept, 66-100 MB, ~1.4 MB
copied a submit in 0.22 ms; ZP4 freed 284 / 158 / 435 MB during loads; lowest free 687 MB (lsfg12 419); CG1 flapped at its
1536 line (fixed: CG1b hysteresis). Pacing unchanged from 1.log (36 % shown 17-25 ms apart). **Cause found:** on the PS5
RX_VK_PRESENT_AHEAD=0, so each made frame's copy is submitted on the graphics queue behind the next game frame's GPU work; with
the render thread the next frame is already queued (game a frame ahead), so the made frame waits behind up to ~19 ms of it.
Fixes in order: A/B `RX_VK_PRESENT_AHEAD=1` with the render thread (off since PA1 for back-to-back presents without it);
`RX_VK_FG_LOWLAT=0`; then FG + its copies on a family-1 compute queue (S2), with Longshot #2182's queue priority.

**Issue 1, specks in transitions (video 1, the Market tunnel):** every other frame = made frames only. During a fade the game
keeps drawing the scene under its black, so all of it reads as HUD; the composite's small T (≤ 3x3 median + 0.1) let the made
scene's bright archway through on black, and HB1 could take the whole fade as one "piece" and move part of it (the cluster
jumping up). **FS1** (shaders, built 11-30, needs `_tools/build_fg_shaders.sh` in WSL): a pixel shown black under a black layer
stays black (fg_hud_composite.comp); a piece over 1600 cells (~5 % of the picture) is an overlay, never moved (fg_hud_track.comp).
The archway's sparkles during the fade itself look like the particle problem (M3), not the fade.

**Issue 2, Link white then see-through for ~1 s at the first water contact (video 2):** consecutive frames, so the renderer,
not FG. Most likely his wet look's new textures deferred by the upload budget and sampled as the placeholder. **CD1**
(vk_draw.cpp): a skinned (character) draw never defers its new textures (`RX_VK_DEFER_CHARACTERS=1`: as before). If it still
happens, a run with `RX_VK_UPLOAD_BUDGET_MS=0` decides between deferral and a pipeline built on first use.

**Issue 3, autowalk transitions and song cutscenes look 30 fps:** not proven by 2.log. FSR's drawn frames and FG's HUD-less
frames drop by ~100-130 per event, but those line up with the loading screens. Leading theory: in those sequences the game
updates the picture less often than it presents (repeated game frames), so FG interpolates between identical frames; second:
the temporal chain off in them (no game motion, no HUD-less frame). Needs FG dumps of a song sequence
(`RX_VK_FG_DUMP=1`, `RX_VK_FG_DUMP_EVERY=8`, `RX_VK_FG_DUMP_MAX=40`, no PITCH line: ~11 s of play from the first made frame,
~65 MB a dump). If repeats are confirmed: detect a repeated game frame (camera and picture unchanged) and interpolate across
the real gap.

Built: CG1b (vk_memory.cpp), CD1 (vk_draw.cpp), FS1 (two shaders). Backups `before_cd1`, `before_fs1`; tarball
`fs1_cd1_cg1b_1130.tgz`. Shader compiler: `_tools/build_fg_shaders.sh` + `_tools/spv_to_header.py` (WSL, glslang-tools).

## 12. 3.log / 4.log and the FG dumps (11-30, ~01:00)
**3.log, two separate tests:** launch 1 `RX_VK_PRESENT_AHEAD=1`: late 16.9 %, shown <7 ms 14 %, >25 ms 16.5 % (back-to-back flips,
as PA1 found on 11-28): **out**. Launch 4 `RX_VK_FG_LOWLAT=0`: late 0.9 %, 12-17 ms 68 %, 17-25 ms 28 %: no better than LL1 on.
4.log (normal env + dumps): 82 % at 12-17 ms (scene-dependent).

**The "30 fps" scripted sequences, settled by 4.log + img_dump\transition (dumps 000-020):** 000-015 = title and file select
(no chain there: correct), 016 the loading black, 017-020 Link with the ocarina and the song's close-ups (Sun's Song). In the
song the chain ran (game_have 1, HUD-less frames) and the made frames are **real motion**, not blends (crops: one sharp hand
between its places; Navi single, her wings torn at the edges). What was wrong was the **game's own rate: 21.9 → 28.2 → 29.3 fps**
in that stretch (walk-in after the load, new close-up textures: slow submits of 15-35 ms, uploads). Fixed 2x of 26 fps is ~52
fps on a 60 Hz screen: frames land unevenly on refreshes and it reads as 30. Two fixes: fewer upload stalls (texture creation off
the replay thread, ON-THE-TABLE #3 / Longshot #2330), and **Auto frame generation** (a frame at each refresh, its own t).
**AU1** (vk_menu.cpp, built): `RX_VK_FRAMEGEN_MULT=1` now selects Auto (it was clamped to 2+). Options file key:
`frame_generation=1` (2 = 2x).

**Pacing with the render thread (S1):** `RX_VK_PRESENT_QUEUE=1` exists (upstream: presents on a compute-family queue, game
frames over 22 ms 13 % → 1 % on a PC) but moves only vkQueuePresentKHR; the made frame's blit into the swapchain image stays on
the graphics queue (vk_replay.cpp present_image → queue_flush_locked_ex, "swap_rendered on the replay's queue"), still behind
the next frame's work. Worth one env run (CPU-side lock contention). **Root fix, to build (PQ1):** FG's display copies on the
compute queue: a command pool of the compute family, the FG set images VK_SHARING_MODE_CONCURRENT (graphics + compute; the
swapchain's images are shared already when the present queue exists, vk_main.cpp:984), the copy as vkCmdCopyImage where the
formats match or a small compute pass (vkCmdBlitImage is graphics-only), waiting on the set's timeline value and the
acquire semaphore, signalling swap_rendered; then optionally the FG synth passes themselves (2.5-3.1 ms) on that queue.

**BC2C (RX_VK_ASTC_COLOR_BC7) shadows: NOT fixed.** Ruled out tonight: BC7 alpha p-bit (encoder keeps 0/255), the sRGB view
(vk_texture.cpp:226), reuse copying across formats (reuse_shape includes the kept format). Open lead: the BC7/BC1 choice is made
at each creation from free memory, so a texture remade later (TP restores as the camera comes close) can change format.
Bisect, one run each with BC2C on: (a) + `RX_VK_TEX_FIRST_SMALL_MB=0` (no small-first remakes); (b) + `RX_VK_FSR_LOD=0` (no
negative LOD bias: tests the finest-mip path). If (a) fixes it: make the choice sticky per texture.
Water (CD1): fixed, confirmed by the user.

## 13. Logs 5-7 and three videos (11-30, ~01:30)
**Pacing:** Auto (`RX_VK_FRAMEGEN_MULT=1`, logs 5-7) is worse on the console: 8.4-10.1 % of frames shown over 25 ms apart (missed
refreshes, felt as hard drops) against 1.5-1.6 % at 2x; log 5 cut 417 sets. `RX_VK_PRESENT_QUEUE=1` never engaged (no line either
way: the queue was not made). The user confirms: both off feels better. Keep fixed 2x; the fix remains PQ1.
**Transitions at "30 fps" (videos: Sun's Song end, tunnel):** in fades the frame-to-frame change alternates big/small and the
brightness comes in equal pairs: HC1 laid the new frame's T over the made scene, so a fade (a black layer after the upscale)
stepped at 30. **FS2** (fg_hud_composite.comp + vk_framegen.cpp, two more bindings: the frame before's presented picture and
scene): where the layer is a darkening alone and stays put, T at the made frame's time = mix(T before (presented/scene by
luminance), T now, t), over the made scene. Also supersedes the black-frame speck leak that FS1 left (video 1: specks on made
frames 78/80/82 only). Needs `_tools/build_fg_shaders.sh` again.
**The "light thing" (video 3, a Kakariko building):** the facade is shadowed from afar and fully lit up close, every time Link
walks to it: distance-based. Every run since lsfg11 used the 75 % static shadow map (9216x9216). Leading suspect: the 75 % map
near the camera. **SM1** (vk_texture.cpp): `RX_VK_SHADOW_MAP_SIZE=100` honoured on the PS5 only while free memory > reserve +
band + 640 MB at its creation, else 75 % with a log line. BC2C itself is active in log 7 (128 BC1 against 2,030 BC7/BC3) and
not proven guilty of the shadows.
**Water flash back with BC2C on:** **BC2S** (vk_texture.cpp): the BC7/BC1 choice sticks to a texture (storage, format, size),
so a texture never changes format between makes.
Backups `before_fs2`, `before_bc2s` (SM1 is in the same file after BC2S; its own backup is BC2S's file); tarball
`fs2_bc2s_sm1_1130.tgz`.

## 14. 8.log, daytime stairs, building shadow (11-30, ~01:45)
8.log ran the build from before FS2/BC2S/SM1 (the user had not rebuilt). It still settles one thing: `RX_VK_SHADOW_MAP_SIZE=100`
applied ("the static shadow map at 100% of its side") and the building's shadow still popped in up close: **the 75 % shadow map
is ruled out**. BC2C was on in it (32 BC1 vs 586 BC7/BC3). The popin also shows at night and without the PerfCombo mod. Deciding
test still owed: the same building with `RX_VK_ASTC_COLOR_BC7` removed. If it pops in then too, BC2C is innocent and the cause
is elsewhere (the game's near shadow cascade / its contact shadows: a per-pass look with RX_VK_PASS_TIMING=2 there next).

**Daytime stairs with FG (videos 1-2):** the made frames (45, 47, 49) break into 8x8 blocks on the upper steps during fast pans;
the game's frames are clean. Night is fine. Offline (an.py synth3 on hookshot dumps 003/010): trusting the game's vectors more
makes it worse (bad 3.9 → 6.1 %, 6.7 → 11.7 %; they already win 91-95 %); the fallback is the agreement test: its thresholds
are absolute (0.05-0.16 of full range), so on bright, sharp, repeating stone a correct vector's sub-pixel sampling difference
crosses them and the pixel takes "the nearer frame", block by block; at night the same difference is tiny. A threshold relative
to local brightness, or looser where the pixel takes the game's vector, cut the fallback pixels ~40 % (6.7 → 4.1-4.2 %, 3.9 →
2.5 %). **Next (FS3):** confirm on daytime stair dumps (`RX_VK_FG_DUMP=1`, `_EVERY=8`, `_MAX=20`, pan on the sunny stairs),
check characters for ghosting, then the relative threshold in fg_synth3.comp (game-vector pixels only).

## 15. 9.log: the start-up crash (nn.npln), BC7 cleared, pacing trade-off (11-30, ~02:05)
**BC2C cleared:** the building's shadow popin also happens with RX_VK_ASTC_COLOR_BC7 off (user). Neither BC7 nor the 75 % shadow
map: open, next a per-pass look at that spot.
**Start-up crash:** SIGSEGV on thread nn.npln.Worker (another log: nn.npln.Callback), fault address 0x10000000f8. Symbolized
against work/ps5/link/llvm-pie.elf (image base 0x400000): thread_entry → game f_82149590 (the NPLN worker) → f_8504e400 →
f_8504ae60 → f_8504d000 → hle nn::os::LockMutex → obj (obj_mutex_ix) on a MutexType at a garbage pointer (0x1000000008:
neither guest 0x4_xxxx_xxxx nor host heap 0x20_xxxx_xxxx). Every launch also shows "nn.npln.Worker waiting 10 s; held by
nn.npln.Worker". NPLN (Nintendo's network services, built into the game) runs with every nifm/socket call stubbed. **NP1**
(host/hos_thread.c): on the PS5 a thread named nn.npln* is not started (marked started, no host thread: WaitThread and
DestroyThread return at once; hos_thread_destroy handles a null handle). Log: `thread nn.npln... not started ... (NP1)`.
`HOS_NPLN=1`: as before. Risk: game code waiting for an NPLN reply; to watch on the first boots.
**Pacing:** with the render thread (2/8/9.log) late frames 0.26-1.0 % but evenly spaced frames 62-70 %; without it (lsfg11/12)
late 1.3-1.7 % and even 80-87 %. Until PQ1 (FG's display copies on the compute queue), RX_VK_ASYNC is a choice between fewer
drops and evener pacing; the user feels the pacing more.

## 16. New dumps (transition/fgdump 000-019, 23:52), FS3 and FS4 (11-30, ~02:20)
9.log's build had FS2 (headers 23:47 after the .comp at 23:10; link 23:48) and the transitions still stepped: the new video's
fade has brightness in equal pairs (99: 55, 100: 55; 101: 54, 102: 54) and one near-copy (99→100: 0.1). That fade is drawn in the
scene (the HUD-less frames darken), not as a layer after the upscale, so FS2's composite never ran on it. In fg_synth3 the moving
pixels disagree in a fade with the camera moving and GH1 takes the nearer frame's pixel whole: its brightness. **FS4**
(fg_synth3.comp): that pixel brought toward the other frame's brightness by t with FA1's 1/16-luma ratio (clamped 0.8-1.25: a fade
moves a few % a game frame; a bright thing crossing a dark one cannot scale a pixel by more than an eighth); where either place is
black at 1/16 (the last step into black, the first out of it: the tunnel's specks), the two samples blended by t.
**Stairs:** dump 019 is the sunny Kakariko stairs mid-pan (98 % of the steps' moving pixels on the game's vector). Offline, the
steps' disagreeing pixels: now 1.38 %, looser band 0.65 %, brightness-relative 0.61 %, both 0.46 % (legs unchanged). **FS3**
(fg_synth3.comp): with the game's vector, the misfit scaled by 0.25 / max(0.25, the pair's brightest channel) and judged on
0.10-0.25; the search's vector keeps 0.05-0.16. `_tools/build_fg_shaders.sh` now compiles fg_synth3 too. Backup `before_fs3`
(before FS3 and FS4), tarball `fs3_fs4_1130.tgz`.

## 17. 10].log (build with FS3/FS4/NP1, render thread on) and the two videos (11-30, ~02:35)
**NP1 works:** "thread nn.npln.Worker (the game's online library) not started", no crash.
**Transitions:** FS3/FS4 were in this build (synth3 header 00:00 after its source 23:58, link 00:03). The videos: smooth play
before the fade, then one duplicated frame exactly where the fade starts (0.1 change), then big/small alternation for the whole
fade; brightness now mixed (55, 56, 54, 55): FS4 moved brightness but the made frames' motion is still the frame before's.
Suspect: in these scripted fades the motion search fails on fading luma and the game's motion is absent or untrusted; to check
with dumps of a fade (no dump of one yet: the dump counter starts at the first made frame, so 000-015 are always the title).
**Pacing, the real cause:** in the heavy area of 10].log (~3,330 draws a frame) the game itself runs 25.5-29.4 fps, so FG shows ~54
and 90-99 % of frames land 17-25 ms apart. Nothing is saturated: render thread 19 ms of jobs and 17 ms idle a frame, main thread
23 % busy, the presentation thread 43 % waiting in present, GPU 16-20 ms. The serialization: the render thread's frame gate starts
frame N's replay only after the main thread's signal for N (correct: earlier replay flashed black), and "presents after the CPU's
signal: 403 of 600 waited 16.28 ms each"; with RX_VK_PRESENTS_AHEAD=1 the game's present of N+1 waits for N's replay: 16 + 19 ≈ 35
ms a frame. Readback waits are small here (0.7 a frame at 2 ms). **Test: `RX_VK_PRESENTS_AHEAD=2`** (env, 1-8): the replay of N then
overlaps the game's N+1 and N+2; one more frame of latency; captures kept grow (CG1 bounds them). The game's main thread also
waits once a frame for the previous present's fence (vk_replay.cpp ~7190): 2 may not free all of it.
**Building shadow / vines:** still there. Lead: the game's near shadow map (LocalDepthShadowParam) and its casters through the
mesh fallback's GPU culling (RX_VK_TASK_NOOCCL already set for the one known culling shader; RX_VK_MESH_NOCULL is a translator
switch: re-preparation). Next: RX_VK_PASS_TIMING=2 at the building (per-program GPU spans) to find the near shadow pass.

## 18. 11.log (PRESENTS_AHEAD=2, PASS_TIMING=2) and FA2 (11-30, ~02:55)
PRESENTS_AHEAD=2 changed nothing: heavy area 21.5-29.8 fps, presents still waited 11-17 ms for the main thread's signal, render
thread idle 12-14 ms a frame. The limit is upstream's own note (vk_replay.cpp "Frame overlap"): OoT's main thread waits once a frame
for the fence of the frame before's present (0x8042cde0) and signals its next frame only after it, so the render thread gets frame N
once the GPU has finished N-1. Longshot's "frame ahead" code is counters only (measuring whether answering early is safe); our logs
read "100.0 % of them took nothing that came with the signal". The present poll itself is already answered at once (Hookshot PR
2910's idea, nvnEventGetValue). **FA2** (host/nvn_native.c nvnSyncWait, opt-in `HOS_NVN_FENCE_EARLY=1`, render thread only, thread
sead::MainThread only): the wait is answered once the replay has recorded past the fence (rx_nvn_replayed), within the wait's own
timeout and 50 ms; else the GPU wait as before. Safe in principle with the capture on (replay and GPU read what each submit
captured; readbacks of GPU results keep their waits). Logs: the first 12 waits with their lr (to pin the call site), and a count line.
Backup `before_fa2` (hos_thread.c / hos.h unchanged in the end), tarball `fa2_1130.tgz`.
Stairs (FS3): "a bit better, still a bit off" (user).

## 19. 12/13.log: the pacing's real cause (a drift on the refresh grid), RS1, DC1, FD5 (11-30, ~03:40)
**Pacing, measured across every log** (all "frames shown on time" windows summed): lsfg10 (sync) 90.4 % of presents 12-17 ms apart,
17-25 only 9.1 %; declogs 1-13 (render thread) 39-82 % at 12-17 and 16-58 % at 17-25. In 13.log's heavy area the game's own frames
are 30-40 ms apart in ~80 % of the windows (>40 in 3-8 %) and the GPU is 19-21 ms a frame with 7.7 ms idle (so neither the GPU nor
the game's rate alone explains it), yet 30-40 % of presents are 17-25 ms apart. Cause (display_main): the line's step is
`interval / shown`, interval the game's smoothed frame time: ~34.5 ms with the render thread (33.3 with a 50 now and then), so the
step is 17-18 ms. The swapchain is FIFO on the console ("4 images, fifo (V-Sync Auto)"), so each present lands a little later on the
16.7 ms refresh grid than the one before until a refresh gets none (a repeat) — a periodic judder even while the game holds 30. With
sync (lsfg10) the game's frames came 33.3 exactly, step 16.7, no drift. FA2 (12.log) did not change the game's ~34.5.
**RS1** (vk_framegen.cpp display_main, opt-in `RX_VK_FG_SNAP=1`): a step within a fifth of the refresh period (display_refresh_mhz,
60 Hz when unknown) is the period itself. A late game frame still waits (its own hitch), no drift between them. Log line "the line's
step the refresh period … (RS1)". Backup `before_rs1`.
**DC1** (vk_main.cpp, opt-in `RX_VK_EDS3_CLAMP=0`): the depth clamp baked into each pipeline instead of vkCmdSetDepthClampEnableEXT.
The game asks for the clamp on its shadow cascades (Rekarina's notes: without it, casters in front of a cascade's near plane are lost
and walls near the camera are sunlit; ours: walls/vines lit near, shadowed far, day and night). 13.log: "extended dynamic state 3
yes", so on the console the clamp is only ever set dynamically; a RADV build that does not re-derive depth clip from a dynamic clamp
would show exactly this. Log line "the depth clamp in each pipeline … (DC1)". Costs more pipeline variants (clamp in the key, already
there). Backup `before_dc1`.
**FD5** (vk_framegen.cpp fgdump_record, opt-in `RX_VK_FG_DUMP_FADE=1` with `RX_VK_FG_DUMP=1`): dumps only while the picture's mean
1/16 luma changes over RX_VK_FG_DUMP_FADE_PCT (6) % a frame, read back from a 4-slot ring three frames late; `RX_VK_FG_DUMP_SKIP=<game
frames>` skips the title. Log "a fade at game frame N (luma a -> b) (FD5)". Backup `before_fd5`.
Tarball `rs1_dc1_fd5_1130.tgz`.

## 20. Galaxydog PS5 (Star Fox, NS2, github.com/Noentiendosw2/Galaxydog-ps5) compared, and WS1 (11-30, ~04:00)
Same stack as ours: static recompilation of the ARM64 code, NVN on Vulkan, RADV linked in (the same PS5_Vulkan revision 7f492b4c),
base PS5, no mesh shaders, nongg. Its "4K60" is the author's claim with caveats: at 4K 70-75 % of the game at 60, dips to 30-35;
1080p 90-95 %, dips to 50-55; worst case Corneria 38-45 fps at 3,500-4,100 draws. Its own notes: resolution barely matters, the
CPU is the limit, the game and its command translation run one after the other each frame (no render thread; "next lever, not
done"). Star Fox is a far lighter game per frame than OoT's towns, and it has no frame generation. What it did that we did not:
- **RADV's wait sleep** (their patch 0001): the console winsys spins 1.5 ms then sleeps 1 ms between checks, so GPU work done just
  after the spin is seen up to 1 ms late; a game that waits for a fence every frame (OoT at 0x8042cde0) runs in step with it.
  **WS1**: `--wrap=radv_ps5_sleep_us` (ps5/tools/link.py and link.sh) and `__wrap_radv_ps5_sleep_us` in host/ps5/win32_ps5.c;
  opt-in `RADV_PS5_WAIT_SLEEP_US=100` (20-1000; unset: 1 ms as before). No driver rebuild. Backup `before_ws1`.
- Per-draw CPU work (texture-binding cache across frames −15 %, skip redundant binds −10 %, versioned binding state −6 %): ours
  runs on the render thread already, and its frame-to-frame measurements in our logs show the render thread 12-17 ms idle a frame.
- TSC clock: ours already uses it (win32_ps5.c QueryPerformanceCounter). The display is 59.94 Hz there too (ours: "presenting at
  59.94 Hz"); RS1 takes the period from display_refresh_mhz.
Tarball `ws1_1130.tgz`.

## 21. 14.log (FA2 + DC1; RS1 not set) (11-30, ~04:20)
- DC1 was active ("the depth clamp in each pipeline … (DC1)") and the wall shadow did not change: the dynamic clamp is ruled out.
- FA2 (HOS_NVN_FENCE_EARLY=1) brought the first-water-entry flash back (user): letting the main thread go at the replay instead of
  the GPU lets a CPU read of GPU-written data see the frame before's. FA2 is unsafe as it stands: leave it off.
- Pacing in 14.log is the same as 12/13 (55 % 12-17 ms, 41.5 % 17-25): RX_VK_FG_SNAP was not set, so RS1 is still untested.
- Rekarina's notes (oot-notes.md 2026-11-07): static geometry casts no cascade shadows by design (baked RBake lightmaps; the cascades
  hold foliage and characters), so a building's shadow is the static shadow map and the lightmaps, not the sun's cascades. The
  "names texture #4855 (format 9 = VK R8_UNORM) for a depth comparison: bound as nothing" lines are stale light-table entries
  (element 10 only), not the wall's shadow.
- Next for the wall: a frame dump at the wall, far (shadowed) and near (lit), with the existing file trigger: RX_VK_DUMP_FILE=
  /data/hookshot/dumpnow RX_VK_DUMP_DIR=/data/hookshot/fdump (a file put there by FTP dumps the next frame; the PS5 dump guard holds
  it to 160 MB and 1.5 GB free). Compare the passes that sample the static map between the two.

## 22. 15.log (RS1 + WS1) and the long pass: where the frame goes, PQ0/PQ1, RP1, FT1, DP1 (11-30, afternoon)
**RS1 worked partly:** presents 17-25 ms apart 41.5 % (14.log) -> 17.9 % (15.log). What is left is the game itself under 30 in the
heavy area: game frames over 40 ms in 30-50 % of the heavy windows (23.5 fps over 5 s at one point).
**The heavy frame (15.log):** render thread 40.9 ms a frame: its jobs 27.4 ms (submits 8.5, the parts a CPU signal lets go 17.7),
idle 13.5; presents waited for the main thread's signal 18.8 ms each; the GPU 19-21 ms a frame with 8-13 ms idle, "GPU-bound wait
0.3 ms (recording slots only)". So the GPU is not the limit; the chain main thread -> signal -> replay of the gated parts -> GPU ->
the fence the main thread waits for is. A submit's replay: draw 19.6 ms (descriptors 8.1, commands 4.2, programs 3.3), memory sync
2.5, dispatch 2.0, "slot wait" 3.1 for ~2,250 draws and ~200 dispatches (~9 us a draw; Galaxydog: 2.26 us after its work).
- **"slot wait" 3 ms is pass timing**, not the GPU: PROF_SLOTWAIT covers gpu_time_collect + gprof_collect (per-span strings into a
  std::map at every recording slot's reuse) besides the real wait, which the status line puts at 0.2-0.5 ms. RX_VK_PASS_TIMING has
  been in the env since 1.log: it costs the render thread ~3 ms a heavy frame and serializes the GPU at every timestamp. Take it out.
- Longshot's "frame ahead" counters (15.log): 11.47 parts a frame recorded in the signal's job, 100 % took nothing that came with
  the signal; 133 of 470 signals had texture registrations or releases in the window. Replaying those parts before the signal is
  the structural fix for the heavy areas (17.7 ms off the chain) but needs a record-ahead with roll-back (registrations, uploads,
  uniform streams, queries): not attempted blind. FA2 (let the main thread go at the replay) brought the first-water flash back:
  the game reads GPU results after that fence; unsafe as it stands.
**PQ0** (default on, logs only): the present copy's fence is polled by FG's pacing thread; every 5 s "the made/game's frames' copies to
the screen done on the GPU after their submit: <2, 2-4, 4-8, 8-12, 12-17, over 17 ms". The copy is queued on the one graphics queue
behind the replay's submits, so evenly timed present calls can still reach the screen unevenly; PQ0 shows by how much. Also once:
"presents to the window by queue family: ... (PQ0)" (the console: family 0 graphics, family 1 compute x4).
**PQ1** (opt-in `RX_VK_FG_ASYNC_PRESENT=1`; `=2` when family 1 cannot present): FG's copies to the screen on the compute queue.
The set's GPU work is waited for on the CPU (timeline value, 30 ms at most), then scale pass (compute) + vkCmdCopyImage into the
swapchain image (RGBA8, the window's format 37) + present on the compute queue. FG images and the swapchain CONCURRENT across both
families. Falls back to the graphics path (reason logged once) for HDR, crop, bars, CRT, any overlay (menu, FPS counter, start-up),
frame log, pass timing, presenter thread, present ahead. A failed compute submit turns it off for the run. Log "copies to the screen
on the compute queue: N so far; waited X ms (PQ1)". This is "FG on the compute queue" for the part that pacing depends on (the
synthesis itself stays in the replay's command buffer: moving it would only matter if the GPU were the limit, and it is not).
**RP1** (opt-in `RX_VK_RT_PRIO=64`): the render thread's priority raised on the console (SetThreadPriority does nothing there).
With `HOS_RESERVE_CORE=1` the render thread also gets a core kept from the game's threads (existing; hos_thread.c's PS5 comment
"the replay runs on the threads that submit" is stale since the render thread).
**FT1** (opt-in `RX_VK_TEX_FIRST_SMALL_PATIENCE=30`): 15.log "500 [textures] made at 256 texels first, 7-10 made again": the restore
waited for 3 presents with nothing made small, which never happens while walking. Now an on-screen texture made small >= 30
presents ago comes back anyway (48 MB a pass as set, only above the reserve). This is the "low-res floor textures" complaint.
Note: a texture made small (skip > 0, one layer) is kept as RGBA8, not BC (vk_texture.cpp bc_candidate), so at 256 texels it saves
little against BC1/BC7 at its own size.
**DP1** (opt-in `RX_VK_DUMP_PAD=1`): L1 + R1 + R3 dumps the next frame (8 at most) to /data/hookshot/fdump; with
`RX_VK_DUMP_W=192 RX_VK_DUMP_COLOR_ONLY=1` the late passes (the shadow mask, the lighting) fit the 160 MB dump guard.
**Wall shadow:** DC1 ruled the clamp out. Per Rekarina (oot-notes 2026-11-23): buildings' shadows are the 12288 static map, read in
one of five full-screen mask passes (RGBA8 at scene size, MIN-blended; G hard shadows). Nothing in the logs explains near/far yet;
the video shows the roof's shadow on the facade present from afar and gone up close (no frame-to-frame flicker, so not FG). The
handover's old note "RX_VK_ASTC_COLOR_BC7=1 breaks shadows up close on some buildings" ties near shadows to texture encoding; the
aux (linear) ASTC maps are still BC1 in every run so far: `RX_VK_ASTC_BC1=0` tests that. The DP1 dumps far/near settle it.
Fidelity aside: on the console textures over 1024 lose top levels only past 64 MB as RGBA8; the BC scratch is 2048 (kBcDim).
Backups: before_dp1, before_pq0, before_pq1, before_rp1, before_ft1. Tarball `pq1_ft1b_1130.tgz` (the first, pq1_ft1_1130, lacks the queue-switch wait).

## 23. 16.log: the wall shadow fixed (RX_VK_ASTC_BC1=0), AB1, FS5, WS1/PQ1 fixes (11-30, ~14:40)
- **Wall/vine shadows: fixed by `RX_VK_ASTC_BC1=0`** (user, 16.log; no dump needed). RX_VK_ASTC_COLOR_BC7=1 (colour maps BC7, aux still BC1)
  had not fixed it, so the cause is the **aux (linear) maps as BC1**: BC1 puts a block's colours on one line through RGB, and a
  mask/occlusion map's independent channels bleed into each other. **AB1** (`RX_VK_ASTC_AUX_BC7=1`): aux maps BC7, colour maps BC1 as
  before: the shadow fix at half the memory cost of BC1=0, and Link's colour textures stay BC1 (colour BC7 went with the first-water
  flash before, declogs 7). The fountain flash came back in 16.log with BC1=0; AB1 is the candidate to keep both right.
- **Pacing:** presents 12-17 ms apart 86.6 % (15: 75.8, 13: 58.9), 17-25 9.8 %. Pass timing off: the render thread's jobs 18-24 ms a
  heavy frame (27.4 before). The game: 28-30 fps in most 120-present windows, dips to 21-27 in the heavy ones (the main thread ->
  replay -> GPU chain, AUDIT §22). Hitches: 70 slow submits in the run; the worst are area loads' uploads (60-120 ms) and memory
  sync "maps" 25-52 ms (new game pools imported, 2-10 ms each, in bursts).
- **PQ0:** game frames' copies done 12-17 ms after submit in quiet windows (the FIFO acquire's wait), 17+ in 40-55 % of the heavy
  windows' copies (queued behind the replay's work). **PQ1 did not engage**: "the window's format is not RGBA8" -> **PQ1b**: with
  RX_VK_FG_ASYNC_PRESENT the swapchain is made R8G8B8A8_UNORM where the surface lists it; the surface's formats logged once.
- **WS1 was never on:** longshot_env.txt takes only RX_/HOS_/LONGSHOT_/EDEN_/NVN_/SDL_ names ("RADV_PS5_WAIT_SLEEP_US left out"). Now
  `HOS_RADV_WAIT_SLEEP_US=100` (the old name still read from the real environment); log "(WS1, HOS_RADV_WAIT_SLEEP_US)". Any other
  RADV_* line in that file is dropped the same way.
- **Stairs, FS5** (`RX_VK_FG_GAMEMV_DILATE=1`; shader change: run `_tools/build_fg_shaders.sh` in WSL before building): offline on
  transition/019 the search-chosen (8x8 block) pixels are at depth edges (step noses over risers, roofs against sky) where the
  bilinear mix of the game's motion is half of each surface. fg_synth3 now takes the motion of the nearest surface (largest reversed
  depth) among the 3x3 render texels. Stairs region: search-chosen 3.72 % -> 2.79 %, misfits 1.32 -> 1.04 %; with
  `RX_VK_FG_GAMEMV_TRUST=0.16 RX_VK_FG_GAMEMV_BIAS=0.06` as well, search-chosen 1.25 %. Without the shader rebuild the C++ side
  is harmless (an extra binding and push word the old shader ignores).
- **Transitions/ocarina at 30:** in those windows the game's motion is missing (SY1: 312-574 of 600 frames with it, 600 in play),
  so the made frames come from the image search, which fails on fading brightness. Needs one fade dump to fix with evidence: FD5
  is automatic (`RX_VK_FG_DUMP=1 RX_VK_FG_DUMP_FADE=1 RX_VK_FG_DUMP_SKIP=1800`, no button), then copy /data/hookshot/fgdump.
Backups before_ab1, before_fs5. Tarball `ab1_fs5_1130.tgz`.

## 24. 17.log (AB1, FS5, FD5): the shadow back with AB1, PQ1c, FD5b (11-30, ~15:10)
- **Shadow back with RX_VK_ASTC_AUX_BC7=1** (aux BC7, colour BC1): so the colour (sRGB) ASTC textures as BC1 are part of it, likely the
  baked lightmaps (Rekarina: static geometry's near shadow is baked). RX_VK_ASTC_BC1=0 (all BC7) is the known fix. The earlier
  RX_VK_ASTC_COLOR_BC7=1 "did not fix it" was the unrebuilt 8.log, so not a valid test. Memory: lowest free 1565 MB (15, BC1),
  526 MB with 35 "memory short" texture caps (16, BC1=0), 744 MB with 12 (17, AB1). The BC1 encoder (host_shaders/bc_encoder.comp) is
  a covariance-axis two-endpoint fit: right for smooth colour, wrong for maps whose channels carry independent data.
- **Pacing 17.log: 92.1 % of presents 12-17 ms apart** (best so far), game frames over 40 ms 5.4 %; copies to the screen 7-15 ms after
  submit on average, still over 17 ms for up to a fifth in the heavy windows.
- **PQ1c:** the console's surface lists only B8G8R8A8_UNORM (44) and B8G8R8A8_SRGB (50). The compute queue's copy now runs the scaling
  pass (forced, framegen_scale_force) through a red/blue-swapped view of the picture (made per frame slot), so the RGBA8 image holds
  BGRA bytes and the raw vkCmdCopyImage into the window is right.
- **FD5b:** of 17.log's ten fade dumps, four were the fade's end (all black/white) and three fast camera turns. A fade now needs
  every quarter of the picture changing the same way by 6 %+ and a mean of 0.02-0.85; dumps 2 frames apart while armed.
Backup before_pq1c. Tarball `pq1c_fd5b_1130.tgz`.

## 25. 19.log (new build, COLOR_BC7=1, fade dumps): FS6 (the transitions at 30 found), PQ1 working (11-30, ~15:30)
- **Transitions at 30, found:** fade dumps 003/004/007 (manualdump, 19.log): the presented picture is the HUD-less scene darkened
  evenly (every pixel T * scene to 1/255 in linear light, T 0.13 -> 0.27 between the two frames), but fg_hud_layer's fit marked every
  pixel unknown (layer alpha 0), and fg_hud_composite's unknown branch writes the presented pixel: each made frame was an exact copy
  of the new frame (|made - cur| 0.00), so the fade and all the motion under it stepped at 30. **FS6** (fg_hud_composite.comp, both
  variants; WSL shader build): an unknown pixel whose presented colour is the scene's darkened (T * scene) or whitened
  (T * scene + 1 - T) evenly takes T from this frame's and the frame before's pictures, blended at t, over the made scene.
  No switch: it changes only pixels that were copies of the presented frame and fit a fade.
- **Shadow:** COLOR_BC7=1 did not fix it either. 19.log: 512+ colour textures BC7, 256 BC1 (the aux maps, and colour ones under the
  room line). With 17.log (aux BC7, colour BC1) also failing, both groups carry it: RX_VK_ASTC_BC1=0 is the fix (= AUX_BC7 + colour BC7
  ungated, now also `RX_VK_ASTC_COLOR_BC7=2`). Its cost: lowest free memory ~120 MB lower, ~10 more textures capped a run.
- **PQ1 works now:** copies done <2 ms after submit in PQ1 windows (12-17 before); 3600-10800 copies on the compute queue; the CPU
  wait for the set's GPU work 1.1-1.35 ms. 19.log's worse feel: the game itself 22-27 fps in many windows (warps and loads, dumps
  every 2 frames during fades), not comparable to 17/18; PQ0's bimodal windows show the fallbacks to the graphics queue.
Backup before_fs6. Tarball `fs6_1130.tgz`.

## 26. 20.log + video 2026-11-30_15-23-02: PQ1 regressed, FS6b (11-30, ~15:45)
- **PQ1 (RX_VK_FG_ASYNC_PRESENT) is a regression: off.** 19/20.log (the only runs where it engaged): presents 12-17 ms apart 75-77 %
  (92 % in 17/18), and the game itself slower: 18-27 fps windows in Hyrule Field, the main thread 15-21 % busy, presents waiting
  18-28 ms for its signal, the render thread idle 20-24 ms a frame: the chain waits on the present side (the pacing thread holding
  each set through its CPU wait for the set's GPU work and its compute-queue present, so the replay's next set waits). The video's
  "screen shifts" are whole frames ~10 frames old shown for one frame (frame 286: the camera of frames ~266-280), a present of a stale
  swapchain image on that path. Not reproduced without it (17/18). Leave it off; the code stays opt-in.
- **Transitions (FS6 worked on the rate, "fps feels normal"), but the made frames showed the sky in blotches** (video frames
  3020-3047, the tunnel's fade): FS6 decided per pixel, pixels fitting the fade (the made scene darkened) next to ones that did not
  (the new frame as presented). **FS6b:** T and T-before over the pixel and 16 points on a 40 px ring (those that fit); inside a fade
  a pixel that does not fit is the presented pixel brought to the made frame's brightness; looser fit (0.03 + 0.06 T). Shader only.
- RX_VK_FG_GAMEMV_TRUST/BIAS back to their defaults (0.08/0.02) in the env: the looser trust takes the game's motion where it is wrong
  (camera cuts); FS5's dilation alone stays (3.7 -> 2.8 % on the stairs).
Backup before_fs6b. Tarball `fs6b_1130.tgz`.

## §27 FS7 — transition specks (2026-11-30)
User screenshots after 22.log: light specks along every edge against the sky during the Kakariko-stairs fade. These are made-scene
pixels carried across edges by the synth, which the fade branches (FS2/FS6b) then darkened by T and laid out. FS7 (fg_hud_composite.comp,
fade_clamp): inside a fade only, the made-scene pixel is clamped to the 3x3 min/max of scene_cur and scene_prev in linear light.
Non-fade pixels untouched. Backup: _port1125b/before_fs7. Not compiled here (no glslang): rebuild headers with _tools/build_fg_shaders.sh.

## §28 23.log (SNAP=1, WAIT_SLEEP=100, FIRST_SMALL_MB=48, CAP=512, ZONE_LOAD=1 default)
Evenly spaced 94.4% (22: 86.0%), late 2.8% (22: 0.7%), game >40 ms 3.0% (22: 3.7%), game avg 29.7 both.
Memory: min free 548 MB (22: 620). At the Market teleport (ZP4 line 5469: 498 MB free) the memory-short mode made ~800 ASTC
textures at 32 texels (1600 in all, 198 restored) — leading suspect for the blown-out gate. FIRST_SMALL 500 (22: 2000).
Next: drop RX_VK_TEX_FIRST_SMALL_MB=48 (keep CAP=512). Lead for the wall shadow: 16.log, the one run it looked fixed, had
5000 short32 textures; ties it to which texture version is loaded, not the shadow map (SM1 ruled out in §14).

## §29 FS7b + SS2 (2026-11-30, after 24.log and the two videos)
Videos (stairs fade, Song of Time): every other frame (the made ones) had white outlines/dots at edges, ~250 where both real
frames had 130-150; worst in bright scenes. The song's light and the fade are a known, non-black layer, so FS2/FS6 never ran:
HC1's presented + T*(made-scene) added synth carry-over at T~1. **FS7b** (fg_hud_composite.comp): that path clamps made to the
3x3 range of scene_cur/scene_prev too. Backup before_fs7b. Needs build_fg_shaders.sh.
Shadow: 24.log ruled out UPLOAD_BUDGET_MS=0 and FIRST_SMALL_MB=0. Both static shadow maps (0x54682a000 12288→9216, 0x55882b000
4096, D16) are drawn once at area load ("drawn at 3941", sampled 2400 frames later). Draws on targets first drawn an earlier
frame may be left out while their shader/pipeline is not ready (targets_persistent): a caster missing until the next load,
varying by which pipelines were ready ("sometimes fine"). **SS2** (vk_draw.cpp static_map_target): draws into a D16 square
>=4096 single-level map with no colour target always wait. RX_VK_STATIC_MAP_WAIT=0 reverts. Log line "(SS2...)" once.
Not compile-checked: the VM's g++ 11 lacks <format>; snippet uses only Texture fields/logf already used in the file.
Backup before_ss2.

## §30 26.log + videos 16-42-43 / 16-44-07: GH2, MN2
- Shadow: 25/26.log have no "(SS2" line: RX_VK_STATIC_MAP_WAIT=0 turned SS2 OFF, so the good wall there was the usual chance.
  Remove the =0 line to actually test SS2.
- Transitions: FS7b in the build (headers 14:35) and specks remain (stairs fade frame 42: sky dots, smeared floor), so they are
  likely the synth's (fade pixels the pair disagrees on), not the composite's. Needs one fade dump (RX_VK_FG_DUMP_FADE=1).
- GH2 (fg_synth3.comp): pixels whose scene motion is >0.75-1.5 px count as moved whatever their colour change (no plain-blend
  double image on low-contrast pans: the pillar/basket, the flags); partial agreement mixes the two samples only from 0.4-0.8.
- MN2 (vk_framegen.cpp synth_pass_frames): with hos_oot_menu_open(), the search's motion only (synth2), not stale GM1.
  RX_VK_FG_MENU_SEARCH=0 reverts. Backups before_gh2.

## §31 28.log dumps (fgdump 000-014): CUT1 / MN3
- 013: camera cut (cam -946 px of 1920): made = both views torn together (the transitions'/song scenes' fragments).
- 007-012: menu slides; made frames sit near the frame before (|M-A| 2-3.6 vs |M-B| 4-7): the menu's "sluggish" feel; the
  search does not lock onto the ~85 px panel slide. Not fixed.
- CUT1 (vk_framegen.cpp synth_pass_frames): |cam| > 35 % of the width/height -> t = 0 (the frame before). MN3: same for 300 ms
  after hos_oot_menu_open() changes (menu open/close outlines, user's screenshot). RX_VK_FG_CUT=0 off. Backup before_cut1.
- User: GH2 build "looks like real 60", stairs fixed. RX_VK_TRANSLATE_WAIT_MS=12 helped turning hitches. Wall shadow still
  pops with SS2 active: SS2 ruled out (kept, harmless).

## §32 29/30.log + 4 videos: CG2 confidence gate, PI1
- 30.log: CUT1/MN3 fired (2 cuts, menu open/close) yet fragments remain. Videos: options list scrolling -> made frames torn in
  strips (rows alike: the search locks onto the wrong row); ocarina prompts/audio-input buttons popping in -> torn outlines.
- Offline (an.py synth2/3 on the dumps), share of moved pixels unexplained (agree<0.5): play with scene motion 2.4-8.6 %
  (hookshot, latest-record, transition), cut 13.4 %, menu dumps (synth2) 30-60 %, but old synth2 play (Kakariko) 16-48 %.
- CG2: fg_synth2/3 write alpha 1/0.5/0 (still/explained/unexplained); new fg_gate.comp counts (1/16 samples, one atomic per
  group) and replaces the made frame with the frame before when unexplained >= 15 % (scene synth; RX_VK_FG_GATE_PCT) or 25 %
  (image search with a menu up; RX_VK_FG_GATE_MENU_PCT), 45 % otherwise, and >= 3 % of the picture moved. RX_VK_FG_GATE=0 off.
  build_fg_shaders.sh now also builds fg_synth2 and fg_gate (fg_gate_comp_spv.h is new: run it before the title build).
- PI1 (fg_synth3): scene motion nil and the search pair disagreeing (>0.10): take the nil motion (nearer frame as it is).
  Offline: 0.00 % of moved pixels change in the moving-camera dumps.
- Backups before_cg2. Turn hitches 29/30.log: slow submits now mostly descriptors/texture lookups/uploads (programs down).

## §33 31.log + videos 18-51-54 / 18-54-42: CG3 fade gate
- Stairs fade (day): every made frame has a bright, speckled blob of undimmed sky beside the cliff (made 108,110,...; real
  frames clean). The fade-composite branches still leak undimmed made-scene pixels at disocclusions. Not chased further.
- CG3 (fg_gate.comp mode 3 + vk_framegen.cpp): the presented frames' luma (encoded^2) summed per quarter on the GPU; when every
  quarter changes the same way by >= RX_VK_FG_GATE_FADE % (5) the made frame is the frame before. Offline on the videos: the
  stairs fade gated 9 of its game frames, the Kakariko pan 0 of 444, the night ocarina 0 of 39. stat image 16x1; push 24 B.
- Night ocarina: made frames show a strip of the bottom bar's text under the new "Practice audio input" button: suspect HB1
  (HUD piece tracking) matching the new button to the text bar. Test: RX_VK_FG_HUDTRACK=0.
- Menu at 30 while moving is CG2 working as intended (scrolling/sliding UI cannot be interpolated from pictures alone).
- Backup before_cg3. Shader script already builds fg_gate.

## §34 MU1 menu at 60, AC1 actors (opt-in)
- MU1 (host/nn_vi.c fps_refresh): HOS_MENU_60=1: with the 30 cap (HOS_PERF_30) and hos_oot_menu_open(), the cap goes to 60
  (as the movie pacing does), back to 30 a quarter second after the menu's last update. Logs "(MU1)".
- AC1 (fg_synth3.comp + vk_framegen.cpp, push 36->40): RX_VK_FG_ACTOR=1: where the scene's motion (which carries the skinned
  draws' own: 31.log "the temporal chain's motion (the skinned draws' own in it)") differs from its 12-px neighbours' by >1 px,
  it is taken when its pair's misfit <= 0.30. Not validated offline (no dump of a character with chain motion).
- Backups before_mu1. Needs build_fg_shaders.sh (synth3).

## §35 CG4 (gate after composite, presented frame), FD6 pad dumps
- Video 19-13-16 (32.log build, CG3 in): every made frame of the fade BRIGHTER than both neighbours (35 vs 25/19), sky blown.
  CG3 fired, but replaced the made frame with fa = the HUD-less scene before (undimmed), and the HUD composite then failed to
  dim it. Video 19-13-24 (earlier in a fade) was clean once CG3 fired (made ~= frame before).
- CG4: the gate's decision (mode 1) runs after the composite (gate_apply at synth_pass's end) and replaces with fg.frames[prev]
  (the presented frame before). CUT1/MN3 now force the same replacement (gate_force). No shader change (fg_gate.comp as CG3).
- FD6: RX_VK_FG_DUMP_PAD=1 (with RX_VK_FG_DUMP=1): L1+R1+R3 dumps the next 8 made frames. For the ocarina buttons (night,
  HUDTRACK=0 did not help: not HB1).
- Backup before_cg4.

## §36 33.log dumps (10 + sesh2 6): FS6c, MU2, CG5
- Offline per dump (unexplained %, quarter luma changes, made==prev): the gate repeated frames in PLAY: Link fighting (r1, r4:
  quarters +6/+10/+55/+11 -> CG3 false fade; moved 4-6 %, unexplained 57-60 % -> CG2), Stalchildren (r3: no scene motion,
  synth2, 61 %). Transitions r5 gated (CG2), water r7 gated (uniform -24..-27 %: CG3). Menu s3 generated between 60 fps frames.
- FS6c (fg_hud_composite.comp): FS6's unknown-layer fade branches off (-DFG_FS6_FADES restores): the night ocarina's cream
  buttons fit its whitening over dark grass (sesh2 0/1: buttons are HUD, not in scene_cur).
- MU2 (vk_framegen.cpp PT1): cap 60 (hos_vi_fps_now) with the menu up -> pass-through at once.
- CG5: fade needs max quarter change <= 3x the min (fg_gate.comp); outside menus >= 15 % of the picture moved before CG2 gates
  (RX_VK_FG_GATE_LEAST 0.15; menus RX_VK_FG_GATE_MENU_LEAST 0.03). Offline: r1/r3/r4 no longer gated; r5, s2, the 28.log menu
  dumps, the 31/32 fade videos still gated.
- sesh2 (after the user set FOV 23): scene motion mostly absent (log: 38-180 of 600) -> synth2 in play, Link ghosting there.
- Backups before_mu2 (FS6c, MU2), before_cg5.

## §37 FV1 measuring mode (RX_VK_FG_VALIDATE=1, with HOS_FPS_MAX=60)
- vk_framegen.cpp (FvState fv, fv_wanted/fv_ready/fv_score/fv_flush/fv_write; framegen_record branches) + new
  shaders/fv_compare.comp (build_fg_shaders.sh builds it: fv_compare_comp_spv.h is new).
- Every other game frame is the truth (shown as is); the next makes it from the pair two game frames apart with the whole
  normal pipeline (search, GM1 with the motion scaled by fv_mv_scale, composite, gate) into fv.made, scored against the truth
  and against a repeat of the frame before: per-frame line in fgdump_dir()/fv.csv; a log line every RX_VK_FV_WINDOW (300)
  scored frames; the window's worst (made/truth/prev) as fvNNN.bin/.txt (an.py-loadable), RX_VK_FV_DUMPS (20) at most.
- Nothing made is shown. Memory: 5 full-size RGBA8 images + 3-frame host buffer (opt-in; not made in the memory emergency).
- Backup before_fv1. Not compiled here.

## §38 First measuring session (35.log, img_dump/fgdump: fv.csv 10,500 scored frames, fv000-019)
- Game at 36-50 fps (pairs 40-53 ms apart). Moving frames (7,864): made 8.57 off vs repeat 17.97; over-24 pixels 8.6 % vs 23.0 %
  (median ratio 0.32). 101 frames worse than a repeat. 1,264 gated.
- Worst frames by kind: effects (sword beams, sparks: shapes change wholly), fades/cuts/menus closing (expected repeats), fast
  close combat with lock-on: fv019 a large translucent rectangle and the scene torn (suspect HB1 moving the lock-on arrows'
  cells: test RX_VK_FG_HUDTRACK=0), fv003 a made frame "zoomed" against both neighbours (the frame after was not kept: unknown).
- FV2: t fixed at 0.5 and the scene's motion x2 (present times bunch: FV1's t ran 0.3-0.8); the frame after (cur) kept too
  (fv_compare.comp bindings 7-8; pass() takes 12 bindings). RX_VK_FV_TIMED=1: FV1's timing. Backup before_fv2.

## §39 FV3 every bad frame, CG6; more1 (first build's measuring run, 6,600 frames)
- more1: moving frames over-24 7.6 % vs a repeat's 24.6 %. Worst kinds: the title Load list scrolling torn (not gated: CG6),
  camera cuts uncaught, fades (expected), the Song of Time with its light: the made frame shows the scene behind the light
  (FS6 era; FS6c should end it), the night songbook and a guard's spear close up: torn (fv019-like), and every walking pan
  soft all over (bilinear fetches + blending: a universal lead, a sharper fetch).
- FV3 (vk_framegen.cpp fv_bad/fv_writer_main; fv_compare.comp mode 5): every scored frame's four frames at 1/3 side into a
  16-slot host ring; the bad ones (not gated, >=3 % over 24 off and >= half a repeat's or >=12 %) written as fvbNNNN.bin/.txt
  (mosaic: before | made over truth | after). RX_VK_FV_BAD_PCT/HI/MAX/SCALE. ~1,800 per 10 min at 3.7 MB.
- CG6: no scene motion (f.game false) gates with the menus' thresholds (title lists).
- Backup before_fv3.

## §40 fvA (36.log, HB1 on) / fvb + fvb2 (37.log, HUDTRACK=0): all 625 bad frames classified and viewed
- Classes (A/B1/B2): local 129/38/96, regional 31/11/30, global 2/1/5, diffuse-small 33/22/76, repeat-like (gated or menus)
  18/61/21, worse-than-repeat 3/21/13, cuts 1/4/1, fades 0/8/0. Windows: A moving over-24 1.3-1.9 % vs repeat 4-6 %;
  B 0.5-1.0 % vs 1.3-10 %. 441 of A's bad frames were let go (writer behind).
- Dominant failure (most "local"): moving characters shredded, Link running, Market NPC faces/arms close up (B2 87/91/
  174-176/144), Stalchildren: the made pixel's motion picked per pixel between the scene's and the search's, fragments of
  each, plus background through the body. Second: effects (Deku seed sparks, sword beam, rupee spin, magic smoke) - their
  shapes change: expected. Third: soft pans (diffuse-small). HUD prompts ("Talk") smear while sliding in (B2, HUDTRACK=0).
  Options list torn (B1 43/129: CG6 covers). Menus otherwise gated cleanly; title Load list fine.
- Actor motion is present (~65 skinned draws a frame in 36/37), so shredding is the synth's per-pixel choice + disocclusion.
- LAB1 (vk_framegen.cpp): with RX_VK_FG_VALIDATE=1 + RX_VK_FG_DUMP=1 the full fgdump of the measured pair (all inputs) + made
  + truth: offline replay of the synth against the truth. SH1 (fg_synth3.comp, push 44): RX_VK_FG_SHARP=1 Catmull-Rom
  fetches, opt-in. Backup before_lab1.
- Wind Waker recomp's interpolation re-encodes the frame's draws with blended matrices: a second full scene render per made
  frame, unaffordable here (base PS5 already GPU-bound at 30 on this game); the same idea scoped to the post-upscale UI draws
  stays the candidate for menus/prompts.

## §41 lab1/lab2 (38.log): the freeze, FVG1, LAB1b
- 38.log: 45 s at 1.2 fps then 0.1 fps in Kakariko: the Presentation thread's submits took 358 ms a present; free memory 482-
  645 MB ("memory short"), the memory guard writing out (cold store 128 MiB, zero reclaim 1.3 s). The measuring mode's and the
  lab dumps' host buffers (~80 MB dump, 59 MB bad-frame ring, 33 MB worst, 6 full images) pushed the game under its reserve:
  my break of the rule "no memory raise without a guard first".
- FVG1: fv_room(more) = direct room >= reserve + band + more. Lab dumps: none (and their buffer freed) under +256 MB; FV setup
  under +384 MB (retried each frame); bad-frame writes under +128 MB; bad-frame ring 16 -> 8 slots. ps5_* declared outside
  the anonymous namespace.
- lab1/lab2: 24 dumps, all with truth, but 17 of them the title/menus (made == truth). LAB1b: lab dumps in gameplay only
  (scene motion). Lab dumps 10/11 (lab1) and 9-11 (lab2) usable: made 2.6-17.6 % over 24 vs repeat 17-41 %.
- Backup before_fvg1.

## §42 Lab results (5 gameplay lab dumps: lab1 10/11, lab2 9/10/11)
- _port1125b/lab/lab.py: numpy replica of fg_synth3 (GH2/FS3/FS4/PI1) reproduces the console's made frame exactly on no-HUD
  pixels (0.00-0.01 % differ; the HUD mask must use the layer's alpha: alpha 0 = unknown = presented pixel).
- Over-24 % on moved no-HUD pixels: console 2.98 / 18.59 / 0.66 / 1.11 / 2.04 vs a repeat 20.0 / 42.2 / 3.0 / 4.2 / 6.0.
- lab1 11 (18.6 %): a fast camera turn, error on every edge, no global shift; the scene's motion x2 is the best scale (k sweep
  1/1.5/2/2.5: 27/25/18.7/26.7): the turn's arc vs linear screen motion. FV pairs are two game frames apart, which makes
  turn errors ~4x play's (curvature ~ angle^2).
- Forward splat FW1 (nearest-pixel, depth test, holes from backward synth): worse on all 5 (3.34/19.21/0.91/1.60/2.76).
- trust/bias 0.16/0.06: 3.07/15.54/0.65/1.10/1.97 (better on 4 of 5); always-scene-motion 4.29/18.17/0.91/1.24/2.10.
  Not shipped: 5 frames, and the user saw wrong motion with 0.16/0.06 earlier (before GH2). Needs more lab dumps (FVG1 build).

## §43 lab3-7 (41.log): 26 more lab dumps (33 in all with truth, 22 gameplay with motion)
- Over-24 % on moved no-HUD pixels, replica (= console) vs trust/bias 0.12/0.04 vs 0.16/0.06:
  15 camera-moving dumps: mean 5.36 / 4.96 (-7 %) / 4.87 (-9 %); 0.12 better on 13 of 15.
  7 still-camera dumps (characters moving, <10 % moved): sum 73.3 / 73.9 / 74.9: 0.16 hurts there (matches the user's earlier
  "wrong motion" with 0.16/0.06); 0.12/0.04 nearly neutral.
- Candidate (env, opt-in for the next play run): RX_VK_FG_GAMEMV_TRUST=0.12 RX_VK_FG_GAMEMV_BIAS=0.04.
- 41.log: memory emergencies (253-368 MiB free) in the late-game save's areas, some before the measuring mode was on; with
  the 60 cap and the measuring buffers on top, the runs degrade after 1-2 min. Results in _port1125b/lab/res.txt + sweep2.out.

## §44 43.log + videos 02-05-21 / 02-12-14
- Fade to black while panning: quarters -14..-61 %/frame, ratio 4.4-6.4 -> CG3 missed it, torn blobs. CG3b (fg_gate.comp):
  darkening allows ratio 8, brightening keeps 3. Backup before_cg3b. Needs build_fg_shaders.sh.
- Mush after warps: 5,000 ASTC textures made at 32 texels (memory-short mode), min free 488 MB, late-game areas.
- Menu scroll garble: MU1 fired (pause menus at 60) but the options screen is likely not one of oot_menu.c's four tracked
  screens: needs HOS_MENU_TRACE=1 to get its vtable.
- Link over sand: character disocclusion, the residual class (lab: no tuning fixes it).

## §45 MT1 (host/oot_menu.c): HOS_MENU_SCREENS=1 logs every menu screen kind (vtable offset) the game updates, new ones and a
5 s summary, on every build (HOS_MENU_TRACE is the PC build's only). For the Options list and the L1 quick item menu. Backup
before_mt1. Not compiled here.

## §46 MU3 (host/oot_menu.c): 45.log MT1: gameplay screens +0x84c0ffb0, 07ec8, 0b710, 08300, 0afe0, 042e8; L1 quick menu
+0x84c0d430/d098; pause menu 08aa0/0baa8 (known) + 03bb8/0f108; Options list 0e638 (MU1 'gone' while it was up). Those five
added to menu_seen_ns only (not the sprint). HOS_MENU_MORE=0 reverts.

## §47 46.log, upstream PRs
- 46.log: menus good; memory better with SHADOW_MAP_SIZE=50 (32-texel textures 400 vs 5000 in 43.log, min free 660 MB);
  pacing 91.3 % even, 1.8 % gaps >25 ms (27.log: 94.5 / 0.8) in heavier late-game areas.
- MU4 (vk_framegen.cpp PT1): cap 30 -> pass-through off at once (leaving the L1 menu showed raw 30 for a moment).
- OCB1 (host/oot_ocb_hold.c): port of upstream #2900, opt-in HOS_OCB_PRELOAD=0: the preload manager's automatic choice is none
  (bit 31): the lifted update's none path (L_832b9e0c) lets go of the asked unit (f_832ba400). Backup before_ocb1.
- Upstream review: #2921 HOS_CODE_HUGE: Linux-only, WIP, no gain, +255 MB anon: skip. #2789 eviction write-back async:
  measured neutral, up to 512 MB staging: skip. #2860 async ASTC chunk submits: halves warp stalls on AMD; medium port (+507),
  risk: many unfenced submits on RADV PS5. #2705 depth/stencil optimal layouts + fast Z-clear: -8.5..-12.8 % pass GPU time
  on AMD (HTILE), big port (+1294, vk_draw/vk_texture/vk_xfer), risk medium. Needs upstream source (nightly 957).

## §48 (2026-12-01) DS1: upstream #2705 hand port (depth/stencil optimal layouts, fast Z-clear), PH1: upstream #2843 (pool hold)
- DS1, RX_VK_DS_LAYOUTS=1 (default OFF until a console run). Port of 20bedc6d (LongshotN957). Texture::layout tracking
  (vk_texture.h), emit_layout_barrier / UploadLayoutGuard / texture_transition_layout (vk_texture.cpp); new depth images
  UNDEFINED -> TRANSFER_DST -> clear -> DEPTH_STENCIL_ATTACHMENT_OPTIMAL; passes open depth ATTACHMENT / READ_ONLY (STORE_OP_NONE)
  / GENERAL (rule 5 self-feedback, descriptors_disturbed); sampled depth READ_ONLY in build_descriptors, dispatch, vk_temporal
  (draw_engine prep, actor_motion), vk_fsr3_inputs; copies/clears TRANSFER_*_OPTIMAL in vk_xfer, vk_dump, twin-target copy.
  RX_VK_DS_FASTCLEAR=0: full depth clears stay vkCmdClearAttachments (LOAD_OP_CLEAR off) with the layouts on.
  Our deviations from upstream: everything behind the switch (off = identical to before: layouts GENERAL, no transitions,
  hazard rule unchanged); forced off with RX_VK_PARALLEL>1; tracked depth images are not compacted and not reused from the
  freed list (upstream transitions them); upload copies never discard. No reshade in our tree. Stamped files untouched.
  Compile check rc 0: vk_draw, vk_texture, vk_xfer, vk_dump, vk_temporal, vk_fsr3_inputs. Backup before_ds1.
  RADV note: recent Mesa keeps TC-compatible HTILE in GENERAL for depth already, so the PS5 gain may be smaller than the
  Windows AMD numbers; the fast clears and the read-only passes are the parts most likely to matter.
- PH1, RX_VK_TARGET_POOL_HOLD=1 (128 presents; default OFF here, upstream default on): port of 0cbccaa3. target_pool.h Demand;
  pool_take counts demand; pool_trim skips idle images held for a recurring shape, only with no pool pressure and
  hos_ps5_direct_room >= reserve + band + 256 MB (guard). Our pool has no take-by-size, so only the idle-out part applies.
  Backup before_ph1.
- #2897 (Windows fullscreen caption style, AMD Windows clock halving): host/display.c Windows only: not applicable.

## §49 (2026-12-01) 47.log: transitions, L1 exit, Link — FL1, FC1, SF1, MN4, PC1 (details: FG-RESEARCH-2026-12-01.md)
- FL1 (fg_fade_fit.comp new, fg_hud_composite.comp): one model per pair, presented = T*scene + W (linear, LS twice); inside a
  fade every pixel the model explains = mix(Tp,Tc,t)*made + mix(Wp,Wc,t). Fixes the patchwork (no-HUD/known/unknown pixels)
  and the "new frame as presented" 30 in layer fades. Synthetic layer fades on lab1/10: 16-54 % -> 0.75-2.3 %.
- FC1 (fg_fade_fit.comp, fg_synth3.comp): new scene vs last along the scene's motion, new = g*last + o; both frames brought
  to the made frame's brightness before compare/blend. Synthetic scene fades: f 0.5 10.2 % -> 2.3 %; unfaded pairs inactive.
- CG3 default 0 while RX_VK_FG_FADEFIT is on (RX_VK_FG_GATE_FADE=5 restores).
- SF1 (fg_scatter.comp new, fg_synth3.comp): forward scatter of the scene's motion to t (nearest wins) + the frame before's
  depth as the new frame shows it; made pixel takes the front surface's motion, hidden-in-A pixels take B alone. Lab: 15 dumps,
  tuning 22.2 -> 20.3, held-out 70.0 -> 65.9 (sum of % > 24/255); with the scatter's source motion dilated (nearest of 3x3 render
  texels, FSR 3.1's dilation, now in fg_scatter.comp) all 15 dumps 92.2 -> 83.3, 14/15 better. 6 MB, made only under
  fv_room(64 MB); RG16F storage missing -> off. RX_VK_FG_SCATTER=0 off. Image: SF1_pillar_edge_before_after_truth.png.
- MN4: MN3's 300 ms "frame before" only on menu open (RX_VK_FG_MENU_CLOSE_MS, default 0; 300 = old).
- PC1: pacer spacing reset to the new cap's period when the vi cap drops (60 -> 30 on menu exit).
- Shaders: build_fg_shaders.sh now also builds fg_fade_fit and fg_scatter (headers fg_fade_fit_comp_spv.h, fg_scatter_comp_spv.h
  must be generated before the game build: the C++ includes them). Compile check vk_framegen.cpp rc 0 (with placeholder headers,
  moved to _port1125b/chk_placeholder afterwards). No GLSL compiler on the VM: shaders unverified until the WSL script runs.
- Backup before_fl1 (vk_framegen.cpp, fg_synth3/hud_composite/gate.comp, build_fg_shaders.sh).
- 47.log vs 46.log after DS1/OCB1/PH1: GPU 14.1 -> 11.3 ms/frame, game frames > 40 ms 4.3 -> 2.5 %; pool hold inactive (pool
  given back under VRAM pressure).

## §50 (2026-12-01) LF1: HeyListen triage #1, Longshot's lift speed-ups (OOT_LIFT_FAST); BC1: triage #2 (HOS_BG_CAP)
- LF1, lift time, OFF unless OOT_LIFT_FAST=1 (nx2/lift_fast.py sets each pass's switch to its off value unless set):
  - #1576 nx2/guest_locals.py (A64_LOCAL_REGS 6, A64_LOCAL_FLAGS) + nx2/ran_funcs.txt (77,725 functions) + nx2/fastvec.py
    (A64_NO_VBYTES/VMOVES/VFPX_ELEM); #1782 nx2/vecfp.py (A64_VECFP); #1880 fastfp.py from Longshot 66dc0a51
    (A64_FASTFP_STORES/VMOVES); #1905 nx2/fpxkeep.py (A64_FPXKEEP); #1871 + 9e10f6f7 nx2/cmpflags.py (A64_SUB_V); the #2009
    guest_locals fix. Files at Longshot 9e10f6f7 (their last pre-Rust state).
  - Ours: guest_locals keeps every spliced function in the context (our oot_wide has no VectorOnly; also with A64_LOCAL_VREGS);
    check_patched also stops the lift for a function with locals that calls one of the 56 host names only oot_patches inserts
    (most of our patches carry no mark). fastfp's copy asks the relink kit's local_regs_here (A64_LOCAL_REGS_HOT) as the kit's
    method does; KIT_TREE moved to our kit's 9e8b8a65 (test_fastfp_override: the copy is the kit's method + 31 tagged lines).
    oot_patches.py: touches() + mentioned_addresses() (125 addresses). lift.py: Longshot's install order; keep_* after
    L.discover; check_patched after edit_c. fastvec installed only when one of its parts is on.
  - build.sh: lift key holds the new nx2 files and every OOT_LIFT_FAST/A64_* variable (a switch change relifts); with
    OOT_LIFT_FAST on, nx2/lift_guard.py compares game-lift.log's "oot_patches:" lines with nx2/lift_guard.txt (made from the
    2026-11-27 lift: 37 patches) and stops the build if one is missing or a WARNING appears.
  - Checked on the VM: with OOT_LIFT_FAST=0 the translator's text for 465,687 game words and a64_fpx.h are identical to the
    pre-LF1 lift (only fastfp's region text: "} }" indented, two helpers always_inline). Patched functions in the current
    gen: 63; 61 held by an address in oot_patches.py, the other 2 found by touches() on the reverted text, or spliced.
    Longshot's game-free tests on our kit: vbytes, vfpx_elem, cmpflags (68.9M checks), fpxkeep (6.6M+), fastfp_regions,
    fastfp_override, function_ends, packed_flags_locals pass; entry_below_locals/locals_ran_only pass but for a source-text check
    of Longshot's discover.discover. test_vecfp: exact with A64_NATIVE_FP=0; with our relink native hot helpers its hot copy
    differs from Arm's exact reference (that is the relink's own native FP, before vecfp too): _port1125b/lf1/vf_hot.py shows
    vecfp changes neither values nor FPSR in lifted or hot copies with MXCSR as hos_fpcr_sync sets it (28 forms x 40,000).
    194,179 instruction texts from the 680 hot + 3,000 random functions, with a64_fpx.h + a64_hot_fp.inc + 6,867 fast-float
    regions (613 with vecfp twins): PS5 clang -O1/-O2 compile, no unresolved symbol outside the runtime.
  - Not checked: a full lift (VM: 3 GB RAM), the game. Costs (Longshot): the next build relifts; compile 12-26 % longer.
    PS5_PGO profiles go stale for changed functions.
- #2 HOS_EVENT_FAST, HOS_VC_YIELD_FAST, HOS_MW_BUCKETS: already ours (Longshot #1553 + fdee2857 review fix, unconditional);
  HeyListen only added switches to turn them off. Not ported.
- BC1 host/hos_thread.c HOS_BG_CAP (relink pixl27, from HeyListen 0.4.4), OFF unless set: =<n> (2..5 with 6 virtual cores)
  background threads (guest priority > 18) take a free virtual core only while fewer than n are held, wait at most
  HOS_BG_WAIT_US (8000), then are left alone HOS_BG_RUN_US (2000); a frame thread taking a core past n kicks the worst
  background holder (vc_kick 3). auto: Windows only (PS5: no count, no limit). Compile check rc 0.
- #3 READBACK_STRICT: not needed; LF1 changes only how guest code is translated (bit-identical by the tests above) and BC1
  is off unless set.
- Backups: _port1125b/before_lift3 (lift.py, fastfp.py, oot_patches.py, build.sh, hos_thread.c, this file, the baseline
  game-lift.log).

## §51 (2026-12-01) 48.log/49.log + 2 videos: LF1 measured, SF2, FC1 switch, MQ1
- LF1 PGO (_port1125b/lf1/pgo_check.py, clang's per-function PGO hash from -fprofile-instr-generate IR vs vk.profdata): of the
  680 hot functions 47 still match, 633 changed (counters e.g. 1047 -> 518: fastvec's lane loops gone); by profile weight 2.0 %
  match, the 30 hottest none. So the OOT_LIFT_FAST build ran its hot code without PGO.
- 48 vs 47 (30 cap): GPU 18.6 -> 19.2 ms median, replay submit 15.1 -> 15.7, CPU 291 -> 280 % at 30, MainThread busy 18 % both;
  game presents > 40 ms 2.5 -> 4.45 % (48 holds more transitions and menus). 49 (unlocked): 38.8 fps median, 373 % CPU, near 35-39.log's
  37.7-40.9. No gain visible: the replay thread, not the game's code, sets the frame; and PGO is lost. User's rule: LF1 left off.
- Video 1 (Hyrule Castle Town title): the letters' break-up is the game's own reveal (a dissolve). Text mask in each made frame
  equals the next real frame's (0.03 % of pixels differ), the real frames have the same holes: frame generation holds the HUD at
  the game's 30, as all HUD. Not changed.
- Video 2 (Kakariko stairs, fade out): torn ground blocks dragged with Link's shadow, legs ghosted. SF2: SF1 (fg_scatter) off by
  default, RX_VK_FG_SCATTER=1 opt-in: its dilated motion (3x3 render texels = 4-6 output px) carries Link's motion onto the
  ground beside him and its occlusion test forces the scene's motion where the pair disagrees. RX_VK_FG_FADECOMP=0 (new): FC1
  alone off, FL1 kept, for an A/B of the fades' wobble.
- MQ1 host/oot_menu.c: the L1 quick menus (+0x84c0d430, +0x84c0d098: MU3 put them under HOS_MENU_60) draw the world: at the 60
  cap their frames pass through at 40-50 with no FG, and the flag's 250 ms tail made the first quarter second of play the same
  (48.log: 26 menu-gone switches). Their tail is HOS_MENU_QUICK_MS (default 100, 20-1000; 250 as before); pause pages keep 250.
- Compile check vk_framegen.cpp, oot_menu.c rc 0. Backups _port1125b/before_sf2. No shader changed.
- (14:30) Correction, video 1: the user's screenshot is frame 136 (white-text share 0.224 -> 0.203 -> 0.224 over 135-137):
  rectangular pieces of the finished title cut out, a "T" and the E's corner drawn a word away. HB1 (fg_hud_track) judged the
  title piece moving. HB2: a piece's misfit (staying and at each move) counts its solid HUD pixels only (24/255 over the
  scene), not its see-through plate/glow over the moving scene. fg_hud_track.comp only; backup _port1125b/before_hb2. Not
  compiled (no glslang on the VM): build_fg_shaders.sh, then the title.
- Video 2 made frames (137, 145: 2.0/1.5 % of pixels outside both neighbours' range vs 0.6 % in real frames): the misfits sit on
  the steps' noses and Link's outline: depth edges, where SF1's dilated field gives a riser its nose's motion. SF2 (off) covers
  it. Link's shadow is boxy in the real frames too (RX_VK_SHADOW_MAP_SIZE=50).
- (14:45) HB2 checked offline: _port1125b/hb2/hbrep.py, a numpy replica of fg_hud_track's pieces and moves, matches the dumps'
  hb_tab (lab5/004: the "Grave-Diggin' Tour!" bubble at (70, 13); lab3/004: the ocarina prompts at (-7, 0)); with HB2 both still
  move (misfit at the move 0.011, 0.063). The area titles in the lab dumps (lab4/000, lab5/000, lab7/000, lab8/000, lab9/000):
  the title piece's misfit staying, old 0.009-0.024 (the search starts at 0.03), HB2 0.000-0.002; lab5/000's hearts 0.061
  (searched) -> 0.004. lab4/003 (Castle Town mid-dissolve): its letters are separate pieces, best move (0, 0) both ways.

## §52 (2026-12-01) lab10 (the user's Link dump, FV mode): FB1, scatter depth dilated
- lab10: 7 full dumps + 55 bad-frame mosaics. Link/Navi masks by depth against the box's sides (lab/l10mask.py). The console's
  made frames (SF1 on in that run) on Link 7-41 % of pixels off by > 24/255 (repeat: 14-59 %).
- Per-pixel oracle (dumps 1-4): Link 2-11 % reachable; the new frame's sample along the field's motion alone beat the blend
  on Link in every dump (22-33 vs 27-41 %): the scene's motion is the new frame's, so its side lands on the right surface;
  the frame before's side lands on whatever was there (a limb before it turned, the shield before it swung: the see-through
  second shield). Game-guided refinement of the vector (+-4/8 px, 7x7 patches): no gain (not a vector error).
- FB1 (fg_synth3.comp, with SF1's fields): a field hit whose pair disagrees (eg > trust) takes the new frame's sample alone.
  Offline sums (dumps 1-4): Link 112.4 -> 89.7, Navi 133.5 -> 109.8, ground 4.04 -> 2.80, all moving 7.73 -> 5.96;
  dumps 0/5/6: all moving 30.3 -> 22.4 (dump 0's Link 7.2 -> 8.7). 15 older lab dumps: 59.4 -> 47.0, one worse: d4/000 the
  Lens of Truth's eye opening 7.5 -> 16.7 (the user: the eye is fine as it is; Link first). The ring around Link unchanged (~55):
  its pairs agree on the wrong surface (both samples on the shield), left for later.
- fg_scatter.comp: z of the texel whose motion the point takes (dilated depth with dilated motion, as FSR 3.1): Navi 109.8 -> 105.1.
- Switches: SF1 stays opt-in (RX_VK_FG_SCATTER=1); FB1 on with it, RX_VK_FG_FIELDB=0 the fields alone. pc.sf 2 = SF1+FB1.
- Compile check vk_framegen.cpp rc 0; shaders not compiled here. Backups _port1125b/before_fb1.

## §53 (2026-12-01, evening) SF1+FB1 on the console: regression; MH0; handover
- Video 2026-12-01_17-25-44 + 8 screenshots with RX_VK_FG_SCATTER=1 (FB1 on): Link shredded/see-through in every scene, a smeared
  halo around him, grass torn in a checkerboard (field holes). Removing RX_VK_FG_SCATTER=1 restored the earlier state. The
  over-24 metric had rated SF1/FB1 better; side-by-side crops show all variants ghost Link. SF1 stays opt-in: never on.
- MH0 (vk_framegen.cpp neural_ready): MihawkGen off unless RX_VK_MIHAWKGEN=1 (was on unless =0). The user: never use it.
  Backup before_mh0. Compile check rc 0 (the MihawkGen block is under HOOKSHOT_MIHAWKGEN).
- Handover: HANDOVER-FG-2026-12-01.md (FG state, rules, tools, open problem, next steps). Lab scripts in _port1125b/fb1.

## §54 RB8 — FG base back to lsfg8's synth rules, later fixes kept (2026-12-01 night)
User: return the generator to the lsfg8 build (11-28 14:36 local; no ghosting of Link or still objects) with the fixes since
(transition fragments/30 fps, L1/R1 exit, title-text scramble, stairs). Finding: since lsfg8 the motion inputs are unchanged
(fg_pflow 11-28 01:26, dlss_actor/fsr3_prep 11-24, CHAINMV=1 was already on at lsfg8, vk_temporal/fsr3_inputs only DS1 layouts);
the generator's per-pixel rules in fg_synth3.comp are what changed. lsfg8's synth = _port1125b/before_zp3 (SM1 came right after).
- fg_synth3.comp: pc.base (RX_VK_FG_BASE, default 1). base 1 = lsfg8's rules: sharp agreement only (no SM1), partial agreement
  blended by its share (no GH2 0.4-0.8 step), the nearer frame's pixel in place where the pair disagrees (no GH1), no AC1/SF1/FB1.
  Kept: FA1, FP3, FC1 (fade normalisation), FS3 (stairs), GH2's motion-moved test (pillar/flag doubles in pans), PI1, FS4 (lumas
  at the pixel), clamp, CG2 alpha. base 0 = the 12-01 morning shader exactly. Opt-ins (DILATE, SHARP) unchanged.
- vk_framegen.cpp: push 52 -> 56 B (pc[14], base), one log line "fg_synth3's rules: ... (RB8, RX_VK_FG_BASE)".
- Untouched (kept): fg_hud_composite (HC1, FS1-FS7b, FL1), fg_hud_track (HB1+HB2), fg_fade_fit (FL1/FC1), fg_gate (CG2-CG6),
  CUT1/MN2-MN4, pacer (PT1, RS1, LL1, CU1, MU1-4, PC1, SNAP), host MQ1, MH0.
- Compile check vk_framegen.cpp rc 0. Shader not compiled here: run _tools/build_fg_shaders.sh in WSL. Not run on the console.
Backup _port1125b/before_rb8 (fg_synth3.comp, its spv.h, vk_framegen.cpp, this file and the night handover).

## §55 Link ghosting: the cause was RX_VK_FG_LOWLAT=1 (user, 2026-12-01 23:51)
User test: with RX_VK_FG_LOWLAT removed (LL1 off; it is off unless set) and RX_VK_MIHAWKGEN=0, Link is good on the RB8 build.
So LL1 (the pacing line pulled toward each set's GPU-done time) caused the Link/Navi ghosting that 12-01's synth work chased.
Keep RX_VK_FG_LOWLAT out of the env. Link fixes to re-test individually with LL1 off: RX_VK_FG_BASE=0, RX_VK_FG_ACTOR=1,
RX_VK_FG_GAMEMV_DILATE=1, RX_VK_FG_SHARP=1 (never RX_VK_FG_SCATTER). Note: RX_VK_MIHAWKGEN=1 turns MihawkGen on: never set it.

## §56 DK1 (2026-12-02 00:40): night/dark-background ghosting
User: LOWLAT off fixed Link by day, not at night: the darker the background the worse. Cause (reasoned, not measured): every synth test is an absolute 0..1 difference; in the dark a moving figure differs from what it covers by <0.03 (counted not moved: plain blend, two copies) and wrong pairs agree. DK1 (fg_synth3 dk(), opt-in RX_VK_FG_DARK=1 = floor 0.0625, or a floor 0.01-0.25): moved test and both pairs misfits scaled by 0.25/brightest channel (1x at >=0.25, up to 4x). Push 56->60. If the gate holds frames at night, RX_VK_FG_GATE=0 to tell. Backup before_dk1. Compile check rc 0; shader needs build_fg_shaders.sh.

## §57 Phase 1 universal CPU/GPU optimizations (2026-12-02): OCM1, FB2, BDA1, BI1, RC1
Details and multi-mode roadmap in `PHASE1-PERF-AND-ROADMAP-2026-12-02.md`. Backup `_port1125b/before_p1` (oot_menu.c, vk_draw.cpp, vk_memory.cpp, vk_recorder.h, vk_replay.cpp, vk_temporal.cpp). Shader stamp untouched (`2ad58d0865030a27`); no shader rebuild needed. Zero VRAM or `.bss` increase.
- **OCM1** (`host/oot_menu.c`, `gpu/vk/vk_replay.cpp`): menu-safe occlusion guard (`RX_VK_OCC_MENU_GUARD=1` default, `=0` off; `RX_VK_OCC_MENU_HOLD_MS=1500`). Tracks core gameplay HUD screens (`+0x84c0b710`, `+0x84c08300`, `+0x84c0afe0` via `hos_oot_hud_gone()`); when any menu/quick-switch/ocarina/song-menu/overlay is open or world drawing stops (+1.5 s exit grace), `occ_collect()` never writes `0` into occlusion query slots (world stays visible, no 2-3 s reload on menu exit). Ready to test `RX_VK_OCC_QUERIES=1` with `RX_VK_OCC_FALLBACK=0`.
- **FB2** (`gpu/vk/vk_draw.cpp`): `fallback_record()` / `draw()` (`RX_VK_FB_OPT=1` default, `=0` reverts): single `vkCmdUpdateBuffer` for the 32-byte header (was 4 `vkCmdFillBuffer`), targeted `VkMemoryBarrier2` barriers (was 4-5 `full_barrier` flushing CB/DB caches), cached BDA for indirect input, and no redundant compute/graphics `bind_descriptors` on `fallback_sub > 0`.
- **BDA1** (`gpu/vk/vk_memory.cpp`, `gpu/vk/vk_temporal.cpp`, `gpu/vk/vk_draw.cpp`): `Pool::mirror_address` cached; `gpu_buffer_bind()` populates `BufferRef::address`, eliminating ~150-300 `vkGetBufferDeviceAddress` calls/frame in `actor_motion()` and `fallback_record()`.
- **BI1** (`gpu/vk/vk_replay.cpp`): `RX_VK_BATCH_IDLE_MIN=<n>` (default 1: unchanged) minimum held CBs before `batch_gpu_idle()` flushes (targets ~7 flushes/frame and 3.7-5.0 ms `QSub` unlocked).
- **RC1** (`gpu/vk/vk_recorder.h`): honor `RX_VK_RECORDER_SPIN_US` in `parts` mode (was hardcoded `kPartsSpin = 10 us`, causing ~886 sleeps/s).
- PS5 clang compile check (`check.py`): all 5 files (`oot_menu.c`, `vk_draw.cpp`, `vk_memory.cpp`, `vk_replay.cpp`, `vk_temporal.cpp`) **rc 0**. Not yet run on console.


---

## §58 — Phase 1/2 Unlocked Verdict (`54–57.log`) & Phase 3 HUD-less AMD FSR 3.1 FI (`FSR3_HUD1`, `FSR3_MEM1`, `FSR3_CUT1`) (2026-12-02)

- **Unlocked Gate Results (`54–57.log` vs `49.log`, docked `1920x1080`, `HOS_RES_SCALE=0.9`, `RX_VK_SHADOW_MAP_SIZE=50`):**
  - `FB2` permanent win: full GPU barriers `-35% to -42%` (`747 -> 483-486`), heavy GPU time `-3.4 to -4.3 ms` (`19.8-20.0 ms -> 15.7-16.4 ms`).
  - `54.log`: `RX_VK_OCC_QUERIES=1` without `RX_VK_OCC_COPY=1` hit ~626 µs `vkGetQueryPoolResults` stalls (~10+ ms/frame). `55.log` with `RX_VK_OCC_COPY=1` cut `occ_collect()` 34× (`626 -> 18.5 µs`) and eliminated Field's 22–23 ms GPU spikes, but still cost `+4–5 ms/frame` CPU in Market vs `56.log` (`OCC=0`: `32.4–38.4 fps` vs `29.7–33.3 fps`).
  - `BI1` (`RX_VK_BATCH_IDLE_MIN=4`) caused 10× slower GPU readbacks (`0.01-0.02 ms -> 0.12-0.20 ms`): reverted to `1`.
  - `57.log` (`RX_VK_ASYNC=1 + RX_VK_CAPTURE=1`): regressed (`1.92 ms` readback waits because `RX_VK_READBACK_EARLY` turns off with async, plus `CG1` 128 MB clamp).
  - **Gate verdict:** Unlocked tops out at `32–45 fps` in heavy Field/Market (below 55 fps min gate), while `FB2` leaves `10–15 ms` GPU headroom at locked 30 base — ideal for Phase 3 AMD FSR 3.1 FI.
- **Phase 3 (`FSR3_HUD1`, `FSR3_MEM1`, `FSR3_CUT1`):** Backups in `_port1125b/before_p3/`. Modified `gpu/vk/vk_fsr3fi.h`, `gpu/vk/vk_fsr3fi.cpp`, `gpu/vk/vk_framegen.cpp`.
  - Wired HUD-less `hud.scenes[cur]` into AMD FSR 3.1 FI + `fade_fit` (`FL1`) + `hb_run` (`HB2`) + `hud.over_pipe_rgba8` (`HC1`) at `t = 0.5f`.
  - Added `fv_room(128 MB)` guard (`FSR3_MEM1`) on FSR 3.1 FI's ~87 MB internal images.
  - Added camera-cut + pause/panel menu guard (`FSR3_CUT1`) and clean repeat on reset/cut frames (no fallback to `synth_pass` across cuts).
  - PS5 Clang `check.py` `rc 0` on all 4 affected TUs; shader stamp unchanged `2ad58d0865030a27`.

## §59 MC1 (Load-list world unload) and LL1D (LL1 on by default) (2026-12-03)
Details: `PHASE1-PERF-AND-ROADMAP-2026-12-02.md` §37. 106.log: Start menu → System → Load: the list's screens are no known kind, so the
menu flag fell and its < 250-draw presents read as a load's dark run: ZP4 let go of 1115 textures (800 MB), ZP2 "load ended", PR1 area
33 (238 pipelines); closing re-made ~835 ASTC textures under the upload budget: black/bare world for ~6 game frames. MC1
(host/oot_menu.c): screens that start while the pause menu is up and the HUD is gone are its pages until the HUD returns
(never +0x84c0ffb0/07b30/07ec8/042e8); `hos_oot_menu_pages()` used by vk_texture.cpp (ageing, ZP, ZONE_FULL_LOAD), vk_memory.cpp
(IMPORT_EVICT_FIX), vk_draw.cpp PR1 (`RX_VK_PIPE_AREAS_MENU=1`: as before). `HOS_MENU_CHAIN=0` reverts. LL1D: RX_VK_FG_LOWLAT default
on (=0 off): timing-only, cannot change a made frame's pixels; corrects §55/§56. check.py rc 0 (5 files), stamp 2ad58d0865030a27.
Backups _port1125b/before_mc1, before_ll1d.

## §60 MB1: Phase 4 motion blur for a steady 30 (2026-12-03)
Details: PHASE1 §38. FG experiments of the afternoon (FI_OF_NEAR, FI_OF_SHIFT, HB6) reverted at the user's request (backups before_fion,
before_poe). MB1: vk_temporal.cpp mblur_apply + shaders/mblur.comp, a McGuire-style depth-aware per-pixel motion blur on the engine's
picture before the output pass (before the HUD), along the chain's camera+actor motion. `RX_VK_MBLUR=<shutter %>` (off by default),
`RX_VK_MBLUR_MAX` 48, `RX_VK_MBLUR_SAMPLES` 12, off while FG runs (`RX_VK_MBLUR_FG=1` overrides). 16.6 MB image behind a 64 MB-over-
reserve guard. Pair with HOS_PERF_30=1. compile rc 0, spirv-val OK, stamp unchanged. Backup _port1125b/before_mb1.

## §61 HB7: still "Fire R2" prompt moved by HUD tracking (2026-12-03)
PHASE1 §39. HB3 moved the still prompt because its see-through band changes with the scene under it. HB7: a piece whose sharp opaque
samples (letters) stand still (≥ 12, ≥ 85 % within 8/255 at d = 0) is never moved. RX_VK_FG_HUDTRACK_EDGE=0 off. Shader + header,
vk_framegen.cpp (err +2 columns, ZERO flip 1). rc 0, spirv-val OK. Backup before_hb7.

## §62 FX1: additive effects shown whole in made frames (opt-in) (2026-12-03)
PHASE1 §40. RX_VK_FG_FX=1: the scene copied before the frame's first additive no-depth-write draw, compared at the upscale
(fx_mask.comp: brightened pixels, +2 px), mask carried in the HUD-less frame's alpha, composite shows those pixels from the new
frame (effects at 30, no doubling). Off: no change at all. 3 TUs rc 0, 4 headers spirv-val OK, stamp unchanged. Backup before_fx1.
