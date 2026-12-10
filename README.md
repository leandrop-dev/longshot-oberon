<p align="center">
  <img src="assets/banner.jpg" alt="Longshot Oberon: the Longshot on the PS5's Oberon die" width="100%">
  <br>
  <sub><sup>Die shot of AMD Oberon (PS5 SoC) by Fritzchens Fritz, via <a href="https://www.tomshardware.com/news/amd-oberon-playstation-5-soc-die-says-cheese-to-the-camera">Tom's Hardware</a></sup></sub>
</p>

<h1 align="center">Longshot Oberon</h1>

<p align="center">
  <b>T2NhcmluYSBvZiBUaW1lIE5TMg== (NS2) recompiled, running natively on the base PlayStation 5</b><br>
  Title <code>PPSA93339</code> · locked 30 fps STABLE up to 60 with built-in async framegen · built from your own game file in one command, on Linux, WSL or Windows
</p>

<table align="center">
  <tr>
    <td><a href="#introduction">Introduction</a></td>
    <td><a href="#upstream-longshot-for-pc">Upstream: Longshot for PC</a></td>
    <td><a href="#status-and-performance">Status and performance</a></td>
  </tr>
  <tr>
    <td><a href="#install-and-play">Install and play</a></td>
    <td><a href="#addons-mods-and-button-prompts">Addons: mods and button prompts</a></td>
    <td><a href="#settings">Settings</a></td>
  </tr>
  <tr>
    <td><a href="#custom-implementations">Custom implementations</a></td>
    <td><a href="#my-own-manual-fixes-and-tests">My own manual fixes and tests</a></td>
    <td><a href="#build-from-source">Build from source</a></td>
  </tr>
  <tr>
    <td><a href="#credits">Credits</a></td>
    <td><a href="#license">License</a></td>
    <td><a href="!READFIRST_LIMITS_REACHED.md"><b>Limits reached</b></a></td>
  </tr>
</table>

---
## Introduction

Longshot Oberon is a port of [Longshot](#upstream-longshot-for-pc), the static recompilation of *T2NhcmluYSBvZiBUaW1lIE5TMg==* for NS2, to the **base PS5**. *Oberon* is the codename of the base PS5's system-on-chip,
and this port is tuned for it specifically: its 12 GB of memory for a title, its 6.5 cores' worth of CPU time, and its
RDNA2-class GPU driven through RADV, Mesa's Vulkan driver, built for the console.

The game's ARM64 code is translated to C ahead of time and compiled for the console's Zen 2 CPU. The game's NVN graphics
calls are recorded and replayed through Vulkan, and its shaders are translated to SPIR-V. Nothing is emulated at run time.

**The builder.** This repository holds no game files. Its release zip (`longshot-oberon-3.2.0.zip`) carries the source
and every tool the build needs, prebuilt for Linux and for Windows: the compiler, Python, the PS5 payload SDK, the graphics
driver, FFmpeg and the rest. Put your own game file in the unzipped `longshot_oberon` folder and run the builder for your
system, `bash build.sh` on Linux or WSL, or double-click `build.cmd` on Windows. Both make the same `eboot.bin` from the
same zip and game file. Out comes `dist/PPSA93339`, ready to copy to the console: the executable, the game's shader list, the PS5 button
prompts, the data mods, and the settings this port ships with. Nothing is downloaded and nothing is installed on your PC.
See [Install and play](#install-and-play).

**What it is built on.** The port started from the very first, primitive PS5 Hookshot release
([mihawk-99/PS5_Hookshot](https://github.com/mihawk-99/PS5_Hookshot) `ps5-v0.1.0-beta.2`). That release booted the game on a
PS5; on a base console it hung the GPU on the first 3D frame and ran out of memory at the first area change. From there
it was merged with Longshot v3.0.0-rc.4 and has followed Longshot's releases and nightlies since, porting their fixes
by hand, with the base-console work described below on top.

**What it is not.** It is not a fork of, and does not build on,
[heydemoura/PS5_Longshot](https://github.com/heydemoura/PS5_Longshot). That project was initially aimed at the PS5 Pro (inherited from Mihawk's) and is a
separate line of work. Two fixes are shared because both projects took them from Longshot (the voices' romfs paths,
Longshot #1346, and the stepped character-shadow storage, Longshot #1256), and the mutex index lookup (`HOS_MUTEX_IX`
in `host/nn_os_sync.c`) was ported from `heydemoura/PS5_Longshot` PR #75 (based on `iaminto`'s ProsperoHookshot), credited below.

---

## Upstream: Longshot for PC

**[Longshot](https://git.magicbean.dev/MagicBeanDev/Longshot)** by MagicBeanDev is the PC version and this port's
upstream: the renderer, the runtime, the lifter and most of the fixes come from it. If you want to play on a PC, use
Longshot. Longshot itself grew out of NotRexed's [Hookshot](https://git.notrexed.dev/Hookshot/Hookshot).

What was taken from Longshot, release by release and PR by PR, is in the [Credits](#credits).

---

## Status and performance

> [!NOTE]
> **3.2.0: the ending and the Lon Lon Ranch cutscene fixed, a faster start, Longshot 4.1 memory and texture ports, and a macOS builder.**
> The final cutscene reaches "The End" again, Epona's cutscene at Lon Lon Ranch keeps its grass, and a start with the shaders already prepared leaves "Loading pipelines" in about half the time, with a bar that moves.
> Updating from 3.1.0 keeps your shader cache: only the ~2,300 mesh-fallback (grass) shaders are translated again, once, while you play.

> [!NOTE]
> **3.1.0: async compute frame generation, live in-game settings menu (`Touchpad + Options`), DualSense gyro & mic, and 5.1 surround.**
> The game runs at a locked 30 and AMD FSR 3.1's frame interpolation runs on the PS5's async compute queue (`RX_VK_FG_ASYNC=1`), saving ~3–4.5 ms/frame on the graphics queue (~13–20 ms GPU time per 33.3 ms frame, 0 late frames).
> **Castle Town and Ocarina warps hold full-size textures** with 0 low-memory emergencies, pressure-tiered cold storage, and fast on-screen texture restoration.
> Render scale, sharpness, reactive mask, frame generation (Off / 2x), frame rate lock (30 / Unlocked), DualSense gyro/mic, and more can all be tuned live from the in-game menu.

What changed in 3.0.0 and how, with pictures: [RELEASE_VER3_DOC](RELEASE_VER3_DOC/).

**3.0.0, the shipped profile** (`3b`: base PS5, docked 1080p, the 3D at 0.9 (1746×982) upscaled to 1080p by FSR 3.1,
locked 30 + frame generation to 60; 9 logged runs on the console, Kokiri Forest, Hyrule Field, Kakariko, Castle Town,
crawlspaces and Poe hunting):

| | Locked 30 (the game's own frames) | Frame generation 60 (what you see) |
|---|---|---|
| Frames | 29,441 | 44,416 |
| Pacing | 92.5% of the 160 five-second play windows at 29.5 fps or above | 97.1% shown 12–17 ms apart (a steady 60 on a 60 Hz TV); 30 late per 1,000 |
| Hitches | 16.8 frames over 40 ms per 1,000 (2.0.0: 31.6) | the same frames: a game frame that's late is late in both |
| Made by FSR 3.1 | | 86.5% of the frames between (the rest are clean repeats on camera cuts, menus and loads) |
| GPU | 17.5 ms a game frame (median; 19.8 at the 90th percentile) of the 33 ms a frame has at 30 | included |
| Memory | 0 emergencies | 0 emergencies |

Median 1,631 draws a frame in those runs. Routes differ between runs and versions, so compare loosely.

**2.0.0** (same profile without frame generation, 3D at 1536×864):

| Run | Average fps | Frames over 40 ms (per 1,000) | Memory |
|---|---|---|---|
| Locked 30, 12 areas by save loads | 29.6 | 31.6 | Heap grows ~24 MB per new area (was ~100–130) |
| Unlocked, long session | 46.7 (median 46.8, worst 10%: 37.3) | 9.9 | 0 emergencies, lowest free 773 MB |

- **CPU:** the limit is still the renderer's replay of the game's draws, on one thread (about 8.4 µs a draw). The GPU has
  room at 30, which is what frame generation uses.
- **Picture:** since 3.0 the shipped profile is `3b`: docked 1080p, the 3D at 0.9 and upscaled to a real 1080p by AMD
  FSR 3.1, sharpened before the HUD, frame generation to 60. `2b` is the same at a raw locked 30, with a light motion
  blur (`RX_VK_MBLUR`, new in 3.0) so pans don't step. The handheld profile (`1-SAFE`) stays the lightest.
- **Unlocked:** still an option (`6-POTATO`); some closed-off areas and dungeons hit 50-60 without frame generation, but
  a locked 30 with frame generation is the better experience in my opinion.

**Known issues**
- Very rare crashes when entering busy areas - the game could reach an empty slot in its actor job lists. Release 2.0
  skips those entries and logs it (`oot: a null entry skipped in the actor jobs' loop (PG1 site N ...)`). If you see that line, the guard caught one.
- The first start translates every shader on the console (recorded 1 hour and 30 minutes on PS5 Slim, THIS IS A ONE TIME THING). See [First start](#first-start).
- Slight hitches can occur during sudden camera turns (180°) when facing a very busy area (a lot of draws). 2.0 draws
  a burst of new textures at low resolution first, which cut real hitches by about a third. Turning in busy areas is now almost 'perfect'.
- **The first start or two after the shader preparation can show a black title screen.** Press a button and the title
  menu should come up; if not, close the title and start it again (it can take two or three tries). It doesn't happen
  again once the cache has been read. Nothing needs to be deleted or rebuilt. The builder prints this at the end too.
- **Updating from 3.1.0: short hitches in the first grassy areas, once.** The shader cache is kept, but the ~2,300
  mesh-fallback (grass) shaders are translated again the first time they are seen, so the first grassy areas (Kokiri
  Forest, Hyrule Field, Lon Lon Ranch) can stall briefly on that first visit. `cache/longshot_programs.bin` also grows by
  about 1.2 GB (the old copies stay unused in it until the next full cache reset). A fresh install has none of this.
- **The macOS builder (3.2.0) is a community contribution** and has not been tested by me; Linux/WSL and Windows remain
  the tested builders.
- **Frame generation needs AMD FSR 3.1 as the upscaler.** With the game's own upscaler or Off, frame generation gets
  only the camera's motion, not the characters': Link and NPCs ghost on the made frames. Keep the Upscaler row on
  **AMD FSR 3.1** (the shipped `longshot_options.ini` has it) while frame generation is on.
- **Frame generation and glowing effects:** a dead Poe's soul, Navi's halo and some flames can ghost or double on the
  made frames when they move fast. They're see-through particles with no motion of their own for FSR 3.1 to follow.
  An experimental fix (`RX_VK_FG_FX=1`) is in the code but off: it made the game judder when a Poe was on screen.
---

> [!CAUTION]
> **Files in the title folder that can't be deleted.** Some files the title creates on the console, mostly in
> `cache/` (the shader cache, `longshot_swap.bin`), can refuse to be deleted or overwritten over FTP because of the
> permissions they were created with. Set the folder's permissions to `777` recursively, then delete:
>
> - **FileZilla (or a similar FTP client):** right-click the folder → *File permissions…* → numeric value `777`,
>   tick *Recurse into subdirectories* → *Apply to all files and directories* → OK. Then delete the files.
> - **A shell on the console:** `chmod -R 777 /data/homebrew/PPSA93339` and then `rm` what you need to remove.
>
> Only do this **inside `/data/homebrew/PPSA93339`**. Never change permissions on system folders or anything
> outside your homebrew folders. Close the title before you delete anything from it.

## Install and play

### What you need

- **The game:** *LoZ OOT* for NS2, version 1.1.1 (title `0400486024DEC000`,
  v131072), dumped by yourself as a `.nup` file. Since 3.0.0 the builder doesn't hash check the game file by default
  (it runs with `--skip-hash-check` and says so when it starts): players with good dumps were told theirs was wrong.
  A damaged dump shows up in the game itself, as crashes or wrong pictures. These are the hashes of a good one:
 
  MD5:e5b85cea14686c5c6c75d05d57cb78a3
  SHA-256:a6c3a78cc8eae635b70c8cf8c4871685fa1fb204279169f30efbb62ab9e98be5

  Other versions are not tested. If builds fail in random places or the game crashes where it didn't before, the
  PC's memory may be returning wrong bytes: test it (MemTest86) and turn off memory overclocking (XMP/EXPO) before
  trusting a build (Including this because my own RAM was going bad while working on this)
- **The console:** a **base PS5** (disc or digital) on a jailbroken firmware with a homebrew environment (kstuff,
  elfldr, ShadowMountPlus) and an FTP server (ftpsrv). The Pro has more memory and native mesh shaders; this port does
  not target it. FALLBACK MESH SHADERS AS COMPUTE SHADERS ARE USED HERE, BUT THERE IS A MECHANISM THAT SHOULD ALLOW PRO TO USE NATIVE SHADERS.
- **The PC:** 64-bit Linux, Windows 10/11 with WSL2 (Ubuntu), or plain Windows 10/11 (`build.cmd`, no WSL). At least
  8 GB of memory for the build (the builder runs one compile per 6 GB), about 10 GB of free disk space, and 30–120
  minutes depending on your machine.

### Build the title

1. Download the release zip (`longshot-oberon-3.2.0.zip`) from the [Releases](../../releases) page. On plain Windows,
   skip to [Build on Windows](#build-on-windows-no-wsl).
2. Unzip it **inside Linux or WSL** (your Linux home folder, not a Windows drive: it builds several times faster there).
   On WSL, open *Ubuntu* and run:
   ```bash
   cd ~
   cp /mnt/c/Users/<you>/Downloads/longshot-oberon-3.2.0.zip .
   sudo apt install -y unzip    # if unzip is missing
   unzip longshot-oberon-3.2.0.zip
   cd longshot_oberon
   ```
3. Build, giving it your game file (a Windows path is under `/mnt/<drive>/`):
   ```bash
   bash build.sh /mnt/d/Games/oot.nup
   ```
   Or copy `oot.nup` into the `longshot_oberon` folder and run `bash build.sh` with no game file: the `.nup` beside
   `build.sh` is used.
   Options: `--jobs N` (files compiled at once; fewer if the build is killed for memory), `--out DIR` (also copy the
   finished folder there). An interrupted build continues where it stopped when you run it again. If one file's
   compile crashes (clang killed for memory), run the same command again: only what failed is compiled again.
   `build.sh` builds with the release's tested settings (`RX_FP_NATIVE=1` and the shipped profile `PS5_PGO`), as
   `build.cmd` does; set either one empty (`RX_FP_NATIVE= bash build.sh`) to build without it.

The result is `dist/PPSA93339`. Everything in it that was made from your game (`eboot.bin`, `image.bin`,
`longshot_shaders.bin`, `prompts/`) is yours alone: don't share it.

### Build on Windows (no WSL)

The same release zip builds on plain Windows: its `deps\windows\` folder carries LLVM 18.1.8, Python 3.12 and the build's
helpers for Windows, so nothing is installed. Unzip the release zip anywhere (a short path such as `C:\longshot` is best),
copy `oot.nup` into the `longshot_oberon` folder, beside `build.cmd`, and double-click `build.cmd`. About an hour the
first time. The title folder is `longshot_oberon\dist\PPSA93339`; the window and `build.log` end with where to put it and
`eboot.bin`'s sha256. Options (`--jobs 3`, `--out DIR`) go in a one-line `build_args.txt` beside `build.cmd`, or after
the game file on a command line (`build.cmd D:\Games\oot.nup --jobs 3`). An interrupted build continues where it stopped
when you run it again. From the same zip and game file, `build.cmd` and `build.sh` make the same `eboot.bin`.

### Build on macOS

The same release zip builds on Apple Silicon macOS, with Homebrew's toolchain in place of `deps/`'s Linux binaries. The
PS5 payload SDK, PS5_Vulkan, FFmpeg and zstd still come from the zip; `deps/llvm` and `deps/python` are not used.

```bash
brew install llvm lld coreutils python@3.12
python3 -m pip install -r requirements.txt      # capstone, unicorn, numpy, zstandard, lz4, and the prompt tools
```

PS5_Vulkan's `ps5-native-tool` is the one helper the zip carries only as a Linux binary. Put a Mach-O build of it at
`deps/PS5_Vulkan/build/host/ps5-native-tool` (a macOS build of [PS5_Vulkan](https://github.com/mihawk-99/PS5_Vulkan)
makes one) or name it with `PS5_NATIVE_TOOL`; `build.sh` stops with a message when the one it finds is not a Mach-O
binary. `zbic.so` and `liba64emit.so` need nothing: they are built from source on first use, whenever the library in the
tree cannot be loaded on this machine (`nx2/zbic.py`, `third_party/a64-kit/lift/build_emit.py`).

Then, as on Linux:

```bash
bash build.sh /path/to/oot.nup
```

`build.sh` finds Homebrew's `clang`, `llvm-ar`, `llvm-objcopy`, `llvm-profdata` and `lld` itself, sets `SDKROOT`
from `xcrun` so that clang finds the macOS SDK, and takes
`PS5_CLANG`, `PS5_LLVM_BIN` or `PS5_PYTHON` when set. It also uses `gsha256sum` (coreutils) in place of `sha256sum`,
`sysctl` for the cores and the memory, and BSD `stat`. The result is the same `dist/PPSA93339` the other two build.

### Put it on the console

1. Copy the whole `PPSA93339` folder to `/data/homebrew/PPSA93339`.
2. Copy your game file, named `oot.nup`, to one of these (the first one there is used):
   - `/data/homebrew/PPSA93339/oot.nup`: in the title folder itself, so everything is in one folder;
   - `/data/lichii/roms/oot/oot.nup`: shared with PS5_Lichii (make the folders);
   - `/data/prosperoeden/roms/oot/oot.nup`: Eden's rom folder;
3. Start **Longshot Oberon** from the home screen (ShadowMountPlus puts it there) or from your homebrew launcher.
ALSO TESTED - GAME LAUNCHES FROM EXPANSION SSD (EXT1) UNTESTED ON EXTERNAL SSD

### First start

The first start translates every shader of the game into `/data/homebrew/PPSA93339/cache/` (about 6.8 GB, 1.5 hours).
The title closes itself when it's done, because the translation's memory isn't given back. Start it again to
play. Later starts load from the cache. The cache is rebuilt only when a build changes the shader translator, and each
build prints its stamp (`2ad58d0865030a27`, unchanged since 1.2.0: a cache prepared by 1.2.0 stays valid).

The first start or two after that can show a **black title screen**: right after the cache is built the console reads it
for the first time, and the title screen can finish loading before its background has. Press a button and the title
menu should come up; if not, close the title and start it again (it can take two or three tries). Loading a save on
these first starts can also be slower than usual. It's back to normal after that, and nothing needs to be deleted.

Coming from the old `PPSA99024` Hookshot folder? Move its `cache/` into `PPSA93339/` and you keep the prepared shaders.
Then rename `hookshot_env.txt` to `longshot_env.txt`: this build reads only the new name.

**Bringing saves over?** Copy them into `PPSA93339/user/save/` and make sure the title can write them. A transfer tool
that copies them as another owner (root, read-only) leaves the game on "Saving..." for good. Since 3.0.1 the title takes
such files over itself when it can, and otherwise says so in its log; over FTP, `chmod -R 777` on `user/save/` fixes it.

---

## Addons: mods and button prompts

The title reads *romfs* mods from its `mods/` folder (`mods/<name>/romfs/...`, as emulators lay them out). A folder whose
name starts with `_` is skipped, so renaming a folder turns a mod on or off. The builder puts these in `mods/`:

| Mod | On by default | What it does | Measured |
|---|---|---|---|
| `PerfCombo` | yes | Sun-shadow reach 200 m with two cascades (`gsys/ModelSceneConfigParam`), and NPC shadows that fade out at 13–16 m (`System/GameGraphics/LocalDepthShadowParam`) | Lighter shadow work in busy scenes; MainField's sun shadows fade by 200 m anyway |
| `_PerfShadow500` | no | Sun-shadow distance of the first cascade 3000 → 500 (`gsys/ModelSceneConfigParam`) | 2,500–2,999 draws: 30.7 → 34.3 fps; lighter scenes unchanged |
| `_PerfShadow200` | no | The same at 200 | Further, more visible cut |
| `_PerfShadowLite` | no | 200, and two shadow cascades instead of three | Untested |
| `Saturation115` | yes | Turns on the game's own (shipped but disabled) colour-correction step, at saturation 1.15 with a neutral tint (`agl/ColorCorrectionParam`) | Visual only |
| `_Saturation130` | no | The same at 1.30 | Visual only |

Use one shadow mod (PerfCombo or one PerfShadow) and one saturation mod at a time: each group replaces the same file.
WARNING: Mods have largely been untested. This is very experimental.

**PS5 button prompts.** The builder runs Longshot's prompt generator on your game files. It redraws the game's button
icons (dialogue, hints, menus, the ocarina notes, the pause-menu controller) for other controllers from Kenney's CC0
Input Prompts, and writes them to `prompts/`. `longshot_options.ini` ships with `button_prompts=4`: PS5 icons. They
follow your button bindings.

---

## Settings

### In-game menu (`Touchpad + Options`)

Press **Touchpad + Options** (Touchpad click + Start) on your DualSense at any time to open and close the in-game settings menu. The menu comes from upstream [Longshot](#upstream-longshot-for-pc) (Dear ImGui) and is tailored for the base PS5 in 3.1.0: PC-only and boot/OOM-breaking rows are hidden, and everything you change is saved straight to `longshot_options.ini`.

| Tab | What's available on PS5 |
|---|---|
| **Graphics** | **Output resolution** (1080p / 1440p; applies on restart and switches the PS5 HDMI display mode), **Render scale** (`1.00` down to `0.35` in `0.05` steps, default `0.90`, **live**), **Sharpness** (`0–100`, default `30`, **live**), **Reactive mask** (`On`/`Off`, default `On`, **live**), **Frame generation** (`Off` / `2x`, default `2x`, **live**), **Game frame rate cap** (`30 fps locked` / `Unlocked`, default `30 fps`, **live**), **CRT filter** & lines, **HDR** (Expanded / Native + brightness/contrast/tone mapper), **Anisotropic filtering**, **Shadow resolution** |
| **Audio** | **Volume**, **Speaker layout** (`Auto`, `Stereo`, `5.1`, `Mono`; channel layout changes apply on restart), **Microphone** (`Off` / DualSense mic for the ocarina) |
| **Gameplay** | **FPS counter** (level, corner, size, details), **Menu size**, **Field of view**, **Text speed**, **Text size**, **Skip title screen**, **Game language**, **Menu language**, **Skip opening** |
| **Controls** | **Disable camera centering**, **Invert camera X / Y**, **Camera speed**, **Stick dead zone**, **Rumble strength**, **Motion controls** (DualSense gyro on/off, X/Y sensitivity, invert, deadzone), **Button prompts**, **Layout preset & custom bindings** |
| **Debug** | **Debug tools** (cheats and damage taken, when enabled) |

### Files (`longshot_options.ini` and `longshot_env.txt`)

Two text files beside `eboot.bin` hold the settings. Most everyday options can be edited directly from the in-game menu above; edit the files over FTP only when you want to change engine switches or swap a premade profile.

- **`longshot_options.ini`**: the in-game menu's saved options. The shipped 3.1.0 defaults are: **1920×1080** output (`output_res=1920x1080`), **0.90** render scale (`render_scale=90`, 1746×982 upscaled to 1080p by FSR 3.1), **Sharpness 30** (`sharpness=30`), **Reactive mask On** (`reactive_mask=1`), **AMD FSR 3.1** (`dlss=3`), **2x Frame generation** (`frame_generation=2`), **30 fps locked** (`frame_rate_cap=-1`) with pacing always on, **FOV 100**, **DualSense gyro and mic on**, **PS5 button prompts** (`button_prompts=4`), FPS counter off.
- **`longshot_env.txt`**: the engine switches, `NAME=value` per line, `#` for comments. Since 3.1.0, `longshot_env.txt` no longer hardcodes output resolution, display mode, render scale, sharpness, reactive mask, frame generation, or the 30 fps lock so you can change all of them from the in-game menu (or `longshot_options.ini`) in real time. The shipped one enables async compute frame generation (`RX_VK_FG_ASYNC=1`) and the quiet log (`HOS_KLOG=0`). A line in the file still wins over a built-in value (`NAME=0` turns one off).

### Premade profiles

> [!NOTE]
> **Outdated since 3.1.0, kept for reference.** The title ships with one base profile (`title/longshot_env.txt`, the `3b`
> setup below), and resolution, render scale, sharpness, frame generation and the frame-rate lock are changed live from the
> in-game menu (`Touchpad + Options`). You don't need any of these files. They carry the same tested memory settings as the
> shipped one if you still want a fixed starting point, and the folder is `OUTDATED_PREMADE_PROFILES` since 3.2.0.

If you still want one, pick a ready-made profile in
**[OUTDATED_PREMADE_PROFILES](OUTDATED_PREMADE_PROFILES/)**: download it, rename it to `longshot_env.txt` and copy it into
`/data/homebrew/PPSA93339/`, replacing the old one (the builder never overwrites an existing `longshot_env.txt`). All of them
share the same tested memory and performance settings; they differ only in resolution, the frame-rate lock, the menus at 60
and frame generation.

| Profile | Handheld / docked | Game output → TV | 3D drawn at | FSR 3.1 | Frame rate |
|---|---|---|---|---|---|
| [`1-SAFE-handheld-30`](OUTDATED_PREMADE_PROFILES/1-SAFE-handheld-30.txt) | Handheld | 1080p | 1536×864 | Anti-aliasing | Locked 30 |
| [`2-docked-1080p-30`](OUTDATED_PREMADE_PROFILES/2-docked-1080p-30.txt) | Docked | 1080p → 1080p | 1920×1080 | Anti-aliasing | Locked 30 |
| [`3-docked-1080p-60-framegen`](OUTDATED_PREMADE_PROFILES/3-docked-1080p-60-framegen.txt) | Docked | 1080p → 1080p | 1920×1080 | Anti-aliasing | Locked 30, 60 shown with frame generation |
| [`2b-docked-1080p-fsr-upscaled-30`](OUTDATED_PREMADE_PROFILES/2b-docked-1080p-fsr-upscaled-30.txt) | Docked | 1080p → 1080p | 1746×982 (0.9) | Upscaling to 1080p | Locked 30, motion blur |
| [`3b-docked-1080p-fsr-upscaled-60-framegen`](OUTDATED_PREMADE_PROFILES/3b-docked-1080p-fsr-upscaled-60-framegen.txt) **(shipped)** | Docked | 1080p → 1080p | 1746×982 (0.9) | Upscaling to 1080p | Locked 30, 60 shown with frame generation |
| [`4-docked-1440p-fsr-upscaled-30`](OUTDATED_PREMADE_PROFILES/4-docked-1440p-fsr-upscaled-30.txt) | Docked | 1440p → 1440p | 1920×1080 | Upscaling to 1440p | Locked 30 |
| [`5-docked-1440p-fsr-upscaled-60-framegen`](OUTDATED_PREMADE_PROFILES/5-docked-1440p-fsr-upscaled-60-framegen.txt) | Docked | 1440p → 1440p | 1920×1080 | Upscaling to 1440p | Locked 30, 60 shown with frame generation |
| [`6-POTATO-test-unlocked-target60`](OUTDATED_PREMADE_PROFILES/6-POTATO-test-unlocked-target60.txt) | Handheld | 1080p | 1152×648 | Upscaling to 1536×864 | Unlocked, aiming at a native 60 |
| [`RISKY-docked-1440p-native-30`](OUTDATED_PREMADE_PROFILES/RISKY-docked-1440p-native-30.txt) | Docked | 1440p → 1440p | 2560×1440 | Anti-aliasing | Locked 30 |
| [`VERY-RISKY-docked-1440p-native-60-framegen`](OUTDATED_PREMADE_PROFILES/VERY-RISKY-docked-1440p-native-60-framegen.txt) | Docked | 1440p → 1440p | 2560×1440 | Anti-aliasing | Locked 30, 60 shown with frame generation |

- **3b** is the shipped default and the setup 3.0 was tested with; **2b** is the same at a raw locked 30. **SAFE** is the lightest:
  the game's handheld profile, its last step to the 1080p screen done by the Lanczos filter. The docked profiles draw more and look sharper on a TV, and use more memory (about 130-450 MB at 1080p).
- **2b / 3b** draw the 3D at 0.9 of 1080p (1746×982; 1536×864 in 2.0), and FSR 3.1 upscales it to a real 1080p instead of
  the Lanczos filter stretching it: sharper on a TV, with a native 1080p HUD, for much less memory than native 1080p. See
  [Status and performance](#status-and-performance) for its numbers.
- **FSR 3.1 runs in every profile.** Where the 3D is drawn at the output's size it is the game's anti-aliasing; where it is
  drawn smaller, FSR 3.1 also upscales it, rebuilding detail from several frames: the FSR-upscaled 1440p profiles look
  between 1080p and native 1440p, with a native 1440p HUD.
- **RISKY / VERY-RISKY** draw the 3D at a true 2560×1440. In testing that used about 500 MB more memory and ran short in
  Castle Town: expect blurry textures and short hitches in busy places, more so in long sessions. Frame generation adds its
  own memory and GPU work on top. If that happens, use the FSR-upscaled 1440p profile.
- **POTATO** is an experiment: unlocked, with the resolution lowered so the GPU keeps up at 60. The frame rate here is limited
  by the CPU's work per draw, not by resolution, so 60 holds in light places (interiors, dungeons) while Hyrule Field,
  Castle Town and Kakariko run about 35-48 and judder between 30 and 60 on a 60 Hz TV.
- **On a 1080p TV**, the 1080p profiles are the better choice: the TV would scale a 1440p signal back down.
- **Frame generation** in 3.1.0 is AMD FSR 3.1's frame interpolation on the PS5's async compute queue (`RX_VK_FSR_FG=1`,
  `RX_VK_FG_ASYNC=1`), toggled live between Off and 2x from the in-game menu. It works on the 3D without its HUD and lays
  the HUD over whole (`RX_VK_FG_HUD=1`), so text, icons and the minimap stay sharp; speech bubbles and pickups slide with
  their own motion.
- **The raw 30 profiles** keep the menus at 30 (`HOS_MENU_60=0`) and add a light motion blur (`RX_VK_MBLUR=15`). The blur is
  in every profile, but it turns itself off while frame generation makes frames.

**Lines you may change in `longshot_env.txt`** (resolution, render scale, sharpness, reactive mask, frame generation and the 30 fps lock are now changed live in the [in-game menu](#in-game-menu-touchpad--options); setting one of the env lines below overrides the menu):

| Line | Meaning |
|---|---|
| `HOS_KLOG=0` | Quiet log, worth 1–2%. Set it to 1 when you want a log to send with a problem (read via the kernel logger) |
| `RX_VK_FG_ASYNC=1` | Run FSR 3.1 frame interpolation on the PS5 async compute queue (`0`: back on the graphics queue) |
| `HOS_MENU_60=1` | The pause menu, map, quick menus and Load/Save/Autosave pickers at the game's own 60 (`0`: at 30 like the rest) |
| `RX_VK_MBLUR=15` | Motion blur on the 3D, 0–100 (`0`: off). Only on the raw 30: it turns itself off with frame generation |
| `HOS_HANDHELD_LOD=1`, `HOS_HANDHELD_FOLIAGE=1`, `HOS_HANDHELD_FOG=1` | The game's handheld LOD start distance, foliage and volume fog resolution, used docked too for GPU and memory room (`0`: the docked ones) |
| `#HOS_SPRINT=0`, `#HOS_SPRINT_TOGGLE=0` | Remove the `#` to turn Sprint off, or to sprint only while L3 is held |
| `RX_VK_LIGHT_CAP=0` | Keep it at 0: any other value makes water reflections flash in long sessions (see [Known issues](#status-and-performance)) |

The rest of each profile is marked "tested values, don't change": the memory settings (the texture reserve, whose 2048 crashes
a base PS5, and the texture budget) and the performance settings this port's numbers were measured with.

---

## Custom implementations

Built for this port, for the base PS5. Each has a switch to turn it off. They are listed by area.

### Memory: 12 GB for the game, the driver and every texture

- **Memory guard** (`host/ps5/win32_ps5.c`). At start a 128 MB *parachute* of memory is taken and held. Under the
  texture reserve (768 MB free since 2.0), new textures are made smaller. Under 384 MB (since 2.0) the renderer enters *emergency* mode and drops textures unused for a
  few frames. If memory still runs out, the parachute is handed back at once. Under 192 MB for 2 seconds after that, or
  under 64 MB at any point, the title saves its caches and closes itself. This is the reason a memory problem ends the
  game and never takes the whole console down. (`HOS_PS5_MEM_GUARD`, `_PARACHUTE_MB`, `_MEM_LOW_MB`, `_MEM_FLOOR_MB`)
- **Swap file, the cold store** (`HOS_PS5_SWAP`, Longshot Oberon in-house). Game memory untouched for 180 s while
  comfortable (`>= 1,024 MiB` free) is written to `cache/longshot_swap.bin` and its memory given back while free memory
  is under 1,536 MiB. In 3.1.0, **pressure-tiered cold storage** (`SWAP_PRESS_TIER`) steps the age down to 90 s under
  1,024 MiB and 60 s under the 768 MiB texture reserve (pausing for 3 s on any read-back outside emergency) so cold pages
  from earlier areas reclaim promptly during Castle Town and Ocarina transitions without thrashing active areas. It
  releases its lock while writing (`HOS_PS5_SWAP_YIELD`).
- **Dynamic decommitted-unit trimming under pressure** (3.1.0, `KEPT_PRESSURE`, Longshot Oberon in-house). Keeps up to
  256 MiB of decommitted guest units while free memory is comfortable (`>= 1,024 MiB`), and trims down to 64 MiB under
  1,024 MiB (32 MiB under 512 MiB or emergency) in 4 → 2 → 1 MiB aligned passes so idle guest units don't starve RADV.
- **Pre-zeroed direct memory & atomic scratch mapping** (3.1.0, `PS5_ZERO_BEFORE_MAP` / `SWAP_RO_RECLAIM_NOTE`, Longshot
  Oberon in-house). Newly committed and decommitted guest units are zeroed in a private VA outside RADV's address windows
  before mapping, using atomic `MAP_FIXED` replacement so no unmapped hole or multi-thread zeroing race can fault.
- **VRAM compaction wake after purges & fast on-screen texture restoration** (3.1.0, `PS5_COMPACT_PRESS` /
  `PS5_RESTORE_VISIBLE`, Longshot Oberon in-house). Compaction tracks actual PS5 direct-memory room (`< 1,024 MiB`) and
  wakes right after area or large budget purges instead of sitting on half-empty 16 MB blocks. When memory recovers above
  `restore_room`, pressed textures currently on screen (largest first, byte-paced like `TP6` and registered in
  `tp_remaking`) restore in seconds instead of minutes, and crushed `32×32` aux (normal/roughness) maps upgrade once to
  `512×512` immediately instead of staying stuck below 1,024 MiB.
- **Zero reclaim.** Every 20 seconds, game memory that held only zeros on two looks goes back to the pool. Memory
  handed to the GPU or to file reads is never touched. In early runs it gave back about 400 MB. (`HOS_PS5_ZERO_RECLAIM`)
- **Cold-memory meter.** It measured how much game memory stays untouched for 1, 5 and 10 minutes, which is what showed
  that a swap file would pay off. (`HOS_PS5_COLD`)
- **Texture reserve and budget.** 768 MB is always kept free for the game (1 GB before 2.0), the renderer's texture budget is 1,280 MB, and
  textures are capped at 1024 texels. The 2048 cap is held in code, because it once crashed the whole console.
  (`HOS_PS5_TEX_RESERVE_MB`, `RX_VK_VRAM_MB`, `RX_VK_TEX_MAX_DIM`)
- **Dedicated images only at about 1 MiB and up, and only while memory is short.** An "every image dedicated" experiment
  at 2 MiB and up once crashed the console into safe mode, so this rule is fixed.
- **Textures don't age in pause and menu frames.** Opening the inventory no longer evicts the world's textures, which
  removed the unpause hitch. (`RX_VK_EVICT_PAUSE_AGE`)
- **Packed shader code freed** once a program is loaded: about 100–120 MB of heap. (`RX_VK_DROP_PACKED`)
- **Depth images never filled from game memory**, which never holds their contents. One 2400×2400 shadow map upload went
  from 36 ms to nothing. (`RX_VK_DEPTH_UPLOAD`)
- **Close after shader preparation.** The translation's heap is not given back, so a start that translated shaders
  closes cleanly instead of playing on with gigabytes missing. (`RX_VK_PS5_PREPARE_STAY=1` keeps playing)
- **Zero-filled data (.bss) kept under 176 MB**, with the check at the link. Above about 188 MB the console refuses
  to start the title, and on one firmware the refusal crashed the console's system process. Large tables live on the
  heap instead. (`PS5_BSS_LIMIT_MB`)
- **Pipelines of areas left behind let go** (2.0, `RX_VK_PIPE_AREAS=3`, `0` turns it off). A new area is recognised by a
  burst of new textures after a quiet load; the pipelines of the area three areas back are destroyed once the GPU is done
  with them, and the shader modules made again for them are let go after a minute unused (`RX_VK_PR_MODULES=0` keeps
  them). Heap growth per new area ~100–130 MB → ~24 MB over a 12-area session. (Idea: me!)
- **Smaller GPU imports** (2.0, `RX_VK_IMPORT_CHUNK_MB=2`). The game's memory handed to the GPU is imported in 2 MB
  pieces instead of 16: memory pinned by imports 2.0–3.1 GB → 1.2 GB, which is what ended the blurry-market textures.
- **Less heap churn** (2.0, `RX_VK_HEAP_KEEP`, `RX_VK_HEAP_KEEP2`). zstd contexts and shader-module buffers kept per
  thread, video frames' 3 MB buffers recycled, written-page lists and the skinned-draw list reused: about 4 GB less
  allocated and freed a session, and less memory stranded inside the heap.
- **Texture eviction that follows free memory** (2.0, `RX_VK_EVICT_SLIDE`): how long unused textures are kept slides with
  free memory, capped at 64 textures / 64 MB a pass, which halved the long frames of a 180° turn.
- **Kept-ready pipelines let go under pressure** (2.0, `RX_VK_KEPT_READY_PRESSURE_MB`) and rebuilt on a worker later.
- **More texture room on the base console** (3.2.0, Longshot Oberon in-house, measured over logged PS5 runs). Textures may be
  up to 1536 texels (`RX_VK_TEX_MAX_DIM=1536`, full-size 1365×1365 terrain arrays), the texture budget is 1536 MB
  (`RX_VK_VRAM_MB`) inside a 3072 MB render pool (`HOS_PS5_RENDER_MB`), compaction starts at 384 MB
  (`RX_VK_COMPACT_MB`), cold store aims for 1024 MB free (`HOS_PS5_SWAP_WANT_MB`, so nearby textures stay in memory
  during turns) and kept-ready pipelines are let go only under 960 MB (`RX_VK_KEPT_READY_PRESSURE_MB`).
- **Longshot 4.1 memory and texture work** (3.2.0, ported from Longshot v4.1.0 / nightly-1356, as also carried by
  ProjectReLink v0.7.9.5): SIEVE texture eviction (#2810, `RX_VK_EVICT_SIEVE`), a disk cache of ASTC alpha kinds and
  shared ASTC hashing (#3259, `cache/longshot_astc_kinds.bin`), dead GPU-import reclamation (#3438, `RX_VK_DEAD_IMPORTS`),
  overlapping memory-pool lookup and tracking (#3435) and merged readback refreshes (#3494).
- **Built-in defaults** (2.0). The tested memory and performance values are set in the title itself, after
  `longshot_env.txt` is read and never over a line in it.

### GPU: RADV on Oberon

- **Mesh shaders as compute** (`RX_VK_FORCE_MESH_FALLBACK=1`, `RX_VK_FB_MULTI=1`). PS5_Mesa describes every PS5 GPU as
  GFX10.3, but the base console has GFX10.1-style primitive shaders and no mesh shaders, so the native task/mesh path
  hangs the GPU on the first 3D frame. Task and mesh programs run as compute shaders instead. A GPU-side gate draws their
  indirect draws record by record, which brings back the GPU-culled foliage.
- **The driver's NGG geometry path off** (`RADV_DEBUG=nongg`, set on every PS5; `HOS_PS5_NGG=1` keeps it). It is the
  same mismatch: with NGG on, long passes of lit draws stalled the GPU (the Kakariko gate, the night market's pine tree)
  until the console killed the title. Off, the hang was gone and the frame rate was unchanged.
- **GPU-hang watchdog.** After 3 seconds without a finished submission the title ends itself, with a GPU state dump in
  the log. (`RX_VK_GPU_HANG_SEC=3`). This also helps by not letting the console hard crash during any GPU hangs which
  could cause irreversible system corruption (reported by a tester on the early PS5_Hookshot - a crash caused a system restore)
- **Camera-turn textures, low resolution first** (2.0, `RX_VK_TEX_FIRST_SMALL_MB=24`). Past 24 MB of new textures in one
  frame, the rest are made at 256 texels and made again at their own size once the camera settles, largest on screen
  first. Real hitches dropped by about a third.
- **The exposure meter always read on time** (2.0, `RX_VK_METER_WAIT`). With late readbacks on, the meter's result could
  be a frame old and lit surfaces (water, glass under Navi's light) flashed in long sessions.
- **Reflection cubes redrawn in rounds** (2.0, `RX_VK_CUBEMAP_ROUNDS`): the two alternating cubes no longer go stale out
  of step, which made daytime water flash.
- **Async compute frame generation** (3.1.0, `RX_VK_FG_ASYNC=1`, `AC1`, Longshot Oberon in-house). Runs AMD FSR 3.1
  frame interpolation on the PS5's dedicated async compute queue (queue family 1) alongside graphics (queue family 0),
  taking ~3–4.5 ms/frame off the graphics queue with zero late frames.
- **FSR 3.1 reactive mask for water & effects** (3.1.0, `RX_VK_REACTIVE` / live menu toggle, Longshot Oberon in-house).
  Generates a reactive mask for water bodies, ripples, rain, smoke, fire and sparks so FSR 3.1 keeps them crisp without
  sizzling distant terrain.
- **PS5-safe in-game settings menu & live controls** (3.1.0, Longshot Oberon in-house on top of upstream Longshot's menu).
  Opened via `Touchpad + Options`, hides PC-only and OOM/softlock-prone options, and adds live PS5 controls for Render
  scale (`1.00–0.35` in `0.05` steps), Sharpness, Reactive mask, Frame generation (`Off` / `2x`), and Game frame rate cap
  (`30 fps` / `Unlocked`), plus restart-time Output resolution that switches the PS5 HDMI display mode automatically.
- **60 fps Load / Save / Autosave pickers & start-menu occlusion guard** (3.1.0, `MC1/G8` + `OCM1`, Longshot Oberon
  in-house). Runs the save/load/autosave pickers at native 60 fps under `HOS_MENU_60=1` and keeps occlusion queries armed
  across start-menu exits so world geometry never briefly unloads.
- **Refreshed console PGO profile** (3.1.0, `ps5/profiles/vk.profdata`, Longshot Oberon in-house). Re-recorded on a base
  PS5 for 3.1.0; updated profile-generation steps are in [PGO_AND_THINLTO.md](PGO_AND_THINLTO.md).
- **Lon Lon Ranch grass kept** (3.2.0, `LL1`, Longshot Oberon in-house). The mesh fallback's record buffer is 96 MB
  instead of 64: dense grass filled it in the colour pass, so blades drawn in depth were dropped in colour and showed
  the sky (white clumps in Epona's cutscene). Only the fallback programs are translated again; the rest of a prepared
  cache stays (`ps5/shader_stamp_pin.txt`).
- **Characters wait for their pipeline** (3.2.0, `RX_VK_CHAR_PIPE_SKIP=0`, Longshot Oberon in-house): a skinned draw is
  no longer skipped while its shader compiles, which flashed Link white/cyan on entering water. Plus a missing compute
  barrier in the mesh-fallback indirect conversion.

### CPU: the replay and the game's threads

- **Native thread-local storage** for the runtime and the renderer. The SDK's compiler wrapper emulates TLS, which made
  every access a library call. With native TLS each access is one load. It needed its own linker layout, because the
  console's loader rejects 64-byte TLS alignment. (`PS5_NATIVE_TLS`)
- **Renderer profile-guided optimisation for the console** (`PS5_VK_PGO`). A counting build writes its profile on the
  console (`host/pgo_rt.c`), and the release build is optimised with it: replay 11.2–11.6 → 10.7 µs a draw. The profile
  ships in `ps5/profiles/vk.profdata`.
- **ThinLTO for the renderer** (`PS5_VK_LTO=thin`): 10.7 → 10.1 µs a draw, and 26.7 → 28.7 fps at 2,500–2,999 draws.
- **The 680 hottest game functions at -O2** (Longshot's hot list), split into eight pieces so they compile in parallel.
- **Native floating point for the game's code** (2.0, `RX_FP_NATIVE=1` at build time, `nx2/fp_native.py`): the lifted
  code's floats are the host's, without the FPSR bookkeeping the game never reads. The game's CPU stopped setting the
  frame rate.
- **The game's hot code built with the console profile too** (2.0, `PS5_PGO`): one recording on the console serves the
  game's hot chunks and the renderer (`ps5/profiles/vk.profdata`).
- **Crash guards in the game's actor jobs** (2.0, `nx2/oot_patches.py`): empty entries in the actor job lists are skipped
  instead of followed, which ended a crash on entering busy areas without slowing the game's threads.
- **Locked 30, paced like a console** (`HOS_PERF_30`). The game steps exactly 1/30 s each frame, and the PS5's
  video output shows each frame for two vblanks through PS5_Mesa's flip-rate call. Movies keep their own rate.
- **Leaner replay** (3.2.0, ported from Longshot v4.1.0 / nightly-1356): lean descriptor pushes and bulk push-constant
  stores (#3048, #3328), a fast texture B-tree lookup (#3001), occlusion reports listed at submit time (#3493) and
  retired render targets cleaned up by the recorder (#3328).
- **Adult Lost Woods sound crash** (3.2.0, Longshot #3474, `HOS_SOUND_QUEUE_LOCK`): the game's sound-stop queue is
  locked, so bursts of stopped sounds no longer corrupt its free list.
- **Quiet log** (`HOS_KLOG=0`): only errors and crash lines go out.
- **Game-file dump for data research** (`HOS_FS_DUMP`). It made the shadow and saturation mods possible.

### Picture, sound and DualSense

- **The sky fix.** New half-screen depth images start at "far" (1.0) instead of 0.0, so the Hyrule Field clouds no longer
  drop out for single frames and  they no longer flash.
- **Depth-comparison dummy.** Empty shadow-map slots read as lit, not black: correct shading where the game binds none.
- **Native 5.1 surround sound** (3.1.0, by [@mtp-24](https://github.com/mtp-24)). Opens the PS5's 8-channel `sceAudioOut`
  port when 5.1 is selected (`Speaker layout` in the in-game menu or `HOS_AUDIO_CHANNELS=6`), with automatic downmix to
  stereo if the console refuses the 8-channel port or Stereo is chosen.
- **DualSense gyro for motion controls** (3.1.0, ported from [@morpheus302](https://github.com/morpheus302)'s
  [PS5_Grapnel](https://github.com/morpheus302/PS5_Grapnel/blob/v0.2.1/host/posix/hos_sdl_ps5.c)). Slingshot and bow
  motion aiming via `hos_sdl_pad_has_sensor`, `hos_sdl_pad_sensor_enable` and `hos_sdl_pad_sensor` on
  `scePadSetMotionSensorState` (`HOS_PS5_MOTION=0` turns it off).
- **DualSense microphone for the ocarina** (3.1.0, ported from [@morpheus302](https://github.com/morpheus302)'s
  [PS5_Grapnel](https://github.com/morpheus302/PS5_Grapnel/blob/v0.2.1/host/posix/ps5_mic.h), using
  [@mihawk-99](https://github.com/mihawk-99)'s `PS5_RetroArch` method). `hos_sdl_mic_*` on `sceAudioIn` (player 1's port,
  background capture thread, mute and silence states honoured, toggled from Audio → Microphone). Your voice never leaves
  the console.
- **Cutscenes follow their movie** (3.2.0, `MS1`, `HOS_MOVIE_SYNC`, Longshot Oberon in-house; reported by
  [@thisisdeta](https://github.com/thisisdeta), #24). When the AV1 decoder drops pictures to keep up, the cutscene's frame
  count now follows the picture on screen and reaches the movie's last frame, so the ending goes on to "The End" and the
  Ganondorf cutscene stays in step. `HOS_MOVIE_SYNC=0` turns it off.
- **Gyro aiming, Longshot's decomposition** (3.2.0, Longshot #2558): heading and tilt are taken apart and filtered
  (`HOS_MOTION_TAU`), so aiming no longer drifts diagonal.
- **Black props fixed.** The shader translator's guest page table now starts at the PS5 heap's address (16 GB), so the
  black boxes and props and the missing grass are gone.

### The builder

- `build.sh` and the bundled `deps/`. A self-contained clang/lld 18, Python 3.12 with the build's packages, and every
  PS5 library prebuilt, so a build needs nothing from the PC but bash and coreutils.
- It can check the game file (title, update and the hash of every file it reads; skipped by default since 3.0, see
  [What you need](#what-you-need)) and lifts the game with Longshot's hot list. It makes the shader list and
  the PS5 button prompts from the game's own files, builds with the console profile and ThinLTO, and lays out the title
  with the shipped settings and mods.
- Checked against the development build: from the same `.nup`, the builder produces identical game code, an identical
  shader list and identical prompts.
- **`build.cmd`, the Windows builder** (2.0): the same steps in Python (`ps5/win_build.py`, `ps5/tools/link.py`) with the
  Windows tools in `deps/windows/`. Builds are reproducible: source paths are relative to the tree, `__FILE__` is mapped,
  so Windows and Linux builds from the same zip make a byte-identical `eboot.bin` (checked, every one of the 502 objects).
- **A faster start with the shaders ready** (3.2.0, by [@feliperugai](https://github.com/feliperugai), #26). The
  pipeline notes are read with positioned reads instead of ~117,000 seeks, and the bar moves on these starts:
  "Loading pipelines" 24 s at 0% → 12.7 s.
- **macOS builder** (3.2.0, by [@yimengfan](https://github.com/yimengfan), #28; untested by me). `build.sh` runs on
  Apple Silicon macOS with Homebrew's LLVM/LLD; see [Build on macOS](#build-on-macos).
- **The game file found for you** (2.0): the `.nup` beside `build.sh` / `build.cmd` when none is named, and on the
  console `oot.nup` in the title folder itself, besides PS5_Lichii's folders and `HOS_PS5_NUP`.

---

## My own manual fixes and tests

Everything here was found and confirmed by me playing on a base PS5 with a kernel log (klog) running: more than 150 logged runs.
Each change was TESTED AND FIXED on its own, with a backup and an off switch, and the logs are the evidence.

| Problem | What was seen | Cause | Fix |
|---|---|---|---|
| GPU hang on the first 3D frame | Black screen, console GPU reset | Native mesh shaders on a GPU without them (see above) | Mesh programs as compute (`RX_VK_FORCE_MESH_FALLBACK`) |
| Out of memory at the first area change | Opening the door to Kokiri Forest: free memory hit 5 MB, GPU protection fault, the system UI restarted | 7–8 GB of game memory plus the driver's buffers plus textures over 12 GB | Memory guard, zero reclaim, texture reserve, compaction with 16 MB image blocks |
| Whole-console crash | The console restarted | `RX_VK_TEX_MAX_DIM=2048` | 1024-texel cap held in code |
| Console into safe mode | Needed a system reinstall | Every image of 2 MiB and up given dedicated memory | ~1 MiB rule, only while memory is short |
| Black props, black boxes, missing grass | All over the world | Every pointer the shaders loaded from a game pool read 0: the translator's page table covered 64 GB and 508 GB, the PS5 heap is at 16 GB | Page table window at the heap's address (found by translating the programs offline and reading their SPIR-V) |
| Voices missing | Narration and voice lines silent | Romfs paths with `//` | Longshot #1346 |
| Title refused to start, console system process crashed | "Not enough flexible memory to load executable" | .bss over the console's flexible memory | Tables to the heap, 176 MB check at the link |
| Clouds flashing in Hyrule Field | Clouds gone for single frames | Recreated half-size depth images started at 0.0, so the clouds failed their depth test | The sky fix (see above). It took 30+ test runs: every other rule tried either whitened the world or broke after the Temple of Time |
| White world frames | Single white frames, worst in the market | An experimental second read of the game's render conditions | That experiment switched off for good |
| Temple of Time light rays flashing | The rays flickered | An exposure-meter reading that came back zero reused a stale result | That hold switched off |
| GPU hang on lit draws | Freeze, then the title killed: the Kakariko gate route and the night market's pine tree | RADV's NGG geometry path on GC 10.1.3 | NGG off. Ruled out on the way, one run each: resolution, the breakable crates, cold store, VRAM compaction, texture eviction, the light-list loop, memory, occlusion queries, draw state, vertex data, any single program, shader loops, primitive binning |
| The game stops before "The End" (3.2.0) | After the credits, adult Link alone in an empty scene; the Ganondorf cutscene out of step (#24, @thisisdeta) | The movie decoder dropped 102 of the last movie's 7,343 pictures to keep up, the cutscene's 7,343-frame timeline never caught up and never reached its last frame | The cutscene's frame count follows the picture shown (`MS1`) |
| White grass in Epona's cutscene at Lon Lon Ranch (3.2.0) | White/cyan clumps where grass should be | The mesh fallback's 64 MB record buffer filled in the colour pass of dense grass: blades written to depth were dropped in colour and the sky showed through | 96 MB buffer, only the fallback shaders translated again (`LL1`). Ruled out first: depth bias, LOD, foliage, mods, culling and barrier switches |
| A wall lighting up as you approach | One building lit far too bright | The lit shaders' local-light list held up to ~24,000 lights a cell | First held by `RX_VK_LIGHT_CAP`, which made water flash in long sessions; no longer seen with the later fixes, the cap off (`0`) |
| Camera-turn hitches | 30–100 ms frames when turning | Hundreds of textures uploaded in one frame | Layer-batched uploads, ASTC read in place (2.6 GB not copied a session), the upload budget, the ASTC decoder with LDS scratch |
| Unpause hitch | A stall after the inventory | Textures evicted as "unused" during the pause | Pause frames don't age textures |
| Docked 1080p in the market | Two memory emergencies | 130–450 MB more for the renderer at 1080p | Ships in the handheld profile at 1080p output; 1440p tested too (another ~500 MB) |
| Slow frames from the present | ~3 ms waiting on the present's copy | A submission of its own | The present's copy merged into the frame's last submission |
| Crash entering Castle Town | A crash on the area's entry, in the game's actor jobs | An empty entry in an actor job list, followed | Empty entries skipped (2.0, the crash guards) |
| Water and glass flashing in long sessions | A light flash on reflective surfaces, also lit by Navi | The exposure meter's readback read a frame late | The meter always waits (2.0) |
| Daytime water flashing | Water flashed on some turns | The two alternating reflection cubes stale out of step | Cube faces redrawn in rounds (2.0) |
| Blurry market textures | Thousands of textures made small a session | 2–3 GB of game memory pinned by GPU imports | 2 MB import pieces (2.0): 2 a session |
| Heap growing with every area | ~100–130 MB more per new area | Pipelines and shader modules of every area visited kept | Areas left behind let go (2.0) |
| Neighbouring-area preload loop | A reload loop at the Gerudo Valley gate | The preloaded neighbour's choice flickering | Longshot #1814 / #1870 and ReLink's "hold only a flip back" rule |

Also measured and dropped, so nobody has to try them again: keeping textures longer (no gain), tiered texture shrinking
(memory emergencies), a CPU core mask (9% slower), a descriptor fast path (not worth it).

---

## Build from source

The [release zip](#build-the-title) is this repository plus `deps/`. To build from a clone instead:

```bash
git clone https://github.com/rimidalv333/longshot-oberon.git
cd longshot-oberon
# take deps/ from the release zip of the same version (it holds the Linux and the Windows tools):
unzip -q ../longshot-oberon-3.2.0.zip 'longshot_oberon/deps/*' -d /tmp/lo && mv /tmp/lo/longshot_oberon/deps .
bash build.sh /path/to/oot.nup    # or, on Windows, build.cmd
```

What `build.sh` runs, step by step, if you want to do it by hand (from the repository root, with
`deps/llvm/bin` and `deps/python/bin` first in `PATH`):

```bash
ulimit -s unlimited
export PS5_CLANG=$PWD/deps/llvm/bin/clang LLVM_CONFIG=$PWD/deps/llvm/bin/llvm-config \
       PS5_PAYLOAD_SDK=$PWD/deps/ps5-payload-sdk PS5_VULKAN=$PWD/deps/PS5_Vulkan \
       PS5_MIHAWKGEN=$PWD/deps/PS5_MihawkGen PS5_DEPS=$PWD/deps
# 1. the game's program out of the .nup, lifted to C with Longshot's hot list
python3 -I nx2/nup.py oot.nup --only exefs --extract work/game
OOT_WORK=$PWD/work/lift A64_HOT_FUNCS=$PWD/ps5/profiles/hot_funcs_longshot_v3.txt A64_HOT_CHUNK=1 \
  python3 -I -X utf8 nx2/lift.py --standalone --write --exefs work/game/exefs --work work/lift
python3 -I nx2/split_hot.py work/lift/sa/gen
# 2. the shader list and the button prompts, from the game's files
python3 -I nx2/nup.py oot.nup --only romfs --extract work/rx \
  --romfs-parts "Shader/,Layout2Shader/,Lib/,Movie/Ndve/,Effect/,Pack/ZsDic.pack.zs,System/Resource/,UI/Layout2Archive/,Font2/"
python3 -I nx2/shader_census.py work/rx/romfs --out longshot_shaders.bin
python3 -I nx2/prompt_assets.py --romfs work/rx/romfs --out prompts
# 3. compile and link: native floats for the game's code, the console profile and ThinLTO
RX_FP_NATIVE=1 PS5_PGO=$PWD/ps5/profiles/vk.profdata PS5_VK_PGO=$PWD/ps5/profiles/vk.profdata PS5_VK_LTO=thin \
  python3 -I ps5/build.py --jobs 4
```

Then copy `longshot_shaders.bin`, `prompts/` and the contents of `title/` into `dist/PPSA93339/`.

**Where things are**

| Path | What |
|---|---|
| `host/` | The runtime that stands in for the Switch's OS and SDK; `host/ps5/` is the PS5 layer (memory guard, swap file, romfs from the `.nup`) |
| `gpu/vk/` | The Vulkan renderer and Eden's shader recompiler |
| `nx2/`, `third_party/a64-kit/` | The lifter, the patches applied to the lifted game, the `.nup` reader, the shader list and prompt tools |
| `ps5/` | The PS5 build (`build.py`), link (`tools/link.sh`; `tools/link.py` on Windows), the Windows builder's steps (`win_build.py`), title metadata and icon (`sce_sys/`), the console profile and hot list (`profiles/`) |
| `build.sh`, `build.cmd` | The builders, Linux/WSL and Windows, from the same release folder |
| `title/` | The settings and mods that ship in the title folder |

**Rules for changes**
- Don't change the *stamped* files (`gpu/vk/vk_shader.cpp`, `vk_bank.cpp`, `vk_state.h`, `gpu/vk/eden/`, `sirit/`,
  `compat/`) unless you mean to. Any change to them makes every console translate all its shaders again. (THIS CAN TAKE 1.5H AGAIN)
  The build prints the stamp.
- Nothing that raises memory use goes in without a guard that backs off under the texture reserve.

---

## Credits

**This port** by [vladimir (rimidalv333)](https://github.com/rimidalv333) - developed with the help of Claude (Anthropic) & Neon (Gemini).

**Upstream and the projects ported from**

| Project | By | What was taken and how it was used |
|---|---|---|
| [Longshot](https://git.magicbean.dev/MagicBeanDev/Longshot) | MagicBeanDev and contributors | The base: renderer, runtime and lifter, merged at v3.0.0-rc.4 (`53f96d78`). Ported by hand since, through rc.6–rc.8, v3.0.0, v3.1, v3.2.0 and the nightlies up to nightly-805: #341, #391, #446, #472, #637, #903, #910, #923, #924, #936, #943, #952, #977, #1031, #1091, #1150, #1158, #1162, #1167, #1188, #1209, #1220, #1222, #1235, #1241–#1244, #1248, #1250, #1251, #1255, #1256, #1346, #1402, #1418, #1422, #1462, #1478, #1484, #1553, #1555, #1564, #1594, #1603, #1617, #1632, #1635, #1662, #1663, #1683, #1763, #1781, #1814, #1828, #1844, #1866, #1870, #2015, #2194, #2258, #2343, #2366; in 2.0: the exact ASTC decoder (#2314), the heap retry handing a full model heap's build to its parent (#2452), the static shadow map at reduced size (#1367, 75% on the PS5), command recordings handed over instead of copied (#1780), replay progress from the last timeline read (#1994), the background-bank throttle (#1642, included, off by default), and BC1 for finer opaque ASTC after #521's approach; in 3.2.0, from v4.1.0 / nightly-1356: #2558, #2810, #3001, #3048, #3259, #3328, #3435, #3438, #3474, #3493, #3494. Also its hot-function list, its button-prompt generator, and its Steam Deck findings (late readbacks, #238) |
| [Hookshot](https://git.notrexed.dev/Hookshot/Hookshot) | NotRexed and contributors | Longshot's own upstream; the a64-kit lifter and runtime (TOTKPort). The OptimizeChangeBank heap retry (`55d68e8cd6`, `65c1998222`) |
| [PS5_Hookshot](https://github.com/mihawk-99/PS5_Hookshot) | Mihawk-99 | The starting point: the first PS5 Hookshot release (`ps5-v0.1.0-beta.2`) and its PS5 build and link |
| [PS5_Longshot](https://github.com/heydemoura/PS5_Longshot) | heydemoura and contributors; mutex index idea by iaminto (ProsperoHookshot) | Mutex index lookup (PR #75, `HOS_MUTEX_IX` in `host/nn_os_sync.c`, after iaminto's ProsperoHookshot `3ed454af`) |
| [PS5_Grapnel](https://github.com/morpheus302/PS5_Grapnel/tree/v0.2.1) | [@morpheus302](https://github.com/morpheus302); mic `sceAudioIn` method by [@mihawk-99](https://github.com/mihawk-99) (`PS5_RetroArch`) | DualSense gyro motion controls (`hos_sdl_pad_has_sensor`, `hos_sdl_pad_sensor_enable`, `hos_sdl_pad_sensor` via `scePadSetMotionSensorState`, `host/posix/hos_sdl_ps5.c`) and DualSense microphone (`hos_sdl_mic_*` via `sceAudioIn`, `host/posix/ps5_mic.h`) |
| macOS builder | [@yimengfan](https://github.com/yimengfan) | `build.sh` on Apple Silicon macOS: Homebrew LLVM/LLD, BSD tools, per-platform helper rebuilds (#28) |
| Start-up loading | [@feliperugai](https://github.com/feliperugai) | Positioned reads of the pipeline notes and a moving bar on starts with the shaders ready (#26) |
| 5.1 surround audio (PS5) | [@mtp-24](https://github.com/mtp-24) | Native 5.1 surround sound on PS5 (`sceAudioOut` 8-channel port with stereo fold-down fallback) |
| [PS5_Vulkan](https://github.com/mihawk-99/PS5_Vulkan) | Mihawk-99, BlackBearReloaded | The Vulkan bring-up on the PS5: the RADV link recipe, the clang wrapper, the title converter, `libc.prx` |
| [PS5_Mesa](https://github.com/mihawk-99/PS5_Mesa) | Mihawk-99, on Mesa | RADV, Mesa's Vulkan driver, built for the console (`0f86253`) |
| [PS5_MihawkGen](https://github.com/mihawk-99/PS5_MihawkGen) | Mihawk-99 | Frame generation, compiled in with its trained network |
| [PS5 payload SDK](https://github.com/ps5-payload-dev/sdk) | John Törnblom; fork by Aleksei Kulaev | The platform layer the title is compiled and linked with |
| [ProjectReLink](https://github.com/pixl27/ProjectReLink) | pixl27 | Water-volume draws (`3af2a28`), pipelines by program (`e894874`), sync table (`b63c02a`), memory freed off the render thread (`4decf67`), retired pools (`d2c3497`), shared fallback buffers (`da8b11b`), native floating point in the lifter (`0a05c24`), upscaler sharpening before the HUD (0.7.9.3), the neighbouring-area rule (0.7.9.4), the parallel-snapshot idea (#102); 0.7.9.5 as the reference for the Longshot 4.1 ports in 3.2.0 |
| [HeyListen](https://github.com/Sacrappy/HeyListen) | Sacrappy | Texel copies without the virtual core (0.4.1), the exposure-meter fix (`33873659`, from Hookshot `53eb0441` by pixl27), kept descriptor pools (`6ed31109`) |
| [Rekarina](https://git.rekarina.dev/rekarina/rekarina) | Rekarina | Ideas only: reading the light-injection uniforms in place, early light results |
| [totk-pc-recomp](https://github.com/valentderah/totk-pc-recomp) | valentderah | Through Hookshot: the virtual cores' design and the host zstd decoder |

**Libraries and tools**

| What | License | Used for |
|---|---|---|
| Eden / suyu / yuzu shader recompiler, sirit | GPL-2.0+/GPL-3.0+ | Translating the game's shaders to SPIR-V |
| suyu's AArch64 → C translator | GPL | The lifter's instruction translation |
| AMD FidelityFX SDK (FSR 3.1), FSR API headers | MIT | The upscaler and anti-aliasing |
| Dear ImGui | MIT | The in-game menu, FPS counter, start screen |
| Libertinus fonts | OFL 1.1 | The overlays' fallback font |
| Kenney Input Prompts | CC0 | The PS5, Xbox, Steam Deck and keyboard button prompts |
| libopus 1.5.2 | BSD-3-Clause | The game's Opus audio |
| zstd 1.5.7, zbic (Atmosphere-NX's ZBIC zstd) | BSD / GPLv2 | Game data and module decompression |
| FFmpeg, dav1d | LGPL-2.1+ / BSD-2-Clause | The game's AV1 movies |
| Vulkan-Headers, SPIRV-Headers, VulkanMemoryAllocator | Apache-2.0 / MIT | Building the renderer |
| Intel XeSS headers, libretro CRT shaders | MIT / per file | Carried from Longshot (not used on PS5) |
| LLVM/Clang 18.1.8 (Linux and Windows releases) | Apache-2.0 WITH LLVM-exception | The bundled compiler and linker |
| llvm-mingw, zlib 1.3.1 | Apache-2.0 WITH LLVM-exception / zlib | Building `a64emit.dll`, `zbic.dll` and `ps5-native-tool.exe` for the Windows builder |
| CPython 3.12 for Linux and Windows (python-build-standalone), capstone, unicorn, numpy, lz4, zstandard, fontTools, Pillow, astc-encoder-py, texture2ddecoder | Various (in `deps/python`) | The build's tools |

Every vendored component's provenance and license text is beside it: `third_party/*/PROVENANCE.md`,
`gpu/PROVENANCE.md`, `host/PROVENANCE.md`, and `deps/SOURCES.txt` in the release.

**Banner:** Oberon die photography by Fritzchens Fritz
([Tom's Hardware](https://www.tomshardware.com/news/amd-oberon-playstation-5-soc-die-says-cheese-to-the-camera)), with
Longshot's icon.

This project contains no game code or data and is not affiliated with Nintendo or Sony. Build only from a game you own.

---

## License

Longshot Oberon is free software, licensed under the **GNU General Public License v3.0**, as Longshot and Hookshot are.
See [`LICENSE`](LICENSE). You may copy, change and share it under the GPL's terms. Anything you distribute that is built
from it must carry its source under the same license. Third-party components keep their own licenses, listed in
[Credits](#credits) and beside each component.
