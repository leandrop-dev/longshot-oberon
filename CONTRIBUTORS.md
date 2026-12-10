# Contributors

People who reported, suggested or contributed changes to Longshot Oberon, by release. The upstream projects this port
builds on are credited in the README.

## 3.2.0

| Contributor | Contribution |
| --- | --- |
| [@yimengfan](https://github.com/yimengfan) | Native macOS (Apple Silicon) build support for `build.sh`: Homebrew LLVM/LLD toolchain, BSD tool spellings, `zbic.so` / `liba64emit.so` rebuilt when the shipped Linux ones cannot load (#28) |
| [@feliperugai](https://github.com/feliperugai) | Faster start with the shaders already prepared: positioned reads of the pipeline notes and a moving loading bar ("Loading pipelines" 24 s at 0% → 12.7 s, #26) |
| [@thisisdeta](https://github.com/thisisdeta) | Reported the game freezing in the final cutscene instead of reaching "The End" (#24) |

## 3.1.0

| Contributor | Contribution |
| --- | --- |
| [@mtp-24](https://github.com/mtp-24) | Native 5.1 surround sound output on PS5 (`sceAudioOut` 8-channel port with stereo fold-down fallback) |
| [@morpheus302](https://github.com/morpheus302) | DualSense gyro motion controls (`hos_sdl_pad_has_sensor`, `hos_sdl_pad_sensor_enable`, `hos_sdl_pad_sensor` via `scePadSetMotionSensorState`) and DualSense microphone for the ocarina (`hos_sdl_mic_*` on `sceAudioIn`), ported from [PS5_Grapnel v0.2.1](https://github.com/morpheus302/PS5_Grapnel/tree/v0.2.1) |
| [@mihawk-99](https://github.com/mihawk-99) | `sceAudioIn` DualSense microphone capture method (`PS5_RetroArch`), used by `host/ps5/ps5_mic.h` |

## 3.0.1

| Contributor | Contribution |
| --- | --- |
| [@feliperugai](https://github.com/feliperugai) | Fix for Skip title screen pressing A after the save loaded (PR #17) |
| [@gaoxianglyx](https://github.com/gaoxianglyx) | Reported saves stuck on "Saving..." when imported with another owner or read-only (#16) |
| [@norweeg1](https://github.com/norweeg1) | Reported the Linux/WSL build failing with "comm: file 1 is not in sorted order" (#13) |
| [@TheMetallian666](https://github.com/TheMetallian666) | Credited for the reactive mask turned on in every profile (`RX_VK_REACTIVE=1`): rain and effects kept with FSR 3.1 |
