/* PS5: host/hos_sdl.h on the console instead of SDL. The window is the console's one display (VK_KHR_display, as
   PS5_VulkanTemplate's titles make it: skills/ps5-homebrew/references/vulkan-on-radv.md), the controller is the
   DualSense of the user who started the title (scePad, host/ps5/platform.c), and the sound is the system user's main
   port (sceAudioOut, 48 kHz stereo 16-bit). Everything that reads these (host/posix/display_sdl.c, host/pad_sdl.c,
   win32_posix.c's waveOut) is the Linux build's, unchanged. No keyboard or mouse on the console here.
   (Longshot Oberon, 2026-12-06) The DualSense's microphone (host/ps5/ps5_mic.h, PS5_Grapnel's, through sceAudioIn: the
   ocarina by voice; HOS_PS5_MIC=0 off) and its motion sensors (host/ps5/platform.c: motion aiming; HOS_PS5_MOTION=0 off),
   both under the menu's own rows (Microphone, Motion controls), as SDL's are on a PC.

   HOS_PS5_DISPLAY=<width>x<height>: the display mode (3840x2160, 2560x1440 or 1920x1080; default 1920x1080, the size
   the renderer's default output 2048x1152 is closest to). The 59.94 Hz mode of that size is taken: the game paces to
   60. */
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../hos.h"
#include "../hos_sdl.h"
#include "../options_path.h"
#include "platform.h"

PFN_vkVoidFunction vk_icdGetInstanceProcAddr(VkInstance instance, const char *name);   /* (RADV, linked in) */

int hos_sdl_load(void) { return 3; }   /* (SDL3's numbering for everything below) */
static void mic_start(void);
int hos_sdl_init(uint32_t subsystems) {
    static int pads;
    if ((subsystems & HOS_SDL_GAMEPAD) && !pads) pads = 1, pad_open(), mic_start();   /* (the microphone's port made early) */
    return 1;
}
void hos_sdl_hint(const char *name, const char *value) { (void)name, (void)value; }
static const char *last_error;   /* (the microphone's last refusal) */
const char *hos_sdl_error(void) { return last_error ? last_error : "not on the console"; }
void hos_sdl_identity(const char *name, const char *app_id) { (void)name, (void)app_id; }

/* ---- the display ---- */
static int mode_w = 1920, mode_h = 1080, mode_mhz = 59940;
static void mode_wanted(void) {
    static int done;
    if (done) return;
    done = 1;
    const char *e = getenv("HOS_PS5_DISPLAY");
    int w = 0, h = 0;
    if (e && sscanf(e, "%dx%d", &w, &h) == 2 && w > 0 && h > 0) {
        mode_w = w, mode_h = h;
        return;
    }
    /* (2026-12-07) Without HOS_PS5_DISPLAY, follow HOS_OUTPUT_RES or longshot_options.ini's output_res= so changing
       Output resolution from the in-game menu (e.g. 2560x1440) switches the PS5 display mode on next start too. */
    char text[80] = "";
    const char *oe = getenv("HOS_OUTPUT_RES");
    if (oe && *oe) {
        snprintf(text, sizeof text, "%s", oe);
    } else {
        FILE *f = fopen(hos_options_file(), "r");
        if (f) {
            char line[80];
            while (fgets(line, sizeof line, f))
                if (!strncmp(line, "output_res=", 11)) {
                    snprintf(text, sizeof text, "%s", line + 11);
                    text[strcspn(text, "\r\n")] = 0;
                }
            fclose(f);
        }
    }
    if (text[0] && sscanf(text, "%d%*[xX]%d", &w, &h) == 2 && w > 0 && h > 0) {
        if (w > 2560 || h > 1440) mode_w = 3840, mode_h = 2160;
        else if (w > 1920 || h > 1080) mode_w = 2560, mode_h = 1440;
        else mode_w = 1920, mode_h = 1080;
    }
}
static int window_token;
void *hos_sdl_window(const char *title, int width, int height) {
    (void)title, (void)width, (void)height;
    mode_wanted();
    return &window_token;
}
void hos_sdl_fullscreen(void *window, int on) { (void)window, (void)on; }
void hos_sdl_relative_mouse(void *window, int on) { (void)window, (void)on; }
int hos_sdl_desktop_size(int *width, int *height) {
    mode_wanted();
    *width = mode_w, *height = mode_h;
    return 1;
}
int hos_sdl_refresh_mhz(void *window) { (void)window; return mode_mhz; }
void hos_sdl_pixel_size(void *window, int *width, int *height) { (void)window; *width = mode_w, *height = mode_h; }
void hos_sdl_window_size(void *window, int *width, int *height) { (void)window; *width = mode_w, *height = mode_h; }
void hos_sdl_icon(void *window, const char *png) { (void)window, (void)png; }

/* The plane surface of the display mode of the wanted size, 59.94 Hz where the display offers it (the modes come
   largest first, each size's fastest first) */
int hos_sdl_vulkan_surface(void *window, void *instance_p, void *surface_out) {
    (void)window;
    mode_wanted();
    VkInstance instance = (VkInstance)instance_p;
#define GET(name) PFN_##name name = (PFN_##name)vk_icdGetInstanceProcAddr(instance, #name)
    GET(vkEnumeratePhysicalDevices);
    GET(vkGetPhysicalDeviceDisplayPropertiesKHR);
    GET(vkGetDisplayModePropertiesKHR);
    GET(vkCreateDisplayPlaneSurfaceKHR);
#undef GET
    if (!vkEnumeratePhysicalDevices || !vkGetPhysicalDeviceDisplayPropertiesKHR || !vkGetDisplayModePropertiesKHR ||
        !vkCreateDisplayPlaneSurfaceKHR) {
        hos_log("ps5: the instance has no VK_KHR_display");
        return 0;
    }
    uint32_t n = 1;
    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    if (vkEnumeratePhysicalDevices(instance, &n, &gpu) < 0 || !n) return 0;
    VkDisplayPropertiesKHR display;
    n = 1;
    if (vkGetPhysicalDeviceDisplayPropertiesKHR(gpu, &n, &display) < 0 || !n) {
        hos_log("ps5: no display");
        return 0;
    }
    VkDisplayModePropertiesKHR modes[16];
    n = 16;
    if (vkGetDisplayModePropertiesKHR(gpu, display.display, &n, modes) < 0 || !n) return 0;
    int pick = -1;
    for (uint32_t i = 0; i < n; i++) {
        const VkDisplayModeParametersKHR *p = &modes[i].parameters;
        hos_log("ps5: display mode %ux%u at %u mHz", p->visibleRegion.width, p->visibleRegion.height, p->refreshRate);
        if ((int)p->visibleRegion.width != mode_w || (int)p->visibleRegion.height != mode_h) continue;
        if (pick < 0 || (p->refreshRate < 61000 && modes[pick].parameters.refreshRate >= 61000)) pick = (int)i;
    }
    if (pick < 0) {
        hos_log("ps5: no %dx%d mode: the largest instead", mode_w, mode_h);
        pick = 0;
    }
    const VkDisplayModeParametersKHR *p = &modes[pick].parameters;
    mode_w = (int)p->visibleRegion.width, mode_h = (int)p->visibleRegion.height, mode_mhz = (int)p->refreshRate;
    VkDisplaySurfaceCreateInfoKHR ci = {VK_STRUCTURE_TYPE_DISPLAY_SURFACE_CREATE_INFO_KHR};
    ci.displayMode = modes[pick].displayMode;
    ci.planeIndex = 0;
    ci.transform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    ci.alphaMode = VK_DISPLAY_PLANE_ALPHA_OPAQUE_BIT_KHR;
    ci.globalAlpha = 1.0f;
    ci.imageExtent = p->visibleRegion;
    const VkResult r = vkCreateDisplayPlaneSurfaceKHR(instance, &ci, NULL, (VkSurfaceKHR *)surface_out);
    hos_log("ps5: display %dx%d at %d mHz: surface %d", mode_w, mode_h, mode_mhz, (int)r);
    return r == VK_SUCCESS;
}

/* ---- keyboard, mouse and events: none on the console ---- */
const uint8_t *hos_sdl_keys(int *count) {
    static const uint8_t none[512];
    *count = 512;
    return none;
}
uint32_t hos_sdl_mouse_buttons(void) { return 0; }
int hos_sdl_poll_event(HosSdlEvent *e) { (void)e; return 0; }
int hos_sdl_wait_event(HosSdlEvent *e, int timeout_ms) {
    (void)e;
    if (timeout_ms > 0) {
        struct timespec t = {timeout_ms / 1000, (long)(timeout_ms % 1000) * 1000000L};
        nanosleep(&t, NULL);
    }
    return 0;
}

/* ---- sound: the platform's thread asks for 256 frames at a time; the game's stream is pulled in its own format and
   brought to 48 kHz 16-bit: the 8-channel port as the game's channels are (its 5.1), or stereo, folded down from more.
   Auto asks the game for stereo (hos_sdl_audio_channels: the console cannot say what the TV or receiver takes); the
   Insert menu's Audio output 5.1 or HOS_AUDIO_CHANNELS=6 asks for 5.1 ---- */
static void (*audio_pull)(void *user, uint8_t *out, int len);
static void *audio_user;
static int audio_channels, audio_s16;
/* A stream of more than two channels is mixed down to the console's stereo out (ITU-R BS.775: L + 0.707 C + 0.707 Ls,
   the same for R; LFE left out). Taking channels 0 and 1 only dropped the centre, which carries the voices in a 5.1 mix
   (noted in heydemoura/PS5_Longshot #11). Channel order as SDL's: FL FR FC LFE BL BR [SL SR]. */
static inline float audio_sample(const uint8_t *buf, int i, int ch) {
    return audio_s16 ? ((const int16_t *)buf)[i * audio_channels + ch] * (1.0f / 32768.0f)
                     : ((const float *)buf)[i * audio_channels + ch];
}
static inline int16_t audio_s16_of(float v) {
    if (v != v) return 0;   /* (NaN: silence, not an undefined conversion) */
    v *= 32767.0f;
    return (int16_t)(v > 32767.0f ? 32767 : v < -32768.0f ? -32768 : v);
}
static void audio_fill(int16_t *frames, int count, void *user) {
    (void)user;
    static uint8_t buf[256 * 8 * 4];
    const int frame_bytes = audio_channels * (audio_s16 ? 2 : 4);
    if (count > 256) count = 256;
    audio_pull(audio_user, buf, count * frame_bytes);
    if (audio_port_channels() == 8) {
        /* (Longshot Oberon) The 8-channel port: the game's channels as they are, in SDL's order, which is the port's for 5.1
           (FL FR FC LFE BL BR); a stereo stream on the front pair; what the stream has not, silent. The console mixes it for
           the TV or receiver its Audio Output settings name */
        for (int i = 0; i < count; i++)
            for (int c = 0; c < 8; c++)
                frames[i * 8 + c] = c >= audio_channels ? 0
                                  : audio_s16 ? ((const int16_t *)buf)[i * audio_channels + c]
                                              : audio_s16_of(((const float *)buf)[i * audio_channels + c]);
        return;
    }
    if (audio_channels <= 2) {
        for (int i = 0; i < count; i++)
            for (int c = 0; c < 2; c++) {
                const int from = c < audio_channels ? c : 0;
                if (audio_s16) frames[i * 2 + c] = ((const int16_t *)buf)[i * audio_channels + from];
                else frames[i * 2 + c] = audio_s16_of(((const float *)buf)[i * audio_channels + from]);
            }
        return;
    }
    const float k = 0.70710678f;
    const int has_c = audio_channels >= 3, has_back = audio_channels >= 6, has_side = audio_channels >= 8;
    /* scaled by 1/(1+0.707): a full-scale front plus centre stays inside full scale; the surrounds are rarely loud at
       the same moment, and the clamp in audio_s16_of catches what's left (a full 1/(1+3*0.707) made voices 7.6 dB quieter) */
    const float norm = 1.0f / (1.0f + k);
    for (int i = 0; i < count; i++) {
        float l = audio_sample(buf, i, 0), r = audio_sample(buf, i, 1);
        if (has_c) { const float c = audio_sample(buf, i, 2) * k; l += c, r += c; }
        if (has_back) l += audio_sample(buf, i, 4) * k, r += audio_sample(buf, i, 5) * k;
        if (has_side) l += audio_sample(buf, i, 6) * k, r += audio_sample(buf, i, 7) * k;
        frames[i * 2] = audio_s16_of(l * norm), frames[i * 2 + 1] = audio_s16_of(r * norm);
    }
}
int hos_sdl_audio_open(int freq, int channels, int s16, void (*pull)(void *user, uint8_t *out, int len), void *user) {
    if (freq != 48000) hos_log("ps5: the game's sound is %d Hz, played as 48000", freq);
    if (channels < 1 || channels > 8) return 0;
    /* (Longshot Oberon) an output opened again (the game's sound reopens it) replaces the one playing: the port is the
       console's one main output. A new output the console refuses gives the old one back as it was, so a failed open
       leaves the working sound alone (nn_audio.c's output_probe_device counts on that) */
    const int was = audio_port_channels();
    void (*const was_pull)(void *, uint8_t *, int) = audio_pull;
    void *const was_user = audio_user;
    const int was_channels = audio_channels, was_s16 = audio_s16;
    if (was) audio_stop();
    audio_pull = pull, audio_user = user, audio_channels = channels, audio_s16 = s16;
    /* 5.1 from the game (the Insert menu's Audio output 5.1, or HOS_AUDIO_CHANNELS=6) asks for the 8-channel port; a port
       the console refuses is stereo, and the fold-down below plays the 5.1 on it. Only 5.1 goes to the 8-channel port as
       it is (its slots are 5.1's); another layout is folded to stereo */
    const int opened = audio_start_channels(audio_fill, NULL, channels == 6 ? 8 : 2);
    if (opened) {
        hos_log("ps5: sound: %d channels from the game on the console's %s output", channels, opened == 8 ? "8-channel (5.1)" : "stereo");
        return 1;
    }
    if (was) {
        audio_pull = was_pull, audio_user = was_user, audio_channels = was_channels, audio_s16 = was_s16;
        if (!audio_start_channels(audio_fill, NULL, was))
            hos_log("ps5: sound: the new output was refused and the old one did not open again");
    }
    return 0;
}
int hos_sdl_audio_channels(void) { return 2; }

/* ---- (2026-12-06) the microphone: player 1's DualSense's, through sceAudioIn (host/ps5/ps5_mic.h, after PS5_Grapnel v0.2.1's
   host/posix/hos_sdl_ps5.c). The list has one microphone, "DualSense microphone", while player 1's controller is there; the
   default (id 0) is the same one. Whether the game listens is its own: the menu's Microphone row and the ocarina's mode
   (host/nn_audio_in.c). HOS_PS5_MIC=0: none, the game told no recording device is there; HOS_PS5_MIC_TYPE=0: the voice-chat
   port type tried before the general one ---- */
int sceUserServiceGetInitialUser(int32_t *user_id);
int sceAudioInInit(void);
int sceAudioInOpen(int32_t user, int32_t type, int32_t index, uint32_t grain, uint32_t rate, uint32_t param);
int sceAudioInInput(int32_t port, void *pcm);
int sceAudioInGetSilentState(int32_t port);
int sceAudioInClose(int32_t port);
#include "ps5_mic.h"
static int32_t mic_user(void) {   /* (player 1's: the user who started the title) */
    int32_t user = -1, handle = -1;
    if (pad_player_ids(0, &user, &handle) && user >= 0) return user;
    return sceUserServiceGetInitialUser(&user) >= 0 ? user : -1;
}
static int mic_player(void) { return (pad_players() & 1) != 0; }
static int mic_thread(void *(*main)(void *)) {   /* (once for the run: an ended thread's stack is not given back) */
    pthread_t t;
    pthread_attr_t a;
    pthread_attr_init(&a);
    pthread_attr_setstacksize(&a, 128 << 10);
    pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED);
    const int r = pthread_create(&t, &a, main, NULL);
    pthread_attr_destroy(&a);
    return r;
}
static int64_t mic_now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000000LL + t.tv_nsec;
}
static const HosPs5MicOps *mic_ops(void) {
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    static HosPs5MicOps o;
    static int made;
    pthread_mutex_lock(&mu);
    if (!made) {
        const char *on = getenv("HOS_PS5_MIC"), *type = getenv("HOS_PS5_MIC_TYPE");
        o = (HosPs5MicOps){sceAudioInInit, sceAudioInOpen, sceAudioInInput, sceAudioInGetSilentState, sceAudioInClose, mic_user,
                           mic_player, mic_thread, mic_now_ns, hos_log, NULL, !(on && on[0] == '0'), !(type && type[0] == '0')};
        made = 1;
    }
    pthread_mutex_unlock(&mu);
    return &o;
}
static void mic_start(void) {   /* (hos_sdl_init's controllers: the port made early, before the game's memory is taken) */
    static int done;
    if (__atomic_exchange_n(&done, 1, __ATOMIC_ACQ_REL)) return;
    hos_ps5_mic_prepare(mic_ops());
}
int hos_sdl_mic_list(uint32_t *ids, char (*names)[128], int max) { return hos_ps5_mic_list(mic_ops(), ids, names, max); }
void *hos_sdl_mic_open(uint32_t id, int freq, int channels, uint16_t sdl_format) {
    void *const mic = hos_ps5_mic_open(mic_ops(), id, freq, channels, sdl_format);
    if (!mic) last_error = hos_ps5_mic_error();
    return mic;
}
int hos_sdl_mic_available(void *mic) { return hos_ps5_mic_available(mic); }
int hos_sdl_mic_read(void *mic, void *dst, int bytes) { return hos_ps5_mic_read(mic, dst, bytes); }
void hos_sdl_mic_clear(void *mic) { hos_ps5_mic_clear(mic); }
void hos_sdl_mic_close(void *mic) { hos_ps5_mic_close(mic); }

/* ---- the controller: player 0's DualSense, as SDL3 numbers a gamepad's buttons and axes ---- */
static struct pad pad_now;
static int pad_token;
int hos_sdl_pads_list(int32_t *ids, int *opens, int max) {
    if (max < 1 || !(pad_players() & 1)) return 0;
    ids[0] = 1, opens[0] = 0;
    return 1;
}
void *hos_sdl_pad_open(int what) { (void)what; return &pad_token; }
void hos_sdl_pad_close(void *pad) { (void)pad; }
int hos_sdl_pad_connected(void *pad) { (void)pad; return (pad_players() & 1) != 0; }
void hos_sdl_pads_update(void) { pad_poll(&pad_now); }
int hos_sdl_pad_button(void *pad, int button) {
    (void)pad;
    /* SOUTH EAST WEST NORTH BACK GUIDE START LSTICK RSTICK LSHOULDER RSHOULDER UP DOWN LEFT RIGHT: the touch pad's click
       is Back (the Switch's minus), the PS button stays the system's */
    static const uint32_t map[15] = {PAD_CROSS, PAD_CIRCLE, PAD_SQUARE, PAD_TRIANGLE, PAD_TOUCH_PAD, 0, PAD_OPTIONS,
                                     PAD_L3, PAD_R3, PAD_L1, PAD_R1, PAD_UP, PAD_DOWN, PAD_LEFT, PAD_RIGHT};
    return button >= 0 && button < 15 && map[button] && (pad_now.held & map[button]) != 0;
}
int16_t hos_sdl_pad_axis(void *pad, int axis) {
    (void)pad;
    const float v = axis == 0 ? pad_now.left_x : axis == 1 ? pad_now.left_y : axis == 2 ? pad_now.right_x
                  : axis == 3 ? pad_now.right_y : axis == 4 ? pad_now.l2 : axis == 5 ? pad_now.r2 : 0.0f;
    const float s = v * 32767.0f;   /* (y down-positive, as SDL's) */
    return (int16_t)(s > 32767.0f ? 32767 : s < -32768.0f ? -32768 : s);
}
const char *hos_sdl_pad_name(void *pad) { (void)pad; return "DualSense"; }
int32_t hos_sdl_pad_id(void *pad) { (void)pad; return 1; }
void hos_sdl_pad_rumble(void *pad, uint16_t low, uint16_t high, uint32_t ms) {
    (void)pad, (void)ms;
    pad_vibrate(low / 65535.0f, high / 65535.0f);
}
int hos_sdl_pad_type(void *pad) { (void)pad; return 0; }
int hos_sdl_pad_has_effect(void) { return 0; }
int hos_sdl_pad_effect(void *pad, const void *data, int size) { (void)pad, (void)data, (void)size; return 0; }
/* (2026-12-06) The DualSense's motion sensors (host/ps5/platform.c), for host/pad_sdl.c's motion aiming under the menu's
   Motion controls rows: the accelerometer in m/s^2 and the gyroscope in rad/s, as SDL gives a PC's DualSense. Both on while
   either is asked for. HOS_PS5_MOTION=0: none (the pad reads as lying still, as before) */
static unsigned motion_types;   /* (the types turned on: a bit each) */
int hos_sdl_pad_has_sensor(void *pad, int type) {
    (void)pad;
    return (type == HOS_SDL_SENSOR_ACCEL || type == HOS_SDL_SENSOR_GYRO) && pad_player_motion_allowed();
}
int hos_sdl_pad_sensor_enable(void *pad, int type, int on) {
    if (!hos_sdl_pad_has_sensor(pad, type)) return 0;
    const unsigned before = motion_types, bit = 1u << type;
    motion_types = on ? before | bit : before & ~bit;
    if (!before != !motion_types) pad_player_motion_enable(0, motion_types != 0);
    return 1;
}
int hos_sdl_pad_sensor(void *pad, int type, float *data, int n) {
    (void)pad;
    float accel[3], gyro[3];
    if (n < 3 || !(motion_types & (1u << type)) || !pad_player_motion(0, accel, gyro)) return 0;
    memcpy(data, type == HOS_SDL_SENSOR_ACCEL ? accel : gyro, 3 * sizeof(float));
    static int reads;   /* (once, about two seconds in: which way is down, to check the axes against SDL's on a PC) */
    if (type == HOS_SDL_SENSOR_ACCEL && ++reads == 120)
        hos_log("ps5: motion: accelerometer %.2f %.2f %.2f m/s^2, gyroscope %.3f %.3f %.3f rad/s (a pad lying flat reads about "
                "+9.8 on its second axis, as SDL's)", (double)accel[0], (double)accel[1], (double)accel[2], (double)gyro[0],
                (double)gyro[1], (double)gyro[2]);
    return 1;
}
/* (Longshot's additions to the SDL layer, as the console answers them: no hints to override, no mouse, one DualSense and no
   Steam Input) */
int hos_sdl_hint_override(const char *name, const char *value) { (void)name, (void)value; return 0; }
void hos_sdl_mouse_position(float *x, float *y) { *x = 0, *y = 0; }
void hos_sdl_pad_log_connection(void *pad, int motion, int steam) { (void)pad, (void)motion, (void)steam; }
int hos_sdl_knows_steam_pads(void) { return 0; }
uint16_t hos_sdl_pad_vendor(void *pad) { (void)pad; return 0x054c; }   /* (Sony) */
uint64_t hos_sdl_pad_steam_handle(void *pad) { (void)pad; return 0; }

/* (Longshot rc.4's text fields and clipboard for the menu: no keyboard text input and no clipboard on the console) */
void hos_sdl_text_input(void *window, int on) { (void)window, (void)on; }
char *hos_sdl_clipboard(void) { return NULL; }
void hos_sdl_free(void *p) { free(p); }
