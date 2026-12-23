#pragma once
#include <stdint.h>

enum {
    FPS_GPU_GAME, FPS_GPU_UPLOAD, FPS_GPU_PRESENT, FPS_GPU_MISSED,
    FPS_PRESENT, FPS_ACQUIRE, FPS_PRESENT_FENCE, FPS_ROMFS_RAW, FPS_ROMFS_DECODE,
    FPS_MIRROR, FPS_UNIFORM, FPS_MOVIE, FPS_OPS, FPS_TEXTURE_RECLAIM, FPS_DLSS_CREATE, FPS_METRICS
};

extern int fps_profile_on;   // set before starting the game, read by render, completion and asset threads
int fps_profile_start(void);
void fps_profile_finish(void);
void fps_profile_frame(uint64_t frame, uint64_t now, uint64_t interval, uint64_t replay, const uint64_t *wait);
void fps_profile_add(int kind, uint64_t ns, uint64_t bytes);
void fps_profile_vram(uint64_t used, uint64_t budget, int exact);
void fps_profile_device(const char *name, uint32_t driver);
