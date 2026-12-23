// The render thread publishes fixed-size samples. Formatting, file writes and OS CPU/memory queries run on a worker.
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "cfg.h"
#include "fps_profile.h"
#include "frametime_hist.h"
#include "gfx.h"
#include "host.h"
#include "prof.h"
#include "platform/platform.h"

#define RING 1024u
#define PERIOD_NS UINT64_C(2000000000)
#define WORST 5
#define MS 1000000.0
#define MIB 1048576.0

typedef struct { uint64_t frame, now, interval, replay, wait[PERF_N]; int64_t world; } Frame;
typedef struct { uint64_t ns, bytes, count, max; } Metric;
typedef struct {
    uint64_t n, sum, over20, over25, over50, over100, replay, wait[PERF_N];
    uint32_t hist[FT_BINS];
    uint64_t first, last;
    Frame worst[WORST];
} Window;

int fps_profile_on;
static Frame ring[RING];
static uint64_t head, tail, dropped, started;
static int producer, stopping;
static Metric metric[FPS_METRICS];
static uint64_t vram_used, vram_budget;
static int vram_exact;
static char device[256], path[PLAT_PATH_MAX * 2];
static uint32_t driver;
static PlatEvent wake;
static PlatThread *worker;
static PlatAppend *report;
static int write_failed;

static void line(const char *fmt, ...) {
    if (write_failed) return;
    char buf[2048];
    va_list args;
    va_start(args, fmt);
    int n = vsnprintf(buf, sizeof buf, fmt, args);
    va_end(args);
    if (n < 0 || (size_t)n >= sizeof buf || !plat_append_write(report, buf, (size_t)n)) {
        write_failed = 1;
        rt_log("fps profile: could not write %s", path);
    }
}

void fps_profile_add(int kind, uint64_t ns, uint64_t bytes) {
    Metric *m = &metric[kind];
    __atomic_fetch_add(&m->ns, ns, __ATOMIC_RELAXED);
    if (bytes) __atomic_fetch_add(&m->bytes, bytes, __ATOMIC_RELAXED);
    __atomic_fetch_add(&m->count, 1, __ATOMIC_RELAXED);
    uint64_t largest = __atomic_load_n(&m->max, __ATOMIC_RELAXED);
    while (ns > largest && !__atomic_compare_exchange_n(&m->max, &largest, ns, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
}

void fps_profile_vram(uint64_t used, uint64_t budget, int exact) {
    __atomic_store_n(&vram_used, used, __ATOMIC_RELAXED);
    __atomic_store_n(&vram_budget, budget, __ATOMIC_RELAXED);
    __atomic_store_n(&vram_exact, exact, __ATOMIC_RELAXED);
}

void fps_profile_device(const char *name, uint32_t version) {
    snprintf(device, sizeof device, "%s", name);
    driver = version;
}

void fps_profile_frame(uint64_t frame, uint64_t now, uint64_t interval, uint64_t replay, const uint64_t *wait) {
    if (__atomic_load_n(&stopping, __ATOMIC_RELAXED)) return;
    if (__atomic_exchange_n(&producer, 1, __ATOMIC_ACQUIRE)) {
        __atomic_fetch_add(&dropped, 1, __ATOMIC_RELAXED);
        return;
    }
    uint64_t h = __atomic_load_n(&head, __ATOMIC_RELAXED);
    if (h - __atomic_load_n(&tail, __ATOMIC_ACQUIRE) == RING) {
        __atomic_fetch_add(&dropped, 1, __ATOMIC_RELAXED);
    } else {
        Frame *s = &ring[h % RING];
        *s = (Frame){.frame = frame, .now = now, .interval = interval, .replay = replay, .world = frame_step_world_us()};
        memcpy(s->wait, wait, sizeof s->wait);
        __atomic_store_n(&head, h + 1, __ATOMIC_RELEASE);
    }
    __atomic_store_n(&producer, 0, __ATOMIC_RELEASE);
}

static void record(Window *w, const Frame *s) {
    if (!s->interval) return;
    if (!w->n++) w->first = s->frame;
    w->last = s->frame;
    w->sum += s->interval;
    w->hist[ft_hist_bin(s->interval)]++;
    w->over20 += s->interval > 20000000;
    w->over25 += s->interval > 25000000;
    w->over50 += s->interval > 50000000;
    w->over100 += s->interval > 100000000;
    w->replay += s->replay;
    for (int i = 0; i < PERF_N; i++) w->wait[i] += s->wait[i];
    for (int i = 0; i < WORST; i++) if (s->interval > w->worst[i].interval) {
        for (int j = WORST - 1; j > i; j--) w->worst[j] = w->worst[j - 1];
        w->worst[i] = *s;
        break;
    }
}

static void frame_line(const Frame *s) {
    line("  frame %llu at +%.2fs (world %.2fs) %.2f ms | replay %.2f, pace %.2f, GPU fence %.2f, present/replay drain %.2f, "
         "pipeline %.2f, shader %.2f, texture %.2f (ASTC %.2f) ms\n",
         (unsigned long long)s->frame, (s->now - started) / 1e9, s->world / 1e6, s->interval / MS, s->replay / MS,
         s->wait[PERF_PACE] / MS, s->wait[PERF_FENCE] / MS, s->wait[PERF_DRAIN] / MS, s->wait[PERF_PIPE] / MS,
         s->wait[PERF_XLATE] / MS, s->wait[PERF_TEX] / MS, s->wait[PERF_ASTC] / MS);
}

static void frame_summary(const char *tag, const Window *w) {
    if (!w->n) { line("%s | no game frame intervals\n", tag); return; }
    line("%s | frames %llu-%llu (%llu), %.2f FPS, 1%% low cutoff %.2f FPS, worst %.2f ms, >20/25/50/100 ms %llu/%llu/%llu/%llu\n",
         tag, (unsigned long long)w->first, (unsigned long long)w->last, (unsigned long long)w->n, w->n * 1e9 / w->sum,
         ft_hist_low_fps(ft_hist_low_cutoff_ns(w->hist, w->n)), w->worst[0].interval / MS,
         (unsigned long long)w->over20, (unsigned long long)w->over25, (unsigned long long)w->over50, (unsigned long long)w->over100);
}

static void metric_take(Metric *m) {
    for (int i = 0; i < FPS_METRICS; i++) {
        m[i].ns = __atomic_exchange_n(&metric[i].ns, 0, __ATOMIC_RELAXED);
        m[i].bytes = __atomic_exchange_n(&metric[i].bytes, 0, __ATOMIC_RELAXED);
        m[i].count = __atomic_exchange_n(&metric[i].count, 0, __ATOMIC_RELAXED);
        m[i].max = __atomic_exchange_n(&metric[i].max, 0, __ATOMIC_RELAXED);
    }
}

static double thread_share(uint32_t tid, uint32_t *prev_tid, uint64_t *prev, double duration) {
    uint64_t now = tid ? plat_thread_cpu_ns(tid) : 0;
    double share = tid && tid == *prev_tid && *prev && now >= *prev ? (now - *prev) / duration * 100.0 : -1;
    *prev = now, *prev_tid = tid;
    return share;
}

static void window_details(const Window *w, const Metric m[FPS_METRICS], double duration) {
    double d = (w->n ? w->n : 1) * MS;
    uint64_t used = __atomic_load_n(&vram_used, __ATOMIC_RELAXED), budget = __atomic_load_n(&vram_budget, __ATOMIC_RELAXED);
    uint64_t ws = 0, priv = 0;
    plat_process_memory(&ws, &priv);
    const char *lead = "outside measured replay; compare CPU threads, asset activity and presentation";
    if (!w->n) lead = "no game presents in this window";
    else if (m[FPS_GPU_GAME].ns > 0.8 * duration) lead = "high GPU submission time";
    else if (w->wait[PERF_PIPE] + w->wait[PERF_XLATE] > 0.2 * w->sum) lead = "pipeline or shader stalls";
    else if (w->wait[PERF_FENCE] + w->wait[PERF_DRAIN] > 0.25 * w->sum) lead = "GPU fences or render queue waits";
    else if (w->wait[PERF_PACE] > 0.25 * w->sum) lead = "substantial frame pacing wait";
    else if (w->replay > 0.5 * w->sum) lead = "high CPU replay time (includes waits)";
    line("  signal: %s\n", lead);
    if (w->n)
        line("  CPU per game frame (ms) | replay %.2f, pace %.2f, fence %.2f, drain %.2f, pipeline %.2f, shader %.2f, "
             "texture %.2f (ASTC %.2f), mirror tracking %.2f, uniform snapshot %.2f\n",
             w->replay / d, w->wait[PERF_PACE] / d, w->wait[PERF_FENCE] / d, w->wait[PERF_DRAIN] / d,
             w->wait[PERF_PIPE] / d, w->wait[PERF_XLATE] / d, w->wait[PERF_TEX] / d, w->wait[PERF_ASTC] / d,
             m[FPS_MIRROR].ns / d, m[FPS_UNIFORM].ns / d);
    line("  GPU over window (ms) | game %.1f (max part %.2f, %llu timed parts, %llu missed), upload %.1f (%llu batches timed), "
         "present %.1f (%llu timed). Host presents %.1f/s, acquire %.1f ms, present-slot fences %.1f ms, queue-present %.1f ms\n",
         m[FPS_GPU_GAME].ns / MS, m[FPS_GPU_GAME].max / MS,
         (unsigned long long)m[FPS_GPU_GAME].count, (unsigned long long)m[FPS_GPU_MISSED].count,
         m[FPS_GPU_UPLOAD].ns / MS, (unsigned long long)m[FPS_GPU_UPLOAD].count,
         m[FPS_GPU_PRESENT].ns / MS, (unsigned long long)m[FPS_GPU_PRESENT].count,
         m[FPS_PRESENT].count * 1e9 / duration, m[FPS_ACQUIRE].ns / MS, m[FPS_PRESENT_FENCE].ns / MS, m[FPS_PRESENT].ns / MS);
    line("  RomFS | raw %.1f MiB / %.1f ms (max %.1f), compressed %.1f MiB / %.1f ms (max %.1f). "
         "GPU work %llu draws and %llu dispatches. VRAM %.0f/%.0f MiB (%s); %llu released textures reclaimed. "
         "RAM %.0f MiB resident, %.0f MiB private\n",
         m[FPS_ROMFS_RAW].bytes / MIB, m[FPS_ROMFS_RAW].ns / MS, m[FPS_ROMFS_RAW].max / MS,
         m[FPS_ROMFS_DECODE].bytes / MIB, m[FPS_ROMFS_DECODE].ns / MS, m[FPS_ROMFS_DECODE].max / MS,
         (unsigned long long)m[FPS_OPS].ns, (unsigned long long)m[FPS_OPS].bytes,
         used / MIB, budget / MIB, !budget ? "unavailable" : __atomic_load_n(&vram_exact, __ATOMIC_RELAXED) ? "driver budget" : "allocator estimate",
         (unsigned long long)m[FPS_TEXTURE_RECLAIM].bytes,
         ws / MIB, priv / MIB);
    if (m[FPS_DLSS_CREATE].count)
        line("  DLSS | %llu feature creations in %.1f ms (max %.1f ms)\n",
             (unsigned long long)m[FPS_DLSS_CREATE].count, m[FPS_DLSS_CREATE].ns / MS, m[FPS_DLSS_CREATE].max / MS);
    if (m[FPS_MOVIE].count)
        line("  Movie | %llu video frames decoded in %.1f ms (max %.1f ms)\n",
             (unsigned long long)m[FPS_MOVIE].count, m[FPS_MOVIE].ns / MS, m[FPS_MOVIE].max / MS);
}

static void profile_main(void *arg) {
    (void)arg;
    plat_thread_priority(PLAT_PRIO_BELOW_NORMAL);
    Window total = {0};
    uint64_t last = started, cpu = plat_process_cpu_ns();
    uint32_t tids[3] = {0};
    uint64_t ticks[3] = {0};
    uint64_t last_counts[PERF_CNT_N] = {0};
    unsigned settings = 0;
    line("HWAoI FPS profile\nIntervals are game presents. Host presents are accepted by Vulkan. GPU times are completed work\n"
         "and can land in the next window. Upload and present timings may overlap game timestamps.\n"
         "CPU timings can overlap. RomFS read time is summed across asset threads. CPU thread %% is relative to one core (-1 = unavailable).\n"
         "Settings are captured at the first present; world time is negative before a game clock is available.\n");
    for (;;) {
        if (!__atomic_load_n(&stopping, __ATOMIC_ACQUIRE)) plat_event_wait_ns(&wake, PERIOD_NS);
        int done = __atomic_load_n(&stopping, __ATOMIC_ACQUIRE);
        uint64_t now = plat_now_ns();
        double duration = now > last ? (double)(now - last) : 1.0;
        Window w = {0};
        uint64_t h = __atomic_load_n(&head, __ATOMIC_ACQUIRE), t = __atomic_load_n(&tail, __ATOMIC_RELAXED);
        if (h && !settings) {
            settings = 1;
            unsigned out[2], scene[2];
            res_sizes(out, scene);
            line("GPU %s (driver %#x) | output %ux%u, scene %ux%u | settings: temporal %s / %s, AA %s, FPS limit %s, replay async %s\n",
                 device[0] ? device : "unavailable", driver, out[0], out[1], scene[0], scene[1],
                 cfg_value("TOTK_TEMPORAL"), cfg_value("TOTK_FSR_QUALITY"), cfg_value("TOTK_ANTIALIASING"),
                 cfg_value("TOTK_FPS_LIMIT"), cfg_value("TOTK_REPLAY_ASYNC"));
        }
        for (; t < h; t++) { record(&w, &ring[t % RING]); record(&total, &ring[t % RING]); }
        __atomic_store_n(&tail, t, __ATOMIC_RELEASE);
        Metric m[FPS_METRICS];
        metric_take(m);
        char label[96];
        snprintf(label, sizeof label, "\n+%.2f to +%.2fs", (last - started) / 1e9, (now - started) / 1e9);
        frame_summary(label, &w);
        window_details(&w, m, duration);
        uint64_t next_cpu = plat_process_cpu_ns();
        double main = thread_share(__atomic_load_n(&prof_main_tid, __ATOMIC_RELAXED), &tids[0], &ticks[0], duration);
        double render = thread_share(__atomic_load_n(&prof_render_tid, __ATOMIC_RELAXED), &tids[1], &ticks[1], duration);
        double replay = thread_share(__atomic_load_n(&prof_replay_tid, __ATOMIC_RELAXED), &tids[2], &ticks[2], duration);
        line("  CPU activity | process %.2f cores, guest main %.0f%%, game present thread %.0f%%, async replay thread %.0f%%. Window %s\n",
             next_cpu >= cpu ? (next_cpu - cpu) / duration : -1.0, main, render, replay,
             gfx_window_focused() ? "focused" : "unfocused");
        uint64_t counts[PERF_CNT_N];
        for (int i = 0; i < PERF_CNT_N; i++) {
            uint64_t n = perf_count_total(i);
            counts[i] = n - last_counts[i];
            last_counts[i] = n;
        }
        if (counts[PERF_CNT_PIPE_BUILT] || counts[PERF_CNT_PIPE_SKIP] || counts[PERF_CNT_SHADER_SKIP] ||
            counts[PERF_CNT_TEX_UP] || counts[PERF_CNT_TEX_REUP])
            line("  Resources | %llu pipelines built, %llu draws missed a pipeline, %llu missed a shader; %llu texture uploads, %llu re-uploads\n",
                 (unsigned long long)counts[PERF_CNT_PIPE_BUILT], (unsigned long long)counts[PERF_CNT_PIPE_SKIP],
                 (unsigned long long)counts[PERF_CNT_SHADER_SKIP], (unsigned long long)counts[PERF_CNT_TEX_UP],
                 (unsigned long long)counts[PERF_CNT_TEX_REUP]);
        for (int i = 0; i < 2 && w.worst[i].interval > 18000000; i++) frame_line(&w.worst[i]);
        last = now, cpu = next_cpu;
        if (done || write_failed) break;
    }
    frame_summary("\nSession", &total);
    for (int i = 0; i < WORST && total.worst[i].interval; i++) frame_line(&total.worst[i]);
    line("Profile samples dropped: %llu\n", (unsigned long long)__atomic_load_n(&dropped, __ATOMIC_RELAXED));
}

int fps_profile_start(void) {
    char dir[PLAT_PATH_MAX * 2];
    int n = plat_exe_path(dir, sizeof dir);
    char *cut = n > 0 && (size_t)n < sizeof dir ? plat_last_sep(dir) : NULL;
    if (!cut || (size_t)(cut - dir) + sizeof "/logs" > sizeof dir) return 0;
    strcpy(cut, "/logs");
    plat_file_mkdir_p(dir);
    n = snprintf(path, sizeof path, "%s/fps-profile-%llu-%lu.log", dir, (unsigned long long)time(NULL), (unsigned long)plat_process_id());
    if (n < 0 || (size_t)n >= sizeof path || !(report = plat_append_open(path))) return 0;
    started = plat_now_ns();
    plat_event_init(&wake, 0, 0);
    worker = plat_thread_new(profile_main, NULL, "FPS profile");
    if (!worker) return 0;
    fps_profile_on = 1;
    rt_log("fps profile: %s", path);
    return 1;
}

void fps_profile_finish(void) {
    if (!fps_profile_on || __atomic_exchange_n(&stopping, 1, __ATOMIC_ACQ_REL)) return;
    plat_event_set(&wake);
    if (!plat_thread_join_ns(worker, UINT64_C(500000000))) rt_log("fps profile: writer still busy at exit: %s", path);
}
