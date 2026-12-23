// Transfers of the Vulkan op-stream replay: buffer and texture copies, texture
// clears, event signals, counter reports and conditional rendering. vk_exec.c calls vk_exec_op_xfer for these ops.
//
// Buffers are guest memory: vk_mem_resolve maps an address to the VkBuffer behind its pool, textures are the vk_texture.c images
// (linear texel layout, GENERAL layout; block-linear storage is only converted when a mirrored texture is uploaded). So a
// copy is one Vulkan transfer command and the pitch of a buffer side comes from the payload (OP_COPY_STRIDE or the
// tight row). Every copy ends the open pass and starts with a full barrier. Destinations: an image is marked
// GPU-written at record time; a CPU-visible buffer range is reported to vk_gpu_written once the GPU is done (write
// watch does not see GPU writes, textures stored there re-upload).
//
// Events and counters are CPU-visible side effects. Their values go into guest memory on the completion thread through
// vk_completion_add, in submit order, as gfx_null.c does: event WRITE / ADD, counter {0, timestamp} for every type but
// samples passed. A timestamp report puts 0 in the counter word: TOTK gates its clears on two such words being unequal.
//
// Samples passed (NVN_COUNTER_TYPE_SAMPLES_PASSED) is a running count on the queue: RESET_COUNTER zeroes it, every
// draw after it adds the samples that passed the depth and stencil tests, REPORT_COUNTER writes the running value.
// TOTK resets and reports it 3 to 8 times a frame in the field and its CPU reads the results back (f_70010c3298); a 0
// there culls what the query tested. The replay counts with Vulkan occlusion queries ("occlusion counts" below).
//
// Conditional rendering is a CPU-side skip, not VK_EXT_conditional_rendering: the extension compares one 32-bit word
// with zero, NVN compares the counter words at addr and addr + 16. The condition is evaluated when the op is recorded
// from guest memory; a counter reported by an earlier submission that is not done yet counts as 0 if it is a timestamp,
// as unknown if it is samples passed. An unknown count renders: the report usually sits in the command buffer being
// recorded, so its value cannot be waited for, and the word in memory still holds an older query's count. Rendering
// costs at most the work the condition would have saved (MacNativeGames nvn_mtl.m decides the same); in the field
// TOTK conditions only on timestamp reports. The condition sets VkExec.render_disabled, which vk_exec.c honours for
// clears and vk_exec_draw.c for draws and dispatches. A condition that cannot be read (address outside every pool)
// renders.
// Copies and CLEAR_TEX are not conditional (as in MacNativeGames, nvn_mtl.m).
//
// The copy semantics (region and layer arithmetic, row and image strides, whole-level clears, copy / blit / resolve
// choice) follow MacNativeGames games/totk/third_party/d2r_gfx/gfx/nvn/nvn_mtl.m:10080-10368, 10618-10642, 1700-1725
// (https://github.com/ly05010419/MacNativeGames @ b75be8cfa704df3701e86130c8ced268e79d6b11, MIT, Copyright (c) 2026
// jhaizhou) and LAS Recomp runtime/nvn/vulkan/exec.c:3045-3235 (https://github.com/peiikai/LASRecomp @
// da35b83a9611d046a9a681aae668d7085954d37f, MIT, Copyright (c) 2026 Peiikai).
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "host.h"
#include "nvn_api.h"
#include "nvn_tex.h"
#include "tex.h"
#include "vk.h"
#include "vk_exec.h"

enum { W_FORMAT, W_REGION, W_BUFFER, W_OVERLAP, W_COPY, W_CLEAR, W_QUERY, W_COUNT };

static void warn_once(int key, const char *fmt, ...) {
    static volatile int32_t seen[W_COUNT];
    if (__atomic_exchange_n(&seen[key], 1, __ATOMIC_RELAXED)) return;
    char msg[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    rt_log("vk: %s (logged once)", msg);
}

static uint32_t max1(uint32_t v) { return v ? v : 1; }

// ---- completion callbacks (completion thread)

typedef struct { uint64_t addr, size; } Range;

static void guest_written_cb(void *arg) {
    Range *r = arg;
    vk_gpu_written(r->addr, r->size);
    free(r);
}

// The GPU wrote [addr, addr+size) of CPU-visible memory: tell the texture cache once the fence is reached.
static void note_gpu_write(VkExec *ex, uint64_t addr, uint64_t size) {
    vk_usnap_drop(addr, size);
    if (nvn_gpu_only(addr)) return;
    Range *r = malloc(sizeof *r);
    if (!r) rt_fatal("vk: out of memory");
    *r = (Range){addr, size};
    vk_mem_gpu_pending(addr, size);
    vk_completion_add(ex->fence, guest_written_cb, r);
}

typedef struct { volatile uint32_t *val; uint32_t mode, value; } EventWrite;

static void event_cb(void *arg) {
    EventWrite *e = arg;
    if (e->mode == NVN_EVENT_SIGNAL_MODE_ADD) __atomic_fetch_add(e->val, e->value, __ATOMIC_RELEASE);
    else __atomic_store_n(e->val, e->value, __ATOMIC_RELEASE);
    free(e);
}

// NVNcounterData = {counter, timestamp}; timestamps are guest counter ticks (the base of GetSystemTick, rt_tick_hz).
static void write_counter_at(uint64_t addr, uint64_t counter, uint64_t ticks) {
    uint64_t rec[2] = {counter, ticks};
    memcpy((void *)(uintptr_t)addr, rec, sizeof rec);
}
static void write_counter(uint64_t addr, uint64_t counter) {
    write_counter_at(addr, counter, rt_ns_to_ticks(kern_now_ns()));
}

// A timestamp report. On the console the GPU runs a submission as soon as the game submits it and its work takes a few
// milliseconds; here the replay comes first (up to a frame later with TOTK_REPLAY_ASYNC), and the completion is seen
// later still, so "now" at completion is mostly the replay's delay. Bananza paces itself on (end-of-frame timestamp -
// CPU frame start): with that delay in it, it measured every frame as longer than 1/60 s and dropped to a longer present
// interval. For a Switch 2 game the report keeps that existing entry-tick approximation, copied into its callback
// payload before work can complete. It does not measure GPU execution: TOP and END in one submit still share a tick.
// Concurrent callers may capture entry ticks in a different order from queueing; no global monotonicity is implied.
typedef struct { uint64_t addr, submitted_ticks; } CounterWrite;
static void counter_cb(void *arg) {
    CounterWrite *w = arg;
    if (!rt_game_version) write_counter_at(w->addr, 0, w->submitted_ticks);
    else write_counter(w->addr, 0);
    free(w);
}

// Reports queued by the replay that the GPU has not finished. The condition of RENDER_COND reads a timestamp one as 0
// and a samples-passed one as unknown.
#define PENDING 256
static struct { uint64_t addr, fence; int unknown; } pending[PENDING];
static unsigned pending_head;

// ---- occlusion counts (samples passed)
//
// After a SAMPLES_PASSED reset, the first draw of a pass begins an occlusion query (precise when the device has
// occlusionQueryPrecise); the query ends with the pass, or at the next report or reset of the counter, and the next
// draw begins another. A Vulkan query begun inside a render pass must end inside it. TOTK always resets, draws the
// tested proxies, reports, so counting stops at a report and restarts at the next reset: queries cover only the draws
// between the two, not every pass of the frame. Once the game reports twice without a reset in between, counting stays
// on for good (cumulative NVN semantics; that one report misses the draws since the previous one). The queries closed since the last
// report or reset form a segment, handed to the completion thread with that report or reset: in submit order it sums
// the segment's results into the running count (a reset drops the sum and zeroes the count) and writes the count of a
// report into guest memory. Slots come from one ring; the completion thread reads and host-resets them
// (hostQueryReset, Vulkan 1.2), so the replay records no reset commands. A full ring (no slot read back yet) leaves the
// draw uncounted and the segment's count at least 1, as does a query still unavailable after its fence. Without hostQueryReset the counts stay 0.
#define OQ_N 4096
#define LOG_ONCE(...) do { static volatile char once_; if (!__atomic_exchange_n(&once_, 1, __ATOMIC_RELAXED)) rt_log(__VA_ARGS__); } while (0)
static VkQueryPool oq_pool;
static int oq_state;                     // 0 not set up, 1 counting available, -1 unavailable
static VkQueryControlFlags oq_flags;
static volatile uint8_t oq_busy[OQ_N];   // from begin until the completion thread read and reset the slot
static uint32_t oq_next;                 // replay: next ring slot
static int oq_counting;                  // replay: draws are counted (a reset since the last report, or oq_keep)
static int oq_reported;                  // replay: a samples-passed report since the last reset
static int oq_keep;                      // replay: the game reported twice without a reset: count every draw
static int oq_open = -1;                 // replay: the slot whose query is active in the open pass
static uint32_t *oq_seg;                 // replay: slots closed since the last report or reset
static uint32_t oq_nseg, oq_capseg;
static int oq_lost;                      // replay: the segment missed a draw (ring full)
static uint64_t oq_count;                // completion thread: samples since the last reset

typedef struct { uint64_t addr; int reset, lost; uint32_t n; uint32_t q[]; } OqSegment;

static int oq_ready(void) {
    if (oq_state) return oq_state > 0;
    VkCtx *v = vk_ctx();
    // vk_device.c enables every feature the device reports, so supported means enabled.
    VkPhysicalDeviceVulkan12Features f12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceFeatures2 f2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f12};
    vkGetPhysicalDeviceFeatures2(v->phys, &f2);
    oq_state = -1;
    if (!f12.hostQueryReset) {
        rt_log("vk: no hostQueryReset: samples-passed counters report 0");
        return 0;
    }
    VkQueryPoolCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_OCCLUSION,
                                .queryCount = OQ_N};
    VkResult r = vkCreateQueryPool(v->device, &qi, NULL, &oq_pool);
    if (r != VK_SUCCESS) {
        rt_log("vk: occlusion query pool creation failed (%d): samples-passed counters report 0", (int)r);
        return 0;
    }
    vkResetQueryPool(v->device, oq_pool, 0, OQ_N);
    oq_flags = f2.features.occlusionQueryPrecise ? VK_QUERY_CONTROL_PRECISE_BIT : 0;
    oq_state = 1;
    return 1;
}

static void oq_close(VkExec *ex) {
    if (oq_open < 0) return;
    vkCmdEndQuery(ex->cb, oq_pool, (uint32_t)oq_open);
    ex->recorded++;
    if (oq_nseg == oq_capseg) {
        oq_capseg = oq_capseg ? oq_capseg * 2 : 64;
        oq_seg = realloc(oq_seg, sizeof *oq_seg * oq_capseg);
        if (!oq_seg) rt_fatal("vk: out of memory");
    }
    oq_seg[oq_nseg++] = (uint32_t)oq_open;
    oq_open = -1;
}

void vk_exec_oq_draw(VkExec *ex) {
    if (!oq_counting || oq_open >= 0) return;
    uint32_t q = oq_next % OQ_N;
    if (__atomic_load_n(&oq_busy[q], __ATOMIC_ACQUIRE)) {
        warn_once(W_QUERY, "occlusion query ring full: draws left uncounted");
        oq_lost = 1;
        return;
    }
    oq_busy[q] = 1;
    oq_next++;
    vkCmdBeginQuery(ex->cb, oq_pool, q, oq_flags);
    ex->recorded++;
    oq_open = (int)q;
}

void vk_exec_oq_pass_end(VkExec *ex) { oq_close(ex); }

void vk_exec_xfer_shutdown(void) {
    if (oq_state > 0) vkDestroyQueryPool(vk_ctx()->device, oq_pool, NULL);
    oq_pool = VK_NULL_HANDLE, oq_state = 0, oq_next = 0, oq_counting = oq_reported = oq_keep = 0, oq_open = -1;
    oq_nseg = 0, oq_lost = 0, oq_count = 0;
    memset((void *)oq_busy, 0, sizeof oq_busy);
}

static void oq_cb(void *arg) {
    OqSegment *s = arg;
    VkDevice dev = vk_ctx()->device;
    uint64_t sum = 0, v[64 * 2];
    for (uint32_t i = 0; i < s->n;) {
        uint32_t j = i + 1;
        while (j < s->n && j - i < 64 && s->q[j] == s->q[j - 1] + 1) j++;
        // The fence has passed, so a query that is still unavailable will not become available: waiting would block the
        // completion thread, and with it every later callback, for good. It counts as visible (one sample).
        VkResult r = vkGetQueryPoolResults(dev, oq_pool, s->q[i], j - i, sizeof v, v, 2 * sizeof v[0],
                                           VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
        if (r != VK_SUCCESS && r != VK_NOT_READY) {
            vk_device_fault_report(r);
            rt_fatal("vk: occlusion query results failed (%d)", (int)r);
        }
        vkResetQueryPool(dev, oq_pool, s->q[i], j - i);
        for (uint32_t k = i; k < j; k++) {
            if (v[2 * (k - i) + 1]) sum += v[2 * (k - i)];
            else {
                sum += 1;
                LOG_ONCE("vk: occlusion query slot %u not available after its fence, counted as visible", s->q[k]);
            }
            __atomic_store_n(&oq_busy[s->q[k]], 0, __ATOMIC_RELEASE);
        }
        i = j;
    }
    if (s->reset) oq_count = 0;
    else {
        oq_count += sum;
        if (s->lost && !oq_count) oq_count = 1;
        if (s->addr) write_counter(s->addr, oq_count);
    }
    free(s);
}

// Hands the segment to the completion thread with a report (addr; 0: no CPU-visible memory) or a reset.
static void oq_segment(VkExec *ex, uint64_t addr, int reset) {
    oq_close(ex);
    OqSegment *s = malloc(sizeof *s + sizeof *s->q * oq_nseg);
    if (!s) rt_fatal("vk: out of memory");
    s->addr = addr, s->reset = reset, s->lost = oq_lost, s->n = oq_nseg;
    memcpy(s->q, oq_seg, sizeof *s->q * oq_nseg);
    oq_nseg = 0, oq_lost = 0;
    vk_completion_add(ex->fence, oq_cb, s);
}

static void reset_counter(VkExec *ex, const p_reset_counter *p) {
    if (p->type != NVN_COUNTER_TYPE_SAMPLES_PASSED || !oq_ready()) return;
    oq_segment(ex, 0, 1);
    oq_counting = 1, oq_reported = 0;
}

// A samples-passed report: the segment goes with it (addr 0: no CPU-visible memory) and counting stops until the next
// reset, unless reports came without resets before.
static void oq_report(VkExec *ex, uint64_t addr) {
    oq_segment(ex, addr, 0);
    if (oq_reported && !oq_keep) {
        oq_keep = 1;
        rt_log("vk: samples passed reported twice without a reset: counting every draw from now on");
    }
    oq_reported = 1;
    if (!oq_keep) oq_counting = 0;
}

static void signal_event(VkExec *ex, const p_signal_event *p) {
    EventWrite *e = malloc(sizeof *e);
    if (!e) rt_fatal("vk: out of memory");
    *e = (EventWrite){p->val, p->mode, p->value};
    vk_completion_add(ex->fence, event_cb, e);
}

static void report_counter(VkExec *ex, const p_report_counter *p) {
    int samples = p->type == NVN_COUNTER_TYPE_SAMPLES_PASSED && oq_ready();
    if (nvn_gpu_only(p->addr)) {   // CPU-invisible pool: no host memory behind it
        if (samples) oq_report(ex, 0);
        return;
    }
    VkMemSpan m;
    if (!vk_mem_resolve(p->addr, sizeof(NVNcounterData), &m))
        rt_fatal("vk: counter report at %#llx is in no memory pool", (unsigned long long)p->addr);
    vk_mem_count(m.cls, VK_MUSE_GPU_WRITE, sizeof(NVNcounterData));
    if (samples) oq_report(ex, p->addr);
    else {
        CounterWrite *a = malloc(sizeof *a);
        if (!a) rt_fatal("vk: out of memory");
        *a = (CounterWrite){p->addr, ex->submitted_ticks};
        vk_completion_add(ex->fence, counter_cb, a);
    }
    pending[pending_head++ % PENDING] = (typeof(pending[0])){p->addr, ex->fence, samples};
}

// ---- conditional rendering

// 1: *v read, 0: not readable, 2: a samples-passed report not done yet (unknown)
static int counter_word(uint64_t addr, uint64_t *v) {
    uint64_t done = vk_sync_fence_done();
    for (unsigned k = 1; k <= PENDING; k++) {   // newest first: the last report to addr decides
        unsigned i = (pending_head - k) % PENDING;
        if (pending[i].addr == addr && pending[i].fence > done) return *v = 0, pending[i].unknown ? 2 : 1;
    }
    VkMemSpan m;
    if (nvn_gpu_only(addr) || !vk_mem_resolve(addr, sizeof *v, &m)) return 0;
    memcpy(v, (const void *)(uintptr_t)addr, sizeof *v);
    vk_mem_count(m.cls, VK_MUSE_CPU_READ, sizeof *v);
    return 1;
}

static int cond_enabled(const p_render_cond *c) {
    uint64_t x, y;
    int rx = counter_word(c->addr, &x), ry = counter_word(c->addr + 16, &y);
    if (!rx || !ry) {
        warn_once(W_BUFFER, "conditional render counters at %#llx are not readable: rendering", (unsigned long long)c->addr);
        return 1;
    }
    if (rx == 2 || ry == 2) return 1;   // a samples-passed count not done yet
    return c->mode == 0 ? x == y : x != y;
}

// ---- textures

static int combined_depth_stencil(const tex_t *t) {
    return t && (t->d.format == NVN_FORMAT_DEPTH24_STENCIL8 || t->d.format == NVN_FORMAT_DEPTH32F_STENCIL8);
}

// Inspect the original op, before any image lookup or subresource rejection.
// This is bounded metadata only: no upload, readback, or guest memory reads.
static void depth_copy_diag(const VkExec *ex, const char *op, const char *side, const tex_t *t,
                            const view_t *v, int has_v, const NVNcopyRegion *r, int flags, uint64_t buffer) {
    static int on = -1;
    static unsigned count;
    if (on < 0) {
        const char *e = getenv("HWAOI_IMAGE_DIAG");
        on = e && !strcmp(e, "1");
    }
    if (!on || count >= 64) return;
    ++count;
    rt_log("image-diag: depth-xfer n=%u op=%s side=%s flags=%#x stride=%lld buffer=%#llx "
           "tex=%p serial=%llu addr=%#llx size=%llu format=%#x target=%u shape=%ux%ux%u "
           "levels=%u layers=%u samples=%u texflags=%#x has_view=%d view_set=%u/%u/%u/%u/%u/%u "
           "view_format=%u view_target=%u mip=%u/%u layer=%u/%u dsmode=%u swizzle=%u/%u/%u/%u "
           "region=%d,%d,%d/%d,%d,%d",
           count, op, side, (unsigned)flags, (long long)ex->copy_stride, (unsigned long long)buffer,
           (const void *)t, (unsigned long long)(t ? t->serial : 0), (unsigned long long)(uintptr_t)(t ? t->mem : NULL),
           (unsigned long long)(t ? t->L.size : 0), t ? t->d.format : 0, t ? t->d.target : 0,
           t ? t->d.width : 0, t ? t->d.height : 0, t ? t->d.depth : 0, t ? t->d.levels : 0,
           t ? t->L.layers : 0, t ? t->d.samples : 0, t ? t->d.flags : 0, has_v,
           v->set_format, v->set_target, v->set_levels, v->set_layers, v->set_swizzle, v->set_dsmode,
           v->format, v->target, v->base_level, v->nlevels, v->min_layer, v->nlayers, v->dsmode,
           v->swz[0], v->swz[1], v->swz[2], v->swz[3],
           r->xoffset, r->yoffset, r->zoffset, r->width, r->height, r->depth);
}

typedef struct {
    const VkTexImage *img;
    VkImageAspectFlags aspect;
    TexVkFormat f;
    uint32_t level, layer0;
    int bpb, bw, bh;
    int32_t x, y, z;           // region origin
    uint32_t w, h, nz;         // region extent; nz: slices (3D) or layers
} Sub;

// Resolves tex, its view and a copy region to image coordinates. 0 (warned) when the copy cannot be replayed.
static int sub_resolve(const tex_t *t, const view_t *v, int has_v, const NVNcopyRegion *r, int defaults_to_level,
                       int allow_decoded, Sub *s, const char *operation) {
    memset(s, 0, sizeof *s);
    if (!t) return 0;
    TexVkFormat f;
    if (!tex_vk_format(t->d.format, &f)) return 0;
    if (!allow_decoded && (f.vk != f.ideal || f.expand_rgb || f.astc_bw)) {
        warn_once(W_FORMAT, "copy of format %#x texture (decoded or expanded on upload): skipped", t->d.format);
        return 0;
    }
    s->f = f;
    s->bpb = nvn_fmt_bpb(t->d.format, &s->bw, &s->bh);
    s->img = vk_texture_get(t);
    if (!s->img || !s->bpb) {
        warn_once(W_FORMAT, "copy of format %#x texture without an image: skipped", t->d.format);
        return 0;
    }
    const VkTexImage *img = s->img;
    if (img->aspect & VK_IMAGE_ASPECT_COLOR_BIT) s->aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    else if (img->aspect == VK_IMAGE_ASPECT_DEPTH_BIT) s->aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
    else {
        rt_fatal("vk: unsupported depth-stencil transfer op=%s format=%#x image_format=%d aspect=%#x "
                 "shape=%ux%ux%u levels=%u layers=%u samples=%u has_view=%d "
                 "view_format=%u/%u view_target=%u/%u mip=%u/%u/%u layer=%u/%u/%u dsmode=%u/%u "
                 "region=%d,%d,%d/%d,%d,%d",
                 operation, t->d.format, img->format, img->aspect, img->width, img->height, img->depth,
                 img->levels, img->layers, img->samples, has_v, v->set_format, v->format, v->set_target, v->target,
                 v->set_levels, v->base_level, v->nlevels, v->set_layers, v->min_layer, v->nlayers,
                 v->set_dsmode, v->dsmode, r->xoffset, r->yoffset, r->zoffset, r->width, r->height, r->depth);
        return 0;
    }
    s->level = has_v && v->set_levels ? v->base_level : 0;
    s->layer0 = has_v && v->set_layers ? v->min_layer : 0;
    uint32_t lw = max1(img->width >> s->level), lh = max1(img->height >> s->level);
    s->x = r->xoffset, s->y = r->yoffset, s->z = r->zoffset;
    s->nz = r->depth > 0 ? (uint32_t)r->depth : 1;
    s->w = r->width > 0 ? (uint32_t)r->width : defaults_to_level ? (s->x < (int32_t)lw ? lw - (uint32_t)s->x : 0) : 0;
    s->h = r->height > 0 ? (uint32_t)r->height : defaults_to_level ? (s->y < (int32_t)lh ? lh - (uint32_t)s->y : 0) : 0;
    int is3d = img->type == VK_IMAGE_TYPE_3D;
    uint32_t layers = is3d ? 1 : (uint32_t)s->z + s->nz, first = is3d ? 0 : s->layer0;
    if (s->level >= img->levels || s->x < 0 || s->y < 0 || s->z < 0 || !s->w || !s->h ||
        (uint64_t)s->x + s->w > lw || (uint64_t)s->y + s->h > lh || first + layers > img->layers ||
        (is3d && (uint64_t)s->z + s->nz > max1(img->depth >> s->level))) {
        warn_once(W_REGION, "copy region %d,%d,%d %ux%ux%u outside level %u of a %ux%u texture: skipped", s->x, s->y,
                  s->z, s->w, s->h, s->nz, s->level, img->width, img->height);
        return 0;
    }
    return 1;
}

static VkImageSubresourceLayers sub_layers(const Sub *s) {
    int is3d = s->img->type == VK_IMAGE_TYPE_3D;
    return (VkImageSubresourceLayers){s->aspect, s->level, is3d ? 0 : s->layer0 + (uint32_t)s->z, is3d ? 1 : s->nz};
}

static VkOffset3D sub_offset(const Sub *s) {
    return (VkOffset3D){s->x, s->y, s->img->type == VK_IMAGE_TYPE_3D ? s->z : 0};
}

static VkExtent3D sub_extent(const Sub *s) {
    return (VkExtent3D){s->w, s->h, s->img->type == VK_IMAGE_TYPE_3D ? s->nz : 1};
}

// D32F/S8 image copies use image aspects, never the guest's interleaved 8-byte
// buffer layout. The first observed HWAoI operation is an unscaled 2D copy with
// only a mip selection. Validate this path independently of the legacy resolver:
// no shifts before mip validation, no range widening beyond a view, no resolves.
static int depth_copy_sub(const tex_t *t, const view_t *v, int has_v, const NVNcopyRegion *r,
                          const VkTexImage *img, VkImageUsageFlags usage, Sub *s) {
    if (!t || t->d.format != NVN_FORMAT_DEPTH32F_STENCIL8 ||
        (t->d.target != NVN_TEXTURE_TARGET_2D && t->d.target != NVN_TEXTURE_TARGET_2D_ARRAY) ||
        !img || !img->image || img->format != VK_FORMAT_D32_SFLOAT_S8_UINT ||
        img->aspect != (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) ||
        img->type != VK_IMAGE_TYPE_2D || img->depth != 1 || img->samples != 1 ||
        !img->width || !img->height || !img->levels || img->levels > 32 || !img->layers ||
        (img->usage & usage) != usage) return 0;
    if (has_v && ((v->set_format && v->format != t->d.format) ||
                  (v->set_target && v->target != t->d.target) || v->set_swizzle || v->set_dsmode)) return 0;
    const uint32_t level = has_v && v->set_levels ? v->base_level : 0;
    const uint32_t layer = has_v && v->set_layers ? v->min_layer : 0;
    if (level >= img->levels || level >= 32 || layer >= img->layers) return 0;
    // Zero view counts mean the remaining levels/layers, as in get_view.
    const uint32_t levels = has_v && v->set_levels && v->nlevels ? v->nlevels : img->levels - level;
    const uint32_t layers = has_v && v->set_layers && v->nlayers ? v->nlayers : img->layers - layer;
    if (levels > img->levels - level || layers > img->layers - layer ||
        r->xoffset < 0 || r->yoffset < 0 || r->zoffset < 0 || r->width < 0 || r->height < 0 || r->depth < 0) return 0;
    const uint32_t width = max1(img->width >> level), height = max1(img->height >> level);
    if ((uint32_t)r->xoffset >= width || (uint32_t)r->yoffset >= height) return 0;
    const uint32_t w = r->width ? (uint32_t)r->width : width - (uint32_t)r->xoffset;
    const uint32_t h = r->height ? (uint32_t)r->height : height - (uint32_t)r->yoffset;
    const uint32_t nz = r->depth ? (uint32_t)r->depth : 1;
    if ((uint64_t)(uint32_t)r->xoffset + w > width || (uint64_t)(uint32_t)r->yoffset + h > height ||
        (uint64_t)(uint32_t)r->zoffset + nz > layers) return 0;
    memset(s, 0, sizeof *s);
    s->img = img, s->aspect = img->aspect, s->level = level, s->layer0 = layer;
    s->x = r->xoffset, s->y = r->yoffset, s->z = r->zoffset, s->w = w, s->h = h, s->nz = nz;
    return 1;
}

static _Noreturn void depth_copy_fail(const p_copy_t2t *p, const char *reason) {
    rt_fatal("vk: unsupported depth-stencil T2T (%s): flags=%#x format=%#x/%#x "
             "views=%u/%u mip=%u/%u,%u/%u layer=%u/%u,%u/%u "
             "src_region=%d,%d,%d/%d,%d,%d dst_region=%d,%d,%d/%d,%d,%d",
             reason, (unsigned)p->flags, p->src ? p->src->d.format : 0, p->dst ? p->dst->d.format : 0,
             p->has_sv, p->has_dv, p->sv.base_level, p->sv.nlevels, p->dv.base_level, p->dv.nlevels,
             p->sv.min_layer, p->sv.nlayers, p->dv.min_layer, p->dv.nlayers,
             p->sr.xoffset, p->sr.yoffset, p->sr.zoffset, p->sr.width, p->sr.height, p->sr.depth,
             p->dr.xoffset, p->dr.yoffset, p->dr.zoffset, p->dr.width, p->dr.height, p->dr.depth);
}

static int copy_depth_stencil(VkExec *ex, const p_copy_t2t *p) {
    if (!combined_depth_stencil(p->src) && !combined_depth_stencil(p->dst)) return 0;
    if (!p->src || !p->dst || p->flags || p->src->d.format != NVN_FORMAT_DEPTH32F_STENCIL8 ||
        p->dst->d.format != p->src->d.format) depth_copy_fail(p, "formats or flags");
    const uint64_t sa = (uintptr_t)p->src->mem, da = (uintptr_t)p->dst->mem;
    if (!sa || !da || !p->src->L.size || !p->dst->L.size ||
        p->src->L.size > UINT64_MAX - sa || p->dst->L.size > UINT64_MAX - da ||
        (sa <= da ? da - sa < p->src->L.size : sa - da < p->dst->L.size))
        depth_copy_fail(p, "overlapping or unknown guest storage");
    const VkTexImage *si = vk_texture_get(p->src), *di = vk_texture_get(p->dst);
    Sub s, d;
    if (!depth_copy_sub(p->src, &p->sv, p->has_sv, &p->sr, si, VK_IMAGE_USAGE_TRANSFER_SRC_BIT, &s) ||
        !depth_copy_sub(p->dst, &p->dv, p->has_dv, &p->dr, di, VK_IMAGE_USAGE_TRANSFER_DST_BIT, &d))
        depth_copy_fail(p, "image, view or region");
    // Unbound images own independent allocations in create_tex. Distinct virtual
    // guest addresses would not prove nonaliasing for physical-pool bound images.
    if (si->bound || di->bound || si->image == di->image) depth_copy_fail(p, "bound or identical images");
    if (s.w != d.w || s.h != d.h || s.nz != d.nz) depth_copy_fail(p, "unequal extents");
    // Vulkan 1.0 VkImageSubresourceLayers permits DEPTH|STENCIL together. Both
    // subresources must name the same aspects and compatible depth/stencil formats:
    // https://docs.vulkan.org/refpages/latest/refpages/source/VkImageSubresourceLayers.html
    // https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdCopyImage.html
    VkImageCopy copy = {sub_layers(&s), sub_offset(&s), sub_layers(&d), sub_offset(&d), sub_extent(&s)};
    vk_exec_transfer_barrier(ex);
    vkCmdCopyImage(ex->cb, si->image, VK_IMAGE_LAYOUT_GENERAL, di->image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
    ex->recorded++;
    vk_texture_gpu_written(p->dst);
    return 1;
}

// Buffer side of a texture <-> buffer copy: bytes covered, pitches, Vulkan buffer span (a VRAM mirror when the pool
// has one).
static int buffer_side(const VkExec *ex, const Sub *s, uint64_t addr, uint64_t *size, VkBufferImageCopy *c,
                       VkMemSpan *span) {
    uint32_t wb = (s->w + (uint32_t)s->bw - 1) / (uint32_t)s->bw, hb = (s->h + (uint32_t)s->bh - 1) / (uint32_t)s->bh;
    uint64_t row = ex->copy_stride > 0 ? (uint64_t)ex->copy_stride : (uint64_t)wb * (uint64_t)s->bpb;
    if (row % (uint64_t)s->bpb || row < (uint64_t)wb * (uint64_t)s->bpb) {
        warn_once(W_REGION, "buffer copy row stride %llu does not fit %u blocks of %d bytes: skipped",
                  (unsigned long long)row, wb, s->bpb);
        return 0;
    }
    if (!wb || !hb || !s->nz || ex->copy_stride < 0 || ex->copy_image_stride < 0 ||
        row > UINT64_MAX / hb || row / (uint64_t)s->bpb > UINT32_MAX / (uint32_t)s->bw)
        rt_fatal("vk: invalid or overflowing texture copy stride");
    uint64_t img = ex->copy_image_stride ? (uint64_t)ex->copy_image_stride : row * hb;
    // VkBufferImageCopy expresses a slice pitch as an integral number of block
    // rows. Other layouts require separate slice commands and fail explicitly.
    if (img < row * hb || img % row || img / row > UINT32_MAX / (uint32_t)s->bh)
        rt_fatal("vk: unsupported copy image stride %llu for row %llu and %u block rows",
                 (unsigned long long)img, (unsigned long long)row, hb);
    uint64_t tail = row * (hb - 1) + (uint64_t)wb * (uint64_t)s->bpb;
    if (s->nz > 1 && img > (UINT64_MAX - tail) / (s->nz - 1))
        rt_fatal("vk: texture copy buffer extent overflows");
    *size = img * (s->nz - 1) + tail;
    VkMemSpan m;
    if (!addr || !vk_mem_resolve(addr, *size, &m) || m.avail < *size) {
        warn_once(W_BUFFER, "texture copy buffer %#llx (%llu bytes) is not one backed span: skipped",
                  (unsigned long long)addr, (unsigned long long)*size);
        return 0;
    }
    VK_MEM_PICK(m);
    *span = m;
    *c = (VkBufferImageCopy){.bufferOffset = m.offset, .bufferRowLength = (uint32_t)(row / (uint64_t)s->bpb) * (uint32_t)s->bw,
                             .bufferImageHeight = (uint32_t)(img / row) * (uint32_t)s->bh, .imageSubresource = sub_layers(s),
                             .imageOffset = sub_offset(s), .imageExtent = sub_extent(s)};
    return 1;
}

static void copy_buffer_image(VkExec *ex, const p_copy_b2t *p, int to_image) {
    if (combined_depth_stencil(p->tex))
        depth_copy_diag(ex, to_image ? "B2T" : "T2B", "image", p->tex, &p->view, p->has_view, &p->r, p->flags, p->src);
    Sub s;
    if (!sub_resolve(p->tex, &p->view, p->has_view, &p->r, 1, to_image, &s, to_image ? "B2T" : "T2B")) return;
    uint64_t size;
    VkBufferImageCopy c;
    VkMemSpan m;
    if (!buffer_side(ex, &s, p->src, &size, &c, &m)) return;
    vk_mem_count(m.cls, to_image ? VK_MUSE_COPY_SRC : VK_MUSE_GPU_WRITE, size);
    int written = 0;
    if (to_image && s.f.astc_bw && vk_astc_gpu()) {
        vk_exec_barrier(ex);
        uint32_t wb = (s.w + (uint32_t)s.bw - 1) / (uint32_t)s.bw, hb = (s.h + (uint32_t)s.bh - 1) / (uint32_t)s.bh;
        uint64_t tight_row = (uint64_t)wb * (uint64_t)s.bpb;
        // vk_astc_record takes tight block rows (no row pitch); fall back to the skip warning on non-tight rows or layer strides.
        if ((ex->copy_stride > 0 && (uint64_t)ex->copy_stride != tight_row) ||
            (ex->copy_image_stride > 0 && (uint64_t)ex->copy_image_stride != tight_row * ((s.h + s.bh - 1) / s.bh)) ||
            (c.bufferRowLength && c.bufferRowLength != wb * (uint32_t)s.bw) ||
            (c.bufferImageHeight && c.bufferImageHeight != hb * (uint32_t)s.bh)) {
            warn_once(W_FORMAT, "copy of format %#x texture (non-tight stride): skipped", p->tex->d.format);
            return;
        }
        VkAstcRegion *ar = calloc(s.nz, sizeof *ar);
        if (!ar) return;
        uint64_t img_bytes = tight_row * (uint64_t)hb;
        int is3d = s.img->type == VK_IMAGE_TYPE_3D;
        for (uint32_t z = 0; z < s.nz; z++) {
            ar[z] = (VkAstcRegion){
                .src = m.offset + z * img_bytes,
                .w = s.w,
                .h = s.h,
                .slices = 1,
                .level = s.level,
                .layer = is3d ? 0 : s.layer0 + (uint32_t)s.z + z,
                .offset = (VkOffset3D){s.x, s.y, is3d ? s.z + (int32_t)z : 0}
            };
        }
        written = vk_astc_record(ex->cb, m.buffer, 0, ar, (int)s.nz, s.f.astc_bw, s.f.astc_bh, s.f.astc_srgb, s.f.astc_bc,
                                 s.img->image, s.aspect, VK_NULL_HANDLE);
        free(ar);
        if (!written) {
            warn_once(W_FORMAT, "ASTC compute copy of format %#x texture failed to record: skipped", p->tex->d.format);
            return;
        }
        vk_exec_draw_new_cb();
        ex->dirty = VK_EXEC_DIRTY_ALL;
        vk_exec_barrier(ex);
    } else if (to_image && (s.f.vk != s.f.ideal || s.f.expand_rgb || s.f.astc_bw)) {
        warn_once(W_FORMAT, "copy of format %#x texture (decoded or expanded on upload): skipped", p->tex->d.format);
        return;
    } else if (to_image) {
        vk_exec_transfer_barrier(ex);
        vkCmdCopyBufferToImage(ex->cb, m.buffer, s.img->image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
        written = 1;
    } else {
        if (s.f.vk != s.f.ideal || s.f.expand_rgb || s.f.astc_bw) {
            warn_once(W_FORMAT, "readback of format %#x texture (decoded or expanded on upload): skipped", p->tex->d.format);
            return;
        }
        vk_exec_transfer_barrier(ex);
        vkCmdCopyImageToBuffer(ex->cb, s.img->image, VK_IMAGE_LAYOUT_GENERAL, m.buffer, 1, &c);
        written = 1;
    }
    ex->recorded++;
    if (to_image) {
        if (written) vk_texture_gpu_written(p->tex);
    } else {
        vk_mem_gpu_wrote(&m, size), note_gpu_write(ex, p->src, size);
    }
}

// Decoded ASTC copies operate on host RGBA8 texels, not on the guest's compressed blocks. Keep their view and
// block-edge checks separate from the native-format path, which also supports blits, resolves and other targets.
static int decoded_astc_sub(const tex_t *t, const view_t *v, int has_v, const NVNcopyRegion *r,
                            const TexVkFormat *f, const VkTexImage *img, Sub *s) {
    if (!img || (t->d.target != NVN_TEXTURE_TARGET_2D && t->d.target != NVN_TEXTURE_TARGET_2D_ARRAY) ||
        img->type != VK_IMAGE_TYPE_2D || img->samples != 1 || img->aspect != VK_IMAGE_ASPECT_COLOR_BIT ||
        img->format != f->vk || !img->image || img->bound ||
        (img->usage & (VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)) !=
            (VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)) return 0;
    if (has_v && (v->set_format || v->set_target || v->set_swizzle || v->set_dsmode)) return 0;
    memset(s, 0, sizeof *s);
    s->img = img, s->aspect = VK_IMAGE_ASPECT_COLOR_BIT, s->f = *f;
    s->level = has_v && v->set_levels ? v->base_level : 0;
    s->layer0 = has_v && v->set_layers ? v->min_layer : 0;
    uint32_t levels = has_v && v->set_levels ? v->nlevels : img->levels;
    uint32_t layers = has_v && v->set_layers ? v->nlayers : img->layers;
    // Validate before shifting, and bound the complete view as well as the one selected mip/region.
    if (s->level >= img->levels || s->level >= 32 || !levels || levels > img->levels - s->level ||
        s->layer0 >= img->layers || !layers || layers > img->layers - s->layer0 ||
        r->xoffset < 0 || r->yoffset < 0 || r->zoffset < 0 || r->width < 0 || r->height < 0 || r->depth < 0) return 0;
    uint32_t w = max1(img->width >> s->level), h = max1(img->height >> s->level);
    s->x = r->xoffset, s->y = r->yoffset, s->z = r->zoffset;
    if ((uint32_t)s->x >= w || (uint32_t)s->y >= h) return 0;
    s->w = r->width ? (uint32_t)r->width : w - (uint32_t)s->x;
    s->h = r->height ? (uint32_t)r->height : h - (uint32_t)s->y;
    s->nz = r->depth ? (uint32_t)r->depth : 1;
    if ((uint64_t)s->x + s->w > w || (uint64_t)s->y + s->h > h || (uint64_t)s->z + s->nz > layers) return 0;
    // An incomplete ASTC block is legal only at that mip's edge on both sides of the copy.
    if (s->x % f->astc_bw || s->y % f->astc_bh ||
        (s->w % f->astc_bw && (uint32_t)s->x + s->w != w) ||
        (s->h % f->astc_bh && (uint32_t)s->y + s->h != h)) return 0;
    return 1;
}

// Returns one for decoded-ASTC sources, including deliberate unsupported skips. Native ASTC and all other source
// formats continue through copy_t2t unchanged. In create_tex, !bound means a separate vmaCreateImage allocation;
// different guest ranges alone would not prove nonaliasing for images bound into a pool.
static int copy_decoded_astc(VkExec *ex, const p_copy_t2t *p) {
    if (!p->src || p->src->d.format < 0x79 || p->src->d.format > 0x94) return 0;
    TexVkFormat f;
    if (!tex_vk_format(p->src->d.format, &f) || !f.astc_bw) return 0;
    if (!p->dst || p->src->d.format != p->dst->d.format || f.astc_bc || p->flags ||
        (f.vk != VK_FORMAT_R8G8B8A8_UNORM && f.vk != VK_FORMAT_R8G8B8A8_SRGB)) {
        warn_once(W_COPY, "decoded ASTC copy requires matching RGBA8 formats and no copy flags: skipped");
        return 1;
    }
    uint64_t sa = (uintptr_t)p->src->mem, da = (uintptr_t)p->dst->mem;
    if (!sa || !da || !p->src->L.size || !p->dst->L.size ||
        (sa <= da ? da - sa < p->src->L.size : sa - da < p->dst->L.size)) {
        warn_once(W_COPY, "decoded ASTC copy between overlapping guest storage: skipped");
        return 1;
    }
    const VkTexImage *si = vk_texture_get(p->src), *di = vk_texture_get(p->dst);
    Sub s, d;
    if (!decoded_astc_sub(p->src, &p->sv, p->has_sv, &p->sr, &f, si, &s) ||
        !decoded_astc_sub(p->dst, &p->dv, p->has_dv, &p->dr, &f, di, &d) || si->image == di->image ||
        s.w != d.w || s.h != d.h || s.nz != d.nz) {
        warn_once(W_COPY, "decoded ASTC copy requires distinct non-bound 2D images, valid views/block regions and equal extents: skipped");
        return 1;
    }
    vk_exec_transfer_barrier(ex);
    VkImageCopy cp = {sub_layers(&s), sub_offset(&s), sub_layers(&d), sub_offset(&d), sub_extent(&s)};
    vkCmdCopyImage(ex->cb, si->image, VK_IMAGE_LAYOUT_GENERAL, di->image, VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
    ex->recorded++;
    vk_texture_gpu_written(p->dst);
    return 1;
}

static void copy_t2t(VkExec *ex, const p_copy_t2t *p) {
    if (combined_depth_stencil(p->src) || combined_depth_stencil(p->dst)) {
        depth_copy_diag(ex, "T2T", "src", p->src, &p->sv, p->has_sv, &p->sr, p->flags, 0);
        depth_copy_diag(ex, "T2T", "dst", p->dst, &p->dv, p->has_dv, &p->dr, p->flags, 0);
    }
    if (copy_depth_stencil(ex, p)) return;
    if (copy_decoded_astc(ex, p)) return;
    Sub s, d;
    if (!sub_resolve(p->src, &p->sv, p->has_sv, &p->sr, 1, 0, &s, "T2T/src")) return;
    if (!sub_resolve(p->dst, &p->dv, p->has_dv, &p->dr, 1, 0, &d, "T2T/dst")) return;
    d.nz = s.nz;
    int same_size = s.w == d.w && s.h == d.h;
    int same_format = s.img->format == d.img->format;
    if (s.img->samples != d.img->samples && !(s.img->samples > 1 && d.img->samples == 1 && same_size && same_format)) {
        warn_once(W_COPY, "texture copy between %u and %u samples: skipped", s.img->samples, d.img->samples);
        return;
    }
    if (s.aspect != d.aspect || (s.aspect != VK_IMAGE_ASPECT_COLOR_BIT && !same_format)) {
        warn_once(W_COPY, "texture copy between formats %#x and %#x: skipped", p->src->d.format, p->dst->d.format);
        return;
    }
    VkImageSubresourceLayers sl = sub_layers(&s), dl = sub_layers(&d);
    vk_exec_transfer_barrier(ex);
    if (s.img->samples > 1 && d.img->samples == 1) {
        VkImageResolve rv = {sl, sub_offset(&s), dl, sub_offset(&d), sub_extent(&s)};
        vkCmdResolveImage(ex->cb, s.img->image, VK_IMAGE_LAYOUT_GENERAL, d.img->image, VK_IMAGE_LAYOUT_GENERAL, 1, &rv);
    } else if (same_size && same_format) {
        VkImageCopy cp = {sl, sub_offset(&s), dl, sub_offset(&d), sub_extent(&s)};
        vkCmdCopyImage(ex->cb, s.img->image, VK_IMAGE_LAYOUT_GENERAL, d.img->image, VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
    } else {   // scaled or converting copy: nearest, or linear when asked for (colour only)
        int is3d = s.img->type == VK_IMAGE_TYPE_3D;
        VkImageBlit bl = {.srcSubresource = sl, .dstSubresource = dl};
        bl.srcOffsets[0] = sub_offset(&s);
        bl.srcOffsets[1] = (VkOffset3D){s.x + (int32_t)s.w, s.y + (int32_t)s.h, is3d ? s.z + (int32_t)s.nz : 1};
        bl.dstOffsets[0] = sub_offset(&d);
        bl.dstOffsets[1] = (VkOffset3D){d.x + (int32_t)d.w, d.y + (int32_t)d.h, is3d ? d.z + (int32_t)d.nz : 1};
        int linear = (p->flags & NVN_COPY_FLAGS_LINEAR_FILTER_BIT) && s.aspect == VK_IMAGE_ASPECT_COLOR_BIT;
        vkCmdBlitImage(ex->cb, s.img->image, VK_IMAGE_LAYOUT_GENERAL, d.img->image, VK_IMAGE_LAYOUT_GENERAL, 1, &bl,
                       linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
    }
    ex->recorded++;
    vk_texture_gpu_written(p->dst);
}

// ---- buffer to buffer

static void copy_b2b(VkExec *ex, const p_copy_b2b *p) {
    uint64_t src = p->src, dst = p->dst, left = p->size;
    int started = 0;
    while (left) {
        VkMemSpan s, d;
        if (!vk_mem_resolve(src, 1, &s) || !vk_mem_resolve(dst, 1, &d)) {
            warn_once(W_BUFFER, "buffer copy %#llx -> %#llx (%llu bytes) leaves backed memory: rest skipped",
                      (unsigned long long)p->src, (unsigned long long)p->dst, (unsigned long long)p->size);
            break;
        }
        uint64_t n = left < s.avail ? left : s.avail;
        if (n > d.avail) n = d.avail;
        s.need = d.need = n;
        VK_MEM_PICK(s);
        VK_MEM_PICK(d);
        if (s.buffer == d.buffer && s.offset < d.offset + n && d.offset < s.offset + n) {
            warn_once(W_OVERLAP, "buffer copy %#llx -> %#llx overlaps within one buffer: skipped",
                      (unsigned long long)p->src, (unsigned long long)p->dst);
            break;
        }
        if (!started) vk_exec_transfer_barrier(ex), started = 1;
        VkBufferCopy bc = {s.offset, d.offset, n};
        vkCmdCopyBuffer(ex->cb, s.buffer, d.buffer, 1, &bc);
        vk_mem_gpu_wrote(&d, n);
        ex->recorded++;
        vk_mem_count(s.cls, VK_MUSE_COPY_SRC, n);
        vk_mem_count(d.cls, VK_MUSE_GPU_WRITE, n);
        src += n, dst += n, left -= n;
    }
    if (started) note_gpu_write(ex, p->dst, p->size - left);
}

// ---- buffer fills (ClearBuffer, and ReportValue as a 4-byte one): vkCmdFillBuffer in GPU order after a full
// barrier, so the value lands after earlier work, as NVN's semaphore release does; CPU-visible ranges go to
// vk_guest_written at the fence, as copies do. Works in CPU-invisible pools.

static void clear_buf(VkExec *ex, const p_clear_buf *p) {
    if ((p->addr | p->size) & 3) {
        warn_once(W_BUFFER, "buffer fill at %#llx of %llu bytes is not 4-byte aligned: skipped", (unsigned long long)p->addr,
                  (unsigned long long)p->size);
        return;
    }
    uint64_t dst = p->addr, left = p->size;
    int started = 0;
    while (left) {
        VkMemSpan d;
        if (!vk_mem_resolve(dst, 1, &d) || d.offset % 4) {
            warn_once(W_BUFFER, "buffer fill at %#llx (%llu bytes) leaves backed memory: rest skipped",
                      (unsigned long long)p->addr, (unsigned long long)p->size);
            break;
        }
        uint64_t n = left < d.avail ? left : d.avail & ~3ull;
        if (!n) break;
        if (!started) vk_exec_pass_end(ex), vk_exec_barrier(ex), started = 1;
        d.need = n;
        VK_MEM_PICK(d);
        vkCmdFillBuffer(ex->cb, d.buffer, d.offset, n, p->value);
        vk_mem_gpu_wrote(&d, n);
        ex->recorded++;
        vk_mem_count(d.cls, VK_MUSE_GPU_WRITE, n);
        dst += n, left -= n;
    }
    if (started) note_gpu_write(ex, p->addr, p->size - left);
}

// ---- texture clears

static int int_format(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R8_UINT: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_R8_SINT:
    case VK_FORMAT_R8G8_SINT: case VK_FORMAT_R8G8B8A8_SINT: case VK_FORMAT_R16_UINT: case VK_FORMAT_R16G16_UINT:
    case VK_FORMAT_R16G16B16A16_UINT: case VK_FORMAT_R16_SINT: case VK_FORMAT_R16G16_SINT:
    case VK_FORMAT_R16G16B16A16_SINT: case VK_FORMAT_R32_UINT: case VK_FORMAT_R32G32_UINT:
    case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_R32_SINT: case VK_FORMAT_R32G32_SINT:
    case VK_FORMAT_R32G32B32A32_SINT: case VK_FORMAT_A2B10G10R10_UINT_PACK32:
        return 1;
    default: return 0;
    }
}

// Whole levels only (vkCmdClear*Image has no rectangle); partial regions, channel masks and a view that reinterprets
// the format are skipped (MacNativeGames does not replay them either, nvn_mtl.m).
static void clear_tex(VkExec *ex, const p_clear_tex *p) {
    const tex_t *t = p->tex;
    if (!t) return;
    if (combined_depth_stencil(t))
        depth_copy_diag(ex, p->is_uint ? "CLEAR_UI" : "CLEAR_F", "image", t, &p->view, p->has_view, &p->r, p->mask, 0);
    Sub s;
    if (!sub_resolve(t, &p->view, p->has_view, &p->r, 1, 0, &s, p->is_uint ? "CLEAR_UI" : "CLEAR_F")) return;
    const VkTexImage *img = s.img;
    int is3d = img->type == VK_IMAGE_TYPE_3D;
    uint32_t lw = max1(img->width >> s.level), lh = max1(img->height >> s.level);
    int reformat = p->has_view && p->view.set_format && p->view.format != t->d.format;
    if (s.x || s.y || s.w != lw || s.h != lh || (p->mask & 0xf) != 0xf || reformat ||
        (is3d && (s.z || s.nz != max1(img->depth >> s.level)))) {
        warn_once(W_CLEAR, "texture clear of region %d,%d %ux%u mask %#x (level %ux%u, view format change %d): skipped",
                  s.x, s.y, s.w, s.h, p->mask, lw, lh, reformat);
        return;
    }
    VkImageSubresourceRange rng = {img->aspect, s.level, 1, is3d ? 0 : s.layer0 + (uint32_t)s.z, is3d ? 1 : s.nz};
    if (img->aspect & VK_IMAGE_ASPECT_COLOR_BIT) {
        rng.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        VkClearColorValue cv;
        if (int_format(img->format) != (p->is_uint != 0)) {
            warn_once(W_CLEAR, "texture clear value kind (uint %d) does not match format %d: skipped", p->is_uint, (int)img->format);
            return;
        }
        memcpy(&cv, &p->c, sizeof cv);
        vk_exec_pass_end(ex);
        vk_exec_barrier(ex);
        vkCmdClearColorImage(ex->cb, img->image, VK_IMAGE_LAYOUT_GENERAL, &cv, 1, &rng);
    } else {
        int both = (img->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) && (img->aspect & VK_IMAGE_ASPECT_STENCIL_BIT);
        VkClearDepthStencilValue dv = {0, 0};
        if (img->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) dv.depth = p->c.f[0];
        if (img->aspect & VK_IMAGE_ASPECT_STENCIL_BIT) dv.stencil = both ? p->c.u[1] : p->c.u[0];
        vk_exec_pass_end(ex);
        vk_exec_barrier(ex);
        vkCmdClearDepthStencilImage(ex->cb, img->image, VK_IMAGE_LAYOUT_GENERAL, &dv, 1, &rng);
    }
    ex->recorded++;
    vk_texture_gpu_written(t);
}

void vk_exec_op_xfer(VkExec *ex, uint32_t op, const void *payload) {
    switch (op) {
    case OP_COPY_B2B: copy_b2b(ex, payload); break;
    case OP_COPY_B2T: copy_buffer_image(ex, payload, 1); break;
    case OP_COPY_T2B: copy_buffer_image(ex, payload, 0); break;   // p_copy_b2t: src holds the destination address
    case OP_COPY_T2T: copy_t2t(ex, payload); break;
    case OP_CLEAR_TEX: clear_tex(ex, payload); break;
    case OP_SIGNAL_EVENT: signal_event(ex, payload); break;
    case OP_REPORT_COUNTER: report_counter(ex, payload); break;
    case OP_RESET_COUNTER: reset_counter(ex, payload); break;
    case OP_CLEAR_BUF: clear_buf(ex, payload); break;
    case OP_RENDER_ENABLE: ex->render_disabled = !((const p_flag *)payload)->value; break;
    case OP_RENDER_COND:
        ex->render_cond = *(const p_render_cond *)payload;
        ex->has_render_cond = 1;
        ex->render_disabled = !cond_enabled(payload);
        break;
    default: rt_fatal("vk: op %s is not a transfer", nvn_op_name(op));
    }
}
