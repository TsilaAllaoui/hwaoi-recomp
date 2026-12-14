"""Count the commands emitted by the real draw-state and vertex binding paths."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
CC = Path(os.environ.get("HWAOI_TOOLS", "F:") + "/llvm-mingw/bin/clang.exe")
DEPS = Path(os.environ.get("HWAOI_TEST_DEPS", "F:/TotKDependencies/runtime/deps"))


@unittest.skipUnless(CC.is_file() and (DEPS / "include/vulkan/vulkan.h").is_file(), "local Clang and Vulkan headers required")
class DrawReplayTests(unittest.TestCase):
    def compile_and_run(self, source):
        with tempfile.TemporaryDirectory(prefix="hwaoi-draw-replay-") as tmp:
            path = Path(tmp) / "test.c"
            exe = path.with_suffix(".exe")
            path.write_text(source, encoding="utf-8")
            subprocess.run([str(CC), "-O2", "-I", str(ROOT / "runtime"), "-I", str(DEPS / "include"),
                            "-I", str(DEPS / "include/vma"), str(path), "-o", str(exe)], check=True, timeout=30)
            subprocess.run([str(exe)], check=True, timeout=10)

    def test_dynamic_state_only_emits_changes(self):
        pipeline = (ROOT / "runtime/vk_pipeline.c").read_text(encoding="utf-8")
        body = pipeline[pipeline.index("static int vertex_input_same("):pipeline.index("// ---- statistics, persistence")]
        commands = "CullMode FrontFace PrimitiveTopology DepthTestEnable DepthWriteEnable DepthCompareOp StencilTestEnable StencilOp DepthBiasEnable RasterizerDiscardEnable PrimitiveRestartEnable".split()
        intercept = "\n".join(f"#undef vkCmdSet{cmd}\n#define vkCmdSet{cmd}(...) calls++" for cmd in commands)
        self.compile_and_run(r'''
#include <assert.h>
#include <string.h>
#include "vk.h"
static int calls, vertex_calls, mask_calls;
static VkColorComponentFlags mask1;
static struct { int dyn_vi, dyn_clamp, dyn_poly, dyn_a2c, dyn_blend_en, dyn_blend_eq, dyn_wmask, f_dual_src; }
    P = {1, 1, 1, 1, 1, 1, 1, 1};
struct GfxShader { uint32_t mask; uint8_t type; };
typedef struct { uint32_t n_bind, n_attr; int b, a; } VtxInput;
static int ensure_init(void) { return 1; }
static VkFormat zero_format(int type) { return (VkFormat)type; }
VkFormat vk_vertex_format(int fmt, int *type) { return (VkFormat)fmt; }
uint32_t gfx_shader_inputs(const GfxShader *s, GfxShaderIo io[32]) { io[0].type = s->type; return s->mask; }
#define vertex_input(s, v) ((void)(s), (void)(v))
#define rec_vertex_input(...) (++calls, ++vertex_calls)
#define rec_bool(...) calls++
#define rec_polygon_mode(...) calls++
#define rec_blend_enable(...) calls++
#define rec_blend_equation(...) calls++
#define rec_write_mask(fn, cb, first, n, wm) (++calls, ++mask_calls, mask1 = (wm)[1])
#define target_count(s) ((s)->color_fmt[1] ? 2 : !!(s)->color_fmt[0])
#define blendable(f) ((f) != 0)
#define target_format(f, a, b) (f)
#define blend_factor(f) ((VkBlendFactor)(f))
#define blend_op(o) ((VkBlendOp)(o))
static uint32_t target_wmask(const VkPipeState *s, int index) {
    return !s->fs || (s->fs->mask & (1u << index)) ? s->chmask.mask >> (4 * index) & 0xf : 0;
}
''' + intercept + "\n" + body + r'''
int main(void) {
    const GfxShader vs = {1, 1}, variant = {1, 1}, int_input = {1, 2};
    const GfxShader fs = {3, 0}, one_output = {1, 0};
    VkPipeState before = {.vs = &vs, .fs = &fs, .color_fmt = {1, 1}};
    before.chmask.mask = 0xff;
    vk_pipeline_set_dynamic(NULL, &before, NULL);
    assert(calls == 19 && vertex_calls == 1 && mask_calls == 1 && mask1 == 15);

    VkPipeState after = before;
    after.vs = &variant;
    for (int i = 0; i < 1024; i++) vk_pipeline_set_dynamic(NULL, &after, &before);
    assert(calls == 19);
    after.ds.dt = 1;
    vk_pipeline_set_dynamic(NULL, &after, &before);
    assert(calls == 20);

    before = after;
    after.vs = &int_input;
    after.fs = &one_output;
    vk_pipeline_set_dynamic(NULL, &after, &before);
    assert(calls == 22 && vertex_calls == 2 && mask_calls == 2 && !mask1);
    vk_pipeline_set_dynamic(NULL, &after, NULL);
    assert(calls == 41 && vertex_calls == 3 && mask_calls == 3);
}
''')

    def test_vertex_binds_cover_only_modified_streams(self):
        replay = (ROOT / "runtime/vk_exec_draw.c").read_text(encoding="utf-8")
        start = replay.index("static struct {\n    VkPipeline pipe")
        cache = replay[start:replay.index("    uint8_t support", start)] + "} B;\n"
        body = replay[replay.index("static void bind_vertex_buffers("):replay.index("// TOTK_PIPE_SKIP")]
        self.compile_and_run(r'''
#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include "vk_exec.h"
#include "memx.h"
int vk_memx_mode = 1;
void vk_memx_bad(const char *file, int line, size_t n) { abort(); }
unsigned rt_trace;
static const struct { VkBuffer zbuf; } Z = {(VkBuffer)(uintptr_t)1};
#define ZERO_BYTES 4096
#undef VK_MEM_USE
#define VK_MEM_USE(sp) ((void)(sp))
static unsigned calls, first_bound, bound_count;
static int dynamic = 1, resolutions;
static uint64_t gen = 1, snapshot_gen = 1;
int vk_pipeline_vertex_input_dynamic(void) { return dynamic; }
uint64_t vk_mem_gen(void) { return gen; }
uint64_t vk_vertex_cache_generation(void) { return snapshot_gen; }
int vk_vertex_cache_lookup(unsigned b, VkDescriptorBufferInfo *info) {
    if (b != 4 || snapshot_gen == 1) return 0;
    *info = (VkDescriptorBufferInfo){(VkBuffer)(uintptr_t)10, 0, 64};
    return 1;
}
int vk_mem_resolve(uint64_t addr, uint64_t size, VkMemSpan *sp) {
    *sp = (VkMemSpan){.buffer = (VkBuffer)(uintptr_t)gen, .offset = addr, .avail = 4096};
    resolutions++;
    return 1;
}
void vk_mem_count(int cls, int use, uint64_t size) {}
void vk_mem_bound_note(void *pool) {}
#undef vkCmdBindVertexBuffers2
#define vkCmdBindVertexBuffers2(cb, lo, n, vb, vo, vsz, str) (calls++, first_bound = (lo), bound_count = (n))
''' + cache + body + r'''
int main(void) {
    static VkExec ex;
    ex.vbuf[4] = (NVNbufferRange){16, 64};
    bind_vertex_buffers(&ex);
    assert(calls == 1 && first_bound == 0 && bound_count == 17 && resolutions == 1);
    for (int i = 0; i < 1024; i++) bind_vertex_buffers(&ex);
    assert(calls == 1 && resolutions == 1);
    ex.vbuf[4].address = 128;
    bind_vertex_buffers(&ex);
    assert(calls == 2 && first_bound == 4 && bound_count == 1 && resolutions == 2);
    snapshot_gen++;
    bind_vertex_buffers(&ex);
    assert(calls == 3 && first_bound == 4 && bound_count == 1 && B.vb[4] == (VkBuffer)(uintptr_t)10);
    snapshot_gen = 1;
    gen += 2;
    bind_vertex_buffers(&ex);
    assert(calls == 4 && first_bound == 4 && bound_count == 1 && resolutions == 3);
    dynamic = 0;
    ex.pipe.vstream[5].stride = 24;
    bind_vertex_buffers(&ex);
    assert(calls == 5 && first_bound == 5 && bound_count == 1 && B.vstr[5] == 24);
    memset(&B, 0, sizeof B);
    bind_vertex_buffers(&ex);
    assert(calls == 6 && first_bound == 0 && bound_count == 17);
}
''')

    def test_split_command_slots_reclaim_only_finished_submissions(self):
        sync = (ROOT / "runtime/vk_sync.c").read_text(encoding="utf-8")
        slot = next(line for line in sync.splitlines() if line.startswith("typedef struct { VkCommandBuffer cb;"))
        allocator = sync[sync.index("static void reclaim_slots("):sync.index("static CmdSlot *take_slot(")]
        self.compile_and_run(r'''
#include <assert.h>
#include <limits.h>
#include <stdlib.h>
#include "vk.h"
''' + slot + r'''
static CmdSlot *slots;
static int nslots, slot_cap, slot_free=-1, slot_head=-1, slot_tail=-1;
static uint64_t gpu_reached, slot_probe_fence, driver;
static VkCommandPool cmd_pool;
static unsigned queries, allocations;
void rt_fatal(const char *fmt, ...) {(void)fmt;abort();}
VKAPI_ATTR VkResult VKAPI_CALL vkGetSemaphoreCounterValue(VkDevice d,VkSemaphore s,uint64_t *value) {
    (void)d;(void)s;queries++;*value=driver;return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL vkAllocateCommandBuffers(VkDevice d,const VkCommandBufferAllocateInfo *a,VkCommandBuffer *b) {
    (void)d;assert(a->commandBufferCount==1);*b=(VkCommandBuffer)(uintptr_t)++allocations;return VK_SUCCESS;
}
''' + allocator + r'''
int main(void) {
    VkCtx c={0};
    for (int i=0;i<48;i++) assert(claim_slot(&c,1)==i);
    assert(queries==0 && allocations==48);
    assert(claim_slot(&c,2)==48 && queries==1);
    assert(claim_slot(&c,2)==49 && queries==1);
    gpu_reached=1;
    for (int i=47;i>=0;i--) assert(claim_slot(&c,2)==i);
    assert(slot_head==48 && slot_tail==0 && queries==1 && allocations==50);
    driver=2; /* the GPU reached the fence before the completion thread published it */
    assert(claim_slot(&c,3)==0 && queries==2);
    assert(claim_slot(&c,3)==1 && queries==2 && allocations==50);
    free(slots);
    return 0;
}
''')

    def test_scene_composites_wait_for_first_use_shaders(self):
        draw = (ROOT / "runtime/vk_exec_draw.c").read_text(encoding="utf-8")
        policy = draw[draw.index("static int scene_composite_wait("):draw.index("// Pass, shaders, pipeline")]
        self.compile_and_run(r'''
#include <assert.h>
#include "vk_exec.h"
static unsigned scene_w=1706, scene_h=960;
void res_sizes(unsigned out[2],unsigned scene[2]) {out[0]=2560;out[1]=1440;scene[0]=scene_w;scene[1]=scene_h;}
''' + policy + r'''
int main(void) {
    VkExec ex={.pass_w=1706,.pass_h=960,.pass_ncolor=1};
    ex.color[0].image=(VkImage)(uintptr_t)1;
    assert(scene_composite_wait(&ex,0,1));
    assert(!scene_composite_wait(&ex,2,1) && !scene_composite_wait(&ex,0,0));
    ex.pass_w=853;ex.pass_h=480;
    assert(scene_composite_wait(&ex,0,1));
    ex.pass_w=852;
    assert(!scene_composite_wait(&ex,0,1));
    ex.pass_w=1706;ex.color[0].image=VK_NULL_HANDLE;
    assert(!scene_composite_wait(&ex,0,1));
    return 0;
}
''')

    def test_await_resolves_completed_shader_without_another_queue_request(self):
        gfx = (ROOT / "runtime/gfx_shader.c").read_text(encoding="utf-8")
        lookup = gfx[gfx.index("const GfxShader *gfx_shader_await("):gfx.index("int gfx_shader_prefetch(")]
        self.compile_and_run(r'''
#include <assert.h>
#include <string.h>
#include "host.h"
#include "gfx.h"
#include "platform/platform.h"
typedef struct {uint8_t key[32];} Req;
typedef struct XJob {struct XJob *next;Req r;} XJob;
typedef struct {int failed;} XWait;
static struct {PlatMutex lock;PlatCond done;XJob *head,*tail,*dtail;} X;
static XWait *state;
static unsigned queue_calls, read_calls;
static const GfxShader *const translated=(const GfxShader *)(uintptr_t)1;
static int req_init(Req *r,int stage,const uint8_t *ctl,const uint8_t *code,uint64_t size,const uint8_t *c1,const GfxShaderAnswers *a) {
    (void)stage;(void)ctl;(void)code;(void)size;(void)c1;(void)a;memset(r,0,sizeof *r);return 1;
}
const GfxShader *gfx_shader_get_async(int stage,const uint8_t *ctl,const uint8_t *code,uint64_t size,const GfxShaderAnswers *a,int *pending) {
    (void)stage;(void)ctl;(void)code;(void)size;(void)a;queue_calls++;*pending=1;return NULL;
}
const GfxShader *gfx_shader_get(int stage,const uint8_t *ctl,const uint8_t *code,uint64_t size,const uint8_t *c1,const GfxShaderAnswers *a) {
    (void)stage;(void)ctl;(void)code;(void)size;(void)c1;(void)a;read_calls++;return translated;
}
uint64_t perf_begin(void) {return 1;}
void perf_end(int kind,uint64_t t) {assert(kind==PERF_XLATE && t);}
static void wait_note(int stage,const char *why,uint64_t t) {(void)stage;(void)why;assert(t);}
void plat_mutex_lock(PlatMutex *m) {(void)m;}
void plat_mutex_unlock(PlatMutex *m) {(void)m;}
void plat_cond_wait(PlatCond *c,PlatMutex *m) {(void)c;(void)m;state=NULL;}
static XWait **wait_slot(const uint8_t key[32]) {(void)key;return &state;}
static void job_run(XJob *job) {(void)job;assert(0);}
''' + lookup + r'''
int main(void) {
    XWait translating={0}, failed={.failed=1};
    state=&translating;
    assert(gfx_shader_await(GFX_STAGE_FS,NULL,NULL,0,NULL)==translated && queue_calls==1 && read_calls==1);
    state=&failed;
    assert(!gfx_shader_await(GFX_STAGE_FS,NULL,NULL,0,NULL) && queue_calls==2 && read_calls==1);
    return 0;
}
''')

    def test_compute_dispatch_resolves_shader_without_queueing_a_draw_retry(self):
        draw = (ROOT / "runtime/vk_exec_draw.c").read_text(encoding="utf-8")
        ready = draw[draw.index("static VkPipeline compute_ready("):draw.index("static void op_dispatch(")]
        self.compile_and_run(r'''
#include <assert.h>
#include "vk_exec.h"
#define NVN_STAGE_CS 5
#define W_PIPELINE 0
static int shader_available=1, shader_calls, pipeline_calls;
static const GfxShader *shader_for(VkExec *ex,int stage,int *present,int *pending,int await) {
    (void)ex;assert(stage==NVN_STAGE_CS && !pending && !await);
    shader_calls++;*present=1;
    return shader_available ? (const GfxShader *)(uintptr_t)1 : NULL;
}
static const VkPipeInfo pipeline_info;
VkPipeline vk_pipeline_compute(const GfxShader *shader,const VkPipeInfo **info) {
    assert(shader==(const GfxShader *)(uintptr_t)1);pipeline_calls++;*info=&pipeline_info;
    return (VkPipeline)(uintptr_t)2;
}
static void warn_once(int kind,const char *msg,...) {(void)kind;(void)msg;assert(0);}
''' + ready + r'''
int main(void) {
    VkExec ex={0};
    const GfxShader *shader=NULL;
    const VkPipeInfo *info=NULL;
    assert(compute_ready(&ex,&shader,&info)==(VkPipeline)(uintptr_t)2 && info==&pipeline_info);
    shader_available=0;
    assert(compute_ready(&ex,&shader,&info)==VK_NULL_HANDLE && !shader);
    assert(shader_calls==2 && pipeline_calls==1);
    return 0;
}
''')

    def test_replay_tracks_each_gpu_write_range_once(self):
        draw = (ROOT / "runtime/vk_exec_draw.c").read_text(encoding="utf-8")
        chunk = next(line for line in draw.splitlines() if line.endswith("} Chunk;"))
        ranges = draw[draw.index("typedef struct { uint64_t addr, size; } Range;"):draw.index("static CbRes *cur;")]
        record = draw[draw.index("static void note_written("):draw.index("static int reset_mapped(")]
        allocator = draw[draw.index("static void *grow("):draw.index("// ---- resources of one command buffer")]
        self.compile_and_run(r'''
#include <assert.h>
#include "vk_exec.h"
#include "nvn_hmap.h"
''' + chunk + "\n" + ranges + r'''
static CbRes resources;
static unsigned pending;
void rt_fatal(const char *fmt, ...) {(void)fmt;abort();}
static CbRes *cb_res(VkExec *ex) {(void)ex;return &resources;}
void vk_mem_gpu_pending(uint64_t addr,uint64_t size) {assert(addr && size);pending++;}
''' + allocator + record + r'''
int main(void) {
    for (unsigned i=1;i<=4096;i++) {
        uint64_t addr=4096ull*i;
        note_written(NULL,addr,16);
        note_written(NULL,addr,16);
    }
    for (unsigned i=4096;i>0;i--) note_written(NULL,4096ull*i,16);
    note_written(NULL,4096,8);
    assert(pending==4097 && resources.nwritten==4097 && resources.written_set.n==4097);
    for (unsigned i=0;i<4096;i++)
        assert(resources.written[i].addr==4096ull*(i+1) && resources.written[i].size==16);
    assert(resources.written[4096].addr==4096 && resources.written[4096].size==8);
    free(resources.written);
    free(resources.written_set.keys);
    free(resources.written_set.vals);
    return 0;
}
''')

    def test_recorder_signals_once_per_sleep(self):
        recorder = (ROOT / "runtime/vk_rec.c").read_text(encoding="utf-8")
        wake = recorder[recorder.index("static inline void wake_once("):recorder.index("static void wait_space(")]
        publish = recorder[recorder.index("static void pub("):recorder.index("void rec_drain(")]
        self.compile_and_run(r'''
#include <assert.h>
#include <stdint.h>
static volatile int32_t sleeping;
static uint64_t put_h, head;
static int wake_ev, signals;
static void plat_event_set(int *event) { assert(event == &wake_ev && head == put_h); signals++; }
''' + wake + publish + r'''
int main(void) {
    pub();
    assert(!signals);
    sleeping = 1;
    for (put_h = 1; put_h <= 1024; put_h++) pub();
    wake();
    assert(signals == 1 && head == 1024 && !sleeping);
    put_h = head;
    sleeping = 1;
    wake();
    pub();
    assert(signals == 2 && !sleeping);
}
''')

    def test_replay_reuses_index_binds_and_alternating_descriptor_sets(self):
        replay = (ROOT / "runtime/vk_exec_draw.c").read_text(encoding="utf-8")
        states = replay[replay.index("typedef struct {\n    VkDescriptorSet set;"):replay.index("// TOTK_BIND_STATS counters")]
        reset = next(line for line in replay.splitlines() if line.startswith("void vk_exec_draw_new_cb("))
        indices = replay[replay.index("static void bind_index_buffer("):replay.index("static void bind_index(")]
        self.compile_and_run(r'''
#include <assert.h>
#include <string.h>
#include "vk_exec.h"
#define MAX_DESC 16
#define SUPPORT_BYTES 64
#define MX_EQ(a,b,n) (!memcmp((a),(b),(n)))
static int binds;
#undef vkCmdBindIndexBuffer
#define vkCmdBindIndexBuffer(...) (++binds)
''' + states + reset + "\n" + indices + r'''
int main(void) {
    static VkExec ex;
    VkBuffer buffer = (VkBuffer)(uintptr_t)4;
    bind_index_buffer(&ex, buffer, 8, VK_INDEX_TYPE_UINT16);
    for (int i = 0; i < 1024; i++) bind_index_buffer(&ex, buffer, 8, VK_INDEX_TYPE_UINT16);
    assert(binds == 1 && ex.recorded == 1);
    bind_index_buffer(&ex, buffer, 8, VK_INDEX_TYPE_UINT32);
    bind_index_buffer(&ex, buffer, 16, VK_INDEX_TYPE_UINT32);
    assert(binds == 3 && ex.recorded == 3);
    VkDescriptorSetLayout layout = (VkDescriptorSetLayout)(uintptr_t)6;
    VkDescSlot a = {.w = {1, 2, 3}}, b = {.w = {4, 5, 6}};
    assert(descriptor_cache_find(1, layout, &a, sizeof a) < 0);
    for (int i = 0; i < 2; i++) {
        B.ds_cache[1][i] = (CachedDescriptorSet){(VkDescriptorSet)(uintptr_t)(i + 1), layout, sizeof a};
        memcpy(DS.sig[1][i], i ? &b : &a, sizeof a);
    }
    B.ds_recent[1] = 1;
    assert(descriptor_cache_find(1, layout, &a, sizeof a) == 0);
    assert(descriptor_cache_find(1, layout, &b, sizeof b) == 1);
    assert(descriptor_cache_find(0, layout, &a, sizeof a) < 0);
    assert(descriptor_cache_find(1, VK_NULL_HANDLE, &a, sizeof a) < 0);
    assert(descriptor_cache_find(1, layout, &a, sizeof a - 8) < 0);
    vk_exec_draw_new_cb();
    assert(descriptor_cache_find(1, layout, &a, sizeof a) < 0);
    bind_index_buffer(&ex, buffer, 16, VK_INDEX_TYPE_UINT32);
    assert(binds == 4 && ex.recorded == 4);
}
''')

    def test_uniform_snapshot_coalescing_and_sort_preserve_ranges(self):
        source = (ROOT / "runtime/vk_usnap.c").read_text(encoding="utf-8")
        grow = source[source.index("static void *grow("):source.index("static Arena *arena_get(")]
        collect = source[source.index("static void collect_range("):source.index("static void collect(")]
        compare = source[source.index("static int by_lo("):source.index("static int wr_by_lo(")]
        sort = source[source.index("#define RADIX_BITS"):source.index("// Keeps the GPU writes")]
        self.compile_and_run(r'''
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define ALIGN 256u
#define rt_fatal(...) abort()
typedef struct { uint64_t lo, hi; } Rng;
static struct { Rng *col; int ncol, ccol; } U;
''' + grow + collect + compare + sort + r'''
int main(void) {
    collect_range(256, 512);
    collect_range(512, 768);
    collect_range(0, 256);
    assert(U.ncol == 1 && U.col[0].lo == 0 && U.col[0].hi == 768);
    for (int width = 8; width <= 36; width += 7) {
        uint64_t step = UINT64_C(1) << width;
        U.ncol = 0;
        for (int i = 36; i > 0; i--)
            collect_range((i * 17 % 37) * step, (i * 17 % 37) * step + 32);
        sort_col();
        assert(U.ncol == 36);
        for (int i = 0; i < 36; i++) {
            assert(U.col[i].lo == (i + 1) * step);
            assert(U.col[i].hi == U.col[i].lo + 32);
        }
        sort_col();
        for (int i = 0; i < 36; i++) assert(U.col[i].lo == (i + 1) * step);
    }
    free(U.col);
}
''')

    def test_buffer_resolution_reuses_pool_across_pages_and_checks_generation(self):
        source = (ROOT / "runtime/vk_memory.c").read_text(encoding="utf-8")
        cache = source[source.index("typedef struct { uint64_t gen, lo, hi, base, end;"):
                       source.index("static int resolve_check_on(")]
        lookup = source[source.index("static int resolve_hit("):source.index("// The pool index lookup under the lock")]
        self.compile_and_run(r'''
#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include "vk.h"
typedef struct { int stouched; } PoolRec;
static uint64_t pool_gen = 1;
static int shadow_on, lookups;
static void shadow_touch(PoolRec *p) { abort(); }
static int resolve_check_on(void) { return 0; }
#define rt_fatal(...) abort()
''' + cache + r'''
static int resolve_locked(uint64_t addr, uint64_t size, VkMemSpan *out) {
    lookups++;
    if (addr < 0x10000 || addr >= 0x30000 || size > 0x30000 - addr) return 0;
    VkBuffer buf = (VkBuffer)(uintptr_t)pool_gen;
    *rhit_slot(addr) = (ResolveHit){.gen = pool_gen, .lo = 0x10000, .hi = 0x30000,
                                  .base = 0x10000, .end = 0x30000, .buf = buf};
    rhit_recent = rhit_slot(addr);
    *out = (VkMemSpan){.buffer = buf, .offset = addr - 0x10000, .avail = 0x30000 - addr};
    return 1;
}
''' + lookup + r'''
int main(void) {
    VkMemSpan sp;
    for (uint64_t a = 0x10000; a < 0x30000; a += 4096) {
        assert(vk_mem_resolve(a + 8, 32, &sp));
        assert(sp.buffer == (VkBuffer)(uintptr_t)1 && sp.offset == a + 8 - 0x10000);
    }
    assert(lookups == 1);
    assert(!vk_mem_resolve(0x30000, 1, &sp));
    assert(!vk_mem_resolve(0x2fff8, 16, &sp));
    assert(!vk_mem_resolve(UINT64_MAX - 7, 16, &sp));
    assert(lookups == 4);
    pool_gen = 2;
    assert(vk_mem_resolve(0x18008, 32, &sp) && sp.buffer == (VkBuffer)(uintptr_t)2);
    assert(vk_mem_resolve(0x10008, 32, &sp) && sp.buffer == (VkBuffer)(uintptr_t)2);
    assert(lookups == 5);
}
''')
