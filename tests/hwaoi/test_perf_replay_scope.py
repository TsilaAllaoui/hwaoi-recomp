"""Actual timing roles/snapshots with independent native host threads only.

The fixture extracts production functions. It never loads a ROM, Vulkan, or the
running game and cannot change the user's paused scene.
"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
CC = Path(os.environ.get("HWAOI_TOOLS", "F:") + "/llvm-mingw/bin/clang.exe")
sys.path.insert(0, str(ROOT / "tests"))
from nvn2_compute_c0_test import function


def source():
    production = (ROOT / "runtime/perf.c").read_text(encoding="utf-8")
    functions = "\n".join(function(production, name) for name in (
        "unsigned perf_replay_scope_begin(", "void perf_replay_scope_end(",
        "static void perf_times_take(", "void perf_end("))
    return r'''
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
enum {PERF_PACE,PERF_FENCE,PERF_DRAIN,PERF_PIPE,PERF_XLATE,PERF_TEX,PERF_ASTC,PERF_N};
static uint64_t wait_ns[PERF_N],pending_frame_ns[PERF_N];
static _Thread_local unsigned replay_scope;
static _Thread_local uint64_t simulated_now=100;
static volatile uint32_t prof_render_tid,prof_replay_tid;
static uint32_t plat_thread_id(void) {return GetCurrentThreadId();}
static uint64_t kern_now_ns(void) {return simulated_now;}
#define CHECK(x) do {if(!(x)){fprintf(stderr,"line %d: %s\n",__LINE__,#x);exit(1);}}while(0)
''' + functions + r'''
static DWORD WINAPI unscoped_child(void *unused) {
    (void)unused;
    CHECK(!replay_scope);
    simulated_now=1000;
    perf_end(PERF_PIPE,1); // must not inherit the creating thread's scope
    return 0;
}
static void join(HANDLE thread) {
    CHECK(thread && WaitForSingleObject(thread,10000)==WAIT_OBJECT_0);
    DWORD code;CHECK(GetExitCodeThread(thread,&code) && code==0);CloseHandle(thread);
}
static DWORD WINAPI role_checks(void *unused) {
    (void)unused;
    CHECK(!replay_scope && GetCurrentThreadId()!=prof_render_tid && !prof_replay_tid);
    simulated_now=101;
    perf_end(PERF_PIPE,1); // unrelated worker is not a replay worker
    unsigned outer=perf_replay_scope_begin();CHECK(!outer && replay_scope);
    simulated_now=3;perf_end(PERF_PIPE,1); // 2 ns
    unsigned nested=perf_replay_scope_begin();CHECK(nested && replay_scope);
    simulated_now=4;perf_end(PERF_PIPE,1); // 3 ns
    join(CreateThread(NULL,0,unscoped_child,NULL,0,NULL));
    perf_replay_scope_end(nested);CHECK(replay_scope);
    simulated_now=6;perf_end(PERF_PIPE,1); // 5 ns
    perf_end(PERF_PIPE,0); // disabled sample
    perf_replay_scope_end(outer);CHECK(!replay_scope);
    simulated_now=1001;perf_end(PERF_PIPE,1); // restored role must exclude it
    CHECK(!prof_replay_tid); // scoped submissions never overwrite persistent TIDs
    return 0;
}
static DWORD WINAPI async_checks(void *unused) {
    (void)unused;
    prof_replay_tid=GetCurrentThreadId();
    simulated_now=12;perf_end(PERF_XLATE,1); // explicit async role remains accepted
    unsigned outer=perf_replay_scope_begin();
    unsigned nested=perf_replay_scope_begin();
    perf_replay_scope_end(nested);perf_replay_scope_end(outer);
    CHECK(!replay_scope && prof_replay_tid==GetCurrentThreadId());
    simulated_now=14;perf_end(PERF_XLATE,1);
    return 0;
}
#define ITERATIONS 100000
typedef struct {unsigned kind;HANDLE done;} Work;
static DWORD WINAPI producer(void *raw) {
    Work *work=raw;
    CHECK(!replay_scope);
    unsigned previous=perf_replay_scope_begin();
    simulated_now=8;
    for(unsigned i=0;i<ITERATIONS;i++) perf_end((work->kind+i)%PERF_N,1);
    perf_replay_scope_end(previous);CHECK(!replay_scope);
    perf_end(PERF_PIPE,1); // excluded after restoring the role
    SetEvent(work->done);
    return 0;
}
int main(void) {
    prof_render_tid=GetCurrentThreadId();
    join(CreateThread(NULL,0,role_checks,NULL,0,NULL));
    CHECK(wait_ns[PERF_PIPE]==10 && pending_frame_ns[PERF_PIPE]==10);
    uint64_t frame[PERF_N],window[PERF_N];
    perf_times_take(frame,pending_frame_ns);perf_times_take(window,wait_ns);
    CHECK(frame[PERF_PIPE]==10 && window[PERF_PIPE]==10);
    simulated_now=18;perf_end(PERF_TEX,1); // the presentation role still counts
    CHECK(frame[PERF_TEX]==0 && pending_frame_ns[PERF_TEX]==17); // immutable snapshot
    perf_times_take(frame,pending_frame_ns);perf_times_take(window,wait_ns);
    CHECK(frame[PERF_TEX]==17 && window[PERF_TEX]==17);
    join(CreateThread(NULL,0,async_checks,NULL,0,NULL));
    CHECK(wait_ns[PERF_XLATE]==24 && pending_frame_ns[PERF_XLATE]==24);
    prof_replay_tid=0;
    perf_times_take(frame,pending_frame_ns);perf_times_take(window,wait_ns);
    Work work[3];HANDLE threads[3],done[3];
    uint64_t frames[PERF_N]={0},windows[PERF_N]={0},expected[PERF_N]={0};
    for(unsigned t=0;t<3;t++) {
        work[t]=(Work){t,CreateEvent(NULL,TRUE,FALSE,NULL)};CHECK(work[t].done);
        done[t]=work[t].done;
        for(unsigned i=0;i<ITERATIONS;i++) expected[(t+i)%PERF_N]+=7;
        threads[t]=CreateThread(NULL,0,producer,&work[t],0,NULL);CHECK(threads[t]);
    }
    // Atomic exchanges while submissions are being timed must neither drop nor
    // double count a sample. Category/window boundaries may differ, totals may not.
    while(WaitForMultipleObjects(3,done,TRUE,0)==WAIT_TIMEOUT) {
        perf_times_take(frame,pending_frame_ns);perf_times_take(window,wait_ns);
        for(unsigned i=0;i<PERF_N;i++) frames[i]+=frame[i],windows[i]+=window[i];
        SwitchToThread();
    }
    for(unsigned t=0;t<3;t++) join(threads[t]),CloseHandle(done[t]);
    perf_times_take(frame,pending_frame_ns);perf_times_take(window,wait_ns);
    for(unsigned i=0;i<PERF_N;i++) {
        frames[i]+=frame[i];windows[i]+=window[i];
        CHECK(frames[i]==expected[i] && windows[i]==expected[i]);
    }
    CHECK(!replay_scope && !prof_replay_tid && prof_render_tid==GetCurrentThreadId());
    puts("timing scopes: nested roles, isolated workers and 300000 concurrent samples passed");
    return 0;
}
'''


@unittest.skipUnless(CC.is_file() and os.name == "nt", "existing F-drive Windows C compiler required")
class ReplayTimingScope(unittest.TestCase):
    def test_fps_report_drains_the_bounded_ring_and_labels_stalls(self):
        with tempfile.TemporaryDirectory(prefix="hwaoi-fps-profile-") as temporary:
            src = Path(temporary) / "profile.c"
            exe = src.with_suffix(".exe")
            src.write_text(r'''
#include <assert.h>
#include "fps_profile.c"

struct PlatAppend { int unused; } file;
struct PlatThread { PlatThreadFn fn; void *arg; } thread;
volatile uint32_t prof_render_tid, prof_main_tid, prof_replay_tid;
static uint64_t now = UINT64_C(10000000000);
static char output[8192];
static size_t length;

void rt_log(const char *fmt, ...) { (void)fmt; }
const char *cfg_value(const char *key) { (void)key; return "test"; }
void res_sizes(unsigned out[2], unsigned scene[2]) { out[0] = scene[0] = 1920; out[1] = scene[1] = 1080; }
int64_t frame_step_world_us(void) { return 123000; }
int gfx_window_focused(void) { return 1; }
uint64_t perf_count_total(int kind) { return kind == PERF_CNT_PIPE_BUILT ? 3 : 0; }
uint64_t plat_now_ns(void) { return now; }
uint64_t plat_process_cpu_ns(void) { return now / 2; }
uint64_t plat_thread_cpu_ns(uint32_t tid) { (void)tid; return now / 2; }
void plat_process_memory(uint64_t *ws, uint64_t *private_bytes) { *ws = 1024; *private_bytes = 2048; }
uint32_t plat_process_id(void) { return 123; }
int plat_exe_path(char *buf, size_t cap) { return snprintf(buf, cap, "X:/hwaoi.exe"); }
void plat_file_mkdir_p(const char *dir) { assert(!strcmp(dir, "X:/logs")); }
PlatAppend *plat_append_open(const char *name) { assert(strstr(name,"X:/logs/fps-profile-")); return &file; }
int plat_append_write(PlatAppend *f, const void *p, size_t n) {
    assert(f == &file && length + n < sizeof output);
    memcpy(output + length, p, n);
    length += n;
    return 1;
}
void plat_event_init(PlatEvent *e, int manual, int set) { (void)e; (void)manual; (void)set; }
void plat_event_set(PlatEvent *e) { (void)e; }
int plat_event_wait_ns(PlatEvent *e, uint64_t ns) { (void)e; (void)ns; assert(0); return 0; }
void plat_thread_priority(int priority) { assert(priority == PLAT_PRIO_BELOW_NORMAL); }
PlatThread *plat_thread_new(PlatThreadFn fn, void *arg, const char *name) {
    (void)name; thread = (PlatThread){fn, arg}; return &thread;
}
int plat_thread_join_ns(PlatThread *t, uint64_t ns) { assert(ns != 0); t->fn(t->arg); return 1; }

int main(void) {
    assert(fps_profile_start());
    fps_profile_device("Fixture GPU", 123);
    fps_profile_vram(1024, 4096, 1);
    uint64_t wait[PERF_N] = {0};
    fps_profile_frame(1, now, 0, 0, wait);
    for (unsigned i = 0; i < RING - 2; i++) {
        now += 16000000;
        fps_profile_frame(i + 2, now, 16000000, 2000000, wait);
    }
    wait[PERF_PIPE] = 27000000;
    now += 40000000;
    fps_profile_frame(RING, now, 40000000, 30000000, wait);
    fps_profile_frame(RING + 1, now, 0, 0, wait);
    fps_profile_add(FPS_GPU_GAME, 123000000, 0);
    fps_profile_add(FPS_ROMFS_DECODE, 36000000, 1u << 20);
    assert(!length);
    fps_profile_finish();
    assert(strstr(output, "Fixture GPU") && strstr(output, "scene 1920x1080"));
    assert(strstr(output, "frame 1024") && strstr(output, "pipeline 27.00"));
    assert(strstr(output, "game 123.0") && strstr(output, "compressed 1.0 MiB / 36.0 ms"));
    assert(strstr(output, "3 pipelines built") && strstr(output, "Profile samples dropped: 1"));
    size_t final_length = length;
    fps_profile_finish();
    assert(length == final_length);
}
''', encoding="utf-8")
            result = subprocess.run([str(CC), "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "runtime"),
                                     str(src), "-o", str(exe)], capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            result = subprocess.run([str(exe)], capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_production_roles_and_concurrent_snapshots(self):
        folder = ROOT / "build/test/perf-replay-scope"
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as temporary:
            temporary = Path(temporary).resolve()
            self.assertTrue(temporary.is_relative_to(folder.resolve()))
            src, exe = temporary / "probe.c", temporary / "probe.exe"
            src.write_text(source(), encoding="utf-8")
            build = subprocess.run([str(CC), "-std=c11", "-O2", "-Wall", "-Wextra", str(src), "-o", str(exe)],
                                   capture_output=True, text=True, timeout=60)
            self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("300000 concurrent samples passed", run.stdout)


if __name__ == "__main__":
    unittest.main()
