"""Real mirror admission policy: low Windows commit, explicit overrides and unknown readings."""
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


@unittest.skipUnless(os.name == "nt" and CC.is_file(), "Windows Clang required")
class MirrorCommitBudgetTests(unittest.TestCase):
    def test_mirror_sync_keeps_gaps_between_dirty_pages(self):
        source = (ROOT / "runtime/vk_memory.c").read_text(encoding="utf-8")
        fixture = r'''
#include <assert.h>
#include <stdint.h>
#define GEN_PAGE_SHIFT 12
#define SNAP_SHIFT 15
#define GEN_CHUNK_SHIFT 15
#define GEN_PER_CHUNK 8
#define PAGE (1ull << GEN_PAGE_SHIFT)
#define FPS_MIRROR 0
#define MCHUNK_SHIFT 13
typedef struct { uint64_t import_lo, import_hi; uint32_t acc_sub, mgen; void **chunk; uint64_t nchunk; } PoolRec;
static uint32_t msub=3, mepoch=4, gen_now=7, snap_at[]={4}, reg_max[]={7};
static uint32_t pages[]={7,7,7,3,4,5,0,7};
static uint32_t *gen_chunk[]={pages};
static int gen_lock, flush_lock, pend, npend, cpend, fps_profile_on;
static struct { uint64_t sync_queries, syncs, sync_t; } mrep;
static uint64_t qpc(void) { return 0; }
static uint64_t snap_regions(uint64_t lo,uint64_t hi,uint32_t epoch) {
    (void)lo; (void)hi; (void)epoch; assert(0); return 0;
}
static void plat_mutex_lock(int *lock) { (void)lock; }
static void plat_mutex_unlock(int *lock) { (void)lock; }
#define plat_mutex_lock_shared plat_mutex_lock
#define plat_mutex_unlock_shared plat_mutex_unlock
static void mirror_flush_drain(PoolRec *r) { (void)r; }
static void fps_profile_add(int kind,uint64_t ns,uint64_t bytes) { (void)kind; (void)ns; (void)bytes; }
static uint64_t offs[8], sizes[8];
static void range_add(int *p,int *n,int *cap,PoolRec *r,uint64_t off,uint64_t size) {
    (void)p; (void)cap; (void)r;
    offs[*n]=off, sizes[*n]=size;
    ++*n;
}
''' + function(source, "static void pend_add(") + function(source, "static int reg_resident(") + \
            function(source, "static void mirror_sync(") + r'''
int main(void) {
    PoolRec r={.import_lo=PAGE,.import_hi=7*PAGE,.mgen=3};
    mirror_sync(&r);
    assert(npend==2 && r.mgen==7 && r.acc_sub==3);
    assert(offs[0]==0 && sizes[0]==2*PAGE && offs[1]==3*PAGE && sizes[1]==2*PAGE);
    mirror_sync(&r);
    assert(npend==2);
    /* sparse: only the piece over pool pages 2-3 is bound, so only dirty page 3 is copied */
    void *chunk[3]={0,&r,0};
    PoolRec s={.import_lo=PAGE,.import_hi=7*PAGE,.mgen=3,.chunk=chunk,.nchunk=3};
    npend=0, msub=5;
    mirror_sync(&s);
    assert(npend==1 && offs[0]==3*PAGE && sizes[0]==PAGE);
    chunk[1]=0;
    assert(!reg_resident(&s,0));
    return 0;
}
'''
        with tempfile.TemporaryDirectory(prefix="hwaoi-mirror-sync-") as tmp:
            path = Path(tmp) / "fixture.c"
            path.write_text(fixture, encoding="utf-8")
            exe = path.with_suffix(".exe")
            subprocess.run([str(CC), "-O2", "-Wall", "-Wextra", "-Werror", str(path), "-o", str(exe)],
                           check=True, timeout=30)
            subprocess.run([str(exe)], check=True, timeout=10)

    def test_dense_writewatch_ranges_do_not_rescan(self):
        source = (ROOT / "runtime/vk_memory.c").read_text(encoding="utf-8")
        scan = function(source, "static int query_stamp(")
        fixture = r'''
#include <assert.h>
#include <stdint.h>
#define GEN_PAGE_SHIFT 12
#define PAGE (1ull << GEN_PAGE_SHIFT)
static uint64_t gen_pages[4];
static uint64_t queried, stamped;
static unsigned calls, fail_at;
static uint64_t ww_query(uint64_t addr, uint64_t size) {
    assert(addr == queried && size && size <= 4 * PAGE && size % PAGE == 0);
    queried += size;
    if (++calls == fail_at) return UINT64_MAX;
    for (uint64_t i = 0; i < size / PAGE; i++) gen_pages[i] = addr + i * PAGE;
    return size / PAGE;
}
static void stamp_page(uint64_t addr, uint32_t generation) {
    assert(generation == 7 && addr == stamped);
    stamped += PAGE;
}
''' + scan + r'''
int main(void) {
    assert(query_stamp(0, 11 * PAGE, 7));
    assert(calls == 3 && queried == 11 * PAGE && stamped == queried);
    queried = stamped = calls = 0;
    fail_at = 2;
    assert(!query_stamp(0, 11 * PAGE, 7));
    assert(calls == 2 && stamped == 4 * PAGE);
    return 0;
}
'''
        with tempfile.TemporaryDirectory(prefix="hwaoi-writewatch-") as tmp:
            path = Path(tmp) / "fixture.c"
            path.write_text(fixture, encoding="utf-8")
            exe = path.with_suffix(".exe")
            subprocess.run([str(CC), "-Wall", "-Wextra", "-Werror", str(path), "-o", str(exe)], check=True, timeout=30)
            subprocess.run([str(exe)], check=True, timeout=10)

    def test_low_commit_refusal_preserves_explicit_modes_and_other_targets(self):
        runtime = (ROOT / "runtime/vk_memory.c").read_text(encoding="utf-8")
        policy = function(runtime, "static int mirror_commit_room(") + function(runtime, "static int mirror_vram_room(")
        head = r'''
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <assert.h>
#include <stdio.h>
static const char *mode="auto";
static double used,limit;
static unsigned queries;
static const char *cfg_value(const char *key){assert(!strcmp(key,"TOTK_MEMORY"));return mode;}
static void plat_commit_info(double *p,double *u,double *l){*p=15555;*u=used;*l=limit;queries++;}
'''
        main = r'''
int main(void){
 double available;
 const uint64_t pool=4655ull<<20;
 used=10000;limit=17728;assert(mirror_commit_room(pool,&available));assert(available==7728);
 limit=17727;assert(mirror_commit_room(pool,&available)); // exact 4655+3072 MiB boundary
 limit=17726;assert(!mirror_commit_room(pool,&available));
 limit=48804;used=26349;assert(mirror_commit_room(pool,&available)); // 5070 Ti log has ample commit
 limit=36636;used=36332;assert(!mirror_commit_room(pool,&available));assert(available==304);
 used=limit+1;assert(!mirror_commit_room(0,&available) && available==0);
 limit=0;assert(mirror_commit_room(pool,&available) && available==-1);
 limit=NAN;assert(mirror_commit_room(pool,&available) && available==-1);
 limit=INFINITY;assert(mirror_commit_room(pool,&available) && available==-1);
 used=-1;limit=30000;assert(mirror_commit_room(pool,&available) && available==-1);
 used=10000;limit=20000;assert(!mirror_commit_room(UINT64_MAX,&available));
 const uint64_t mib=1ull<<20, vram=7376*mib;
 assert(mirror_vram_room(pool,650*mib,vram));   // the 4655 MiB pool must reach VRAM
 assert(mirror_vram_room(45*mib,650*mib,vram));
 assert(!mirror_vram_room(5805*mib,650*mib,vram)); // over 7/8 of the budget
 assert(!mirror_vram_room(1,vram,vram));
 const char *overrides[]={"import","mirror","verify"};
 used=30000;limit=30001;
 for(unsigned i=0;i<3;i++){mode=overrides[i];unsigned before=queries;assert(mirror_commit_room(pool,&available));
  assert(queries==before && available==-1);}
 puts("mirror commit policy passed");return 0;
}
'''
        with tempfile.TemporaryDirectory(prefix="hwaoi-mirror-commit-") as tmp:
            folder = Path(tmp)
            source = folder / "fixture.c"
            source.write_text(head + policy + main, encoding="utf-8")
            for opt in ("-O0", "-O2"):
                exe = folder / "fixture.exe"
                result = subprocess.run([str(CC), opt, "-DRT_TARGET_HWAOI=1", "-Wall", "-Wextra", "-Werror",
                                         str(source), "-o", str(exe)], capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                result = subprocess.run([str(exe)], capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            source.write_text(head + policy + r'''
int main(void){double available;used=999;limit=1000;assert(mirror_commit_room(1ull<<40,&available));
 assert(mirror_vram_room(4655ull<<20,650ull<<20,7376ull<<20));
 assert(!queries && available==-1);(void)cfg_value;(void)plat_commit_info;return 0;}
''', encoding="utf-8")
            result = subprocess.run([str(CC), "-O2", "-DRT_TARGET_HWAOI=0", "-Wall", "-Wextra", "-Werror",
                                     str(source), "-o", str(exe)], capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(subprocess.run([str(exe)], timeout=10).returncode, 0)


if __name__ == "__main__":
    unittest.main()
