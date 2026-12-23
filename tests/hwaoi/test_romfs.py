"""Synthetic NUP/cache/index tests, with a native storage-routing check."""
import os
import hashlib
import json
from dataclasses import replace
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests/prototype"))
from test_formats import make_nup, refresh_toc_hash, TITLE_ID
from hwaoi_romfs import prepare, romfs_inventory, select_romfs, verified_application
from hwrecomp.nup import Nup
import romfs_index


class RomfsTests(unittest.TestCase):
    def fixture(self, directory, *, kind=0, title=TITLE_ID, version=0):
        payloads = {"raw.bin": b"raw fixture bytes", "z.bin": b"compressed fixture" * 1024}
        raw, offsets = make_nup([{"kind": kind, "title_id": title, "version": version, "flags": int(kind == 1),
                                  "files": [(n, d, int(n == "z.bin")) for n, d in payloads.items()]}])
        struct.pack_into("<I", raw, 0x80 + 0x30 + 0x10, 1)  # synthetic tree also serves as RomFS
        refresh_toc_hash(raw)
        path = directory / "fixture.nup"
        path.write_bytes(raw)
        expected = {"title_id": f"{TITLE_ID:016X}", "ncm_version": version,
                    "exefs_sha256": {n: hashlib.sha256(d).hexdigest() for n, d in payloads.items()}}
        with Nup(path) as archive:
            expected["romfs_inventory"] = romfs_inventory(select_romfs(archive, archive.packages))
        return path, expected, payloads

    def test_complete_standalone_update_prepares_and_keeps_source_read_only(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            path, expected, payloads = self.fixture(folder, kind=1, title=TITLE_ID | 0x800, version=10)
            original = path.read_bytes()
            result = prepare(path, folder / "romfs", expected, reserve_bytes=0)
            self.assertEqual(result["files"], len(payloads))
            self.assertEqual(path.read_bytes(), original)
            manifest = json.loads((folder / "romfs/index.json").read_text())
            self.assertEqual(manifest["selected_packages"], [0])
            self.assertEqual(manifest["romfs_inventory"], expected["romfs_inventory"])

    def test_inventory_is_independent_of_offsets_compression_and_iteration_order(self):
        with tempfile.TemporaryDirectory() as temp:
            path, expected, _ = self.fixture(Path(temp))
            with Nup(path) as archive:
                files = select_romfs(archive, archive.packages)
                repacked = [(name, replace(member, offset=0x100000, stored_size=17, codec=1)) for name, member in reversed(files)]
                self.assertEqual(romfs_inventory(repacked), expected["romfs_inventory"])
                self.assertNotEqual(romfs_inventory(files[:-1]), expected["romfs_inventory"])
                name, member = files[0]
                for changed in (replace(member, size=member.size + 1), replace(member, sha256="0" * 64)):
                    self.assertNotEqual(romfs_inventory([(name, changed), *files[1:]]), expected["romfs_inventory"])
                self.assertNotEqual(romfs_inventory([("renamed", member), *files[1:]]), expected["romfs_inventory"])

    def test_standalone_identity_version_resource_and_missing_tree_refusals(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            path, expected, _ = self.fixture(folder, kind=1, version=10)
            original = path.read_bytes()
            for field, value, error in (("title_id", f"{TITLE_ID + 0x10000:016X}", "no base or matching"),
                                        ("ncm_version", 11, "version mismatch"),
                                        ("romfs_inventory", {"files": 999}, "RomFS inventory")):
                bad = {**expected, field: value}
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, error):
                    prepare(path, folder / field, bad, reserve_bytes=0)
                self.assertFalse((folder / field).exists())
            raw = bytearray(original)
            struct.pack_into("<I", raw, 0x80 + 0x30 + 0x10, 0xffffffff)
            refresh_toc_hash(raw);path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "Standalone update is incomplete"):
                prepare(path, folder / "missing-romfs", expected, reserve_bytes=0)
            self.assertFalse((folder / "missing-romfs").exists())

    def test_standalone_latest_selection_does_not_blend_older_or_unrelated_updates(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            _, expected, payloads = self.fixture(folder, kind=1, version=10)
            files = [(n, data, 0) for n, data in payloads.items()]
            packages = [{"kind": 1, "flags": 1, "version": 9, "files": [("obsolete.bin", b"older", 0)]},
                        {"kind": 1, "flags": 1, "version": 10, "files": files},
                        {"kind": 1, "flags": 1, "version": 99, "title_id": TITLE_ID + 0x10000, "files": files}]
            def archive_of(packages, first_romfs=None):
                raw, _ = make_nup(packages)
                for i in range(len(packages)):
                    struct.pack_into("<I", raw, 0x80 + 0x30 + i * 0x40 + 0x10, i * 2 + 1)
                if first_romfs is not None:
                    struct.pack_into("<I", raw, 0x80 + 0x30 + 0x10, first_romfs)
                refresh_toc_hash(raw)
                path = folder / "selection.nup";path.write_bytes(raw)
                return Nup(path)
            with archive_of(packages) as archive:
                chosen, _, _ = verified_application(archive, expected)
                self.assertEqual([p.index for p in chosen], [1])
            with archive_of([*packages, packages[1]]) as archive:
                with self.assertRaisesRegex(ValueError, "ambiguous standalone"):
                    verified_application(archive, expected)
            with archive_of([packages[0], {**packages[1], "files": files[:1]}]) as archive:
                with self.assertRaisesRegex(ValueError, "ExeFS does not match"):
                    verified_application(archive, expected)
            with archive_of([packages[1], {**packages[1], "version": 11}]) as archive:
                with self.assertRaisesRegex(ValueError, "version mismatch"):
                    verified_application(archive, expected)
            with archive_of([packages[1], {**packages[2], "files": files[:1]}], first_romfs=3) as archive:
                # Complete ExeFS but a missing resource: point the selected
                # synthetic RomFS at a separate, partial tree in this fixture.
                with self.assertRaisesRegex(ValueError, "RomFS inventory"):
                    verified_application(archive, expected)
            dlc = {"kind": 2, "title_id": TITLE_ID + 0x1001, "files": [("dlc.bin", b"addon", 0)]}
            dlc_update = {"kind": 3, "title_id": TITLE_ID + 0x1001, "version": 65536,
                          "files": [("dlc.bin", b"addon v2", 0)]}
            with archive_of([packages[1], dlc, dlc_update]) as archive:
                # Merged DLC is skipped: only the standalone update is selected and
                # its resource inventory stays exactly the profiled one.
                chosen, _, selected = verified_application(archive, expected)
                self.assertEqual([p.index for p in chosen], [0])
                self.assertNotIn("dlc.bin", dict(selected))

    def test_base_update_with_merged_dlc_selects_application_only(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            payloads = {"raw.bin": b"raw fixture bytes", "z.bin": b"compressed fixture" * 1024}
            files = [(n, d, int(n == "z.bin")) for n, d in payloads.items()]
            packages = [{"kind": 0, "version": 0, "files": [("raw.bin", b"base copy", 0)]},
                        {"kind": 1, "version": 10, "title_id": TITLE_ID | 0x800, "files": files},
                        {"kind": 2, "title_id": TITLE_ID + 0x1001, "files": [("dlc.bin", b"addon", 0)]},
                        {"kind": 3, "title_id": TITLE_ID + 0x1001, "version": 65536,
                         "files": [("dlc.bin", b"addon v2", 0)]}]
            raw, _ = make_nup(packages)
            for i in range(len(packages)):
                struct.pack_into("<I", raw, 0x80 + 0x30 + i * 0x40 + 0x10, i * 2 + 1)
            refresh_toc_hash(raw)
            path = folder / "merged.nup"
            path.write_bytes(raw)
            original = path.read_bytes()
            expected = {"title_id": f"{TITLE_ID:016X}", "ncm_version": 10,
                        "exefs_sha256": {n: hashlib.sha256(d).hexdigest() for n, d in payloads.items()}}
            with Nup(path) as archive:
                expected["romfs_inventory"] = romfs_inventory(select_romfs(archive, archive.packages[:2]))
                chosen, _, selected = verified_application(archive, expected)
                self.assertEqual([p.index for p in chosen], [0, 1])
                self.assertEqual(sorted(dict(selected)), ["raw.bin", "z.bin"])
            result = prepare(path, folder / "romfs", expected, reserve_bytes=0)
            self.assertEqual(result["files"], 2)
            self.assertEqual(path.read_bytes(), original)
            manifest = json.loads((folder / "romfs/index.json").read_text())
            self.assertEqual(manifest["selected_packages"], [0, 1])

    def test_virtual_files_match_and_original_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            path, expected, payloads = self.fixture(folder)
            original = path.read_bytes()
            out = folder / "romfs"
            result = prepare(path, out, expected, reserve_bytes=0)
            self.assertEqual(result["files"], 2)
            self.assertEqual(path.read_bytes(), original)
            manifest = json.loads((out / "index.json").read_text())
            cache = (out / "cache.bin").read_bytes()
            self.assertEqual(hashlib.sha256(cache).hexdigest(), manifest["cache_sha256"])
            for row in manifest["files"]:
                source, start = (original, row["offset"]) if row["storage"] == "nup" else (cache, row["offset"] - len(original))
                self.assertEqual(source[start:start + row["size"]], payloads[row["path"]])
            self.assertFalse((out / "romfs.bin").exists())
            built = folder / "build"
            count, _, _ = romfs_index.write(out, built)
            self.assertEqual(count, 2)
            self.assertEqual((built / "romfs-hashes.bin").stat().st_size, 64)
            self.assertIn("ROMFS_NUP_MODE 1", (built / "romfs_config.h").read_text())
            with self.assertRaisesRegex(ValueError, "exists"):
                prepare(path, out, expected, reserve_bytes=0)
            with self.assertRaisesRegex(ValueError, "exists"):
                prepare(path, out, expected, direct=True)

    def test_wrong_exefs_prevents_cache_creation(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            path, expected, _ = self.fixture(folder)
            expected["exefs_sha256"]["raw.bin"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "match"):
                prepare(path, folder / "bad", expected, reserve_bytes=0)
            self.assertFalse((folder / "bad").exists())

    def test_direct_index_keeps_compressed_extents_in_the_original(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            path, expected, payloads = self.fixture(folder)
            original = path.read_bytes()
            out = folder / "direct"
            result = prepare(path, out, expected, direct=True)
            self.assertEqual(result["cache_bytes"], 0)
            self.assertEqual([p.name for p in out.iterdir()], ["index.json"])
            self.assertEqual(path.read_bytes(), original)
            manifest = json.loads((out / "index.json").read_text())
            raw, compressed = manifest["files"]
            with Nup(path) as archive:
                members = dict(select_romfs(archive, archive.packages))
                self.assertEqual(raw["offset"], members["raw.bin"].offset)
                self.assertEqual((compressed["offset"], compressed["stored_size"]),
                                 (members["z.bin"].offset, members["z.bin"].stored_size))
            self.assertEqual(compressed["size"], len(payloads["z.bin"]))
            built = folder / "build"
            romfs_index.write(out, built)
            table = (built / "romfs-hashes.bin").read_bytes()
            self.assertEqual(table[:64], hashlib.sha256(payloads["raw.bin"]).digest() + hashlib.sha256(payloads["z.bin"]).digest())
            self.assertEqual(struct.unpack("<2Q", table[64:]), (0, compressed["stored_size"]))
            self.assertIn("ROMFS_NUP_DIRECT 1", (built / "romfs_config.h").read_text())
            self.assertEqual(prepare(path, out, expected, direct=True)["storage"], "nup-direct-v1")
            compressed["offset"] = len(original) - 1
            (out / "index.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(SystemExit, "outside the image"):
                romfs_index.write(out, built)
            with self.assertRaisesRegex(ValueError, "different file"):
                prepare(path, out, expected, update_path=path, direct=True)

    def test_cache_size_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            path, expected, _ = self.fixture(folder)
            out = folder / "romfs"
            prepare(path, out, expected, reserve_bytes=0)
            (out / "cache.bin").write_bytes(b"truncated")
            with self.assertRaises(SystemExit):
                romfs_index.write(out, folder / "build")

    def test_path_traversal_rejected(self):
        with self.assertRaises(SystemExit):
            romfs_index.build_index({"romfs_size": 10, "files": [{"path": "a/../b", "offset": 0, "size": 1}]})

    def test_native_storage_boundary_and_overflow(self):
        compiler = Path(os.environ.get("HWAOI_TOOLS", "F:") + "/llvm-mingw/bin/clang.exe")
        if not compiler.is_file():
            self.skipTest("test Clang not installed")
        source = '''#include "romfs_storage.h"
#include <assert.h>
int main(void) {
 int c; uint64_t o; uint32_t n;
 assert(romfs_storage_route(100,20,90,30,&c,&o,&n) && !c && o==90 && n==10);
 assert(romfs_storage_route(100,20,105,30,&c,&o,&n) && c && o==5 && n==15);
 assert(romfs_storage_route(100,20,120,1,&c,&o,&n) && n==0);
 assert(!romfs_storage_route(100,20,121,1,&c,&o,&n));
 assert(!romfs_storage_route(UINT64_MAX,1,0,1,&c,&o,&n));
 assert(romfs_storage_route(UINT64_C(50000000000),20,UINT64_C(50000000001),1,&c,&o,&n) && c && o==1);
 return 0;
}'''
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "check.c"
            path.write_text(source)
            exe = Path(temp) / "check.exe"
            subprocess.run([str(compiler), "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "runtime"), str(path), "-o", str(exe)], check=True)
            subprocess.run([str(exe)], check=True)

    def test_verified_zstd_reads_extend_a_prefix(self):
        compiler = Path(os.environ.get("HWAOI_TOOLS", "F:") + "/llvm-mingw/bin/clang.exe")
        deps = Path(os.environ.get("HWAOI_TEST_DEPS", "F:/TotKDependencies/runtime/deps"))
        zstd = deps / "lib/libzstd.a"
        if not compiler.is_file() or not zstd.is_file():
            self.skipTest("test Clang and Zstandard required")
        runtime = (ROOT / "runtime/romfs.c").read_text(encoding="utf-8")
        extend = runtime[runtime.index("static void extend_decoded("):runtime.index("static void read_decoded(")]
        fixture = r'''
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <zstd.h>
typedef struct { uint64_t offset, size; } Entry;
typedef struct { uint8_t *bytes; ZSTD_DCtx *stream; size_t consumed, ready, capacity; } Decoded;
static uint8_t *frame;
static void need(int ok, const char *reason) { (void)reason; if (!ok) exit(3); }
static void rt_fatal(const char *reason, ...) { need(0, reason); }
static const char *entry_name(Entry e) { (void)e; return "fixture"; }
static const uint8_t *nup_member_source(uint64_t offset, uint64_t size, uint64_t stored) {
    assert(!offset && size && stored);
    return frame;
}
static uint8_t *read_nup_member(const char *name, uint64_t offset, uint64_t size, uint64_t stored) {
    (void)name;
    (void)offset;
    uint8_t *out = malloc(size);
    assert(out && ZSTD_decompress(out, size, frame, stored) == size);
    return out;
}
''' + extend + r'''
int main(int argc, char **argv) {
    (void)argv;
    static uint8_t payload[3 * 1024 * 1024 + 197];
    for (size_t i = 0; i < sizeof payload; ++i) payload[i] = (i ^ (i >> 11)) * 31;
    size_t capacity = ZSTD_compressBound(sizeof payload);
    frame = malloc(capacity);
    assert(frame);
    size_t stored = ZSTD_compress(frame, capacity, payload, sizeof payload, 1);
    assert(!ZSTD_isError(stored));
    Entry e = {.size = sizeof payload};
    Decoded d = {0};
    extend_decoded(&d, e, stored, 37);
    assert(d.stream && d.ready == 256 * 1024 && d.capacity < e.size);
    assert(!memcmp(payload, d.bytes, d.ready));
    extend_decoded(&d, e, stored, 900 * 1024 + 31);
    assert(d.stream && d.ready == 1024 * 1024 && !memcmp(payload, d.bytes, d.ready));
    extend_decoded(&d, e, stored - (argc > 1), e.size);
    assert(!d.stream && d.ready == e.size && !memcmp(payload, d.bytes, e.size));
    free(d.bytes);
    d = (Decoded){0};
    extend_decoded(&d, e, stored, e.size);
    assert(!d.stream && d.ready == e.size && !memcmp(payload, d.bytes, e.size));
    free(d.bytes);
    free(frame);
    return 0;
}
'''
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "stream.c"
            path.write_text(fixture)
            exe = path.with_suffix(".exe")
            subprocess.run([str(compiler), "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(deps / "include"),
                            str(path), str(zstd), "-o", str(exe)], check=True)
            subprocess.run([str(exe)], check=True)
            self.assertEqual(subprocess.run([str(exe), "truncated"]).returncode, 3)


if __name__ == "__main__":
    unittest.main()
