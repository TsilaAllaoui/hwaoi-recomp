"""Prepare a read-only NUP-backed RomFS: raw extents stay in the original NUP.

In cache mode, only compressed files (and every file of a separate update NUP) are written to cache.bin. Runtime addresses
describe a virtual concatenation [original NUP][cache.bin], not a physical image.
Compressed payloads are verified here; all payloads are verified on first open by
the runtime. Direct mode indexes the original game and optional update NUP and decodes compressed entries in memory.
"""
from __future__ import annotations
import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
import time
from hwrecomp.nup import Nup, NupFile, ABSENT, require

STORAGE = "nup-cache-v1"
DIRECT_STORAGE = "nup-direct-v1"


def romfs_inventory(files):
    """Layout/compression-independent identity of declared paths, sizes and hashes.

    This proves the selected tree has the profiled resources, not that payload
    bytes are intact. Compressed bytes are checked during preparation; raw bytes
    are still hashed on their first runtime open.
    """
    files = sorted(files, key=lambda item: item[0].encode("utf-8"))
    digest = hashlib.sha256(b"hwaoi-romfs-inventory-v1\0")
    digest.update(struct.pack("<Q", len(files)))
    for path, member in files:
        name = path.encode("utf-8")
        digest.update(struct.pack("<I", len(name)))
        digest.update(name)
        digest.update(struct.pack("<Q", member.size))
        digest.update(bytes.fromhex(member.sha256))
    return {"algorithm": "sha256-path-size-content-v1", "files": len(files), "sha256": digest.hexdigest()}


def verified_application(archive, expected):
    """Select one exact HWAoI build, including self-contained standalone updates.

    A standalone flag alone never proves a complete game. Require the complete
    profiled executable set AND resource inventory before extraction/caching.
    Keep the general NUP reader's explicit-selection analysis policy unchanged.

    DLC/addon packages (kinds 2 and 3) merged into the same NUP are never part
    of the game RomFS: only the base/update application packages are verified,
    extracted and cached here. tools/hwaoi_aoc.py installs each add-on as its own
    folder, which runtime/aoc.c serves through nn::fs::MountAddOnContent.
    """
    title = int(expected["title_id"], 16)
    if any(p.kind == 0 for p in archive.packages):
        packages, exefs = archive.exefs()
        require(packages[0].title_id == title, "NUP title ID mismatch: this is not the supported HWAoI title")
    else:
        updates = [p for p in archive.packages if p.kind == 1 and p.flags & 1 and p.title_id in (title, title | 0x800)]
        require(bool(updates), "NUP has no base or matching HWAoI standalone update. "
                "Select the complete game dump, not a DLC/system package or a different title.")
        maximum = max(p.version for p in updates)
        latest = [p for p in updates if p.version == maximum]
        require(len(latest) == 1, "NUP contains ambiguous standalone updates at the same NCM version")
        package = latest[0]
        require(package.exefs_dir != ABSENT and package.romfs_dir != ABSENT,
                "Standalone update is incomplete: ExeFS and RomFS are required. "
                "Include the matching base game and its update in one NUP.")
        packages, exefs = archive.exefs(package.index)
    require(packages[-1].version == expected["ncm_version"],
            f"NUP update version mismatch: requires NCM {expected['ncm_version']} (not a display version)")
    actual = {name: member.sha256 for name, (_, member) in exefs.items()}
    require(actual == expected["exefs_sha256"],
            "NUP ExeFS does not match the verified HWAoI profile. "
            "Wrong build or incomplete game dump; no patches were applied.")
    files = select_romfs(archive, packages)
    require(romfs_inventory(files) == expected.get("romfs_inventory"),
            "NUP RomFS inventory does not match the complete supported game. "
            "An update-only/delta dump may be missing base files; include the matching base game and update. "
            "A modified resource tree is also unsupported.")
    return packages, exefs, files


def check_tree(names):
    """Reject invalid virtual paths and file/directory shadows across merged packages."""
    names = set(names)
    for name in names:
        parts = name.split("/")
        require(all(p and p not in (".", "..") for p in parts), "invalid virtual RomFS path")
        require(not any("/".join(parts[:i]) in names for i in range(1, len(parts))), "RomFS file/directory conflict")


def select_romfs(archive, packages):
    selected = {}
    for package in packages:
        if package.romfs_dir != ABSENT:
            selected.update(dict(archive.walk(package.romfs_dir)))
    require(bool(selected), "selected packages contain no RomFS")
    check_tree(selected)
    return sorted(selected.items(), key=lambda item: item[0].encode("utf-8"))


def verified_with_update(archive, update_archive, expected):
    """Base game in the game NUP plus the newest HWAoI update from a separate update NUP.

    The pair is verified exactly like one base + update NUP: the newest update (from either file) shadows the base
    by path, and the merged ExeFS and RomFS must match the profiled build. Add-ons in either file are left to
    tools/hwaoi_aoc.py. Returns (chosen [(archive, package)], exefs {name: (archive, member)},
    files [(path, archive, member)] sorted by path bytes).
    """
    title = int(expected["title_id"], 16)
    bases = [p for p in archive.packages if p.kind == 0]
    require(len(bases) == 1 and bases[0].title_id == title,
            "With a separate update NUP, the game NUP must contain the HWAoI base game. "
            "A game NUP that already includes the update needs no update NUP.")
    updates = [(a, p) for a in (archive, update_archive) for p in a.packages
               if p.kind == 1 and p.title_id in (title, title | 0x800)]
    require(any(a is update_archive for a, _ in updates),
            "The update NUP contains no HWAoI update. Leave Update NUP empty, or select the game's update dump.")
    newest = max(p.version for _, p in updates)
    latest = [(a, p) for a, p in updates if p.version == newest]
    require(len(latest) == 1, "Game and update NUPs contain ambiguous updates at the same NCM version")
    chosen = [(archive, bases[0]), latest[0]]
    require(newest == expected["ncm_version"],
            f"NUP update version mismatch: requires NCM {expected['ncm_version']} (not a display version)")
    exefs = {}
    for a, p in chosen:
        if p.exefs_dir != ABSENT:
            for name, member in a.walk(p.exefs_dir):
                exefs[name] = (a, member)
    require({name: m.sha256 for name, (_, m) in exefs.items()} == expected["exefs_sha256"],
            "Game + update ExeFS does not match the verified HWAoI profile. "
            "Wrong build or incomplete game dump; no patches were applied.")
    selected = {}
    for a, p in chosen:
        if p.romfs_dir != ABSENT:
            for name, member in a.walk(p.romfs_dir):
                selected[name] = (a, member)
    require(bool(selected), "selected packages contain no RomFS")
    check_tree(selected)
    files = sorted(((name, a, m) for name, (a, m) in selected.items()), key=lambda item: item[0].encode("utf-8"))
    require(romfs_inventory([(name, m) for name, _, m in files]) == expected.get("romfs_inventory"),
            "Game + update RomFS inventory does not match the complete supported game. "
            "Check that the update NUP belongs to this game dump. A modified resource tree is unsupported.")
    return chosen, exefs, files


def verified_game(archive, expected, update_archive=None):
    """verified_application, or verified_with_update when a separate update NUP is given; same return shape as the latter."""
    if update_archive is None:
        packages, exefs, files = verified_application(archive, expected)
        return ([(archive, p) for p in packages], {name: (archive, m) for name, (_, m) in exefs.items()},
                [(name, archive, m) for name, m in files])
    return verified_with_update(archive, update_archive, expected)


def nup_identity(archive):
    return {"path": str(archive.path), "size": archive.file_size, "header_sha256": archive.header_sha256,
            "toc_sha256": archive.toc_sha256, "toc_offset": 0x80, "toc_size": archive.toc_size}


@contextlib.contextmanager
def nup_inputs(game, update):
    with Nup(game) as archive, (Nup(update) if update else contextlib.nullcontext()) as extra:
        require(extra is None or extra.path != archive.path, "The update NUP must be a different file from the game NUP")
        yield archive, extra


def nup_exefs(game, update, expected):
    with nup_inputs(game, update) as (archive, extra):
        _, exefs, _ = verified_game(archive, expected, extra)
        return {name: NupFile(source.path, member) for name, (source, member) in exefs.items()}


def direct_extent(member, base, name):
    row = {"offset": base + member.offset, "size": member.size}
    if member.codec:
        require(max(member.size, member.stored_size) <= Nup.MAX_MEMBER,
                f"Compressed NUP member exceeds the direct-read limit: {name}")
        row["stored_size"] = member.stored_size
    return row


def _copy_raw(archive, member, cache, cache_hash, chunk=8 << 20):
    """Stream an uncompressed member into the cache, verifying its SHA-256 (members may exceed the reader's bound)."""
    digest = hashlib.sha256()
    done = 0
    while done < member.size:
        data = archive._read(member.offset + done, min(chunk, member.size - done))
        digest.update(data)
        cache.write(data)
        cache_hash.update(data)
        done += len(data)
    require(digest.hexdigest() == member.sha256, f"update member SHA-256 mismatch: {member.name}")


def prepare(nup_path, output, expected, reserve_bytes=8 << 30, update_path=None, *, direct=False):
    """Raw game-NUP members stay in place; compressed members and every update-NUP member go to cache.bin.

    Direct mode records extents in [game NUP][update NUP] and writes only the index.
    """
    output = Path(output).resolve()
    if output.exists():
        index = output / "index.json"
        require(direct and (not any(output.iterdir()) or
                (index.is_file() and json.loads(index.read_text(encoding="utf-8")).get("storage") == DIRECT_STORAGE)),
                "RomFS output exists; choose a new directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with nup_inputs(nup_path, update_path) as (archive, update):
        before = [a.path.stat() for a in (archive, update) if a is not None]
        chosen, exefs, files = verified_game(archive, expected, update)
        actual = {name: member.sha256 for name, (_, member) in exefs.items()}
        bases = {archive: 0, update: archive.file_size}
        cached = lambda a, m: not direct and (a is not archive or m.codec == 1)
        unique = {(id(a), m.offset, m.stored_size, m.sha256): m for _, a, m in files if cached(a, m)}
        estimated = sum((m.size + 15) & ~15 for m in unique.values())
        require(direct or shutil.disk_usage(output.parent).free >= estimated + reserve_bytes,
                f"RomFS cache needs {estimated} bytes plus {reserve_bytes} bytes free headroom")
        output.mkdir(exist_ok=direct)
        marker = output / "preparation.json"
        if not direct:
            marker.write_text(json.dumps({"status": "incomplete", "source": str(archive.path)}), encoding="utf-8")
        entries, locations, offset, verified = [], {}, 0, 0
        cache_hash = hashlib.sha256()
        t0 = time.monotonic()
        # A failed preparation leaves only an explicitly incomplete, fresh output.
        with (contextlib.nullcontext() if direct else (output / "cache.bin.part").open("xb")) as cache:
            for i, (name, a, member) in enumerate(files):
                if direct:
                    entries.append({"path": name, **direct_extent(member, bases[a], name),
                                    "sha256": member.sha256, "storage": "nup"})
                    continue
                if not cached(a, member):
                    virtual_offset = member.offset
                else:
                    key = id(a), member.offset, member.stored_size, member.sha256
                    if key not in locations:
                        padding = (-offset) % 16
                        if padding:
                            cache.write(bytes(padding))
                            cache_hash.update(bytes(padding))
                            offset += padding
                        locations[key] = archive.file_size + offset
                        if member.codec == 1:
                            data = a.read_member(member)
                            cache.write(data)
                            cache_hash.update(data)
                        else:
                            _copy_raw(a, member, cache, cache_hash)
                        offset += member.size
                        verified += 1
                    virtual_offset = locations[key]
                entries.append({"path": name, "offset": virtual_offset, "size": member.size,
                                "sha256": member.sha256, "storage": "cache" if cached(a, member) else "nup"})
                if i % 200 == 0 or i + 1 == len(files):
                    print(f"RomFS {i + 1}/{len(files)}, cache {offset / 2**30:.2f} GiB, {time.monotonic()-t0:.1f}s", flush=True)
            if cache is not None:
                cache.flush()
                os.fsync(cache.fileno())
        after = [a.path.stat() for a in (archive, update) if a is not None]
        require([(s.st_size, s.st_mtime_ns) for s in before] == [(s.st_size, s.st_mtime_ns) for s in after],
                "source NUP changed during preparation")
        storage = DIRECT_STORAGE if direct else STORAGE
        manifest = {"status": "pass", "storage": storage,
                    "source": "validated NUP tables; payload hashes checked by the runtime",
                    "title_id": expected["title_id"], "ncm_version": expected["ncm_version"],
                    "exefs_sha256": actual, "nup_path": str(archive.path), "nup_size": archive.file_size,
                    "romfs_inventory": expected["romfs_inventory"],
                    "nup_header_sha256": archive.header_sha256, "nup_toc_sha256": archive.toc_sha256,
                    "nup_toc_offset": 0x80, "nup_toc_size": archive.toc_size,
                    "cache_size": offset, "cache_sha256": cache_hash.hexdigest(),
                    "romfs_size": archive.file_size + offset, "romfs_sha256": "",
                    "files": entries, "selected_packages": [p.index for a, p in chosen if a is archive],
                    "compressed_extents_verified": verified, "raw_payload_verification": "runtime-first-open"}
        if update is not None:
            manifest["update_nup"] = {**nup_identity(update), "selected_packages": [p.index for a, p in chosen if a is update]}
        if direct:
            manifest["romfs_size"] += update.file_size if update is not None else 0
            manifest["exefs"] = {name: direct_extent(member, bases[source], name)
                                 for name, (source, member) in exefs.items()}
        if not direct:
            (output / "cache.bin.part").rename(output / "cache.bin")
        index = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
            pending = Path(stream.name)
            stream.write(index)
        try:
            pending.replace(output / "index.json")
        finally:
            pending.unlink(missing_ok=True)
        if not direct:
            marker.write_text(json.dumps({"status": "complete", "files": len(files), "cache_bytes": offset}), encoding="utf-8")
        return {"directory": str(output), "files": len(files), "cache_bytes": offset,
                "raw_bytes_not_copied": sum(m.size for _, a, m in files if not m.codec and not cached(a, m)),
                "verification": manifest["source"], "storage": storage}
