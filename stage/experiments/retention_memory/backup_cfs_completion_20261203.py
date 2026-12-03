"""RAM-bounded backup/readback helper for the 2026-12-03 CFS closeout.

The default workflow is read-only ``plan`` followed, after the closeout has
stopped writing, by ``pack`` or the explicitly networked ``upload`` mode.
Files are hashed and copied in streams; no member is read into memory in full.
The upload mode is intentionally opt-in so merely importing or inspecting this
module cannot publish anything.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Iterable


ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/closeout_20261203/cfs_completion"
RUN = ROOT / "stage/runs/t792_cfs_completion_20261203"
REPO = "frank8763/winkun"
TAG = "stage-cfs-completion-2026-12-03"
GH = ROOT.parent / "outputs/stage_migration/tools/gh"

MANIFEST = DOC / "BACKUP_MANIFEST_20261203.json"
LOCAL_RECEIPT = DOC / "BACKUP_LOCAL_RECEIPT_20261203.json"
REMOTE_RECEIPT = DOC / "BACKUP_REMOTE_RECEIPT_20261203.json"
RESTORE_INDEX = DOC / "BACKUP_RESTORE_INDEX_20261203.json"
READBACK_RECEIPT = DOC / "BACKUP_READBACK_RECEIPT_20261203.json"
LOCAL_ARCHIVE = RUN / "backup_20261203.tar.zst"
READBACK_NAME = "BACKUP_MANIFEST.json"
CHUNK_BYTES = 1 << 20


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        # Temporary archives live under /dev/shm during upload.  They are
        # never archive members; keep their diagnostic path printable without
        # pretending it is a repository-relative evidence path.
        return str(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(CHUNK_BYTES)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def sha256_stream(stream) -> str:
    digest = hashlib.sha256()
    while True:
        block = stream.read(CHUNK_BYTES)
        if not block:
            break
        digest.update(block)
    return digest.hexdigest()


def stream_equals(stream, expected: bytes) -> bool:
    offset = 0
    while offset < len(expected):
        block = stream.read(min(CHUNK_BYTES, len(expected) - offset))
        if not block or block != expected[offset : offset + len(block)]:
            return False
        offset += len(block)
    return stream.read(1) == b""


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def excluded(path: Path) -> bool:
    # Generated receipts and archives must not become self-referential members.
    if path.name.endswith(".writing"):
        return True
    if path in {MANIFEST, LOCAL_RECEIPT, REMOTE_RECEIPT, RESTORE_INDEX, READBACK_RECEIPT, LOCAL_ARCHIVE}:
        return True
    return False


def iter_tree(root: Path) -> Iterable[Path]:
    if not root.exists():
        return
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise RuntimeError(f"symlink is not an archive input: {path}")
        if path.is_file() and not excluded(path):
            yield path


def input_paths() -> list[Path]:
    paths = list(iter_tree(DOC)) + list(iter_tree(RUN))
    # Keep the source-locked entry points with the closeout evidence.  They are
    # small and make the backup useful for a later local restore without
    # archiving the entire transitive SOURCE_LOCK tree.
    paths.extend(
        ROOT / item
        for item in (
            "stage/experiments/retention_memory/cfs_completion_20261203.py",
            "stage/experiments/retention_memory/cfs_completion_20261203_preflight.py",
            "stage/experiments/retention_memory/cfs_completion_20261202.py",
            "stage/experiments/retention_memory/backup_cfs_completion_20261203.py",
        )
    )
    seen: set[Path] = set()
    result: list[Path] = []
    for path in sorted(paths):
        if path in seen:
            continue
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(f"missing or symlink input: {path}")
        seen.add(path)
        result.append(path)
    return result


def snapshot() -> list[dict[str, object]]:
    rows = []
    for path in input_paths():
        before = path.stat()
        digest = sha256_file(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ino) != (
            after.st_size,
            after.st_mtime_ns,
            after.st_ino,
        ):
            raise RuntimeError(f"input changed while hashing: {path}")
        rows.append({"path": rel(path), "bytes": before.st_size, "sha256": digest})
    return rows


def manifest_bytes(rows: list[dict[str, object]]) -> bytes:
    value = {
        "schema": 1,
        "state": "FROZEN_INPUT_SNAPSHOT",
        "tag": TAG,
        "scope": [rel(DOC), rel(RUN)],
        "source_entry_points": [
            "stage/experiments/retention_memory/cfs_completion_20261203.py",
            "stage/experiments/retention_memory/cfs_completion_20261203_preflight.py",
            "stage/experiments/retention_memory/cfs_completion_20261202.py",
            "stage/experiments/retention_memory/backup_cfs_completion_20261203.py",
        ],
        "members": rows,
        "source_bytes": sum(int(row["bytes"]) for row in rows),
    }
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def add_streamed_file(tar: tarfile.TarFile, path: Path, arcname: str, size: int) -> None:
    info = tarfile.TarInfo(arcname)
    info.size = size
    info.mode = 0o644
    info.mtime = 0
    with path.open("rb") as stream:
        tar.addfile(info, stream)


def build_archive(archive_path: Path, rows: list[dict[str, object]], manifest: bytes) -> dict[str, object]:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive_path.with_name(archive_path.name + ".writing")
    if temporary.exists():
        temporary.unlink()
    output = temporary.open("wb")
    proc = subprocess.Popen(
        ["zstd", "-q", "-3", "-T1", "-c"],
        stdin=subprocess.PIPE,
        stdout=output,
    )
    try:
        assert proc.stdin is not None
        with tarfile.open(fileobj=proc.stdin, mode="w|", format=tarfile.GNU_FORMAT) as tar:
            for row in rows:
                path = ROOT / str(row["path"])
                current = path.stat()
                if current.st_size != int(row["bytes"]):
                    raise RuntimeError(f"input changed before archive: {path}")
                add_streamed_file(tar, path, str(row["path"]), int(row["bytes"]))
            info = tarfile.TarInfo(READBACK_NAME)
            info.size = len(manifest)
            info.mode = 0o644
            info.mtime = 0
            tar.addfile(info, __import__("io").BytesIO(manifest))
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("zstd failed while building backup archive")
    except BaseException:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        raise
    finally:
        # Popen does not close a file object passed as stdout for us.
        try:
            output.close()
        except Exception:
            pass
    temporary.replace(archive_path)
    return {"path": rel(archive_path), "bytes": archive_path.stat().st_size, "sha256": sha256_file(archive_path)}


def verify_archive(archive_path: Path, rows: list[dict[str, object]], manifest: bytes) -> None:
    expected = [str(row["path"]) for row in rows] + [READBACK_NAME]
    proc = subprocess.Popen(["zstd", "-dcq", str(archive_path)], stdout=subprocess.PIPE)
    try:
        assert proc.stdout is not None
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
            seen: list[str] = []
            for entry in tar:
                if not entry.isfile() or len(seen) >= len(expected) or entry.name != expected[len(seen)]:
                    raise RuntimeError(f"archive member order/content mismatch: {entry.name}")
                stream = tar.extractfile(entry)
                if stream is None:
                    raise RuntimeError(f"missing archive payload: {entry.name}")
                if entry.name == READBACK_NAME:
                    if entry.size != len(manifest) or not stream_equals(stream, manifest):
                        raise RuntimeError("manifest member mismatch")
                else:
                    row = rows[len(seen)]
                    if entry.size != int(row["bytes"]) or sha256_stream(stream) != row["sha256"]:
                        raise RuntimeError(f"member SHA mismatch: {entry.name}")
                seen.append(entry.name)
        if proc.wait() != 0 or seen != expected:
            raise RuntimeError("zstd readback failed or members were missing")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def local_pack(rows: list[dict[str, object]], manifest: bytes, archive: Path) -> dict[str, object]:
    meta = build_archive(archive, rows, manifest)
    verify_archive(archive, rows, manifest)
    receipt = {
        "state": "LOCAL_MEMBER_SHA_READBACK_VERIFIED",
        "tag": TAG,
        "archive": meta,
        "members": len(rows),
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "source_bytes": sum(int(row["bytes"]) for row in rows),
        "verified_epoch": time.time(),
    }
    write_json(LOCAL_RECEIPT, receipt)
    return receipt


def gh(*args: str, capture: bool = True) -> subprocess.CompletedProcess[str]:
    if not GH.is_file():
        raise FileNotFoundError(f"GitHub CLI not found: {GH}")
    return subprocess.run([str(GH), *args], check=True, text=True, capture_output=capture, timeout=600)


def release() -> dict[str, object]:
    probe = subprocess.run(
        [str(GH), "api", f"repos/{REPO}/releases/tags/{TAG}"],
        text=True,
        capture_output=True,
        timeout=60,
    )
    if probe.returncode == 0:
        return json.loads(probe.stdout)
    return json.loads(
        gh(
            "api",
            "-X",
            "POST",
            f"repos/{REPO}/releases",
            "-f",
            f"tag_name={TAG}",
            "-f",
            "target_commitish=main",
            "-f",
            "name=CFS completion evidence, 2026-12-03",
            "-f",
            "body=RAM-bounded CFS completion evidence with full member readback.",
        ).stdout
    )


def asset_for(release_id: int, name: str) -> dict[str, object] | None:
    data = json.loads(gh("api", f"repos/{REPO}/releases/{release_id}/assets?per_page=100").stdout)
    return next((item for item in data if item.get("name") == name), None)


def download_ranges(url: str, destination: Path, expected_bytes: int) -> None:
    """Read one 1 MiB HTTP range at a time without capturing the whole asset."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="stage-cfs-readback-") as td:
        part = Path(td) / "range.part"
        with destination.open("wb") as output:
            for start in range(0, expected_bytes, CHUNK_BYTES):
                end = min(expected_bytes - 1, start + CHUNK_BYTES - 1)
                if part.exists():
                    part.unlink()
                result = subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--proto",
                        "=https",
                        "--proto-redir",
                        "=https",
                        "--retry",
                        "4",
                        "--connect-timeout",
                        "20",
                        "--max-time",
                        "90",
                        "--range",
                        f"{start}-{end}",
                        "--output",
                        str(part),
                        url,
                    ],
                    text=True,
                    capture_output=True,
                    timeout=120,
                )
                if result.returncode != 0:
                    raise RuntimeError(f"curl range failed {start}-{end}: {result.stderr[-500:]}")
                expected = end - start + 1
                if part.stat().st_size != expected:
                    raise RuntimeError(
                        f"range {start}-{end} returned {part.stat().st_size} bytes, expected {expected}"
                    )
                with part.open("rb") as stream:
                    shutil.copyfileobj(stream, output, length=CHUNK_BYTES)
        if destination.stat().st_size != expected_bytes:
            raise RuntimeError("remote readback length mismatch")


def upload_and_readback(rows: list[dict[str, object]], manifest: bytes) -> dict[str, object]:
    if REMOTE_RECEIPT.exists():
        raise RuntimeError("remote receipt already exists; refusing a duplicate upload")
    manifest_sha = hashlib.sha256(manifest).hexdigest()
    archive_name = f"cfs-completion-20261203-{manifest_sha[:12]}.tar.zst"
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="stage-cfs-upload-") as td:
        archive = Path(td) / archive_name
        readback = Path(td) / "remote-readback.tar.zst"
        build_archive(archive, rows, manifest)
        verify_archive(archive, rows, manifest)
        release_meta = release()
        expected_sha = sha256_file(archive)
        expected_bytes = archive.stat().st_size
        asset = asset_for(int(release_meta["id"]), archive_name)
        if asset is None:
            # Do not use --clobber: an existing asset with the same
            # content-addressed name must be checked, never replaced.
            gh("release", "upload", TAG, str(archive), "--repo", REPO)
            asset = asset_for(int(release_meta["id"]), archive_name)
        if asset is None:
            raise RuntimeError(f"uploaded asset not found: {archive_name}")
        if int(asset["size"]) != expected_bytes:
            raise RuntimeError("remote asset size mismatch")
        if asset.get("digest") and asset["digest"] != "sha256:" + expected_sha:
            raise RuntimeError("remote asset digest mismatch")
        download_ranges(str(asset["browser_download_url"]), readback, expected_bytes)
        if sha256_file(readback) != expected_sha:
            raise RuntimeError("remote archive SHA mismatch")
        verify_archive(readback, rows, manifest)
        archive_meta = {
            "asset_id": asset["id"],
            "asset_name": archive_name,
            "url": asset["browser_download_url"],
            "sha256": expected_sha,
            "bytes": expected_bytes,
        }
    index = {"state": "FULL_MEMBER_SHA_READBACK_VERIFIED", "archive": archive_meta, "members": rows,
             "manifest_sha256": manifest_sha}
    write_json(RESTORE_INDEX, index)
    receipt = {
        "state": "FULL_MEMBER_SHA_READBACK_VERIFIED",
        "tag": TAG,
        "archive": archive_meta,
        "restore_index": {"path": rel(RESTORE_INDEX), "sha256": sha256_file(RESTORE_INDEX),
                           "bytes": RESTORE_INDEX.stat().st_size},
        "members": len(rows),
        "manifest_sha256": manifest_sha,
        "source_bytes": sum(int(row["bytes"]) for row in rows),
        "originals_deleted": 0,
        "verified_epoch": time.time(),
    }
    write_json(REMOTE_RECEIPT, receipt)
    return receipt


def readback_existing(rows: list[dict[str, object]], manifest: bytes) -> dict[str, object]:
    if not REMOTE_RECEIPT.exists():
        raise RuntimeError(f"missing {REMOTE_RECEIPT}; run upload after closeout completion")
    receipt = json.loads(REMOTE_RECEIPT.read_text(encoding="utf-8"))
    archive = receipt["archive"]
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="stage-cfs-readback-") as td:
        path = Path(td) / str(archive["asset_name"])
        download_ranges(str(archive["url"]), path, int(archive["bytes"]))
        if sha256_file(path) != archive["sha256"]:
            raise RuntimeError("existing remote archive SHA mismatch")
        verify_archive(path, rows, manifest)
    result = {"state": "FULL_MEMBER_SHA_READBACK_VERIFIED", "archive": archive,
              "members": len(rows), "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
              "verified_epoch": time.time()}
    write_json(READBACK_RECEIPT, result)
    return result


def run(mode: str) -> None:
    rows = snapshot()
    manifest = manifest_bytes(rows)
    if mode == "plan":
        print(json.dumps({"state": "PLAN_ONLY", "members": len(rows),
                          "source_bytes": sum(int(row["bytes"]) for row in rows),
                          "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
                          "largest_member_bytes": max((int(row["bytes"]) for row in rows), default=0),
                          "tag": TAG}, indent=2))
        return
    write_json(MANIFEST, json.loads(manifest.decode()))
    if mode == "pack":
        print(json.dumps(local_pack(rows, manifest, LOCAL_ARCHIVE), indent=2))
    elif mode == "upload":
        print(json.dumps(upload_and_readback(rows, manifest), indent=2))
    elif mode == "readback":
        print(json.dumps(readback_existing(rows, manifest), indent=2))
    else:
        raise ValueError(mode)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "pack", "upload", "readback"))
    args = parser.parse_args()
    run(args.mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
