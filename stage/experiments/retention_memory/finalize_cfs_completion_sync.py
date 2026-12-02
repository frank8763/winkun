"""Publish the post-audit C/F/S closeout delta with full remote readback."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import os
import signal
import tarfile
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/closeout_20261202/cfs_completion"
TAG = "stage-cfs-completion-final-2026-12-02"
sys_path = ROOT / "stage/experiments/closeout_20261202"
import sys
sys.path.insert(0, str(sys_path))
import archive as A
A.TAG = TAG


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def main():
    begin = time.monotonic()
    stop = time.time() + 120
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(TimeoutError("fixed final sync stop")))
    identity = dict(pid=os.getpid(), startticks=Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19],
                    cgroup=Path("/proc/self/cgroup").read_text().strip(),
                    cpus=sorted(os.sched_getaffinity(0)))
    save(DOC / "FINAL_SYNC_IDENTITY.json", dict(state="STARTED", identity=identity,
         launch_epoch=time.time(), tag=TAG))
    files = [
        ROOT / "stage/docs/RESEARCH_STATUS.md",
        DOC / "RESULTS.md",
        DOC / "COST_RECONCILIATION.json",
        DOC / "POST_FINALIZER_CHECK.json",
        ROOT / "stage/docs/closeout_20261202/OVERNIGHT_NEXT_PLAN.md",
        DOC / "EVIDENCE_REMOTE_RECEIPT.json",
        DOC / "RESTORE_INDEX.json",
        Path(__file__),
    ]
    files = sorted(files)
    rows = [dict(path=str(path.relative_to(ROOT)), bytes=path.stat().st_size, sha256=digest(path))
            for path in files]
    manifest = dict(state="FINALIZATION_DELTA", prior_release="stage-cfs-completion-2026-12-02",
                    files=rows, bytes=sum(row["bytes"] for row in rows))
    manifest_path = DOC / "FINALIZATION_MANIFEST.json"
    save(manifest_path, manifest)
    rows.append(dict(path=str(manifest_path.relative_to(ROOT)), bytes=manifest_path.stat().st_size,
                     sha256=digest(manifest_path)))
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="stage-cfs-final-") as work:
        work = Path(work); pack = work / "finalization-delta.tar.gz"; downloaded = work / "readback.tar.gz"
        with pack.open("wb") as stream, gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w|") as archive:
                for row in rows:
                    if time.time() >= stop: raise TimeoutError("fixed final sync stop")
                    data = (ROOT / row["path"]).read_bytes()
                    assert len(data) == row["bytes"] and digest(ROOT / row["path"]) == row["sha256"]
                    info = tarfile.TarInfo(row["path"]); info.size = len(data); info.mode = 0o644
                    archive.addfile(info, io.BytesIO(data))
        rid = A.release()["id"]
        meta = A.post_and_readback(rid, pack, downloaded)
        with tarfile.open(downloaded, "r:gz") as archive:
            members = archive.getmembers()
            assert [member.name for member in members] == [row["path"] for row in rows]
            for member, row in zip(members, rows, strict=True):
                assert member.size == row["bytes"]
                assert hashlib.file_digest(archive.extractfile(member), "sha256").hexdigest() == row["sha256"]
        index = DOC / "FINALIZATION_RESTORE_INDEX.json"
        index_data = dict(state="FINALIZATION_DELTA_READBACK_VERIFIED", archive=meta, files=rows)
        save(index, index_data)
        index_meta = A.post_and_readback(rid, index, work / "readback-index.json")
        receipt = dict(state=A.VALID, tag=TAG, archive=meta, restore_index=index_meta,
                       paths=len(rows), source_bytes=sum(row["bytes"] for row in rows),
                       elapsed_s=time.monotonic() - begin, originals_deleted=0,
                       prior_release="stage-cfs-completion-2026-12-02")
        save(DOC / "FINALIZATION_REMOTE_RECEIPT.json", receipt)
        save(DOC / "FINAL_SYNC_COST.json", dict(state="PASS", identity=identity,
             elapsed_s=time.monotonic() - begin, archive_bytes=meta["bytes"], paths=len(rows),
             restore_index_bytes=index_meta["bytes"], stop_epoch=stop))
        print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
