"""Full RAM archive, remote member readback, and restore-index verification."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import os
import signal
import sys
import tarfile
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/closeout_20261202/cfs_completion"
OUT = ROOT / "stage/runs/t792_cfs_completion"
RETRY_OUT = ROOT / "stage/runs/t792_cfs_completion_retry"
sys.path.insert(0, str(ROOT / "stage/experiments/closeout_20261202"))
import archive as A
A.TAG = "stage-cfs-completion-2026-12-02"


def main():
    begin = time.monotonic()
    stop = float(os.environ["STAGE_ACTION_STOP"])
    def deadline(*args):
        if args or time.time() >= stop:
            raise TimeoutError("Fixed backup deadline")
    signal.signal(signal.SIGTERM, deadline)
    signal.signal(signal.SIGINT, deadline)
    audit_candidates = [OUT/"execution/audit.json", RETRY_OUT/"execution/audit.json"]
    audits = [p for p in audit_candidates if p.exists()]
    assert audits and all(A.read(p)["state"] == "PASS" for p in audits)
    assert not (DOC/"EVIDENCE_REMOTE_RECEIPT.json").exists()
    roots = [OUT, RETRY_OUT]
    files = sorted([p for root in roots for p in root.rglob("*") if p.is_file()] + [
        p for p in DOC.iterdir() if p.is_file() and p.suffix in (".json", ".txt", ".md", ".log")
        and "SYNC" not in p.name and "sync" not in p.name
        and p.name not in ("EVIDENCE_MANIFEST.json", "RESTORE_INDEX.json", "EVIDENCE_REMOTE_RECEIPT.json")
    ] + [Path(__file__), Path(__file__).with_name("cfs_completion_20261202.py"),
         Path(__file__).with_name("cfs_completion_control.py"),
         Path(__file__).with_name("resource_isolation_evidence.py")])
    assert len(files) == len(set(files))
    rows = [dict(path=str(p.relative_to(ROOT)), bytes=p.stat().st_size, sha256=A.digest(p)) for p in files]
    A.save(DOC/"EVIDENCE_MANIFEST.json", dict(files=rows, bytes=sum(r["bytes"] for r in rows)))
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="stage-cfs-completion-") as work:
        pack = Path(work)/"cfs-completion.tar.gz"
        downloaded = Path(work)/"verified.tar.gz"
        with pack.open("wb") as stream, gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w|") as archive:
                for row in rows:
                    deadline()
                    data = (ROOT/row["path"]).read_bytes()
                    assert hashlib.sha256(data).hexdigest() == row["sha256"]
                    info = tarfile.TarInfo(row["path"]); info.size=len(data); info.mode=0o644
                    archive.addfile(info, io.BytesIO(data))
        rid = A.release()["id"]
        meta = A.post_and_readback(rid, pack, downloaded)
        deadline()
        with tarfile.open(downloaded, "r:gz") as archive:
            members = archive.getmembers()
            assert [m.name for m in members] == [r["path"] for r in rows]
            for member, row in zip(members, rows, strict=True):
                assert member.size == row["bytes"]
                assert hashlib.file_digest(archive.extractfile(member), "sha256").hexdigest() == row["sha256"]
        index = DOC/"RESTORE_INDEX.json"
        A.save(index, dict(archive=meta, encoding="tar.gz", files=rows))
        index_receipt = A.post_and_readback(rid, index, Path(work)/"verified-index")
        deadline()
        A.save(DOC/"EVIDENCE_REMOTE_RECEIPT.json", dict(state=A.VALID, archive=meta,
            restore_index=index_receipt, paths=len(rows), source_bytes=sum(r["bytes"] for r in rows),
            elapsed_s=time.monotonic()-begin, originals_deleted=0, stop_epoch=stop))
        print("All bytes, members and restore index verified", len(rows), flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        A.save(DOC/f"SYNC_FAILURE_{time.time_ns()}.json", dict(traceback=traceback.format_exc()))
        raise
