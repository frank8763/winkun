"""Bounded F/S completion runner with the 2026-12-03 source lock."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/closeout_20261203/cfs_completion"
OUT_ROOT = ROOT / "stage/runs/t792_cfs_completion_20261203"
OUT = OUT_ROOT / "execution"
LOCK = DOC / "CONSTRAINED_PPO_NEXT_LOCK.json"

sys.path.insert(0, str(ROOT / "stage/experiments/retention_memory"))
import cfs_completion_20261202 as legacy

legacy.ROOT = ROOT
legacy.DOC = DOC
legacy.OUT_ROOT = OUT_ROOT
legacy.OUT = OUT
legacy.FAILED_OUT_ROOT = OUT_ROOT / "failed"
legacy.LOCK = LOCK
legacy.UNITS = {
    "preflight": "stage-cfs-20261203-preflight.service",
    "isolation": "stage-cfs-20261203-isolation.service",
    "main": "stage-cfs-20261203-main.service",
    "audit": "stage-cfs-20261203-audit.service",
    "sync": "stage-cfs-20261203-sync.service",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def source_lock():
    previous = read(DOC / "SOURCE_LOCK.json")
    current = {}
    for name in previous:
        path = ROOT / name
        if not path.is_file():
            raise FileNotFoundError(name)
        current[name] = digest(path)
    return current


def check_source_lock():
    assert read(DOC / "SOURCE_LOCK.json") == source_lock(), "current source drift"


legacy.source_lock = source_lock
legacy.check_source_lock = check_source_lock

if __name__ == "__main__":
    legacy.run_mode(sys.argv[1])
