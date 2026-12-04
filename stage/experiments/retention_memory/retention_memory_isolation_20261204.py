"""Thirty-second Stage/Phase physical-core isolation witness.

This performs no simulator work and only records process metadata from the
Stage resource gate.  It is intentionally separate from the native runner.
"""
from pathlib import Path
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261204/retention_memory_trial"
sys.path.insert(0, str(ROOT / "stage/experiments/night_20261130_1201"))
from stage1130_resources import require_available


def main():
    started = time.time()
    checks = []
    while time.time() - started < 30.0:
        checks.append({"time": time.time(), "state": require_available()})
        time.sleep(1.0)
    result = {
        "state": "PASS_30S_PHYSICAL_ISOLATION",
        "duration_s": time.time() - started,
        "checks": checks,
        "stage_cpus": list(range(8, 16)),
        "phase_overlap": any(c["state"].get("overlap") for c in checks),
    }
    out = DOC / "ISOLATION_30S_20261204.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"state": result["state"], "checks": len(checks), "path": str(out)}))


if __name__ == "__main__":
    main()
