#!/usr/bin/env python3
"""Read-only audit of sealed source semantics for T1091-R1.

This does not infer missing timestamps as if they were recorded, does not fit
anything, and does not inspect Phase. It records what the sealed README/code
actually establish and what remains unavailable for training.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "stage/docs/day_20261206/global_static_fixed_panel/submission_T1090"
OUT = ROOT / "stage/runs/t817_direction_control/t1091_r1_preflight"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main():
    sources = {
        "S1": {
            "archive": "Supplement_S1.zip",
            "time": "FAIL_ABSOLUTE_TIMESTAMP_MISSING",
            "evidence": [
                "README states six observed frames and uses metre gaps",
                "scan_features.py uses frames 3 and 5 with a .4 second denominator",
                "absolute timestamp of each frame and decision instant is not stored",
            ],
            "units": "PARTIAL",
            "unit_evidence": "gaps/actions metres, scan range normalized by 6 m, velocities/rates mixed in derived channels",
            "actions": "TWO_ACTIONS_PER_START",
        },
        "S3": {
            "archive": "Supplement_S3.zip",
            "time": "PASS_RELATIVE_HISTORY_ONLY",
            "evidence": [
                "README states 19 consecutive packets",
                "readout.py uses np.arange(19)*.2 for history",
                "future projection starts after 3.6 seconds and is a label/readout target",
            ],
            "units": "PARTIAL",
            "unit_evidence": "distances in metres unless explicitly mm, restored float32 normalized ranges",
            "actions": "FIXED_U_A_BRANCHES",
        },
        "S4": {
            "archive": "Supplement_S4.zip",
            "time": "PASS_RELATIVE_HISTORY_ONLY",
            "evidence": [
                "README states 19 observation packets and 3.6 second history",
                "future projection is generated only for readout/scoring",
            ],
            "units": "PARTIAL",
            "unit_evidence": "metres except paired contrast RMSE in mm",
            "actions": "FIXED_C_B_A_U_BRANCHES",
        },
        "S5": {
            "archive": "Supplement_S5.zip",
            "time": "PASS_RELATIVE_HISTORY_ONLY",
            "evidence": [
                "README states 19-frame prefix and retained 3.6 second history",
                "measured future body pose is stored as target, not input",
            ],
            "units": "PARTIAL",
            "unit_evidence": "distances metres, angles radians, displayed errors mm/mrad",
            "actions": "FIXED_U_A_BRANCHES",
        },
        "S6": {
            "archive": "Supplement_S6.zip",
            "time": "PASS_RELATIVE_HISTORY_ONLY",
            "evidence": [
                "README states every prefix has 19 rows",
                "U/A intervention begins at 3.6 seconds",
                "targets are future poses and cannot be input",
            ],
            "units": "PARTIAL",
            "unit_evidence": "poses/gaps metres and radians, longitudinal metric mm",
            "actions": "FIXED_C_B_A_U_BRANCHES",
        },
        "S7": {
            "archive": "Supplement_S7.zip",
            "time": "PASS_RELATIVE_HISTORY_ONLY",
            "evidence": [
                "README states primary knots 3.8–6.0 seconds at .2 seconds",
                "readout is frozen and all future-motion variants are retrospective",
            ],
            "units": "PARTIAL",
            "unit_evidence": "SI inputs, outputs mm/mm^2, scaled speed and normalized coordinates",
            "actions": "FIXED_U_A_BRANCHES",
        },
        "S8": {
            "archive": "Supplement_S8.zip",
            "time": "PASS_EARLY_ONLY",
            "evidence": [
                "README states history through 3.6 seconds",
                "later/within/range48/coast48 groups use future increments and cannot support a 3.6 second decision",
            ],
            "units": "PARTIAL",
            "unit_evidence": "SI inputs, wheel/translation diagnostics in mixed mm and radians",
            "actions": "FIXED_U_A_BRANCHES",
        },
        "S9": {
            "archive": "Supplement_S9.zip",
            "time": "PASS_EARLY_ONLY",
            "evidence": [
                "README states 3.6 second single-endpoint histories",
                "later groups use observations through 4.8/5.4/5.8 seconds and are forbidden for the original decision",
            ],
            "units": "PARTIAL",
            "unit_evidence": "inputs scaled/SI, labels/check_mm in mm, geometry in metres/radians",
            "actions": "FIXED_U_A_BRANCHES",
        },
    }
    archive_hashes = {}
    for name, meta in sources.items():
        p = BASE / meta["archive"]
        archive_hashes[name] = {"archive": meta["archive"], "sha256": sha(p.read_bytes()), "size": p.stat().st_size}
    result = {
        "protocol": "T1091-R1",
        "status": "NO-GO / SOURCE_CONTRACT_INCOMPLETE",
        "runtime": {"python": sys.version, "platform": platform.platform()},
        "sources": sources,
        "archive_hashes": archive_hashes,
        "field_level_time_contract": "FAIL",
        "unit_contract": "FAIL",
        "continuous_action_support": "FAIL_FIXED_BRANCHES_ONLY",
        "training_authorized": False,
        "reason": "Relative history grids are documented for S3-S9, but source records lack sealed per-row absolute decision timestamps and continuous action support.",
    }
    write("SOURCE_TIME_UNIT_CONTRACT.json", result)
    write("ACTION_SUPPORT_PREVIEW.json", {
        "status": "FAIL_FIXED_BRANCHES_ONLY",
        "observed_action_families": ["two_action_S1", "C_B_A_U_fixed_branches"],
        "continuous_action_support": False,
        "d_max": None,
        "reason": "sealed supplements do not contain a continuous action support set suitable for Actor extrapolation audit",
    })
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
