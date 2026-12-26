"""Correct only the ordered reference bounds of the fixed westbound source."""

import copy
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_east_inner_westbound_gate_then_box_post_static as base

core, runner, driver = base.core, base.runner, base.driver
PARENT_DOC, PARENT_RUN = base.DOC, base.RUN
DOC = base.DOC.with_name("east_inner_westbound_reference_audit")
RUN = base.RUN.with_name(DOC.name)
ENTRY = Path(__file__).resolve()


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    (RUN / role).mkdir()
    guard = runner.front.make_guard(status["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    original = PARENT_RUN / f"{role}_result.json"
    assert driver.file_sha(original) == auth["inputs_sha256"][str(original.relative_to(core.ROOT))]
    result = copy.deepcopy(core.read(original))
    root = core.read(DOC / "ROOT.json")
    assert (DOC / "ROOT.json").read_bytes() == (PARENT_DOC / "ROOT.json").read_bytes()
    obstacles = core.read(core.ROOT / auth["geometry"][role])["obstacles"]
    for name, shape in root["obstacles"].items():
        obstacles[name]["position"][:2] = shape["xy"]
    start = np.asarray(root["start"])
    beyond = np.asarray(root["goal"]) - [root["beyond_goal_m"], 0.]
    lo, hi = np.minimum(start, beyond)[None], np.maximum(start, beyond)[None]
    assert (lo <= hi).all()
    guard()
    geometry = base.prior.vehicle.straight.geometry
    if audit:
        distances = {name: geometry.lower(geometry.scalar_gap(lo[0], hi[0], name, shape))
                     for name, shape in obstacles.items()}
    else:
        distances = {name: geometry.lower(geometry.vector_gaps(lo, hi, shape).min())
                     for name, shape in obstacles.items()}
    corrected = min(distances.values())
    result["reference_correction"] = dict(original_reference_m=result["margins_m"]["reference"],
        ordered_lower_m=lo[0].tolist(), ordered_upper_m=hi[0].tolist(), per_obstacle_m=distances,
        original_result_sha256=driver.file_sha(original), unchanged_geometry=True,
        unchanged_probes_seed_and_thresholds=True)
    result["margins_m"]["reference"] = corrected
    result["gates"]["reference"] = corrected >= .30
    result["static_qualified"] = all(result["gates"].values())
    result["state"] = "STAGE_EAST_INNER_WESTBOUND_REFERENCE_CORRECTED_STATIC_AUDITED"
    guard()
    return result


def register():
    assert os.sched_getaffinity(0) == {14} and not RUN.exists()
    assert core.read(PARENT_DOC / "BACKUP_READBACK_RECEIPT.json")["state"] == driver.VERIFIED
    auth = core.read(PARENT_DOC / "AUTHORIZATION.json")
    paths = {core.ROOT / name for name in auth["inputs_sha256"]}
    paths.update({ENTRY, DOC / "ROOT.json", DOC / "PROTOCOL.md", PARENT_DOC / "QUALIFICATION_ERRATUM.json",
                  PARENT_DOC / "BACKUP_READBACK_RECEIPT.json", PARENT_DOC / "RESTORE_INDEX.json",
                  PARENT_DOC / "EXECUTION.json", PARENT_RUN / "main_result.json", PARENT_RUN / "audit_result.json"})
    now = time.time()
    auth.update(state="REGISTERED_STAGE_WESTBOUND_REFERENCE_AUDIT", unit="stage-memory-weighted-east-inner-west-reference-audit.service",
        root_file=str((DOC / "ROOT.json").relative_to(core.ROOT)), start_epoch=now, stop_epoch=now+240,
        scout_wait_stop_epoch=now+120, inputs_sha256={str(p.relative_to(core.ROOT)): driver.file_sha(p) for p in sorted(paths)})
    core.write(DOC / "AUTHORIZATION.json", auth)
    driver.launch(auth["unit"].removesuffix(".service"), "14-15", 245, (ENTRY, "supervise"), DOC / "LAUNCH.json")


if __name__ == "__main__":
    mode, = sys.argv[1:]
    if mode == "register": register()
    elif mode == "close":
        with patch.multiple(base, DOC=DOC, RUN=RUN, ENTRY=ENTRY): base.close()
    else:
        auth = core.read(DOC / "AUTHORIZATION.json")
        with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=ENTRY):
            if mode == "supervise":
                with base.pause_on_overlap(runner, RUN): runner.supervise(auth)
            else:
                assert mode in auth["role_cpus"]
                core.write(RUN / f"{mode}_result.json", solve(auth, mode))
