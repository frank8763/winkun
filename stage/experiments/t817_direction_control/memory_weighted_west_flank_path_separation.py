"""Measure spatial separation of two archived autonomous west-flank routes."""

import argparse
import itertools
import math
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "west_flank_path_separation"
RUN = core.BASE_RUN / DOC.name
SOURCE = core.BASE_RUN / "endpoint_qualification"
SOURCE_DOC = core.DOC / SOURCE.name
TASK = "train_endpoint_west_flank"
SUPERVISOR = core.supervisor


def paths():
    assert core.read(SOURCE_DOC / "EXECUTION.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    assert core.read(SOURCE_DOC / "BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    approved, = (row for row in core.read(SOURCE / "RESET_CHECKS.json")["resets"] if row["root"] == TASK)
    original, = (row for row in core.read(SOURCE / "main_result.json")["rows"] if row["root"] == TASK)
    inventory = {row["path"]: row["sha256"] for row in core.read(SOURCE_DOC / "RESTORE_INDEX.json")["members"]}
    output = []
    for arm, reference in enumerate(original["endpoints"]):
        path = SOURCE / f"{TASK}_{arm}.npz"
        assert reference["safe"] and core.sha(path.read_bytes()) == reference["file_sha256"]
        assert inventory[str(path.relative_to(core.ROOT))] == reference["file_sha256"]
        with np.load(path, allow_pickle=False) as data:
            assert data["scene"].item() == approved["scene_sha256"]
            assert core.sha(data["initial_native_integration"].tobytes()) == approved["integration_sha256"]
            assert data["goal"].tolist() == approved["goal_xy"]
            assert data["weights"].tolist() == [float(arm)] * reference["decisions"]
            assert not data["end_flags"][:-1].any() and data["end_flags"][-1].tolist() == [0, 1, 0]
            assert int(data["native_counts"].sum()) == reference["physics"]
            poses = np.vstack([data["poses"][:1, :3], data["next_poses"][:, :3]]).astype(np.float64)
            assert np.isfinite(poses).all() and len(poses) == reference["decisions"] + 1
            entry = np.flatnonzero(np.linalg.norm(poses[:, :2] - data["goal"], axis=1) <= .65)
            assert len(entry) and entry[0] > 8
            output.append(poses[:entry[0]])
    assert core.same(output[0][0], output[1][0])
    return output


def distances(points, polyline, guard, audit):
    starts = polyline[:-1]
    edges = polyline[1:] - starts
    if audit:
        result = []
        segments = [(x, y, dx, dy, dx*dx+dy*dy) for (x, y), (dx, dy) in zip(starts, edges, strict=True)]
        for px, py in points:
            guard()
            best = math.inf
            for x, y, dx, dy, length2 in segments:
                fraction = min(1., max(0., ((px-x)*dx+(py-y)*dy)/length2)) if length2 else 0.
                best = min(best, math.hypot(px-x-fraction*dx, py-y-fraction*dy))
            result.append(best)
        return np.asarray(result)
    length2 = (edges**2).sum(axis=1)
    offsets = points[:, None, :] - starts
    dots = (offsets * edges).sum(axis=2)
    projected = np.clip(np.divide(dots, length2, out=np.zeros_like(dots), where=length2 > 0.), 0., 1.)
    return np.linalg.norm(offsets - projected[:, :, None] * edges, axis=2).min(axis=1)


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time() + auth["audit_limit_s" if audit else "main_limit_s"])
    guard = make_guard(deadline, audit=True)
    guard()
    left, right = paths()
    summary = []
    for source, target in ((left, right), (right, left)):
        gap = distances(source[:, :2], target[:, :2], guard, audit)
        longest = max((sum(1 for _ in group) for reaches, group in itertools.groupby(gap >= .05)
                       if reaches), default=0)
        summary.append(dict(points=len(gap), max_m=round(float(gap.max()), 8),
                            peak_point=int(np.argmax(np.round(gap, 8))), longest_run_ge_5cm=longest))
    overlapping = min(len(left), len(right))
    sync_gap = np.linalg.norm(left[:overlapping, :2] - right[:overlapping, :2], axis=1)
    arcs = [np.r_[0., np.cumsum(np.linalg.norm(np.diff(pose[:, :2], axis=0), axis=1))] for pose in (left, right)]
    grid = np.linspace(0., min(arc[-1] for arc in arcs), overlapping)
    heading = [np.interp(grid, arc, np.unwrap(pose[:, 2])) for arc, pose in zip(arcs, (left, right), strict=True)]
    gap = np.rad2deg(np.abs((heading[0] - heading[1] + np.pi) % (2*np.pi) - np.pi))
    guard()
    return dict(state="ARCHIVED_WEST_FLANK_SPATIAL_SEPARATION_MEASURED", directions=summary,
                same_decision_max_m=round(float(sync_gap.max()), 8),
                arclength_max_heading_gap_deg=round(float(gap.max()), 8),
                cleared_preparation_screen=any(row["longest_run_ge_5cm"] >= 8 for row in summary),
                native_physics_steps=0, native=0, model_calls=0, optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC / "AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN / f"{role}_result.json", solve(auth, args.audit))
