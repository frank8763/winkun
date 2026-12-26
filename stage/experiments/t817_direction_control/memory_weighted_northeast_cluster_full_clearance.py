"""Apply the two independently checked clearance bounds to the whole fixed arena."""

import argparse
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_northeast_cluster_clearance_diagnostic as diagnostic


PRIOR = diagnostic.prior
CORE = PRIOR.core
SUPERVISOR = PRIOR.SUPERVISOR
DOC = PRIOR.DOC.with_name("northeast_cluster_full_clearance")
RUN = PRIOR.RUN.with_name(DOC.name)


def lower(value):
    return math.floor(value * 1e8) / 1e8


def solve(auth, role, isolated):
    started = time.monotonic()
    audit = role == "audit"
    deadline = min(auth["stop_epoch"], time.time() + auth[f"{role}_limit_s"]) - 5
    guard = PRIOR.make_guard(deadline, audit=True)
    paths = {key: CORE.ROOT / relative for key, relative in auth["files"].items()}
    for prefix, keys in (("static", ("root", f"original_{role}")),
                         ("atlas", (f"geometry_{role}",)),
                         ("diagnostic", (f"diagnostic_{role}",))):
        members = diagnostic.verified_index(paths[f"{prefix}_index"], paths[f"{prefix}_receipt"])
        for key in keys:
            path = paths[key]
            assert members[str(path.relative_to(CORE.ROOT))] == diagnostic.sync.file_sha(path)
    root = CORE.read(paths["root"])
    original = CORE.read(paths[f"original_{role}"])
    two_surfaces = CORE.read(paths[f"diagnostic_{role}"])
    atlas = CORE.read(paths[f"geometry_{role}"])
    obstacles = atlas["obstacles"]
    assert atlas["identity"]["scene_sha256"] == auth["scene_sha256"]
    assert len(obstacles) == 21 and not original["qualified"] and len(original["comparisons"]) == 34
    points, yaws, _, point_pad, body_pad = PRIOR.poses(root, auth["vehicle"], audit)
    assert round(body_pad, 8) == original["body_pad_m"]
    prior_body = PRIOR.template_clearances(points, yaws, obstacles, body_pad, guard, audit)
    assert prior_body == original["body_clearance_m"]
    point_clearance = PRIOR.scalar_clearance if audit else PRIOR.clearance
    rows = {}
    for name, geometry in sorted(obstacles.items()):
        guard()
        prior_reference = min(point_clearance(p, {name: geometry}) for p in points) - point_pad
        sample_overlap = None
        if geometry["kind"] == "cylinder":
            reference = min(diagnostic.circle_gaps(points, root, auth["vehicle"], geometry, audit))
            body = prior_body[name] - 0.5e-8
        else:
            assert geometry["kind"] == "box"
            reference = prior_reference
            gaps = [diagnostic.axis_gap(p, yaw, geometry, audit) for p, yaw in zip(points, yaws, strict=True)]
            sample_overlap = sum(gap <= 0 for gap in gaps)
            body = max(prior_body[name] - 0.5e-8, min(gaps) - body_pad)
        rows[name] = dict(kind=geometry["kind"], prior_reference_m=round(prior_reference, 8),
                          prior_body_m=prior_body[name], reference_lower_m=lower(reference),
                          body_lower_m=lower(body), template_overlap_samples=sample_overlap)
    edge = 7. - float(np.abs(points).max()) - point_pad
    edge_body = prior_body["arena_boundary"]
    rows["arena_boundary"] = dict(kind="boundary", prior_reference_m=round(edge, 8), prior_body_m=edge_body,
                                  reference_lower_m=lower(edge), body_lower_m=lower(edge_body - 0.5e-8),
                                  template_overlap_samples=None)
    assert min(row["prior_reference_m"] for row in rows.values()) == original["reference_clearance_m"]
    assert abs(rows[two_surfaces["reference_obstacle"]]["reference_lower_m"] - two_surfaces["reference_exact_m"]) <= 1.1e-8
    assert rows[two_surfaces["body_obstacle"]]["body_lower_m"] == two_surfaces["separating_lower_bound_m"]
    reference_name = min(rows, key=lambda name: rows[name]["reference_lower_m"])
    body_name = min(rows, key=lambda name: rows[name]["body_lower_m"])
    reference_min = rows[reference_name]["reference_lower_m"]
    body_min = rows[body_name]["body_lower_m"]
    gates = dict(original["gates"], reference_clearance=reference_min >= .30, body_clearance=body_min > 0.)
    guard()
    return dict(state="NORTHEAST_CLUSTER_FULL_CLEARANCE_AUDITED", root=root["id"],
                static_qualified=all(gates.values()), original_gates=original["gates"], gates=gates, rows=rows,
                reference_min_m=reference_min, reference_surface=reference_name,
                body_min_m=body_min, body_surface=body_name,
                goal_entry_m=original["goal_entry_m"], goal_clearance_m=original["goal_clearance_m"],
                comparisons=len(original["comparisons"]), native=0, native_initializations=0,
                native_physics_steps=0, model_calls=0, sampling_calls=0, optimizer_steps=0, acceptance=0,
                elapsed_seconds=time.monotonic() - started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    arguments = parser.parse_args()
    auth = CORE.read(DOC / "AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if arguments.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        with patch.object(SUPERVISOR, "run_once", PRIOR.supervise_role):
            SUPERVISOR.main()
    else:
        role = "audit" if arguments.audit else "main"
        progress = CORE.read(RUN / "PROGRESS.json")
        gate = progress["role_isolation"][role]
        assert progress["supervisor_pid"] == os.getppid() and os.sched_getaffinity(0) == {14}
        assert gate["sampled_seconds"] >= 30 and auth["start_epoch"] <= gate["end_epoch"] < auth["stop_epoch"]
        isolated = gate["sampled_seconds"]
        if any(SUPERVISOR.overlapping_pids().values()):
            isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
        CORE.write(RUN / f"{role}_result.json", solve(auth, role, isolated))
