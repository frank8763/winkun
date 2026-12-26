"""Measure successful approaches and carry the audited route exclusions forward."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_goal_reapproach_archive_screen as progress_events
import memory_weighted_north_band_terminal_approach as terminal
import memory_weighted_vehicle_envelope as runner
from memory_weighted_parallel_stage_pause import pause_on_overlap

core = runner.core
DOC = runner.DOC.with_name("successful_terminal_capture_preparation")
RUN = runner.RUN.with_name(DOC.name)


def segment(rows, goal, first_step, audit):
    samples = rows[first_step - 1:]
    positions = samples[:, 2:4]
    aim = goal - positions[0]
    scale = math.hypot(*aim)
    follow = terminal.FOLLOW_PHYSICS_STEPS
    if audit:
        d = [math.hypot(*(goal - p)) for p in positions]
        angles = [abs(math.degrees(terminal.scalar_angle(r, goal))) for r in samples]
        lateral = [abs(float(aim[0]*(y-positions[0, 1])-aim[1]*(x-positions[0, 0]))) / scale
                   for x, y in positions]
        lengths = [math.hypot(*(p-q)) for p, q in zip(positions[1:], positions[:-1], strict=True)]
        changes = [after-before for before, after in zip(d[:-follow], d[follow:], strict=True)]
    else:
        d = np.linalg.norm(positions-goal, axis=1)
        w, x, y, z = samples[:, 5:9].T
        yaw = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        delta = goal-positions
        error = np.arctan2(delta[:, 1], delta[:, 0])-yaw
        angles = np.abs(np.degrees(np.arctan2(np.sin(error), np.cos(error))))
        lateral = np.abs((positions-positions[0]) @ [-aim[1], aim[0]]) / scale
        lengths = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        changes = d[follow:]-d[:-follow]
    assert len(changes) > 0
    return dict(max_abs_heading_deg=round(float(max(angles)), 6),
                target_behind_steps=sum(float(a) >= 90. for a in angles),
                worst_500_step_distance_change_m=round(float(max(changes)), 6),
                max_lateral_m=round(float(max(lateral)), 6),
                path_m=round(math.fsum(lengths), 6),
                steps=len(samples)-1)


def arm(source, guard, audit):
    result = terminal.inspect(source, guard, audit)
    root = core.read(core.ROOT/source["root"])
    folder = (core.ROOT/source["account"]).parent
    identity = core.read(folder/"ATTEMPT.json")
    pose = identity["reset"]
    assert identity["weight"] == source["weight"] and identity["cap"] == root["cap"]
    assert pose["native_steps"] == 0 and pose["goal_xy"] == root["goal"]
    assert pose["scene_sha256"] == source["scene_sha256"]
    assert pose["integration_sha256"] == source["integration_sha256"]
    np.testing.assert_allclose(pose["actual_execution_pose"], [*root["start"], root["start_yaw_rad"]],
                               atol=1e-12, rtol=0.)
    with np.load(core.ROOT/source["commands"], allow_pickle=False) as npz:
        packets = npz["packets"]
        assert packets.shape == (len(npz["commands"]), 120) and np.isfinite(packets).all()
        assert core.sha(packets[0].tobytes()) == pose["initial120_sha256"] == source["packet_sha256"]
        np.testing.assert_array_equal(packets[1:, 117:119], npz["commands"][:-1])
    rows = np.fromfile(core.ROOT/source["telemetry"], dtype="<f8").reshape(-1, 20)
    goal = np.asarray(root["goal"])
    lo, hi = (root["field_xy_m"][edge] for edge in ("lower", "upper"))
    assert np.all(rows[:, 2:4] >= lo) and np.all(rows[:, 2:4] <= hi)
    assert source["outcome"] == "arrival" and result["final_m"] < .20
    distance = np.linalg.norm(np.vstack((root["start"], rows[:, 2:4]))-goal, axis=1)
    events = (progress_events.scalar_events if audit else progress_events.vector_events)(distance, .15)
    result["retreat_015_step"] = events["departure"]
    for band, details in result["bands"].items():
        assert details is not None and details["first_step"] == events[{"1.3": "entry", "0.65": "near"}[band]]
        guard()
        details.update(segment(rows, goal, details["first_step"], audit))
    return result


def inventory(auth, role):
    static = core.read(core.ROOT/auth["prior_routes"][role])
    earlier = core.read(core.ROOT/auth["prior_contract"])
    result = []
    for row in static["routes"]:
        source = row["source"]
        sha = earlier["inputs_sha256"][source]
        assert auth["inputs_sha256"][source] == sha
        result.append(dict(path=source, sha256=sha, method=row["method"],
                           exclusion_only=row.get("exclusion_only", False)))
    assert len(result) == 58
    closed = core.read(core.ROOT/auth["new_exclusion_root"])
    assert closed["split"] == "training_only" and closed["id"] == static["root"]
    diagnosis = core.read(core.ROOT/auth["new_exclusion_diagnosis"][role])
    assert diagnosis["state"] == "STAGE_EAST_SINGLE_POST_RELEASE_ARCHIVE_AUDITED"
    for branch, path in auth["new_exclusions"].items():
        assert diagnosis["arms"][branch]["outcome"] == "east_boundary"
        result.append(dict(path=path, sha256=auth["inputs_sha256"][path], method="physics_box",
                           exclusion_only=True, boundary=["east"], field_xy_m=closed["field_xy_m"],
                           historical_physics_steps=diagnosis["arms"][branch]["steps"]))
    assert len({r["path"] for r in result}) == 60 and sum(r["exclusion_only"] for r in result) == 7
    return dict(routes=result, new_closed_root=closed, prior_route_interpretation=auth["prior_contract"])


def solve(auth, role):
    status = core.read(RUN/"PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN/role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(status["roles_deadline_epoch"]-4, audit=True)
    outcomes = [arm(source, guard, role == "audit") for source in auth["sources"]]
    assert len(outcomes) == 4 and sum(r["physics"] for r in outcomes) == 44413
    near = [r["bands"]["0.65"] for r in outcomes]
    guard()
    return dict(state="STAGE_SUCCESSFUL_TERMINAL_CAPTURE_PREPARATION_AUDITED",
                outcomes=outcomes, reference_near_heading_gap_deg=round(
                    auth["reference_near_abs_heading_deg"]-
                    max(abs(b["target_heading_deg"]) for b in near), 6),
                archive_registry=inventory(auth, role), native_initializations=0, native=0,
                native_physics_steps=0, model_calls=0, optimizer_steps=0, sampling_calls=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            core.write(RUN/f"{role}_result.json", solve(auth, role))
