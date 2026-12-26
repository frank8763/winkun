"""Extend Stage route exclusions and screen archived finite-end terminal evidence."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_outer_northbound_space_preparation as upstream
from memory_weighted_parallel_stage_pause import pause_on_overlap


runner, core = upstream.runner, upstream.core
DOC = core.DOC / "east_outer_coverage_and_terminal_preparation"
RUN = core.BASE_RUN / DOC.name
ENTRY = Path(__file__).resolve()
CHUNK_BOXES = 4096
NEAR_M = 1.
ADVANTAGE_M = .05
FOLLOW_STEPS = 500


def sources(auth, role, guard, audit):
    labels, groups, starts, goals, lo, hi = upstream.sources(auth, role, guard, audit)
    addition = core.read(core.ROOT / auth["east_route_addition"])
    root_path = addition["closed_root_file"]
    root = core.read(core.ROOT / root_path)
    assert root["split"] == "training_only" and addition["previous_routes"] == len(labels) == 66
    assert [row["branch"] for row in addition["added_routes"]] == ["T501", "T786"]
    for row in addition["added_routes"]:
        guard()
        assert row["root_file"] == root_path and row["outcome"] == "arrival" and not row["exclusion_only"]
        assert auth["inputs_sha256"][row["path"]] == row["sha256"]
        item = dict(row, root=root_path, physics=row["historical_physics_steps"], flags=[0, 1, 0, 0])
        boxes = np.asarray(upstream.coverage.telemetry_boxes(item, guard, audit))
        assert boxes.shape == (98, 2, 2)
        assert np.array_equal(boxes[0, 0], np.minimum(boxes[0, 0], root["start"]))
        assert np.array_equal(boxes[0, 1], np.maximum(boxes[0, 1], root["start"]))
        labels.append(dict(row, coverage_boxes=len(boxes)))
        groups.append(boxes)
    starts = np.concatenate((starts, [[root["start"], root["start"]]]))
    goals = np.concatenate((goals, [[root["goal"], root["goal"]]]))
    assert len(labels) == len(groups) == len({row["path"] for row in labels}) == addition["routes_after"] == 68
    assert sum(row["exclusion_only"] for row in labels) == addition["exclusion_only_after"] == 7
    return labels, groups, starts, goals, lo, hi


def write_coverage(folder, groups, guard):
    coverage = np.asarray(np.concatenate(groups), dtype="<f8", order="C")
    assert coverage.shape == (14870, 2, 2) and np.isfinite(coverage).all()
    assert np.all(coverage[:, 0] <= coverage[:, 1])
    chunks = []
    for begin in range(0, len(coverage), CHUNK_BOXES):
        guard()
        block = coverage[begin:begin+CHUNK_BOXES]
        data = block.tobytes()
        name = f"coverage_{begin//CHUNK_BOXES:02d}.f64"
        with (folder / name).open("xb") as out:
            out.write(data)
        chunks.append(dict(file=name, first_box=begin, boxes=len(block), bytes=len(data), sha256=core.sha(data)))
    offsets = np.r_[0, np.cumsum([len(group) for group in groups])].tolist()
    return dict(boxes=len(coverage), group_offsets=offsets, chunks=chunks, sha256=core.sha(coverage.tobytes()))


def terminal_trace(record, part, root, guard, audit):
    guard()
    path = core.ROOT / record
    assert part["telemetry_sha256"] == runner.front.sync.file_sha(path)
    rows = np.fromfile(path, dtype="<f8").reshape(-1, 20)
    assert len(rows) == part["physics"] and np.isfinite(rows).all()
    assert np.array_equal(rows[:, 0], np.arange(1, len(rows)+1))
    assert np.allclose(rows[:, 1], rows[:, 0]*.002, rtol=0., atol=1e-8)
    assert not rows[:-1, 16:].any()
    flags = {"timeout": [0, 0, 1, 0], "collision": [1, 0, 0, 1]}
    assert rows[-1, 16:].tolist() == flags[part["outcome"]]
    assert not part["last_step"]["domain"] and not part["last_step"]["boundary_sides"]
    lower, upper = (np.asarray(root["field_xy_m"][side]) for side in ("lower", "upper"))
    positions = np.vstack((root["start"], rows[:, 2:4]))
    assert np.all(positions >= lower) and np.all(positions <= upper)
    goal = root["goal"]
    if audit:
        ranges = [math.dist(point, goal) for point in positions]
        closest = min(range(len(ranges)), key=ranges.__getitem__)
        near = next((i for i, value in enumerate(ranges) if value <= NEAR_M), None)
    else:
        ranges = np.linalg.norm(positions - goal, axis=1)
        closest = int(np.argmin(ranges))
        entries = np.flatnonzero(ranges <= NEAR_M)
        near = int(entries[0]) if len(entries) else None
    return ranges, closest, near


def terminal_screen(case, role, guard, audit):
    root = core.read(core.ROOT / case["root_file"])
    report = core.read(core.ROOT / case["results"][role])
    assert root["id"] == report["root"] and root["split"] == "training_only"
    traces = [terminal_trace(path, part, root, guard, audit)
              for path, part in zip(case["telemetry"], report["arms"], strict=True)]
    horizon = 0
    if all(near is not None for _, _, near in traces):
        horizon = min(FOLLOW_STEPS, *(len(ranges)-1-near for ranges, _, near in traces))
    arms = []
    for (ranges, closest, near), part in zip(traces, report["arms"], strict=True):
        gain = None if near is None or horizon < FOLLOW_STEPS else float(ranges[near]-ranges[near+horizon])
        arms.append(dict(outcome=part["outcome"], physics=part["physics"], first_within_1m_step=near,
                         closest_step=int(closest), closest_m=round(float(ranges[closest]), 7),
                         final_m=round(float(ranges[-1]), 7),
                         first_500_step_net_approach_m=None if gain is None else round(gain, 7)))
    best_advantage = arms[0]["closest_m"] - arms[1]["closest_m"]
    a, b = (item["first_500_step_net_approach_m"] for item in arms)
    approach_advantage = None if a is None or b is None else round(b-a, 7)
    return dict(root=root["id"], family=root["family"], arms=arms, closest_advantage_m=round(best_advantage, 7),
                approach_advantage_m=approach_advantage,
                motion_lead_gate=(best_advantage >= ADVANTAGE_M and approach_advantage is not None
                                  and approach_advantage >= ADVANTAGE_M))


def solve(auth, role):
    p = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == p["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    folder = RUN / role
    folder.mkdir()
    os.chdir(folder)
    guard = runner.front.make_guard(p["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    labels, groups, starts, goals, lo, hi = sources(auth, role, guard, audit)
    coverage = write_coverage(folder, groups, guard)
    assert len(starts) == len(goals) and starts.shape[1:] == goals.shape[1:] == (2, 2)
    assert lo.shape == hi.shape == (26, 2)
    checks = [terminal_screen(case, role, guard, audit) for case in auth["terminal_cases"]]
    assert len(checks) == len({row["family"] for row in checks}) == 4
    assert sum(arm["physics"] for row in checks for arm in row["arms"]) == auth["terminal_historical_steps"]
    guard()
    return dict(state="STAGE_EAST_OUTER_COVERAGE_AND_TERMINAL_PREPARATION_AUDITED",
                route_index=labels, coverage=coverage, routes=68, exclusion_only=7,
                start_identity_boxes=starts.tolist(), goal_identity_boxes=goals.tolist(),
                terminal_screen=checks, supporting_families=[row["family"] for row in checks if row["motion_lead_gate"]],
                native_initializations=0, native=0, native_physics_steps=0, model_calls=0,
                optimizer_steps=0, sampling_calls=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=ENTRY):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
