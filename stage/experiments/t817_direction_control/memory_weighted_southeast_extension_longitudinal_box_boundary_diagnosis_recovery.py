"""Independently verify both archived boundary stops without native simulation."""

import math
import os
from pathlib import Path
import struct
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_vehicle_envelope as runner

core = runner.core
DOC = runner.DOC.with_name("southeast_extension_longitudinal_box_boundary_diagnosis_recovery")
RUN = runner.RUN.with_name(DOC.name)
ROW = struct.Struct("<20d")


def vector_metrics(data, goal, lower_y):
    rows = np.frombuffer(data, dtype="<f8").reshape(-1, 20)
    assert np.isfinite(rows).all()
    assert np.array_equal(rows[:, 0], np.arange(1, len(rows) + 1))
    assert not rows[:, 16:20].any()
    crossing, = np.flatnonzero(rows[:, 3] < lower_y)
    distance = np.hypot(rows[:, 2] - goal[0], rows[:, 3] - goal[1])
    nearest = int(distance.argmin())
    return len(rows), rows[crossing - 1], rows[crossing], rows[nearest], distance[crossing], distance[nearest]


def scalar_metrics(data, goal, lower_y):
    rows = list(ROW.iter_unpack(data))
    crossed = []
    nearest = rows[0]
    minimum = math.inf
    for index, row in enumerate(rows, 1):
        assert row[0] == index and all(map(math.isfinite, row))
        assert row[16:20] == (0., 0., 0., 0.)
        distance = math.dist(row[2:4], goal)
        if distance < minimum:
            nearest, minimum = row, distance
        if row[3] < lower_y:
            crossed.append(index - 1)
    crossing, = crossed
    return len(rows), rows[crossing - 1], rows[crossing], nearest, math.dist(rows[crossing][2:4], goal), minimum


def measure(data, source_arm, goal, lower_y, calculate):
    assert core.sha(data) == source_arm["telemetry_sha256"]
    count, before, after, nearest, final_distance, minimum_distance = calculate(data, goal, lower_y)
    assert count == after[0] == source_arm["physics"]
    assert 0 < before[0] == after[0] - 1 and before[3] >= lower_y > after[3]
    assert source_arm["outcome"] == "boundary" and source_arm["complete_sha256"] is None
    assert source_arm["last_step"]["boundary_sides"] == ["south"]
    return dict(physics_rows=count, first_boundary_step=int(after[0]),
                first_boundary_time_s=round(after[1], 6), previous_in_domain_step=int(before[0]),
                previous_in_domain_y_m=round(before[3], 8), first_boundary_y_m=round(after[3], 8),
                first_boundary_x_m=round(after[2], 8), goal_distance_at_boundary_m=round(final_distance, 8),
                minimum_goal_distance_m=round(minimum_distance, 8), minimum_goal_distance_step=int(nearest[0]),
                collision_flag_at_boundary=False, arrival_flag_at_boundary=False,
                timeout_flag_at_boundary=False, stored_contact_flag_at_boundary=False)


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    worker = RUN / role
    worker.mkdir()
    os.chdir(worker)
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    root = core.read(core.ROOT / auth["root"])
    endpoint = core.read(core.ROOT / auth["endpoint_result"][role])
    proof = core.read(core.ROOT / auth["clearance"][role])
    assert root["split"] == "training_only" and root["id"] == endpoint["root"] == proof["root"]
    assert proof["static_qualified"] and not endpoint["qualifies_safe_vs_nonarrival"]
    kept = core.read(core.ROOT / auth["original_main"])
    calculate = vector_metrics if role == "main" else scalar_metrics
    results = {}
    for arm, label, directory in zip(endpoint["arms"], ("T501", "T786"), ("main", "audit"), strict=True):
        guard()
        data = (core.ROOT / auth["endpoint_run"] / directory / "physics.f64").read_bytes()
        results[label] = measure(data, arm, root["goal"], root["field_xy_m"]["lower"][1], calculate)
    assert kept["role"] == "main"
    assert all(results["T501"][key] == kept[key] for key in results["T501"])
    return dict(state="STAGE_SOUTH_BOUNDARY_ARCHIVES_AUDITED", root=root["id"], arms=results,
                first_command_difference_decision=endpoint["first_distinct_command_decision"],
                static_conditioned_south_margin_m=proof["corrected_bounds"]["south_limit"]["conditional_m"],
                native_initializations=0, native=0, native_physics_steps=0, model_calls=0,
                sampling_calls=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN / f"{role}_result.json", solve(auth, role))
