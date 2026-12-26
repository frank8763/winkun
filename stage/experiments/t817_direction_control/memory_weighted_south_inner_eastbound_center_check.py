"""Read-only qualification of the single closest south-inner candidate center."""

import os
from copy import deepcopy
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

import memory_weighted_north_apron_opposed_post_wall as apron
import memory_weighted_northeast_eastbound_terminal_space_preparation as space
import memory_weighted_south_inner_eastbound_joint_preparation as original
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core = space.runner, space.core
DOC = runner.DOC.with_name("south_inner_eastbound_center_check").resolve()
RUN = runner.RUN.with_name("south_inner_eastbound_center_check").resolve()
PROBES = (0.0, 0.15, 0.30, 0.45, 1.75, 2.05)
SHIFTS = {"real_rect_obs_8": (0.498617, 1.45), "real_circle_obs_8": (1.068617, -1.45)}
GOAL = np.asarray([1.875, -6.875])
START = GOAL - np.asarray([3.70, 0.0])


def detect(obstacles, guard, audit):
    packet_positions = START + np.column_stack((PROBES, np.zeros(len(PROBES))))
    echoes = apron.slots.first_returns(packet_positions, 0.0, obstacles,
                                       {name: int(np.sign(y)) for name, (_, y) in SHIFTS.items()},
                                       guard, audit)
    passed = all(
        echoes[0][name] is not None and sum(row[name] is not None for row in echoes[:4]) >= 3
        for name in SHIFTS
    ) and all(value is None for row in echoes[4:] for value in row.values())
    return bool(passed), echoes


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN / role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(status["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    boxes, starts, goals, east_lo, east_hi = space.geometry(auth, role, guard, audit)
    closed = core.read(core.ROOT / auth["new_closed_root"])
    starts = np.concatenate((starts, [[closed["start"], closed["start"]]]))
    goals = np.concatenate((goals, [[closed["goal"], closed["goal"]]]))
    atlas = core.read(core.ROOT / auth["geometry"][role])["obstacles"]
    fixed = {key: value for key, value in atlas.items() if key not in SHIFTS}
    local = {key: deepcopy(atlas[key]) for key in SHIFTS}
    for key, shape in local.items():
        shape["position"][:2] = SHIFTS[key]
    field_lo, field_hi = np.asarray(auth["field_box"])
    lower = space.prior.access.screen.prior.lower
    rect = space.prior.rect_gap
    start_lo, start_hi = START, START
    goal_lo, goal_hi = GOAL, GOAL
    route = lower(rect(START + [0.15, 0.0], GOAL - [0.65, 0.0], boxes, audit))
    full_route = lower(rect(START, GOAL, boxes, audit))
    start_gap = lower(rect(start_lo, start_hi, starts, audit))
    goal_gap = lower(rect(goal_lo, goal_hi, goals, audit))
    body_lo = np.column_stack((east_lo, east_lo)) if False else None
    span = 3.70
    local_lo = np.vstack((east_lo, east_lo + [span - 1.30, -0.18]))
    local_hi = np.vstack((east_hi + [span, 0.0], east_hi + [span + 1.0, 0.18]))
    field = lower(min((local_lo + START - field_lo).min(), (field_hi - local_hi - GOAL + GOAL).min()))
    body_gap = apron.straight.gap(local_lo + START, local_hi + GOAL, fixed, audit)
    centers = np.asarray([shape["position"][:2] for shape in local.values()])
    extent = np.asarray([shape["size"][:2] if shape["kind"] == "box" else [shape["size"][0]] * 2
                         for shape in local.values()])
    shape_lo, shape_hi = centers - extent, centers + extent
    shape_gap = apron.straight.gap(shape_lo + START, shape_hi + GOAL, fixed, audit)
    shape_field = lower(min((shape_lo + START - field_lo).min(), (field_hi - shape_hi - GOAL + GOAL).min()))
    gates = dict(route=route >= 0.65, start=start_gap >= 0.65, goal=goal_gap >= 0.65,
                 field=field >= 0.30, body=body_gap > 0.0, shapes=shape_gap > 0.0 and shape_field > 0.0)
    visible, echoes = (detect(dict(fixed, **local), guard, audit) if all(gates.values()) else (False, []))
    return dict(state="STAGE_SOUTH_INNER_EASTBOUND_CENTER_AUDITED", center=GOAL.tolist(),
                start=START.tolist(), margins_m=dict(route=route, full_route=full_route,
                start=start_gap, goal=goal_gap, field=field, body=body_gap, shapes=shape_gap,
                shape_field=shape_field), gates=gates, center_echo_pass=visible, echoes=echoes,
                source_routes=60, route_boxes=len(boxes), exclusion_only=7,
                native_initializations=0, native=0, native_physics_steps=0,
                model_calls=0, optimizer_steps=0, sampling_calls=0, acceptance=0)


def supervise(auth):
    runner.RUN = RUN
    runner.DOC = DOC
    runner.supervise(auth)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
