"""Check a fixed Stage passage between a transverse box tip and a parallel wall."""

from copy import deepcopy
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_south_outer_same_side_posts as source

runner, core, prior = source.runner, source.core, source.prior
DOC = runner.DOC.with_name("east_south_staggered_wall_slot")
RUN = runner.RUN.with_name(DOC.name)


def first_returns(points, yaw, obstacles, sides, guard, audit):
    engine = None
    if not audit:
        import mujoco as engine

    readings = []
    for point in points:
        guard()
        frame = dict(poses=np.array([[*point, yaw]]),
                     states=np.zeros((1, 120)), actions=np.zeros((1, 2)))
        rays = [prior.ray_row(frame, 0, beam, obstacles, audit, engine) for beam in range(48)]
        row = {}
        for name, side in sides.items():
            hits = (ray for ray in rays if ray["predicted_surface"] == name
                    and 15. <= side * ray["relative_bearing_deg"] <= 80.
                    and ray["predicted_m"] <= 2.20)
            hit = min(hits, key=lambda ray: (ray["predicted_m"], ray["ray"]), default=None)
            row[name] = None if hit is None else [hit["ray"], hit["predicted_m"]]
        readings.append(row)
    return readings


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    worker = RUN / role
    worker.mkdir()
    os.chdir(worker)
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"

    root = core.read(DOC / "ROOT.json")
    atlas = core.read(core.ROOT / auth["geometry"][role])
    topology = core.read(core.ROOT / auth["topology"][role])
    assert root["split"] == "training_only" and atlas["identity"] == topology["identity"]
    start, goal = (np.array(root[key]) for key in ("start", "goal"))
    yaw = root["start_yaw_rad"]
    assert start[0] == goal[0] and goal[1] < start[1] and yaw == -math.pi / 2

    def line(begin, end, count):
        return np.column_stack((np.full(count, start[0]), np.linspace(begin, end, count)))

    route_start, route_stop = root["critical_y_m"]
    critical = line(route_start, route_stop, 65)
    travel = line(start[1], goal[1], 65)
    route = source.route_separation(auth, critical, travel,
                                    ((route_start-route_stop)/128, (start[1]-goal[1])/128),
                                    guard, audit)
    start_gap, goal_gap = source.base.north.lineage(auth, root, guard, audit)
    roles = prior.match_role(root, {"integration_sha256": "pending"}, prior.eval_registry(auth), .65, audit)

    obstacles = deepcopy(atlas["obstacles"])
    assert len(obstacles) == 21 and len(root["walls"]) == 2
    for name, change in root["walls"].items():
        assert obstacles[name]["kind"] == "box" and obstacles[name]["quaternion"] == [1., 0., 0., 0.]
        obstacles[name]["position"][:2] = change["xy"]
    field = source.base.south.field_boxes(**root["field_xy_m"])
    reach = goal[1] - root["beyond_goal_m"]
    corridor = line(start[1], reach, 65)
    window = line(goal[1] + root["terminal_approach_m"], reach, 65)
    sweep = source.base.south.occupancy
    full_path = sweep(auth, role, corridor, np.full(65, yaw), 0., obstacles, field, guard)
    terminal = sweep(auth, role, window, np.full(65, yaw), 0., obstacles, field, guard)
    line_pad = (start[1] - reach) / 128
    terminal_pad = (window[0, 1] - reach) / 128 + root["terminal_lateral_halfwidth_m"]
    full = min(row["full_m"] for row in full_path.values()) - line_pad
    conditional = min(row["conditional_m"] for row in full_path.values()) - line_pad
    terminal_full = min(row["full_m"] for row in terminal.values()) - terminal_pad
    terminal_conditional = min(row["conditional_m"] for row in terminal.values()) - terminal_pad
    boundary = min(full_path[name][key] for name in field for key in ("full_m", "conditional_m")) - line_pad
    terminal_boundary = min(terminal[name][key] for name in field for key in ("full_m", "conditional_m")) - terminal_pad

    distance = prior.occupied.scalar_clearance if audit else prior.occupied.clearance
    solids = [{name: shape} for name, shape in {**obstacles, **field}.items()]
    reference = min(distance(point, solid) for point in corridor for solid in solids) - line_pad
    target = min(distance(goal, solid) for solid in solids)
    probes = start - np.column_stack((np.zeros(4), root["early_probes_m"]))
    echoes = first_returns(probes, yaw, obstacles, {name: row["side"] for name, row in root["walls"].items()},
                           guard, audit)
    seen = {name: echoes[0][name] is not None and sum(row[name] is not None for row in echoes) >= 3
            for name in root["walls"]}
    gates = dict(lineage=min(start_gap, goal_gap) >= .65,
                 route=min(row["critical_m"] for row in route) >= .65,
                 role=not roles["exact"] and not roles["joint_near"],
                 clearance=min(full, terminal_full) > 0. or min(conditional, terminal_conditional) > 0.,
                 boundary=min(boundary, terminal_boundary) >= .30, reference=reference >= .30,
                 target=target >= .50, visibility=all(seen.values()))
    guard()
    return dict(state="STAGE_EAST_SOUTH_STAGGERED_WALL_SLOT_STATIC_AUDITED", root=root["id"],
                gates=gates, static_qualified=all(gates.values()), route=route,
                start_gap_m=round(start_gap, 8), goal_gap_m=round(goal_gap, 8), evaluation_metadata=roles,
                full_clearance_m=round(full, 8), conditional_clearance_m=round(conditional, 8),
                terminal_full_clearance_m=round(terminal_full, 8),
                terminal_conditional_clearance_m=round(terminal_conditional, 8),
                boundary_m=round(boundary, 8), terminal_boundary_m=round(terminal_boundary, 8),
                reference_m=round(reference, 8), target_m=round(target, 8), echoes=echoes, seen=seen,
                full_path_bounds=full_path, terminal_bounds=terminal,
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
