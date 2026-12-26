"""Audit one westbound Stage entry between a short box and an opposite post."""

from copy import deepcopy
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_south_staggered_wall_slot as static

runner, core, prior = static.runner, static.core, static.prior
DOC = runner.DOC.with_name("east_apron_box_post_inward")
RUN = runner.RUN.with_name(DOC.name)


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    worker = RUN / role
    worker.mkdir()
    os.chdir(worker)
    guard = runner.front.make_guard(status["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    root = core.read(DOC / "ROOT.json")
    atlas = core.read(core.ROOT / auth["geometry"][role])
    topology = core.read(core.ROOT / auth["topology"][role])
    assert root["split"] == "training_only" and atlas["identity"] == topology["identity"]
    start, goal = (np.array(root[key]) for key in ("start", "goal"))
    yaw = root["start_yaw_rad"]
    assert start[1] == goal[1] and goal[0] < start[0] and yaw == math.pi

    def line(begin, end, count):
        return np.column_stack((np.linspace(begin, end, count), np.full(count, goal[1])))

    early_x, late_x = root["critical_x_m"]
    route = static.source.route_separation(
        auth, line(early_x, late_x, 65), line(start[0], goal[0], 65),
        ((early_x-late_x)/128, (start[0]-goal[0])/128), guard, audit,
    )
    start_gap, goal_gap = static.source.base.north.lineage(auth, root, guard, audit)
    roles = prior.match_role(root, {"integration_sha256": "pending"}, prior.eval_registry(auth), .65, audit)
    obstacles = deepcopy(atlas["obstacles"])
    assert len(obstacles) == 21 and len(root["obstacles"]) == 2
    for name, change in root["obstacles"].items():
        assert obstacles[name]["kind"] == change["kind"]
        assert obstacles[name]["quaternion"] == [1., 0., 0., 0.]
        obstacles[name]["position"][:2] = change["xy"]
    field = static.source.base.south.field_boxes(**root["field_xy_m"])

    end_x = goal[0] - root["beyond_goal_m"]
    terminal_x = goal[0] + root["terminal_approach_m"]
    corridor, window = line(start[0],end_x,65), line(terminal_x,end_x,65)
    sweep = static.source.base.south.occupancy
    full_bounds = sweep(auth, role, corridor, np.full(65,yaw), 0., obstacles, field, guard)
    terminal_bounds = sweep(auth, role, window, np.full(65,yaw), 0., obstacles, field, guard)
    straight_pad = (start[0]-end_x)/128
    terminal_pad = (terminal_x-end_x)/128 + root["terminal_lateral_halfwidth_m"]
    full, conditioned = (min(row[key] for row in full_bounds.values())-straight_pad
                         for key in ("full_m","conditional_m"))
    terminal_full, terminal_conditioned = (min(row[key] for row in terminal_bounds.values())-terminal_pad
                                            for key in ("full_m","conditional_m"))
    field_min = min(full_bounds[name][k]-straight_pad
                    for name in field for k in ("full_m","conditional_m"))
    terminal_field_min = min(terminal_bounds[name][k]-terminal_pad
                             for name in field for k in ("full_m","conditional_m"))
    distance = prior.occupied.scalar_clearance if audit else prior.occupied.clearance
    solids = [{name: shape} for name, shape in {**obstacles, **field}.items()]
    reference = min(distance(point, solid) for point in corridor for solid in solids) - straight_pad
    target = min(distance(goal, solid) for solid in solids)
    probes = start - np.column_stack((root["early_probes_m"],np.zeros(4)))
    echoes = static.first_returns(probes, yaw, obstacles,
                                  {name: row["side"] for name,row in root["obstacles"].items()}, guard, audit)
    seen = {name: echoes[0][name] is not None and sum(row[name] is not None for row in echoes) >= 3
            for name in root["obstacles"]}
    admissible_full = bool(min(full,terminal_full) > 0.)
    admissible_conditional = bool(min(conditioned,terminal_conditioned) > 0.)
    gates = dict(lineage=min(start_gap,goal_gap)>=.65,route=min(row["critical_m"] for row in route)>=.65,
                 role=not roles["exact"] and not roles["joint_near"],
                 clearance=admissible_full or admissible_conditional,boundary=bool(min(field_min,terminal_field_min)>=.30),
                 reference=bool(reference>=.30),target=bool(target>=.50),visibility=all(seen.values()))
    guard()
    return dict(state="STAGE_EAST_APRON_BOX_POST_INWARD_STATIC_AUDITED", root=root["id"],
                gates=gates, static_qualified=all(gates.values()), route=route,
                admit="full" if admissible_full else "conditioned" if admissible_conditional else "none",
                start_gap_m=round(start_gap,8), goal_gap_m=round(goal_gap,8), evaluation_metadata=roles,
                full_clearance_m=round(full,8), conditional_clearance_m=round(conditioned,8),
                terminal_full_clearance_m=round(terminal_full,8), terminal_conditional_clearance_m=round(terminal_conditioned,8),
                field_m=round(field_min,8), terminal_field_m=round(terminal_field_min,8),
                reference_m=round(reference,8), target_m=round(target,8), echoes=echoes, seen=seen,
                full_bounds=full_bounds, terminal_bounds=terminal_bounds,
                native_initializations=0,native=0,native_physics_steps=0,model_calls=0,
                sampling_calls=0,optimizer_steps=0,acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN / f"{role}_result.json", solve(auth, role))
