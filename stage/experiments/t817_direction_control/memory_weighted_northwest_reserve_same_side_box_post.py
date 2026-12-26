"""Check one locked westbound same-side box and cylinder Stage root."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_north_terminal_reserve_preparation as preparation
from memory_weighted_parallel_stage_pause import pause_on_overlap

access = preparation.access
screen, runner, core = access.screen, access.runner, access.core
apron, slots = screen.apron, screen.slots
DOC = runner.DOC.with_name("northwest_reserve_same_side_box_post")
RUN = runner.RUN.with_name(DOC.name)


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    folder = RUN / role
    folder.mkdir()
    os.chdir(folder)
    guard = runner.front.make_guard(status["roles_deadline_epoch"]-4, audit=True)
    audit = role == "audit"
    root = core.read(DOC / "ROOT.json")
    start, goal = (np.asarray(root[k]) for k in ("start", "goal"))
    assert root["split"] == "training_only" and root["start_yaw_rad"] == math.pi
    np.testing.assert_allclose(start-goal, [auth["span_m"], 0.], atol=1e-12, rtol=0.)
    reserve = core.read(core.ROOT / auth["reserve"][role])
    chosen = next(row for row in reserve["results"]["northwest"]["components"] if [0, 0] in row["cells"])
    assert chosen["count"] == 3 and np.all(goal >= [-6., 7.]) and np.all(goal <= [-5.75, 7.25])
    assert auth["field_boxes"]["northwest"] == [root["field_xy_m"][k] for k in ("lower","upper")]
    with patch.object(apron.diagonal.grid, "telemetry_boxes", access.telemetry_boxes):
        routes = screen.route_bounds(auth, start, goal, guard, audit)
    start_gap, goal_gap = slots.source.base.north.lineage(auth, root, guard, audit)
    roles = slots.prior.match_role(root, {"integration_sha256": "pending"}, slots.prior.eval_registry(auth), .65, audit)
    lo, hi = preparation.body_bounds(auth, role, audit)
    envelope = core.read(core.ROOT / auth["envelope"][role])
    ids = [row["id"] for row in envelope["rows"]]
    left, right = [root[k]["name"] for k in ("box","post")]
    atlas = core.read(core.ROOT / auth["geometry"][role])
    obstacles = atlas["obstacles"]
    assert len(obstacles) == 21 and obstacles[left]["kind"] == "box" and obstacles[right]["kind"] == "cylinder"
    for key in ("box", "post"):
        change = root[key]
        geom = obstacles[change["name"]]
        assert geom["quaternion"] == [1., 0., 0., 0.]
        geom["position"][:2] = change["xy"]
    beyond = np.array([root["beyond_goal_m"], 0.])
    flank = root["terminal_lateral_halfwidth_m"]
    bounds = {"corridor": (lo+goal, hi+start),
              "terminal": (lo+goal-beyond-[0., flank], hi+goal+[root["terminal_approach_m"], flank])}
    field_lo, field_hi = (np.asarray(root["field_xy_m"][k]) for k in ("lower","upper"))
    boundary = screen.prior.lower(min(min((a-field_lo).min(), (field_hi-b).min()) for a,b in bounds.values()))
    gaps = {zone: apron.geometry_gaps(*limits, obstacles, ids, guard, audit) for zone, limits in bounds.items()}
    minimum = {zone: min(value for group in rows.values() for value in group.values()) for zone, rows in gaps.items()}
    reference = apron.straight.gap((goal-beyond)[None], start[None], obstacles, audit)
    target = apron.straight.gap(goal[None], goal[None], obstacles, audit)
    probes = root["early_probes_m"] + root["late_probes_m"]
    echo = slots.first_returns(start-np.column_stack((probes, np.zeros(len(probes)))),
                               math.pi, obstacles, {left:1,right:1}, guard, audit)
    early = echo[0][left] is not None and sum(item[left] is not None for item in echo[:4]) >= 3
    late = echo[0][right] is None and all(item[right] is not None for item in echo[4:])
    gates = dict(route=min(item["critical_m"] for item in routes) >= .65, lineage=min(start_gap,goal_gap) >= .65,
                 evaluation=not roles["exact"] and not roles["joint_near"], clearance=min(minimum.values()) > 0.,
                 boundary=boundary >= .30, reference=reference >= .30, target=target >= .50,
                 early_box=early, late_post=late)
    guard()
    return dict(state="STAGE_NORTHWEST_RESERVE_SAME_SIDE_BOX_POST_STATIC_AUDITED", root=root["id"],
                static_qualified=all(gates.values()), gates=gates, routes=routes, evaluation_metadata=roles,
                start_gap_m=round(start_gap,8), goal_gap_m=round(goal_gap,8), boundary_m=boundary,
                geometry_gaps_m=gaps, minimum_m=minimum, reference_m=reference, target_m=target, echoes=echo,
                native_initializations=0, native=0, native_physics_steps=0, model_calls=0,
                sampling_calls=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            core.write(RUN/f"{role}_result.json", solve(auth, role))
