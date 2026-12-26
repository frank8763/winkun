"""Verify a single northwest Stage box/post root from an audited spatial cell."""

import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_southeast_inner_westbound_box_exit_preparation as space
import memory_weighted_east_south_staggered_wall_slot as lidar
import memory_weighted_remaining_endpoint_role_audit as roles
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core = space.runner, space.core
DOC = runner.DOC.with_name("northwest_inner_eastbound_same_side_box_post")
RUN = runner.RUN.with_name(DOC.name)


def observation(root, obstacles, guard, audit):
    start = np.asarray(root["start"])
    names = tuple(root["obstacles"])
    probes = [*root["early_probes_m"], *root["late_probes_m"]]
    points = start + np.column_stack((probes, np.zeros(len(probes))))
    early = lidar.first_returns(points, 0., obstacles, {name: 1 for name in names}, guard, audit)
    box, post = names
    box_pass = early[0][box] is not None and sum(row[box] is not None for row in early[:4]) >= 3
    post_pass = early[0][post] is None and all(row[post] is not None for row in early[4:])
    goal = np.asarray(root["goal"])
    frame = dict(poses=np.array([[*(goal-[.65, 0.]), 0.], [*goal, 0.]]),
                 states=np.ones((2, 120)), actions=np.zeros((2, 2)))
    engine = None
    if not audit:
        import mujoco as engine
    late = []
    for i in range(2):
        guard()
        rows = [lidar.prior.ray_row(frame, i, j, obstacles, audit, engine) for j in range(48)]
        row = {}
        for name in names:
            hits = [hit for hit in rows if hit["predicted_surface"] == name]
            closest = min(hits, key=lambda hit: (hit["predicted_m"], hit["ray"]), default=None)
            row[name] = None if closest is None else [closest["ray"], closest["predicted_m"]]
        late.append(row)
    return dict(box_pass=box_pass, post_pass=post_pass, early=early, terminal_views=late)


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN / role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(status["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    root = core.read(DOC / "ROOT.json")
    result = core.read(core.ROOT / auth["spatial_result"][role])
    assert root["split"] == "training_only" and root["start_yaw_rad"] == 0.
    start, goal = np.asarray(root["start"]), np.asarray(root["goal"])
    cell = next(row for row in result["cells"] if row["cell"] == [6, 2])
    assert not cell["failed"] and cell["original_obstacles_pass"]
    np.testing.assert_array_equal(goal, (np.asarray(cell["lower"]) + np.asarray(cell["upper"]))/2)
    np.testing.assert_allclose(start, goal-[2.90, 0.], rtol=0., atol=1e-12)
    boxes, starts, goals, west_lo, west_hi = space.sources(auth, role, guard, audit)
    prior = space.space.prior
    distance, gap, lower = prior.rect_gap, prior.apron.straight.gap, prior.access.screen.prior.lower
    assert len(boxes) == 14212 and len(west_lo) == len(west_hi) == 26
    route = lower(distance([root["critical_x_m"][0], goal[1]], [root["critical_x_m"][1], goal[1]], boxes, audit))
    full = lower(distance(start, goal, boxes, audit))
    start_gap, goal_gap = lower(distance(start, start, starts, audit)), lower(distance(goal, goal, goals, audit))
    denied = ("dev_task6_00", "dev_task6_23")
    permitted = [job for job in roles.eval_registry(auth)
                 if not any(tag in str(job["id"]) or tag in str(job["source_reset_id"]) for tag in denied)]
    match = roles.match_role(root, {"integration_sha256": "pending"}, permitted, .65, audit)

    atlas = core.read(core.ROOT / auth["geometry"][role])["obstacles"]
    fixed = {name: shape for name, shape in atlas.items() if name not in root["obstacles"]}
    moved = {}
    for name, change in root["obstacles"].items():
        shape = atlas[name]
        assert shape["kind"] == change["kind"] and shape["quaternion"] == [1., 0., 0., 0.]
        moved[name] = dict(shape, position=[*change["xy"], shape["position"][2]])
    assert len(fixed) == 19 and len(moved) == 2
    ab = {**fixed, **moved}
    box, post = moved.values()
    centers = np.asarray([box["position"][:2], post["position"][:2]])
    extents = np.asarray([box["size"][:2], [post["size"][0]] * 2])
    shape_lo, shape_hi = centers-extents, centers+extents
    field_lo, field_hi = (np.asarray(root["field_xy_m"][key]) for key in ("lower", "upper"))
    body_lo, body_hi = -west_hi, -west_lo
    tail_lo = goal - [root["terminal_approach_m"], root["terminal_lateral_halfwidth_m"]]
    tail_hi = goal + [root["beyond_goal_m"], root["terminal_lateral_halfwidth_m"]]
    swept_lo = np.vstack((body_lo + start, body_lo + tail_lo))
    swept_hi = np.vstack((body_hi + goal, body_hi + tail_hi))
    measurements = dict(
        critical_m=route, whole_m=full, start_m=start_gap, goal_identity_m=goal_gap,
        body_corridor_m=gap(swept_lo[:26], swept_hi[:26], ab, audit),
        body_terminal_m=gap(swept_lo[26:], swept_hi[26:], ab, audit),
        field_m=lower(min((swept_lo-field_lo).min(), (field_hi-swept_hi).min())),
        reference_m=gap(start[None, :], (goal + [1., 0.])[None, :], ab, audit),
        target_m=gap(goal[None, :], goal[None, :], ab, audit),
        shape_fixed_m=gap(shape_lo, shape_hi, fixed, audit),
        shape_field_m=lower(min((shape_lo-field_lo).min(), (field_hi-shape_hi).min())),
        shape_mutual_m=lower(shape_lo[1, 0]-shape_hi[0, 0]),
    )
    seen = observation(root, ab, guard, audit)
    gates = dict(lineage=min(start_gap, goal_gap) >= .65, route=route >= .65,
                 role=not match["exact"] and not match["joint_near"],
                 body=min(measurements["body_corridor_m"], measurements["body_terminal_m"]) > 0.,
                 field=measurements["field_m"] >= .30, reference=measurements["reference_m"] >= .30,
                 target=measurements["target_m"] >= .50,
                 shapes=min(measurements[name] for name in ("shape_fixed_m","shape_field_m","shape_mutual_m")) > 0.,
                 visibility=seen["box_pass"] and seen["post_pass"])
    guard()
    return dict(state="STAGE_NORTHWEST_INNER_EASTBOUND_SAME_SIDE_STATIC_AUDITED",
                root=root["id"], static_qualified=all(gates.values()), gates=gates, margins=measurements,
                evaluation_metadata=match, evaluation_identities=len(permitted), observations=seen,
                native_initializations=0, native=0, native_physics_steps=0, model_calls=0,
                optimizer_steps=0, sampling_calls=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
