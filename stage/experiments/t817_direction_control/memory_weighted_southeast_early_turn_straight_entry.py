"""Qualify a fixed Stage training approach with an early arc and a straight goal entry."""

from copy import deepcopy
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_extension_alternating_cylinders as east
import memory_weighted_north_band_crosswall as north
import memory_weighted_north_band_route_screen as screen
import memory_weighted_northeast_reentry_two_post as witness
import memory_weighted_south_extension_rect8_eastbound as south

prior, runner, core = north.prior, north.runner, north.core
DOC = runner.DOC.with_name("southeast_early_turn_straight_entry")
RUN = runner.RUN.with_name(DOC.name)


def separation(auth, critical, entire, pads, guard, audit):
    samples = np.concatenate((critical, entire))
    output = []

    def add(path, lows):
        split = len(critical)
        output.append(dict(source=path,
                           critical_m=round(float(min(lows[:split])) - pads[0], 8),
                           whole_m=round(float(min(lows[split:])) - pads[1], 8)))

    for item in auth["prior_paths"]:
        guard()
        add(item["path"], prior.distances(samples, prior.route(item, audit), guard, audit))
    for item in auth["extended_records"]:
        guard()
        data = east.visibility.record(item, item["identity"]["scene_sha256"], guard)
        path = np.vstack((data["poses"][0, :2], data["next_poses"][:, :2]))
        add(item["path"], prior.distances(samples, path, guard, audit))
    assert len(output) == 42
    for item in auth["telemetry"]:
        guard()
        boxes = np.asarray(screen.telemetry_boxes(item, guard, audit)).transpose(1, 0, 2)
        add(item["path"], [screen.box_distance(p, boxes, audit) for p in samples])
    assert len(output) == 50
    return output


def solve(auth, role):
    progress = core.read(RUN/"PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN/role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(progress["roles_deadline_epoch"]-4, audit=True)
    audit = role == "audit"
    root = core.read(DOC/"ROOT.json")
    atlas, topology, shape = (core.read(core.ROOT/auth[k][role]) for k in ("geometry", "topology", "turn_shape"))
    turn = shape["shape"]
    assert atlas["identity"] == topology["identity"] and turn["scene_sha256"] == atlas["identity"]["scene_sha256"]
    assert root["split"] == "training_only" and root["start_yaw_rad"] == math.pi
    start, goal = (np.asarray(root[k]) for k in ("start", "goal"))
    yaw, angle = root["start_yaw_rad"], root["early_turn_rad"]
    radius, offset = root["arc_radius_m"], turn["rear_to_target_reference_m"]
    assert radius >= turn["commanded_rear_turn_radius_m"] and 0. < angle < math.pi/2
    assert radius*math.cos(angle) > offset*math.sin(angle) and root["straight_m"] > 1.30
    ref_radius = math.hypot(radius, offset)
    arc_angles = np.linspace(0., angle, 65)
    arc = witness.arc(start, yaw, arc_angles, radius, offset, audit)
    tangent = np.array([math.cos(yaw-angle), math.sin(yaw-angle)])
    lead_length = root["straight_m"]
    straight_length = lead_length + root["beyond_goal_m"]
    straight = arc[-1] + np.linspace(0., straight_length, 65)[:, None]*tangent
    np.testing.assert_allclose(arc[-1]+lead_length*tangent, goal, rtol=0., atol=1e-10)
    early_angles = np.linspace(.15*angle, angle, 65)
    critical = np.vstack((witness.arc(start, yaw, early_angles, radius, offset, audit),
                          arc[-1] + np.linspace(0., .80, 33)[:, None]*tangent))
    whole = np.vstack((arc, arc[-1] + np.linspace(0., lead_length, 65)[:, None]*tangent))
    route = separation(auth, critical, whole, (max(.85*ref_radius*angle/128, .80/64),
                        max(ref_radius*angle/128, lead_length/128)), guard, audit)
    start_gap, goal_gap = north.lineage(auth, root, guard, audit)
    roles = prior.match_role(root, {"integration_sha256": "pending"}, prior.eval_registry(auth), .65, audit)

    shapes = deepcopy(atlas["obstacles"])
    obstacle = shapes[root["obstacle"]]
    assert len(shapes) == 21 and obstacle["kind"] == "box" and obstacle["quaternion"] == [1., 0., 0., 0.]
    old = obstacle["position"][:]
    obstacle["position"][:2] = root["obstacle_xy"]
    field = south.field_boxes(**root["field_xy_m"])
    curved_bounds = witness.bound_summary(auth, role, arc, yaw-arc_angles, ref_radius, shapes, field, guard)
    straight_bounds = south.occupancy(auth, role, straight, np.full(len(straight), yaw-angle), 0.,
                                       shapes, field, guard)
    arc_pad = ref_radius*angle/128
    straight_pad = straight_length/128
    solids = [{k: v} for k, v in {**shapes, **field}.items()]
    gap = prior.occupied.scalar_clearance if audit else prior.occupied.clearance
    arc_gap = min(gap(p, o) for p in arc for o in solids) - arc_pad
    straight_gap = min(gap(p, o) for p in straight for o in solids) - straight_pad
    target_gap = min(gap(goal, o) for o in solids)
    limits = {kind: min(min(v[kind] for v in curved_bounds.values()),
                        min(v[kind] for v in straight_bounds.values())-straight_pad)
              for kind in ("full_m", "conditional_m")}
    boundary = min(min(curved_bounds[k]["full_m"], curved_bounds[k]["conditional_m"],
                       straight_bounds[k]["full_m"]-straight_pad, straight_bounds[k]["conditional_m"]-straight_pad)
                   for k in field)
    early = np.asarray(root["early_probe_fractions"])*angle
    named = dict(root, posts=[dict(name=root["obstacle"])])
    echoes = witness.returns(named, witness.arc(start, yaw, early, radius, offset, audit),
                             yaw-early, shapes, guard, audit)[root["obstacle"]]
    full, conditioned = limits["full_m"] > 0., limits["conditional_m"] > 0.
    gates = dict(lineage=min(start_gap, goal_gap) >= .65, route=min(x["critical_m"] for x in route) >= .65,
                 role=not roles["exact"] and not roles["joint_near"], clearance=full or conditioned,
                 boundary=boundary >= root["minimum_body_boundary_reserve_m"],
                 reference=min(arc_gap, straight_gap) >= .30, target=target_gap >= .50,
                 visibility=bool(echoes[0]) and sum(x is not None for x in echoes) >= 3)
    guard()
    return dict(state="STAGE_SOUTHEAST_EARLY_TURN_STRAIGHT_ENTRY_STATIC_AUDITED", root=root["id"],
                gates=gates, static_qualified=all(gates.values()), admit="full" if full else "conditioned" if conditioned else "none",
                clearances={k:round(v,8) for k,v in limits.items()}, boundary_min_m=round(boundary, 8),
                arc_reference_m=round(arc_gap, 8), straight_reference_m=round(straight_gap, 8),
                goal_reference_m=round(target_gap, 8), rear_radius_m=radius, straight_pad_m=straight_pad,
                turn_finish_goal_distance_m=lead_length, route=route, start_gap_m=round(start_gap, 8),
                goal_gap_m=round(goal_gap, 8), roles=roles, early_left_returns=echoes,
                new_obstacle_xyz=obstacle["position"], old_obstacle_xyz=old,
                arc_bounds=curved_bounds, straight_sample_bounds=straight_bounds,
                native_initializations=0, native=0, native_physics_steps=0, model_calls=0,
                sampling_calls=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN/f"{role}_result.json",solve(auth,role))
