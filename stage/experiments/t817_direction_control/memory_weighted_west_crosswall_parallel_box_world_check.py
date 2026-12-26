"""Qualify the signed west-crosswall reset in its original world frame."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_midband_shifted_cluster as cluster
import memory_weighted_north_apron_opposed_post_wall as vehicle
import memory_weighted_northwest_inner_eastbound_route_attribution as routes
import memory_weighted_parallel_short_box_entry_space as entrance
import memory_weighted_west_outer_eastbound_end_preparation as registered
from memory_weighted_parallel_stage_pause import pause_on_overlap
from memory_weighted_southwest_eastbound_terminal_space import lower

runner, core = registered.runner, registered.core
DOC = runner.DOC.with_name("west_crosswall_parallel_box_world_check")
RUN = runner.RUN.with_name(DOC.name)


def world_layout(root, auth, role, audit):
    atlas = core.read(core.ROOT / auth["geometry"][role])["obstacles"]
    parent = core.read(core.ROOT / auth["local_witness"][role])
    witness = parent["witness"]
    assert parent["local_witness_pass"] and (witness["h_m"], witness["face_m"]) == (1.561, 1.286)
    wall, pillar = atlas["real_rect_obs_2"], atlas["real_circle_obs_8"]
    mid_y = (wall["position"][1] - wall["size"][1] + pillar["position"][1] + pillar["size"][0]) / 2
    goal = np.array([wall["position"][0], mid_y])
    start = goal - [entrance.SPAN, 0.]
    np.testing.assert_allclose([start, goal], [root["start"], root["goal"]], atol=1e-12, rtol=0.)
    obstacles = dict(atlas)
    assert len(atlas) == 21 and tuple(root["obstacles"]) == entrance.BOXES
    for name, side in zip(entrance.BOXES, (1, -1), strict=True):
        shape = atlas[name]
        assert shape["kind"] == "box" and shape["quaternion"] == [1., 0., 0., 0.]
        local_shape = witness["shapes"][name]
        independent = [1.286 - shape["size"][0], side * (1.561 + shape["size"][1])]
        np.testing.assert_array_equal(independent, local_shape["position"][:2])
        offset = independent if audit else local_shape["position"][:2]
        xy = (start + offset).tolist()
        assert root["obstacles"][name] == dict(kind="box", side=side, xy=xy)
        obstacles[name] = dict(shape, position=[*xy, shape["position"][2]])
    return start, goal, obstacles


def ray_packets(start, root, obstacles, guard, audit):
    engine = None
    if not audit:
        import mujoco as engine
    probes = root["early_probes_m"] + root["release_probes_m"]
    assert tuple(probes) == entrance.PROBES and len(entrance.ANGLES) == 48
    frames = dict(poses=np.column_stack((start[0]+np.asarray(probes), np.full(6, start[1]), np.zeros(6))),
                  states=np.zeros((6, 120)), actions=np.zeros((6, 2)))
    packets = []
    for i, advance in enumerate(probes):
        guard()
        rays = [entrance.ray_row(frames, i, j, obstacles, audit, engine) for j in range(48)]
        first = {}
        for name in entrance.BOXES:
            sign = root["obstacles"][name]["side"]
            first[name] = min(((r["predicted_m"], r["ray"]) for r in rays if r["predicted_surface"] == name
                              and 15. <= sign*r["relative_bearing_deg"] <= 80. and r["predicted_m"] <= 2.20),
                              default=None)
        packets.append(dict(progress_m=advance, origin_m=rays[0]["origin_m"], first=first,
                            beams=[[r["ray"], r["relative_bearing_deg"], r["predicted_surface"],
                                    r["predicted_m"]] for r in rays]))
    return packets


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN / role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(status["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    root = core.read(DOC / "ROOT.json")
    assert root["split"] == "training_only" and root["start_yaw_rad"] == 0.
    start, goal, obstacles = world_layout(root, auth, role, audit)
    labels, groups, starts, goals, north_lo, north_hi = registered.sources(auth, role, guard, audit)
    assert len(labels) == 64 and sum(row["exclusion_only"] for row in labels) == 7
    lo = np.column_stack((north_lo[:, 1], -north_hi[:, 0]))
    hi = np.column_stack((north_hi[:, 1], -north_lo[:, 0]))
    west_lo, west_hi = entrance.bounds.body_bounds(auth, role, audit)
    np.testing.assert_array_equal(lo, -west_hi)
    np.testing.assert_array_equal(hi, -west_lo)
    ids = [r["id"] for r in core.read(core.ROOT / auth["envelope"][role])["rows"]]
    assert len(ids) == 26 and len(set(ids)) == 26
    terminal = goal - [root["terminal_approach_m"], 0.]
    beyond = goal + [root["beyond_goal_m"], 0.]
    lateral = np.array([0., root["terminal_lateral_halfwidth_m"]])
    witnesses = {}
    for key, a, b in (("early", start+[.15, 0.], terminal), ("late", terminal, goal-[.65, 0.]),
                      ("full_report_only", start, goal)):
        margin, i, box, ties = routes.witness(a, b, groups, audit)
        witnesses[key] = dict(a=a.tolist(), b=b.tolist(), margin_m=margin, source=labels[i],
                              box_index=box, coverage=groups[i][box].tolist(), tied_routes=ties)
    jobs = core.read(core.ROOT / auth["evaluation_ids"])["jobs"]
    match = cluster.roles.match_role(root, {"integration_sha256": "pending_zero_step"}, jobs, .65, audit)
    closed = core.read(core.ROOT / auth["closed_ids"])["roots"] + [core.read(core.ROOT / auth["endpoint_exclusion"])]
    closed_matches = [r["id"] for r in closed if any(root[k] == r.get(k) for k in
                      ("id", "family", "parent_reset", "goal_lineage", "seed")) or
                      (math.dist(start, r["start"]) <= .65 and math.dist(goal, r["goal"]) <= .65)]
    field_lo, field_hi = np.asarray(auth["field_box"])
    assert [field_lo.tolist(), field_hi.tolist()] == [root["field_xy_m"][k] for k in ("lower", "upper")]
    segments = dict(nominal=(lo+start, hi+goal), terminal=(lo+terminal-lateral, hi+beyond+lateral))
    clearances = {zone: vehicle.geometry_gaps(a, b, obstacles, ids, guard, audit)
                  for zone, (a, b) in segments.items()}
    minimum = {zone: min((v, name, gid) for name, geoms in rows.items() for gid, v in geoms.items())
               for zone, rows in clearances.items()}
    gap = vehicle.straight.gap
    rect = entrance.bounds.rect_gap
    margins = dict(start=lower(rect(start, start, starts, audit)), goal_identity=lower(rect(goal, goal, goals, audit)),
                   field=lower(min(min((a-field_lo).min(), (field_hi-b).min()) for a, b in segments.values())),
                   reference=gap(start[None], beyond[None], obstacles, audit),
                   target=gap(goal[None], goal[None], obstacles, audit))
    box_gaps = {}
    for name in entrance.BOXES:
        shape = obstacles[name]
        center, half = np.array(shape["position"][:2]), np.array(shape["size"][:2])
        box_gaps[name] = dict(field=lower(min((center-half-field_lo).min(), (field_hi-center-half).min())),
                              longitudinal=lower(float((lo+terminal)[:, 0].min())-center[0]-half[0]),
                              other={k: lower(round(cluster.solid_gap(shape, s, audit), 10))
                                     for k, s in obstacles.items() if k != name})
    packets = ray_packets(start, root, obstacles, guard, audit)
    gates = dict(early_route=witnesses["early"]["margin_m"] >= .65, late_route=witnesses["late"]["margin_m"] >= .65,
                 start=margins["start"] >= .65, goal=margins["goal_identity"] >= .65,
                 training_identity=not closed_matches, evaluation_identity=not match["exact"] and not match["joint_near"],
                 field=margins["field"] >= .30, reference=margins["reference"] >= .30, target=margins["target"] >= .50,
                 body=all(row[0] > 0. for row in minimum.values()),
                 obstacles=all(min(row["field"], *row["other"].values()) > 0. for row in box_gaps.values()),
                 longitudinal=all(row["longitudinal"] > 0. for row in box_gaps.values()),
                 early_echo=all(packets[0]["first"][n] is not None and
                                sum(p["first"][n] is not None for p in packets[:4]) >= 3 for n in entrance.BOXES),
                 late_loss=all(p["first"][n] is None for p in packets[4:] for n in entrance.BOXES))
    guard()
    return dict(state="STAGE_WEST_CROSSWALL_WORLD_FRAME_AUDITED", root=root, gates=gates,
                static_qualified=all(gates.values()), margins_m=margins, minimum_clearance_m=minimum,
                per_geometry_m=clearances, moved_obstacle_gaps_m=box_gaps, packets=packets,
                route_witnesses=witnesses, route_count=len(labels), route_boxes=sum(map(len, groups)),
                out_of_bounds_exclusions=7, closed_count=len(closed), closed_matches=closed_matches,
                evaluation_count=len(jobs), evaluation_match=match, native_initializations=0, native=0,
                native_physics_steps=0, model_calls=0, optimizer_steps=0, sampling_calls=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN / f"{role}_result.json", solve(auth, role))
