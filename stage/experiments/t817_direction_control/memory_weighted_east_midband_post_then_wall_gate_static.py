"""Qualify the northbound corridor with an early post and later opposed walls."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_south_middle_three_obstacle_static as previous
from memory_weighted_parallel_stage_pause import pause_on_overlap
from memory_weighted_south_interior_right_arc import tilt_pad
from memory_weighted_north_suffix_ray_transition import ray_row
from memory_weighted_remaining_regions_after_three_boxes import canonical_distance

runner, core, prior = previous.runner, previous.core, previous.prior
DOC = previous.DOC.with_name("east_midband_post_then_wall_gate_static")
RUN = previous.RUN.with_name(DOC.name)


def coverage(auth, role, guard, audit):
    source = core.ROOT / auth["region_run"]
    result = core.read(source / f"{role}_result.json")
    chunks = []
    for item in result["coverage"]["chunks"]:
        guard()
        path = source / role / item["file"]
        assert runner.front.sync.file_sha(path) == item["sha256"]
        chunks.append(np.fromfile(path, dtype="<f8").reshape(-1, 2, 2))
    boxes = np.concatenate(chunks)
    assert len(boxes) == 16580 and core.sha(boxes.astype("<f8").tobytes()) == result["coverage"]["sha256"]
    groups = np.split(boxes, result["coverage"]["group_offsets"][1:-1])
    assert result["source_routes"] == len(groups) == 76 and result["admitted_count"] == 40
    selected = result["admitted"][0]
    assert selected["start_center"] == [4.5, -4.7] and selected["goal_center"] == [4.5, -1.]
    return result, groups


def packets(root, start, obstacles, guard, audit):
    engine = None
    if not audit:
        import mujoco as engine
    probes = root["early_probes_m"] + root["late_probes_m"]
    poses = np.column_stack((np.full(len(probes), start[0]), start[1] + np.asarray(probes),
                             np.full(len(probes), root["start_yaw_rad"])))
    frames = dict(poses=poses, states=np.zeros((len(probes), 120)), actions=np.zeros((len(probes), 2)))
    result = []
    for i, progress in enumerate(probes):
        guard()
        rays = [ray_row(frames, i, beam, obstacles, audit, engine) for beam in range(48)]
        first = {name: min(((r["predicted_m"], r["ray"]) for r in rays
                            if r["predicted_surface"] == name and r["predicted_m"] <= 2.20
                            and 15. <= shape["side"] * r["relative_bearing_deg"] <= 80.),
                         default=None)
                for name, shape in root["obstacles"].items()}
        result.append(dict(progress_m=progress, origin_m=rays[0]["origin_m"], first=first,
                           beams=[[r["ray"], r["relative_bearing_deg"], r["predicted_surface"], r["predicted_m"]]
                                  for r in rays]))
    return result


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    (RUN / role).mkdir()
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    root = core.read(core.ROOT / auth["root_file"])
    assert root["split"] == "training_only" and root["start_yaw_rad"] == math.pi / 2
    start, goal = (np.asarray(root[k]) for k in ("start", "goal"))
    assert start[0] == goal[0] and math.isclose(goal[1] - start[1], 3.7)
    index, groups = coverage(auth, role, guard, audit)
    low, high = (np.asarray(root["field_xy_m"][k]) for k in ("lower", "upper"))
    atlas, topology, envelope, height = (core.read(core.ROOT / auth[k][role])
        for k in ("geometry", "topology", "envelope", "height_domain"))
    assert atlas["identity"] == topology["identity"] == envelope["identity"] == height["identity"]
    geoms = {g["id"]: g for g in topology["geometries"]}
    joints = {j["id"]: j for j in topology["joints"]}
    ids = [r["id"] for r in envelope["rows"]]
    pads = np.array([tilt_pad(geoms[i], joints, height["domain"]["tilt_deg_max"], audit)
                     for i in ids])[:, None]
    local_lo = np.array([r["lower_m"] for r in envelope["rows"]])
    local_hi = np.array([r["upper_m"] for r in envelope["rows"]])
    body_lo = np.column_stack((-local_hi[:, 1], local_lo[:, 0])) - pads
    body_hi = np.column_stack((-local_lo[:, 1], local_hi[:, 0])) + pads
    obstacles = dict(atlas["obstacles"])
    for name, spec in root["obstacles"].items():
        old = obstacles[name]
        assert old["kind"] == spec["kind"]
        obstacles[name] = dict(old, position=[*spec["xy"], old["position"][2]])
    terminal = goal - [0., root["terminal_approach_m"]]
    beyond = goal + [0., root["beyond_goal_m"]]
    lateral = np.asarray([root["terminal_lateral_halfwidth_m"], 0.])
    sweeps = dict(nominal=(body_lo + start, body_hi + goal),
                  terminal=(body_lo + terminal - lateral, body_hi + beyond + lateral))
    gaps = {k: prior.vehicle.geometry_gaps(*sweep, obstacles, ids, guard, audit)
            for k, sweep in sweeps.items()}
    minima = {k: min((v, name, gid) for name, row in vals.items() for gid, v in row.items())
              for k, vals in gaps.items()}
    boxes = np.concatenate(groups)
    witnesses = {}
    for key, a, b in (("early", start + [0., .15], terminal),
                      ("late", terminal, goal - [0., .65]), ("full", start, goal)):
        witness = canonical_distance(np.minimum(a, b), np.maximum(a, b), boxes, audit)
        box_id = witness["box_index"]
        route_id = int(np.searchsorted(index["coverage"]["group_offsets"], box_id, side="right")) - 1
        witnesses[key] = dict(witness, source=index["route_index"][route_id], coverage=boxes[box_id].tolist())
    rect = prior.space.screen.attribution.reuse.space.prior.rect_gap
    gap = prior.vehicle.straight.gap
    # Existing endpoint identities are kept in the archive index for exclusion checks.
    starts = np.asarray(index["start_identity_boxes"])
    goals = np.asarray(index["goal_identity_boxes"])
    margins = dict(start=prior.lower(rect(start, start, starts, audit)),
                   goal=prior.lower(rect(goal, goal, goals, audit)),
                   field=prior.lower(min(min((a-low).min(), (high-b).min()) for a,b in sweeps.values())),
                   reference=gap(start[None], beyond[None], obstacles, audit),
                   target=gap(goal[None], goal[None], obstacles, audit))
    separation = {}
    for name in root["obstacles"]:
        shape = obstacles[name]
        center = np.asarray(shape["position"][:2])
        extent = np.asarray(shape["size"][:2] if shape["kind"] == "box" else [shape["size"][0]] * 2)
        separation[name] = dict(field_m=prior.lower(min((center-extent-low).min(), (high-center-extent).min())),
                                other_m=prior.lower(min(prior.cluster.solid_gap(shape, v, audit)
                                                         for k,v in obstacles.items() if k != name)))
    jobs = core.read(core.ROOT / auth["evaluation_ids"])["jobs"]
    match = prior.cluster.roles.match_role(root, {"integration_sha256": "pending_zero_step"}, jobs, .65, audit)
    registry = core.read(core.ROOT / auth["closed_root_file"])
    closed = registry["roots"]
    duplicates = [r["id"] for r in closed if any(r.get(k) == root[k]
                                                 for k in ("id", "family", "parent_reset", "goal_lineage", "seed"))
                  or max(math.dist(start, r["start"]), math.dist(goal, r["goal"])) <= .65]
    observed = packets(root, start, obstacles, guard, audit)
    first = [p["first"] for p in observed]
    post, left, right = "real_circle_obs_10", "real_rect_obs_3", "real_rect_obs_7"
    gates = dict(route=min(witnesses[k]["margin_m"] for k in ("early", "late")) >= .65,
                 endpoint_separation=min(margins["start"], margins["goal"]) >= .65,
                 training_identity=not duplicates,
                 evaluation_identity=not match["exact"] and not match["joint_near"],
                 field=margins["field"] >= .30,
                 body=min(v[0] for v in minima.values()) > 0.,
                 reference=margins["reference"] >= .30,
                 target=margins["target"] >= .50,
                 obstacle_separation=all(min(v.values()) > 0. for v in separation.values()),
                 early_post=first[0][post] is not None and sum(p[post] is not None for p in first[:4]) >= 3,
                 walls_absent_early=all(p[name] is None for p in first[:4] for name in (left, right)),
                 opposed_walls_late=all(p[name] is not None for p in first[4:] for name in (left, right)))
    guard()
    return dict(state="STAGE_EAST_MIDBAND_POST_THEN_WALL_GATE_STATIC_AUDITED", root=root["id"],
                static_qualified=all(gates.values()), gates=gates, margins_m=margins,
                minimum_body_m=minima, per_geometry_m=gaps, obstacle_separation=separation,
                route_witnesses=witnesses, packets=observed, route_count=len(groups),
                selected_region=index["admitted"][0],
                coverage_boxes=sum(map(len, groups)), evaluation_match=match, closed_matches=duplicates,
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
