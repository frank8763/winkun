"""Qualify the selected independent northbound region with a new obstacle topology."""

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
from memory_weighted_independent_region_screen_recovery import DIRECTIONS, lower as region_lower

runner, core, prior = previous.runner, previous.core, previous.prior
DOC = previous.DOC.with_name("east_north_opposed_then_left_post_static")
RUN = previous.RUN.with_name(DOC.name)


def coverage(auth, role, guard, audit):
    index, groups = previous.coverage(auth, role, guard, audit)
    # The selected region is deliberately screened against all archived route boxes.
    assert len(groups) == 72
    return index, groups


def verify_regions(auth, groups, guard, audit):
    """Recompute the admitted corridors and canonicalize tied box witnesses."""
    source = core.ROOT / auth["latest_static_run"]
    main, cold = (core.read(source / f"{name}_result.json") for name in ("main", "audit"))
    for result in (main, cold):
        for row in result["admitted"]:
            row.pop("route_box_witnesses")
    assert main == cold and main["admitted_count"] == 76
    boxes = np.concatenate(groups)
    records = []
    for row in main["admitted"]:
        guard()
        goal = np.asarray(row["goal_center"])
        start = np.asarray(row["start_center"])
        direction = np.asarray(DIRECTIONS[row["direction"]])
        terminal = goal - 1.30 * direction
        witnesses = []
        for key, begin, end in (("early", start + .15 * direction, terminal),
                                ("late", terminal, goal - .65 * direction)):
            lo = np.minimum(begin, end) - .125
            hi = np.maximum(begin, end) + .125
            if audit:
                centers = (boxes[:, 0] + boxes[:, 1]) / 2
                extents = (boxes[:, 1] - boxes[:, 0]) / 2
                delta = np.maximum(np.abs(centers - (lo + hi) / 2) - extents - (hi - lo) / 2, 0.)
                values = np.sqrt(delta[:, 0] ** 2 + delta[:, 1] ** 2)
            else:
                delta = np.maximum(np.maximum(boxes[:, 0] - hi, lo - boxes[:, 1]), 0.)
                values = np.hypot(delta[:, 0], delta[:, 1])
            values = np.round(values, 9)
            minimum = float(values.min())
            candidates = np.flatnonzero(values == minimum)
            margin = region_lower(minimum)
            assert margin == row["margins_m"][key] and margin >= .65
            witnesses.append(dict(margin_m=margin, box_index=int(candidates[0]), ties=len(candidates)))
        records.append(dict(direction=row["direction"], cell=row["cell"], span_m=row["span_m"],
                            witnesses=witnesses))
    assert main["admitted"][0]["goal_center"] == [6.5, -5.0]
    return dict(screened_count=main["screened_count"], admitted_count=76,
                selected_region=main["admitted"][0], canonical_witnesses=records)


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
    assert start[0] == goal[0] and math.isclose(goal[1] - start[1], 2.9)
    index, groups = coverage(auth, role, guard, audit)
    regions = verify_regions(auth, groups, guard, audit)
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
    witnesses = {}
    for key, a, b in (("early", start + [0., .15], terminal),
                      ("late", terminal, goal - [0., .65]), ("full", start, goal)):
        margin, i, j, ties = prior.routes.witness(np.minimum(a, b), np.maximum(a, b), groups, audit)
        witnesses[key] = dict(margin_m=margin, source=index["route_index"][i], box_index=j,
                              coverage=groups[i][j].tolist(), ties=ties)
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
    registry = core.read(core.ROOT / auth["closed_ids"])
    closed = registry["roots"]
    closed += [core.read(core.ROOT / p) for p in auth["supplement_closed_ids"]]
    duplicates = [r["id"] for r in closed if any(r.get(k) == root[k]
                                                 for k in ("id", "family", "parent_reset", "goal_lineage", "seed"))
                  or max(math.dist(start, r["start"]), math.dist(goal, r["goal"])) <= .65]
    observed = packets(root, start, obstacles, guard, audit)
    first = [p["first"] for p in observed]
    left, right, later = "real_rect_obs_7", "real_circle_obs_10", "real_circle_obs_9"
    gates = dict(route=min(witnesses[k]["margin_m"] for k in ("early", "late")) >= .65,
                 endpoint_separation=min(margins["start"], margins["goal"]) >= .65,
                 training_identity=not duplicates,
                 evaluation_identity=not match["exact"] and not match["joint_near"],
                 field=margins["field"] >= .30,
                 body=min(v[0] for v in minima.values()) > 0.,
                 reference=margins["reference"] >= .30,
                 target=margins["target"] >= .50,
                 obstacle_separation=all(min(v.values()) > 0. for v in separation.values()),
                 early_left=first[0][left] is not None and sum(p[left] is not None for p in first[:4]) >= 3,
                 early_right=first[0][right] is not None and sum(p[right] is not None for p in first[:4]) >= 3,
                 later_left_absent=all(p[later] is None for p in first[:4]),
                 later_left=all(p[later] is not None for p in first[4:]))
    guard()
    return dict(state="STAGE_EAST_NORTH_OPPOSED_THEN_LEFT_POST_STATIC_AUDITED", root=root["id"],
                static_qualified=all(gates.values()), gates=gates, margins_m=margins,
                minimum_body_m=minima, per_geometry_m=gaps, obstacle_separation=separation,
                route_witnesses=witnesses, packets=observed, route_count=len(groups),
                region_verification=regions,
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
