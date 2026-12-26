"""Qualify one fixed, training-only three-obstacle Stage source without physics."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_southwest_apron_open_terminal_box_post as previous
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core, prior = previous.runner, previous.core, previous.prior
DOC = previous.DOC.with_name("south_middle_three_obstacle_static")
RUN = previous.RUN.with_name(DOC.name)


def coverage(auth, role, guard, audit):
    index, groups = previous.boundary_groups(auth, role, guard, audit)
    root = core.read(core.ROOT / auth["latest_root"])
    base = core.ROOT / auth["latest_run"]
    result = core.read(base / f"{role}_result.json")
    for folder, arm in zip(("main", "audit"), result["arms"], strict=True):
        raw = base / folder / "physics.f64"
        assert arm["outcome"] == "timeout" and runner.front.sync.file_sha(raw) == arm["telemetry_sha256"]
        rows = np.fromfile(raw, dtype="<f8").reshape(-1, 20)
        assert len(rows) == arm["physics"] == root["cap"] and np.isfinite(rows).all()
        assert np.array_equal(rows[:, 0], np.arange(1, len(rows)+1))
        np.testing.assert_allclose(rows[:, 1], rows[:, 0]*.002, rtol=0., atol=1e-8)
        assert not rows[:-1, 16:].any() and rows[-1, 16:].tolist() == [0., 0., 1., 0.]
        xy = np.vstack((root["start"], rows[:, 2:4]))
        boxes = []
        for i in range(0, len(rows), 100):
            guard()
            part = xy[i:i+101]
            boxes.append(([min(c) for c in part.T], [max(c) for c in part.T]) if audit
                         else (part.min(axis=0), part.max(axis=0)))
        groups.append(np.asarray(boxes))
        index["route_index"].append(dict(path=str(raw.relative_to(core.ROOT)),
            sha256=arm["telemetry_sha256"], outcome="timeout", exclusion_only=False, coverage_boxes=len(boxes)))
    for key, endpoint in (("start_identity_boxes", "start"), ("goal_identity_boxes", "goal")):
        index[key].append([root[endpoint], root[endpoint]])
    return index, groups


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    (RUN / role).mkdir()
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    root = core.read(DOC / "ROOT.json")
    assert root["split"] == "training_only" and root["start_yaw_rad"] == 0.
    start, goal = (np.asarray(root[k]) for k in ("start", "goal"))
    assert start[1] == goal[1] and math.isclose(goal[0]-start[0], 3.7)
    index, groups = coverage(auth, role, guard, audit)
    assert len(groups) == 72
    atlas, topology, envelope, height = (core.read(core.ROOT / auth[k][role])
        for k in ("geometry", "topology", "envelope", "height_domain"))
    assert atlas["identity"] == topology["identity"] == envelope["identity"] == height["identity"]
    geoms = {g["id"]: g for g in topology["geometries"]}
    joints = {j["id"]: j for j in topology["joints"]}
    ids = [r["id"] for r in envelope["rows"]]
    assert len(ids) == len(geoms) == 26
    pads = np.array([previous.tilt_pad(geoms[i], joints, height["domain"]["tilt_deg_max"], audit)
                     for i in ids])[:, None]
    body_lo = np.array([r["lower_m"] for r in envelope["rows"]]) - pads
    body_hi = np.array([r["upper_m"] for r in envelope["rows"]]) + pads
    obstacles = dict(atlas["obstacles"])
    assert len(obstacles) == 21
    for name, spec in root["obstacles"].items():
        old = obstacles[name]
        assert old["kind"] == spec["kind"]
        obstacles[name] = dict(old, position=[*spec["xy"], old["position"][2]])
    terminal = goal - [root["terminal_approach_m"], 0.]
    beyond = goal + [root["beyond_goal_m"], 0.]
    lateral = np.array([0., root["terminal_lateral_halfwidth_m"]])
    sweeps = dict(nominal=(body_lo+start, body_hi+goal),
                  terminal=(body_lo+terminal-lateral, body_hi+beyond+lateral))
    gaps = {k: prior.vehicle.geometry_gaps(*sweep, obstacles, ids, guard, audit)
            for k, sweep in sweeps.items()}
    minima = {k: min((v, name, gid) for name, row in vals.items() for gid, v in row.items())
              for k, vals in gaps.items()}
    witnesses = {}
    for key, a, b in (("early", start+[.15, 0.], terminal),
                      ("late", terminal, goal-[.65, 0.]), ("full", start, goal)):
        margin, i, j, ties = prior.routes.witness(a, b, groups, audit)
        witnesses[key] = dict(margin_m=margin, source=index["route_index"][i], box_index=j,
                              coverage=groups[i][j].tolist(), ties=ties)
    rect = prior.space.screen.attribution.reuse.space.prior.rect_gap
    gap = prior.vehicle.straight.gap
    low, high = (np.asarray(root["field_xy_m"][k]) for k in ("lower", "upper"))
    margins = dict(start=prior.lower(rect(start, start, np.asarray(index["start_identity_boxes"]), audit)),
        goal=prior.lower(rect(goal, goal, np.asarray(index["goal_identity_boxes"]), audit)),
        field=prior.lower(min(min((a-low).min(), (high-b).min()) for a,b in sweeps.values())),
        reference=gap(start[None], beyond[None], obstacles, audit),
        target=gap(goal[None], goal[None], obstacles, audit))
    separation = {}
    for name in root["obstacles"]:
        shape = obstacles[name]
        center = np.asarray(shape["position"][:2])
        extent = np.asarray(shape["size"][:2] if shape["kind"] == "box" else [shape["size"][0]]*2)
        separation[name] = dict(field_m=prior.lower(min((center-extent-low).min(), (high-center-extent).min())),
            other_m=prior.lower(min(prior.cluster.solid_gap(shape, v, audit)
                                   for k,v in obstacles.items() if k != name)))
    jobs = core.read(core.ROOT / auth["evaluation_ids"])["jobs"]
    match = prior.cluster.roles.match_role(root, {"integration_sha256": "pending_zero_step"}, jobs, .65, audit)
    closed = core.read(core.ROOT / auth["closed_ids"])["roots"]
    closed += [core.read(core.ROOT / p) for p in auth["supplement_closed_ids"]]
    duplicates = [r["id"] for r in closed if any(r.get(k) == root[k]
        for k in ("id", "family", "parent_reset", "goal_lineage", "seed"))
        or max(math.dist(start, r["start"]), math.dist(goal, r["goal"])) <= .65]
    packets = previous.previous.observe(root, start, obstacles, guard, audit)
    echoes = [p["first"] for p in packets]
    early = ("real_rect_obs_8", "real_circle_obs_4")
    late = "real_circle_obs_5"
    gates = dict(route=min(witnesses[k]["margin_m"] for k in ("early", "late")) >= .65,
        endpoint_separation=min(margins["start"], margins["goal"]) >= .65,
        training_identity=not duplicates, evaluation_identity=not match["exact"] and not match["joint_near"],
        field=margins["field"] >= .30, body=min(v[0] for v in minima.values()) > 0.,
        reference=margins["reference"] >= .30, target=margins["target"] >= .50,
        obstacle_separation=all(min(v.values()) > 0. for v in separation.values()),
        early_box_and_post=all(echoes[0][k] is not None and sum(p[k] is not None for p in echoes[:4]) >= 3 for k in early),
        late_second_post=echoes[0][late] is None and all(p[late] is not None for p in echoes[4:]))
    guard()
    return dict(state="STAGE_SOUTH_MIDDLE_THREE_OBSTACLE_STATIC_AUDITED", root=root["id"],
        static_qualified=all(gates.values()), gates=gates, margins_m=margins, minimum_body_m=minima,
        per_geometry_m=gaps, obstacle_separation=separation, route_witnesses=witnesses,
        packets=packets, route_count=len(groups), coverage_boxes=sum(map(len,groups)),
        out_of_bounds_exclusions=9, evaluation_match=match, closed_matches=duplicates,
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
            assert role in auth["role_cpus"]
            core.write(RUN / f"{role}_result.json", solve(auth, role))
