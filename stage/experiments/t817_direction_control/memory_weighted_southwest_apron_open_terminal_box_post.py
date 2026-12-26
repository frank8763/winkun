"""Certify the fixed southwest Stage root with a wider clear terminal corridor."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_north_apron_eastbound_right_then_left_posts as previous
from memory_weighted_parallel_stage_pause import pause_on_overlap
from memory_weighted_south_interior_right_arc import tilt_pad


prior, runner, core = previous.prior, previous.runner, previous.core
DOC = previous.DOC.with_name("southwest_apron_open_terminal_box_post")
RUN = previous.RUN.with_name(DOC.name)
BOX, POST = "real_rect_obs_4", "real_circle_obs_5"


def boundary_groups(auth, role, guard, audit):
    index, groups = previous.load_coverage(auth, role)
    archive = core.ROOT / auth["boundary_run"]
    summary = core.read(archive / f"{role}_result.json")
    closed = core.read(core.ROOT / auth["boundary_root"])
    lo, hi = (np.asarray(closed["field_xy_m"][side]) for side in ("lower", "upper"))
    for name, arm in zip(("main", "audit"), summary["arms"], strict=True):
        raw = archive / name / "physics.f64"
        assert arm["outcome"] == "boundary" and runner.front.sync.file_sha(raw) == arm["telemetry_sha256"]
        rows = np.fromfile(raw, dtype="<f8").reshape(-1, 20)
        assert np.isfinite(rows).all() and len(rows) == arm["physics"] and not rows[:, 16:].any()
        assert np.array_equal(rows[:, 0], np.arange(1, len(rows) + 1))
        np.testing.assert_allclose(rows[:, 1], rows[:, 0] * .002, rtol=0., atol=1e-8)
        xy = np.vstack((closed["start"], rows[:, 2:4]))
        assert np.all(xy[:-1] >= lo) and np.all(xy[:-1] <= hi)
        assert lo[0] <= xy[-1, 0] <= hi[0] and xy[-1, 1] > hi[1]
        boxes = []
        for i in range(0, len(rows), 100):
            guard()
            section = xy[i:i + 101]
            if audit:
                boxes.append(([min(col) for col in section.T], [max(col) for col in section.T]))
            else:
                boxes.append((section.min(axis=0), section.max(axis=0)))
        groups.append(np.asarray(boxes))
        index["route_index"].append(dict(path=str(raw.relative_to(core.ROOT)), sha256=arm["telemetry_sha256"],
                                         outcome="boundary", exclusion_only=True, coverage_boxes=len(boxes)))
    for name, key in (("start_identity_boxes", "start"), ("goal_identity_boxes", "goal")):
        index[name].append([closed[key], closed[key]])
    return index, groups


def packets(root, start, obstacles, guard, audit):
    engine = None
    if not audit:
        import mujoco as engine
    probes = root["early_probes_m"] + root["late_probes_m"]
    assert len(probes) == 6 and len(prior.ANGLES) == 48
    frames = dict(poses=np.column_stack((np.full(6, start[0]), start[1] - np.asarray(probes),
                                        np.full(6, root["start_yaw_rad"]))),
                  states=np.zeros((6, 120)), actions=np.zeros((6, 2)))
    result = []
    for i, progress in enumerate(probes):
        guard()
        rays = [prior.ray_row(frames, i, beam, obstacles, audit, engine) for beam in range(48)]
        hits = {key: min(((r["predicted_m"], r["ray"]) for r in rays if r["predicted_surface"] == key
                          and r["predicted_m"] <= 2.20 and 15. <= shape["side"] * r["relative_bearing_deg"] <= 80.),
                         default=None)
                for key, shape in root["obstacles"].items()}
        result.append(dict(progress_m=progress, origin_m=rays[0]["origin_m"], first=hits,
                           beams=[[r["ray"], r["relative_bearing_deg"], r["predicted_surface"], r["predicted_m"]]
                                  for r in rays]))
    return result


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    (RUN / role).mkdir()
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    root = core.read(DOC / "ROOT.json")
    assert root["split"] == "training_only" and root["start_yaw_rad"] == -math.pi / 2
    assert list(root["obstacles"]) == [BOX, POST]
    start, goal = (np.asarray(root[key]) for key in ("start", "goal"))
    assert start[0] == goal[0] and math.isclose(start[1] - goal[1], 3.7)
    index, groups = boundary_groups(auth, role, guard, audit)
    assert len(groups) == 70 and sum(r["exclusion_only"] for r in index["route_index"]) == 9

    atlas, topology, envelope, height = (core.read(core.ROOT / auth[key][role])
                                          for key in ("geometry", "topology", "envelope", "height_domain"))
    assert atlas["identity"] == topology["identity"] == envelope["identity"] == height["identity"]
    geoms = {g["id"]: g for g in topology["geometries"]}
    joints = {j["id"]: j for j in topology["joints"]}
    rows = envelope["rows"]
    ids = [row["id"] for row in rows]
    assert len(ids) == len(geoms) == 26
    pads = np.array([tilt_pad(geoms[i], joints, height["domain"]["tilt_deg_max"], audit) for i in ids])[:, None]
    local_lo, local_hi = (np.asarray([row[key] for row in rows]) for key in ("lower_m", "upper_m"))
    body_lo = np.column_stack((local_lo[:, 1], -local_hi[:, 0])) - pads
    body_hi = np.column_stack((local_hi[:, 1], -local_lo[:, 0])) + pads

    obstacles = dict(atlas["obstacles"])
    assert len(obstacles) == 21
    for name, change in root["obstacles"].items():
        shape = obstacles[name]
        assert shape["kind"] == change["kind"]
        obstacles[name] = dict(shape, position=[*change["xy"], shape["position"][2]])
    field_lo, field_hi = (np.asarray(root["field_xy_m"][key]) for key in ("lower", "upper"))
    terminal = goal + [0., root["terminal_approach_m"]]
    beyond = goal - [0., root["beyond_goal_m"]]
    lateral = np.asarray([root["terminal_lateral_halfwidth_m"], 0.])
    sweeps = dict(nominal=(body_lo + goal, body_hi + start),
                  terminal=(body_lo + beyond - lateral, body_hi + terminal + lateral))
    gaps = {key: prior.vehicle.geometry_gaps(*pair, obstacles, ids, guard, audit) for key, pair in sweeps.items()}
    minimum = {key: min((value, name, gid) for name, row in vals.items() for gid, value in row.items())
               for key, vals in gaps.items()}
    witnessed = {}
    for key, a, b in (("early", start - [0., .15], terminal),
                      ("late", terminal, goal + [0., .65]), ("full", start, goal)):
        margin, i, j, ties = prior.routes.witness(np.minimum(a, b), np.maximum(a, b), groups, audit)
        witnessed[key] = dict(margin_m=margin, source=index["route_index"][i], box_index=j, ties=ties)
    rect = prior.space.screen.attribution.reuse.space.prior.rect_gap
    gap = prior.vehicle.straight.gap
    margins = dict(start=prior.lower(rect(start, start, np.asarray(index["start_identity_boxes"]), audit)),
                   goal=prior.lower(rect(goal, goal, np.asarray(index["goal_identity_boxes"]), audit)),
                   field=prior.lower(min(min((a - field_lo).min(), (field_hi - z).min())
                                         for a, z in sweeps.values())),
                   reference=gap(beyond[None], start[None], obstacles, audit),
                   target=gap(goal[None], goal[None], obstacles, audit))
    clearance = {}
    for name in (BOX, POST):
        shape = obstacles[name]
        center = np.asarray(shape["position"][:2])
        extent = np.asarray(shape["size"][:2] if name == BOX else [shape["size"][0]] * 2)
        clearance[name] = dict(field_m=prior.lower(min((center - extent - field_lo).min(),
                                                        (field_hi - center - extent).min())),
                               retreat_m=prior.lower(center[1] - extent[1] - sweeps["terminal"][1][:, 1].max()),
                               separation_m=prior.lower(min(prior.cluster.solid_gap(shape, x, audit)
                                                            for k, x in obstacles.items() if k != name)))
    jobs = core.read(core.ROOT / auth["evaluation_ids"])["jobs"]
    match = prior.cluster.roles.match_role(root, {"integration_sha256": "pending_zero_step"}, jobs, .65, audit)
    closed = core.read(core.ROOT / auth["closed_ids"])["roots"]
    closed += [core.read(core.ROOT / path) for path in auth["supplement_closed_ids"]]
    duplicates = [r["id"] for r in closed if any(r.get(key) == root[key]
                  for key in ("id", "family", "parent_reset", "goal_lineage", "seed"))
                  or max(math.dist(start, r["start"]), math.dist(goal, r["goal"])) <= .65]
    observations = packets(root, start, obstacles, guard, audit)
    first = [packet["first"] for packet in observations]
    gates = dict(route=min(witnessed[k]["margin_m"] for k in ("early", "late")) >= .65,
                 endpoint_separation=min(margins["start"], margins["goal"]) >= .65,
                 training_identity=not duplicates, evaluation_identity=not match["exact"] and not match["joint_near"],
                 field=margins["field"] >= .30, body=min(v[0] for v in minimum.values()) > 0.,
                 reference=margins["reference"] >= .30, target=margins["target"] >= .50,
                 obstacle_separation=all(min(v["field_m"], v["separation_m"]) > 0. for v in clearance.values()),
                 both_early=all(first[0][name] is not None and sum(r[name] is not None for r in first[:4]) >= 3
                                for name in (BOX, POST)),
                 both_late_absent=all(v is None for r in first[-2:] for v in r.values()),
                 both_before_terminal=all(v["retreat_m"] > 0. for v in clearance.values()))
    guard()
    return dict(state="STAGE_SOUTHWEST_APRON_OPEN_TERMINAL_STATIC_AUDITED", root=root["id"],
                static_qualified=all(gates.values()), gates=gates, margins_m=margins,
                minimum_body_m=minimum, per_geometry_m=gaps, obstacles=clearance, route_witnesses=witnessed,
                packets=observations, route_count=len(groups), coverage_boxes=sum(map(len, groups)),
                out_of_bounds_exclusions=9, closed_matches=duplicates, evaluation_match=match,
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
