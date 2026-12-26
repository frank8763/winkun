"""Check one fixed north-apron Stage layout without initializing the simulator."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_outer_northbound_opposed_box_then_post as prior
from memory_weighted_parallel_stage_pause import pause_on_overlap


runner, core = prior.runner, prior.core
DOC = prior.DOC.with_name("north_apron_eastbound_right_then_left_posts")
RUN = prior.RUN.with_name(DOC.name)
RIGHT, LEFT = "real_circle_obs_4", "real_circle_obs_5"


def load_coverage(auth, role):
    src = core.ROOT / auth["coverage_run"]
    index = core.read(src / f"{role}_result.json")
    assert index["routes"] == 68 and index["exclusion_only"] == 7
    coverage = index["coverage"]
    chunks = [np.fromfile(src / role / part["file"], dtype="<f8").reshape(-1, 2, 2)
              for part in coverage["chunks"]]
    boxes = np.concatenate(chunks)
    assert boxes.shape == (14870, 2, 2) and core.sha(boxes.tobytes()) == coverage["sha256"]
    assert np.isfinite(boxes).all() and np.all(boxes[:, 0] <= boxes[:, 1])
    groups = np.split(boxes, coverage["group_offsets"][1:-1])
    labels = index["route_index"]
    assert len(groups) == len(labels) and all(len(box) == item["coverage_boxes"]
                                              for box, item in zip(groups, labels, strict=True))
    return index, groups


def observe(root, start, obstacles, guard, audit):
    engine = None
    if not audit:
        import mujoco as engine
    probes = root["early_probes_m"] + root["late_probes_m"]
    assert len(prior.ANGLES) == 48 and len(probes) == 6
    frames = dict(poses=np.column_stack((start[0] + np.array(probes), np.full(6, start[1]), np.zeros(6))),
                  states=np.zeros((6, 120)), actions=np.zeros((6, 2)))
    packets = []
    for i, progress in enumerate(probes):
        guard()
        beams = [prior.ray_row(frames, i, ray, obstacles, audit, engine) for ray in range(48)]
        first = {}
        for name, change in root["obstacles"].items():
            first[name] = min(((r["predicted_m"], r["ray"]) for r in beams
                               if r["predicted_surface"] == name and r["predicted_m"] <= 2.20
                               and 15. <= change["side"] * r["relative_bearing_deg"] <= 80.), default=None)
        packets.append(dict(progress_m=progress, origin_m=beams[0]["origin_m"], first=first,
                            beams=[[r["ray"], r["relative_bearing_deg"], r["predicted_surface"],
                                    r["predicted_m"]] for r in beams]))
    return packets


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    (RUN / role).mkdir()
    guard = runner.front.make_guard(status["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    root = core.read(DOC / "ROOT.json")
    assert root["split"] == "training_only" and root["start_yaw_rad"] == 0.
    assert tuple(root["obstacles"]) == (RIGHT, LEFT)
    start, goal = (np.asarray(root[key]) for key in ("start", "goal"))
    assert goal[0] > start[0] and start[1] == goal[1]
    index, groups = load_coverage(auth, role)
    atlas = core.read(core.ROOT / auth["geometry"][role])["obstacles"]
    envelope = core.read(core.ROOT / auth["envelope"][role])["rows"]
    assert len(atlas) == 21 and len(envelope) == 26
    body_lo, body_hi = (np.array([row[key] for row in envelope]) for key in ("lower_m", "upper_m"))
    ids = [row["id"] for row in envelope]
    obstacles = dict(atlas)
    for name, change in root["obstacles"].items():
        original = atlas[name]
        assert original["kind"] == change["kind"] == "cylinder"
        obstacles[name] = dict(original, position=[*change["xy"], original["position"][2]])
    field_lo, field_hi = (np.asarray(root["field_xy_m"][key]) for key in ("lower", "upper"))
    terminal = goal - [root["terminal_approach_m"], 0.]
    beyond = goal + [root["beyond_goal_m"], 0.]
    lateral = np.array([0., root["terminal_lateral_halfwidth_m"]])
    sweeps = dict(nominal=(body_lo + start, body_hi + goal),
                  terminal=(body_lo + terminal - lateral, body_hi + beyond + lateral))
    gaps = {key: prior.vehicle.geometry_gaps(*sweep, obstacles, ids, guard, audit)
            for key, sweep in sweeps.items()}
    minimum = {key: min((value, name, gid) for name, row in values.items() for gid, value in row.items())
               for key, values in gaps.items()}
    witnesses = {}
    for key, a, b in (("early", start + [.15, 0.], terminal),
                      ("late", terminal, goal - [.65, 0.]), ("full", start, goal)):
        margin, i, j, ties = prior.routes.witness(a, b, groups, audit)
        witnesses[key] = dict(margin_m=margin, source=index["route_index"][i], coverage=groups[i][j].tolist(),
                              selected_box=j, ties=ties)
    rect = prior.space.screen.attribution.reuse.space.prior.rect_gap
    gap = prior.vehicle.straight.gap
    lows = np.asarray(index["start_identity_boxes"])
    highs = np.asarray(index["goal_identity_boxes"])
    margins = dict(start=prior.lower(rect(start, start, lows, audit)), goal=prior.lower(rect(goal, goal, highs, audit)),
                   field=prior.lower(min(min((a - field_lo).min(), (field_hi - b).min())
                                         for a, b in sweeps.values())),
                   reference=gap(start[None], beyond[None], obstacles, audit),
                   target=gap(goal[None], goal[None], obstacles, audit))
    clearances = {}
    for name in (RIGHT, LEFT):
        shape = obstacles[name]
        center = np.array(shape["position"][:2])
        radius = shape["size"][0]
        clearances[name] = dict(field_m=prior.lower(min((center - radius - field_lo).min(),
                                                       (field_hi - center - radius).min())),
                                other_m={key: prior.lower(round(prior.cluster.solid_gap(shape, v, audit), 10))
                                         for key, v in obstacles.items() if key != name})
    jobs = core.read(core.ROOT / auth["evaluation_ids"])["jobs"]
    match = prior.cluster.roles.match_role(root, {"integration_sha256": "pending_zero_step"}, jobs, .65, audit)
    closed = core.read(core.ROOT / auth["closed_ids"])["roots"]
    closed += [core.read(core.ROOT / path) for path in auth["supplement_closed_ids"]]
    matches = [row["id"] for row in closed
               if any(row.get(k) == root[k] for k in ("id", "family", "parent_reset", "goal_lineage", "seed"))
               or max(math.dist(start, row["start"]), math.dist(goal, row["goal"])) <= .65]
    packets = observe(root, start, obstacles, guard, audit)
    echoes = [packet["first"] for packet in packets]
    gates = dict(route=min(witnesses[key]["margin_m"] for key in ("early", "late")) >= .65,
                 endpoint_separation=min(margins["start"], margins["goal"]) >= .65,
                 training_identity=not matches, evaluation_identity=not match["exact"] and not match["joint_near"],
                 field=margins["field"] >= .30, body=min(row[0] for row in minimum.values()) > 0.,
                 reference=margins["reference"] >= .30, target=margins["target"] >= .50,
                 obstacle_separation=all(min(v["field_m"], *v["other_m"].values()) > 0. for v in clearances.values()),
                 early_right=echoes[0][RIGHT] is not None and sum(row[RIGHT] is not None for row in echoes[:4]) >= 3,
                 late_left=echoes[0][LEFT] is None and all(row[LEFT] is not None for row in echoes[4:]))
    guard()
    return dict(state="STAGE_NORTH_APRON_RIGHT_THEN_LEFT_STATIC_AUDITED", root=root["id"],
                static_qualified=all(gates.values()), gates=gates, margins_m=margins, minimum_body_m=minimum,
                per_geometry_m=gaps, obstacles=clearances, packets=packets, route_witnesses=witnesses,
                route_count=68, coverage_boxes=14870, out_of_bounds_exclusions=7,
                evaluation_count=len(jobs), evaluation_match=match, closed_matches=matches,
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
