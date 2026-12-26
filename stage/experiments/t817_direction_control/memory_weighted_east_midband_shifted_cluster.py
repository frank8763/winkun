"""Qualify the one preselected east-midband Stage layout offline."""

from itertools import combinations
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_midband_cluster_translation as translation
import memory_weighted_remaining_endpoint_role_audit as roles
from memory_weighted_parallel_stage_pause import pause_on_overlap
from memory_weighted_north_suffix_ray_transition import ANGLES, ray_row
from memory_weighted_southwest_eastbound_terminal_space import lower, scalar_gap, vector_gaps


runner, core = translation.runner, translation.core
north = translation.parent.north
DOC = translation.DOC.with_name("east_midband_shifted_cluster")
RUN = translation.RUN.with_name(DOC.name)


def solid_gap(first, second, audit):
    if second["kind"] == "box":
        first, second = second, first
    if first["kind"] == "box":
        center = np.asarray(first["position"][:2])
        halfwidth = np.asarray(first["size"][:2])
        lo, hi = center-halfwidth, center+halfwidth
        distance = scalar_gap(lo, hi, "pair", second) if audit else vector_gaps(lo[None], hi[None], second)[0]
    elif audit:
        distance = math.dist(first["position"][:2], second["position"][:2])-first["size"][0]-second["size"][0]
    else:
        delta = np.asarray(first["position"][:2])-second["position"][:2]
        distance = np.linalg.norm(delta)-first["size"][0]-second["size"][0]
    return float(distance)


def observations(start, probes, obstacles, guard, audit):
    engine = None
    if not audit:
        import mujoco as engine
    frames = dict(poses=np.column_stack((start[0]+np.asarray(probes), np.full(len(probes), start[1]),
                                        np.zeros(len(probes)))),
                  states=np.zeros((len(probes), 120)), actions=np.zeros((len(probes), 2)))
    results = []
    for i, advance in enumerate(probes):
        guard()
        rows = [ray_row(frames, i, j, obstacles, audit, engine) for j in range(len(ANGLES))]
        side = {}
        for name in translation.CLUSTER:
            hits = [row for row in rows if row["predicted_surface"] == name
                    and 15. <= row["relative_bearing_deg"] <= 80. and row["predicted_m"] <= 2.20]
            first = min(hits, key=lambda row: (row["predicted_m"], row["ray"]), default=None)
            side[name] = None if first is None else [first["ray"], first["predicted_m"]]
        results.append(dict(progress_m=advance, origin_m=rows[0]["origin_m"], side=side,
                            beams=[[row["ray"], row["relative_bearing_deg"], row["predicted_surface"],
                                    row["predicted_m"]] for row in rows]))
    return results


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN / role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(progress["roles_deadline_epoch"]-4, audit=True)
    audit = role == "audit"
    root = core.read(DOC / "ROOT.json")
    prep = core.read(core.ROOT / auth["translation_result"][role])
    reference = prep["fixed_reference"]
    assert root["split"] == "training_only" and root["start_yaw_rad"] == reference["heading_rad"] == 0.
    assert (root["start"], root["goal"]) == (reference["start_m"], reference["goal_m"])
    probes = root["early_probes_m"]+root["late_probes_m"]
    assert probes == reference["probes_m"]
    band, = prep["joint_outer_m"]
    assert root["translation_north_m"] == round(math.fsum(band)/2, 3)
    start, goal = np.asarray(root["start"]), np.asarray(root["goal"])
    labels, groups, starts, goals, north_lo, north_hi = north.sources(auth, role, guard, audit)
    assert len(labels) == 64 and sum(row["exclusion_only"] for row in labels) == 7
    body_lo = np.column_stack((north_lo[:, 1], -north_hi[:, 0]))
    body_hi = np.column_stack((north_hi[:, 1], -north_lo[:, 0]))
    assert len(body_lo) == len(body_hi) == 26
    prior = north.attribution.reuse.space.prior
    gap, rect = prior.apron.straight.gap, prior.rect_gap
    terminal_start = goal-[root["terminal_approach_m"], 0.]
    overrun = goal+[root["beyond_goal_m"], 0.]
    lateral = np.asarray([0., root["terminal_lateral_halfwidth_m"]])
    sweeps = dict(nominal=(body_lo+start, body_hi+goal),
                  terminal=(body_lo+terminal_start-lateral, body_hi+overrun+lateral))
    route_lo, route_hi = ([x, goal[1]] for x in root["critical_x_m"])
    witnesses = {}
    for key, a, b in (("early", route_lo, terminal_start), ("late", terminal_start, route_hi), ("full", start, goal)):
        value, i, cover, ties = north.attribution.witness(a, b, groups, audit)
        witnesses[key] = dict(margin_m=value, route=labels[i], coverage_box=cover, ties=ties)
    archive = core.read(DOC / "EVALUATION_IDENTITIES.json")
    match = roles.match_role(root, {"integration_sha256": "pending_native_identity"}, archive["jobs"], .65, audit)
    closed = core.read(DOC / "CLOSED_TRAINING_IDENTITIES.json")["roots"]
    closed_match = [row["id"] for row in closed if (
        any(row.get(key) == root[key] for key in ("id", "family", "parent_reset", "goal_lineage", "seed"))
        or (math.dist(start, row["start"]) <= .65 and math.dist(goal, row["goal"]) <= .65))]

    atlas = core.read(core.ROOT / auth["geometry"][role])["obstacles"]
    assert len(atlas) == 21 and tuple(root["obstacles"]) == translation.CLUSTER
    obstacles = dict(atlas)
    for name, change in root["obstacles"].items():
        original = atlas[name]
        x, y, z = original["position"]
        assert change == dict(xy=[x, y+root["translation_north_m"]], kind=original["kind"])
        obstacles[name] = dict(original, position=[*change["xy"], z])
    field_lo, field_hi = (np.asarray(root["field_xy_m"][key]) for key in ("lower", "upper"))
    assert [field_lo.tolist(), field_hi.tolist()] == auth["field_box"]
    fixed = [name for name in obstacles if name not in translation.CLUSTER]
    shape_field, preserved_contacts, fixed_gap = {}, {}, {}
    for name in translation.CLUSTER:
        x, y, a, b, r = translation.horizontal_shape(obstacles[name])
        shape_field[name] = lower(min((np.array([x-a-r, y-b-r])-field_lo).min(),
                                      (field_hi-np.array([x+a+r, y+b+r])).min()))
        fixed_gap[name] = min((lower(solid_gap(obstacles[name], obstacles[other], audit)), other)
                              for other in fixed)
    internal_same = True
    for a, b in combinations(translation.CLUSTER, 2):
        before = solid_gap(atlas[a], atlas[b], audit)
        after = solid_gap(obstacles[a], obstacles[b], audit)
        internal_same &= math.isclose(before, after, rel_tol=0., abs_tol=1e-12)
        preserved_contacts[f"{a}/{b}"] = lower(after)
    obstacle_rows = {}
    for name, shape in obstacles.items():
        guard()
        item = {name: shape}
        obstacle_rows[name] = dict(nominal_m=gap(*sweeps["nominal"], item, audit),
                                   terminal_m=gap(*sweeps["terminal"], item, audit),
                                   reference_m=gap(start[None], overrun[None], item, audit),
                                   target_m=gap(goal[None], goal[None], item, audit))
    measurements = {k: min(row[k] for row in obstacle_rows.values()) for k in next(iter(obstacle_rows.values()))}
    measurements.update(start_m=lower(rect(start, start, starts, audit)),
                        goal_identity_m=lower(rect(goal, goal, goals, audit)),
                        field_m=lower(min(min((a-field_lo).min(), (field_hi-b).min())
                                          for a, b in sweeps.values())),
                        critical_m=min(witnesses[name]["margin_m"] for name in ("early", "late")))
    packets = observations(start, probes, obstacles, guard, audit)
    box = translation.parent.BOX
    echoes = [row["side"] for row in packets]
    early_box = echoes[0][box] is not None and sum(row[box] is not None for row in echoes[:4]) >= 3
    late_lost = all(all(value is None for value in row.values()) for row in echoes[4:])
    gates = dict(route=measurements["critical_m"] >= .65,
                 lineage=min(measurements["start_m"], measurements["goal_identity_m"]) >= .65 and not closed_match,
                 evaluation_role=not match["exact"] and not match["joint_near"],
                 body=min(measurements["nominal_m"], measurements["terminal_m"]) > 0.,
                 field=measurements["field_m"] >= .30,
                 reference=measurements["reference_m"] >= .30, target=measurements["target_m"] >= .50,
                 obstacle_geometry=internal_same and min(shape_field.values()) > 0.
                 and min(value[0] for value in fixed_gap.values()) > 0.,
                 early_box=early_box, late_cluster_loss=late_lost)
    guard()
    return dict(state="STAGE_EAST_MIDBAND_SHIFTED_CLUSTER_STATIC_AUDITED", root=root["id"],
                static_qualified=all(gates.values()), gates=gates, margins=measurements,
                per_obstacle=obstacle_rows, cluster_fixed_gaps_m=fixed_gap, cluster_field_gaps_m=shape_field,
                cluster_internal_gaps_preserved_m=preserved_contacts, route_witnesses=witnesses,
                source_routes=len(labels), exclusion_only=7, route_boxes=sum(map(len, groups)),
                evaluation_metadata=match, evaluation_identities=len(archive["jobs"]),
                closed_training_matches=closed_match, closed_training_identities=len(closed),
                observations=packets, echoes=echoes, native_initializations=0, native=0,
                native_physics_steps=0, model_calls=0, optimizer_steps=0, sampling_calls=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
