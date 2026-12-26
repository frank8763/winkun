"""Qualify one fixed Stage southbound route and lateral obstacle departure."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_apron_southbound_clearance_preparation as east
import memory_weighted_southwest_apron_single_post_release as distance
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core = east.runner, east.core
apron, slots = east.prior.apron, distance.slots
DOC = runner.DOC.with_name("east_apron_southbound_inside_post_release")
RUN = runner.RUN.with_name(DOC.name)


def route_bounds(auth, start, goal, guard, audit):
    # Positive local x is north. The fixed southbound line therefore runs toward decreasing x.
    spans = ((goal[1]+.65, start[1]-.15, -start[0]), (goal[1], start[1], -start[0]))
    grid = apron.diagonal.grid
    output = []
    for item in auth["prior_paths"] + auth["extended_records"]:
        guard()
        if "restore_index" in item:
            arc = grid.east.visibility.record(item, item["identity"]["scene_sha256"], guard)
            path = np.vstack((arc["poses"][0, :2], arc["next_poses"][:, :2]))
        else:
            path = grid.tiles.prior.route(item, audit)
        assert len(path) >= 2 and np.isfinite(path).all()
        points = np.column_stack((path[:, 1], -path[:, 0]))
        critical, whole = (distance.lower(distance.path_min(points, span, guard, audit)) for span in spans)
        output.append(dict(source=item["path"], method="decision_polyline", critical_m=critical, whole_m=whole))
    assert len(output) == 42
    groups = (
        (auth["telemetry"] + auth["newest_telemetry"] + auth["new_telemetry"], grid.telemetry_boxes),
        (auth["west_exclusions"], apron.diagonal.west_exclusion),
        (auth["southwest_addition"], east.prior.access.telemetry_boxes),
    )
    for group, read in groups:
        for item in group:
            guard()
            boxes = np.asarray(read(item, guard, audit))
            lo, hi = boxes[:, 0], boxes[:, 1]
            rotated = np.stack((np.column_stack((lo[:, 1], -hi[:, 0])),
                                np.column_stack((hi[:, 1], -lo[:, 0]))), axis=1)
            critical, whole = (distance.lower(distance.box_min(rotated, span, audit)) for span in spans)
            output.append(dict(source=item["path"], method="physics_box",
                               exclusion_only=item["outcome"] == "boundary", critical_m=critical, whole_m=whole))
    assert len(output) == 58 and sum(row.get("exclusion_only", False) for row in output) == 5
    return output


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN / role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(status["roles_deadline_epoch"]-4, audit=True)
    audit = role == "audit"
    root = core.read(DOC / "ROOT.json")
    assert root["split"] == "training_only" and root["start_yaw_rad"] == -math.pi/2
    start, goal = (np.asarray(root[key]) for key in ("start", "goal"))
    prepared = core.read(core.ROOT / auth["prepared_results"][role])
    assert [4, 25] in prepared["components"][0]["cells"]
    np.testing.assert_array_equal(goal, east.ORIGIN + east.CELL * np.array([4.5, 25.5]))
    np.testing.assert_allclose(start-goal, [0., auth["span_m"]], rtol=0., atol=1e-12)
    assert auth["field_box"] == [root["field_xy_m"][key] for key in ("lower", "upper")]
    routes = route_bounds(auth, start, goal, guard, audit)
    start_gap, goal_gap = slots.source.base.north.lineage(auth, root, guard, audit)
    identities = slots.prior.match_role(root, {"integration_sha256": "pending"},
                                       slots.prior.eval_registry(auth), .65, audit)
    atlas = core.read(core.ROOT / auth["geometry"][role])
    obstacles = atlas["obstacles"]
    name = root["obstacle"]
    post = obstacles[name]
    assert len(obstacles) == 21 and post["kind"] == "cylinder" and post["quaternion"] == [1., 0., 0., 0.]
    post["position"][:2] = root["obstacle_xy"]
    west_lo, west_hi = east.prior.body_bounds(auth, role, audit)
    lo = np.column_stack((-west_hi[:, 1], west_lo[:, 0]))
    hi = np.column_stack((-west_lo[:, 1], west_hi[:, 0]))
    envelope = core.read(core.ROOT / auth["envelope"][role])
    ids = [row["id"] for row in envelope["rows"]]
    field_lo, field_hi = np.asarray(auth["field_box"])
    flank = root["terminal_lateral_halfwidth_m"]
    beyond = np.array([0., root["beyond_goal_m"]])
    bounds = {"corridor": (lo+goal, hi+start),
              "terminal": (lo+goal-beyond-[flank, 0.], hi+goal+[flank, root["terminal_approach_m"]])}
    boundary = distance.lower(min(min((a-field_lo).min(), (field_hi-b).min()) for a,b in bounds.values()))
    gaps = {zone: apron.geometry_gaps(*limits, obstacles, ids, guard, audit) for zone,limits in bounds.items()}
    minimum = {zone: min(gap for group in values.values() for gap in group.values())
               for zone,values in gaps.items()}
    reference = apron.straight.gap((goal-beyond)[None], start[None], obstacles, audit)
    target = apron.straight.gap(goal[None], goal[None], obstacles, audit)
    probes = root["early_probes_m"] + root["release_probes_m"]
    echoes = slots.first_returns(start-np.column_stack((np.zeros(len(probes)), probes)),
                                 root["start_yaw_rad"], obstacles, {name: -1}, guard, audit)
    early = echoes[0][name] is not None and sum(row[name] is not None for row in echoes[:4]) >= 3
    released = all(row[name] is None for row in echoes[4:])
    gates = dict(route=min(row["critical_m"] for row in routes) >= .65, lineage=min(start_gap,goal_gap) >= .65,
                 evaluation=not identities["exact"] and not identities["joint_near"],
                 clearance=min(minimum.values()) > 0., boundary=boundary >= .30,
                 reference=reference >= .30, target=target >= .50, early_post=early, late_release=released)
    guard()
    return dict(state="STAGE_EAST_APRON_SOUTHBOUND_INSIDE_POST_RELEASE_STATIC_AUDITED", root=root["id"],
                gates=gates, static_qualified=all(gates.values()), routes=routes, evaluation_metadata=identities,
                start_gap_m=round(start_gap,8), goal_gap_m=round(goal_gap,8), boundary_m=boundary,
                minimum_m=minimum, geometry_gaps_m=gaps, reference_m=reference, target_m=target, echoes=echoes,
                native_initializations=0, native=0, native_physics_steps=0, model_calls=0,
                sampling_calls=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN/f"{role}_result.json", solve(auth, role))
