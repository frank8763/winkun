"""Check one northeast eastbound Stage root with two early opposing returns."""

import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_north_apron_opposed_post_wall as apron
import memory_weighted_northeast_eastbound_terminal_space_preparation as prep
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core = prep.runner, prep.core
DOC = runner.DOC.with_name("northeast_eastbound_opposed_box_post_release")
RUN = runner.RUN.with_name(DOC.name)


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN / role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(status["roles_deadline_epoch"]-4, audit=True)
    audit = role == "audit"
    root = core.read(DOC / "ROOT.json")
    start, goal = map(np.asarray, (root["start"], root["goal"]))
    assert root["split"] == "training_only" and root["start_yaw_rad"] == 0.
    assert root["fork_decision"] == 0 and root["physics_step_s"] == .002
    assert root["hold_physics_steps"] == 100 and root["cap"] == 34697
    prepared = core.read(core.ROOT / auth["prepared_results"][role])
    assert prepared["state"] == "STAGE_NORTHEAST_EASTBOUND_TERMINAL_SPACE_PREPARATION_AUDITED"
    cell, = (row for row in prepared["cells"] if row["cell"] == auth["goal_cell"])
    assert not cell["failed"] and prepared["source_routes"] == 60 and prepared["exclusion_only"] == 7
    np.testing.assert_array_equal(goal, (np.asarray(cell["lower"])+cell["upper"])/2)
    np.testing.assert_allclose(goal-start, [auth["span_m"], 0.], rtol=0., atol=1e-12)
    assert [root["field_xy_m"][key] for key in ("lower", "upper")] == auth["field_box"]

    boxes, starts, goals, body_lo, body_hi = prep.geometry(auth, role, guard, audit)
    assert len(boxes) == prepared["route_boxes"]
    lower, rect = prep.prior.access.screen.prior.lower, prep.prior.rect_gap
    gaps = dict(critical_m=lower(rect(start+[.15, 0.], goal-[.65, 0.], boxes, audit)),
                whole_m=lower(rect(start, goal, boxes, audit)),
                start_m=lower(rect(start, start, starts, audit)),
                goal_m=lower(rect(goal, goal, goals, audit)))
    roles = apron.slots.prior
    evaluation = roles.match_role(root, {"integration_sha256": "pending"}, roles.eval_registry(auth), .65, audit)

    obstacles = core.read(core.ROOT / auth["geometry"][role])["obstacles"]
    changes = root["obstacles"]
    assert len(obstacles) == 21 and [row["side"] for row in changes.values()] == [1, -1]
    for name, change in changes.items():
        shape = obstacles[name]
        assert shape["kind"] == change["kind"] and shape["quaternion"] == [1., 0., 0., 0.]
        shape["position"][:2] = change["xy"]
    envelope = core.read(core.ROOT / auth["envelope"][role])
    ids = [row["id"] for row in envelope["rows"]]
    assert len(ids) == len(body_lo) == len(body_hi) == 26
    flank = root["terminal_lateral_halfwidth_m"]
    beyond = np.array([root["beyond_goal_m"], 0.])
    bounds = dict(corridor=(body_lo+start, body_hi+goal),
                  terminal=(body_lo+goal-[root["terminal_approach_m"], flank],
                            body_hi+goal+beyond+[0., flank]))
    lo, hi = np.asarray(auth["field_box"])
    field = lower(min(min((a-lo).min(), (hi-b).min()) for a, b in bounds.values()))
    clearance = {zone: apron.geometry_gaps(*limits, obstacles, ids, guard, audit)
                 for zone, limits in bounds.items()}
    minimum = {zone: min(gap for obstacle in rows.values() for gap in obstacle.values())
               for zone, rows in clearance.items()}
    release = {name: lower(bounds["terminal"][0][:, 0].min()-shape["position"][0]-shape["size"][0])
               for name in changes for shape in (obstacles[name],)}
    reference = apron.straight.gap(start[None], (goal+beyond)[None], obstacles, audit)
    target = apron.straight.gap(goal[None], goal[None], obstacles, audit)
    probes = root["early_probes_m"] + root["release_probes_m"]
    echoes = apron.slots.first_returns(start+np.column_stack((probes, np.zeros(len(probes)))), 0.,
                                      obstacles, {name: change["side"] for name, change in changes.items()},
                                      guard, audit)
    early = {name: echoes[0][name] is not None and sum(row[name] is not None for row in echoes[:4]) >= 3
             for name in changes}
    gates = dict(lineage=min(gaps["start_m"], gaps["goal_m"]) >= .65,
                 route=gaps["critical_m"] >= .65,
                 evaluation=not evaluation["exact"] and not evaluation["joint_near"],
                 clearance=min(minimum.values()) > 0.,
                 field=field >= root["minimum_body_boundary_reserve_m"],
                 longitudinal_release=min(release.values()) > 0.,
                 reference=reference >= .30, target=target >= .50,
                 early_first_surface=all(early.values()),
                 late_sector_release=all(value is None for row in echoes[4:] for value in row.values()))
    guard()
    return dict(state="STAGE_NORTHEAST_EASTBOUND_OPPOSED_BOX_POST_STATIC_AUDITED", root=root["id"],
                static_qualified=all(gates.values()), gates={name: bool(passed) for name, passed in gates.items()},
                source_routes=60, exclusion_only=7, route_boxes=len(boxes),
                separation_m=gaps, geometry_gaps_m=clearance, minimum_m=minimum, boundary_m=field,
                longitudinal_release_m=release, reference_m=reference, target_m=target,
                evaluation_metadata=evaluation, early_by_obstacle=early, echoes=echoes,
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
