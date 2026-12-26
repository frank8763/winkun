"""Screen one fixed northbound Stage area against 64 admitted route records."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_northwest_inner_eastbound_route_attribution as attribution
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core = attribution.runner, attribution.core
DOC = runner.DOC.with_name("northeast_inboard_northbound_end_transition_preparation")
RUN = runner.RUN.with_name(DOC.name)
ORIGIN = np.array([5.50, 5.75])
SIZE = (5, 6)
CELL = .25
SPAN = 2.90


def sources(auth, role, guard, audit):
    prior = attribution.reuse.space.prior
    existing, starts, goals, west_lo, west_hi = attribution.reuse.sources(auth, role, guard, audit)
    labels, groups = attribution.route_groups(auth, role, guard, audit)
    np.testing.assert_array_equal(np.concatenate(groups), existing)
    extension = core.read(core.ROOT / auth["route_addition"])
    root_path = extension["closed_root_file"]
    root = core.read(core.ROOT / root_path)
    assert root["split"] == "training_only" and extension["routes_after"] == 64
    for row in extension["added_routes"]:
        assert row["root_file"] == root_path and row["outcome"] == "arrival" and not row["exclusion_only"]
        assert auth["inputs_sha256"][row["path"]] == row["sha256"]
        old = dict(row, root=root_path, physics=row["historical_physics_steps"], flags=[0, 1, 0, 0])
        group = np.asarray(prior.apron.diagonal.grid.telemetry_boxes(old, guard, audit))
        groups.append(group)
        labels.append(dict(row, coverage_boxes=len(group)))
    assert len(labels) == len(groups) == len({item["path"] for item in labels}) == 64
    assert sum(item["exclusion_only"] for item in labels) == 7
    start, goal = np.asarray(root["start"]), np.asarray(root["goal"])
    starts = np.concatenate((starts, np.array([[start, start]])))
    goals = np.concatenate((goals, np.array([[goal, goal]])))
    lo = np.column_stack((west_lo[:, 1], -west_hi[:, 0]))
    hi = np.column_stack((west_hi[:, 1], -west_lo[:, 0]))
    return labels, groups, starts, goals, lo, hi


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN / role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(status["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    assert auth["goal_origin"] == ORIGIN.tolist() and auth["grid_shape"] == list(SIZE)
    assert auth["span_m"] == SPAN and auth["cell_m"] == CELL and auth["heading_rad"] == math.pi/2
    labels, groups, starts, goals, body_lo, body_hi = sources(auth, role, guard, audit)
    assert len(body_lo) == len(body_hi) == 26
    prior = attribution.reuse.space.prior
    lower, gap, rect = prior.access.screen.prior.lower, prior.apron.straight.gap, prior.rect_gap
    field_lo, field_hi = np.asarray(auth["field_box"])
    obstacles = core.read(core.ROOT / auth["geometry"][role])["obstacles"]
    assert len(obstacles) == 21
    rows, admitted, baseline = [], [], []
    for i, j in np.ndindex(SIZE):
        guard()
        lo = ORIGIN + CELL * np.array([i, j])
        hi = lo + CELL
        start_lo, start_hi = lo - [0., SPAN], hi - [0., SPAN]
        early = attribution.witness(start_lo+[0., .15], hi-[0., 1.30], groups, audit)
        late = attribution.witness(lo-[0., 1.30], hi-[0., .65], groups, audit)
        full = attribution.witness(start_lo, hi, groups, audit)
        swept_lo = np.vstack((body_lo+start_lo, body_lo+lo-[.18, 1.30]))
        swept_hi = np.vstack((body_hi+hi, body_hi+hi+[.18, 1.]))
        margins = dict(critical=min(early[0], late[0]), full=full[0],
                       start=lower(rect(start_lo, start_hi, starts, audit)),
                       goal=lower(rect(lo, hi, goals, audit)),
                       field=lower(min((swept_lo-field_lo).min(), (field_hi-swept_hi).min())),
                       original_body=gap(swept_lo, swept_hi, obstacles, audit),
                       original_reference=gap(start_lo[None, :], hi[None, :], obstacles, audit),
                       original_target=gap(lo[None, :], hi[None, :], obstacles, audit))
        gates = dict(critical=margins["critical"] >= .65, start=margins["start"] >= .65,
                     goal=margins["goal"] >= .65, field=margins["field"] >= .30)
        obstacles_pass = (margins["original_body"] > 0 and margins["original_reference"] >= .30
                          and margins["original_target"] >= .50)
        if all(gates.values()):
            admitted.append((i, j))
            if obstacles_pass:
                baseline.append((i, j))
        rows.append(dict(cell=[i, j], lower=lo.tolist(), upper=hi.tolist(), margins_m=margins,
                         witnesses=dict(early=early, late=late, full=full),
                         failed=[k for k, ok in gates.items() if not ok], original_obstacles_pass=obstacles_pass))
    components = prior.apron.diagonal.grid.tiles.regions(admitted)
    for part in components:
        cells = np.asarray(part["cells"])
        part["lower_corner_m"] = (ORIGIN + CELL*cells.min(axis=0)).tolist()
        part["upper_corner_m"] = (ORIGIN + CELL*(cells.max(axis=0)+1)).tolist()
    guard()
    return dict(state="STAGE_NORTHEAST_INBOARD_NORTHBOUND_END_TRANSITION_PREPARATION_AUDITED",
                source_routes=len(labels), exclusion_only=7, route_boxes=sum(len(group) for group in groups),
                route_index=labels, witnesses_columns=["margin_m","route_index","coverage_box_index","tied_routes"],
                cells=rows, spatial_cells=len(admitted), unchanged_layout_cells=baseline, components=components,
                native_initializations=0,native=0,native_physics_steps=0,model_calls=0,optimizer_steps=0,
                sampling_calls=0,acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
