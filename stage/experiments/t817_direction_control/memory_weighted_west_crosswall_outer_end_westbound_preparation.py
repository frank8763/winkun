"""Screen a fixed westbound Stage corridor south of the west crosswall."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_northeast_inboard_northbound_end_transition_preparation as north
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core = north.runner, north.core
DOC = runner.DOC.with_name("west_crosswall_outer_end_westbound_preparation")
RUN = runner.RUN.with_name(DOC.name)
ORIGIN = np.array([-6.50, -2.50])
SIZE = (7, 5)
CELL = .25
SPAN = 2.90
YAW = math.pi


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN / role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(status["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    assert auth["goal_origin"] == ORIGIN.tolist() and auth["grid_shape"] == list(SIZE)
    assert auth["span_m"] == SPAN and auth["cell_m"] == CELL and auth["heading_rad"] == YAW
    labels, groups, starts, goals, north_lo, north_hi = north.sources(auth, role, guard, audit)
    body_lo = np.column_stack((-north_hi[:, 1], north_lo[:, 0]))
    body_hi = np.column_stack((-north_lo[:, 1], north_hi[:, 0]))
    assert len(body_lo) == len(body_hi) == 26
    prior = north.attribution.reuse.space.prior
    lower, gap, rect = prior.access.screen.prior.lower, prior.apron.straight.gap, prior.rect_gap
    field_lo, field_hi = np.asarray(auth["field_box"])
    obstacles = core.read(core.ROOT / auth["geometry"][role])["obstacles"]
    assert len(obstacles) == 21
    rows, admitted, baseline = [], [], []
    for i, j in np.ndindex(SIZE):
        guard()
        lo = ORIGIN + CELL*np.array([i, j])
        hi = lo + CELL
        start_lo, start_hi = lo+[SPAN, 0.], hi+[SPAN, 0.]
        early = north.attribution.witness(lo+[1.30, 0.], start_hi-[.15, 0.], groups, audit)
        late = north.attribution.witness(lo+[.65, 0.], hi+[1.30, 0.], groups, audit)
        full = north.attribution.witness(lo, start_hi, groups, audit)
        swept_lo = np.vstack((body_lo+lo, body_lo+lo-[1., .18]))
        swept_hi = np.vstack((body_hi+start_hi, body_hi+hi+[1.30, .18]))
        body, limiting = min((gap(swept_lo, swept_hi, {name: shape}, audit), name)
                             for name, shape in obstacles.items())
        margins = dict(critical=min(early[0], late[0]), full=full[0],
                       start=lower(rect(start_lo, start_hi, starts, audit)),
                       goal=lower(rect(lo, hi, goals, audit)),
                       field=lower(min((swept_lo-field_lo).min(), (field_hi-swept_hi).min())),
                       original_body=body,
                       original_reference=gap(lo[None, :], start_hi[None, :], obstacles, audit),
                       original_target=gap(lo[None, :], hi[None, :], obstacles, audit))
        gates = dict(critical=margins["critical"] >= .65, start=margins["start"] >= .65,
                     goal=margins["goal"] >= .65, field=margins["field"] >= .30)
        obstacles_pass = (body > 0. and margins["original_reference"] >= .30
                          and margins["original_target"] >= .50)
        if all(gates.values()):
            admitted.append((i, j))
            if obstacles_pass:
                baseline.append((i, j))
        rows.append(dict(cell=[i, j], lower=lo.tolist(), upper=hi.tolist(), margins_m=margins,
                         witnesses=dict(early=early, late=late, full=full), limiting_obstacle=limiting,
                         failed=[k for k, ok in gates.items() if not ok], original_obstacles_pass=obstacles_pass))
    components = prior.apron.diagonal.grid.tiles.regions(admitted)
    for part in components:
        cells = np.asarray(part["cells"])
        part["lower_corner_m"] = (ORIGIN + CELL*cells.min(axis=0)).tolist()
        part["upper_corner_m"] = (ORIGIN + CELL*(cells.max(axis=0)+1)).tolist()
    guard()
    return dict(state="STAGE_WEST_CROSSWALL_OUTER_END_WESTBOUND_PREPARATION_AUDITED",
                source_routes=len(labels), exclusion_only=7, route_boxes=sum(len(group) for group in groups),
                route_index=labels, witnesses_columns=["margin_m","route_index","coverage_box_index","tied_routes"],
                cells=rows, spatial_cells=len(admitted), unchanged_layout_cells=baseline, components=components,
                native_initializations=0,native=0,native_physics_steps=0,model_calls=0,
                optimizer_steps=0,sampling_calls=0,acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
