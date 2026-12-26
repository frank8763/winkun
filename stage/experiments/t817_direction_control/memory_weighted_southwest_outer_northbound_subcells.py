"""Bound the three unresolved southwest Stage cells at one fixed heading."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_northeast_inboard_northbound_end_transition_preparation as screening
from memory_weighted_west_outer_eastbound_end_preparation import sources
from memory_weighted_parallel_stage_pause import pause_on_overlap


runner, core = screening.runner, screening.core
DOC = screening.DOC.with_name("southwest_outer_northbound_subcells")
RUN = screening.RUN.with_name(DOC.name)
ROOT_CELLS = [[0, 5], [1, 5], [2, 5]]
THRESHOLD = .65
NUMERIC_PAD = 2e-6


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN / role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"

    parent = core.read(core.ROOT / auth["parent_result"][role])
    closure = core.read(core.ROOT / auth["parent_execution"])
    assert parent["spatial_cells"] == 0 and len(parent["cells"]) == 36
    assert auth["root_cells"] == closure["subcells_not_excluded_by_diameter_bound"] == ROOT_CELLS
    assert auth["max_depth"] == 2 and auth["max_rectangles"] == 63
    assert auth["span_m"] == 2.90 and auth["heading_rad"] == math.pi/2
    labels, groups, starts, goals, body_lo, body_hi = sources(auth, role, guard, audit)
    assert len(labels) == 64 and sum(len(group) for group in groups) == 14389
    assert labels == parent["route_index"] and body_lo.shape == body_hi.shape == (26, 2)
    prior = screening.attribution.reuse.space.prior
    lower, gap, rect = prior.access.screen.prior.lower, prior.apron.straight.gap, prior.rect_gap
    obstacles = core.read(core.ROOT / auth["geometry"][role])["obstacles"]
    assert len(obstacles) == 21
    field_lo, field_hi = np.asarray(auth["field_box"])
    rows = []

    def evaluate(lo, hi, root_cell, branch):
        guard()
        assert len(rows) < auth["max_rectangles"]
        start_lo, start_hi = lo-[0., 2.90], hi-[0., 2.90]
        early = screening.attribution.witness(lo-[0., 2.75], hi-[0., 1.30], groups, audit)
        late = screening.attribution.witness(lo-[0., 1.30], hi-[0., .65], groups, audit)
        distances = dict(early=early[0], late=late[0], start=lower(rect(start_lo, start_hi, starts, audit)),
                         goal=lower(rect(lo, hi, goals, audit)))
        swept_lo = np.vstack((body_lo+start_lo, body_lo+lo-[.18, 1.30]))
        swept_hi = np.vstack((body_hi+hi, body_hi+hi+[.18, 1.]))
        geometry = dict(field=lower(min((swept_lo-field_lo).min(), (field_hi-swept_hi).min())),
                        body=gap(swept_lo, swept_hi, obstacles, audit),
                        reference=gap(start_lo[None], hi[None], obstacles, audit),
                        target=gap(lo[None], hi[None], obstacles, audit))
        assert geometry["field"] >= .30 and geometry["body"] > 0.
        assert geometry["reference"] >= .30 and geometry["target"] >= .50
        diameter = math.hypot(*(hi-lo))
        upper = {key: round(value+diameter+NUMERIC_PAD, 10) for key, value in distances.items()}
        if min(distances.values()) >= THRESHOLD:
            decision = "admitted"
        elif min(upper.values()) < THRESHOLD:
            decision = "excluded"
        elif len(branch) == auth["max_depth"]:
            decision = "unresolved_at_budget"
        else:
            decision = "split"
        rows.append(dict(root_cell=root_cell, branch=branch, lo_m=lo.tolist(), hi_m=hi.tolist(),
                         distance_lower_m=distances, distance_upper_m=upper,
                         early_witness=early, late_witness=late, geometry_lower_m=geometry, decision=decision))
        if decision == "split":
            step = (hi-lo)/2
            for i, j in np.ndindex(2, 2):
                child = lo+step*[i, j]
                evaluate(child, child+step, root_cell, [*branch, 2*i+j])

    for ident in ROOT_CELLS:
        row, = (row for row in parent["cells"] if row["cell"] == ident)
        assert row["original_obstacles_pass"] and row["margins_m"]["field"] >= .30
        evaluate(np.asarray(row["lower"]), np.asarray(row["upper"]), ident, [])
    guard()
    return dict(state="STAGE_SOUTHWEST_OUTER_NORTHBOUND_SUBCELLS_AUDITED", rectangles=rows,
                route_index=labels, route_boxes=sum(map(len, groups)), source_routes=len(labels),
                exclusion_only=7, numeric_upper_pad_m=NUMERIC_PAD,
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
