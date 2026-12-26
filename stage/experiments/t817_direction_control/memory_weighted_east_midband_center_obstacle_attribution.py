"""Attribute original-obstacle constraints at one preselected Stage center."""

import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_midband_eastbound_terminal_preparation as parent
from memory_weighted_east_south_staggered_wall_slot import first_returns
from memory_weighted_parallel_stage_pause import pause_on_overlap


runner, core, north = parent.runner, parent.core, parent.north
DOC = parent.DOC.with_name("east_midband_center_obstacle_attribution")
RUN = parent.RUN.with_name(DOC.name)
BOX = "real_rect_obs_5"


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN / role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"

    reference = auth["fixed_reference"]
    prior_result = core.read(core.ROOT / auth["parent_result"][role])
    candidates = [row for row in prior_result["cells"] if not row["failed"]]
    assert len(candidates) == prior_result["spatial_cells"] == 5
    cell = max(candidates, key=lambda row: row["margins_m"]["critical"])
    assert cell["cell"] == reference["cell"] and cell["limiting_obstacle"] == BOX
    start, goal = (np.asarray(reference[key]) for key in ("start_m", "goal_m"))
    np.testing.assert_allclose(goal, (np.asarray(cell["lower"])+cell["upper"])/2, rtol=0., atol=1e-12)
    np.testing.assert_allclose(goal - start, [auth["span_m"], 0.], rtol=0., atol=1e-12)
    assert reference["heading_rad"] == 0.

    labels, groups, starts, goals, north_lo, north_hi = north.sources(auth, role, guard, audit)
    body_lo = np.column_stack((north_lo[:, 1], -north_hi[:, 0]))
    body_hi = np.column_stack((north_hi[:, 1], -north_lo[:, 0]))
    assert len(body_lo) == len(body_hi) == 26
    prior = north.attribution.reuse.space.prior
    lower, gap, rect = prior.access.screen.prior.lower, prior.apron.straight.gap, prior.rect_gap
    early_start = start + [.15, 0.]
    terminal_start = goal - [1.30, 0.]
    terminal_end = goal + [1., 0.]
    late_stop = goal - [.65, 0.]
    sweeps = {
        "entry": (body_lo + start, body_hi + terminal_start),
        "nominal": (body_lo + start, body_hi + goal),
        "terminal": (body_lo + terminal_start - [0., .18], body_hi + terminal_end + [0., .18]),
    }
    witnesses = {
        name: north.attribution.witness(a, b, groups, audit)
        for name, a, b in (("early", early_start, terminal_start),
                           ("late", terminal_start, late_stop), ("full", start, goal))
    }
    field_lo, field_hi = np.asarray(auth["field_box"])
    spatial = dict(critical=min(witnesses["early"][0], witnesses["late"][0]),
                   start=lower(rect(start, start, starts, audit)),
                   goal=lower(rect(goal, goal, goals, audit)),
                   field=lower(min(min((a-field_lo).min(), (field_hi-b).min())
                                   for a, b in sweeps.values())))
    obstacles = core.read(core.ROOT / auth["geometry"][role])["obstacles"]
    assert len(obstacles) == 21 and obstacles[BOX]["kind"] == "box"
    rows = {}
    for name, shape in obstacles.items():
        guard()
        item = {name: shape}
        margins = {key: gap(a, b, item, audit) for key, (a, b) in sweeps.items()}
        margins.update(reference=gap(start[None], goal[None], item, audit),
                       extended_reference=gap(start[None], terminal_end[None], item, audit),
                       target=gap(goal[None], goal[None], item, audit))
        failed = [key for key in sweeps if margins[key] <= 0.]
        failed += [key for key, limit in (("reference", .30), ("target", .50)) if margins[key] < limit]
        rows[name] = dict(margins_m=margins, failed=failed)

    probes = reference["probes_m"]
    points = start + np.column_stack((probes, np.zeros(len(probes))))
    sides = {name: 1 if shape["position"][1] >= start[1] else -1
             for name, shape in obstacles.items()}
    returns = first_returns(points, reference["heading_rad"], obstacles, sides, guard, audit)
    early_visible = {name: returns[0][name] is not None and sum(row[name] is not None for row in returns[:4]) >= 3
                     for name in obstacles}
    blockers = [name for name, row in rows.items() if row["failed"]]
    guard()
    return dict(state="STAGE_EAST_MIDBAND_CENTER_OBSTACLE_ATTRIBUTION_AUDITED",
                fixed_reference=reference, obstacle_rows=rows, original_gate_blockers=blockers,
                unchanged_obstacles_pass_if_box_5_is_replaced=all(name == BOX for name in blockers),
                spatial_margins_m=spatial,
                spatial_pass=min(spatial[key] for key in ("critical", "start", "goal")) >= .65
                and spatial["field"] >= .30,
                route_witnesses={key: dict(margin_m=row[0], route=labels[row[1]], box=row[2], tied=row[3])
                                 for key, row in witnesses.items()},
                source_routes=len(labels), route_boxes=sum(len(group) for group in groups), exclusion_only=7,
                original_layout_side_returns=returns, original_layout_early_visible=early_visible,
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
