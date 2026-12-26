"""Certify continuous space for a southbound Stage terminal approach."""

import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_north_terminal_reserve_preparation as prior
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core = prior.runner, prior.core
DOC = runner.DOC.with_name("east_apron_southbound_clearance_preparation")
RUN = runner.RUN.with_name(DOC.name)
ORIGIN = np.array([6., -6.5])
CELL = .25


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN / role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(status["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    boxes, starts, goals = prior.read_sources(auth, guard, audit)
    initial = np.stack((starts, starts), axis=1)
    terminal = np.stack((goals, goals), axis=1)
    west_lo, west_hi = prior.body_bounds(auth, role, audit)
    # Rotate a westbound envelope by +90 degrees to face south.
    body_lo = np.column_stack((-west_hi[:, 1], west_lo[:, 0]))
    body_hi = np.column_stack((-west_lo[:, 1], west_hi[:, 0]))
    field_lo, field_hi = np.asarray(auth["field_box"])
    obstacles = core.read(core.ROOT / auth["geometry"][role])["obstacles"]
    assert len(obstacles) == 21
    reserve = prior.access.screen.prior.lower
    span = auth["span_m"]
    origin_shift = np.array([0., span])
    cells, admitted = [], []
    for x in range(8):
        for y in range(32):
            guard()
            lo = ORIGIN + CELL * np.array([x, y])
            hi = lo + CELL
            route = reserve(prior.rect_gap(lo + [0., .65], hi + [0., span-.15], boxes, audit))
            start = reserve(prior.rect_gap(lo + origin_shift, hi + origin_shift, initial, audit))
            goal = reserve(prior.rect_gap(lo, hi, terminal, audit))
            swept_lo = np.vstack((body_lo + lo, body_lo + lo - [.18, 1.]))
            swept_hi = np.vstack((body_hi + hi + origin_shift, body_hi + hi + [.18, 1.30]))
            field = reserve(min((swept_lo-field_lo).min(), (field_hi-swept_hi).min()))
            obstacle = prior.apron.straight.gap(swept_lo, swept_hi, obstacles, audit)
            if min(route, start, goal) >= .65 and field >= .30 and obstacle > 0.:
                admitted.append((x, y))
            cells.append([x, y, field, route, start, goal, obstacle])
    components = prior.apron.diagonal.grid.tiles.regions(admitted)
    for region in components:
        members = np.asarray(region["cells"])
        region["lower_corner_m"] = (ORIGIN + CELL*members.min(axis=0)).tolist()
        region["upper_corner_m"] = (ORIGIN + CELL*(1+members.max(axis=0))).tolist()
    return dict(state="STAGE_EAST_APRON_SOUTHBOUND_CLEARANCE_PREPARATION_AUDITED",
                route_boxes=len(boxes), source_routes=58, cells=cells, components=components,
                qualified_cells=len(admitted), native_initializations=0, native=0, native_physics_steps=0,
                model_calls=0, optimizer_steps=0, sampling_calls=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN/f"{role}_result.json", solve(auth, role))
