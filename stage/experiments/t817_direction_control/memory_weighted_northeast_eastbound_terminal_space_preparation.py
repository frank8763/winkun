"""Certify fixed eastbound translations against the admitted Stage route inventory."""

import os
from collections import Counter
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_north_terminal_reserve_preparation as prior
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core = prior.runner, prior.core
DOC = runner.DOC.with_name("northeast_eastbound_terminal_space_preparation")
RUN = runner.RUN.with_name(DOC.name)
ORIGIN = np.array([4.25, 4.5])
SIZE = (11, 9)
CELL = .25
SPAN = 3.70


def east_failure_boxes(source, root, guard, audit):
    path = core.ROOT / source["path"]
    assert source["field_xy_m"] == root["field_xy_m"] and source["boundary"] == ["east"]
    rows = np.fromfile(path, dtype="<f8").reshape(-1, 20)
    count = source["historical_physics_steps"]
    assert len(rows) == count and np.isfinite(rows).all() and not rows[:, 16:].any()
    np.testing.assert_array_equal(rows[:, 0], np.arange(1, count+1))
    np.testing.assert_allclose(rows[:, 1], rows[:, 0]*.002, rtol=0., atol=1e-8)
    points = np.vstack((root["start"], rows[:, 2:4]))
    lo, hi = (np.asarray(root["field_xy_m"][key]) for key in ("lower", "upper"))
    assert np.all(points[:-1] >= lo) and np.all(points[:-1] <= hi)
    assert points[-1, 0] > hi[0] and lo[1] <= points[-1, 1] <= hi[1]
    boxes = []
    for start in range(0, count, 100):
        guard()
        section = points[start:start+101]
        if audit:
            x, y = section.T
            boxes.append(((min(x), min(y)), (max(x), max(y))))
        else:
            boxes.append((section.min(axis=0), section.max(axis=0)))
    return np.asarray(boxes)


def geometry(auth, role, guard, audit):
    registry = core.read(core.ROOT / auth["route_registry"][role])["archive_registry"]
    routes = registry["routes"]
    assert len(routes) == 60 and sum(row["exclusion_only"] for row in routes) == 7
    for row in routes:
        assert auth["inputs_sha256"][row["path"]] == row["sha256"]
    groups = ("prior_paths", "extended_records", "telemetry", "newest_telemetry", "new_telemetry",
              "west_exclusions", "southwest_addition")
    assert {item["path"] for k in groups for item in auth[k]} == {row["path"] for row in routes[:58]}
    boxes, starts, goals = prior.read_sources(auth, guard, audit)
    root = registry["new_closed_root"]
    assert root["split"] == "training_only" and root["id"] == "train_east_apron_southbound_single_inside_post_release"
    for row in routes[58:]:
        assert row["exclusion_only"]
        assert row["method"] == "physics_box"
    excluded = [east_failure_boxes(row, root, guard, audit) for row in routes[58:]]
    boxes = np.concatenate((boxes, *excluded))
    assert len(boxes) <= 20000
    starts = np.vstack((starts, root["start"]))
    goals = np.vstack((goals, root["goal"]))
    west_lo, west_hi = prior.body_bounds(auth, role, audit)
    return boxes, np.stack((starts, starts), axis=1), np.stack((goals, goals), axis=1), -west_hi, -west_lo


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN / role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(status["roles_deadline_epoch"]-4, audit=True)
    assert auth["span_m"] == SPAN and auth["goal_domain_origin"] == ORIGIN.tolist()
    assert auth["grid_shape"] == list(SIZE) and auth["cell_m"] == CELL
    audit = role == "audit"
    boxes, starts, goals, body_lo, body_hi = geometry(auth, role, guard, audit)
    assert len(body_lo) == len(body_hi) == 26
    field_lo, field_hi = np.asarray(auth["field_box"])
    obstacles = core.read(core.ROOT / auth["geometry"][role])["obstacles"]
    assert len(obstacles) == 21
    lower = prior.access.screen.prior.lower
    rect_gap = prior.rect_gap
    origin_shift = np.asarray([SPAN, 0.])
    columns = ("field", "critical_route", "whole_route", "start", "goal", "obstacle")
    cells, admitted = [], []
    for x, y in np.ndindex(SIZE):
        guard()
        lo = ORIGIN + CELL*np.array([x, y])
        hi = lo+CELL
        start_min, start_max = lo-origin_shift, hi-origin_shift
        critical = lower(rect_gap(start_min+[.15, 0.], hi-[.65, 0.], boxes, audit))
        whole = lower(rect_gap(start_min, hi, boxes, audit))
        start_gap = lower(rect_gap(start_min, start_max, starts, audit))
        goal_gap = lower(rect_gap(lo, hi, goals, audit))
        swept_lo = np.vstack((body_lo+start_min, body_lo+lo-[1.30, .18]))
        swept_hi = np.vstack((body_hi+hi, body_hi+hi+[1., .18]))
        field = lower(min((swept_lo-field_lo).min(), (field_hi-swept_hi).min()))
        obstacle = prior.apron.straight.gap(swept_lo, swept_hi, obstacles, audit)
        gates = dict(field=field >= .30, critical_route=critical >= .65, start=start_gap >= .65,
                     goal=goal_gap >= .65, obstacle=obstacle > 0.)
        if all(gates.values()):
            admitted.append((x, y))
        values = [field, critical, whole, start_gap, goal_gap, obstacle]
        cells.append(dict(cell=[x, y], lower=lo.tolist(), upper=hi.tolist(), margins_m=dict(zip(columns, values)),
                          failed=[name for name, passes in gates.items() if not passes]))
    components = prior.apron.diagonal.grid.tiles.regions(admitted)
    for part in components:
        coordinates = np.asarray(part["cells"])
        part["lower_corner_m"] = (ORIGIN + CELL*coordinates.min(axis=0)).tolist()
        part["upper_corner_m"] = (ORIGIN + CELL*(1+coordinates.max(axis=0))).tolist()
    assert len(cells) == 99
    guard()
    return dict(state="STAGE_NORTHEAST_EASTBOUND_TERMINAL_SPACE_PREPARATION_AUDITED",
                source_routes=60, exclusion_only=7, route_boxes=len(boxes), cells=cells,
                failed_gate_counts=dict(sorted(Counter(k for row in cells for k in row["failed"]).items())),
                qualified_cells=len(admitted), components=components,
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
