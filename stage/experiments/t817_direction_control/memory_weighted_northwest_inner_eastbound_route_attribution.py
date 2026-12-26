"""Attribute fixed Stage corridor margins to the original route coverage."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_southeast_inner_westbound_box_exit_preparation as reuse
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core = reuse.runner, reuse.core
DOC = runner.DOC.with_name("northwest_inner_eastbound_route_attribution")
RUN = runner.RUN.with_name(DOC.name)
ORIGIN = np.array([-4.75, 5.75])
SIZE = (9, 4)
CELL = .25
SPAN = 2.90


def route_groups(auth, role, guard, audit):
    space = reuse.space
    prior = space.prior
    grid = prior.apron.diagonal.grid
    boxes = []
    for entry in auth["prior_paths"] + auth["extended_records"]:
        guard()
        if "restore_index" in entry:
            record = grid.east.visibility.record(entry, entry["identity"]["scene_sha256"], guard)
            path = np.vstack((record["poses"][0, :2], record["next_poses"][:, :2]))
        else:
            path = grid.tiles.prior.route(entry, audit)
        assert len(path) >= 2 and np.isfinite(path).all()
        bounds = np.stack((np.minimum(path[:-1], path[1:]), np.maximum(path[:-1], path[1:])), axis=1)
        boxes.append((entry["path"], bounds))
    telemetry = auth["telemetry"] + auth["newest_telemetry"] + auth["new_telemetry"]
    for entry in telemetry:
        boxes.append((entry["path"], np.asarray(grid.telemetry_boxes(entry, guard, audit))))
    for entry in auth["west_exclusions"]:
        boxes.append((entry["path"], np.asarray(prior.apron.diagonal.west_exclusion(entry, guard, audit))))
    for entry in auth["southwest_addition"]:
        boxes.append((entry["path"], np.asarray(prior.access.telemetry_boxes(entry, guard, audit))))
    source = core.read(core.ROOT / auth["updated_registry"][role])["archive_registry"]
    assert len(boxes) == 58 and len(source["routes"]) == 62
    for entry in source["routes"][58:60]:
        boxes.append((entry["path"], space.east_failure_boxes(entry, source["new_closed_root"], guard, audit)))
    for row in source["routes"][60:]:
        entry = dict(row, root=auth["south_closed_root"], physics=source["south_closed_root"]["cap"], flags=[0, 0, 1, 0])
        boxes.append((entry["path"], np.asarray(grid.telemetry_boxes(entry, guard, audit))))
    known = {item["path"]: item for item in source["routes"]}
    assert len(known) == len(boxes) == 62 and set(known) == {path for path, _ in boxes}
    labels = [dict(known[path], coverage_boxes=len(group)) for path, group in boxes]
    return labels, [group for _, group in boxes]


def witness(lo, hi, groups, audit):
    lower = reuse.space.prior.access.screen.prior.lower
    minima = []
    for group in groups:
        if audit:
            distances = [math.hypot(max(a[0]-hi[0], lo[0]-b[0], 0.), max(a[1]-hi[1], lo[1]-b[1], 0.))
                         for a, b in group]
            i = min(range(len(distances)), key=distances.__getitem__)
        else:
            deltas = np.maximum(np.maximum(group[:, 0] - hi, lo - group[:, 1]), 0.)
            distances = np.hypot(*deltas.T)
            i = int(distances.argmin())
        minima.append((lower(distances[i]), i))
    index = min(range(len(minima)), key=lambda i: minima[i][0])
    margin, box = minima[index]
    tied = sum(item[0] == margin for item in minima)
    return [margin, index, box, tied]


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN / role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(status["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    assert auth["goal_origin"] == ORIGIN.tolist() and auth["grid_shape"] == list(SIZE)
    assert auth["span_m"] == SPAN and auth["cell_m"] == CELL and auth["heading_rad"] == 0.
    boxes, starts, goals, west_lo, west_hi = reuse.sources(auth, role, guard, audit)
    labels, groups = route_groups(auth, role, guard, audit)
    np.testing.assert_array_equal(np.concatenate(groups), boxes)
    assert len(boxes) == 14212 and sum(row["exclusion_only"] for row in labels) == 7
    body_lo, body_hi = -west_hi, -west_lo
    assert len(body_lo) == len(body_hi) == 26
    field_lo, field_hi = np.asarray(auth["field_box"])
    obstacles = core.read(core.ROOT / auth["geometry"][role])["obstacles"]
    assert len(obstacles) == 21
    prior = reuse.space.prior
    gap, distance, lower = prior.apron.straight.gap, prior.rect_gap, prior.access.screen.prior.lower
    rows, admitted, original_body_admitted = [], [], []
    for i, j in np.ndindex(SIZE):
        guard()
        lo = ORIGIN + CELL * np.array([i, j])
        hi = lo + CELL
        start_lo, start_hi = lo - [SPAN, 0.], hi - [SPAN, 0.]
        early_lo, late_hi = start_lo + [.15, 0.], hi - [.65, 0.]
        early = witness(early_lo, hi - [1.30, 0.], groups, audit)
        late = witness(lo - [1.30, 0.], late_hi, groups, audit)
        whole = witness(start_lo, hi, groups, audit)
        critical = min(early[0], late[0])
        swept_lo = np.vstack((body_lo + start_lo, body_lo + lo - [1.30, .18]))
        swept_hi = np.vstack((body_hi + hi, body_hi + hi + [1., .18]))
        margins = dict(critical=critical, full=whole[0],
                       start=lower(distance(start_lo, start_hi, starts, audit)),
                       goal=lower(distance(lo, hi, goals, audit)),
                       field=lower(min((swept_lo-field_lo).min(), (field_hi-swept_hi).min())),
                       original_body=gap(swept_lo, swept_hi, obstacles, audit),
                       original_reference=gap(start_lo[None, :], hi[None, :], obstacles, audit),
                       original_target=gap(lo[None, :], hi[None, :], obstacles, audit))
        gates = dict(critical=critical >= .65, start=margins["start"] >= .65,
                     goal=margins["goal"] >= .65, field=margins["field"] >= .30)
        original_ok = (margins["original_body"] > 0. and margins["original_reference"] >= .30
                       and margins["original_target"] >= .50)
        if all(gates.values()):
            admitted.append((i, j))
            if original_ok:
                original_body_admitted.append((i, j))
        rows.append(dict(cell=[i, j], lower=lo.tolist(), upper=hi.tolist(), margins_m=margins,
                         witnesses=dict(early=early, late=late, full=whole),
                         failed=[name for name, passed in gates.items() if not passed],
                         original_obstacles_pass=original_ok))
    components = prior.apron.diagonal.grid.tiles.regions(admitted)
    for part in components:
        cells = np.asarray(part["cells"])
        part["lower_corner_m"] = (ORIGIN + CELL * cells.min(axis=0)).tolist()
        part["upper_corner_m"] = (ORIGIN + CELL * (1 + cells.max(axis=0))).tolist()
    guard()
    return dict(state="STAGE_NORTHWEST_INNER_EASTBOUND_ROUTE_ATTRIBUTION_AUDITED",
                source_routes=62, exclusion_only=7, route_boxes=len(boxes), route_index=labels,
                witnesses_columns=["margin_m", "route_index", "coverage_box_index", "tied_routes"],
                cells=rows, spatial_cells=len(admitted), unchanged_layout_cells=original_body_admitted,
                components=components, native_initializations=0, native=0, native_physics_steps=0,
                model_calls=0, optimizer_steps=0, sampling_calls=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
