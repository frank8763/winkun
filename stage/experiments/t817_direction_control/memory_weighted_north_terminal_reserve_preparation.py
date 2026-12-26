"""Bound fixed-height-plane translations of a westbound terminal witness."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_northwest_apron_inner_box_release_recovery as access
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core = access.runner, access.core
apron = access.screen.apron
DOC = runner.DOC.with_name("north_terminal_reserve_preparation")
RUN = runner.RUN.with_name(DOC.name)


def read_sources(auth, guard, audit):
    grid = apron.diagonal.grid
    boxes = []
    starts = list(auth["known_starts"])
    goals = list(auth["known_goals"])
    for entry in auth["prior_paths"] + auth["extended_records"]:
        guard()
        if "restore_index" in entry:
            archive = grid.east.visibility.record(entry, entry["identity"]["scene_sha256"], guard)
            path = np.vstack((archive["poses"][0, :2], archive["next_poses"][:, :2]))
        else:
            path = grid.tiles.prior.route(entry, audit)
        assert len(path) >= 2 and np.isfinite(path).all()
        boxes.extend(zip(np.minimum(path[:-1], path[1:]), np.maximum(path[:-1], path[1:]), strict=True))
        starts.append(path[0, :2])
        goals.append(entry["identity"]["goal_xy"])
    sources = auth["telemetry"] + auth["newest_telemetry"] + auth["new_telemetry"]
    assert len(boxes) < 20000
    for entry in sources:
        boxes.extend(grid.telemetry_boxes(entry, guard, audit))
    for entry in auth["west_exclusions"]:
        boxes.extend(apron.diagonal.west_exclusion(entry, guard, audit))
    for entry in auth["southwest_addition"]:
        boxes.extend(access.telemetry_boxes(entry, guard, audit))
    for candidate in auth["closed_roots"]:
        data = core.read(core.ROOT / candidate)
        assert data["split"] == "training_only"
        starts.append(data["start"])
        goals.append(data["goal"])
    assert len(auth["prior_paths"])+len(auth["extended_records"])+len(sources)+len(auth["west_exclusions"])+len(auth["southwest_addition"]) == 58
    assert len(boxes) <= 20000 and np.isfinite(boxes).all()
    return np.asarray(boxes), np.asarray(starts), np.asarray(goals)


def rect_gap(lower, upper, boxes, audit):
    if audit:
        x0, y0 = lower
        x1, y1 = upper
        return min(math.hypot(max(a-x1, x0-c, 0.), max(b-y1, y0-d, 0.))
                   for (a, b), (c, d) in boxes)
    delta = np.maximum(np.maximum(boxes[:, 0]-upper, lower-boxes[:, 1]), 0.)
    return float(np.hypot(*delta.T).min())


def field_gap(lo, hi, body, field, distance, audit):
    low, high = field
    minimum, maximum = body
    # Array construction covers the corridor and the entire terminal allowance.
    if audit:
        return min(min(a[0]+lo[0]-1.-low[0], a[1]+lo[1]-.18-low[1],
                       high[0]-b[0]-hi[0]-distance, high[1]-b[1]-hi[1]-.18)
                   for a, b in zip(minimum, maximum, strict=True))
    left = minimum + lo - [1., .18]
    right = maximum + hi + [distance, .18]
    return float(min((left-low).min(), (high-right).min()))


def body_bounds(auth, role, audit):
    atlas, topology, envelope, height = (
        core.read(core.ROOT / auth[field][role]) for field in ("geometry", "topology", "envelope", "height_domain")
    )
    assert atlas["identity"] == topology["identity"] == envelope["identity"] == height["identity"]
    assert height["observed_domain_complete"]
    geoms = {x["id"]: x for x in topology["geometries"]}
    joints = {x["id"]: x for x in topology["joints"]}
    rows = envelope["rows"]
    assert {x["id"] for x in rows} == set(geoms) and len(rows) == len(geoms) == 26
    tilt = apron.straight.geometry.right.tilt_pad
    margin = np.asarray([tilt(geoms[x["id"]], joints, height["domain"]["tilt_deg_max"], audit)
                         for x in rows])[:, None]
    return (-np.asarray([x["upper_m"] for x in rows])-margin,
            -np.asarray([x["lower_m"] for x in rows])+margin)


def solve(auth, role):
    run = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == run["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    folder = RUN / role
    folder.mkdir()
    os.chdir(folder)
    guard = runner.front.make_guard(run["roles_deadline_epoch"]-4, audit=True)
    audit = role == "audit"
    boxes, starts, goals = read_sources(auth, guard, audit)
    body = body_bounds(auth, role, audit)
    span = auth["span_m"]
    translated = np.array([span, 0.])
    initial = np.stack((starts, starts), axis=1)
    terminal = np.stack((goals, goals), axis=1)
    lower_bound = access.screen.prior.lower
    rows = {}
    for x in range(48):
        guard()
        for y in range(4):
            lo = np.asarray([-6.+x/4, 7.+y/4])
            hi = lo+.25
            route = lower_bound(rect_gap(lo+[.65, 0.], hi+[span-.15, 0.], boxes, audit))
            start = lower_bound(rect_gap(lo+translated, hi+translated, initial, audit))
            target = lower_bound(rect_gap(lo, hi, terminal, audit))
            rows[x, y] = [route, start, target]
    result = {}
    regions = apron.diagonal.grid.tiles.regions
    for label, field in auth["field_boxes"].items():
        field = np.asarray(field)
        cells, passing = [], []
        for (x, y), ranges in rows.items():
            if y == 0:
                guard()
            lo = np.asarray([-6.+x/4, 7.+y/4])
            gap = lower_bound(field_gap(lo, lo+.25, body, field, span, audit))
            if gap >= .30 and min(ranges) >= .65:
                passing.append((x, y))
            cells.append([x, y, gap, *ranges])
        components = regions(passing)
        for part in components:
            vertices = np.asarray(part["cells"])
            origin = [-6., 7.]
            part["lower_corner_m"] = (vertices.min(axis=0)/4+origin).tolist()
            part["upper_corner_m"] = ((vertices.max(axis=0)+1)/4+origin).tolist()
        result[label] = dict(qualifying_cells=len(passing), components=components, cells=cells)
    assert sum(len(x["cells"]) for x in result.values()) == 384
    return dict(state="STAGE_NORTH_TERMINAL_RESERVE_PREPARATION_AUDITED", results=result, route_boxes=len(boxes),
                source_routes=58, native_initializations=0, native=0, native_physics_steps=0,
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
