"""Prepare an independent Stage training source using archived route exclusion."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_extension_alternating_cylinders as east
import memory_weighted_training_space_separation as tiles

core, runner = tiles.core, tiles.runner
DOC = runner.DOC.with_name("north_band_route_screen")
RUN = runner.RUN.with_name(DOC.name)


def telemetry_boxes(source, guard, audit):
    rows = np.fromfile(core.ROOT / source["path"], dtype="<f8").reshape(-1, 20)
    assert len(rows) == source["physics"] and np.isfinite(rows).all()
    assert np.array_equal(rows[:, 0], np.arange(1, len(rows) + 1))
    assert not rows[:-1, 16:].any() and rows[-1, 16:].tolist() == source["flags"]
    root = core.read(core.ROOT / source["root"])
    assert root["split"] == "training_only"
    if source["outcome"] == "boundary":
        assert np.all(rows[:-1, 3] >= -9) and rows[-1, 3] < -9
    points = np.vstack((root["start"], rows[:, 2:4]))
    boxes = []
    for first in range(0, len(rows), 100):
        guard()
        section = points[first:first + 101]
        if audit:
            x, y = section.T
            boxes.append(((min(x), min(y)), (max(x), max(y))))
        else:
            boxes.append((section.min(axis=0), section.max(axis=0)))
    return boxes


def box_distance(point, bounds, audit):
    lo, hi = bounds
    if audit:
        dx = np.maximum(lo[:, 0] - point[0], np.maximum(point[0] - hi[:, 0], 0.))
        dy = np.maximum(lo[:, 1] - point[1], np.maximum(point[1] - hi[:, 1], 0.))
        return float(np.hypot(dx, dy).min())
    delta = np.maximum(np.maximum(lo - point, point - hi), 0.)
    return float(np.linalg.norm(delta, axis=1).min())


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    worker = RUN / role
    worker.mkdir()
    os.chdir(worker)
    audit = role == "audit"

    paths = []
    for record in auth["prior_paths"]:
        guard()
        paths.append(tiles.prior.route(record, audit))
    for record in auth["extended_records"]:
        guard()
        data = east.visibility.record(record, record["identity"]["scene_sha256"], guard)
        paths.append(np.vstack((data["poses"][0, :2], data["next_poses"][:, :2])))
    assert len(paths) == 42 and all(len(path) > 1 and np.isfinite(path).all() for path in paths)
    begins = np.concatenate([path[:-1] for path in paths])
    ends = np.concatenate([path[1:] for path in paths])
    edge = ends - begins
    length2 = np.sum(edge * edge, axis=1)
    assert [source["outcome"] for source in auth["telemetry"]] == ["timeout"] * 2 + ["boundary"] * 2
    boxes = [box for source in auth["telemetry"] for box in telemetry_boxes(source, guard, audit)]
    bounds = np.asarray(boxes).transpose(1, 0, 2)

    obstacles = core.read(core.ROOT / auth["geometry"][role])["obstacles"]
    assert len(obstacles) == 21
    solids = [{name: shape} for name, shape in obstacles.items()]
    point_gap = tiles.prior.occupied.scalar_clearance if audit else tiles.prior.occupied.clearance

    rows, available = [], []
    for x in range(28):
        guard()
        for y in range(24, 32):
            point = (np.asarray([x, y]) + .5) * tiles.CELL_METRES - 7.
            archived = float(tiles.segment_distances(point, begins, ends, edge, length2, audit).min())
            recent = box_distance(point, bounds, audit)
            route = tiles.lower(min(archived, recent))
            obstacle = tiles.lower(min(point_gap(point, shape) for shape in solids))
            boundary = tiles.lower(min(7 - abs(point[0]), 9 - point[1], 7 + point[1]))
            if route >= .80 and min(obstacle, boundary) >= .45:
                available.append((x, y))
            rows.append([x, y, tiles.lower(archived), tiles.lower(recent), route, obstacle, boundary])
    groups = tiles.regions(available)
    guard()
    return dict(state="STAGE_NORTH_BAND_ROUTE_SCREEN",
                columns=["x", "y", "archived_route_lower_m", "recent_route_lower_m",
                         "all_routes_lower_m", "obstacle_lower_m", "field_lower_m"],
                archives=len(paths), archived_segments=len(begins),
                timeout_telemetry=2, boundary_telemetry=2, telemetry_boxes=len(boxes),
                qualifying_tiles=len(available), outside_original_north=sum(y >= 28 for _, y in available),
                regions=[dict(item, north_extension_tiles=sum(y >= 28 for _, y in item["cells"]))
                         for item in groups],
                cells=rows, native_initializations=0, native=0, native_physics_steps=0,
                model_calls=0, sampling_calls=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN / f"{role}_result.json", solve(auth, role))
