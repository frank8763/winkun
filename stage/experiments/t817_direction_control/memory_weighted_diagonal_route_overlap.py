"""Attribute 27 fixed-route failures to the first overlapping admitted source."""

import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

import memory_weighted_diagonal_terminal_space as diagonal
import memory_weighted_east_extension_alternating_cylinders as east
import memory_weighted_north_band_route_screen as screen

runner, core = diagonal.runner, diagonal.core
DOC = runner.DOC.with_name("diagonal_route_overlap")
RUN = runner.RUN.with_name(DOC.name)


def label(item, index):
    identity = item.get("identity", {})
    return f"{index:02d}:{item.get('root', identity.get('root', item.get('path', 'source')))}"


def route_sources(auth, guard, audit):
    sources = []
    for index, item in enumerate(auth["prior_paths"] + auth["extended_records"]):
        guard()
        if "restore_index" in item:
            data = east.visibility.record(item, item["identity"]["scene_sha256"], guard)
            points = np.vstack((data["poses"][0, :2], data["next_poses"][:, :2]))
        else:
            points = screen.tiles.prior.route(item, audit)
        sources.append(dict(label=label(item, index), kind="trajectory", points=points))
    offset = len(sources)
    for index, item in enumerate(auth["telemetry"] + auth["newest_telemetry"] + auth["new_telemetry"]):
        guard()
        boxes = screen.telemetry_boxes(item, guard, audit)
        sources.append(dict(label=label(item, offset + index), kind="boxes", boxes=boxes))
    offset = len(sources)
    for index, item in enumerate(auth["west_exclusions"]):
        boxes = diagonal.west_exclusion(item, guard, audit)
        sources.append(dict(label=label(item, offset + index), kind="boxes", boxes=boxes))
    assert len(sources) == 56
    return sources


def source_distance(point, source, audit):
    if source["kind"] == "trajectory":
        path = source["points"]
        return float(screen.tiles.segment_distances(
            point, path[:-1], path[1:], np.diff(path, axis=0),
            np.sum(np.diff(path, axis=0) ** 2, axis=1), audit).min())
    values = []
    for lower, upper in source["boxes"]:
        lower, upper = np.asarray(lower), np.asarray(upper)
        if audit:
            dx = max(float(lower[0] - point[0]), float(point[0] - upper[0]), 0.)
            dy = max(float(lower[1] - point[1]), float(point[1] - upper[1]), 0.)
            values.append(float(np.hypot(dx, dy)))
        else:
            delta = np.maximum(np.maximum(lower - point, point - upper), 0.)
            values.append(float(np.linalg.norm(delta)))
    return min(values)


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    worker = RUN / role
    worker.mkdir()
    os.chdir(worker)
    audit = role == "audit"
    guard = runner.front.make_guard(status["roles_deadline_epoch"] - 4, audit=True)
    source_result = core.read(core.ROOT / auth["screen_results"][role])
    fixed = [row for row in source_result["cells"]
             if row[2] < .65 and row[4] >= .30 and row[5] > 0. and
             row[6] >= .50 and row[7] >= .30 and min(row[8:10]) >= .65 and row[10] > .65]
    assert len(fixed) == len(auth["fixed_cells"]) == 27
    assert [row[:2] for row in fixed] == auth["fixed_cells"]
    sources = route_sources(auth, guard, audit)
    rows = []
    for cell in fixed:
        guard()
        goal = np.asarray(cell[:2])
        phases = np.linspace(-diagonal.RESET_BACK + .15, -.65, 13)
        points = goal + phases[:, None] * diagonal.FRAME[0]
        minima = []
        for source in sources:
            distances = [source_distance(point, source, audit) for point in points]
            index = int(np.argmin(distances))
            minima.append((screen.tiles.lower(distances[index]), source["label"], index))
        minima.sort(key=lambda row: (row[0], row[1], row[2]))
        best = minima[0]
        rows.append(dict(goal=cell[:2], route_lower_m=cell[2], first_source=best[1],
                         first_source_lower_m=best[0], first_source_phase_index=best[2],
                         nearest_sources=[dict(source=s, lower_m=v, phase_index=i)
                                          for v, s, i in minima[:5]]))
    guard()
    counts = {}
    for row in rows:
        counts[row["first_source"]] = counts.get(row["first_source"], 0) + 1
    return dict(state="STAGE_DIAGONAL_ROUTE_OVERLAP_AUDITED", fixed_cell_count=len(rows),
                route_count=56, critical_sample_count=13, cells=rows,
                first_source_counts=dict(sorted(counts.items())), source_count=len(sources),
                native_initializations=0, native=0, native_physics_steps=0, model_calls=0,
                sampling_calls=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN / f"{role}_result.json", solve(auth, role))
