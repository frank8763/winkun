"""Resolve archived west-flank intersections with the twenty closed Stage cells."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_west_outer_eastbound_end_preparation as parent
from memory_weighted_northwest_lineage_screen import read_route
from memory_weighted_parallel_stage_pause import pause_on_overlap
from memory_weighted_training_space_separation import segment_distances


runner, core = parent.runner, parent.core
DOC = parent.DOC.with_name("west_outer_flank_crossing")
RUN = parent.RUN.with_name(DOC.name)


def clip(lo, hi, starts, ends, audit):
    """Return the shared parameter interval of each segment and closed box."""
    if audit:
        intervals = []
        for start, end in zip(starts, ends, strict=True):
            limits = [0., 1.]
            for a, b, left, right in zip(start, end, lo, hi, strict=True):
                if a == b:
                    if not left <= a <= right:
                        limits = [1., 0.]
                        break
                    continue
                if a < b:
                    entry, exit_ = (left-a)/(b-a), (right-a)/(b-a)
                else:
                    entry, exit_ = (right-a)/(b-a), (left-a)/(b-a)
                limits = [max(limits[0], entry), min(limits[1], exit_)]
            intervals.append(limits)
        return np.asarray(intervals)
    edges = ends - starts
    moving = edges != 0.
    left = np.divide(lo-starts, edges, where=moving, out=np.zeros_like(edges))
    right = np.divide(hi-starts, edges, where=moving, out=np.ones_like(edges))
    lower = np.maximum(np.minimum(left, right).max(axis=1), 0.)
    upper = np.minimum(np.maximum(left, right).min(axis=1), 1.)
    outside = np.any(~moving & ((starts < lo) | (starts > hi)), axis=1)
    return np.column_stack((lower, np.where(outside, -1., upper)))


def measures(lo, hi, path, audit):
    begins, ends = path[:-1], path[1:]
    box_lo = np.minimum(begins, ends)
    box_hi = np.maximum(begins, ends)
    boxes = np.flatnonzero(((box_hi >= lo) & (box_lo <= hi)).all(axis=1))
    clipped = clip(lo, hi, begins, ends, audit)
    segments = np.flatnonzero(clipped[:, 0] <= clipped[:, 1])
    points = np.flatnonzero(((path >= lo) & (path <= hi)).all(axis=1))
    assert set(segments).issubset(boxes)
    edges = ends - begins
    length2 = np.einsum("ij,ij->i", edges, edges)
    corners = ((lo[0], lo[1]), (lo[0], hi[1]), (hi[0], lo[1]), (hi[0], hi[1]))
    endpoint_d = np.linalg.norm(np.maximum(np.maximum(lo-path, path-hi), 0.), axis=1)
    distance = 0. if len(segments) else min(float(endpoint_d.min()), *(
        float(segment_distances(np.asarray(c), begins, ends, edges, length2, audit).min()) for c in corners))
    return dict(box_overlap_segments=boxes.tolist(), intersecting_segments=segments.tolist(),
                archived_points_inside=points.tolist(), box_only_segments=np.setdiff1d(boxes, segments).tolist(),
                polyline_distance_m=round(distance, 8),
                polyline_distance_lower_m=math.floor((distance-1e-6)*1e6)/1e6)


def y_coverage(lo, hi, path, audit):
    starts, ends = path[:-1], path[1:]
    intervals = clip(lo, hi, starts, ends, audit)
    merged = []
    spans = []
    for i, (a, b) in enumerate(intervals):
        if a > b:
            continue
        p, q = starts[i, 1], ends[i, 1]
        y0, y1 = sorted((p if a == 0. else p+a*(q-p), q if b == 1. else p+b*(q-p)))
        spans.append((max(lo[1], y0), min(hi[1], y1)))
    epsilon = 1e-10
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1]+epsilon:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return dict(y_intervals_m=np.round(merged, 8).tolist(),
                spans_band=bool(len(merged) == 1 and merged[0][0] <= lo[1]+epsilon
                                and merged[0][1] >= hi[1]-epsilon),
                x_window_m=[round(lo[0], 8), round(hi[0], 8)])


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN / role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(status["roles_deadline_epoch"]-4, audit=True)
    audit = role == "audit"
    fixed = core.read(core.ROOT / auth["parent_result"][role])
    assert fixed["source_routes"] == 64 and fixed["exclusion_only"] == 7
    assert fixed["spatial_cells"] == 0 and fixed["grid_shape"] == [4, 5]
    assert [row["weight"] for row in auth["records"]] == [0, 1]
    tracks = {}
    for entry in auth["records"]:
        guard()
        assert entry["root"] == "train_endpoint_west_flank" and entry["flags"] == [0, 1, 0]
        label = "T501" if entry["weight"] == 0 else "T786"
        path = read_route(entry)
        assert np.isfinite(path).all() and 2 <= len(path) <= auth["max_points_per_role_per_arm"]
        tracks[label] = path
    cells = []
    for row in fixed["cells"]:
        guard()
        lo, hi = (np.asarray(row[key]) for key in ("lower", "upper"))
        early_lo, early_hi = lo-[2.75, 0.], hi-[1.30, 0.]
        actual_limit = fixed["route_index"][row["witnesses"]["early"][1]]["path"]
        assert actual_limit == auth["records"][0]["path"]
        comparison = {name: measures(early_lo, early_hi, route, audit)
                      for name, route in tracks.items()}
        cells.append(dict(cell=row["cell"], early_envelope_m=[early_lo.tolist(), early_hi.tolist()],
                          primary_coverage_box=row["witnesses"]["early"][2], arms=comparison))
    assert len(cells) == auth["max_cells"] == 20
    band = auth["candidate_y_band"]
    columns = []
    for i in range(4):
        row = next(r for r in cells if r["cell"] == [i, 0])
        outer_lo, outer_hi = (p[0] for p in row["early_envelope_m"])
        windows = dict(cell_envelope=[outer_lo, outer_hi],
                       common_to_cell_translations=[outer_lo+.25, outer_hi-.25])
        per_arm = {name: {key: y_coverage(np.array([a, band[0]]), np.array([b, band[1]]), path, audit)
                          for key, (a, b) in windows.items()} for name, path in tracks.items()}
        columns.append(dict(column=i, arms=per_arm))
    guard()
    return dict(state="STAGE_WEST_OUTER_FLANK_CROSSING_AUDITED", source_routes=64, exclusion_only=7,
                archived_points={name: len(path) for name, path in tracks.items()},
                waypoint_source=False, spatial_gate_m=.65, cells=cells, band_columns=columns,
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
