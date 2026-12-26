"""Build continuous clearance bounds for Stage's offline training-source screening."""

from collections import deque
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_north_interior_left_arc as prior

runner, core = prior.runner, prior.core
DOC = runner.DOC.with_name("training_space_separation")
RUN = runner.RUN.with_name(DOC.name)
CELL_METRES = .5
CELL_RADIUS = math.hypot(CELL_METRES / 2, CELL_METRES / 2)


def segment_distances(point, begins, ends, edge, length2, audit):
    offset = point - begins
    dot = np.einsum("ij,ij->i", offset, edge)
    if not audit:
        ratio = np.divide(dot, length2, out=np.zeros_like(dot), where=length2 > 0)
        projection = np.clip(ratio, 0, 1)[:, None] * edge
        return np.linalg.norm(offset - projection, axis=1)
    distances = np.linalg.norm(offset, axis=1)
    beyond = (dot >= length2) & (length2 > 0)
    distances[beyond] = np.linalg.norm((point - ends)[beyond], axis=1)
    interior = (dot > 0) & (dot < length2)
    x, y = offset[interior].T
    dx, dy = edge[interior].T
    distances[interior] = abs(x*dy - y*dx) / np.sqrt(length2[interior])
    return distances


def lower(distance):
    return math.floor((distance - CELL_RADIUS - 1e-6) * 1e6) / 1e6


def regions(available):
    remaining = set(available)
    groups = []
    while remaining:
        first = min(remaining)
        remaining.remove(first)
        queue = deque([first])
        group = []
        while queue:
            x, y = queue.popleft()
            group.append((x, y))
            for cell in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if cell in remaining:
                    remaining.remove(cell)
                    queue.append(cell)
        cells = sorted(group)
        vectors = np.asarray(cells)
        groups.append(dict(cells=cells, count=len(cells),
                           lower_corner_m=(vectors.min(axis=0)*CELL_METRES-7).tolist(),
                           upper_corner_m=((vectors.max(axis=0)+1)*CELL_METRES-7).tolist()))
    return sorted(groups, key=lambda row: (-row["count"], row["cells"][0]))


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    tracks = []
    for record in auth["prior_paths"]:
        guard()
        track = prior.route(record, audit)
        assert len(track) >= 2 and np.isfinite(track).all()
        tracks.append(track)
    assert len(tracks) == 38
    begins = np.concatenate([track[:-1] for track in tracks])
    ends = np.concatenate([track[1:] for track in tracks])
    edge = ends - begins
    length2 = np.einsum("ij,ij->i", edge, edge)
    atlas = core.read(core.ROOT / auth["geometry"][role])
    obstacles = atlas["obstacles"]
    assert len(obstacles) == 21
    point_gap = prior.occupied.scalar_clearance if audit else prior.occupied.clearance
    solids = [{name: shape} for name, shape in obstacles.items()]

    rows, available = [], []
    for x in range(28):
        guard()
        for y in range(28):
            point = (np.asarray([x, y]) + .5) * CELL_METRES - 7.
            d_route = lower(float(segment_distances(point, begins, ends, edge, length2, audit).min()))
            d_obstacle = lower(min(point_gap(point, row) for row in solids))
            d_boundary = lower(7. - float(max(abs(point))))
            if d_route >= .80 and min(d_obstacle, d_boundary) >= .45:
                available.append((x, y))
            rows.append([x, y, d_route, d_obstacle, d_boundary])
    groups = regions(available)
    guard()
    return dict(state="STAGE_TRAINING_SPACE_SEPARATION_AUDITED",
                cell_layout=["x_index", "y_index", "route_lower_m", "obstacle_lower_m", "boundary_lower_m"],
                tracks=len(tracks), segments=len(begins), region_count=len(groups),
                qualifying_tiles=len(available), large_regions=[item for item in groups if item["count"] >= 8],
                small_region_sizes=[item["count"] for item in groups if item["count"] < 8],
                cells=rows, native_initializations=0, native=0, native_physics_steps=0,
                model_calls=0, sampling_calls=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
