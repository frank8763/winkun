"""Certify separation failures against recorded points in two fixed access segments."""

import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_vehicle_envelope as runner
from memory_weighted_parallel_stage_pause import pause_on_overlap

core = runner.core
DOC = runner.DOC.with_name("south_outer_route_sample_witness")
RUN = runner.RUN.with_name(DOC.name)
SEGMENTS = {"early": (1.30, 2.75), "late": (.65, 1.30)}


def read_points(record, limit):
    source = core.ROOT / record["path"]
    assert runner.front.sync.file_sha(source) == record["sha256"]
    if record["method"] == "decision_polyline":
        with np.load(source, allow_pickle=False) as episode:
            poses, following = episode["poses"], episode["next_poses"]
            assert np.array_equal(poses[1:, :2], following[:-1, :2])
            points = np.vstack((poses[0, :2], following[:, :2]))
    else:
        assert record["method"] == "physics_box"
        rows = np.fromfile(source, dtype="<f8").reshape(-1, 20)
        np.testing.assert_array_equal(rows[:, 0], np.arange(1, len(rows) + 1))
        points = rows[:, 2:4]
    assert 0 < len(points) <= limit and np.isfinite(points).all()
    return points.astype(np.float64, copy=False)


def find_witness(points, lower, upper, along, audit):
    x, y = points.T
    near, far = along
    if audit:
        distances = []
        for gx in (lower[0], upper[0]):
            projected = np.clip(x, gx + near, gx + far)
            for gy in (lower[1], upper[1]):
                distances.append(np.hypot(x - projected, y - gy))
        bound = np.maximum.reduce(distances)
    else:
        dx = np.maximum.reduce((upper[0] + near - x, x - lower[0] - far, np.zeros_like(x)))
        dy = np.maximum(np.abs(y - lower[1]), np.abs(y - upper[1]))
        bound = np.hypot(dx, dy)
    micrometres = np.ceil(bound * 1e6 + 2).astype(np.int64)
    i = int(micrometres.argmin())
    best = int(micrometres[i])
    return dict(zero_based_index=i, xy_m=points[i].tolist(), upper_um=best, confirmed=best < 650000)


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    worker = RUN / role
    worker.mkdir()
    os.chdir(worker)
    guard = runner.front.make_guard(status["roles_deadline_epoch"] - 4, audit=True)
    table = core.read(core.ROOT / auth["parent_result"][role])
    cells, sources = table["cells"], table["route_index"]
    assert len(cells) == 25 and table["source_routes"] == 64 and table["spatial_cells"] == 0
    assert table["target_origin_m"] == [-3.75, -8.5] and table["grid_shape"] == [5, 5]
    tracks = {}
    for index in auth["source_indices"]:
        guard()
        source = sources[index]
        assert source["sha256"] == auth["inputs_sha256"][source["path"]]
        tracks[index] = read_points(source, auth["max_samples_per_source"])
    assert set(tracks) == {c["witnesses"][part][1] for c in cells for part in SEGMENTS}
    results = []
    for cell in cells:
        guard()
        parts = {}
        for part, segment in SEGMENTS.items():
            route = cell["witnesses"][part][1]
            result = find_witness(tracks[route], cell["lower"], cell["upper"], segment, role == "audit")
            parts[part] = dict(route_index=route, exclusion_only=sources[route]["exclusion_only"], **result)
        results.append(dict(cell=cell["cell"], **parts))
    guard()
    return dict(state="STAGE_SOUTH_OUTER_ROUTE_SAMPLE_WITNESSES", cells=results,
                sources=[dict(index=i, samples=len(track), **sources[i]) for i, track in tracks.items()],
                native_initializations=0, native=0, native_physics_steps=0,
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
            core.write(RUN / f"{role}_result.json", solve(auth, role))
