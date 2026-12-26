"""Check the locked north-central cells against their archived late tracks."""

import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_west_outer_flank_crossing as crossing
from memory_weighted_parallel_stage_pause import pause_on_overlap


runner, core = crossing.runner, crossing.core
DOC = crossing.DOC.with_name("north_central_late_route_readback")
RUN = crossing.RUN.with_name(DOC.name)
PAD = 2e-6


def witness(points, indices, x_limits, index_field):
    distances = np.abs(points[:, :1] - x_limits).max(axis=1)
    best = int(distances.argmin())
    return {
        index_field: int(indices[best]),
        "xy_m": np.round(points[best], 10).tolist(),
        "upper_m": round(float(distances[best]) + PAD, 10),
    }


def compare(lo, hi, path, audit):
    # Every translation has a vertical late segment at an x in this interval.
    # The y range is common to all translations, with an inward rounding pad.
    y_lo, y_hi = hi[1] + .65, lo[1] + 1.30
    x_limits = np.array([lo[0], hi[0]])
    first, last = path[:-1], path[1:]
    left = np.array([path[:, 0].min(), y_lo + PAD])
    right = np.array([path[:, 0].max(), y_hi - PAD])
    samples = np.flatnonzero((path[:, 1] >= left[1]) & (path[:, 1] <= right[1]))
    sample = witness(path[samples], samples, x_limits, "sample_index") if samples.size else None

    fractions = crossing.clip(left, right, first, last, audit)
    segments = np.flatnonzero(fractions[:, 0] <= fractions[:, 1])
    chord = None
    if segments.size:
        starts, edges = first[segments], last[segments] - first[segments]
        middle = float(x_limits.mean())
        t = np.divide(middle - starts[:, 0], edges[:, 0], where=edges[:, 0] != 0.,
                      out=np.zeros(segments.size))
        a, b = fractions[segments].T
        points = starts + np.clip(t, a, b)[:, None] * edges
        assert np.all((points[:, 1] > y_lo) & (points[:, 1] < y_hi))
        chord = witness(points, segments, x_limits, "segment_index")

    result = "coverage_only"
    if sample and sample["upper_m"] < .65:
        result = "archived_sample"
    elif chord and chord["upper_m"] < .65:
        result = "adjacent_chord"
    return dict(common_y_m=[round(y_lo, 10), round(y_hi, 10)],
                sample_count=int(samples.size), chord_count=int(segments.size),
                sample_witness=sample, chord_witness=chord, exclusion=result)


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN / role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(status["roles_deadline_epoch"] - 4, audit=True)
    fixed = core.read(core.ROOT / auth["parent_result"][role])
    assert fixed["source_routes"] == 64 and fixed["route_boxes"] == 14389
    assert fixed["spatial_cells"] == 0 and fixed["grid_shape"] == [5, 5]
    assert len(fixed["cells"]) == auth["max_cells"] == 25
    tracks = {}
    for record in auth["records"]:
        guard()
        assert record["weight"] == 0 and record["flags"] in ([0, 1, 0], [0, 0, 1])
        path = crossing.read_route(record)
        assert np.isfinite(path).all() and 2 <= len(path) <= auth["max_points_per_role_per_arm"]
        tracks[record["path"]] = path

    counts = dict.fromkeys(tracks, 0)
    rows = []
    for cell in fixed["cells"]:
        guard()
        assert "late" in cell["exclusion_witnesses"]
        lo, hi = (np.asarray(cell[key]) for key in ("lower", "upper"))
        box = cell["witnesses"]["late"]
        source = fixed["route_index"][box[1]]["path"]
        counts[source] += 1
        details = compare(lo, hi, tracks[source], audit=role == "audit")
        rows.append(dict(cell=cell["cell"], target_box_m=[lo.tolist(), hi.tolist()],
                         limiting_archive=source, coverage_box_index=box[2],
                         coverage_upper_m=cell["upper_bounds_m"]["late"], **details))
    assert counts == auth["source_cells"]
    guard()
    return dict(state="STAGE_NORTH_CENTRAL_LATE_ROUTE_READBACK_AUDITED",
                cells=rows, source_cells=counts,
                archived_points={name: len(path) for name, path in tracks.items()},
                pad_m=PAD, spatial_gate_m=.65, native_initializations=0, native=0,
                native_physics_steps=0, model_calls=0, optimizer_steps=0, sampling_calls=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
