"""Read back fixed Stage route distances from the two admitted physics archives."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_north_band_route_screen as screen


runner, core = screen.runner, screen.core
DOC = runner.DOC.with_name("northeast_release_route_bound_readback")
RUN = runner.RUN.with_name(DOC.name)
TIE_M = 1e-9


def endpoint_distances(path, left, right, y):
    start, end = path[:-1], path[1:]
    edge = end-start
    length2 = np.sum(edge*edge, axis=1)
    d = [screen.tiles.segment_distances(np.array([x, y]), start, end, edge, length2, False)
         for x in (left, right)]
    for points in (start, end):
        x_offset = points[:, 0]-np.clip(points[:, 0], left, right)
        d.append(np.hypot(x_offset, points[:, 1]-y))
    result = np.minimum.reduce(d)
    dy = edge[:, 1]
    t = np.divide(y-start[:, 1], dy, out=np.full_like(dy, -1.), where=dy != 0.)
    x = start[:, 0]+t*edge[:, 0]
    result[(t >= 0.) & (t <= 1.) & (x >= left) & (x <= right)] = 0.
    return result


def piece_distance(start, end, left, right, y):
    x0, y0 = start
    dx, dy = end[0]-x0, end[1]-y0
    bounds = [0., 1.]
    if dx:
        bounds.extend(t for x in (left, right) if 0. < (t := (x-x0)/dx) < 1.)
    bounds.sort()
    best = math.inf
    for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
        middle = x0+dx*((lo+hi)/2)
        if middle < left:
            offset, slope = x0-left, dx
        elif middle > right:
            offset, slope = x0-right, dx
        else:
            offset, slope = 0., 0.
        denom = slope*slope+dy*dy
        t = -(offset*slope+(y0-y)*dy)/denom if denom else lo
        t = min(max(t, lo), hi)
        best = min(best, math.hypot(offset+t*slope, (y0-y)+t*dy))
    return best


def tie_ranges(values, spacing, end):
    indices = np.flatnonzero(values <= values.min()+TIE_M)
    groups = np.split(indices, np.flatnonzero(np.diff(indices) != 1)+1)
    return [[int(group[0])*spacing, min((int(group[-1])+1)*spacing, end)] for group in groups]


def measure(start, goal, path, boxes, archived, guard, audit):
    samples = np.linspace(start, goal, 65)
    pad = float(abs(samples[1, 0]-samples[0, 0])/2)
    left, right = sorted((float(start[0]), float(goal[0])))
    y = float(start[1])
    assert left < right and y == goal[1]
    lower, upper = boxes
    sampled = min(screen.box_distance(point, boxes, audit) for point in samples)
    certified = round(sampled-pad, 8)
    assert certified == archived, (certified, archived)
    if audit:
        box_d = np.array([math.hypot(max(a-right, left-b, 0.), max(c-y, y-d, 0.))
                          for (a, c), (b, d) in zip(lower, upper, strict=True)])
        distances = []
        for block in range(0, len(path)-1, 1000):
            guard()
            stop = min(block+1000, len(path)-1)
            distances.extend(piece_distance(p, q, left, right, y)
                             for p, q in zip(path[block:stop], path[block+1:stop+1], strict=True))
        poly_d = np.asarray(distances)
    else:
        dx = np.maximum(np.maximum(lower[:, 0]-right, left-upper[:, 0]), 0.)
        dy = np.maximum(np.maximum(lower[:, 1]-y, y-upper[:, 1]), 0.)
        box_d = np.hypot(dx, dy)
        poly_d = endpoint_distances(path, left, right, y)
    min_box, min_poly = float(box_d.min()), float(poly_d.min())
    assert min_box <= min_poly+TIE_M and min_box <= sampled+TIE_M
    assert certified <= min_box+TIE_M+5e-9
    steps = len(path)-1
    return dict(archived_lower_m=certified, sampled_box_distance_m=round(sampled, 8),
                sample_pad_m=round(pad, 8), continuous_box_distance_m=round(min_box, 8),
                polyline_distance_m=round(min_poly, 8), box_gap_to_polyline_m=round(min_poly-min_box, 8),
                box_min_step_ranges=tie_ranges(box_d, 100, steps),
                polyline_min_step_ranges=tie_ranges(poly_d, 1, steps))


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    worker = RUN / role
    worker.mkdir()
    os.chdir(worker)
    guard = runner.front.make_guard(progress["roles_deadline_epoch"]-4, audit=True)
    audit = role == "audit"
    root = core.read(core.ROOT / auth["witness_root"])
    witness = core.read(core.ROOT / auth["witness_results"][role])
    assert not witness["static_qualified"] and witness["root"] == root["id"] and not witness["gates"]["route"]
    start, goal = (np.asarray(root[key]) for key in ("start", "goal"))
    assert root["split"] == "training_only" and root["start_yaw_rad"] == math.pi
    assert start[1] == goal[1] and start[0] > goal[0]
    archived = {row["source"]: row for row in witness["routes"]}
    by_arm = {}
    for key, source in auth["arms"].items():
        guard()
        reset = core.read(core.ROOT / source["root"])
        assert reset["split"] == "training_only" and reset["id"] == "train_northeast_two_post_inward_turn"
        raw = np.fromfile(core.ROOT/source["path"], dtype="<f8").reshape(-1,20)
        assert len(raw) == source["physics"] and np.isfinite(raw).all()
        assert np.array_equal(raw[:, 0], np.arange(1, len(raw)+1))
        assert not raw[:-1, 16:].any() and raw[-1, 16:].tolist() == source["flags"]
        path = np.vstack((reset["start"], raw[:, 2:4]))
        boxes = []
        for step in range(0, len(raw), 100):
            guard()
            section = path[step:step+101]
            if audit:
                x, y = section.T
                boxes.append(((min(x),min(y)),(max(x),max(y))))
            else:
                boxes.append((section.min(axis=0),section.max(axis=0)))
        bounds = np.asarray(boxes).transpose(1,0,2)
        record = archived[source["path"]]
        by_arm[key] = dict(
            outcome=source["outcome"], source_physics=source["physics"], box_count=len(boxes),
            critical=measure(start-[.15,0.], goal+[.65,0.], path, bounds, record["critical_m"], guard, audit),
            whole=measure(start, goal, path, bounds, record["whole_m"], guard, audit),
        )
    guard()
    assert sum(arm["source_physics"] for arm in by_arm.values()) == 64739
    return dict(state="STAGE_NORTHEAST_RELEASE_ROUTE_BOUND_READBACK_AUDITED",
                witness=root["id"], original_static_verdict="CLOSED_ROUTE_GATE",
                tie_distance_m=TIE_M, arms=by_arm, native_initializations=0, native=0,
                native_physics_steps=0, model_calls=0, sampling_calls=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN / f"{role}_result.json", solve(auth, role))
