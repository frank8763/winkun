"""Compare fixed target reapproach events in eight admitted Stage archives."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from memory_weighted_parallel_stage_pause import pause_on_overlap
import memory_weighted_vehicle_envelope as runner

core = runner.core
DOC = runner.DOC.with_name("goal_reapproach_archive_screen")
RUN = runner.RUN.with_name(DOC.name)


def vector_events(distance, delta):
    entry = np.flatnonzero(distance <= 1.30)
    near = np.flatnonzero(distance <= .65)
    events = dict(entry=int(entry[0]) if len(entry) else None,
                  near=int(near[0]) if len(near) else None,
                  departure=None, reshrink=None, return_to_minimum=None)
    if not len(entry):
        return events
    start = int(entry[0])
    running_min = np.minimum.accumulate(distance[start:])
    local_departure = np.flatnonzero(distance[start:] - running_min >= delta)
    if not len(local_departure):
        return events
    first = start + int(local_departure[0])
    events["departure"] = first
    for name, target in (("reshrink", distance[first]-delta),
                         ("return_to_minimum", running_min[local_departure[0]])):
        later = np.flatnonzero(distance[first+1:] <= target)
        events[name] = first+1+int(later[0]) if len(later) else None
    return events


def scalar_events(distance, delta):
    events = dict(entry=None, near=None, departure=None, reshrink=None, return_to_minimum=None)
    best = math.inf
    away = None
    for index, value in enumerate(distance):
        if events["near"] is None and value <= .65:
            events["near"] = index
        if events["entry"] is None:
            if value > 1.30:
                continue
            events["entry"] = index
        if away is None:
            best = min(best, value)
            if value-best >= delta:
                events["departure"] = index
                away = value
            continue
        if events["reshrink"] is None and value <= away-delta:
            events["reshrink"] = index
        if events["return_to_minimum"] is None and value <= best:
            events["return_to_minimum"] = index
    return events


def read_arm(root, item, guard, audit, delta):
    guard()
    records = np.fromfile(core.ROOT / item["path"], dtype="<f8").reshape(-1, 20)
    assert len(records) == item["steps"] and np.isfinite(records).all()
    steps = np.arange(1, len(records)+1)
    assert np.array_equal(records[:, 0], steps)
    np.testing.assert_allclose(records[:, 1], steps*.002, rtol=0., atol=1e-8)
    assert not records[:-1, 16:].any() and records[-1, 16:].tolist() == item["flags"]
    positions = np.vstack((root["start"], records[:, 2:4]))
    if item["outcome"] == "boundary":
        assert (positions[:-1, 1] >= root["field_xy_m"]["lower"][1]).all()
        assert positions[-1, 1] < root["field_xy_m"]["lower"][1]
    offsets = positions - root["goal"]
    if audit:
        distance = np.array([math.hypot(x, y) for x, y in offsets])
        events = scalar_events(distance, delta)
        nearest = min(range(len(distance)), key=distance.__getitem__)
    else:
        distance = np.hypot(offsets[:, 0], offsets[:, 1])
        events = vector_events(distance, delta)
        nearest = int(distance.argmin())
    event_rows = {key: None if index is None else dict(step=index, distance_m=round(float(distance[index]), 6))
                  for key, index in events.items()}
    departure = events["departure"]
    best_later = None if departure is None or departure+1 == len(distance) else round(float(distance[departure+1:].min()), 6)
    guard()
    return dict(branch=item["branch"], outcome=item["outcome"], steps=len(records), events=event_rows,
                nearest_step=nearest, nearest_m=round(float(distance[nearest]), 6),
                closest_after_departure_m=best_later, final_m=round(float(distance[-1]), 6))


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN / role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(progress["roles_deadline_epoch"]-4, audit=True)
    rows = []
    for group in auth["groups"]:
        root = core.read(core.ROOT / group["root"])
        assert root["split"] == "training_only" and root["id"] == group["id"]
        rows.append(dict(id=root["id"], arms=[read_arm(root, row, guard, role == "audit", auth["departure_m"])
                                             for row in group["arms"]]))
    assert sum(row["steps"] for group in rows for row in group["arms"]) == auth["archive_steps"]
    return dict(state="STAGE_GOAL_REAPPROACH_ARCHIVE_SCREEN_AUDITED", groups=rows,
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
