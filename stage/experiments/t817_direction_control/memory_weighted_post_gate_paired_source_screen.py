"""Update the Stage exclusion coverage and audit three closed endpoint pairs."""

import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_south_west_wall_box_post_static as previous
from memory_weighted_independent_region_screen_recovery import DIRECTIONS, lower
from memory_weighted_parallel_stage_pause import pause_on_overlap
from memory_weighted_post_gate_archive_evidence import audit_pairs

runner, core = previous.runner, previous.core
DOC = previous.DOC.with_name("post_gate_paired_source_screen")
RUN = previous.RUN.with_name(DOC.name)


def coverage(auth, role, guard, audit):
    prior = core.ROOT / auth["prior_run"]
    index = core.read(prior / f"{role}_result.json")
    parts = []
    for item in index["coverage"]["chunks"]:
        guard()
        path = prior / role / item["file"]
        assert runner.front.sync.file_sha(path) == item["sha256"]
        part = np.fromfile(path, dtype="<f8").reshape(-1, 2, 2)
        assert len(part) == item["boxes"]
        parts.append(part)
    boxes = np.concatenate(parts)
    assert len(boxes) == 16580 and core.sha(boxes.tobytes()) == index["coverage"]["sha256"]
    groups = list(np.split(boxes, index["coverage"]["group_offsets"][1:-1]))
    assert len(groups) == index["source_routes"] == 76
    source = core.ROOT / auth["arrival_run"]
    root = core.read(core.ROOT / auth["arrival_root"])
    result = core.read(source / f"{role}_result.json")
    assert root["id"] == result["root"] == "train_east_midband_north_post_then_wall_gate"
    assert root["split"] == "training_only"
    additions = []
    for folder, arm in zip(("main", "audit"), result["arms"], strict=True):
        guard()
        path = source / folder / "physics.f64"
        relative = str(path.relative_to(core.ROOT))
        assert arm["outcome"] == "timeout"
        assert runner.front.sync.file_sha(path) == arm["telemetry_sha256"] == auth["inputs_sha256"][relative]
        rows = np.fromfile(path, dtype="<f8").reshape(-1, 20)
        assert len(rows) == arm["physics"] and np.isfinite(rows).all()
        np.testing.assert_array_equal(rows[:, 0], np.arange(1, len(rows) + 1))
        np.testing.assert_allclose(rows[:, 1], rows[:, 0] * .002, rtol=0., atol=1e-8)
        assert not rows[:-1, 16:].any() and rows[-1, 16:].tolist() == [0., 0., 1., 0.]
        points = np.vstack((root["start"], rows[:, 2:4]))
        boxes = []
        for step in range(0, len(rows), 100):
            section = points[step:step + 101]
            if audit:
                boxes.append(([min(column) for column in section.T], [max(column) for column in section.T]))
            else:
                boxes.append((section.min(axis=0), section.max(axis=0)))
        group = np.asarray(boxes)
        record = dict(path=relative, sha256=arm["telemetry_sha256"], outcome="timeout",
                      exclusion_only=False, coverage_boxes=len(group), historical_physics_steps=len(rows),
                      root_file=auth["arrival_root"])
        additions.append(record)
        index["route_index"].append(record)
        groups.append(group)
    for name, endpoint in (("start_identity_boxes", "start"), ("goal_identity_boxes", "goal")):
        index[name].append([root[endpoint], root[endpoint]])
    assert len(groups) == 78 and sum(map(len, groups)) == 17274
    assert len({row["path"] for row in index["route_index"]}) == 78
    return index, groups, additions


def canonical_distance(lo, hi, boxes, audit):
    if audit:
        centers = (boxes[:, 0] + boxes[:, 1]) / 2
        extents = (boxes[:, 1] - boxes[:, 0]) / 2
        delta = np.maximum(np.abs(centers - (lo + hi) / 2) - extents - (hi - lo) / 2, 0.)
        values = np.sqrt(delta[:, 0] ** 2 + delta[:, 1] ** 2)
    else:
        delta = np.maximum(np.maximum(boxes[:, 0] - hi, lo - boxes[:, 1]), 0.)
        values = np.hypot(delta[:, 0], delta[:, 1])
    values = np.round(values, 9)
    minimum = float(values.min())
    ties = np.flatnonzero(values == minimum)
    return dict(margin_m=lower(minimum), box_index=int(ties[0]), ties=len(ties))


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN / role
    work.mkdir()
    audit = role == "audit"
    guard = runner.front.make_guard(status["roles_deadline_epoch"] - 4, audit=True)
    index, groups, additions = coverage(auth, role, guard, audit)
    boxes = np.concatenate(groups)
    chunks = []
    for number, part in enumerate(np.array_split(boxes, 4)):
        name = f"coverage_{number:02}.f64"
        raw = part.astype("<f8").tobytes()
        (work / name).write_bytes(raw)
        chunks.append(dict(file=name, boxes=len(part), sha256=core.sha(raw)))
    closed = core.read(DOC / "CLOSED_ROOTS.json")["roots"]
    starts, goals = (list(index[name]) for name in ("start_identity_boxes", "goal_identity_boxes"))
    for root in closed:
        assert root["id"].startswith("train_")
        starts.append([root["start"], root["start"]])
        goals.append([root["goal"], root["goal"]])
    starts, goals = np.asarray(starts), np.asarray(goals)
    candidates = index["admitted"]
    assert len(candidates) == index["admitted_count"] == 40
    rows, admitted = [], []
    for rank, candidate in enumerate(candidates):
        guard()
        start, goal = (np.asarray(candidate[name]) for name in ("start_center", "goal_center"))
        direction = np.asarray(DIRECTIONS[candidate["direction"]])
        terminal = goal - 1.30 * direction
        witnesses = {}
        for name, begin, end in (("early", start + .15 * direction, terminal),
                                  ("late", terminal, goal - .65 * direction)):
            lo, hi = np.minimum(begin, end) - .125, np.maximum(begin, end) + .125
            witnesses[name] = canonical_distance(lo, hi, boxes, audit)
        margins = {name: row["margin_m"] for name, row in witnesses.items()}
        margins.update(start=canonical_distance(start - .125, start + .125, starts, audit)["margin_m"],
                       goal=canonical_distance(goal - .125, goal + .125, goals, audit)["margin_m"],
                       field=candidate["margins_m"]["field"])
        failed = [name for name in ("early", "late", "start", "goal") if margins[name] < .65]
        assert margins["field"] >= .30
        item = dict(candidate)
        item["prior_screen_rank"] = candidate["previous_rank"]
        item.update(previous_rank=rank + 1, margins_m=margins, route_witnesses=witnesses, failed=failed)
        rows.append(item)
        if not failed:
            admitted.append(item)
    admitted.sort(key=lambda row: (len(row["blocking_obstacles"]), -row["span_m"],
                                  -min(row["margins_m"][name] for name in ("early", "late", "start", "goal")),
                                  row["direction"], row["cell"]))
    evidence = audit_pairs(auth, role, guard)
    guard()
    return dict(state="STAGE_POST_GATE_PAIRED_SOURCE_SCREEN_AUDITED", source_routes=78, evidence=evidence,
                route_boxes=len(boxes), exclusion_only=9, route_index=index["route_index"],
                added_routes=additions, added_coverage_boxes=sum(row["coverage_boxes"] for row in additions),
                coverage=dict(chunks=chunks, group_offsets=np.cumsum([0] + list(map(len, groups))).tolist(),
                              sha256=core.sha(boxes.astype("<f8").tobytes())),
                start_identity_boxes=starts.tolist(), goal_identity_boxes=goals.tolist(),
                closed_identity_records=len(closed), screened_count=40, admitted_count=len(admitted),
                regions=rows, admitted=admitted, native_initializations=0, native=0,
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
