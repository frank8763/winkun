"""Merge the verified three-post pair and bound a new Stage region screen."""

from itertools import accumulate, product
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_north_rank11_offline_coverage as previous
import memory_weighted_north_shallow_three_posts_endpoints as endpoints


cycle, grid = previous.cycle, previous.grid
NAME = "remaining_regions_after_north_three_posts"
DOC, RUN = cycle.DOC / NAME, cycle.RUN / NAME
ENTRY = Path(__file__).resolve()
HALF, MIN_GAP = .125, .65
SHAPE = (69, 73)
ANGLES = tuple(range(16))


def source_pins():
    archive = endpoints.DOC
    status = cycle.verified_close(archive)
    assert status["qualification_state"] == "ENDPOINT_GATE_NOT_MET" and status["main_and_cold_byte_identical"]
    manifest = cycle.read(archive / "COVERAGE_ADDITION.json")
    records = [archive / name for name in ("CLOSED_ROOT.json", "COVERAGE_ADDITION.json", "EXECUTION.json")]
    records.extend(endpoints.RUN / f"{role}_result.json" for role in endpoints.ROLES)
    records.extend(cycle.ROOT / row["path"] for row in manifest["added_routes"])
    paths = set(records) | set(cycle.verified_index(archive, records))
    past = previous.DOC / "OFFLINE_REVIEW.json"
    for path, digest in cycle.read(past)["outputs_sha256"].items():
        assert cycle.file_sha(cycle.ROOT / path) == digest, path
        paths.add(cycle.ROOT / path)
    paths.update(cycle.ROOT / path for path in previous.verify_sources())
    paths.update((ENTRY, DOC / "PROTOCOL.md", past, previous.prior.ENTRY, grid.FIELD))
    return {str(p.relative_to(cycle.ROOT)): cycle.file_sha(p) for p in sorted(paths)}


def combine(role, guard):
    baseline, old_boxes = cycle.load_coverage(previous.RUN, role, guard)
    replay, old_check, closed = previous.local_coverage(role)
    assert old_boxes.tobytes() == old_check.tobytes()
    assert baseline["closed_identity_records"] == len(closed) == 71
    assert replay["route_index"] == baseline["route_index"]
    root = cycle.read(endpoints.DOC / "CLOSED_ROOT.json")["root"]
    assert root["split"] == "training_only" and all(r["id"] != root["id"] for r in closed)
    manifest = cycle.read(endpoints.DOC / "COVERAGE_ADDITION.json")
    assert all(row["root_file"] == str(endpoints.zero.ROOT_FILE.relative_to(cycle.ROOT))
               for row in manifest["added_routes"])
    with patch.object(previous.prior, "PAIR_RUN", endpoints.RUN):
        groups = previous.prior.arrival_boxes(manifest, root, role, guard)
    boxes = np.concatenate([old_boxes, *groups]).astype("<f8")
    rows = baseline["route_index"] + manifest["added_routes"]
    assert list(map(len, groups)) == [88, 87] and len(boxes) == 20991
    assert len(rows) == len({r["path"] for r in rows}) == 96
    assert not any(token in r["path"] for r in rows for token in cycle.FORBIDDEN)
    identities = {key + "_identity_boxes": baseline[key + "_identity_boxes"] + [[root[key], root[key]]]
                  for key in ("start", "goal")}
    closed.append(root)
    aliases = baseline["coverage"]["group_offsets"] + list(accumulate(map(len, groups), initial=len(old_boxes)))[1:]
    assert baseline["admitted_count"] == len(baseline["offset_cardinal"]["admitted"]) == len(
        baseline["offset_diagonal"]["admitted"]) == 0
    # Every refinement target lies within this rectangle, before the cell expansion.
    corners = np.array(list(product((2.125, 2.225), (6.700, 6.775))))
    shallow_upper = float(np.linalg.norm(corners - root["goal"], axis=1).max())
    assert shallow_upper < MIN_GAP
    return dict(**identities, route_index=rows, source_routes=len(rows), route_boxes=len(boxes),
                exclusion_only=sum(row["exclusion_only"] for row in rows),
                added_routes=manifest["added_routes"], added_coverage_boxes=175,
                old_pools_admitted=0, north_shallow_target_distance_upper_m=round(shallow_upper, 9),
                closed_identity_records=len(closed), group_offsets=aliases), boxes, closed


def band_witness(start, end, boxes, audit):
    number = int(np.ceil(np.linalg.norm(end - start) / .10))
    points = np.linspace(start, end, number + 1)
    low = np.minimum(points[:-1], points[1:]) - HALF
    high = np.maximum(points[:-1], points[1:]) + HALF
    window_low = low.min(axis=0) - .65001
    window_high = high.max(axis=0) + .65001
    close = boxes[((boxes[:, 1] >= window_low) & (boxes[:, 0] <= window_high)).all(axis=1)]
    distance = grid.canonical_distance
    if len(close) and any(distance(lo, hi, close, audit)["margin_m"] < MIN_GAP
                          for lo, hi in zip(low, high, strict=True)):
        return None
    witness = min((distance(lo, hi, boxes, audit) for lo, hi in zip(low, high, strict=True)),
                  key=lambda row: (row["margin_m"], row["box_index"]))
    return witness if witness["margin_m"] >= MIN_GAP else None


def screen(index, boxes, closed, role, guard):
    audit = role == "audit"
    starts, goals = (np.asarray(index[key + "_identity_boxes"]) for key in ("start", "goal"))
    closed_start, closed_goal = (np.asarray([r[key] for r in closed]) for key in ("start", "goal"))
    field = np.asarray(cycle.read(grid.FIELD)["existing_field_boxes"])
    obstacles, ids, low, high = previous.geometry_sources(role)
    distance, gaps = grid.canonical_distance, previous.reference.geometry.vehicle.geometry_gaps
    rejects = dict.fromkeys(("goal", "start", "reverse", "field", "early", "late"), 0)
    candidates = []
    target_cells = []
    for cell in np.ndindex(SHAPE):
        goal = np.array((-8.5, -9.5)) + .25 * np.asarray(cell)
        separation = distance(goal - HALF, goal + HALF, goals, audit)["margin_m"]
        if separation >= MIN_GAP:
            target_cells.append((cell, goal, separation))
    rejects["goal"] = (int(np.prod(SHAPE)) - len(target_cells)) * len(previous.SPANS) * len(ANGLES)
    for span, direction in product(previous.SPANS, ANGLES):
        yaw = direction * np.pi / 8
        travel = np.array([np.cos(yaw), np.sin(yaw)])
        side = np.array([-travel[1], travel[0]])
        frame = np.vstack((travel, side))
        center = ((low + high) / 2) @ frame
        extent = ((high - low) / 2) @ abs(frame)
        body_lo, body_hi = center - extent, center + extent
        for cell, goal, target_gap in target_cells:
            guard()
            start = goal - span * travel
            start_gap = distance(start - HALF, start + HALF, starts, audit)["margin_m"]
            if start_gap < MIN_GAP:
                rejects["start"] += 1
                continue
            reverse_start = np.linalg.norm(np.maximum(abs(closed_goal - start) - HALF, 0.), axis=1)
            reverse_goal = np.linalg.norm(np.maximum(abs(closed_start - goal) - HALF, 0.), axis=1)
            if grid.lower(np.maximum(reverse_start, reverse_goal).min()) < MIN_GAP:
                rejects["reverse"] += 1
                continue
            terminal, beyond = goal - 1.30 * travel, goal + 1.50 * travel
            a, b = np.stack((start, terminal)), np.stack((goal, beyond))
            padding = HALF + np.stack((np.zeros(2), .18 * abs(side)))
            lower = body_lo[None] + (np.minimum(a, b) - padding)[:, None, :]
            upper = body_hi[None] + (np.maximum(a, b) + padding)[:, None, :]
            reserves = [grid.lower(min((lower - lo).min(), (hi - upper).min())) for lo, hi in field]
            field_index = int(np.argmax(reserves))
            if reserves[field_index] < .30:
                rejects["field"] += 1
                continue
            early = band_witness(start + .15 * travel, terminal, boxes, audit)
            if early is None:
                rejects["early"] += 1
                continue
            late = band_witness(terminal, goal - .65 * travel, boxes, audit)
            if late is None:
                rejects["late"] += 1
                continue
            nominal, suffix = [gaps(lo, hi, obstacles, ids, guard, audit)
                               for lo, hi in zip(lower, upper, strict=True)]
            blockers = sorted(name for name in obstacles if min(*nominal[name].values(), *suffix[name].values()) <= 0.)
            candidates.append(dict(cell=list(cell), start_center=start.tolist(), goal_center=goal.tolist(),
                                   direction=direction, yaw_deg=direction * 22.5, span_m=span,
                                   field_index=field_index, blocking_obstacles=blockers,
                                   margins_m=dict(start=start_gap, goal=target_gap, field=reserves[field_index],
                                                  early=early["margin_m"], late=late["margin_m"]),
                                   route_witnesses=dict(early=early, late=late)))
    candidates.sort(key=lambda row: (len(row["blocking_obstacles"]), -row["span_m"],
                    -min(row["margins_m"][k] for k in ("early", "late", "start", "goal")),
                    row["direction"], row["cell"]))
    assert sum(rejects.values()) + len(candidates) == 161184
    return candidates, rejects


def publish(guard):
    cycle.quiet()
    assert not RUN.exists() and not (DOC / "OFFLINE_REVIEW.json").exists()
    pins = source_pins()
    with TemporaryDirectory(prefix=NAME + "_", dir=RUN.parent) as temporary:
        pending = Path(temporary) / "result"
        pending.mkdir()
        for role in endpoints.ROLES:
            index, boxes, closed = combine(role, guard)
            accepted, rejects = screen(index, boxes, closed, role, guard)
            out = pending / role
            out.mkdir()
            chunks = []
            for number, part in enumerate(np.array_split(boxes, 4)):
                path = out / f"coverage_{number:02}.f64"
                path.write_bytes(part.tobytes())
                chunks.append(dict(file=path.name, boxes=len(part), sha256=cycle.file_sha(path)))
            index["coverage"] = dict(chunks=chunks, group_offsets=index.pop("group_offsets"),
                                     sha256=cycle.runner.core.sha(boxes.tobytes()))
            index.update(state="LOCAL_OFFLINE_COVERAGE_REVIEW", admitted=accepted, admitted_count=len(accepted),
                         screened_count=161184, first_gate_rejections=rejects, native_initializations=0,
                         native_physics_steps=0, model_calls=0, optimizer_steps=0)
            cycle.write(pending / f"{role}_result.json", index)
        assert (pending / "main_result.json").read_bytes() == (pending / "audit_result.json").read_bytes()
        for item in chunks:
            assert (pending / "main" / item["file"]).read_bytes() == (pending / "audit" / item["file"]).read_bytes()
        assert all(cycle.file_sha(cycle.ROOT / p) == h for p, h in pins.items())
        pending.rename(RUN)
    cycle.write(DOC / "OFFLINE_REVIEW.json", dict(state="LOCAL_OFFLINE_REVIEW_PUBLISHED", source_inputs_sha256=pins,
                outputs_sha256={str(p.relative_to(cycle.ROOT)): cycle.file_sha(p)
                                for p in sorted(RUN.rglob("*")) if p.is_file()},
                source_routes=index["source_routes"], route_boxes=index["route_boxes"], new_boxes=175,
                admitted=len(accepted), first_gate_rejections=rejects, native_physics_steps=0))
    print(index["coverage"]["sha256"], rejects, len(accepted), flush=True)


if __name__ == "__main__":
    supervisor = cycle.runner.supervisor
    start = time.time()
    supervisor.wait_for_clear_cores(start + 120)
    deadline = start + 300
    next_check = start

    def guard():
        global next_check
        now = time.time()
        if now >= deadline:
            raise TimeoutError("Fixed offline screen deadline")
        if now >= next_check:
            if any(supervisor.overlapping_pids().values()):
                supervisor.wait_for_clear_cores(deadline)
            next_check = time.time() + .25

    publish(guard)
