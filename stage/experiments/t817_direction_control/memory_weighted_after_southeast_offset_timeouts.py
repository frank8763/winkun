"""Extend the route exclusions with both audited southeast-offset timeouts."""
from itertools import accumulate
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_after_east_inner_arrivals as prior
import memory_weighted_after_staggered_timeouts as timeout
import memory_weighted_offset_grid_topology_endpoints as pair

static, cycle = pair.static, pair.cycle
base, screen = static.grid.base, static.screen
ENTRY = Path(__file__).resolve()
DOC = cycle.DOC / "remaining_regions_after_southeast_offset_timeouts"
RUN = cycle.RUN / DOC.name
MANIFEST = pair.DOC / "COVERAGE_ADDITION.json"
CLOSED = pair.DOC / "CLOSED_ROOT.json"


def closed_roots():
    roots = static.grid.closed_roots()
    record = cycle.read(CLOSED)
    root = cycle.read(static.ROOT_FILE)
    assert record["root"] == root and root["split"] == "training_only"
    assert record["outcomes"] == ["timeout", "timeout"] and not record["reverse_qualified"]
    assert root["id"] not in {row["id"] for row in roots}
    return roots + [root]


def solve(auth, role):
    guard = cycle.worker_guard(RUN, auth, role)
    index, boxes = cycle.load_coverage(base.RUN, role, guard)
    ranked = cycle.read(screen.RUN / f"{role}_result.json")
    assert ranked["admitted_count"] == len(ranked["admitted"]) == 14
    roots = closed_roots()
    root = roots[-1]
    manifest = cycle.read(MANIFEST)
    assert index["source_routes"] == manifest["previous_routes"] == 84
    assert len(boxes) == manifest["previous_boxes"] == 18383 and index["exclusion_only"] == 9
    assert index["closed_identity_records"] + 1 == len(roots)
    rows = manifest["added_routes"]
    with patch.multiple(timeout, PAIR_RUN=pair.RUN, ROOT_FILE=static.ROOT_FILE):
        new = timeout.additions(role, root, rows, guard)
    all_boxes = np.concatenate([boxes, *new]).astype("<f8")
    routes = index["route_index"] + rows
    assert len({row["path"] for row in routes}) == len(routes) == 86 and len(all_boxes) == 19077
    assert not any(name in row["path"] for row in routes for name in cycle.FORBIDDEN)
    starts = index["start_identity_boxes"] + [[root["start"], root["start"]]]
    goals = index["goal_identity_boxes"] + [[root["goal"], root["goal"]]]
    screened, admitted = prior.rescreen(ranked["admitted"], all_boxes, np.asarray(starts),
                                       np.asarray(goals), roots, guard, role == "audit")
    worker = RUN / role
    worker.mkdir()
    chunks = []
    for n, part in enumerate(np.array_split(all_boxes, 4)):
        path = worker / f"coverage_{n:02}.f64"
        path.write_bytes(part.tobytes())
        chunks.append(dict(file=path.name, boxes=len(part), sha256=cycle.file_sha(path)))
    offsets = index["coverage"]["group_offsets"] + list(accumulate(map(len, new), initial=len(boxes)))[1:]
    return dict(state="STAGE_SOUTHEAST_OFFSET_TIMEOUT_COVERAGE_AUDITED", source_routes=len(routes),
                route_boxes=len(all_boxes), exclusion_only=9, route_index=routes, added_routes=rows,
                added_coverage_boxes=sum(map(len, new)), coverage=dict(chunks=chunks, group_offsets=offsets,
                sha256=cycle.runner.core.sha(all_boxes.tobytes())), start_identity_boxes=starts,
                goal_identity_boxes=goals, closed_identity_records=len(roots), screened_count=len(screened),
                admitted_count=len(admitted), regions=screened, admitted=admitted, native_initializations=0,
                native=0, native_physics_steps=0, model_calls=0, optimizer_steps=0, sampling_calls=0, acceptance=0)


def register():
    for doc in (base.DOC, screen.DOC, pair.DOC, static.DOC):
        cycle.verified_close(doc)
    ranked = [screen.RUN / f"{role}_result.json" for role in ("main", "audit")]
    endpoint_evidence = [MANIFEST, CLOSED, *(pair.RUN / f"{role}_result.json" for role in ("main", "audit")),
                         *(cycle.ROOT / row["path"] for row in cycle.read(MANIFEST)["added_routes"])]
    inputs = cycle.coverage_inputs(base.DOC, base.RUN) | set(ranked) | set(endpoint_evidence)
    inputs.update({static.ROOT_FILE, DOC / "LITERATURE.md", *cycle.verified_index(pair.DOC, endpoint_evidence),
                   *cycle.verified_index(screen.DOC, ranked), *cycle.verified_index(static.DOC, [static.ROOT_FILE])})
    registration = screen.DOC / "AUTHORIZATION.json"
    hashes = cycle.read(registration)["inputs_sha256"]
    for path, digest in hashes.items():
        if path.endswith(("/ROOT.json", "CLOSED_ROOT.json", "CLOSED_ROOTS.json")):
            source = cycle.ROOT / path
            assert cycle.file_sha(source) == digest
            inputs.add(source)
    inputs.add(registration)
    cycle.register(DOC, RUN, ENTRY, "stage-memory-weighted-southeast-offset-timeout-coverage", {}, inputs)


def findings(result, status):
    title = "# 东南偏移根双超时后的区域复筛\n\n"
    if result is None:
        return title + "执行缺测。 [执行](EXECUTION.json)\n"
    for row in result["coverage"]["chunks"]:
        assert (RUN / "main" / row["file"]).read_bytes() == (RUN / "audit" / row["file"]).read_bytes()
    ranking = {row["screened_rank"]: i for i, row in enumerate(result["admitted"], 1)}
    lines = [f"新增 694 盒，累计 86 条路线、19,077 盒，14 格中 {len(ranking)} 格通过。",
             "", "| 原顺位 | 新顺位 | 起点 → 目标 | 早/晚/起/终下界 m | 未通过项 |",
             "|---:|---:|---|---|---|"]
    for row in result["regions"]:
        m = row["margins_m"]
        gaps = "/".join(f"{m[k]:.6f}" for k in ("early", "late", "start", "goal"))
        lines.append(f"| {row['screened_rank']} | {ranking.get(row['screened_rank'], '—')} | "
                     f"{row['start_center']} → {row['goal_center']} | {gaps} | {', '.join(row['failed']) or '通过'} |")
    return title + "\n".join(lines) + "\n"


if __name__ == "__main__":
    mode, = sys.argv[1:]
    with patch.object(cycle, "READBACK", screen.volume.ENTRY):
        if mode == "register":
            register()
        elif mode == "close":
            cycle.close(DOC, RUN, ENTRY, findings)
        elif mode == "recover_backup":
            cycle.archive(DOC, RUN, ENTRY, recovery=True)
        else:
            cycle.run_worker(DOC, RUN, ENTRY, mode, solve)
