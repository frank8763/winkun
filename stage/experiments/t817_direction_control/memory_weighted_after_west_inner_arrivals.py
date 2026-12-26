"""Extend audited coverage with both west-inner arrivals and rank surviving cells."""
from itertools import accumulate
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_after_staggered_timeouts as base
import memory_weighted_after_east_inner_arrivals as arrivals
import memory_weighted_next_root_round as cycle
import memory_weighted_volume_two_readback as volume

ENTRY = Path(__file__).resolve()
DOC = cycle.DOC / "remaining_regions_after_west_inner_arrivals"
RUN = cycle.RUN / DOC.name
SOURCE = "west_inner_westbound_terminal_post_gate"
PAIR = cycle.DOC / (SOURCE + "_endpoints")
PAIR_RUN = cycle.RUN / PAIR.name
ROOT_FILE = cycle.DOC / (SOURCE + "_static") / "ROOT.json"
MANIFEST = PAIR / "COVERAGE_ADDITION.json"


def solve(auth, role):
    guard = cycle.worker_guard(RUN, auth, role)
    index, boxes = cycle.load_coverage(base.RUN, role, guard)
    manifest = cycle.read(MANIFEST)
    root = cycle.read(ROOT_FILE)
    closed = cycle.read(PAIR / "CLOSED_ROOT.json")
    assert root == closed["root"] and root["split"] == "training_only"
    assert closed["outcomes"] == ["arrival", "arrival"] and not closed["reverse_qualified"]
    roots, _ = base.closed_roots()
    assert len(roots) == index["closed_identity_records"] and root["id"] not in {r["id"] for r in roots}
    assert len(boxes) == manifest["previous_boxes"] == 18172
    assert index["source_routes"] == manifest["previous_routes"] == 82
    assert len(index["admitted"]) == index["admitted_count"] == 5
    with patch.object(arrivals, "PAIR_RUN", PAIR_RUN):
        additions = arrivals.arrival_boxes(manifest, root, role, guard)
    assert list(map(len, additions)) == [105, 106]
    new_rows = manifest["added_routes"]
    assert all(r["root_file"] == str(ROOT_FILE.relative_to(cycle.ROOT)) for r in new_rows)
    routes = index["route_index"] + new_rows
    assert len({r["path"] for r in routes}) == len(routes) == 84
    coverage = np.concatenate([boxes, *additions]).astype("<f8")
    starts = index["start_identity_boxes"] + [[root["start"], root["start"]]]
    goals = index["goal_identity_boxes"] + [[root["goal"], root["goal"]]]
    rows, admitted = arrivals.rescreen(index["admitted"], coverage, np.asarray(starts), np.asarray(goals),
                                        roots + [root], guard, role == "audit")
    worker = RUN / role
    worker.mkdir()
    chunks = []
    for n, part in enumerate(np.array_split(coverage, 4)):
        path = worker / f"coverage_{n:02}.f64"
        path.write_bytes(part.tobytes())
        chunks.append(dict(file=path.name, boxes=len(part), sha256=cycle.file_sha(path)))
    offsets = index["coverage"]["group_offsets"] + list(accumulate(map(len, additions), initial=len(boxes)))[1:]
    return dict(state="STAGE_WEST_INNER_ARRIVAL_COVERAGE_AUDITED", source_routes=len(routes),
                route_boxes=len(coverage), exclusion_only=index["exclusion_only"], route_index=routes,
                added_routes=new_rows, added_coverage_boxes=sum(map(len, additions)),
                coverage=dict(chunks=chunks, group_offsets=offsets, sha256=cycle.runner.core.sha(coverage.tobytes())),
                start_identity_boxes=starts, goal_identity_boxes=goals, closed_identity_records=len(roots)+1,
                screened_count=len(rows), admitted_count=len(admitted), regions=rows, admitted=admitted,
                native_initializations=0, native=0, native_physics_steps=0, model_calls=0,
                optimizer_steps=0, sampling_calls=0, acceptance=0)


def register():
    for doc in (base.DOC, PAIR, ROOT_FILE.parent):
        cycle.verified_close(doc)
    paths = [MANIFEST, PAIR / "CLOSED_ROOT.json", *(PAIR_RUN / f"{r}_result.json" for r in ("main","audit")),
             *(cycle.ROOT / r["path"] for r in cycle.read(MANIFEST)["added_routes"])]
    inputs = cycle.coverage_inputs(base.DOC, base.RUN) | set(paths) | {ROOT_FILE}
    inputs.update(cycle.verified_index(PAIR, paths))
    inputs.update(cycle.verified_index(ROOT_FILE.parent, [ROOT_FILE]))
    parent_hashes = cycle.read(base.DOC / "AUTHORIZATION.json")["inputs_sha256"]
    for path in (base.CLOSED, base.ROOT_FILE, arrivals.STATIC_DOC / "CLOSED_ROOTS.json",
                 arrivals.STATIC_DOC / "ROOT.json", arrivals.PAIR_DOC / "CLOSED_ROOT.json"):
        assert cycle.file_sha(path) == parent_hashes[str(path.relative_to(cycle.ROOT))]
        inputs.add(path)
    cycle.register(DOC, RUN, ENTRY, "stage-memory-weighted-after-west-inner-arrivals", {}, inputs)


def findings(result, status):
    if result is None:
        return "本次排重缺测。见 [执行记录](EXECUTION.json)。\n"
    for chunk in result["coverage"]["chunks"]:
        assert (RUN / "main" / chunk["file"]).read_bytes() == (RUN / "audit" / chunk["file"]).read_bytes()
    lines = ["# 西侧内带双到达后的区域排序", "",
             f"84 条路线、18,383 个覆盖盒，新增 105 与 106 盒。五格中 {result['admitted_count']} 格合格。", "",
             "| 原顺位 | 起点 → 目标 | 早段 m | 晚段 m | 起点 m | 目标 m | 场界 m | 未通过项 |",
             "|---:|---|---:|---:|---:|---:|---:|---|"]
    for row in result["regions"]:
        margins = row["margins_m"]
        fields = " | ".join(f"{margins[key]:.6f}" for key in ("early", "late", "start", "goal", "field"))
        lines.append(f"| {row['screened_rank']} | {row['start_center']} → {row['goal_center']} | "
                     f"{fields} | {', '.join(row['failed']) or '通过'} |")
    lines += ["", "合格排序：" + ("、".join(str(r["screened_rank"]) for r in result["admitted"]) or "空集") + "。"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    mode, = sys.argv[1:]
    with patch.object(cycle, "READBACK", volume.ENTRY):
        if mode == "register":
            register()
        elif mode == "close":
            cycle.close(DOC, RUN, ENTRY, findings)
        elif mode == "recover_backup":
            cycle.archive(DOC, RUN, ENTRY, recovery=True)
        else:
            cycle.run_worker(DOC, RUN, ENTRY, mode, solve)
