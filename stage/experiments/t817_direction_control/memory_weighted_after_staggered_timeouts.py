"""Add the verified double timeout to Stage route and reset exclusions."""

from itertools import accumulate
from pathlib import Path
import sys

import numpy as np

import memory_weighted_after_east_inner_arrivals as previous
import memory_weighted_next_root_round as cycle


ENTRY = Path(__file__).resolve()
NAME = "remaining_regions_after_east_inner_timeouts"
DOC, RUN = cycle.DOC / NAME, cycle.RUN / NAME
PAIR_NAME = "east_inner_staggered_posts_terminal_box_endpoints"
PAIR_DOC, PAIR_RUN = cycle.DOC / PAIR_NAME, cycle.RUN / PAIR_NAME
MANIFEST = PAIR_DOC / "closure_addendum/COVERAGE_ADDITION.json"
CLOSED = PAIR_DOC / "CLOSED_ROOT.json"
ROOT_FILE = cycle.DOC / "east_inner_staggered_posts_terminal_box_static/ROOT.json"


def closed_roots():
    roots, _ = previous.closed_roots()
    closed = cycle.read(CLOSED)
    root = cycle.read(ROOT_FILE)
    assert closed["root"] == root and root["split"] == "training_only"
    assert closed["outcomes"] == ["timeout", "timeout"] and not closed["reverse_qualified"]
    assert not any(row["id"] == root["id"] for row in roots)
    return roots + [root], root


def additions(role, root, rows, guard):
    result = cycle.read(PAIR_RUN / f"{role}_result.json")
    assert result["root"] == root["id"] and result["native"] == result["native_attempts"] == 2
    parts = []
    for row, arm in zip(rows, result["arms"], strict=True):
        guard()
        path = cycle.ROOT / row["path"]
        assert row["outcome"] == arm["outcome"] == "timeout" and not row["exclusion_only"]
        assert row["root_file"] == str(ROOT_FILE.relative_to(cycle.ROOT))
        assert cycle.file_sha(path) == row["sha256"] == arm["telemetry_sha256"]
        raw = np.fromfile(path, dtype="<f8").reshape(-1, 20)
        assert len(raw) == root["cap"] == row["historical_physics_steps"] == arm["physics"]
        assert np.isfinite(raw).all()
        np.testing.assert_array_equal(raw[:, 0], np.arange(1, len(raw)+1))
        np.testing.assert_allclose(raw[:, 1], raw[:, 0]*root["physics_step_s"], rtol=0., atol=1e-8)
        assert not raw[:-1, 16:].any() and raw[-1, 16:].tolist() == [0., 0., 1., 0.]
        positions = np.vstack((root["start"], raw[:, 2:4]))
        group = []
        for start in range(0, len(raw), root["hold_physics_steps"]):
            guard()
            points = positions[start:start+root["hold_physics_steps"]+1]
            if role == "audit":
                group.append(([min(column) for column in points.T], [max(column) for column in points.T]))
            else:
                group.append((points.min(axis=0), points.max(axis=0)))
        assert len(group) == row["coverage_boxes"] == 347
        parts.append(np.asarray(group))
    return parts


def solve(auth, role):
    guard = cycle.worker_guard(RUN, auth, role)
    worker = RUN / role
    worker.mkdir()
    index, boxes = cycle.load_coverage(previous.RUN, role, guard)
    roots, root = closed_roots()
    manifest = cycle.read(MANIFEST)
    assert index["source_routes"] == manifest["previous_routes"] == 80
    assert index["route_boxes"] == manifest["previous_boxes"] == 17478 and index["exclusion_only"] == 9
    assert index["closed_identity_records"] == len(roots)-1
    rows = manifest["added_routes"]
    new = additions(role, root, rows, guard)
    coverage = np.concatenate([boxes, *new]).astype("<f8")
    routes = index["route_index"] + rows
    assert len({row["path"] for row in routes}) == len(routes) == 82 and len(coverage) == 18172
    assert not any(name in row["path"] for row in routes for name in cycle.FORBIDDEN)
    chunks = []
    for n, part in enumerate(np.array_split(coverage, 4)):
        file = worker / f"coverage_{n:02}.f64"
        file.write_bytes(part.tobytes())
        chunks.append(dict(file=file.name, boxes=len(part), sha256=cycle.file_sha(file)))
    starts = index["start_identity_boxes"] + [[root["start"], root["start"]]]
    goals = index["goal_identity_boxes"] + [[root["goal"], root["goal"]]]
    assert len(index["admitted"]) == index["admitted_count"] == 6
    screened, admitted = previous.rescreen(index["admitted"], coverage, np.asarray(starts), np.asarray(goals),
                                            roots, guard, role == "audit")
    guard()
    offsets = index["coverage"]["group_offsets"] + list(accumulate(map(len, new), initial=len(boxes)))[1:]
    return dict(state="STAGE_EAST_INNER_TIMEOUT_COVERAGE_AUDITED", source_routes=len(routes),
                route_boxes=len(coverage), exclusion_only=9, route_index=routes,
                added_routes=rows, added_coverage_boxes=sum(map(len, new)),
                coverage=dict(chunks=chunks, group_offsets=offsets,
                              sha256=cycle.runner.core.sha(coverage.tobytes())),
                start_identity_boxes=starts, goal_identity_boxes=goals, closed_identity_records=len(roots),
                screened_count=len(screened), admitted_count=len(admitted), regions=screened, admitted=admitted,
                native_initializations=0, native=0, native_physics_steps=0, model_calls=0, optimizer_steps=0,
                sampling_calls=0, acceptance=0)


def register():
    cycle.verified_close(previous.DOC)
    cycle.verified_close(PAIR_DOC)
    cycle.exited(cycle.read(MANIFEST.parent / "TRANSPORT_LAUNCH.json"))
    pairs = [CLOSED, *(PAIR_RUN / f"{role}_result.json" for role in ("main", "audit")),
             *(cycle.ROOT / row["path"] for row in cycle.read(MANIFEST)["added_routes"])]
    inputs = cycle.coverage_inputs(previous.DOC, previous.RUN)
    inputs |= {DOC / "LITERATURE.md", MANIFEST, ROOT_FILE, *pairs,
               *cycle.verified_index(PAIR_DOC, pairs), *cycle.verified_index(ROOT_FILE.parent, [ROOT_FILE]),
               *cycle.verified_index(MANIFEST.parent, [MANIFEST]),
               previous.STATIC_DOC / "ROOT.json", previous.STATIC_DOC / "CLOSED_ROOTS.json",
               previous.PAIR_DOC / "CLOSED_ROOT.json"}
    parent_lock = cycle.read(previous.DOC / "AUTHORIZATION.json")["inputs_sha256"]
    for path in (previous.STATIC_DOC / "ROOT.json", previous.STATIC_DOC / "CLOSED_ROOTS.json",
                 previous.PAIR_DOC / "CLOSED_ROOT.json"):
        assert cycle.file_sha(path) == parent_lock[str(path.relative_to(cycle.ROOT))]
    cycle.register(DOC, RUN, ENTRY, "stage-memory-weighted-after-east-inner-timeouts", {}, inputs)


def findings(result, status):
    title = "# 东侧内带双超时后的排重\n\n"
    if result is None:
        return title + "此次计算未完成，原始执行记录已保存。 [执行](EXECUTION.json)\n"
    for row in result["coverage"]["chunks"]:
        assert (RUN / "main" / row["file"]).read_bytes() == (RUN / "audit" / row["file"]).read_bytes()
    table = ["| 起点 | 目标 | 筛查结果 |", "| --- | --- | --- |"]
    for row in result["regions"]:
        table.append(f"| {row['start_center']} | {row['goal_center']} | {'、'.join(row['failed']) or '空间通过'} |")
    return (title + f"两条完整超时分别新增 347 个覆盖盒。排重库现有 {result['source_routes']} 条路线和 "
            f"{result['route_boxes']:,} 个覆盖盒。旧根身份已加入，六个区域剩 {result['admitted_count']} 格。"
            "覆盖盒与主冷结果逐字节一致，新增物理步和模型前向为零。 [执行](EXECUTION.json)\n\n"
            + "\n".join(table) + "\n")


if __name__ == "__main__":
    role, = sys.argv[1:]
    if role == "register":
        register()
    elif role == "close":
        cycle.close(DOC, RUN, ENTRY, findings)
    elif role == "recover_backup":
        cycle.archive(DOC, RUN, ENTRY, recovery=True)
    else:
        cycle.run_worker(DOC, RUN, ENTRY, role, solve)
