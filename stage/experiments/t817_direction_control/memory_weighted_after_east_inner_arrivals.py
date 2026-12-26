"""Add the two verified arrivals and rescreen the ten remaining Stage cells."""

from pathlib import Path
import sys

import numpy as np

import memory_weighted_next_root_round as cycle
from memory_weighted_post_gate_paired_source_screen import DIRECTIONS, canonical_distance


ENTRY = Path(__file__).resolve()
NAME = "remaining_regions_after_east_inner_arrivals"
DOC, RUN = cycle.DOC / NAME, cycle.RUN / NAME
BASE_DOC = cycle.DOC / "post_gate_paired_source_screen"
BASE_RUN = cycle.RUN / BASE_DOC.name
STATIC_DOC = cycle.DOC / "east_inner_westbound_gate_then_box_post_static"
PAIR_DOC = cycle.DOC / "east_inner_westbound_gate_then_box_post_endpoints"
PAIR_RUN = cycle.RUN / PAIR_DOC.name
MANIFEST = PAIR_DOC / "closure_addendum/COVERAGE_ADDITION.json"
core = cycle.runner.core


def closed_roots():
    old = cycle.read(STATIC_DOC / "CLOSED_ROOTS.json")["roots"]
    closed = cycle.read(PAIR_DOC / "CLOSED_ROOT.json")
    root = cycle.read(STATIC_DOC / "ROOT.json")
    assert closed["root"] == root and closed["outcomes"] == ["arrival", "arrival"]
    assert root["split"] == "training_only" and not closed["reverse_qualified"]
    assert all(row["id"].startswith("train_") and row["id"] != root["id"] for row in old)
    return old + [root], root


def arrival_boxes(manifest, root, role, guard):
    pair = cycle.read(PAIR_RUN / f"{role}_result.json")
    assert pair["root"] == root["id"] and pair["native"] == pair["native_attempts"] == 2
    additions = []
    for arm, row in zip(pair["arms"], manifest["added_routes"], strict=True):
        guard()
        path = cycle.ROOT / row["path"]
        assert row["outcome"] == arm["outcome"] == "arrival" and not row["exclusion_only"]
        assert cycle.file_sha(path) == arm["telemetry_sha256"] == row["sha256"]
        raw = np.fromfile(path, dtype="<f8").reshape(-1, 20)
        assert len(raw) == arm["physics"] == row["historical_physics_steps"] and np.isfinite(raw).all()
        np.testing.assert_array_equal(raw[:, 0], np.arange(1, len(raw) + 1))
        np.testing.assert_allclose(raw[:, 1], raw[:, 0] * root["physics_step_s"], rtol=0., atol=1e-8)
        assert not raw[:-1, 16:].any() and raw[-1, 16:].tolist() == [0., 1., 0., 0.]
        points = np.vstack((root["start"], raw[:, 2:4]))
        group = []
        for offset in range(0, len(raw), root["hold_physics_steps"]):
            guard()
            part = points[offset:offset+root["hold_physics_steps"]+1]
            if role == "audit":
                group.append(([min(column) for column in part.T], [max(column) for column in part.T]))
            else:
                group.append((part.min(axis=0), part.max(axis=0)))
        assert len(group) == row["coverage_boxes"]
        additions.append(np.asarray(group))
    return additions


def rescreen(candidates, boxes, starts, goals, closed, guard, audit):
    rows = []
    for rank, row in enumerate(candidates, 1):
        guard()
        start, goal = (np.asarray(row[name]) for name in ("start_center", "goal_center"))
        direction = np.asarray(DIRECTIONS[row["direction"]])
        terminal = goal - 1.30 * direction
        witnesses = {}
        for name, begin, end in (("early", start + .15 * direction, terminal),
                                 ("late", terminal, goal - .65 * direction)):
            witnesses[name] = canonical_distance(np.minimum(begin, end) - .125,
                                                 np.maximum(begin, end) + .125, boxes, audit)
        margins = {name: w["margin_m"] for name, w in witnesses.items()}
        margins.update(start=canonical_distance(start-.125, start+.125, starts, audit)["margin_m"],
                       goal=canonical_distance(goal-.125, goal+.125, goals, audit)["margin_m"],
                       field=row["margins_m"]["field"])
        reverse = [r["id"] for r in closed
                   if max(canonical_distance(start-.125, start+.125, np.array([[r["goal"], r["goal"]]]), audit)["margin_m"],
                          canonical_distance(goal-.125, goal+.125, np.array([[r["start"], r["start"]]]), audit)["margin_m"]) < .65]
        failed = [name for name in ("early", "late", "start", "goal") if margins[name] < .65]
        if reverse:
            failed.append("reversed_closed_root")
        assert margins["field"] >= .30
        rows.append(dict(row, screened_rank=rank, margins_m=margins, route_witnesses=witnesses,
                         reversed_closed_matches=reverse, failed=failed))
    admitted = sorted((row for row in rows if not row["failed"]),
                      key=lambda r: (len(r["blocking_obstacles"]), -r["span_m"],
                      -min(r["margins_m"][k] for k in ("early", "late", "start", "goal")),
                      r["direction"], r["cell"]))
    return rows, admitted


def solve(auth, role):
    guard = cycle.worker_guard(RUN, auth, role)
    work = RUN / role
    work.mkdir()
    base, boxes = cycle.load_coverage(BASE_RUN, role, guard)
    manifest = cycle.read(MANIFEST)
    assert base["source_routes"] == manifest["previous_routes"] == 78
    assert len(boxes) == manifest["previous_boxes"] == 17274 and base["exclusion_only"] == 9
    closed, root = closed_roots()
    additions = arrival_boxes(manifest, root, role, guard)
    routes = base["route_index"] + manifest["added_routes"]
    assert len({r["path"] for r in routes}) == len(routes) == manifest["expected_routes"] == 80
    assert not any(name in row["path"] for name in cycle.FORBIDDEN for row in routes)
    all_boxes = np.concatenate([boxes] + additions).astype("<f8")
    assert len(all_boxes) == manifest["expected_boxes"] == 17478
    offsets = base["coverage"]["group_offsets"] + [len(boxes)+len(additions[0]), len(all_boxes)]
    chunks = []
    for i, part in enumerate(np.array_split(all_boxes, 4)):
        filename = f"coverage_{i:02}.f64"
        payload = part.tobytes()
        (work / filename).write_bytes(payload)
        chunks.append(dict(file=filename, boxes=len(part), sha256=core.sha(payload)))
    starts, goals = (base[key] + [[item[endpoint], item[endpoint]] for item in closed[-2:]]
        for key, endpoint in (("start_identity_boxes", "start"), ("goal_identity_boxes", "goal")))
    assert len(base["admitted"]) == base["admitted_count"] == 10
    rows, admitted = rescreen(base["admitted"], all_boxes, np.asarray(starts), np.asarray(goals),
                              closed, guard, role == "audit")
    guard()
    return dict(state="STAGE_EAST_INNER_ARRIVAL_COVERAGE_AUDITED", source_routes=len(routes),
                route_boxes=len(all_boxes), exclusion_only=9, route_index=routes,
                added_routes=manifest["added_routes"], added_coverage_boxes=sum(map(len, additions)),
                coverage=dict(chunks=chunks, group_offsets=offsets, sha256=core.sha(all_boxes.tobytes())),
                start_identity_boxes=starts, goal_identity_boxes=goals, closed_identity_records=len(closed),
                screened_count=len(rows), admitted_count=len(admitted), regions=rows, admitted=admitted,
                native_initializations=0, native=0, native_physics_steps=0, model_calls=0, sampling_calls=0,
                optimizer_steps=0, acceptance=0)


def register():
    base = cycle.coverage_inputs(BASE_DOC, BASE_RUN)
    manifest = cycle.read(MANIFEST)
    pair = [PAIR_DOC / "CLOSED_ROOT.json", PAIR_RUN / "main_result.json", PAIR_RUN / "audit_result.json",
            *(cycle.ROOT / row["path"] for row in manifest["added_routes"])]
    identities = [STATIC_DOC / name for name in ("ROOT.json", "CLOSED_ROOTS.json")]
    inputs = (base | set(pair) | set(identities) | {MANIFEST, DOC / "LITERATURE.md",
             *cycle.verified_index(PAIR_DOC, pair), *cycle.verified_index(STATIC_DOC, identities),
             *cycle.verified_index(MANIFEST.parent, [MANIFEST])})
    for parent in (BASE_DOC, PAIR_DOC, MANIFEST.parent, STATIC_DOC):
        cycle.verified_close(parent, backup=False) if (parent / "EXECUTION.json").exists() else cycle.exited(
            cycle.read(parent / "TRANSPORT_RECOVERY_LAUNCH.json"))
    cycle.register(DOC, RUN, ENTRY, "stage-memory-weighted-after-east-inner-arrivals", {}, inputs)


def findings(result, status):
    if result is None:
        return f"# 东部内带双到达排重\n\n工程执行未完成。已保存原始记录。 [执行](EXECUTION.json)\n"
    assert (RUN / "main_result.json").read_bytes() == (RUN / "audit_result.json").read_bytes()
    for chunk in result["coverage"]["chunks"]:
        name = chunk["file"]
        assert (RUN / "main" / name).read_bytes() == (RUN / "audit" / name).read_bytes()
    table = ["| 原排名 | 起点 | 目标 | 排重结果 |", "| --- | --- | --- | --- |"]
    for row in result["regions"]:
        gates = "、".join(row["failed"]) or "空间通过"
        table.append(f"| {row['screened_rank']} | {row['start_center']} | {row['goal_center']} | {gates} |")
    return ("# 东部内带双到达排重\n\n"
            f"两条到达分别加入 102 个覆盖盒。累计 {result['source_routes']} 条路线、"
            f"{result['route_boxes']:,} 个盒，原有九条越界仅用于排除。关闭根身份已并入。"
            f"原十个区域剩 {result['admitted_count']} 个，通过名单只用于选择一个新固定根。"
            "两种距离计算与覆盖文件逐字节一致。零初始化、物理、前向与学习。 [执行](EXECUTION.json)\n\n"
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
