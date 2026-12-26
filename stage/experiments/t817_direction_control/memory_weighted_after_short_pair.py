"""Append the verified eastbound collisions and both closed reset identities."""

from itertools import accumulate
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_new_spans_region_screen as baseline
import memory_weighted_north_band_route_screen as sweep
import memory_weighted_short_eastbound_tandem_post_box_endpoints as east
import memory_weighted_short_westbound_wall_release as west


cycle = baseline.cycle
DOC = cycle.DOC / "remaining_regions_after_short_pair"
RUN = cycle.RUN / DOC.name
ENTRY = Path(__file__).resolve()
MANIFEST = east.DOC / "COVERAGE_ADDITION.json"
EAST_CLOSED = east.DOC / "CLOSED_ROOT.json"
WEST_CLOSED = west.DOC / "CLOSED_ROOT.json"
EAST_ROOT = east.zero.ROOT_FILE
WEST_ROOT = west.DOC / "ROOT.json"
WEST_REVIEW = west.DOC / "OFFLINE_REVIEW.json"


def closed_additions():
    west_meta = cycle.read(WEST_CLOSED)
    west_review = cycle.read(WEST_REVIEW)
    assert west_meta["state"] == "CLOSED_OFFLINE_GEOMETRY_GATE_FAILED"
    assert west_meta["root_sha256"] == west_review["lock_sha256"] == cycle.file_sha(WEST_ROOT)
    assert west_meta["failed_gates"] == [key for key, passed in west_review["gates"].items() if not passed]
    east_meta = cycle.read(EAST_CLOSED)
    east_root, west_root = cycle.read(EAST_ROOT), cycle.read(WEST_ROOT)
    assert east_meta["root"] == east_root and east_meta["outcomes"] == ["collision", "collision"]
    assert not east_meta["qualifies_safe_vs_nonarrival"] and east_meta["eight_hold_pairs_added"] == 0
    assert east_root["split"] == west_root["split"] == "training_only" and east_root["id"] != west_root["id"]
    assert west_meta["root_id"] == west_root["id"] and west_meta["native_physics_steps"] == 0
    return east_root, west_root


def register():
    endpoint_status = cycle.verified_close(east.DOC)
    assert endpoint_status["state"] == "INDEPENDENT_AUDIT_PASS" and endpoint_status["main_and_cold_byte_identical"]
    assert endpoint_status["qualification_state"] == "ENDPOINT_GATE_NOT_MET"
    assert endpoint_status["native_physics_steps"] == 57276
    closed_additions()
    tracks = [cycle.ROOT / row["path"] for row in cycle.read(MANIFEST)["added_routes"]]
    originals = [MANIFEST, EAST_CLOSED, east.DOC / "EXECUTION.json", *tracks,
                 *(east.RUN / f"{role}_result.json" for role in east.ROLES),
                 *(east.RUN / role / "ACCOUNT.json" for role in east.ROLES)]
    inputs = baseline.inputs() | set(originals) | set(cycle.verified_index(east.DOC, originals))
    inputs.update((EAST_ROOT, WEST_ROOT, WEST_CLOSED, WEST_REVIEW, *cycle.verified_index(east.zero.DOC, [EAST_ROOT])))
    west_review = cycle.read(WEST_REVIEW)
    for name, expected in west_review["outputs_sha256"].items():
        path = cycle.ROOT / name
        assert not any(token in name for token in cycle.FORBIDDEN)
        assert cycle.file_sha(path) == expected, name
        inputs.add(path)
    cycle.register(DOC, RUN, ENTRY, "stage-coverage-after-short-pair",
                   dict(historical_physics_steps=57276, expected_new_boxes=574), inputs)


def combine(role, guard):
    old, original_boxes = cycle.load_coverage(baseline.previous.RUN, role, guard)
    checked, rebuilt, closed = baseline.previous.combine(role, guard)
    assert np.array_equal(rebuilt, original_boxes) and checked["route_index"] == old["route_index"]
    assert old["coverage"]["sha256"] == baseline.BASELINE_SHA
    assert len(original_boxes) == 20991 and old["source_routes"] == 96
    assert len(closed) == old["closed_identity_records"] == 72

    east_root, west_root = closed_additions()
    added_roots = [east_root, west_root]
    for root in added_roots:
        assert all(root["id"] != prev["id"] for prev in closed)
    source_results = cycle.read(east.RUN / f"{role}_result.json")
    assert source_results["root"] == east_root["id"] and source_results["native"] == source_results["native_attempts"] == 2
    assert source_results["native_physics_steps"] == 57276
    additions = cycle.read(MANIFEST)["added_routes"]
    groups = []
    for row, arm, side in zip(additions, source_results["arms"], east.ROLES, strict=True):
        path = cycle.ROOT / row["path"]
        assert path == east.RUN / side / "physics.f64"
        assert row["root_file"] == str(EAST_ROOT.relative_to(cycle.ROOT))
        assert row["outcome"] == arm["outcome"] == "collision" and not row["exclusion_only"]
        assert cycle.file_sha(path) == row["sha256"] == arm["telemetry_sha256"]
        assert row["historical_physics_steps"] == arm["physics"] == cycle.read(path.parent/"ACCOUNT.json")["physics"] > 0
        assert arm["complete_sha256"] is not None
        rows = np.fromfile(path, dtype="<f8").reshape(-1, 20)
        np.testing.assert_allclose(rows[:, 1], rows[:, 0] * east_root["physics_step_s"], rtol=0., atol=1e-8)
        assert east_root["hold_physics_steps"] == 100
        record = dict(row, physics=arm["physics"], root=row["root_file"], flags=[1., 0., 0., 1.])
        group = sweep.telemetry_boxes(record, guard, role == "audit")
        assert len(group) == row["coverage_boxes"]
        groups.append(np.asarray(group))
    assert list(map(len, groups)) == [288, 286]
    boxes = np.concatenate([original_boxes, *groups]).astype("<f8")
    assert len(boxes) == 21565
    routes = old["route_index"] + additions
    assert len(routes) == len({r["path"] for r in routes}) == 98
    offsets = old["coverage"]["group_offsets"] + list(accumulate(map(len, groups), initial=len(original_boxes)))[1:]
    assert len(offsets) == len(routes) + 1 and offsets[-1] == len(boxes)
    identities = {key + "_identity_boxes": old[key+"_identity_boxes"] + [[root[key], root[key]] for root in added_roots]
                  for key in ("start", "goal")}
    closures = [
        dict(root_id=east_root["id"], path=str(EAST_CLOSED.relative_to(cycle.ROOT)), outcome="double_collision",
             added_boxes=574, new_historical_routes=2),
        dict(root_id=west_root["id"], path=str(WEST_CLOSED.relative_to(cycle.ROOT)), outcome="offline_geometry_failure",
             added_boxes=0, new_historical_routes=0),
    ]
    return dict(identities, route_index=routes, source_routes=len(routes), route_boxes=len(boxes),
                exclusion_only=sum(row["exclusion_only"] for row in routes), closed_identity_records=len(closed)+2,
                added_closures=closures, added_routes=additions, group_offsets=offsets), boxes, (closed + added_roots)


def solve(auth, role):
    guard = cycle.worker_guard(RUN, auth, role)
    index, boxes, closed = combine(role, guard)
    assert auth["expected_new_boxes"] == len(boxes)-20991 == 574
    assert auth["historical_physics_steps"] == sum(r["historical_physics_steps"] for r in index["added_routes"])
    assert len(closed) == index["closed_identity_records"] == 74
    folder = RUN / role
    folder.mkdir()
    chunks = []
    for n, chunk in enumerate(np.array_split(boxes, 4)):
        path = folder / f"coverage_{n:02}.f64"
        path.write_bytes(chunk.tobytes())
        chunks.append(dict(file=path.name, boxes=len(chunk), sha256=cycle.file_sha(path)))
    index["coverage"] = dict(chunks=chunks, group_offsets=index.pop("group_offsets"),
                             sha256=cycle.runner.core.sha(boxes.tobytes()))
    return dict(index, state="STAGE_SHORT_PAIR_COVERAGE_AUDITED", new_historical_physics_steps=57276,
                native_initializations=0, native_physics_steps=0, model_calls=0, optimizer_steps=0)


def findings(result, status):
    title = "# 东西向 2.40 米候选结案后的排重\n\n"
    if result is None:
        status["coverage_state"] = "UPDATE_INCOMPLETE"
        return title + "覆盖更新缺测，已有原件及执行状态保留。 [执行](EXECUTION.json)\n"
    for row in result["coverage"]["chunks"]:
        main, audit = (RUN / role / row["file"] for role in east.ROLES)
        assert main.read_bytes() == audit.read_bytes()
    status.update(coverage_state="UPDATE_COMPLETE", source_routes=result["source_routes"],
                  route_boxes=result["route_boxes"], closed_identity_records=result["closed_identity_records"])
    return (title + "东根双碰撞轨迹共新增 574 盒。两根关闭身份纳入起终点和反向排除。"
            "索引共 98 条、21,565 盒、74 个关闭身份，13 条记录仅排除。"
            "主冷索引及全部四分卷逐字节一致。新增原生初始化、物理步、模型前向和学习为零。 [执行](EXECUTION.json)\n")


if __name__ == "__main__":
    mode, = sys.argv[1:]
    with patch.object(cycle, "READBACK", east.zero.static.VOLUME):
        if mode == "register":
            register()
        elif mode == "close":
            cycle.close(DOC, RUN, ENTRY, findings)
        elif mode == "recover_backup":
            cycle.archive(DOC, RUN, ENTRY, recovery=True)
        else:
            cycle.run_worker(DOC, RUN, ENTRY, mode, solve)
