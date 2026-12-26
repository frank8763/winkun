"""Add the verified central arrivals and both closed short-corridor identities."""

from itertools import accumulate
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_central_short_nnw_box_wall_post_endpoints as endpoints


nomination = endpoints.zero.static.nomination
cycle, baseline, screen, southwest = nomination.cycle, nomination.coverage, nomination.screen, nomination.previous
DOC = cycle.DOC / "remaining_regions_after_central_short_arrivals"
RUN = cycle.RUN / DOC.name
ENTRY = Path(__file__).resolve()
MANIFEST = endpoints.DOC / "COVERAGE_ADDITION.json"
CENTRAL_CLOSED = endpoints.DOC / "CLOSED_ROOT.json"
SOUTHWEST_CLOSED = southwest.DOC / "CLOSED_ROOT.json"
CENTRAL_ROOT = endpoints.zero.ROOT_FILE


def register():
    cycle.quiet()
    for block, field, state in (
        (baseline, "coverage_state", "UPDATE_COMPLETE"),
        (screen, "screen_state", "REGION_SCREEN_COMPLETE"),
        (southwest, "nomination_state", "CLOSED_NOMINATION_FAILURE"),
        (endpoints, "qualification_state", "ENDPOINT_GATE_NOT_MET"),
    ):
        status = cycle.verified_close(block.DOC)
        assert status["state"] == "INDEPENDENT_AUDIT_PASS" and status["main_and_cold_byte_identical"]
        assert status[field] == state
    inputs = cycle.coverage_inputs(baseline.DOC, baseline.RUN)
    sources = (
        (screen.DOC, [screen.RUN / f"{role}_result.json" for role in endpoints.ROLES]),
        (southwest.DOC, [SOUTHWEST_CLOSED, southwest.ROOT_FILE]),
        (endpoints.zero.DOC, [CENTRAL_ROOT]),
        (endpoints.DOC, [MANIFEST, CENTRAL_CLOSED, endpoints.DOC / "EXECUTION.json",
                         *(endpoints.RUN / f"{role}_result.json" for role in endpoints.ROLES),
                         *(endpoints.RUN / role / "ACCOUNT.json" for role in endpoints.ROLES),
                         *(cycle.ROOT / route["path"] for route in cycle.read(MANIFEST)["added_routes"])]),
    )
    for doc, originals in sources:
        inputs.update((*originals, *cycle.verified_index(doc, originals)))
    parent_auth = baseline.DOC / "AUTHORIZATION.json"
    inputs.add(parent_auth)
    for name, digest in cycle.read(parent_auth)["inputs_sha256"].items():
        assert not any(token in name for token in cycle.FORBIDDEN), name
        path = cycle.ROOT / name
        assert cycle.file_sha(path) == digest, name
        inputs.add(path)
    cycle.register(DOC, RUN, ENTRY, "stage-coverage-after-central-short-arrivals",
                   dict(historical_physics_steps=15199, expected_new_boxes=153), inputs)


def closed_roots(role):
    central, other = cycle.read(CENTRAL_ROOT), cycle.read(southwest.ROOT_FILE)
    arrival, offline = cycle.read(CENTRAL_CLOSED), cycle.read(SOUTHWEST_CLOSED)
    assert arrival["root"] == central and arrival["outcomes"] == ["arrival", "arrival"]
    assert not arrival["qualifies_safe_vs_nonarrival"] and arrival["eight_hold_pairs_added"] == 0
    assert offline["root"] == other and offline["failed_gates"] == ["geometry"]
    assert central["id"] != other["id"] and central["split"] == other["split"] == "training_only"
    admitted = cycle.read(screen.RUN / f"{role}_result.json")["admitted"]
    for row, root in zip(admitted, (other, central), strict=True):
        assert row["start_center"] == root["start"] and row["goal_center"] == root["goal"]
        assert row["yaw_deg"] == root["start_yaw_deg"] and row["span_m"] == root["span_m"]
    return central, other


def arrival_groups(additions, root, role, guard):
    proof = cycle.read(endpoints.RUN / f"{role}_result.json")
    assert proof["root"] == root["id"] and proof["native"] == proof["native_attempts"] == 2
    assert proof["native_physics_steps"] == 15199 and root["hold_physics_steps"] == 100
    groups = []
    for row, arm, side in zip(additions, proof["arms"], endpoints.ROLES, strict=True):
        path = cycle.ROOT / row["path"]
        assert path == endpoints.RUN / side / "physics.f64"
        assert row["root_file"] == str(CENTRAL_ROOT.relative_to(cycle.ROOT))
        assert row["outcome"] == arm["outcome"] == "arrival" and not row["exclusion_only"]
        assert cycle.file_sha(path) == row["sha256"] == arm["telemetry_sha256"]
        physics = row["historical_physics_steps"]
        assert physics == arm["physics"] == cycle.read(path.parent / "ACCOUNT.json")["physics"] > 0
        assert arm["complete_sha256"] is not None
        times = np.fromfile(path, dtype="<f8").reshape(-1, 20)[:, 1]
        np.testing.assert_allclose(times, np.arange(1, physics + 1) * root["physics_step_s"], rtol=0., atol=1e-8)
        record = dict(row, physics=physics, root=row["root_file"], flags=[0., 1., 0., 0.])
        boxes = baseline.sweep.telemetry_boxes(record, guard, role == "audit")
        assert len(boxes) == row["coverage_boxes"]
        groups.append(np.asarray(boxes))
    assert list(map(len, groups)) == [74, 79]
    return groups


def combine(role, guard):
    old, old_boxes = cycle.load_coverage(baseline.RUN, role, guard)
    checked, rebuilt, closed = baseline.combine(role, guard)
    assert np.array_equal(old_boxes, rebuilt) and len(old_boxes) == 21565
    assert len(closed) == old["closed_identity_records"] == 74 and old["source_routes"] == 98
    assert old["coverage"]["sha256"] == screen.BASELINE
    assert all(old[key] == checked[key] for key in ("route_index", "start_identity_boxes", "goal_identity_boxes"))
    assert old["coverage"]["group_offsets"] == checked["group_offsets"]
    central, other = closed_roots(role)
    added_roots = [central, other]
    assert not {root["id"] for root in added_roots}.intersection(root["id"] for root in closed)
    manifest = cycle.read(MANIFEST)
    assert manifest["closed_root_file"] == str(CENTRAL_CLOSED.relative_to(cycle.ROOT))
    additions = manifest["added_routes"]
    groups = arrival_groups(additions, central, role, guard)
    coverage = np.concatenate([old_boxes, *groups]).astype("<f8")
    routes = old["route_index"] + additions
    offsets = old["coverage"]["group_offsets"] + list(accumulate(map(len, groups), initial=len(old_boxes)))[1:]
    assert len(routes) == len({row["path"] for row in routes}) == 100
    assert len(offsets) == len(routes) + 1 and len(coverage) == offsets[-1] == 21718
    identities = {key + "_identity_boxes": old[key + "_identity_boxes"] + [[root[key], root[key]] for root in added_roots]
                  for key in ("start", "goal")}
    closures = [dict(root_id=root["id"], path=str(path.relative_to(cycle.ROOT)), outcome=outcome,
                     added_boxes=boxes, new_historical_routes=tracks)
                for root, path, outcome, boxes, tracks in (
                    (central, CENTRAL_CLOSED, "double_arrival", 153, 2),
                    (other, SOUTHWEST_CLOSED, "offline_geometry_failure", 0, 0),
                )]
    return dict(identities, route_index=routes, source_routes=len(routes), route_boxes=len(coverage),
                exclusion_only=sum(row["exclusion_only"] for row in routes), closed_identity_records=len(closed)+2,
                added_routes=additions, added_closures=closures, group_offsets=offsets), coverage, closed + added_roots


def solve(auth, role):
    guard = cycle.worker_guard(RUN, auth, role)
    index, coverage, closed = combine(role, guard)
    assert auth["expected_new_boxes"] == len(coverage) - 21565 == 153
    assert auth["historical_physics_steps"] == sum(row["historical_physics_steps"] for row in index["added_routes"])
    assert index["exclusion_only"] == 13 and len(closed) == index["closed_identity_records"] == 76
    folder = RUN / role
    folder.mkdir()
    chunks = []
    for number, values in enumerate(np.array_split(coverage, 4)):
        path = folder / f"coverage_{number:02}.f64"
        path.write_bytes(values.tobytes())
        chunks.append(dict(file=path.name, boxes=len(values), sha256=cycle.file_sha(path)))
    index["coverage"] = dict(chunks=chunks, group_offsets=index.pop("group_offsets"),
                             sha256=cycle.runner.core.sha(coverage.tobytes()))
    return dict(index, state="STAGE_CENTRAL_SHORT_ARRIVALS_COVERAGE_AUDITED", remaining_previously_admitted=0,
                new_historical_physics_steps=15199, native_initializations=0, native_physics_steps=0,
                model_calls=0, optimizer_steps=0)


def findings(result, status):
    title = "# 2.15／3.15 米区域筛查结案后的排重归档\n\n"
    if result is None:
        status["coverage_state"] = "UPDATE_INCOMPLETE"
        return title + "排重归档缺测，保留已有原件和执行记录。 [执行](EXECUTION.json)\n"
    for row in result["coverage"]["chunks"]:
        main, audit = (RUN / role / row["file"] for role in endpoints.ROLES)
        assert main.read_bytes() == audit.read_bytes()
    keys = ("source_routes", "route_boxes", "closed_identity_records", "remaining_previously_admitted")
    status.update(coverage_state="UPDATE_COMPLETE", **{key: result[key] for key in keys})
    return (title + "中央双到达轨迹分别新增 74／79 盒，西南离线失败增加零盒。两根均加入起终点和反向排除。"
            "索引共 100 条、21,718 盒、76 个关闭身份，13 条记录仅排除。"
            "主冷索引及四分卷逐字节一致，原区域筛查的两个准入走廊均结案。"
            "新增初始化、物理步、策略前向和学习均为零。 [执行](EXECUTION.json)\n")


if __name__ == "__main__":
    mode, = sys.argv[1:]
    with patch.object(cycle, "READBACK", endpoints.zero.static.VOLUME):
        if mode == "register":
            register()
        elif mode == "close":
            cycle.close(DOC, RUN, ENTRY, findings)
        elif mode == "recover_backup":
            cycle.archive(DOC, RUN, ENTRY, recovery=True)
        else:
            cycle.run_worker(DOC, RUN, ENTRY, mode, solve)
