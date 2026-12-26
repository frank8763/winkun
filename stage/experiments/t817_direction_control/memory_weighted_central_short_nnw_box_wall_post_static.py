"""Register and audit static qualification of the locked central short layout."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_central_short_nnw_box_wall_post as nomination


cycle = nomination.cycle
DOC = cycle.DOC / "central_short_nnw_box_wall_post_static"
RUN = cycle.RUN / DOC.name
ROOT = DOC / "ROOT.json"
ENTRY = Path(__file__).resolve()
VOLUME = nomination.coverage.east.zero.static.VOLUME


def register():
    cycle.quiet()
    assert not RUN.exists() and not (DOC / "AUTHORIZATION.json").exists()
    for block, field, expected in (
        (nomination.previous, "nomination_state", "CLOSED_NOMINATION_FAILURE"),
        (nomination.screen, "screen_state", "REGION_SCREEN_COMPLETE"),
        (nomination.coverage, "coverage_state", "UPDATE_COMPLETE"),
        (nomination, "nomination_state", "NOMINATION_PASS_PENDING_STATIC"),
    ):
        status = cycle.verified_close(block.DOC)
        assert status["state"] == "INDEPENDENT_AUDIT_PASS"
        assert status[field] == expected and status["main_and_cold_byte_identical"]

    source = nomination.ROOT_FILE
    source_auth = nomination.DOC / "AUTHORIZATION.json"
    auth = cycle.read(source_auth)
    root = cycle.read(source)
    assert cycle.file_sha(source) == auth["root_sha256"]
    assert root["split"] == "training_only" and root["id"] == nomination.ROOT_ID
    assert root["seed"] == nomination.SEED and root["family"] == nomination.FAMILY
    assert root["start"] == nomination.START.tolist() and root["goal"] == nomination.GOAL.tolist()
    assert root["reset"]["pose_xy_yaw"] == [*root["start"], nomination.YAW]
    assert root["reset"]["seed"] == root["seed"]

    inputs = {source, source_auth, nomination.DOC / "EXECUTION.json"}
    for role in ("main", "audit"):
        expected_path = nomination.RUN / f"{role}_result.json"
        result = cycle.read(expected_path)
        assert len(result["gates"]) == 9 and all(result["gates"].values())
        assert result["closed_identities"] == 75
        inputs.add(expected_path)
    inputs.update(cycle.verified_index(nomination.DOC, inputs))
    for name, digest in auth["inputs_sha256"].items():
        assert not any(token in name for token in cycle.FORBIDDEN), name
        path = cycle.ROOT / name
        assert cycle.file_sha(path) == digest, name
        inputs.add(path)
    inputs.update(cycle.coverage_inputs(nomination.coverage.DOC, nomination.coverage.RUN))

    if not ROOT.exists():
        with ROOT.open("xb") as file:
            file.write(source.read_bytes())
    assert ROOT.read_bytes() == source.read_bytes()
    cycle.register(DOC, RUN, ENTRY, "stage-central-short-nnw-box-wall-post-static",
                   dict(root_id=root["id"], root_sha256=auth["root_sha256"]), inputs | {ROOT})


def solve(auth, role):
    guard = cycle.worker_guard(RUN, auth, role)
    guard()
    assert cycle.file_sha(ROOT) == auth["root_sha256"]
    result = nomination.measure(cycle.read(ROOT), role, guard)
    expected = cycle.read(nomination.RUN / f"{role}_result.json")
    consistent = result == expected
    guard()
    return dict(result, state="STAGE_CENTRAL_SHORT_STATIC_AUDITED", equal_to_locked_nomination=consistent,
                static_qualified=consistent and all(result["gates"].values()))


def findings(result, status):
    title = "# 中央 112.5° 短西北向固定根静态资格\n\n"
    if result is None:
        status["qualification_state"] = "STATIC_INCOMPLETE"
        return title + "静态缺测，保留执行记录和原始日志。 [执行](EXECUTION.json)\n"
    failures = [name for name, value in result["gates"].items() if not value]
    if not result["equal_to_locked_nomination"]:
        failures.append("differs_from_locked_nomination")
    if failures:
        status["qualification_state"] = "CLOSED_STATIC_FAILURE"
        cycle.write(DOC / "CLOSED_ROOT.json", dict(root=cycle.read(ROOT), failed_gates=failures))
        return title + f"固定根静态资格失败并结案。失败门 {failures}。 [关闭](CLOSED_ROOT.json)\n"
    status["qualification_state"] = "STATIC_PASS_PENDING_ZERO_STEP"
    early, late = (result["margins"][key]["margin_m"] for key in ("early", "late"))
    nominal, terminal = (result["sweeps"][key]["body_gap_m"] for key in ("nominal", "terminal"))
    return (title + f"九门通过，主冷逐字节一致并复现离线提名。早晚段分离 {early:.6f}／{late:.6f} 米，"
            f"名义段和末段全车净空 {nominal:.6f}／{terminal:.6f} 米。"
            "原 48 束六探针逐束首返回匹配。新增初始化、物理步、策略和学习均为零。 [执行](EXECUTION.json)\n")


if __name__ == "__main__":
    mode, = sys.argv[1:]
    with patch.object(cycle, "READBACK", VOLUME):
        if mode == "register":
            register()
        elif mode == "close":
            cycle.close(DOC, RUN, ENTRY, findings)
        elif mode == "recover_backup":
            cycle.archive(DOC, RUN, ENTRY, recovery=True)
        else:
            cycle.run_worker(DOC, RUN, ENTRY, mode, solve)
