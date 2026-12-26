"""Run the registered static gate for the locked eastbound layout."""

import json
from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_short_eastbound_tandem_post_box as candidate


cycle = candidate.cycle
DOC = cycle.DOC / "short_eastbound_tandem_post_box_static"
RUN = cycle.RUN / DOC.name
ROOT = DOC / "ROOT.json"
ENTRY = Path(__file__).resolve()
REVIEW = candidate.DOC / "OFFLINE_REVIEW.json"
VOLUME = candidate.west.previous.qualification.pair.volume.ENTRY


def verified_nomination():
    source = candidate.DOC / "ROOT.json"
    review = cycle.read(REVIEW)
    root = cycle.read(source)
    assert review["state"] == "INDEPENDENT_OFFLINE_REVIEW_COMPLETE" and review["lock_sha256"] == cycle.file_sha(source)
    assert len(review["gates"]) == 9 and all(review["gates"].values())
    assert root["split"] == "training_only" and root["id"] == candidate.ROOT_ID
    assert root["seed"] == candidate.SEED and root["goal"] == candidate.GOAL.tolist()
    pins = root["inputs_sha256"] | review["outputs_sha256"]
    for name, digest in pins.items():
        assert not any(token in name for token in cycle.FORBIDDEN)
        assert cycle.file_sha(cycle.ROOT / name) == digest, name
    process = cycle.read(candidate.RUN / "PROCESS.json")
    assert cycle.service.startticks(process["pid"]) != str(process["startticks"])
    assert (candidate.RUN / "main_result.json").read_bytes() == (candidate.RUN / "audit_result.json").read_bytes()
    return source, {cycle.ROOT / path for path in pins}


def register():
    cycle.quiet()
    assert not RUN.exists() and not (DOC / "AUTHORIZATION.json").exists()
    source, pins = verified_nomination()
    if not ROOT.exists():
        with ROOT.open("xb") as file:
            file.write(source.read_bytes())
    assert ROOT.read_bytes() == source.read_bytes()
    cycle.register(DOC, RUN, ENTRY, "stage-short-eastbound-tandem-post-box-static",
                   dict(root_id=candidate.ROOT_ID, root_sha256=cycle.file_sha(ROOT)),
                   pins | {source, ROOT, REVIEW, candidate.DOC / "FINDINGS.md"})


def solve(auth, role):
    guard = cycle.worker_guard(RUN, auth, role)
    guard()
    assert cycle.file_sha(ROOT) == auth["root_sha256"]
    root = cycle.read(ROOT)
    prior = cycle.read(candidate.west.DOC / "ROOT.json")
    result = candidate.solve(root, prior, role, guard)
    clean = json.loads(json.dumps(result, default=candidate.json_scalar, allow_nan=False))
    expected = cycle.read(candidate.RUN / f"{role}_result.json")
    consistent = clean == expected
    guard()
    return dict(**clean, state="SHORT_EASTBOUND_STATIC_AUDITED",
                equal_to_locked_nomination=consistent, static_qualified=consistent and all(clean["gates"].values()))


def findings(result, status):
    title = "# 东向 2.40 米串列双柱与左横箱静态资格\n\n"
    if result is None:
        status["qualification_state"] = "STATIC_INCOMPLETE"
        return title + "静态结果缺测，执行与原日志保留。 [执行](EXECUTION.json)\n"
    failures = [name for name, value in result["gates"].items() if not value]
    if not result["equal_to_locked_nomination"]:
        failures.append("differs_from_locked_nomination")
    if failures:
        status["qualification_state"] = "CLOSED_STATIC_FAILURE"
        cycle.write(DOC / "CLOSED_ROOT.json", dict(root=cycle.read(ROOT), failed_gates=failures))
        return title + f"静态失败，固定根已关闭。失败门为 {failures}。 [关闭](CLOSED_ROOT.json)\n"
    status["qualification_state"] = "STATIC_PASS_PENDING_ZERO_STEP"
    return (title + "九门通过，主算和冷审逐字节一致。早晚段保守分离下界 "
            f"{result['margins']['early']['margin_m']:.6f}／{result['margins']['late']['margin_m']:.6f} 米。"
            f"末段全车障碍净空 {result['sweeps']['terminal']['body_gap_m']:.6f} 米。"
            "原 48 束六探针共 288 束首返回匹配。零初始化、物理步、前向和学习。 [执行](EXECUTION.json)\n")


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
