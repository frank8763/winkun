"""Once-only frozen endpoints on the audited North shallow oblique reset."""

from functools import partial
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import memory_weighted_north_shallow_three_posts_zero as zero
import memory_weighted_south_extension_rect8_eastbound_endpoints as endpoints
from memory_weighted_early_handoff_020 import describe


cycle, core = zero.cycle, endpoints.core
DOC = cycle.DOC / "north_shallow_three_posts_endpoints"
RUN = cycle.RUN / DOC.name
ENTRY = Path(__file__).resolve()
ROLES = tuple(endpoints.ROLE_WEIGHT)
POLICIES = ("T501", "T786")


def register():
    cycle.quiet()
    assert not (DOC / "AUTHORIZATION.json").exists() and not RUN.exists()
    zero_paths = [zero.RUN / f"{r}_result.json" for r in ROLES]
    packets = [zero.RUN / f"{r}_factory" / "ZERO_STEP.json" for r in ROLES]
    inputs = set()
    for block, gate in ((zero.static, "static_qualified"), (zero, "qualified")):
        status = cycle.verified_close(block.DOC)
        assert status["state"] == "INDEPENDENT_AUDIT_PASS" and status["main_and_cold_byte_identical"]
        results = [block.RUN / f"{r}_result.json" for r in ROLES]
        assert results[0].read_bytes() == results[1].read_bytes() and cycle.read(results[0])[gate]
        assert block.ROOT_FILE.read_bytes() == zero.ROOT_FILE.read_bytes()
        originals = [*results, block.ROOT_FILE, block.DOC / "AUTHORIZATION.json", block.DOC / "EXECUTION.json"]
        inputs |= set(originals) | set(cycle.verified_index(block.DOC, originals))
    inputs |= set(packets) | set(cycle.verified_index(zero.DOC, packets))
    assert packets[0].read_bytes() == packets[1].read_bytes()
    root = cycle.read(zero.ROOT_FILE)
    assert root["split"] == "training_only" and root["cap"] == 34697 and root["fork_decision"] == 0
    assert [len(cycle.read(packets[0])[k]) for k in ("integral", "packet", "execution_history")] == [203, 120, 3]
    model_specs = [root["frozen_model_provenance"][name] for name in POLICIES]
    assert cycle.ROOT / model_specs[1]["path"] == core.ADAPTED
    for item in model_specs:
        path = cycle.ROOT / item["path"]
        assert cycle.file_sha(path) == item["file_sha256"]
        inputs.add(path)
    zero_auth = cycle.read(zero.DOC / "AUTHORIZATION.json")
    for name, digest in zero_auth["inputs_sha256"].items():
        if name.endswith((".py", ".xml")):
            path = cycle.ROOT / name
            assert cycle.file_sha(path) == digest
            inputs.add(path)
    height = root["archive_geometry_paths"]["height_domain"]
    for name in height.values():
        path = cycle.ROOT / name
        assert cycle.file_sha(path) == root["inputs_sha256"][name]
        inputs.add(path)
    config = dict(root_file=str(zero.ROOT_FILE.relative_to(cycle.ROOT)), height_domain=height,
                  policies=[m["policy_sha256"] for m in model_specs],
                  zero_step={role: str(p.relative_to(cycle.ROOT)) for role, p in zip(ROLES, zero_paths, strict=True)},
                  snapshots={role: str(p.relative_to(cycle.ROOT)) for role, p in zip(ROLES, packets, strict=True)})
    cycle.register(DOC, RUN, ENTRY, "stage-north-shallow-three-posts-endpoints", config, inputs, endpoints=True)


def open_session(snapshot, proof, session_type, worker, job, root, guard, charge, audit):
    lower, upper = [tuple(x) for x in job["stage_field_xy"]]
    role = "audit" if audit else "main"
    with patch.multiple(zero.construction, LOWER=lower, UPPER=upper):
        session, reset, old, moved = zero.construction.open_training_session(
            session_type, worker, job, root, guard, charge, audit, evidence_folder=RUN / role)
    try:
        assert reset == core.inspect_reset(session) == proof["reset"] == snapshot["reset"]
        assert core.same(session.initial, np.asarray(snapshot["integral"], dtype=np.float64))
        assert core.same(session.env.data.qpos, np.asarray(snapshot["qpos"], dtype=np.float64))
        assert core.same(session.packet(), np.asarray(snapshot["packet"], dtype=np.float32))
        assert [np.asarray(a).tolist() for a in session.w.get(session.env)] == snapshot["execution_history"]
        assert not session.env._collision() and session.steps == session.env.data.time == 0
        return session, reset, old, moved, None
    except BaseException:
        session.close()
        raise


def solve(auth, role):
    snapshot = cycle.read(cycle.ROOT / auth["snapshots"][role])
    proof = cycle.read(cycle.ROOT / auth["zero_step"][role])
    reset = SimpleNamespace(open_training_session=partial(open_session, snapshot, proof))
    with patch.multiple(endpoints, DOC=DOC, RUN=RUN, zero=reset):
        result = endpoints.solve(auth, role)
    goal = cycle.read(zero.ROOT_FILE)["goal"]
    for name, arm in zip(ROLES, result["arms"], strict=True):
        path = RUN / name / "physics.f64"
        assert cycle.file_sha(path) == arm["telemetry_sha256"]
        data = np.fromfile(path, dtype="<f8").reshape(-1, endpoints.ROW_SIZE)
        if endpoints.inadmissible(arm["last_step"]):
            data = data[:-1]
        arm["target_progress"] = describe(data, goal, "terminal") if len(data) else None
    result["state"] = "STAGE_NORTH_SHALLOW_THREE_POSTS_ENDPOINTS_AUDITED"
    return result


def findings(result, status):
    title = "# 北侧浅斜三柱固定双端点\n\n"
    root = cycle.read(zero.ROOT_FILE)
    if result is None:
        counts = {}
        for role in ROLES:
            path = RUN / role / "physics.f64"
            if path.exists():
                counts[role] = path.stat().st_size // (8 * endpoints.ROW_SIZE)
        status.update(qualification_state="ENDPOINTS_INCOMPLETE", available_physics_rows=counts)
        cycle.write(DOC / "CLOSED_ROOT.json", dict(root=root, state="ENDPOINTS_INCOMPLETE",
                    available_physics_rows=counts))
        return title + "端点独审缺测，保留可核计步及日志。 [执行](EXECUTION.json)\n"
    arms = result["arms"]
    assert len(arms) == result["native_attempts"] == 2
    total = sum(arm["physics"] for arm in arms)
    assert total == result["native_physics_steps"] <= 69394
    attained = result["qualifies_safe_vs_nonarrival"]
    status.update(native_initializations=result["native_initializations"], native_attempts=2,
                  qualification_state="ENDPOINT_CONTRAST_PASS" if attained else "ENDPOINT_GATE_NOT_MET",
                  eight_hold_pairs_added=0)
    cycle.write(DOC / "CLOSED_ROOT.json", dict(root=root, outcomes=[arm["outcome"] for arm in arms],
                qualifies_safe_vs_nonarrival=attained, reverse_qualified=result["qualifies_reverse"],
                eight_hold_pairs_added=0))
    tracks = []
    for role, arm in zip(ROLES, arms, strict=True):
        path = RUN / role / "physics.f64"
        assert cycle.file_sha(path) == arm["telemetry_sha256"] and path.stat().st_size == arm["physics"]*160
        tracks.append(dict(path=str(path.relative_to(cycle.ROOT)), sha256=arm["telemetry_sha256"],
                      outcome=arm["outcome"], historical_physics_steps=arm["physics"],
                      coverage_boxes=(arm["physics"] + 99)//100, exclusion_only=arm["complete_sha256"] is None,
                      root_file=str(zero.ROOT_FILE.relative_to(cycle.ROOT))))
    cycle.write(DOC / "COVERAGE_ADDITION.json", dict(state="PENDING_CONTINUOUS_COVERAGE_UPDATE", added_routes=tracks,
                generated_coverage_boxes=0, closed_root_file=str((DOC / "CLOSED_ROOT.json").relative_to(cycle.ROOT))))
    labels = dict(arrival="安全到达", collision="碰撞", timeout="超时", boundary="场界截停",
                  posture_domain_exit="姿态超域截停", missing="缺测")
    lines = ["| 策略 | 终局 | 物理步 | 最近目标距 | 最近点偏角 |",
             "|---|---|---:|---:|---:|"]
    for name, arm in zip(POLICIES, arms, strict=True):
        point = arm["target_progress"]["closest"] if arm["target_progress"] else None
        distance = f"{point['distance_m']:.8f} 米" if point else "—"
        bearing = f"{point['bearing_deg']:.3f}°" if point else "—"
        lines.append(f"| {name} | {labels[arm['outcome']]} | {arm['physics']:,} | {distance} | {bearing} |")
    verdict = "通过" if attained else "未通过"
    lines += ["", f"合计 {total:,} 物理步，整回合异终局资格{verdict}，八持有新增 0。"
              "独审核全部执行命令和终局。 [执行](EXECUTION.json)"]
    return title + "\n".join(lines) + "\n"


if __name__ == "__main__":
    mode, = sys.argv[1:]
    with patch.object(cycle, "READBACK", zero.static.coverage.qualification.pair.volume.ENTRY):
        if mode == "register":
            register()
        elif mode == "close":
            cycle.close(DOC, RUN, ENTRY, findings)
        elif mode == "recover_backup":
            cycle.archive(DOC, RUN, ENTRY, recovery=True)
        else:
            with patch.multiple(endpoints.pair, DOC=DOC, RUN=RUN):
                cycle.run_worker(DOC, RUN, ENTRY, mode, solve, supervise=endpoints.pair.supervise)
