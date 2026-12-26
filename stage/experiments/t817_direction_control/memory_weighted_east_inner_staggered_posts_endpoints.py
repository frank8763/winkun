"""Collect the two frozen Stage endpoints once on the qualified eastbound reset."""

from functools import partial
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import memory_weighted_east_inner_staggered_posts_static as static
import memory_weighted_east_inner_staggered_posts_zero_step as zero
import memory_weighted_east_inner_westbound_gate_then_box_post_endpoints as previous
import memory_weighted_next_root_round as cycle


DOC, RUN = cycle.DOC / (static.NAME + "_endpoints"), cycle.RUN / (static.NAME + "_endpoints")
ENTRY = Path(__file__).resolve()
endpoints, metrics, core = previous.endpoints, previous.metrics, previous.core


def solve(auth, role):
    expected = cycle.read(cycle.ROOT / auth["zero_step"][role])
    assert expected["root"] == cycle.read(static.ROOT_FILE)["id"] and expected["qualified"]
    adapter = SimpleNamespace(open_training_session=partial(previous.open_qualified_session, expected))
    with patch.multiple(endpoints, DOC=DOC, RUN=RUN, zero=adapter, collect=previous.collect), \
         patch.object(previous, "RUN", RUN), patch.object(previous.prior, "RUN", RUN), \
         patch.object(metrics, "RUN", RUN):
        result = endpoints.solve(auth, role)
        result["state"] = "STAGE_EAST_INNER_STAGGERED_POSTS_ENDPOINTS_AUDITED"
        result["progress_readback"] = metrics.describe_progress(auth)
        result["terminal_readback"] = previous.prior.terminal_progress(cycle.read(static.ROOT_FILE)["goal"])
        result["steering_readback"] = previous.steering_readback(auth)
    return result


def register():
    cycle.verified_close(zero.DOC)
    contract = cycle.read(zero.RUN / "main_result.json")
    assert contract["qualified"] and (zero.RUN/"main_factory/ZERO_STEP.json").read_bytes() == (
                                      zero.RUN/"audit_factory/ZERO_STEP.json").read_bytes()
    template = cycle.read(previous.DOC / "AUTHORIZATION.json")
    config = {key: template[key] for key in ("height_domain", "policies")}
    assert cycle.file_sha(cycle.ROOT / previous.prior.ANCHOR_SOURCE) == previous.prior.ANCHOR_SHA256
    paths = {role: zero.RUN / f"{role}_result.json" for role in ("main", "audit")}
    originals = [*paths.values(), *(zero.RUN / f"{role}_factory/ZERO_STEP.json" for role in paths),
                 zero.DOC / "EXECUTION.json"]
    inputs = {cycle.ROOT / key for key in template["inputs_sha256"]}
    inputs |= {static.ROOT_FILE, previous.DOC / "AUTHORIZATION.json", *originals,
               *cycle.verified_index(zero.DOC, originals)}
    config.update(root_file=str(static.ROOT_FILE.relative_to(cycle.ROOT)),
                  zero_step={k: str(p.relative_to(cycle.ROOT)) for k,p in paths.items()})
    cycle.register(DOC, RUN, ENTRY, "stage-memory-weighted-east-inner-staggered-endpoints",
                   config, inputs, endpoints=True)


def findings(result, status):
    title = "# 东侧内带错列圆柱和末段箱体冻结端点\n\n"
    if result is None:
        return title + "工程执行未完成，保留已耗预算、原始轨迹和缺测。 [执行](EXECUTION.json)\n"
    assert result["native_attempts"] == 2 and result["native_physics_steps"] <= 69394
    root = cycle.read(static.ROOT_FILE)
    arms = result["arms"]
    status.update(native_initializations=result["native_initializations"], native=result["native"],
                  native_attempts=2, qualification_state=("REVERSE_ENDPOINT_PASS" if result["qualifies_reverse"]
                  else "SAME_DIRECTION_ENDPOINT" if result["qualifies_safe_vs_nonarrival"] else "ENDPOINT_GATE_NOT_MET"))
    cycle.write(DOC / "CLOSED_ROOT.json", dict(root=root, outcomes=[r["outcome"] for r in arms],
                reverse_qualified=result["qualifies_reverse"], qualifies_safe_vs_nonarrival=result["qualifies_safe_vs_nonarrival"]))
    renames = dict(arrival="安全到达", timeout="超时", collision="碰撞", boundary="场界截停",
                   posture_domain_exit="姿态超域截停", missing="缺测")
    lines = ["| 策略 | 终局 | 物理步 | 仿真时间 |", "| --- | --- | ---: | ---: |"]
    for name, arm in zip(("T501","T786"), arms, strict=True):
        lines.append(f"| {name} | {renames[arm['outcome']]} | {arm['physics']:,} | {arm['physics']*.002:.3f} 秒 |")
    report = result["progress_readback"]
    detail = (f"两臂共 {result['native_physics_steps']:,} 物理步，首个实际命令差位于决策"
              f" {result['first_distinct_command_decision']}，最大同时钟位置差 "
              f"{report['max_common_time_xy_gap_m']:.6f} 米。"
              f"异终局判定为 {result['qualifies_safe_vs_nonarrival']}，反向门为 {result['qualifies_reverse']}。"
              "保留完整逐步姿态、接触旗标、实际转向、首包和命令，主冷复核逐字节一致。"
              "优化器更新为零，心跳保持停止。 [执行](EXECUTION.json)\n")
    manifest = []
    for role, arm in zip(("main", "audit"), arms, strict=True):
        path = RUN / role / "physics.f64"
        assert cycle.file_sha(path) == arm["telemetry_sha256"] and path.stat().st_size == arm["physics"]*160
        manifest.append(dict(path=str(path.relative_to(cycle.ROOT)), sha256=arm["telemetry_sha256"],
            outcome=arm["outcome"], historical_physics_steps=arm["physics"], coverage_boxes=(arm["physics"]+99)//100,
            exclusion_only=arm["complete_sha256"] is None, root_file=str(static.ROOT_FILE.relative_to(cycle.ROOT))))
    cycle.write(DOC / "COVERAGE_ADDITION.json", dict(state="PENDING_CONTINUOUS_COVERAGE_UPDATE",
        previous_routes=80, previous_boxes=17478, added_routes=manifest, generated_coverage_boxes=0,
        closed_root_file=str((DOC/"CLOSED_ROOT.json").relative_to(cycle.ROOT))))
    next_step = ("反向门通过。完成全原件读回后，可以依据另行登记推进同前缀资格。"
                 if result["qualifies_reverse"] else
                 "本固定根已结案。下一轮筛查先并入两条轨迹与关闭身份，同前缀资格继续关闭。")
    (DOC/"NEXT.md").write_text("# 接续条件\n\n" + next_step + "\n", encoding="utf-8")
    return title + "\n".join(lines) + "\n\n" + detail


if __name__ == "__main__":
    role, = sys.argv[1:]
    if role == "register":
        register()
    elif role == "close":
        cycle.close(DOC, RUN, ENTRY, findings)
    elif role == "recover_backup":
        cycle.archive(DOC, RUN, ENTRY, recovery=True)
    else:
        assert cycle.file_sha(cycle.ROOT / previous.prior.ANCHOR_SOURCE) == previous.prior.ANCHOR_SHA256
        with patch.multiple(endpoints.pair, DOC=DOC, RUN=RUN):
            cycle.run_worker(DOC, RUN, ENTRY, role, solve, supervise=endpoints.pair.supervise)
