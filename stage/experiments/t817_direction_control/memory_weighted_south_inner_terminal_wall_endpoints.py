"""Run exactly one frozen endpoint per policy on the qualified offset-grid source."""

from functools import partial
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import memory_weighted_offset_grid_topology_endpoints as template
import memory_weighted_next_root_round as cycle
import memory_weighted_south_inner_terminal_wall_static as static
import memory_weighted_south_inner_terminal_wall_zero as zero


DOC, RUN = cycle.DOC / (static.NAME + "_endpoints"), cycle.RUN / (static.NAME + "_endpoints")
ENTRY = Path(__file__).resolve()
previous, endpoints, metrics = template.previous, template.endpoints, template.metrics


def solve(auth, role):
    accepted = cycle.read(cycle.ROOT / auth["zero_step"][role])
    root = cycle.read(static.ROOT_FILE)
    assert accepted["qualified"] and accepted["root"] == root["id"]
    adapter = SimpleNamespace(open_training_session=partial(previous.open_qualified_session, accepted))
    lower, upper = zero.field_bounds(root)
    reset = SimpleNamespace(LOWER=lower, UPPER=upper, baseline=zero.baseline,
                            open_training_session=zero.open_training_session)
    with patch.multiple(previous, RUN=RUN, reset=reset), \
         patch.multiple(endpoints, DOC=DOC, RUN=RUN, zero=adapter, collect=previous.collect), \
         patch.object(previous.prior, "RUN", RUN), patch.object(metrics, "RUN", RUN):
        result = endpoints.solve(auth, role)
        result["state"] = "STAGE_SOUTH_INNER_TERMINAL_WALL_ENDPOINTS_AUDITED"
        result["progress_readback"] = metrics.describe_progress(auth)
        result["terminal_readback"] = previous.prior.terminal_progress(root["goal"])
        result["steering_readback"] = previous.steering_readback(auth)
    return result


def register():
    cycle.verified_close(zero.DOC)
    resume = zero.DOC / "TRANSPORT_RESUME_LAUNCH.json"
    if resume.exists():
        assert cycle.exited(cycle.read(resume))["Result"] == "success"
        cycle.verified_index(zero.DOC, [resume])
    assert cycle.read(zero.RUN/"main_result.json")["qualified"]
    packets = [zero.RUN / f"{role}_factory/ZERO_STEP.json" for role in ("main", "audit")]
    assert packets[0].read_bytes() == packets[1].read_bytes()
    auth = cycle.read(template.DOC / "AUTHORIZATION.json")
    config = {key: auth[key] for key in ("height_domain", "policies")}
    anchor = cycle.ROOT / previous.prior.ANCHOR_SOURCE
    assert cycle.file_sha(anchor) == previous.prior.ANCHOR_SHA256
    saved = {role: zero.RUN / f"{role}_result.json" for role in ("main", "audit")}
    originals = [*saved.values(), *packets, zero.DOC/"EXECUTION.json"]
    inputs = {cycle.ROOT / p for p in auth["inputs_sha256"]}
    inputs |= {anchor, static.ROOT_FILE, template.DOC/"AUTHORIZATION.json", *originals,
               *cycle.verified_index(zero.DOC, originals)}
    config.update(root_file=str(static.ROOT_FILE.relative_to(cycle.ROOT)),
                  zero_step={role: str(path.relative_to(cycle.ROOT)) for role,path in saved.items()})
    if resume.exists():
        inputs.add(resume)
    cycle.register(DOC, RUN, ENTRY, "stage-memory-weighted-south-inner-terminal-wall-endpoints",
                   config, inputs, endpoints=True)


def findings(result, status):
    title = "# 南内带单侧末段墙的冻结端点\n\n"
    if result is None:
        return title + "科学块未完成，保留已耗预算与缺测。 [执行](EXECUTION.json)\n"
    arms = result["arms"]
    assert result["native_attempts"] == len(arms) == 2
    assert result["native_physics_steps"] == sum(arm["physics"] for arm in arms) <= 69394
    reverse, different = result["qualifies_reverse"], result["qualifies_safe_vs_nonarrival"]
    status.update(native_initializations=result["native_initializations"], native=result["native"], native_attempts=2,
                  qualification_state=("REVERSE_ENDPOINT_PASS" if reverse
                                       else "SAME_DIRECTION_ENDPOINT" if different else "ENDPOINT_GATE_NOT_MET"))
    closed = dict(root=cycle.read(static.ROOT_FILE), outcomes=[r["outcome"] for r in arms],
                  reverse_qualified=reverse, qualifies_safe_vs_nonarrival=different)
    cycle.write(DOC / "CLOSED_ROOT.json", closed)
    added = []
    for role, arm in zip(("main", "audit"), arms, strict=True):
        path = RUN / role / "physics.f64"
        assert cycle.file_sha(path) == arm["telemetry_sha256"] and path.stat().st_size == arm["physics"]*160
        added.append(dict(path=str(path.relative_to(cycle.ROOT)), sha256=arm["telemetry_sha256"],
                          outcome=arm["outcome"], historical_physics_steps=arm["physics"],
                          coverage_boxes=(arm["physics"]+99)//100, exclusion_only=arm["complete_sha256"] is None,
                          root_file=str(static.ROOT_FILE.relative_to(cycle.ROOT))))
    cycle.write(DOC / "COVERAGE_ADDITION.json", dict(state="PENDING_CONTINUOUS_COVERAGE_UPDATE",
        previous_routes=86, previous_boxes=19077, added_routes=added, generated_coverage_boxes=0,
        closed_root_file=str((DOC/"CLOSED_ROOT.json").relative_to(cycle.ROOT))))
    step = ("反向门通过。核全量读回后接续另行登记的同前缀资格。"
            if reverse else "本根按实测结果结案。下轮先并入两条轨迹和关闭身份。同前缀资格须等待独立反向终局。")
    with (DOC / "NEXT.md").open("x", encoding="utf-8") as stream:
        stream.write("# 接续条件\n\n" + step + "\n")
    result_labels = dict(arrival="安全到达", collision="碰撞", timeout="超时", boundary="场界截停",
                         posture_domain_exit="姿态超域截停", missing="缺测")
    lines = ["| 策略 | 终局 | 物理步 | 仿真时间 | 最近目标距离 |",
             "| --- | --- | ---: | ---: | ---: |"]
    progress = result["progress_readback"]
    for name, arm, reading in zip(("T501","T786"), arms, progress["arms"], strict=True):
        lines.append(f"| {name} | {result_labels[arm['outcome']]} | {arm['physics']:,} | "
                     f"{arm['physics']*.002:.3f} 秒 | {reading['closest_goal_m']:.6f} 米 |")
    events = []
    for name, evidence in zip(("T501", "T786"), result["terminal_readback"], strict=True):
        close = evidence["closest"]
        near = evidence.get("first_entry_0.65m")
        line = f"{name} 最近点在第 {close['step']:,} 步，目标相对车头偏角 {close['heading_error_deg']:.3f}°。"
        if near is None:
            line += "全程未进入 0.65 米目标带。"
        else:
            retreat = evidence.get("retreat")
            line += f"第 {near['step']:,} 步进入 0.65 米带。"
            if retreat is not None:
                returned = "已恢复" if evidence["returned_to_prior_minimum"] else "未恢复"
                line += f"第 {retreat['step']:,} 步触发退离 0.15 米，终局前{returned}至退离前最近距离。"
        events.append(line)
    return (title + "\n".join(lines) + "\n\n" + "\n\n".join(events) + "\n\n"
            f"最大同时钟位置差 {progress['max_common_time_xy_gap_m']:.6f} 米。"
            f"异终局 {different}，反向资格 {reverse}。总物理步 {result['native_physics_steps']:,}。"
            "主冷读数逐字节一致，保留逐步原件，优化器更新为零。 [执行](EXECUTION.json)\n")


if __name__ == "__main__":
    role, = sys.argv[1:]
    with patch.object(cycle, "READBACK", static.screen.screen.volume.ENTRY):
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
