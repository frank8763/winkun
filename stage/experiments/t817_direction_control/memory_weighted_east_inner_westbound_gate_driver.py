"""Register and close the fixed source's zero-step and two endpoint blocks."""

from pathlib import Path
import sys
import time

import memory_weighted_southwest_apron_driver as driver

ROOT, CODE = driver.ROOT, driver.CODE
DOC, RUN = ROOT / driver.DOC, ROOT / driver.RUN
SOURCE = "east_inner_westbound_gate_then_box_post"
STATIC = "east_inner_westbound_reference_audit"
ROOT_FILE = DOC / (SOURCE + "_static") / "ROOT.json"


def register(suffix):
    zero = suffix == "zero_step"
    key = SOURCE + "_" + suffix
    doc, run = DOC / key, RUN / key
    entry = ROOT / CODE / ("memory_weighted_" + key + ".py")
    assert not run.exists() and not (doc / "AUTHORIZATION.json").exists()
    parent = STATIC if zero else SOURCE + "_zero_step"
    parent_doc, parent_run = DOC / parent, RUN / parent
    receipt = driver.read(parent_doc / "BACKUP_READBACK_RECEIPT.json")
    assert receipt["state"] == driver.VERIFIED
    result = driver.read(parent_run / "main_result.json")
    assert result["static_qualified" if zero else "qualified"]
    assert (parent_run / "main_result.json").read_bytes() == (parent_run / "audit_result.json").read_bytes()
    template_dir = DOC / ("east_midband_post_then_wall_gate_" + suffix)
    template = driver.read(template_dir / "AUTHORIZATION.json")
    keys = ("geometry", "envelope", "height_domain", "evaluation_ids", "known_scenes", "known_integrals") if zero \
        else ("height_domain", "policies")
    auth = {k: template[k] for k in keys}
    auth["static" if zero else "zero_step"] = {role: str((parent_run / (role + "_result.json")).relative_to(ROOT))
                                                   for role in ("main", "audit")}
    paths = {ROOT / p for p in template["inputs_sha256"]}
    paths |= {entry, Path(__file__).resolve(), ROOT / CODE / "memory_weighted_block_readback.py", ROOT_FILE,
              doc / "PROTOCOL.md", parent_doc / "BACKUP_READBACK_RECEIPT.json", parent_doc / "RESTORE_INDEX.json",
              parent_doc / "EXECUTION.json", *(ROOT / p for p in auth["static" if zero else "zero_step"].values())}
    # The fixed static inputs and new adapter sources are also part of the lock.
    static_auth = driver.read(DOC / STATIC / "AUTHORIZATION.json")
    paths |= {ROOT / p for p in static_auth["inputs_sha256"]}
    paths.add(ROOT / CODE / "memory_weighted_east_midband_post_then_wall_gate_zero_step.py")
    paths.add(ROOT / CODE / ("memory_weighted_" + SOURCE + "_zero_step.py"))
    if zero:
        for role in ("main", "audit"):
            p = ROOT / driver.RUN / "east_midband_post_then_wall_gate_zero_step" / (role + "_result.json")
            v = driver.read(p)["reset"]
            auth["known_scenes"] = sorted(set(auth["known_scenes"]) | {v["scene_sha256"]})
            auth["known_integrals"] = sorted(set(auth["known_integrals"]) | {v["integration_sha256"]})
            paths.add(p)
    assert not any(t in str(p) for p in paths for t in ("dev_task6_00", "dev_task6_23", "dev_task6_21"))
    seconds, role_seconds = (240, 85) if zero else (520, 370)
    now = time.time()
    unit = "stage-memory-weighted-east-inner-west-gate-" + suffix.replace("_", "-")
    auth.update(state="REGISTERED_STAGE_" + key.upper(), unit=unit + ".service",
        root_file=str(ROOT_FILE.relative_to(ROOT)), role_cpus={"main": 14, "audit": 15},
        role_limit_s=role_seconds, start_epoch=now, stop_epoch=now+seconds, scout_wait_stop_epoch=now+120,
        transport_admission_limit_s=40, transport_limit_s=150, run_bytes_max=(2 if zero else 18)*2**20,
        max_file_bytes=192*1024 if zero else 8*2**20, max_initializations_per_role=1,
        max_native=0 if zero else 2, max_physics=0 if zero else 69394,
        max_optimizer_steps=0, max_sampling_calls=0, max_acceptance=0,
        inputs_sha256={str(p.relative_to(ROOT)): driver.file_sha(p) for p in sorted(paths)})
    if zero: auth["max_model_calls"] = 0
    driver.write(doc / "AUTHORIZATION.json", auth)
    driver.launch(unit, "14-15", seconds+5, (entry, "supervise"), doc / "LAUNCH.json")


def close(suffix):
    key = SOURCE + "_" + suffix
    zero = suffix == "zero_step"
    doc, run = DOC / key, RUN / key
    entry = ROOT / CODE / ("memory_weighted_" + key + ".py")
    auth, launch = driver.read(doc / "AUTHORIZATION.json"), driver.read(doc / "LAUNCH.json")
    final = driver.properties(launch["unit"], ("MainPID", "ActiveState", "Result"))
    assert final["MainPID"] == "0" and final["ActiveState"] in ("inactive", "failed")
    status = driver.read(run / "PROGRESS.json")
    assert (launch["pid"], launch["startticks"]) == (status["supervisor_pid"], status["supervisor_startticks"])
    identities = [(launch["pid"], launch["startticks"])] + [(r["pid"], r["startticks"]) for r in status["roles"].values()]
    assert all(driver.startticks(pid) != ticks for pid, ticks in identities)
    status.update(systemd_final=final, identities_exited_verified=True)
    if status["state"] == "INDEPENDENT_AUDIT_PASS":
        assert (run / "main_result.json").read_bytes() == (run / "audit_result.json").read_bytes()
        result = driver.read(run / "main_result.json")
        status["result_sha256"] = driver.file_sha(run / "main_result.json")
        if zero:
            summary = f"原生零步资格：{result['qualified']}；{sum(result['gates'].values())}/{len(result['gates'])}门通过。每角色一次初始化，零物理与学习，实际全车场界余量{result['boundary_m']:.8f}米。"
            next_text = "零步和全原件读回通过后，另登记同一初态的T501、T786各一次。" if result["qualified"] else "零步失败，固定根封存，不启动端点。"
        else:
            summary = "\n".join(["| 冻结策略 | 终局 | 步数 |", "| --- | --- | ---: |",
                *[f"| {name} | {a['outcome']} | {a['physics']} |" for name, a in zip(("T501", "T786"), result["arms"], strict=True)],
                "", f"总物理{sum(a['physics'] for a in result['arms'])}步。异终局：{result['qualifies_safe_vs_nonarrival']}；反向：{result['qualifies_reverse']}。"])
            next_text = ("反向完整终局通过；先完成全原件读回和资格复核，之后才可另行登记同前缀。" if result["qualifies_reverse"]
                         else "此固定根按实际同终局或删失结果结案，不重跑或移动本根；两条完整轨迹供下一有界区域块排重。")
            driver.write(doc / "CLOSED_ROOT.json", dict(root=driver.read(ROOT_FILE),
                outcomes=[a["outcome"] for a in result["arms"]], reverse_qualified=result["qualifies_reverse"]))
    else:
        summary = f"工程块未完成：{status['state']}，全部原件和缺测保留。"
        next_text = "先处理工程失败并核剩余预算，不把缺测计为终局。"
    driver.write(doc / "EXECUTION.json", status)
    (doc / "FINDINGS.md").write_text("# 东部内带西向墙门后箱柱\n\n" + summary +
        "\n\n主算与冷审、PID/startticks退出及资源合同见[执行](EXECUTION.json)。零学习，心跳保持停止。 [协议](PROTOCOL.md)\n")
    (doc / "NEXT.md").write_text("# 接续条件\n\n" + next_text + "心跳保持停止。\n")
    driver.launch(auth["unit"].removesuffix(".service") + "-backup", "14", 195,
        (ROOT / CODE / "memory_weighted_block_readback.py", doc, run, entry, "supervise"), doc / "TRANSPORT_LAUNCH.json")


if __name__ == "__main__":
    mode, suffix = sys.argv[1:]
    assert suffix in ("zero_step", "endpoints")
    {"register": register, "close": close}[mode](suffix)
