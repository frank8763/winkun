"""Register and close the north-apron zero-step and frozen endpoint blocks."""

import hashlib
from pathlib import Path
import sys
import time

import memory_weighted_southwest_apron_driver as driver


ROOT, DOC, RUN, CODE = driver.ROOT, driver.DOC, driver.RUN, driver.CODE
SOURCE = "north_apron_eastbound_right_then_left_posts"
EAST = "east_outer_northbound_opposed_box_then_post"
ZERO, ENDPOINTS = "zero_step", "endpoints"
COUNTS = ("native_initializations", "native", "native_physics_steps", "model_calls",
          "optimizer_steps", "sampling_calls", "acceptance")


def verify_archive(doc):
    receipt = driver.read(doc / "BACKUP_READBACK_RECEIPT.json")
    index = driver.read(doc / "RESTORE_INDEX.json")
    assert receipt["state"] == driver.VERIFIED
    assert len(index["members"]) == receipt["members"]
    for row in index["members"]:
        src = ROOT / row["path"]
        assert src.stat().st_size == row["bytes"] and driver.file_sha(src) == row["sha256"]
    assert sum(row["bytes"] for row in index["members"]) == receipt["original_bytes"]


def register(suffix):
    key = f"{SOURCE}_{suffix}"
    doc, run = DOC / key, RUN / key
    entry = CODE / f"memory_weighted_{key}.py"
    assert entry.is_file() and not (doc / "AUTHORIZATION.json").exists() and not run.exists()
    parent = SOURCE if suffix == ZERO else f"{SOURCE}_{ZERO}"
    parent_doc, parent_run = DOC / parent, RUN / parent
    verify_archive(parent_doc)
    paths = {role: str(parent_run / f"{role}_result.json") for role in ("main", "audit")}
    main, audit = (Path(path).read_bytes() for path in paths.values())
    assert main == audit
    previous = driver.read(parent_run / "main_result.json")
    assert previous["static_qualified" if suffix == ZERO else "qualified"]
    template_doc = DOC / f"{EAST}_{suffix}"
    template = driver.read(template_doc / "AUTHORIZATION.json")
    root = DOC / SOURCE / "ROOT.json"
    assert previous["root"] == driver.read(root)["id"]
    fields = ("height_domain", "geometry", "evaluation_ids") if suffix == ZERO else ("height_domain", "policies")
    auth = {field: template[field] for field in fields}
    pins = {Path(p): sha for p, sha in template["inputs_sha256"].items() if p.endswith(".py")}
    if suffix == ZERO:
        old_zero_doc = DOC / f"{EAST}_{ZERO}_recovery"
        verify_archive(old_zero_doc)
        old_zero = RUN / old_zero_doc.name / "main_result.json"
        old_reset = driver.read(old_zero)["reset"]
        auth["known_scenes"] = sorted({*template["known_scenes"], old_reset["scene_sha256"]})
        auth["known_integrals"] = sorted({*template["known_integrals"], old_reset["integration_sha256"]})
        auth["envelope"] = driver.read(DOC / SOURCE / "AUTHORIZATION.json")["envelope"]
        auth["static"] = paths
        inputs = {Path(auth["evaluation_ids"]), old_zero,
                  *(Path(p) for field in ("geometry", "height_domain", "envelope") for p in auth[field].values())}
    else:
        auth["zero_step"] = paths
        auth["initial_identity"] = previous["reset"]
        inputs = {Path(path) for path in template["height_domain"].values()}
        inputs.update(Path(p) for p in template["inputs_sha256"] if p.endswith(".pt"))
        inputs.update((CODE / f"memory_weighted_{parent}.py",))
        inputs.update(parent_run / f"{role}_factory" / "ZERO_STEP.json" for role in paths)
    inputs.update(pins)
    inputs.update({root, doc / "PROTOCOL.md", entry, Path(__file__).resolve().relative_to(ROOT),
                   parent_doc / "BACKUP_READBACK_RECEIPT.json", parent_doc / "RESTORE_INDEX.json",
                   parent_doc / "EXECUTION.json", *(Path(p) for p in paths.values()),
                   CODE / "memory_weighted_block_readback.py",
                   CODE / "memory_weighted_southwest_apron_driver.py"})
    assert all(not any(x in str(p) for x in ("dev_task6_00", "dev_task6_23")) for p in inputs)
    hashes = {str(p): driver.file_sha(ROOT / p) for p in sorted(inputs)}
    assert all(hashes[str(p)] == sha for p, sha in pins.items())
    unit = "stage-memory-weighted-" + key.replace("_", "-")
    zero = suffix == ZERO
    auth.update(state=f"REGISTERED_STAGE_NORTH_APRON_RIGHT_THEN_LEFT_{suffix.upper()}",
                unit=unit + ".service", root_file=str(root), role_cpus={"main": 14, "audit": 15},
                role_limit_s=85 if zero else 370, transport_admission_limit_s=40, transport_limit_s=150,
                run_bytes_max=(2 if zero else 18) * 2**20, max_file_bytes=(192 * 2**10 if zero else 8 * 2**20),
                max_initializations_per_role=1, max_native=0 if zero else 2,
                max_physics=0 if zero else 69394, max_optimizer_steps=0, max_sampling_calls=0,
                max_acceptance=0, inputs_sha256=hashes)
    if zero:
        auth["max_model_calls"] = 0
    full = 240 if zero else 520
    now = time.time()
    auth.update(start_epoch=now, stop_epoch=now + full, scout_wait_stop_epoch=now + 120)
    driver.write(doc / "AUTHORIZATION.json", auth)
    driver.launch(unit, "14-15", full + 5, (ROOT / entry, "supervise"), doc / "LAUNCH.json")


def terminal_findings(result, suffix):
    if suffix == ZERO:
        ray = result["early_right_post_return"]
        failed = [key for key, passed in result["gates"].items() if not passed]
        return "\n".join((
            "# 北侧外带东向双柱原生零步",
            "",
            f"固定根零步资格 **{'通过' if result['qualified'] else '未通过'}**。"
            f"全车场界余量 {result['boundary_m']:.8f} 米，右柱实测第 {ray['ray']} 束 {ray['measured_m']:.8f} 米。"
            f"保持 48 束、120 维首包与实际积分。两角色零步原件逐字节一致。"
            f"{' 未过门为 ' + '、'.join(failed) + '。' if failed else ''}",
            "",
            "两次初始化，零完整回合、物理步、策略前向及学习。 [执行](EXECUTION.json)",
        ))
    a, b = result["arms"]
    return "\n".join((
        "# 北侧外带东向双柱固定端点",
        "",
        "| 冻结端点 | 终局 | 物理步 |",
        "| --- | --- | ---: |",
        f"| T501 | {a['outcome']} | {a['physics']:,} |",
        f"| T786 | {b['outcome']} | {b['physics']:,} |",
        "",
        f"首个实际命令差异在决策 {result['first_distinct_command_decision']}，"
        f"共有 {result['prefix_holds_exact']} 个完整持有。独立冷审核对原命令、场界、姿态、时钟和终局，"
        f"主冷结果逐字节一致。异终局资格 **{result['qualifies_safe_vs_nonarrival']}**，"
        f"反向资格 **{result['qualifies_reverse']}**。零优化器更新及额外验收。 [执行](EXECUTION.json)",
    ))


def close(suffix):
    key = f"{SOURCE}_{suffix}"
    doc, run = DOC / key, RUN / key
    entry = CODE / f"memory_weighted_{key}.py"
    auth, launch = (driver.read(doc / file) for file in ("AUTHORIZATION.json", "LAUNCH.json"))
    progress = driver.read(run / "PROGRESS.json")
    service = driver.properties(launch["unit"], ("MainPID", "ActiveState", "Result"))
    assert service["MainPID"] == "0" and service["ActiveState"] in ("inactive", "failed")
    assert (launch["pid"], launch["startticks"]) == (progress["supervisor_pid"], progress["supervisor_startticks"])
    identities = [(launch["pid"], launch["startticks"])]
    identities.extend((r["pid"], r["startticks"]) for r in progress["roles"].values() if "pid" in r)
    assert all(driver.startticks(pid) != ticks for pid, ticks in identities)
    progress.update(systemd_final=service, identities_exited_verified=True)
    if progress["state"] == "INDEPENDENT_AUDIT_PASS":
        file = run / "main_result.json"
        assert file.read_bytes() == (run / "audit_result.json").read_bytes()
        result = driver.read(file)
        assert all(driver.file_sha(ROOT / path) == sha for path, sha in auth["inputs_sha256"].items())
        progress["result_sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
        isolation = f"CPU14／15 含 SMT 连续隔离 {progress['isolation_sampled_seconds']:.3f} 秒。"
        if suffix == ZERO:
            originals = [(run / f"{role}_factory" / "ZERO_STEP.json").read_bytes() for role in ("main", "audit")]
            assert originals[0] == originals[1]
            assert result["native_initializations"] == 1 and all(result[k] == 0 for k in COUNTS[1:])
        else:
            assert result["native_initializations"] == result["native_attempts"] == 2
            assert result["native_physics_steps"] <= auth["max_physics"]
        findings = terminal_findings(result, suffix) + "\n\n" + isolation + " 登记进程均已退出。"
    else:
        findings = (
            "# 北侧外带东向双柱实验提前收尾\n\n"
            f"登记状态 {progress['state']}，原因见执行原件及日志。登记进程均已退出。"
            "保留预算、原件和缺测状态。 [执行](EXECUTION.json)"
        )
    driver.write(doc / "EXECUTION.json", progress)
    with (doc / "FINDINGS.md").open("x") as stream:
        stream.write(findings + "\n")
    transport = auth["unit"].removesuffix(".service") + "-backup"
    script = ROOT / CODE / "memory_weighted_block_readback.py"
    driver.launch(transport, "14", 195, (script, ROOT / doc, ROOT / run, ROOT / entry, "supervise"),
                  doc / "TRANSPORT_LAUNCH.json")


if __name__ == "__main__":
    action, block = sys.argv[1:]
    assert block in (ZERO, ENDPOINTS)
    {"register": register, "close": close}[action](block)
