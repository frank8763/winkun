"""Close the Stage route screen and register or archive each stage of one frozen root."""

import hashlib
import importlib
from pathlib import Path
import sys
import time

import memory_weighted_southwest_apron_driver as driver

ROOT, DOC, RUN, CODE = driver.ROOT, driver.DOC, driver.RUN, driver.CODE
SCREEN = "remaining_regions_after_three_boxes"
SOURCE = "east_midband_post_then_wall_gate"
STATIC, ZERO, ENDPOINTS = (f"{SOURCE}_{mode}" for mode in ("static", "zero_step", "endpoints"))
READER = CODE / "memory_weighted_block_readback.py"
LOCAL_ENTRY = Path(__file__).resolve().relative_to(ROOT)


def entry(key):
    return CODE / f"memory_weighted_{key}.py"


def checked_archive(key):
    folder = DOC / key
    index = folder / "RESTORE_INDEX.json"
    receipt = driver.read(folder / "BACKUP_READBACK_RECEIPT.json")
    assert receipt["state"] == driver.VERIFIED and receipt["originals_deleted"] == 0
    assert driver.file_sha(index) == receipt["restore_index"]["sha256"]
    members = driver.read(index)["members"]
    assert receipt["members"] == len(members)
    for member in members:
        path = Path(member["path"])
        assert path.stat().st_size == member["bytes"] and driver.file_sha(path) == member["sha256"], path
    launch = driver.read(folder / "TRANSPORT_LAUNCH.json")
    assert driver.startticks(launch["pid"]) != launch["startticks"]
    assert driver.properties(launch["unit"], ("MainPID", "Result")) == {"MainPID": "0", "Result": "success"}
    return receipt


def finalize(key):
    folder, run = DOC / key, RUN / key
    auth = driver.read(folder / "AUTHORIZATION.json")
    launch = driver.read(folder / "LAUNCH.json")
    status = driver.read(run / "PROGRESS.json")
    service = driver.properties(launch["unit"], ("MainPID", "ActiveState", "Result"))
    assert service["MainPID"] == "0" and service["ActiveState"] in ("inactive", "failed")
    assert (launch["pid"], launch["startticks"]) == (status["supervisor_pid"], status["supervisor_startticks"])
    assert driver.startticks(launch["pid"]) != launch["startticks"]
    for role in status["roles"].values():
        assert driver.startticks(role["pid"]) != role["startticks"]
    status.update(systemd_final=service, identities_exited_verified=True)
    if status["state"] == "INDEPENDENT_AUDIT_PASS":
        main = run / "main_result.json"
        assert main.read_bytes() == (run / "audit_result.json").read_bytes()
        result = driver.read(main)
        status["result_sha256"] = driver.file_sha(main)
        if key == SCREEN:
            for role in ("main", "audit"):
                for part in result["coverage"]["chunks"]:
                    assert driver.file_sha(run / role / part["file"]) == part["sha256"]
            passages = []
            for arm in result["added_routes"]:
                passages.append(f"{arm['historical_physics_steps']:,} 步 → {arm['coverage_boxes']} 盒")
            text = (f"三矩形双到达根的两臂分别为{'、'.join(passages)}。最新覆盖共 {result['source_routes']} 条路线和 "
                    f"{result['route_boxes']:,} 个盒。原 54 格中 {result['admitted_count']} 格仍通过。"
                    "主冷结果与覆盖块逐字节一致，区域用于后续固定根离线资格。\n")
        elif key == STATIC:
            text = (f"固定训练根 `{result['root']}` 共通过 {sum(result['gates'].values())}/{len(result['gates'])} 项静态门。"
                    f"名义全车最小净空 {result['minimum_body_m']['nominal'][0]:.6f} 米，"
                    f"末段 {result['minimum_body_m']['terminal'][0]:.6f} 米。"
                    f"未通过项为 {', '.join(k for k,v in result['gates'].items() if not v) or '无'}。\n")
        elif key == ZERO:
            first, second = (run / f"{role}_factory/ZERO_STEP.json" for role in ("main", "audit"))
            assert first.read_bytes() == second.read_bytes()
            status["zero_step_original_sha256"] = driver.file_sha(first)
            for role in ("main", "audit"):
                assert driver.read(run / f"{role}_factory/CONSTRUCTION.json") == result["construction"]
            text = (f"原生零步通过 {sum(result['gates'].values())}/{len(result['gates'])} 项。"
                    f"完整结果、首包与积分逐字节一致，实测全车场界余量 {result['boundary_m']:.6f} 米。"
                    f"未通过项为 {', '.join(k for k,v in result['gates'].items() if not v) or '无'}。"
                    "每个角色一次初始化，零物理步。\n")
        else:
            assert result["native_attempts"] == 2 and result["optimizer_steps"] == 0
            arms = [dict(policy=name, **arm) for name,arm in zip(("T501", "T786"), result["arms"], strict=True)]
            outcomes = [arm["outcome"] for arm in arms]
            if result["qualifies_reverse"]:
                state = "qualified_reverse"
            elif result["qualifies_safe_vs_nonarrival"]:
                state = "qualified_forward"
            elif outcomes == ["arrival", "arrival"]:
                state = "closed_double_arrival"
            else:
                state = "closed_endpoint_pair"
            driver.write(folder / "CLOSED_ROOT.json", dict(
                state=state, root_file=auth["root_file"], root_id=result["root"], family=result["family"],
                endpoints=arms, qualifies_reverse=result["qualifies_reverse"],
                qualifies_safe_vs_nonarrival=result["qualifies_safe_vs_nonarrival"], result_sha256=status["result_sha256"]))
            text = "\n".join([
                f"固定训练根 `{result['root']}` 的两臂各运行一次。",
                "", "| 策略 | 终局 | 物理步 | 原生秒 |", "| --- | --- | ---: | ---: |",
                *[f"| {arm['policy']} | {arm['outcome']} | {arm['physics']:,} | {arm['physics'] * .002:.3f} |"
                  for arm in arms],
                "", f"共 {result['native_physics_steps']:,} 步。首个命令差出现在决策 {result['first_distinct_command_decision']}。"
                f"最大同时钟平面距离 {result['progress_readback']['max_common_time_xy_gap_m']:.6f} 米。"
                f"异终局资格 {result['qualifies_safe_vs_nonarrival']}，反向资格 {result['qualifies_reverse']}。\n",
            ])
    else:
        text = f"本块执行未完成，保留状态和原始日志。登记角色和监督均已退出，结果缺测。\n"
    driver.write(folder / "EXECUTION.json", status)
    with (folder / "FINDINGS.md").open("x") as file:
        file.write("# Stage 固定来源资格结果\n\n" + text +
                   f"\n含 SMT 连续隔离 {status.get('isolation_sampled_seconds', 0):.6f} 秒。登记身份已退出。\n")
    driver.launch(auth["unit"].removesuffix(".service") + "-backup", "14", 195,
                  (ROOT / READER, ROOT / folder, ROOT / run, ROOT / entry(key), "supervise"),
                  folder / "TRANSPORT_LAUNCH.json")


def register(key):
    folder = DOC / key
    assert not (folder / "AUTHORIZATION.json").exists() and not (RUN / key).exists()
    parent = {STATIC: SCREEN, ZERO: STATIC, ENDPOINTS: ZERO}[key]
    checked_archive(parent)
    parent_doc = DOC / parent
    parent_result = driver.read(RUN / parent / "main_result.json")
    if key != STATIC:
        assert parent_result["static_qualified" if key == ZERO else "qualified"]
    importlib.import_module(f"memory_weighted_{key}")
    root_file = DOC / STATIC / "ROOT.json"
    assert driver.read(root_file)["split"] == "training_only"
    inputs = {entry(key), READER, LOCAL_ENTRY, folder / "PROTOCOL.md", root_file}
    inputs.update(parent_doc / name for name in ("AUTHORIZATION.json", "EXECUTION.json", "RESTORE_INDEX.json", "BACKUP_READBACK_RECEIPT.json"))
    role_results = {role: str(RUN / parent / f"{role}_result.json") for role in ("main", "audit")}
    inputs.update(map(Path, role_results.values()))
    if key == STATIC:
        template = driver.read(DOC / "central_east_perpendicular_boxes_static/AUTHORIZATION.json")
        auth = {name: template[name] for name in ("geometry", "topology", "envelope", "height_domain", "evaluation_ids")}
        auth.update(region_run=str(RUN / parent), closed_root_file=str(parent_doc / "CLOSED_ROOTS.json"))
        inputs.update((folder / "TOPOLOGY.json", folder / "DESIGN_PREFLIGHT.json", parent_doc / "CLOSED_ROOTS.json"))
        for role in ("main", "audit"):
            inputs.update(RUN / parent / role / part["file"] for part in parent_result["coverage"]["chunks"])
    elif key == ZERO:
        template = driver.read(DOC / "central_east_perpendicular_boxes_zero_step_recovery2/AUTHORIZATION.json")
        auth = {name: template[name] for name in ("geometry", "envelope", "height_domain", "evaluation_ids",
                                                 "known_scenes", "known_integrals")}
        auth["static"] = role_results
        identity = RUN / "central_east_perpendicular_boxes_zero_step_recovery2/main_result.json"
        inputs.add(identity)
        reset = driver.read(identity)["reset"]
        for name, field in (("known_scenes", "scene_sha256"), ("known_integrals", "integration_sha256")):
            auth[name] = sorted(set(auth[name]) | {reset[field]})
        inputs.update(Path(p) for p in template["inputs_sha256"] if not p.startswith(str(RUN / "central_east_perpendicular_boxes_zero_step_recovery2/")))
    else:
        template = driver.read(DOC / "central_east_perpendicular_boxes_endpoints/AUTHORIZATION.json")
        auth = {name: template[name] for name in ("height_domain", "policies")}
        auth["zero_step"] = role_results
        inputs.update(map(Path, template["inputs_sha256"]))
        inputs.update(RUN / ZERO / f"{role}_factory/ZERO_STEP.json" for role in ("main", "audit"))
    for key_name in ("geometry", "topology", "envelope", "height_domain"):
        inputs.update(map(Path, auth.get(key_name, {}).values()))
    if "evaluation_ids" in auth:
        inputs.add(Path(auth["evaluation_ids"]))
    for module in tuple(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if file:
            path = Path(file).resolve()
            if path.is_relative_to(ROOT / "stage/experiments") and path.suffix == ".py":
                inputs.add(path.relative_to(ROOT))
    assert all(not any(sealed in str(path) for sealed in ("dev_task6_00", "dev_task6_23")) for path in inputs)
    pair = key == ENDPOINTS
    wall, worker = (520, 370) if pair else (240, 85)
    now = time.time()
    auth.update(state=f"REGISTERED_STAGE_{key.upper()}", unit="stage-memory-weighted-" + key.replace("_", "-") + ".service",
                root_file=str(root_file), role_cpus={"main": 14, "audit": 15}, role_limit_s=worker,
                start_epoch=now, stop_epoch=now + wall, scout_wait_stop_epoch=now + 120,
                transport_limit_s=150, transport_admission_limit_s=40,
                run_bytes_max=(18 if pair else 2) * 2**20, max_file_bytes=(8192 if pair else 192) * 1024,
                max_initializations_per_role=int(key != STATIC), max_native=2 if pair else 0,
                max_physics=69394 if pair else 0, max_optimizer_steps=0, max_sampling_calls=0, max_acceptance=0,
                inputs_sha256={str(p):driver.file_sha(p) for p in sorted(inputs)})
    if not pair:
        auth["max_model_calls"] = 0
    driver.write(folder / "AUTHORIZATION.json", auth)
    driver.launch(auth["unit"].removesuffix(".service"), "14-15", wall + 5,
                  (ROOT / entry(key), "supervise"), folder / "LAUNCH.json")


if __name__ == "__main__":
    mode, key = sys.argv[1:]
    {"register": register, "finalize": finalize}[mode](key)
