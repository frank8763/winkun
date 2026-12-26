"""Register, monitor and close the two bounded southwest qualification blocks."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
DOC = Path("stage/docs/day_20261206/memory_weighted_fork")
RUN = Path("stage/runs/t817_direction_control/memory_weighted_fork")
CODE = Path(__file__).parent.relative_to(ROOT)
SOURCE = "southwest_apron_single_post_release"
PYTHON = "/home/linghu/miniconda3/envs/mk_mujoco/bin/python3"
VERIFIED = "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def properties(unit, names):
    output = subprocess.check_output(["systemctl", "--user", "show", unit,
                                      *["-p" + name for name in names]], text=True)
    return dict(line.split("=", 1) for line in output.splitlines())


def startticks(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except FileNotFoundError:
        return None


def launch(unit, cpu_span, seconds, args, output):
    active = subprocess.check_output(["systemctl", "--user", "list-units", "stage-*.service",
                                      "--state=active,activating,deactivating", "--no-legend"], text=True)
    assert not active.strip(), active
    subprocess.run(["systemd-run", "--user", "--unit=" + unit, "--slice=stageovernight.slice",
                    "--working-directory=" + str(ROOT), "-pAllowedCPUs=" + cpu_span,
                    "-pMemoryMax=8589934592", "-pMemorySwapMax=0", f"-pRuntimeMaxSec={seconds}",
                    "--setenv=PYTHONDONTWRITEBYTECODE=1", "--setenv=OMP_NUM_THREADS=1",
                    "--setenv=OPENBLAS_NUM_THREADS=1", "--setenv=MKL_NUM_THREADS=1",
                    "--setenv=NUMEXPR_NUM_THREADS=1", "--setenv=CUDA_VISIBLE_DEVICES=",
                    "/usr/bin/taskset", "-c", "14", PYTHON, *(str(arg) for arg in args)], check=True)
    unit += ".service"
    info = properties(unit, ("MainPID", "AllowedCPUs", "MemoryMax", "MemorySwapMax", "ActiveState", "InvocationID"))
    pid = int(info["MainPID"])
    assert pid > 0 and info["ActiveState"] == "active"
    write(output, dict(unit=unit, pid=pid, startticks=startticks(pid), service=info, epoch=time.time()))


def register(suffix):
    key = SOURCE + "_" + suffix
    entry = CODE / ("memory_weighted_" + key + ".py")
    doc = DOC / key
    zero = suffix == "zero_step"
    parent = SOURCE if zero else SOURCE + "_zero_step"
    parent_doc, parent_run = DOC / parent, RUN / parent
    assert read(parent_doc / "BACKUP_READBACK_RECEIPT.json")["state"] == VERIFIED
    parent_result = read(parent_run / "main_result.json")
    assert parent_result["static_qualified" if zero else "qualified"]
    role_paths = {role: str(parent_run / f"{role}_result.json") for role in ("main", "audit")}
    previous_zero = DOC / "west_mid_wall_release_northbound_zero_step" / "AUTHORIZATION.json"
    previous_pair = DOC / "southeast_same_side_box_post_eastbound_endpoints" / "AUTHORIZATION.json"
    template = read(previous_zero if zero else previous_pair)
    keys = ("geometry", "height_domain", "t502_contract", "t827_contract", "known_scenes", "known_integrals") if zero else (
        "height_domain", "policies")
    auth = {name: template[name] for name in keys}
    auth["static" if zero else "zero_step"] = role_paths
    inputs = {Path(path) for path in template["inputs_sha256"]}
    if zero:
        west_reset = RUN / "west_mid_wall_release_northbound_zero_step" / "main_result.json"
        identity = read(west_reset)["reset"]
        auth["known_scenes"] = sorted(set(auth["known_scenes"]) | {identity["scene_sha256"]})
        auth["known_integrals"] = sorted(set(auth["known_integrals"]) | {identity["integration_sha256"]})
        inputs.add(west_reset)
    full_seconds, worker_seconds = (240, 85) if zero else (520, 370)
    unit = "stage-memory-weighted-" + key.replace("_", "-")
    root_file = DOC / SOURCE / "ROOT.json"
    inputs |= {root_file, doc / "PROTOCOL.md", entry, Path(__file__).relative_to(ROOT),
               CODE / "memory_weighted_block_readback.py", CODE / ("memory_weighted_" + parent + ".py"),
               parent_doc / "BACKUP_READBACK_RECEIPT.json", parent_doc / "RESTORE_INDEX.json",
               parent_doc / "EXECUTION.json", *map(Path, role_paths.values())}
    assert all(not any(t in str(path) for t in ("dev_task6_00", "dev_task6_23")) for path in inputs)
    auth.update(state="REGISTERED_STAGE_" + key.upper(), unit=unit + ".service",
                root_file=str(root_file), role_cpus={"main": 14, "audit": 15},
                role_limit_s=worker_seconds, transport_limit_s=150, transport_admission_limit_s=40,
                run_bytes_max=(2 if zero else 18)*2**20, max_file_bytes=(192*2**10 if zero else 8*2**20),
                max_initializations_per_role=1, max_native=0 if zero else 2, max_physics=0 if zero else 69394,
                max_optimizer_steps=0, max_sampling_calls=0, max_acceptance=0,
                inputs_sha256={str(path): file_sha(path) for path in sorted(inputs)})
    now = time.time()
    auth.update(start_epoch=now, stop_epoch=now+full_seconds, scout_wait_stop_epoch=now+120)
    write(doc / "AUTHORIZATION.json", auth)
    launch(unit, "14-15", full_seconds+5, (ROOT / entry, "supervise"), doc / "LAUNCH.json")


def close(suffix):
    key = SOURCE + "_" + suffix
    entry = CODE / ("memory_weighted_" + key + ".py")
    doc, run = DOC / key, RUN / key
    auth, identity = read(doc / "AUTHORIZATION.json"), read(doc / "LAUNCH.json")
    final = properties(identity["unit"], ("MainPID", "Result", "ActiveState"))
    assert final["MainPID"] == "0" and final["ActiveState"] in ("inactive", "failed"), final
    status = read(run / "PROGRESS.json")
    assert (identity["pid"], identity["startticks"]) == (status["supervisor_pid"], status["supervisor_startticks"])
    pids = [(identity["pid"], identity["startticks"]),
            *((row["pid"], row["startticks"]) for row in status["roles"].values())]
    assert all(startticks(pid) != ticks for pid, ticks in pids)
    status.update(systemd_final=final, identities_exited_verified=True)
    if status["state"] == "INDEPENDENT_AUDIT_PASS":
        main = run / "main_result.json"
        assert main.read_bytes() == (run / "audit_result.json").read_bytes()
        result = read(main)
        status["result_sha256"] = file_sha(main)
        if suffix == "zero_step":
            summary = (f"资格通过：{result['qualified']}。每角色一次初始化、零物理步和零学习。"
                       f"首包场界余量 {result['boundary_m']:.6f} 米。")
        else:
            summary = "\n".join([
                "| 冻结端点 | 终局 | 物理步 |", "| --- | --- | ---: |",
                *[f"| {name} | {arm['outcome']} | {arm['physics']} |"
                  for name, arm in zip(("T501", "T786"), result["arms"], strict=True)],
                "", f"异终局资格：{result['qualifies_safe_vs_nonarrival']}。反向资格：{result['qualifies_reverse']}。"
                f"首次不同命令决策：{result['first_distinct_command_decision']}。",
            ])
    else:
        summary = f"块提前收尾。科学状态为 `{status['state']}`，登记原件保留，缺测不计作合格终局。"
    write(doc / "EXECUTION.json", status)
    with (doc / "FINDINGS.md").open("x") as stream:
        stream.write("# 西南外缘西向单柱资格\n\n" + summary +
                     "\n\n两角色分别绑定 CPU 14 和 15。学习更新为零。 [合同](PROTOCOL.md) · [执行](EXECUTION.json)\n")
    unit = auth["unit"].removesuffix(".service") + "-backup"
    readback = ROOT / CODE / "memory_weighted_block_readback.py"
    launch(unit, "14", 195, (readback, ROOT / doc, ROOT / run, ROOT / entry, "supervise"),
           doc / "TRANSPORT_LAUNCH.json")


if __name__ == "__main__":
    mode, suffix = sys.argv[1:]
    assert suffix in ("zero_step", "endpoints")
    {"register": register, "close": close}[mode](suffix)
