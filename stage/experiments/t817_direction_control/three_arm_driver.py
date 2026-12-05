"""Advance the frozen overnight queue only from audited and backed-up inputs."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from three_arm_backup import RECEIPT_STATE, archive, sync
from three_arm_overnight import ARMS, DOC, OUTPUT, ROOT, paths


NIGHT = DOC / "overnight"
UNIT_PREFIX = "stage-t817-three-arm-"
ENV = ("CUDA_VISIBLE_DEVICES=", "PYTHONDONTWRITEBYTECODE=1", "OMP_NUM_THREADS=1",
       "OPENBLAS_NUM_THREADS=1", "MKL_NUM_THREADS=1", "NUMEXPR_NUM_THREADS=1")


def call(argv, deadline, limit=65):
    remaining = deadline-time.time()
    if remaining <= 0:
        raise TimeoutError("Overnight action deadline")
    return subprocess.check_output(argv, cwd=ROOT, text=True, timeout=min(limit, remaining)).strip()


def git_publish(files, message, deadline):
    scoped = [str(path.relative_to(ROOT)) for path in files if path.is_file()]
    assert scoped
    call(["git", "add", "--", *scoped], deadline)
    diff = call(["git", "diff", "--cached", "--name-only", "--", *scoped], deadline)
    if diff:
        call(["git", "commit", "--only", "-m", message, "--", *scoped], deadline)
    local = call(["git", "rev-parse", "HEAD"], deadline)
    last_error = None
    while time.time() < deadline:
        try:
            call(["git", "push", "origin", "HEAD:main"], deadline)
            remote = call(["git", "ls-remote", "origin", "refs/heads/main"], deadline).split()[0]
            assert remote == local, (remote, local)
            return local
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            last_error = exc
            time.sleep(min(3, max(0, deadline-time.time())))
    raise TimeoutError("Git publication deadline") from last_error


def activity(unit, deadline):
    raw = call(["systemctl", "--user", "show", unit,
                "-p", "ActiveState", "-p", "MainPID", "-p", "ControlGroup",
                "-p", "InvocationID", "-p", "Result"], deadline, limit=8)
    return dict(line.split("=", 1) for line in raw.splitlines())


def wait_exit(unit, doc, deadline):
    recorded = None
    while True:
        state = activity(unit, deadline)
        pid = int(state["MainPID"])
        if pid:
            try:
                stat = Path(f"/proc/{pid}/stat").read_text()
                cgroup = Path(f"/proc/{pid}/cgroup").read_text()
            except FileNotFoundError:
                continue
            ticks = stat.rsplit(")", 1)[1].split()[19]
            assert state["ControlGroup"] and state["ControlGroup"] in cgroup
            identity = dict(unit=unit, pid=pid, startticks=ticks, invocation_id=state["InvocationID"],
                            cgroup=state["ControlGroup"])
            if recorded is None:
                recorded = identity
                sync.save(doc/"ACTUAL_LAUNCH.json", identity)
            else:
                assert identity == recorded
        elif state["ActiveState"] in ("inactive", "failed"):
            sync.save(doc/"UNIT_EXIT.json", dict(unit=unit, state=state, checked_epoch=time.time()))
            return
        time.sleep(1)


def register(label, seeds, batch, previous, preflight, contract, root):
    doc, evidence = paths(label)
    auth_file = doc/"AUTHORIZATION.json"
    if auth_file.exists():
        return sync.read(auth_file)

    prep_doc, prep_run = paths(preflight)
    assert sync.read(prep_run/"PROGRESS.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    assert sync.read(prep_doc/"BACKUP_READBACK_RECEIPT.json")["state"] == RECEIPT_STATE
    inputs = dict(root["fixed_inputs_sha256"])
    scoped_paths = [prep_doc/"BACKUP_READBACK_RECEIPT.json", prep_run/"main_result.json",
                    NIGHT/"NIGHT_AUTHORIZATION.json", Path(__file__),
                    Path(__file__).with_name("three_arm_backup.py")]
    if previous:
        previous_doc, previous_run = paths(previous)
        assert sync.read(previous_run/"PROGRESS.json")["state"] == "INDEPENDENT_AUDIT_PASS"
        assert sync.read(previous_doc/"BACKUP_READBACK_RECEIPT.json")["state"] == RECEIPT_STATE
        result = sync.read(previous_run/"main_result.json")
        policies = {arm: result["checkpoints"][arm]["policy_sha256"] for arm in ARMS}
        scoped_paths += [previous_doc/"BACKUP_READBACK_RECEIPT.json", previous_run/"main_result.json"]
        scoped_paths += [previous_run/f"{arm}.pt" for arm in ARMS]
    else:
        policies = dict.fromkeys(ARMS, contract["inputs"]["reference_actor_sha256"])

    inputs.update({str(path.relative_to(ROOT)): sync.file_sha(path) for path in scoped_paths})
    for rel, sha in inputs.items():
        assert sync.file_sha(ROOT/rel) == sha, rel

    shared = batch["sampler"] == "shared"
    allowance = (18 if shared else 27)*2**20
    used = int(call(["du", "-sb", str(OUTPUT.parents[1])], root["all_stop"]).split()[0])
    assert used + allowance + root["minimum_margin_bytes"] < root["runs_admission_bytes"]
    assert shutil.disk_usage(ROOT).free > root["free_floor_bytes"]
    now = time.time()
    main_limit = 630 if shared else 900
    audit_limit = 210 if shared else 270
    scout_limit = 480
    stop = now+scout_limit+100+main_limit+audit_limit
    outer_stop = stop+495
    if stop > root["science_stop"] or outer_stop > root["all_stop"]:
        raise TimeoutError("Insufficient window for complete main, audit and backup budget")
    auth = dict(contract["protection"], state="REGISTERED_PROSPECTIVE_THREE_ARM_BLOCK",
        unit=f"{UNIT_PREFIX}{label}.service", preflight=False, required_preflight=preflight,
        shared=shared, previous_label=previous, seeds=seeds, initial_policy_sha256=policies,
        max_native=batch["training_count"]+batch["eval_count"], max_physics=batch["max_physics"],
        max_commands=batch["max_commands"], value_steps_per_arm=batch["value_adam_per_arm"],
        max_optimizer_steps=len(ARMS)*(batch["actor_adam_per_arm"]+batch["value_adam_per_arm"]),
        result_files=dict(main="main_result.json", audit="audit_result.json"), run_bytes_max=allowance,
        max_file_bytes=786432, transport_limit_s=480, main_limit_s=main_limit, audit_limit_s=audit_limit,
        start_epoch=now, stop_epoch=stop, outer_stop=outer_stop, scout_wait_stop_epoch=now+scout_limit,
        runs_bytes_before=used, inputs_sha256=inputs)
    assert not evidence.exists()
    doc.mkdir(exist_ok=True)
    with auth_file.open("x") as stream:
        json.dump(auth, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return auth


def launch(label, doc, auth):
    remaining = int(auth["stop_epoch"]-time.time())
    assert remaining > auth["main_limit_s"]+auth["audit_limit_s"]+130
    unit = auth["unit"]
    assert activity(unit, auth["outer_stop"])["MainPID"] == "0"
    entry = Path(__file__).with_name("three_arm_launch.py")
    command = ["systemd-run", "--user", f"--unit={unit}", "-p", f"WorkingDirectory={ROOT}",
               "-p", "MemoryMax=8G", "-p", "MemorySwapMax=0", "-p", "CPUQuota=100%",
               "-p", "AllowedCPUs=14", "-p", "Nice=19", "-p", f"RuntimeMaxSec={remaining}",
               "/usr/bin/env", *ENV, "taskset", "-c", "14", sys.executable, str(entry), label]
    # Save intent so that a driver restart can inspect this unit without duplicating it.
    with (doc/"LAUNCH_INTENT.json").open("x") as stream:
        json.dump(dict(unit=unit, epoch=time.time()), stream)
    call(command, auth["outer_stop"], limit=15)


def closeout(label, root, auth):
    doc, evidence = paths(label)
    deadline = min(root["all_stop"], auth["outer_stop"])
    final_file = doc/"REMOTE_HEAD.json"
    if final_file.exists():
        assert sync.read(doc/"BACKUP_READBACK_RECEIPT.json")["state"] == RECEIPT_STATE
        return sync.read(doc/"EXECUTION.json")["audit_pass"]
    wait_exit(auth["unit"], doc, deadline)
    progress_path = evidence/"PROGRESS.json"
    progress = sync.read(progress_path) if progress_path.exists() else {}
    main = sync.read(evidence/"main_result.json") if (evidence/"main_result.json").exists() else {}
    passed = progress.get("state") == "INDEPENDENT_AUDIT_PASS"
    arms = {}
    for arm, trace in main.get("traces", {}).items():
        entries = trace["actor"]
        arms[arm] = dict(main.get("verdicts", {}).get(arm, {}),
            accepted=sum(row["accepted"] for row in entries),
            projected=sum(len(row["iterations"]) > 1 for row in entries),
            restored_actor_and_adam=sum(not row["accepted"] for row in entries),
            mean_kl_max=max(row["final"]["kl_mean"] for row in entries),
            command_delta_max=max(row["final"]["max_executed_delta"] for row in entries),
            actor_update_attempts=len(entries), value_updates=len(trace["value"]),
            checkpoint=main["checkpoints"][arm])
    execution = dict(label=label, audit_pass=passed, state=progress.get("state", "NO_RESULT"),
                     error=progress.get("error"), seeds=auth["seeds"], unit=auth["unit"],
                     counts=main.get("duration_contract"), roles=progress.get("roles", {}),
                     arms=arms, main_seconds=main.get("elapsed_seconds"),
                     first_raw_proposals_equal=main.get("first_raw_proposals_equal"),
                     audit_seconds=sync.read(evidence/"audit_result.json")["elapsed_seconds"]
                     if (evidence/"audit_result.json").exists() else None)
    sync.save(doc/"EXECUTION.json", execution)
    git_publish([doc/name for name in ("AUTHORIZATION.json", "ACTUAL_LAUNCH.json", "LAUNCH_INTENT.json",
                 "UNIT_EXIT.json", "EXECUTION.json")], f"Record T817 overnight block {label}", deadline)

    files = [path for path in evidence.rglob("*") if path.is_file()]
    transport_stop_file = doc/"TRANSPORT_WINDOW.json"
    if not transport_stop_file.exists():
        sync.save(transport_stop_file, dict(stop_epoch=min(deadline-10, time.time()+auth["transport_limit_s"])))
    stop = sync.read(transport_stop_file)["stop_epoch"]
    archive(label, doc, files, auth["run_bytes_max"], stop)
    commit = git_publish(list(doc.glob("*.json"))+list(doc.glob("*.jsonl")),
                         f"Verify all Release members for T817 overnight block {label}", deadline)
    sync.save(final_file, dict(remote_main_verified=commit, backup=RECEIPT_STATE, epoch=time.time()))
    git_publish([final_file], f"Publish the final remote receipt for T817 {label}", deadline)
    return passed


def summarize(root, completed, missing, state):
    lines = ["# T817 三臂夜间配对", "", "| 序列 / 区块 | U 旧丢失 / 新到达 | K 旧丢失 / 新到达 | C 旧丢失 / 新到达 |",
             "|---|---|---|---|"]
    for label in completed:
        row = sync.read(paths(label)[0]/"EXECUTION.json")
        cells = []
        for arm in ARMS:
            found = row["arms"].get(arm)
            cells.append(f"{len(found['old_lost'])} / {'是' if found['new_safe'] else '否'}" if row["audit_pass"] else "缺测")
        lines.append("| "+" | ".join([label, *cells])+" |")
    lines += ["", "每区块目录的 EXECUTION.json 保存精确失例、更新和开销。三个学习种子序列使用同一个开发场地。",
              "", f"状态 **{state}**。", "", "缺测区块："+("、".join(missing) if missing else "无")+"。"]
    (NIGHT/"OVERNIGHT_RESULTS.md").write_text("\n".join(lines)+"\n")
    git_publish([NIGHT/"OVERNIGHT_RESULTS.md"], "Summarize the paired T817 overnight cohort", root["all_stop"])


def run(preflight):
    root = sync.read(NIGHT/"NIGHT_AUTHORIZATION.json")
    contract = sync.read(DOC/"DRAFT_CONTRACT.json")
    assert os.sched_getaffinity(0) == set(root["cpu"]) == {14}
    assert len(contract["prospective_seed_groups"]) == root["planned_sequences"] == 3
    assert (8+3*(18+27+27))*2**20 == root["max_reserved_bytes"]

    completed, missing = [], []
    for seq, groups in enumerate(contract["prospective_seed_groups"], 1):
        previous = None
        blocked = False
        for number, (seeds, batch) in enumerate(zip(groups, contract["batches"], strict=True), 1):
            label = f"s{seq}-b{number}"
            if blocked:
                missing.append(label)
                continue
            doc, evidence = paths(label)
            try:
                auth = register(label, seeds, batch, previous, preflight, contract, root)
            except TimeoutError:
                blocked = True
                missing.append(label)
                continue
            if not (doc/"LAUNCH_INTENT.json").exists() and not evidence.exists():
                git_publish([doc/"AUTHORIZATION.json"], f"Lock the prospective T817 {label} block", auth["scout_wait_stop_epoch"])
                launch(label, doc, auth)
            passed = closeout(label, root, auth)
            completed.append(label)
            previous = label
            blocked = not passed
            summarize(root, completed, missing, "区块已收尾，继续固定队列")

    summarize(root, completed, missing, "固定队列已结束")
    sync.save(NIGHT/"FIXED_COHORT_EXIT.json", dict(completed=completed, missing=missing, epoch=time.time()))
    git_publish([NIGHT/"FIXED_COHORT_EXIT.json"], "Publish the fixed overnight cohort receipt", root["all_stop"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", required=True)
    options = parser.parse_args()
    with (OUTPUT/"night_driver.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(options.preflight)
