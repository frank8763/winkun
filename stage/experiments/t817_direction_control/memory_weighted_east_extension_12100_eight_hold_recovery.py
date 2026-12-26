"""Reconcile the completed eight-hold attempt without opening a native session."""

import fcntl
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
from unittest.mock import patch

import memory_weighted_east_extension_12100_eight_hold_audit as cold


entry, prior, geometry = cold.entry, cold.prior, cold.geometry
base = entry.short_recovery
cycle, core, require = entry.cycle, entry.core, entry.require
CODE = Path(__file__).resolve()
UNIT = "stage-east-extension-12100-eight-hold-audit-recovery.service"
AUTH = entry.DOC / "AUDIT_RECOVERY_AUTHORIZATION.json"
LAUNCH = entry.DOC / "AUDIT_RECOVERY_LAUNCH.json"
WORK = entry.RUN / "audit_recovery"
LOCKED_CODE = entry.DOC / "LOCKED_EVIDENCE" / CODE.name
ZERO = dict(native_initializations=0, native_physics_steps=0, optimizer_updates=0)


def checked():
    auth = cycle.read(AUTH)
    require(auth["state"] == "AUDIT_ONLY_REGISTERED" and auth["unit"] == UNIT
            and auth["entry_sha256"] == cycle.file_sha(CODE) == cycle.file_sha(LOCKED_CODE)
            and all(auth[key] == value for key, value in ZERO.items()), "audit_only_contract")
    entry.shared.verify_pins(auth["originals_sha256"])
    return auth


def calculate(role, deadline):
    gate = checked()
    cpu = {gate["role_cpus"][role]}
    require(os.sched_getaffinity(0) == cpu, "audit_role_cpu")
    auth, root, contexts = entry.locked_contract(allow_launch=True)
    _, logic, _, _ = entry.crossover.registered.modules()
    os.sched_setaffinity(0, cpu)
    entry.replay.install_offline_guard(logic)
    entry.east.open_training_session = core.setup_native = core.open_session = core.forbid
    torch = logic.L.torch
    torch.optim.Optimizer.__init__ = core.forbid
    require(torch.get_num_threads() == 1 and not torch.cuda.is_initialized(), "audit_offline_cpu")
    guard = cycle.runner.front.make_guard(deadline, audit=True)
    shared_arm = prior.audit_arm
    archived_comparison = geometry.compare_archives

    def audit_arm(contract, role, root, context, actor, torch, guard):
        return shared_arm(auth=contract, root=root, context=context, role=role,
                          actor=actor, torch=torch, guard=guard)

    def compare_archives(root):
        with patch.object(geometry, "entry", entry.short):
            return archived_comparison(root)

    with patch.object(prior, "audit_arm", audit_arm), patch.object(geometry, "compare_archives", compare_archives):
        result = cold.audit_pair(auth, root, contexts, role, logic, guard)
    require(result["native_physics_steps"] == gate["archived_physics_steps"], "archived_charges")
    cycle.write(WORK / f"{role}_result.json", result)


def original_status():
    launch = cycle.read(entry.DOC / "LAUNCH.json")
    status = cycle.read(entry.RUN / "PROGRESS.json")
    final = cycle.exited(launch)
    require(final["Result"] == "exit-code" and status["state"] == "INCOMPLETE"
            and (status["supervisor_pid"], status["supervisor_startticks"]) == (launch["pid"], launch["startticks"])
            and all(row["exited"] and cycle.service.startticks(row["pid"]) != row["startticks"]
                    for row in status["roles"].values()), "exited_original_roles")
    return status, final


def launch():
    cycle.quiet()
    require(not any(p.exists() for p in (AUTH, LAUNCH, WORK, LOCKED_CODE, entry.DOC / "EXECUTION.json")),
            "unique_recovery")
    original_status()
    auth, _, _ = entry.locked_contract(allow_launch=True)
    require("KeyError: 'arm'" in (entry.RUN / "main.stderr").read_text()
            and "os.sched_getaffinity(0)" in (entry.RUN / "audit.stderr").read_text(), "original_failure_identity")
    folder = entry.RUN / "arm_1"
    charged = (folder / "PHYSICS_COUNT.u8").stat().st_size
    require(charged == cycle.read(folder / "ACCOUNT.json")["physics"] <= auth["max_physics"]
            and (folder / "episode.npz").is_file() and (entry.RUN / "NATIVE_DONE.json").is_file()
            and list(entry.RUN.glob("arm_*")) == [folder], "single_completed_native_attempt")
    originals = [p for p in entry.RUN.rglob("*") if p.is_file()]
    originals += [p for p in entry.DOC.rglob("*") if p.is_file()]
    with LOCKED_CODE.open("xb") as stream:
        stream.write(CODE.read_bytes())
    cycle.write(AUTH, dict(state="AUDIT_ONLY_REGISTERED", unit=UNIT, entry_sha256=cycle.file_sha(CODE),
        role_cpus=auth["role_cpus"], archived_physics_steps=charged, **ZERO,
        reason="Recover the cold worker CPU binding and inherited audit argument order using original files.",
        originals_sha256={entry.pair.relative(p): cycle.file_sha(p) for p in sorted(originals)}))
    cycle.service.launch(UNIT.removesuffix(".service"), "14-15", 250, (CODE, "supervise"), LAUNCH)


def supervise():
    auth = cycle.read(entry.REGISTRATION)
    with (entry.RUN.parent / "dinner_model.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        used = int(subprocess.check_output(["du", "-sb", str(cycle.runner.supervisor.RUNS)]).split()[0])
        require(used + auth["run_bytes_max"] + auth["disk_reserve_bytes"] < auth["global_guard_bytes"]
                and shutil.disk_usage(cycle.ROOT).free > auth["min_free_bytes"], "recovery_disk_admission")
        resource.setrlimit(resource.RLIMIT_FSIZE, (auth["max_file_bytes"], auth["max_file_bytes"]))
        with patch.multiple(base, checked=checked, CODE=CODE, UNIT=UNIT, LAUNCH=LAUNCH, WORK=WORK):
            base.supervise()
        require(sum(p.stat().st_size for p in entry.RUN.rglob("*") if p.is_file()) <= auth["run_bytes_max"],
                "run_bytes_limit")


def close():
    cycle.quiet()
    checked()
    cycle.exited(cycle.read(LAUNCH))
    status, final = original_status()
    recovery = cycle.read(WORK / "EXECUTION.json")
    main, audit = (WORK / f"{role}_result.json" for role in ("main", "audit"))
    require(recovery["state"] == "AUDIT_ONLY_RECOVERY_PASS" and all(recovery[k] == v for k, v in ZERO.items())
            and main.read_bytes() == audit.read_bytes() and cycle.file_sha(main) == recovery["result_sha256"]
            and all(cycle.service.startticks(row["pid"]) != row["startticks"]
                    for row in recovery["roles"].values()), "verified_offline_recovery")
    result = cycle.read(main)
    status.update(state="INDEPENDENT_AUDIT_PASS", original_execution_state=status["state"],
                  original_systemd_final=final, identities_exited_verified=True, audit_only_recovery=recovery,
                  result_sha256=recovery["result_sha256"], main_and_cold_byte_identical=True)
    findings = entry.findings(result, status)
    findings += "\n原生仅执行一次。主算离线汇总的共享接口参数次序有误，冷审未通过 CPU 绑定校验。保留原日志、计步和轨迹。主算与冷审分别只读复算，零新增物理步、零优化器更新，结果逐字节一致。\n"
    cycle.write(entry.DOC / "EXECUTION.json", status)
    with (entry.DOC / "FINDINGS.md").open("x") as stream:
        stream.write(findings)
    with patch.object(cycle, "READBACK", entry.pair.volume.ENTRY):
        cycle.archive(entry.DOC, entry.RUN, entry.ENTRY)


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "launch":
        launch()
    elif mode == "supervise":
        supervise()
    elif mode == "close":
        close()
    else:
        calculate(mode, float(args[0]))
