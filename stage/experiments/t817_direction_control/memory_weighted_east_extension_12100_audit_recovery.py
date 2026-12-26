"""Rebind the two archived cylinder masks and redo the original offline audit."""

import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import memory_weighted_east_extension_12100_signed_steer_audit as cold

entry = cold.entry
cycle, core, require = entry.cycle, entry.core, entry.require
CODE = Path(__file__).resolve()
UNIT = "stage-east-extension-12100-audit-recovery.service"
AUTH = entry.DOC / "AUDIT_RECOVERY_AUTHORIZATION.json"
LAUNCH = entry.DOC / "AUDIT_RECOVERY_LAUNCH.json"
WORK = entry.RUN / "audit_recovery"
original_geometry = cold.geometry


def restored_cylinder_masks(root):
    model, data, ids, target = original_geometry(root)
    for post in root["posts"]:
        model.geom(post["name"]).conaffinity = 3
    for arm in (1, 2):
        witness = cycle.read(entry.RUN / f"arm_{arm}" / "WHEEL_MODEL.json")
        require(entry.model_receipt(model, ids, root["posts"]) == witness, "rebound_live_geometry_identity")
    return model, data, ids, target


def checked():
    auth = cycle.read(AUTH)
    require(auth["state"] == "AUDIT_ONLY_REGISTERED" and auth["unit"] == UNIT
            and auth["entry_sha256"] == cycle.file_sha(CODE)
            and auth["native_initializations"] == auth["native_physics_steps"] == auth["optimizer_updates"] == 0,
            "audit_recovery_contract")
    entry.shared.verify_pins(auth["originals_sha256"])
    return auth


def calculate(role, deadline):
    gate = checked()
    require(os.sched_getaffinity(0) == {gate["role_cpus"][role]}, "audit_role_cpu")
    auth, root, contexts = entry.locked_contract(allow_launch=True)
    _, logic, _, _ = entry.crossover.registered.modules()
    os.sched_setaffinity(0, {gate["role_cpus"][role]})
    entry.replay.install_offline_guard(logic)
    entry.east.open_training_session = core.setup_native = core.open_session = core.forbid
    torch = logic.L.torch
    torch.optim.Optimizer.__init__ = core.forbid
    require(torch.get_num_threads() == 1 and not torch.cuda.is_initialized(), "audit_offline_cpu")
    guard = cycle.runner.front.make_guard(deadline, audit=True)
    with patch.object(cold, "geometry", restored_cylinder_masks):
        cold.zero_geometry_contract(root, contexts[0]["source"])
        result = cold.audit_pair(auth, root, contexts, role, logic, guard)
    require(gate["archived_physics_steps"] == result["native_physics_steps"], "archived_charges")
    cycle.write(WORK / f"{role}_result.json", result)


def supervise():
    auth = checked()
    require(os.sched_getaffinity(0) == {14} and not WORK.exists(), "unique_recovery_supervisor")
    expires = time.time()+10
    while not LAUNCH.exists() and time.time() < expires:
        time.sleep(.05)
    identity = cycle.read(LAUNCH)
    require(identity["pid"] == os.getpid() and identity["unit"] == UNIT
            and identity["startticks"] == cycle.service.startticks(os.getpid()), "recovery_supervisor_identity")
    isolated = core.supervisor.wait_for_clear_cores(time.time()+120)
    WORK.mkdir()
    stop = time.time()+125
    roles = {}
    for role, cpu in auth["role_cpus"].items():
        with (WORK/f"{role}.stdout").open("xb") as stdout, (WORK/f"{role}.stderr").open("xb") as stderr:
            child = subprocess.Popen(["taskset", "-c", str(cpu), sys.executable, str(CODE), role, str(stop)],
                                     cwd=cycle.ROOT, stdout=stdout, stderr=stderr)
            ticks = cycle.service.startticks(child.pid)
            try:
                code = child.wait(timeout=max(.1, stop-time.time()))
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()
            roles[role] = dict(cpu=cpu, pid=child.pid, startticks=ticks, returncode=code)
            require(code == 0 and cycle.service.startticks(child.pid) != ticks, f"offline_role:{role}")
    main, cold_result = (WORK/f"{role}_result.json" for role in ("main", "audit"))
    require(main.read_bytes() == cold_result.read_bytes(), "recovery_main_cold_agreement")
    checked()
    cycle.write(WORK/"EXECUTION.json", dict(state="AUDIT_ONLY_RECOVERY_PASS", roles=roles,
        supervisor_pid=os.getpid(), supervisor_startticks=identity["startticks"], smt_isolation_seconds=isolated,
        native_initializations=0, native_physics_steps=0, optimizer_updates=0, main_and_cold_byte_identical=True,
        result_sha256=cycle.file_sha(main)))


def register_and_launch():
    cycle.quiet()
    require(not any(p.exists() for p in (AUTH, LAUNCH, WORK, entry.DOC/"EXECUTION.json")), "unique_audit_recovery")
    failed = cycle.exited(cycle.read(entry.DOC/"LAUNCH.json"))
    progress = cycle.read(entry.RUN/"PROGRESS.json")
    require(failed["Result"] == "exit-code" and progress["state"] == "INCOMPLETE"
            and all(row["exited"] and row["returncode"] == 1 and cycle.service.startticks(row["pid"]) != row["startticks"]
                    for row in progress["roles"].values()), "exited_original_science_roles")
    require(all("ContractViolation: wheel_model_geometry_binding" in (entry.RUN/f"{role}.stderr").read_text()
                for role in ("main", "audit")), "recovery_matches_mask_check")
    _, root, _ = entry.locked_contract(allow_launch=True)
    restored_cylinder_masks(root)
    original = [*entry.RUN.glob("arm_*/*"), *(entry.RUN/name for name in
                ("PROGRESS.json", "NATIVE_DONE.json", "main.stderr", "audit.stderr", "main.stdout", "audit.stdout")),
                *(entry.DOC/name for name in ("AUTHORIZATION.json", "NATIVE_LAUNCH_AUTHORIZATION.json", "LAUNCH.json"))]
    require(all(p.is_file() for p in original), "originals_preserved")
    charged = sum((entry.RUN/f"arm_{arm}"/"PHYSICS_COUNT.u8").stat().st_size for arm in (1, 2))
    require(charged == 32_411 and all((entry.RUN/f"arm_{arm}"/"episode.npz").is_file() for arm in (1, 2)),
            "exact_two_archived_arms")
    cycle.write(AUTH, dict(state="AUDIT_ONLY_REGISTERED", unit=UNIT, entry_sha256=cycle.file_sha(CODE),
        role_cpus=dict(main=14, audit=15), native_initializations=0, native_physics_steps=0,
        optimizer_updates=0, archived_physics_steps=charged, cylinder_conaffinity={"real_circle_obs_9":3,
        "real_circle_obs_10":3}, reason="Restore only the two cylinder masks in the offline model; match both live hashes.",
        originals_sha256={entry.pair.relative(p):cycle.file_sha(p) for p in original}))
    cycle.service.launch(UNIT.removesuffix(".service"), "14-15", 250, (CODE, "supervise"), LAUNCH)


if __name__ == "__main__":
    modes = sys.argv[1:]
    if modes == ["launch"]:
        register_and_launch()
    elif modes == ["supervise"]:
        supervise()
    else:
        role, deadline = modes
        calculate(role, float(deadline))
