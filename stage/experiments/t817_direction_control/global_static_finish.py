"""Serial, bounded completion of the original static Stage panel."""

from collections import defaultdict
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import global_static_completion as fixed
import global_static_report as report
import global_static_wide8_switch as switch

ENTRY = Path(__file__).resolve()
ROOT, DOC = fixed.ROOT, fixed.DOC
RECOVERY = fixed.RUNS / "static_engineering_recovery"
PLAN = DOC / "STATIC_FINISH_PLAN.json"
PROTOCOL = DOC / "STATIC_FINISH_PROTOCOL.md"
PROGRESS = fixed.RUNS / "global_static_finish_progress.json"
WALL_SECONDS = 5400
MAX_BATCH = 7
original_folder = fixed.folder
original_attempts = fixed.consumed_attempts
switch.ENTRY = ENTRY


def folder(name):
    if name.startswith("panel_finish_recovery_"):
        return RECOVERY / f"global_static_{name}"
    return original_folder(name)


def recovery_attempts():
    rows = {}
    for path in sorted(RECOVERY.glob("global_static_*/ATTEMPT_*.json")):
        name = fixed.read(path)["id"]
        assert name not in rows, name
        rows[name] = path
    return rows


@contextmanager
def scope(name):
    with patch.object(fixed, "folder", folder):
        if name.startswith("panel_finish_recovery_"):
            with patch.object(fixed, "consumed_attempts", recovery_attempts):
                yield
        else:
            yield


def make_plan():
    assert not PLAN.exists() and not PROGRESS.exists()
    results = fixed.read(DOC / "STATIC_RESULTS.json")["ordered_results"]
    roster = {row["id"]: row for row in fixed.read(fixed.ROSTER)["tasks"]}
    fresh = defaultdict(list)
    restart = defaultdict(list)
    evidence = {}
    for row in results:
        result = row["T786"]
        name = row["id"]
        if result["outcome"] == "unattempted":
            fresh[row["cohort"]].append(name)
        elif result["outcome"] == "engineering_censored":
            restart[row["cohort"]].append(name)
            attempt = ROOT / result["attempt"]
            index = attempt.stem.split("_", 1)[1]
            progress = attempt.parent / "PROGRESS.json"
            ledger = attempt.with_name(f"STEPS_{index}.u8")
            assert fixed.read(attempt)["id"] == name
            assert fixed.read(progress)["state"] == "INCOMPLETE"
            assert not attempt.with_name(f"DONE_{index}.json").exists()
            assert ledger.stat().st_size == result["charged_steps"]
            evidence[name] = dict(attempt=result["attempt"], charged=result["charged_steps"],
                                  files={str(p.relative_to(ROOT)): fixed.sha(p) for p in (attempt, progress, ledger)})
    first_count = sum(map(len, fresh.values()))
    recover_count = sum(map(len, restart.values()))
    assert first_count == 289 and recover_count == 21
    maximum_steps = sum(roster[x]["step_cap"] for group in (fresh, restart) for ids in group.values() for x in ids)
    plan = dict(source=fixed.sha(fixed.ROSTER), fresh=fresh, recovery=restart, prior_interrupted=evidence,
                max_native=first_count + recover_count, max_fresh=first_count, max_recovery=recover_count,
                max_physics=maximum_steps, max_seconds=WALL_SECONDS, max_per_batch=MAX_BATCH)
    fixed.base.write(PLAN, plan)
    print("Locked static plan", plan["max_native"], "episodes", maximum_steps, "maximum physics steps", flush=True)


def register(name, ids, plan, recover):
    path = fixed.authorization(name)
    assert not path.exists() and not folder(name).exists()
    assert 0 < len(ids) <= MAX_BATCH and len(set(ids)) == len(ids)
    panel = fixed.read(fixed.ROSTER)
    roster = {r["id"]: r for r in panel["tasks"]}
    rows = [roster[x] for x in ids]
    assert len({r["cohort"] for r in rows}) == 1 and all(not r["T786"] for r in rows)
    kind = "recovery" if recover else "fresh"
    allowed = set(plan[kind][rows[0]["cohort"]])
    attempts = recovery_attempts() if recover else original_attempts()
    assert set(ids) <= allowed and set(ids).isdisjoint(attempts)
    inputs = dict(fixed.read(fixed.base.AUTH)["input_sha256"])
    deps = [ENTRY, Path(switch.__file__), fixed.ENTRY, fixed.ROSTER, fixed.base.ENTRY, fixed.base.AUTH,
            PLAN, PROTOCOL, Path(fixed.base.resources.resource_isolation.Phase.__file__)]
    deps.extend(Path(row["job"]["exact_snapshot"]) for row in rows)
    inputs.update({str(p.relative_to(ROOT)): fixed.sha(p) for p in deps})
    original = {x: plan["prior_interrupted"][x] for x in ids} if recover else {}
    for row in original.values():
        inputs.update(row["files"])
    limit = sum(r["step_cap"] for r in rows)
    cfg = dict(name=name, cohort=rows[0]["cohort"], unit=fixed.unit(name),
               assignment={8+i: [i] for i in range(len(ids))}, row_ids=ids,
               model=panel["policy"], max_native=len(ids), max_reset_checks=len(ids),
               max_physics=limit, wall_seconds=900, max_cpu_pause_seconds=switch.MAX_PAUSE_SECONDS,
               stage_cpus=switch.STAGE_CPUS, own_bytes=len(ids) * fixed.FILE_BYTES + limit + 8 * 2**20,
               inputs=inputs, optimizer_updates=0, purpose=kind, prior_interrupted=original)
    fixed.base.write(path, cfg)


def admission(remaining_seconds):
    deadline = time.monotonic() + min(120, remaining_seconds)
    while True:
        free, overlap = switch.resource_sample()
        if len(free) >= 2:
            return free
        if time.monotonic() >= deadline:
            raise RuntimeError(f"No isolated Stage compute and supervisor CPU: {overlap}")
        time.sleep(.25)


def run_batch(name, ctrl):
    args = ["systemd-run", "--user", "--wait", "--collect", "--unit=" + fixed.unit(name),
            "--slice=stageovernight.slice", "--working-directory=" + str(ROOT),
            "--property=AllowedCPUs=8-15", "--property=CPUAffinity=8-15",
            "--property=RuntimeMaxSec=905", "--property=TimeoutStopSec=5",
            "--property=KillMode=control-group", "--setenv=PYTHONDONTWRITEBYTECODE=1",
            "--setenv=OMP_NUM_THREADS=1", "--setenv=OPENBLAS_NUM_THREADS=1",
            "--setenv=MKL_NUM_THREADS=1", "--setenv=NUMEXPR_NUM_THREADS=1",
            "--setenv=CUDA_VISIBLE_DEVICES=", "/usr/bin/taskset", "-c", str(ctrl),
            sys.executable, "-B", str(ENTRY), "supervise", name]
    return subprocess.run(args, check=False).returncode


def campaign():
    plan = fixed.read(PLAN)
    assert plan["source"] == fixed.sha(fixed.ROSTER)
    with (fixed.RUNS / ".static_finish_controller.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not PROGRESS.exists()
        RECOVERY.mkdir(exist_ok=True)
        deadline = time.monotonic() + plan["max_seconds"]
        status = dict(state="RUNNING", phases={}, audited=0, audited_physics=0, batches=[])
        fixed.base.write(PROGRESS, status)
        try:
            for phase in ("fresh", "recovery"):
                index = 0
                completed = 0
                for _, ids in plan[phase].items():
                    offset = 0
                    while offset < len(ids):
                        remaining = deadline - time.monotonic()
                        assert remaining > 60, "Static completion wall limit"
                        free = admission(remaining)
                        count = min(len(ids) - offset, len(free) - 1, MAX_BATCH)
                        ctrl = 14 if 14 in free else max(free)
                        index += 1
                        name = f"panel_finish_{phase}_{index:03d}"
                        units = subprocess.check_output(["systemctl", "--user", "list-units", "stage-*.service",
                                                         "--state=active,activating,deactivating", "--no-legend"], text=True)
                        assert not units.strip(), units
                        register(name, ids[offset:offset + count], plan, phase == "recovery")
                        status.update(current=name, current_run=str(folder(name).relative_to(ROOT)))
                        fixed.base.write(PROGRESS, status)
                        rc = run_batch(name, ctrl)
                        with scope(name):
                            if (folder(name) / "PROGRESS.json").exists():
                                report.closeout(name)
                        report.write_report()
                        if rc:
                            raise RuntimeError(f"{name} exited {rc}")
                        audit = fixed.read(folder(name) / "AUDIT.json")
                        assert audit["state"] == "AUDIT_PASS" and len(audit["rows"]) == count
                        completed += count
                        offset += count
                        status["audited"] += count
                        status["audited_physics"] += audit["new_physics"]
                        assert status["audited"] <= plan["max_native"]
                        assert status["audited_physics"] <= plan["max_physics"]
                        status["batches"].append(dict(name=name, outcomes=audit["outcomes"],
                                                      steps=audit["new_physics"]))
                        status["phases"][phase] = completed
                        fixed.base.write(PROGRESS, status)
                        print(name, audit["outcomes"], "total audited", status["audited"], flush=True)
            assert status["audited"] == plan["max_native"]
            status.update(state="COMPLETE", current=None, current_run=None)
        except BaseException as exc:
            status.update(state="STOPPED", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            fixed.base.write(PROGRESS, status)


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "plan":
        make_plan()
    elif mode == "campaign":
        campaign()
    else:
        name, *args = args
        with scope(name):
            if mode == "supervise":
                sys.exit(switch.supervise(name))
            if mode == "worker":
                switch.worker(name, int(args[0]), int(args[1]), float(args[2]))
            elif mode == "audit":
                switch.audit(name, int(args[0]))
            else:
                raise ValueError(mode)
