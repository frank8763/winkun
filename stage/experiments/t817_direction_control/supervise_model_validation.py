"""Run the newly registered T817 model comparison once, with a cold audit."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "stage/runs"
RUN = RUNS / "t817_direction_control/model_validation"
DOC = ROOT / "stage/docs/day_20261205/t817_direction_control/model_validation"
ENTRY = Path(__file__).with_name("preflight.py")
ENTRY_ARGS = ()
SCOUT_WAIT_DEADLINE = None
PAUSE_ON_OVERLAP = False
sys.path.insert(0, str(ROOT / "stage/experiments/retention_memory"))
import resource_isolation


def save(name, data):
    output = RUN / name
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(output)


def verify_admission(auth):
    assert os.sched_getaffinity(0) == {14}
    for path, expected in auth["inputs_sha256"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected, path
    used = int(subprocess.check_output(["du", "-sb", str(RUNS)]).split()[0])
    assert used + auth["run_bytes_max"] + 128 * 2**20 < int(9.95 * 2**30)
    assert shutil.disk_usage(ROOT).free > 40 * 2**30
    main_limit = auth.get("main_limit_s", 45)
    audit_limit = auth.get("audit_limit_s", 45)
    assert time.time() + 100 + main_limit + audit_limit < auth["stop_epoch"]
    return used


def overlapping_pids():
    view = resource_isolation.snapshot()
    phase = view["phase_snapshot"]["phase_process_metadata_only"]
    other = view["other_compute_metadata"]
    return dict(
        phase=[p["pid"] for p in phase if p["stage_physical_overlap"]],
        other=[p["pid"] for p in other if p["physical_overlap_cpus"]],
    )


def check_resources():
    conflicts = overlapping_pids()
    if any(conflicts.values()):
        raise RuntimeError(f"PHYSICAL_CORE_OVERLAP {conflicts}")


def scout():
    if SCOUT_WAIT_DEADLINE is not None:
        return wait_for_clear_cores(SCOUT_WAIT_DEADLINE)
    started = time.monotonic()
    while True:
        check_resources()
        elapsed = time.monotonic() - started
        if elapsed >= 30:
            return elapsed
        time.sleep(min(0.5, 30 - elapsed))


def wait_for_clear_cores(deadline):
    clear_since = None
    while time.time() < deadline:
        if any(overlapping_pids().values()):
            clear_since = None
        else:
            now = time.monotonic()
            clear_since = now if clear_since is None else clear_since
            if now-clear_since >= 30:
                return now-clear_since
        time.sleep(0.25)
    raise TimeoutError("No continuously isolated 30-second resource window")


def supervise_child_resources(child, row, role_stop, progress):
    if not PAUSE_ON_OVERLAP:
        check_resources()
        return
    conflicts = overlapping_pids()
    if not any(conflicts.values()) or child.poll() is not None:
        return
    child.send_signal(signal.SIGSTOP)
    pause = dict(pause_epoch=time.time(), conflicts=conflicts)
    row.setdefault("resource_pauses", []).append(pause)
    save("PROGRESS.json", progress)
    pause["continuous_clear_seconds"] = wait_for_clear_cores(role_stop)
    if child.poll() is None:
        child.send_signal(signal.SIGCONT)
    pause["resume_epoch"] = time.time()
    save("PROGRESS.json", progress)


def run_once(role, progress, deadline, work_limit=45, result_file=None):
    started = time.monotonic()
    outer_limit = 30 + work_limit
    argv = [sys.executable, str(ENTRY), *ENTRY_ARGS]
    if role == "audit":
        argv.append("--audit")
    with (RUN / f"{role}.json").open("xb") as out, (RUN / f"{role}.stderr").open("xb") as err:
        with subprocess.Popen(argv, cwd=ROOT, stdout=out, stderr=err) as child:
            stat = Path(f"/proc/{child.pid}/stat").read_text()
            row = dict(pid=child.pid, startticks=stat.rsplit(")", 1)[1].split()[19],
                       start_epoch=time.time(), inner_model_limit_s=work_limit, outer_limit_s=outer_limit)
            role_stop = min(deadline, row["start_epoch"]+outer_limit)
            progress["roles"][role] = row
            try:
                save("PROGRESS.json", progress)
                # The entry samples isolation for at least 30 seconds before loading models.
                while child.poll() is None:
                    remaining = min(outer_limit - (time.monotonic() - started), deadline - time.time())
                    if remaining <= 0:
                        raise TimeoutError(f"{role.upper()}_TIME_LIMIT")
                    supervise_child_resources(child, row, role_stop, progress)
                    try:
                        child.wait(timeout=min(0.45, remaining))
                    except subprocess.TimeoutExpired:
                        pass
                if not PAUSE_ON_OVERLAP:
                    check_resources()
            except BaseException:
                if child.poll() is None:
                    child.kill()
                raise
            finally:
                row.update(returncode=child.wait(), elapsed_outer_seconds=time.monotonic() - started,
                           exit_epoch=time.time(), exited=True)
                save("PROGRESS.json", progress)
    if row["returncode"]:
        raise RuntimeError(f"{role.upper()}_EXIT_{row['returncode']}")
    return json.loads((RUN / (result_file or f"{role}.json")).read_text())


def on_stop(signum, _frame):
    raise RuntimeError(f"SUPERVISOR_SIGNAL_{signum}")


def main():
    with (RUN.parent / "dinner_model.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        RUN.mkdir()
        progress = dict(state="ADMISSION", supervisor_pid=os.getpid(), roles={},
                        native_physics_steps=0, optimizer_steps=0)
        signal.signal(signal.SIGTERM, on_stop)
        try:
            auth = json.loads((DOC / "AUTHORIZATION.json").read_text())
            main_limit = auth.get("main_limit_s", 45)
            audit_limit = auth.get("audit_limit_s", 45)
            native_limit = auth.get("max_physics", 0)
            optimizer_limit = auth.get("max_optimizer_steps", 0)
            result_files = auth.get("result_files", {})
            if native_limit:
                progress["native_physics_steps"] = None
            if optimizer_limit:
                progress["optimizer_steps"] = None
            file_limit = auth.get("max_file_bytes", 128 * 1024)
            resource.setrlimit(resource.RLIMIT_FSIZE, (file_limit, file_limit))
            progress["runs_bytes_before"] = verify_admission(auth)
            save("PROGRESS.json", progress)
            progress["scout_seconds"] = scout()
            original = run_once("main", progress, auth["stop_epoch"], main_limit, result_files.get("main"))
            progress["native_physics_steps"] = original["native_physics_steps"]
            progress["optimizer_steps"] = original["optimizer_steps"]
            save("PROGRESS.json", progress)
            audited = run_once("audit", progress, auth["stop_epoch"], audit_limit, result_files.get("audit"))
            timing = {"elapsed_seconds", "isolation_sampled_seconds"}
            assert {k: v for k, v in original.items() if k not in timing} == {
                k: v for k, v in audited.items() if k not in timing
            }, "MAIN_AUDIT_MISMATCH"
            for result, limit in ((original, main_limit), (audited, audit_limit)):
                assert result["elapsed_seconds"] <= limit
                assert 0 <= result["native_physics_steps"] <= native_limit
                assert 0 <= result["optimizer_steps"] <= optimizer_limit
            progress.update(state="INDEPENDENT_AUDIT_PASS", scientific_state=original["state"])
        except BaseException as exc:
            progress.update(state="INCOMPLETE", error=str(exc))
            raise
        finally:
            progress["exit_epoch"] = time.time()
            save("PROGRESS.json", progress)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--corrected", action="store_true", help="Use the separately registered compact-record repair attempt.")
    modes.add_argument("--joint-feasibility", action="store_true", help="Run the separately registered joint constraint witness.")
    modes.add_argument("--joint-command-box", action="store_true", help="Run the original finite command margin check.")
    modes.add_argument("--training-seed2-fork", action="store_true", help="Run the separately registered native training fork.")
    modes.add_argument("--training-seed2-runtime-repair", action="store_true", help="Finish the training fork after a pre-physics legacy loader failure.")
    modes.add_argument("--seed2-command-box", action="store_true", help="Check the independently audited seed-2 outcome under the locked margin.")
    modes.add_argument("--seed2-autonomous-panel", action="store_true", help="Run the locked four-start paired native evaluation.")
    modes.add_argument("--independent-stress-box", action="store_true", help="Apply the joint gate to the separately archived W-prime stress batch.")
    modes.add_argument("--independent-stress-polished", action="store_true", help="Resolve the W-prime box using the numerical working set.")
    modes.add_argument("--independent-stress-panel", action="store_true", help="Run paired autonomous evaluations on the W-prime batch.")
    modes.add_argument("--continual-two-batches", action="store_true", help="Compare matched continuous PPO updates.")
    modes.add_argument("--continual-two-batches-repair", action="store_true", help="Resume from the pre-optimizer guard correction.")
    modes.add_argument("--continual-autonomous-panel", action="store_true", help="Evaluate both continued PPO policies.")
    modes.add_argument("--g-seed0-pressure", action="store_true", help="Qualify the locked G pressure on the common 4/4 policy.")
    options = parser.parse_args()
    if options.corrected:
        RUN = RUN.with_name("model_validation_corrected")
        DOC = DOC.with_name("model_validation_corrected")
    if options.joint_feasibility:
        RUN = RUN.with_name("joint_feasibility")
        DOC = DOC.with_name("joint_feasibility")
        ENTRY = ENTRY.with_name("joint_feasibility.py")
    if options.joint_command_box:
        RUN = RUN.with_name("joint_command_box")
        DOC = DOC.with_name("joint_command_box")
        ENTRY = ENTRY.with_name("joint_command_box.py")
    if options.training_seed2_fork:
        RUN = RUN.with_name("seed2_training_fork")
        DOC = DOC.with_name("seed2_training_fork")
        ENTRY = ENTRY.with_name("seed2_training_fork.py")
    if options.training_seed2_runtime_repair:
        RUN = RUN.with_name("seed2_training_fork_runtime_repair")
        DOC = DOC.with_name("seed2_training_fork") / "runtime_repair"
        ENTRY = ENTRY.with_name("seed2_training_fork.py")
        ENTRY_ARGS = ("--repair",)
    if options.seed2_command_box:
        RUN = RUN.with_name("seed2_command_box")
        DOC = DOC.with_name("seed2_command_box")
        ENTRY = ENTRY.with_name("seed2_command_box.py")
    if options.seed2_autonomous_panel:
        RUN = RUN.with_name("seed2_autonomous_panel")
        DOC = DOC.with_name("seed2_autonomous_panel")
        ENTRY = ENTRY.with_name("seed2_autonomous_panel.py")
    if options.independent_stress_box:
        RUN = RUN.with_name("independent_stress_box")
        DOC = DOC.with_name("independent_stress_box")
        ENTRY = ENTRY.with_name("independent_stress_box.py")
    if options.independent_stress_polished:
        RUN = RUN.with_name("independent_stress_polished")
        DOC = DOC.with_name("independent_stress_polished")
        ENTRY = ENTRY.with_name("independent_stress_polished.py")
    if options.independent_stress_panel:
        RUN = RUN.with_name("independent_stress_panel")
        DOC = DOC.with_name("independent_stress_panel")
        ENTRY = ENTRY.with_name("independent_stress_panel.py")
    if options.continual_two_batches:
        RUN = RUN.with_name("continual_two_batches")
        DOC = DOC.with_name("continual_two_batches")
        ENTRY = ENTRY.with_name("continual_two_batches.py")
    if options.continual_two_batches_repair:
        RUN = RUN.with_name("continual_two_batches_runtime_repair")
        DOC = DOC.with_name("continual_two_batches") / "runtime_repair"
        ENTRY = ENTRY.with_name("continual_two_batches.py")
        ENTRY_ARGS = ("--repair",)
    if options.continual_autonomous_panel:
        RUN = RUN.with_name("continual_autonomous_panel")
        DOC = DOC.with_name("continual_autonomous_panel")
        ENTRY = ENTRY.with_name("continual_autonomous_panel.py")
    if options.g_seed0_pressure:
        RUN = RUN.with_name("g_seed0_pressure")
        DOC = DOC.with_name("g_seed0_pressure")
        ENTRY = ENTRY.with_name("g_seed0_pressure.py")
    main()
