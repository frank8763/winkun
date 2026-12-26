"""Continue static completion after the zero-step CPU stop acknowledgement fault."""

import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import global_static_finish as finish

fixed, switch = finish.fixed, finish.switch
ENTRY = Path(__file__).resolve()
ORIGINAL_ENTRY = finish.ENTRY
OLD_PROGRESS = finish.PROGRESS
PROGRESS = fixed.RUNS / "global_static_finish_resume_progress.json"
finish.ENTRY = switch.ENTRY = ENTRY


def lease_check(lease, run):
    while True:
        expected = lease.page[0]
        if (run / "STOP").exists():
            raise InterruptedError("Stage stop")
        if expected == switch.PAUSED:
            time.sleep(.02)
            continue
        allowed = os.sched_getaffinity(0)
        if expected != lease.page[0]:
            continue
        if allowed != {expected}:
            # A stop can suspend the guard between its lease read and syscall.
            if lease.page[0] != expected:
                continue
            raise InterruptedError("Stage CPU lease mismatch")
        return


def pause(role):
    child = role["child"]
    if role["cpu"] is not None and child.poll() is None:
        # Close the user-space gate before signalling. Full stop is verified
        # before changing affinity or reopening the gate.
        role["page"][0] = switch.PAUSED
        role["last_cpu"], role["cpu"] = role["cpu"], None
        role["paused_at"] = time.monotonic()
        child.send_signal(signal.SIGSTOP)


def resume(role, cpu):
    child = role["child"]
    # SIGSTOP can be pending while an initial file read is in kernel sleep.
    # A complete thread-state sample avoids relying on a single wait event.
    stop_deadline = time.monotonic() + 6
    while child.poll() is None:
        try:
            tasks = list(Path(f"/proc/{child.pid}/task").iterdir())
            stopped = tasks and all((task / "stat").read_text().rsplit(")", 1)[1].split()[0] == "T"
                                    for task in tasks)
        except FileNotFoundError:
            stopped = False
        if stopped:
            if cpu not in switch.resource_sample()[0]:
                return
            original_resume(role, cpu)
            return
        if time.monotonic() >= stop_deadline:
            raise TimeoutError("Stage worker stop was not confirmed by every thread")
        time.sleep(.01)


original_resume = switch.resume
switch.pause = pause
switch.resume = resume
switch.Lease.check = lease_check


def campaign():
    plan = fixed.read(finish.PLAN)
    previous = fixed.read(OLD_PROGRESS)
    assert plan["source"] == fixed.sha(fixed.ROSTER)
    with (fixed.RUNS / ".static_finish_controller.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not PROGRESS.exists()
        deadline = time.monotonic() + plan["max_seconds"]
        status = {k: v for k, v in previous.items() if k not in ("error", "current", "current_run")}
        status.update(state="RUNNING", prior_progress=str(OLD_PROGRESS.relative_to(fixed.ROOT)),
                      zero_step_interruptions=[])
        for _, run in [(previous["current"], fixed.ROOT / previous["current_run"])]:
            interrupted = fixed.read(run / "PROGRESS.json")
            assert interrupted["state"] == "INCOMPLETE" and interrupted["native_attempts"] == interrupted["steps_recorded"] == 0
            status["zero_step_interruptions"].append(str(run.relative_to(fixed.ROOT)))
        fixed.base.write(PROGRESS, status)
        try:
            for phase in ("fresh", "recovery"):
                index = 0
                recover = phase == "recovery"
                for ids in plan[phase].values():
                    failures = 0
                    while True:
                        attempted = finish.recovery_attempts() if recover else finish.original_attempts()
                        pending = [name for name in ids if name not in attempted]
                        if not pending:
                            break
                        remaining = deadline - time.monotonic()
                        assert remaining >= 905, "Static completion wall limit"
                        free = finish.admission(remaining)
                        count = min(len(pending), len(free) - 1, finish.MAX_BATCH)
                        ctrl = 14 if 14 in free else max(free)
                        index += 1
                        name = f"panel_finish_{phase}_resume_{index:03d}"
                        units = subprocess.check_output(["systemctl", "--user", "list-units", "stage-*.service",
                                                         "--state=active,activating,deactivating", "--no-legend"], text=True)
                        assert not units.strip(), units
                        finish.register(name, pending[:count], plan, recover)
                        path = fixed.authorization(name)
                        cfg = fixed.read(path)
                        cfg["inputs"][str(ORIGINAL_ENTRY.relative_to(fixed.ROOT))] = fixed.sha(ORIGINAL_ENTRY)
                        fixed.base.write(path, cfg)
                        run = finish.folder(name)
                        status.update(current=name, current_run=str(run.relative_to(fixed.ROOT)))
                        fixed.base.write(PROGRESS, status)
                        rc = finish.run_batch(name, ctrl)
                        progress_path = run / "PROGRESS.json"
                        with finish.scope(name):
                            if progress_path.exists():
                                finish.report.closeout(name)
                        finish.report.write_report()
                        if rc:
                            progress = fixed.read(progress_path) if progress_path.exists() else {}
                            zero = (not (run / "GO.json").exists() and not list(run.glob("ATTEMPT_*.json"))
                                    and not list(run.glob("STEPS_*.u8")))
                            assert zero and failures < 2, (name, rc, progress)
                            failures += 1
                            status["zero_step_interruptions"].append(str(run.relative_to(fixed.ROOT)))
                            print(name, "zero-step exit", failures, flush=True)
                            continue
                        failures = 0
                        audit = fixed.read(run / "AUDIT.json")
                        assert audit["state"] == "AUDIT_PASS" and len(audit["rows"]) == count
                        status["audited"] += count
                        status["audited_physics"] += audit["new_physics"]
                        assert status["audited"] <= plan["max_native"]
                        assert status["audited_physics"] <= plan["max_physics"]
                        status["batches"].append(dict(name=name, outcomes=audit["outcomes"],
                                                      steps=audit["new_physics"]))
                        status["phases"][phase] = status["phases"].get(phase, 0) + count
                        fixed.base.write(PROGRESS, status)
                        print(name, audit["outcomes"], "total audited", status["audited"], flush=True)
            assert status["audited"] == plan["max_native"], status
            status.update(state="COMPLETE", current=None, current_run=None)
        except BaseException as exc:
            status.update(state="STOPPED", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            fixed.base.write(PROGRESS, status)


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "campaign":
        campaign()
    else:
        name, *args = args
        with finish.scope(name):
            if mode == "supervise":
                sys.exit(switch.supervise(name))
            if mode == "worker":
                switch.worker(name, int(args[0]), int(args[1]), float(args[2]))
            elif mode == "audit":
                switch.audit(name, int(args[0]))
            else:
                raise ValueError(mode)
