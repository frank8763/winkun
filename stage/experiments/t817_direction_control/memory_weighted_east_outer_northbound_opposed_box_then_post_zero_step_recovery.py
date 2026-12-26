"""Complete the missing Stage zero-step main role against its sealed cold audit."""

import fcntl
import os
from pathlib import Path
import resource
import signal
import sys
import time
from unittest.mock import patch

import memory_weighted_east_outer_northbound_opposed_box_then_post_zero_step as original


runner, core, baseline = original.runner, original.core, original.baseline
supervisor = runner.supervisor
DOC = original.DOC.with_name(original.DOC.name + "_recovery")
RUN = original.RUN.with_name(DOC.name)
ENTRY = Path(__file__).resolve()


def open_training_session(session_type, worker, job, root, guard, charge, audit):
    import mujoco

    assert not audit and mujoco.get_mjcb_control() is None
    core.write(RUN / "main_factory" / "RESET_INTENT.json",
               dict(root=root["id"], seed=root["seed"], cap=root["cap"], native_physics_max=0))
    return original.BASE_OPEN(session_type, worker, job, root, guard, charge, audit)


def solve(auth):
    root = core.read(core.ROOT / auth["root_file"])
    bounds = root["field_xy_m"]
    assert bounds == {"lower": [-7., -10.], "upper": [9., 7.]}
    with patch.multiple(baseline, RUN=RUN, LOWER=tuple(bounds["lower"]), UPPER=tuple(bounds["upper"]),
                        inspect=original.inspect, open_training_session=open_training_session), patch.object(
        baseline.original, "eval_registry", original.evaluation_identities,
    ):
        result = baseline.solve(auth, "main")
    result["state"] = "STAGE_EAST_OUTER_OPPOSED_BOX_POST_ZERO_STEP_AUDITED"
    core.write(RUN / "main_result.json", result)


def supervise(auth):
    assert auth["role_cpus"] == {"main": 14}
    assert all(auth[name] == 0 for name in ("max_native", "max_physics", "max_model_calls", "max_optimizer_steps"))
    assert auth["max_initializations_per_role"] == 1
    with (RUN.parent / "dinner_model.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        RUN.mkdir()
        progress = dict(state="ADMISSION", roles={}, supervisor_pid=os.getpid(),
                        supervisor_startticks=runner.startticks(os.getpid()), role_cpus=auth["role_cpus"],
                        native_physics_steps=0, optimizer_steps=0, threads_per_role=1)
        signal.signal(signal.SIGTERM, supervisor.on_stop)
        try:
            resource.setrlimit(resource.RLIMIT_FSIZE, (auth["max_file_bytes"], auth["max_file_bytes"]))
            progress["runs_bytes_before"] = supervisor.verify_admission(auth)
            supervisor.save("PROGRESS.json", progress)
            progress["isolation_sampled_seconds"] = supervisor.wait_for_clear_cores(auth["scout_wait_stop_epoch"])
            deadline = min(auth["stop_epoch"], time.time() + auth["role_limit_s"])
            progress.update(state="ROLES_RUNNING", roles_deadline_epoch=deadline)
            supervisor.save("PROGRESS.json", progress)
            result = supervisor.run_once("main", progress, deadline, auth["main_limit_s"], "main_result.json")
            matches = {
                path: (RUN / path).read_bytes() == (core.ROOT / str(archived)).read_bytes()
                for path, archived in auth["retained_audit"].items()
            }
            assert set(matches) == {"main_result.json", "main_factory/ZERO_STEP.json"}
            supervisor.check_resources()
            assert sum(path.stat().st_size for path in RUN.rglob("*") if path.is_file()) <= auth["run_bytes_max"]
            progress.update(matches_retained_audit=matches, qualified=all(matches.values()) and result["qualified"])
            assert progress["qualified"], "RECOVERED_MAIN_MISMATCH"
            progress.update(state="INDEPENDENT_AUDIT_PASS", scientific_state=result["state"])
        except BaseException as exc:
            progress.update(state="INCOMPLETE", error=repr(exc))
            raise
        finally:
            progress["exit_epoch"] = time.time()
            supervisor.save("PROGRESS.json", progress)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    if role == "supervise":
        with patch.multiple(supervisor, RUN=RUN, DOC=DOC, ENTRY=ENTRY, ENTRY_ARGS=("main",),
                            PAUSE_ON_OVERLAP=True):
            supervise(auth)
    else:
        assert role == "main"
        solve(auth)
