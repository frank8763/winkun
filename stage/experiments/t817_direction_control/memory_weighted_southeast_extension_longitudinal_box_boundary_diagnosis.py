"""Read-only causal diagnosis of the two archived south-boundary stops."""

import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

import supervise_model_validation as supervisor

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261206/memory_weighted_fork/southeast_extension_longitudinal_box_boundary_diagnosis"
RUN = ROOT / "stage/runs/t817_direction_control/memory_weighted_fork/southeast_extension_longitudinal_box_boundary_diagnosis"
ENTRY = Path(__file__).resolve()


def tick(pid):
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]


def solve(auth, role):
    progress = json.loads((RUN / "PROGRESS.json").read_text())
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    endpoint = json.loads((ROOT / auth["endpoint_result"][role]).read_text())
    endpoint_run = ROOT / auth["endpoint_run"]
    telemetry = np.fromfile(endpoint_run / role / "physics.f64", dtype="<f8").reshape(-1, 20)
    expected = endpoint["arms"][0]["physics"]
    assert int(telemetry[-1, 0]) == expected
    lower_y = float(auth["field_lower_y"])
    target = np.asarray(auth["goal"], dtype=np.float64)
    y = telemetry[:, 3]
    first = int(np.flatnonzero(y < lower_y)[0])
    before = telemetry[first - 1]
    after = telemetry[first]
    if role == "main":
        distances = np.hypot(telemetry[:, 2] - target[0], telemetry[:, 3] - target[1])
        min_index = int(np.argmin(distances))
    else:
        distances = [math.hypot(float(row[2]) - target[0], float(row[3]) - target[1]) for row in telemetry]
        min_index = min(range(len(distances)), key=distances.__getitem__)
    result = dict(
        state="STAGE_SOUTHEAST_LONGITUDINAL_BOX_BOUNDARY_DIAGNOSIS",
        role=role,
        physics_rows=int(len(telemetry)),
        first_boundary_step=int(after[0]),
        first_boundary_time_s=round(float(after[1]), 6),
        previous_in_domain_step=int(before[0]),
        previous_in_domain_y_m=round(float(before[3]), 8),
        first_boundary_y_m=round(float(after[3]), 8),
        first_boundary_x_m=round(float(after[2]), 8),
        goal_distance_at_boundary_m=round(float(distances[first]), 8),
        minimum_goal_distance_m=round(float(distances[min_index]), 8),
        minimum_goal_distance_step=int(telemetry[min_index, 0]),
        collision_flag_at_boundary=bool(after[16]),
        arrival_flag_at_boundary=bool(after[17]),
        timeout_flag_at_boundary=bool(after[18]),
        stored_contact_flag_at_boundary=bool(after[19]),
        first_command_difference_decision=0,
        static_conditioned_south_margin_m=0.07519372,
        native_initializations=0,
        native_physics_steps=0,
        optimizer_steps=0,
    )
    (RUN / f"{role}_result.json").write_text(json.dumps(result, indent=2) + "\n")


def supervise(auth):
    RUN.mkdir(parents=True, exist_ok=True)
    status = dict(state="ADMISSION", supervisor_pid=os.getpid(), supervisor_startticks=tick(os.getpid()), roles={})
    (RUN / "PROGRESS.json").write_text(json.dumps(status, indent=2) + "\n")
    isolation = supervisor.wait_for_clear_cores(time.time() + auth["scout_limit_s"])
    status.update(state="ROLES_RUNNING", isolation_sampled_seconds=isolation,
                  roles_deadline_epoch=time.time() + auth["role_limit_s"])
    (RUN / "PROGRESS.json").write_text(json.dumps(status, indent=2) + "\n")
    children = {}
    try:
        for role, cpu in auth["role_cpus"].items():
            child = subprocess.Popen(["taskset", "-c", str(cpu), sys.executable, str(ENTRY), role],
                                     cwd=ROOT)
            children[role] = child
            status["roles"][role] = dict(pid=child.pid, startticks=tick(child.pid), cpu=cpu)
        while any(child.poll() is None for child in children.values()):
            supervisor.check_resources()
            if time.time() >= status["roles_deadline_epoch"]:
                raise TimeoutError("diagnosis wall cutoff")
            time.sleep(.1)
        assert all(child.returncode == 0 for child in children.values())
        status["state"] = "INDEPENDENT_AUDIT_PASS"
    except BaseException as exc:
        status.update(state="INCOMPLETE", error=repr(exc))
        raise
    finally:
        for child in children.values():
            if child.poll() is None:
                child.send_signal(signal.SIGTERM)
            child.wait()
        status["exit_epoch"] = time.time()
        status["roles"] = {role: dict(row, returncode=children[role].returncode, exited=True)
                           for role, row in status["roles"].items()}
        (RUN / "PROGRESS.json").write_text(json.dumps(status, indent=2) + "\n")


if __name__ == "__main__":
    auth = json.loads((DOC / "AUTHORIZATION.json").read_text())
    role, = sys.argv[1:]
    if role == "supervise":
        supervise(auth)
    else:
        solve(auth, role)
