"""Deterministic synthetic checks for the Stage projected-direction guard."""

import argparse
import dataclasses
import json
from pathlib import Path
import sys
import time

import numpy as np

import supervise_model_validation as supervisor
import three_arm_driver as driver
from three_arm_backup import sync
from t826_projection_guard import guarded_direction


ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261206/t826_projection_guard"
RUN = ROOT / "stage/runs/t817_direction_control/t826_projection_guard"
LABEL = "t826-projection-guard-synthetic"
UNIT = "stage-t826-projection-guard-synthetic.service"
ROLE_ARGS = ()
ENTRY = Path(__file__).resolve()


def run_tests():
    row = np.array([[1.0, 0.0, 0.0]])
    old = np.array([0.0, 2.0, 1.0])
    radius = 0.01
    exact_limits = dict(projector_uncertainty=0.0, max_row_residual=0.0)

    zero = guarded_direction(row, row, old, np.array([10.0, 0.0, 0.0]), radius, **exact_limits)
    assert zero.ppo_projection == "ZERO" and not zero.ppo_adjusted
    assert zero.status == "FINITE_CHECK_ELIGIBLE" and zero.row_max_residual == zero.ppo_slope == 0
    assert np.allclose(zero.direction, radius * old / np.linalg.norm(old), rtol=0, atol=2e-18)

    perturbation = np.finfo(np.float64).eps / 4
    small = guarded_direction(row, row, old, np.array([10.0, perturbation, 0.0]), radius, **exact_limits)
    assert small.ppo_projection == "UNRESOLVED" and not small.ppo_adjusted
    assert small.status == "FINITE_CHECK_ELIGIBLE" and small.ppo_slope_state == "POSITIVE"
    assert np.array_equal(small.direction, zero.direction)

    # Perturb the computed row basis enough to leave a spurious PPO component.
    noisy_basis = np.array([[1.0, perturbation, 0.0]])
    noisy_ppo = np.array([-1.0, -2 * perturbation, 0.0])
    noisy = guarded_direction(row, noisy_basis, old, noisy_ppo, radius,
                              projector_uncertainty=0.0, max_row_residual=1e-17)
    assert noisy.ppo_projection == "UNRESOLVED" and not noisy.ppo_adjusted
    assert noisy.status == "ORIGINAL_PPO_SLOPE_FAILED" and noisy.direction is None
    assert noisy.row_max_residual < 1e-17 and noisy.ppo_slope_state == "NEGATIVE"

    stable = guarded_direction(row, row, old, np.array([10.0, -1.0, 0.0]), radius, **exact_limits)
    assert stable.ppo_projection == "RESOLVED" and stable.ppo_adjusted
    assert stable.status == "FINITE_CHECK_ELIGIBLE" and stable.ppo_slope == 0
    assert np.array_equal(stable.direction, [0, 0, radius])

    scaled = guarded_direction(row, row, old, np.array([1e-200, -1e-200, 0]), radius, **exact_limits)
    assert scaled.ppo_projection == "RESOLVED" and scaled.ppo_adjusted
    assert scaled.status == "FINITE_CHECK_ELIGIBLE" and np.array_equal(scaled.direction, stable.direction)

    aligned = guarded_direction(row, row, old, np.array([10.0, 1.0, 0.0]), radius, **exact_limits)
    assert aligned.ppo_projection == "RESOLVED" and not aligned.ppo_adjusted
    assert aligned.ppo_slope_state == "POSITIVE" and aligned.status == "FINITE_CHECK_ELIGIBLE"

    wrong_basis = np.array([[0, 1.0, 0]])
    rejected = guarded_direction(row, wrong_basis, np.array([1.0, 0, 1.0]), np.zeros(3), radius, **exact_limits)
    assert rejected.status == "ORIGINAL_ROW_LIMIT_FAILED" and rejected.row_max_residual > 0 and rejected.direction is None

    exhausted = guarded_direction(row, row, np.array([1.0, 0, 0]), np.zeros(3), radius, **exact_limits)
    assert exhausted.status == "NO_RESOLVED_OLD_DIRECTION" and exhausted.direction is None

    tests = dict(zero=zero, below_resolution=small, unresolved_with_negative_slope=noisy,
                 resolved_antagonistic=stable, resolved_small_absolute_scale=scaled,
                 resolved_aligned=aligned, wrong_basis=rejected, old_direction_exhausted=exhausted)
    rows = {name: dataclasses.asdict(check) for name, check in tests.items()}
    for check in rows.values():
        if check["direction"] is not None:
            check["direction"] = check["direction"].tolist()
    assert np.array_equal(old, [0.0, 2.0, 1.0])
    return rows


def paths(label):
    assert label == LABEL
    return DOC / label, RUN / label


def drive(auth, doc, run):
    driver.paths = paths
    assert not run.exists()
    remaining = int(auth["stop_epoch"] - time.time())
    assert remaining > auth["main_limit_s"] + auth["audit_limit_s"] + 103
    with (doc / "LAUNCH_INTENT.json").open("x") as f:
        json.dump(dict(unit=UNIT, epoch=time.time()), f)
    driver.call(["systemd-run", "--user", f"--unit={UNIT}", "-p", f"WorkingDirectory={ROOT}",
                 "-p", "MemoryMax=8G", "-p", "MemorySwapMax=0", "-p", "CPUQuota=100%",
                 "-p", "AllowedCPUs=14", "-p", "Nice=19", f"--property=RuntimeMaxSec={remaining}",
                 "/usr/bin/env", *driver.ENV, "taskset", "-c", "14", sys.executable, str(ENTRY), "--supervise", *ROLE_ARGS],
                auth["outer_stop"], limit=15)
    passed = driver.closeout(LABEL, dict(all_stop=auth["outer_stop"]), auth)
    result = sync.read(run / "main_result.json") if passed else dict(state="INCOMPLETE")
    result["execution_label"] = LABEL
    sync.save(DOC / "RESULTS.json", result)
    driver.git_publish([DOC / "RESULTS.json"], "Publish T826 synthetic roundoff-guard verification", auth["outer_stop"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("drive", "supervise", "audit"):
        mode.add_argument(f"--{flag}", action="store_true")
    parser.add_argument("--entry-recovery", action="store_true")
    args = parser.parse_args()
    if args.entry_recovery:
        LABEL = "t826-guard-entry-recovery"
        UNIT = "stage-t826-guard-entry-recovery.service"
        ROLE_ARGS = ("--entry-recovery",)
    doc, run = paths(LABEL)
    auth = json.loads((doc / "AUTHORIZATION.json").read_text())
    if args.drive:
        drive(auth, doc, run)
    elif args.supervise:
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = doc, run, ENTRY
        supervisor.ENTRY_ARGS = ROLE_ARGS
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        interval = supervisor.wait_for_clear_cores(auth["stop_epoch"])
        started = time.monotonic()
        tests = run_tests()
        supervisor.check_resources()
        result = dict(state="SYNTHETIC_PROJECTION_GUARD_CHECKS_PASS", cases=tests,
                      native_physics_steps=0, optimizer_steps=0,
                      duration_contract=dict(native=0, physics=0, commands=0),
                      elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=interval)
        with (run / ("audit_result.json" if args.audit else "main_result.json")).open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
