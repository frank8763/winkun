"""Check frozen candidate command identity on one archived success."""

import argparse
import fcntl
import json
from pathlib import Path
import sys
import time

import numpy as np

import supervise_model_validation as supervisor
import three_arm_driver as driver
from three_arm_backup import RECEIPT_STATE, sync
from t821_replay_history_closed_loop import ARMS, HISTORY_DOC, HISTORY_LABEL, HISTORY_RUN
from t821_replay_history_closed_loop import ROOT, SOURCE, guarded, load_source, study


DOC = ROOT / "stage/docs/day_20261206/t822_new_command_identity"
RUN = ROOT / "stage/runs/t817_direction_control/t822_new_command_identity"
ENTRY = Path(__file__).resolve()
LABEL = "t822-new-command-identity"
UNIT = "stage-t822-new-command-identity.service"


def paths(label):
    assert label == LABEL
    return DOC / label, RUN / label


def commands(actor, torch, states):
    actor.reset_noise()
    actor.sample = False
    actor.rng = None
    rows, hidden = [], None
    with torch.no_grad():
        for state in states:
            command, _, hidden, _ = actor.step(torch.from_numpy(state[None]), hidden)
            rows.append(command[0].numpy())
    result = np.stack(rows)
    assert result.dtype == np.float32 and np.isfinite(result).all()
    return result


def solve(auth, run, audit):
    interval = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    deadline = min(auth["stop_epoch"], time.time() + limit)
    panel, logic, _, _ = study.modules()
    p, learner, torch = panel.P, logic.L, logic.L.torch
    from outcome_margin import copy_vector

    def forbid(*_args, **_kwargs):
        raise RuntimeError("Command identity comparison prohibits native physics and parameter updates")

    logic.Native.start = logic.Native.collect = torch.autograd.grad = torch.Tensor.backward = torch.optim.Adam.step = forbid
    block = SOURCE / "block-3"
    measured, base, _ = load_source(learner, p, "block-3")
    row = measured["rows"][18]
    task = "t502_field_sector0_offset1"
    file = block / "episode_18.npz"
    job = p.read(block / "INPUT_CONTRACT.json")["tasks"][task]["job"]
    assert row["task"] == task and row["arm"] == "U" and row["seed"] is None and row["safe"]
    verified = panel.read_episode(logic, base, file, task, job, record_slot=study.SLOT)
    assert all(row[k] == v for k, v in verified.items())
    record = panel.restore_record(logic, logic.load(file))
    reference = record["actions"]
    counts = record["native_counts"]
    assert reference.dtype == np.float32 and np.isfinite(reference).all()
    assert reference.shape == (verified["decisions"], 2)
    assert commands(base, torch, record["states"]).tobytes() == reference.tobytes()

    candidates = p.read(HISTORY_DOC / "RESULTS.json")
    assert candidates["gate_pass"]
    results = {}
    for arm in ARMS:
        guarded(deadline)
        _, actor, _ = load_source(learner, p, "block-3")
        entry = candidates["candidate"][arm]
        source = HISTORY_RUN / HISTORY_LABEL / f"{arm}.npy"
        assert sync.file_sha(source) == entry["vector_sha256"]
        copy_vector(torch, tuple(learner.M.L.variables(actor)), torch.from_numpy(np.load(source, allow_pickle=False)))
        assert actor.phash() == entry["policy_sha256"]
        predicted = commands(actor, torch, record["states"])
        different = predicted.view(np.uint32) != reference.view(np.uint32)
        changed = np.flatnonzero(different.any(axis=1))
        first = int(changed[0]) if changed.size else None
        delta = np.abs(predicted.astype(np.float64) - reference)
        output = run / f"{arm}_commands.npy"
        if audit:
            assert np.load(output, allow_pickle=False).tobytes() == predicted.tobytes()
        else:
            with output.open("xb") as f:
                np.save(f, predicted, allow_pickle=False)
        results[arm] = dict(all_equal=first is None, first_different_decision=first,
                            matching_prefix_steps=int(counts[:first].sum()),
                            different_rows=int(changed.size),
                            different_coordinates=different.sum(axis=0).tolist(),
                            max_abs_difference_by_coordinate=delta.max(axis=0).tolist(),
                            prediction_file_sha256=sync.file_sha(output))

    guarded(deadline)
    return dict(state="FROZEN_SUCCESS_HISTORY_COMMAND_CHECK_COMPLETE", task=task, reference=verified, arms=results,
                native_physics_steps=0, optimizer_steps=0,
                duration_contract=dict(native=0, physics=0, commands=0),
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=interval)


def drive(auth, doc, run):
    driver.paths = paths
    parent = ROOT / "stage/docs/day_20261206/t821_replay_history_closed_loop"
    assert sync.read(parent / "RESULTS.json")["partial_audit_pass"]
    assert sync.read(parent / "t821-completed-traces-audit/REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    with (RUN / "driver.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not run.exists() and not (doc / "LAUNCH_INTENT.json").exists()
        remaining = int(auth["stop_epoch"] - time.time())
        assert remaining > auth["main_limit_s"] + auth["audit_limit_s"] + 103
        sync.save(doc / "LAUNCH_INTENT.json", dict(unit=UNIT, epoch=time.time()))
        driver.call(["systemd-run", "--user", f"--unit={UNIT}", "-p", f"WorkingDirectory={ROOT}",
                     "-p", "MemoryMax=8G", "-p", "MemorySwapMax=0", "-p", "CPUQuota=100%",
                     "-p", "AllowedCPUs=14", "-p", "Nice=19", f"--property=RuntimeMaxSec={remaining}",
                     "/usr/bin/env", *driver.ENV, "taskset", "-c", "14", sys.executable, str(ENTRY), "--supervise"],
                    auth["outer_stop"], limit=15)
        passed = driver.closeout(LABEL, dict(all_stop=auth["outer_stop"]), auth)
        result = sync.read(run / "main_result.json") if passed else dict(state="INCOMPLETE")
        sync.save(DOC / "RESULTS.json", result)
        driver.git_publish([DOC / "RESULTS.json"], "Publish T822 exact new-command comparison", auth["outer_stop"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("drive", "supervise", "audit"):
        mode.add_argument(f"--{flag}", action="store_true")
    args = parser.parse_args()
    doc, run = paths(LABEL)
    auth = sync.read(doc / "AUTHORIZATION.json")
    if args.drive:
        drive(auth, doc, run)
    elif args.supervise:
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = doc, run, ENTRY
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        result = solve(auth, run, args.audit)
        with (run / ("audit_result.json" if args.audit else "main_result.json")).open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
