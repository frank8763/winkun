"""Test one in-memory old-recovery direction under train-only new-command constraints."""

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
from t820_replay_history import COVERAGE_DOC, COVERAGE_RUN, TASK, frozen_batch, recurrent_features
from t822_new_command_identity import commands


DOC = ROOT / "stage/docs/day_20261206/t824_training_new_command_constraint"
RUN = ROOT / "stage/runs/t817_direction_control/t824_training_new_command_constraint"
ENTRY = Path(__file__).resolve()
LABEL = "t824-training-new-command-constraint"
UNIT = "stage-t824-training-new-command-constraint.service"
RANK_TOLERANCE = 1e-8


def paths(label):
    assert label == LABEL
    return DOC / label, RUN / label


def command_jacobian(learner, actor, features, axis, variables, guard):
    torch = learner.torch
    flat = torch.nn.utils.parameters_to_vector
    jacobian = []
    for i in range(len(features["f"])):
        if i % 32 == 0:
            guard()
        row = {k: v[i:i+1] for k, v in features.items()}
        raw = learner.M.location(actor, row)[0, axis]
        jacobian.append(flat(torch.autograd.grad(raw, variables)).detach().numpy())
    return np.stack(jacobian)


def solve(auth, audit):
    interval = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time() + auth["audit_limit_s" if audit else "main_limit_s"])

    def guard():
        guarded(deadline)

    panel, logic, _, _ = study.modules()
    p, learner, torch = panel.P, logic.L, logic.L.torch
    import outcome_margin as original

    def forbid(*_args, **_kwargs):
        raise RuntimeError("This training-side comparison forbids native work and optimizer steps")

    logic.Native.start = logic.Native.collect = torch.Tensor.backward = torch.optim.Adam.step = forbid
    _, old_actor, value = load_source(learner, p, "block-2")
    after, actor, _ = load_source(learner, p, "block-3")
    assert learner.M.L.fixed_hash(old_actor) == learner.M.L.fixed_hash(actor)
    params = tuple(learner.M.L.variables(actor))
    flat = torch.nn.utils.parameters_to_vector
    origin = flat(params).detach().clone()
    groups = frozen_batch(panel, logic, old_actor, value, after, guard)
    ppo = original.projection.ppo_objective
    floor = ppo(learner, actor, groups)
    assert floor == after["traces"]["U"]["actor"][-1]["final"]["ppo"]

    coverage = p.read(COVERAGE_DOC / "RESULTS.json")
    current = COVERAGE_RUN / "qualification"
    job = p.read(current / "INPUT_CONTRACT.json")["tasks"][TASK]["job"]
    old_file = current / "episode_00.npz"
    verified = panel.read_episode(logic, old_actor, old_file, TASK, job, record_slot=study.SLOT)
    assert verified["safe"] and all(coverage["rows"][0][k] == v for k, v in verified.items())
    old_record = logic.load(old_file)
    old_states = old_record["states"]
    old_target = commands(old_actor, torch, old_states)
    assert old_target.tobytes() == old_record["actions"].tobytes()
    old_features = recurrent_features(torch, actor, old_states)
    predicted = learner.M.location(actor, old_features).clamp(-1, 1)
    loss = (predicted - torch.from_numpy(old_target)).square().mean()
    old_descent = -flat(torch.autograd.grad(loss, params)).detach().numpy()
    ppo_gain = original.ppo_gradient(learner, actor, groups, params).numpy()
    assert np.linalg.norm(old_descent) > 0 and np.linalg.norm(ppo_gain) > 0

    new_states, references, features = [], [], []
    for i, expected in enumerate(after["rows"][:4]):
        guard()
        path = SOURCE / "block-3" / f"episode_{i:02d}.npz"
        assert sync.file_sha(path) == expected["raw_sha256"]
        states = logic.load(path)["states"]
        new_states.append(states)
        references.append(commands(actor, torch, states))
        features.append(recurrent_features(torch, actor, states))
    assert [len(s) for s in new_states] == [209, 203, 200, 210]
    new_features = {k: torch.cat([item[k] for item in features]) for k in ("f", "logits")}

    blocks = (tuple(actor.drive_adapter.parameters()), tuple(actor.steer_adapter.parameters()))
    assert all(a is b for a, b in zip(params, blocks[0] + blocks[1], strict=True))
    start = 0
    jacobians, ranks, projected_old, projected_ppo = [], [], [], []
    for axis, variables in enumerate(blocks):
        guard()
        stop = start + sum(v.numel() for v in variables)
        jac = command_jacobian(learner, actor, new_features, axis, variables, guard)
        _, singular, right = np.linalg.svd(jac, full_matrices=False)
        rank = int(np.count_nonzero(singular > RANK_TOLERANCE * singular[0]))
        span = right[:rank]
        gradients = np.stack((old_descent[start:stop], ppo_gain[start:stop]))
        null = gradients - (gradients @ span.T) @ span
        projected_old.append(null[0])
        projected_ppo.append(null[1])
        ranks.append(rank)
        jacobians.append(jac)
        start = stop
    descent = np.concatenate(projected_old)
    ppo_tangent = np.concatenate(projected_ppo)
    pre_ppo_ratio = np.linalg.norm(descent) / np.linalg.norm(old_descent)
    alignment = float(descent @ ppo_tangent)
    ppo_sq = float(ppo_tangent @ ppo_tangent)
    if alignment < 0 and ppo_sq > 0:
        descent -= (alignment / ppo_sq) * ppo_tangent
    norm_ratio = float(np.linalg.norm(descent) / np.linalg.norm(old_descent))

    def measure(q):
        old = commands(q, torch, old_states)
        mse = float(np.square(old.astype(np.float64)-old_target).mean())
        changed, peak = [], []
        for states, reference in zip(new_states, references, strict=True):
            guard()
            candidate = commands(q, torch, states)
            changed.append(int(np.count_nonzero((candidate.view(np.uint32) != reference.view(np.uint32)).any(axis=1))))
            peak.append(float(np.max(np.abs(candidate.astype(np.float64)-reference))))
        return dict(old_mse=mse, new_bit_changed_rows=changed, max_new_executed_diff=peak,
                    ppo=ppo(learner, q, groups))

    baseline = measure(actor)
    comparison = {}
    candidates = sync.read(HISTORY_DOC / "RESULTS.json")["candidate"]
    for name in ARMS:
        _, frozen, _ = load_source(learner, p, "block-3")
        path = HISTORY_RUN / HISTORY_LABEL / f"{name}.npy"
        assert sync.file_sha(path) == candidates[name]["vector_sha256"]
        original.copy_vector(torch, learner.M.L.variables(frozen), torch.from_numpy(np.load(path, allow_pickle=False)))
        assert frozen.phash() == candidates[name]["policy_sha256"]
        comparison[name] = measure(frozen)

    base_hash = actor.phash()
    shadow = None
    if norm_ratio > 1e-12:
        delta = descent * (auth["dose"] / np.linalg.norm(descent))
        split = jacobians[0].shape[1]
        linear_peak = [float(np.abs(jac @ part).max()) for jac, part in zip(
            jacobians, (delta[:split], delta[split:]), strict=True)]
        try:
            original.copy_vector(torch, params, origin + torch.from_numpy(delta))
            shadow = measure(actor)
            shadow.update(norm=float((flat(params).detach()-origin).norm()),
                          linear_raw_command_peak_by_axis=linear_peak,
                          linear_ppo_gain=float(ppo_gain @ delta))
        finally:
            original.copy_vector(torch, params, origin)
    assert actor.phash() == base_hash
    gate = bool(shadow and shadow["old_mse"] < baseline["old_mse"]
                and not any(shadow["new_bit_changed_rows"]) and shadow["ppo"] >= floor
                and abs(shadow["norm"]-auth["dose"]) <= 1e-11)
    guard()
    return dict(state="TRAINING_HISTORY_LOCAL_GATE_PASS" if gate else "TRAINING_HISTORY_LOCAL_GATE_NOT_PASSED",
                gate_pass=gate, new_training_rows=822, old_training_rows=191,
                new_ranks_by_axis=ranks, old_direction_ratio_before_ppo=float(pre_ppo_ratio),
                old_direction_ratio_after_ppo=norm_ratio, baseline=baseline, reference_candidates=comparison,
                shadow=shadow, native_physics_steps=0, optimizer_steps=0,
                duration_contract=dict(native=0, physics=0, commands=0),
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=interval)


def drive(auth, doc, run):
    driver.paths = paths
    parent = DOC.parent / "t823_fixed_new_reset"
    assert sync.read(parent / "RESULTS.json")["state"] == "BASELINE_DID_NOT_QUALIFY_RESET"
    assert sync.read(parent / "t823-fixed-new-reset/REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    with (RUN / "driver.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not run.exists() and not (doc / "LAUNCH_INTENT.json").exists()
        remaining = int(auth["stop_epoch"]-time.time())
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
        driver.git_publish([DOC / "RESULTS.json"], "Publish T824 bounded training-side command test", auth["outer_stop"])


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
        result = solve(auth, args.audit)
        with (run / ("audit_result.json" if args.audit else "main_result.json")).open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
