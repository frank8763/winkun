"""Diagnose T824 linear projection using direct and QR-preconditioned SVD."""

import argparse
import fcntl
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

import supervise_model_validation as supervisor
import three_arm_driver as driver
from three_arm_backup import RECEIPT_STATE, sync
from t824_training_new_command_constraint import COVERAGE_DOC, COVERAGE_RUN, RANK_TOLERANCE, ROOT, SOURCE, TASK
from t824_training_new_command_constraint import command_jacobian, commands, frozen_batch, guarded
from t824_training_new_command_constraint import load_source, recurrent_features, study


DOC = ROOT / "stage/docs/day_20261206/t825_projection_numerics"
RUN = ROOT / "stage/runs/t817_direction_control/t825_projection_numerics"
ENTRY = Path(__file__).resolve()
LABEL = "t825-projection-numerics"
UNIT = "stage-t825-projection-numerics.service"


def paths(label):
    assert label == LABEL
    return DOC / label, RUN / label


def dot(left, right):
    return math.fsum(left * right)


def basis(jacobian, method):
    if method == "direct":
        u, sigma, right = np.linalg.svd(jacobian, full_matrices=False)
    else:
        q, r = np.linalg.qr(jacobian.T, mode="reduced")
        u, sigma, small_right = np.linalg.svd(r.T, full_matrices=False)
        right = small_right @ q.T
    rank = int(np.count_nonzero(sigma > RANK_TOLERANCE * sigma[0]))
    reconstructed = (u * sigma) @ right
    identity = np.eye(len(sigma))
    report = dict(rank=rank, sigma_max=float(sigma[0]), min_retained=float(sigma[rank-1]),
                  max_excluded=float(sigma[rank]) if rank < len(sigma) else 0.0,
                  relative_reconstruction_error=float(np.linalg.norm(jacobian-reconstructed) / np.linalg.norm(jacobian)),
                  left_max_orthogonality_error=float(np.abs(u.T @ u-identity).max()),
                  right_max_orthogonality_error=float(np.abs(right @ right.T-identity).max()))
    return right[:rank], report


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
        raise RuntimeError("Projection numerics diagnose immutable Actors and cannot start native work")

    logic.Native.start = logic.Native.collect = torch.Tensor.backward = torch.optim.Adam.step = forbid
    _, old_actor, value = load_source(learner, p, "block-2")
    after, actor, _ = load_source(learner, p, "block-3")
    original_hashes = old_actor.phash(), actor.phash()
    assert learner.M.L.fixed_hash(old_actor) == learner.M.L.fixed_hash(actor)
    params = tuple(learner.M.L.variables(actor))
    groups = frozen_batch(panel, logic, old_actor, value, after, guard)

    coverage = p.read(COVERAGE_DOC / "RESULTS.json")
    current = COVERAGE_RUN / "qualification"
    job = p.read(current / "INPUT_CONTRACT.json")["tasks"][TASK]["job"]
    old_file = current / "episode_00.npz"
    verified = panel.read_episode(logic, old_actor, old_file, TASK, job, record_slot=study.SLOT)
    assert verified["safe"] and all(coverage["rows"][0][k] == v for k, v in verified.items())
    archived_old = logic.load(old_file)
    states = archived_old["states"]
    target = commands(old_actor, torch, states)
    assert target.tobytes() == archived_old["actions"].tobytes()
    old_features = recurrent_features(torch, actor, states)
    prediction = learner.M.location(actor, old_features).clamp(-1, 1)
    old_loss = (prediction-torch.from_numpy(target)).square().mean()
    old = -torch.nn.utils.parameters_to_vector(torch.autograd.grad(old_loss, params)).detach().numpy()
    ppo = original.ppo_gradient(learner, actor, groups, params).numpy()
    assert old.shape == ppo.shape == (11906,) and np.linalg.norm(old) > 0 and np.linalg.norm(ppo) > 0

    features = []
    for i, row in enumerate(after["rows"][:4]):
        guard()
        path = SOURCE / "block-3" / f"episode_{i:02d}.npz"
        assert sync.file_sha(path) == row["raw_sha256"]
        features.append(recurrent_features(torch, actor, logic.load(path)["states"]))
    new_features = {k: torch.cat([f[k] for f in features]) for k in ("f", "logits")}
    assert len(new_features["f"]) == 822
    blocks = (tuple(actor.drive_adapter.parameters()), tuple(actor.steer_adapter.parameters()))
    assert all(a is b for a, b in zip(params, blocks[0]+blocks[1], strict=True))
    jacobians = [command_jacobian(learner, actor, new_features, axis, variables, guard)
                 for axis, variables in enumerate(blocks)]
    split = jacobians[0].shape[1]

    def direction_checks(vector):
        unit = vector * (auth["dose"]/np.linalg.norm(vector))
        checks = []
        for jac, block in zip(jacobians, (unit[:split], unit[split:]), strict=True):
            hard = jac @ block
            i = int(np.argmax(np.abs(hard)))
            checks.append(dict(max_residual=float(np.abs(hard[i])),
                               signed_at_peak_fsum=dot(jac[i], block), peak_row=i))
        return dict(raw_command_residual=checks, ppo_inner=float(ppo @ unit),
                    ppo_inner_fsum=dot(ppo, unit))

    results = {}
    for method in ("direct", "qr_preconditioned"):
        projected, axis_reports = [], []
        for (start, stop), jac in zip(((0, split), (split, old.size)), jacobians, strict=True):
            guard()
            span, report = basis(jac, method)
            gradients = np.stack((old[start:stop], ppo[start:stop]))
            null = gradients - (gradients @ span.T) @ span
            report["old_null_row_peak"] = float(np.abs(span @ null[0]).max())
            report["ppo_null_row_peak"] = float(np.abs(span @ null[1]).max())
            projected.append(null)
            axis_reports.append(report)
        descent = np.concatenate([part[0] for part in projected])
        tangent = np.concatenate([part[1] for part in projected])
        assert np.linalg.norm(descent) > 0
        alignment = float(descent @ tangent)
        tangent_sq = float(tangent @ tangent)
        before = direction_checks(descent)
        constrained = descent - alignment / tangent_sq * tangent if alignment < 0 and tangent_sq > 0 else descent
        assert np.linalg.norm(constrained) > 0
        results[method] = dict(
            axes=axis_reports, old_ratio=float(np.linalg.norm(descent)/np.linalg.norm(old)),
            ppo_ratio=float(np.linalg.norm(tangent)/np.linalg.norm(ppo)),
            projected_alignment=alignment, projected_alignment_fsum=dot(descent, tangent),
            constrained_old_ratio=float(np.linalg.norm(constrained)/np.linalg.norm(old)),
            constrained_alignment_fsum=dot(constrained, tangent),
            before_ppo=before, after_ppo=direction_checks(constrained),
        )

    assert original_hashes == (old_actor.phash(), actor.phash())
    guard()
    return dict(state="PROJECTION_NUMERICAL_CONTRACT_MEASURED", methods=results,
                native_physics_steps=0, optimizer_steps=0, duration_contract=dict(native=0, physics=0, commands=0),
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=interval)


def drive(auth, doc, run):
    driver.paths = paths
    prior = DOC.parent / "t824_training_new_command_constraint"
    assert sync.read(prior / "t824-audit-recovery/REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    with (RUN / "driver.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not run.exists() and not (doc / "LAUNCH_INTENT.json").exists()
        remaining = int(auth["stop_epoch"]-time.time())
        assert remaining > auth["main_limit_s"]+auth["audit_limit_s"]+103
        sync.save(doc / "LAUNCH_INTENT.json", dict(unit=UNIT, epoch=time.time()))
        driver.call(["systemd-run", "--user", f"--unit={UNIT}", "-p", f"WorkingDirectory={ROOT}",
                     "-p", "MemoryMax=8G", "-p", "MemorySwapMax=0", "-p", "CPUQuota=100%",
                     "-p", "AllowedCPUs=14", "-p", "Nice=19", f"--property=RuntimeMaxSec={remaining}",
                     "/usr/bin/env", *driver.ENV, "taskset", "-c", "14", sys.executable, str(ENTRY), "--supervise"],
                    auth["outer_stop"], limit=15)
        passed = driver.closeout(LABEL, dict(all_stop=auth["outer_stop"]), auth)
        result = sync.read(run / "main_result.json") if passed else dict(state="INCOMPLETE")
        sync.save(DOC / "RESULTS.json", result)
        driver.git_publish([DOC / "RESULTS.json"], "Publish T825 projection numerics", auth["outer_stop"])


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
