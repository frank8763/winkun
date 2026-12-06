"""Check two fixed training-only corrections to the saved T792 W-prime actor."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import supervise_model_validation as supervisor
from three_arm_backup import RECEIPT_STATE, sync
from t824_training_new_command_constraint import command_jacobian, commands, guarded
from t824_training_new_command_constraint import recurrent_features, study
from t825_projection_numerics import basis
from t826_projection_guard import guarded_direction
import t853_t786_matched_response_manifest as matched


ROOT = supervisor.ROOT
DOC = ROOT / "stage/docs/day_20261206/t854_matched_finite_step"
RUN = ROOT / "stage/runs/t817_direction_control/t854_matched_finite_step"
PROVENANCE = ROOT / "stage/docs/day_20261206/t849_t792_saved_recovery_provenance"
PROOF = matched.RUN.with_name("t849_t792_saved_recovery_provenance") / "main_result.json"
T792 = ROOT / "stage/docs/day_20261201/t792/fixed_batch_gate"
RAW = ROOT / "stage/runs/t792_fixed_batch_gate"
PARENT = ROOT / "stage/runs/t786_ppo_retention_baseline/after_batch_4.pt"
W_PRIME = RAW / "after_W_prime.pt"
CASES = ROOT / "stage/docs/day_20261130/t786/INPUT_CONTRACT.json"
DOSE_SOURCE = ROOT / ("stage/docs/day_20261206/t824_training_new_command_constraint/"
                      "t824-training-new-command-constraint/AUTHORIZATION.json")
ARMS = (("ordinary", .5), ("response_weighted", .75))


def digest_array(data):
    return hashlib.sha256(data.tobytes()).hexdigest()


def load_actor(learner, path, expected):
    assert sync.file_sha(path) == expected["file_sha256"]
    saved = learner.torch.load(path, map_location="cpu", weights_only=True)
    assert learner.M.digest(saved) == expected["state_sha256"]
    actor = learner.make_actor()
    learner.set_adapters(actor, saved["adapters"])
    assert actor.phash() == saved["policy_hash"] == expected["policy_sha256"]
    return actor, saved


def shared_batch(panel, logic, behavior, value, guard):
    jobs = sync.read(T792 / "INPUT_CONTRACT.json")["tasks"]
    t786 = sync.read(CASES)["tasks"]
    sources = sync.read(PROOF)["shared_training"]
    assert len(sources) == 4
    outcomes, records = [], []
    for i, row in enumerate(sources):
        guard()
        task = ("t502_field_sector0_offset1", "t502_field_sector7_offset2")[i // 2]
        path = RAW / f"episode_{i:02d}.npz"
        assert row["task"] == task and row["seed"] == 2026120101 + i
        assert jobs[task]["job"] == t786[task]["job"] and sync.file_sha(path) == row["sha256"]
        result = panel.read_episode(logic, behavior, path, task, jobs[task]["job"],
                                    record_slot=2**20, policy_seed=row["seed"])
        assert result["physics"] == row["physics"] and result["safe"]
        outcomes.append(result)
        records.append(panel.restore_record(logic, logic.load(path)))
    groups = panel.E.common_batch(logic.L, behavior, value, records, outcomes)
    return groups, [record["states"] for record in records]


def replay_data(torch, actor, policy, manifest, guard):
    families = []
    for family in manifest["families"]:
        assert family["policy_sha256"] == policy and family["family_weight"] == .5
        sides = []
        for side in matched.BRANCHES:
            guard()
            row = family["branch_label_index"][side]
            path = ROOT / row["path"]
            assert path.parent == matched.SOURCE_RUN and sync.file_sha(path) == row["sha256"]
            start, stop = row["start_row"], row["stop_row_exclusive"]
            assert row["complete_history_start_row"] == 0 and stop-start == family["pairs"]
            with np.load(path, allow_pickle=False) as data:
                assert data["policy"].item() == policy and data["task"].item() == family["task"]
                assert not data["ownership"][start:stop].any()
                states, labels = data["states"][:stop], data["actions"][start:stop]
            assert labels.dtype == np.float32
            assert digest_array(labels) == row["executable_f32_label_sha256"]
            features = {key: value[start:] for key, value in recurrent_features(torch, actor, states).items()}
            sides.append((states, start, features, torch.from_numpy(labels).double()))
        families.append(sides)
    assert [family[0][3].shape[0] for family in families] == [94, 66]
    return families


def loss_components(errors):
    common = sum(((negative+positive)*.5).square().mean() for negative, positive in errors)*.5
    response = sum(((positive-negative)*.5).square().mean() for negative, positive in errors)*.5
    return common, response


def loss_for(common, response, weight):
    return 2*((1-weight)*common + weight*response)


def readout(learner, actor, states, replay, groups, original, guard):
    torch = learner.torch
    errors = []
    for family in replay:
        guard()
        errors.append([torch.from_numpy(commands(actor, torch, full)[start:]).double()-target
                       for full, start, _, target in family])
    common, response = loss_components(errors)
    measured = [commands(actor, torch, batch) for batch in states]
    return dict(common_mse=float(common), response_mse=float(response),
                ppo=original.projection.ppo_objective(learner, actor, groups)), measured


def linear_system(learner, actor, states, params, guard):
    torch = learner.torch
    features = [recurrent_features(torch, actor, batch) for batch in states]
    batch = {key: torch.cat([part[key] for part in features]) for key in features[0]}
    blocks = (tuple(actor.drive_adapter.parameters()), tuple(actor.steer_adapter.parameters()))
    assert all(a is b for a, b in zip(params, blocks[0]+blocks[1], strict=True))
    axes, spans, reports = [], [], []
    for axis, variables in enumerate(blocks):
        jacobian = command_jacobian(learner, actor, batch, axis, variables, guard)
        guard()
        span, report = basis(jacobian, "direct")
        axes.append(jacobian)
        spans.append(span)
        reports.append(report)
    return pack_axes(axes), pack_axes(spans), reports


def pack_axes(axes):
    first, second = axes
    rows, split = first.shape
    packed = np.zeros((rows+len(second), split+second.shape[1]), dtype=np.float64)
    packed[:rows, :split] = first
    packed[rows:, split:] = second
    return packed


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time()+auth["audit_limit_s" if audit else "main_limit_s"])

    def guard():
        guarded(deadline)

    def forbid(*_args, **_kwargs):
        raise RuntimeError("T854 permits neither native work nor optimizer steps")

    for folder in (matched.DOC, PROVENANCE):
        assert sync.read(folder/"EXECUTION.json")["audit_pass"]
        assert sync.read(folder/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    assert auth["dose"] == sync.read(DOSE_SOURCE)["dose"]
    manifest = sync.read(matched.RUN/"main_result.json")
    assert manifest["manifest_sha256"] == auth["manifest_sha256"] and manifest["train_only"]
    panel, logic, _, _ = study.modules()
    import outcome_margin as original

    learner, torch = logic.L, logic.L.torch
    logic.Native.start = logic.Native.collect = torch.Tensor.backward = torch.optim.Adam.step = forbid
    behavior, parent = load_actor(learner, PARENT, auth["behavior"])
    actor, _ = load_actor(learner, W_PRIME, auth["w_prime"])
    behavior.requires_grad_(False)
    assert learner.M.L.fixed_hash(behavior) == learner.M.L.fixed_hash(actor)
    actor.drive_adapter.requires_grad_(True)
    actor.steer_adapter.requires_grad_(True)
    value = learner.M.Value(learner.C.read(learner.C.BASE)["baseline_seed"])
    value.load_state_dict(parent["value"])
    value.requires_grad_(False)
    groups, states = shared_batch(panel, logic, behavior, value, guard)
    advantages_sha = learner.M.digest([group[-1] for group in groups])
    assert advantages_sha == sync.read(RAW/"UPDATE_TRACE.json")["advantages_sha256"]
    assert [len(batch) for batch in states] == [203, 213, 372, 377]
    replay = replay_data(torch, actor, behavior.phash(), manifest, guard)
    params = tuple(learner.M.L.variables(actor))
    flat = torch.nn.utils.parameters_to_vector
    origin = flat(params).detach().clone()
    origin_hash = actor.phash()
    baseline, reference = readout(learner, actor, states, replay, groups, original, guard)
    ppo_gradient = original.ppo_gradient(learner, actor, groups, params).numpy()
    jacobian, row_basis, axes = linear_system(learner, actor, states, params, guard)
    uncertainty = 8*np.finfo(np.float64).eps*max(jacobian.shape)
    uncertainty += 2*max(axis["relative_reconstruction_error"] for axis in axes)
    proposals = {}
    for label, weight in ARMS:
        guard()
        errors = [[learner.M.location(actor, features).clamp(-1, 1)-target
                   for _, _, features, target in family] for family in replay]
        common, response = loss_components(errors)
        descent = -flat(torch.autograd.grad(loss_for(common, response, weight), params)).detach().numpy()
        linear = guarded_direction(jacobian, row_basis, descent, ppo_gradient, auth["dose"],
                                   projector_uncertainty=uncertainty, max_row_residual=auth["raw_row_limit"])
        linear_result = asdict(linear)
        linear_result.pop("direction")
        before_loss = loss_for(baseline["common_mse"], baseline["response_mse"], weight)
        row = dict(weight=weight, baseline_loss=before_loss, linear=linear_result,
                   finite=None, passed=False)
        if linear.direction is not None:
            try:
                original.copy_vector(torch, params, origin + torch.from_numpy(linear.direction))
                actual = (flat(params).detach()-origin).numpy()
                assert actual.dtype == np.float64
                with (RUN / f"{'audit' if audit else 'main'}_{label}_delta.npy").open("xb") as stream:
                    np.save(stream, actual, allow_pickle=False)
                measured, executed = readout(learner, actor, states, replay, groups, original, guard)
                changed = [int((x.view(np.uint32) != y.view(np.uint32)).any(axis=1).sum())
                           for x, y in zip(executed, reference, strict=True)]
                norm = float(np.linalg.norm(actual))
                ppo_delta = measured["ppo"]-baseline["ppo"]
                measured.update(loss=loss_for(measured["common_mse"], measured["response_mse"], weight),
                                parameter_l2=norm, ppo_delta=ppo_delta, changed_rows=changed,
                                peak_command_delta=[float(np.abs(x.astype(np.float64)-y).max())
                                                    for x, y in zip(executed, reference, strict=True)],
                                delta_sha256=digest_array(actual))
                row["finite"] = measured
                row["passed"] = (measured["loss"] < before_loss and not any(changed)
                                 and ppo_delta >= 0 and abs(norm-auth["dose"]) <= 1e-11)
            finally:
                original.copy_vector(torch, params, origin)
        assert actor.phash() == origin_hash
        proposals[label] = row
    paired = all(row["passed"] for row in proposals.values())
    guard()
    return dict(state="RETROSPECTIVE_FINITE_STEP_PAIR_MEASURED", paired_gate=paired, arms=proposals,
                baseline=baseline, ppo_batches=[len(batch) for batch in states], axes=axes,
                projector_uncertainty=float(uncertainty), advantages_sha256=advantages_sha,
                manifest_sha256=manifest["manifest_sha256"], native_physics_steps=0, optimizer_steps=0,
                duration_contract=dict(native=0, physics=0, commands=0, proposals=sum(
                    row["finite"] is not None for row in proposals.values())),
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = sync.read(DOC/"AUTHORIZATION.json")
    if args.supervise:
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = DOC, RUN, Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        result = solve(auth, args.audit)
        role = "audit" if args.audit else "main"
        with (RUN / f"{role}_result.json").open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
