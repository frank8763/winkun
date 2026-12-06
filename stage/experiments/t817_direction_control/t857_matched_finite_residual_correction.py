"""Apply two fixed-radius residual corrections to the saved T854 directions."""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

from three_arm_backup import RECEIPT_STATE, sync
import t854_matched_finite_step as prior
import t855_command_rounding_audit as rounding
import t856_fixed_radius_correction as fixed


ROOT = prior.ROOT
DOC = prior.DOC.with_name("t857_matched_finite_residual_correction")
RUN = prior.RUN.with_name("t857_matched_finite_residual_correction")
supervisor = prior.supervisor


def read_means(torch, actor, states, guard):
    output = []
    for batch in states:
        guard()
        raw, executed = rounding.controls(torch, actor, batch)
        output.append((raw, executed))
    return output


def frames_for(learner, actor, states, params, ranks, guard):
    torch = learner.torch
    parts = [prior.recurrent_features(torch, actor, batch) for batch in states]
    features = {key: torch.cat([part[key] for part in parts]) for key in parts[0]}
    blocks = (tuple(actor.drive_adapter.parameters()), tuple(actor.steer_adapter.parameters()))
    assert all(a is b for a, b in zip(params, blocks[0]+blocks[1], strict=True))
    frames = []
    for axis, block in enumerate(blocks):
        jacobian = prior.command_jacobian(learner, actor, features, axis, block, guard)
        frame = fixed.thin_svd(jacobian)
        assert len(frame[1]) == ranks[axis]
        frames.append(frame)
        guard()
    return frames


def refine_arm(label, weight, earlier, frames, learner, original, actor, params, origin, states,
               replay, groups, reference, baseline, auth, audit, guard):
    torch = learner.torch
    flat = torch.nn.utils.parameters_to_vector
    initial_file = prior.RUN/f"main_{label}_delta.npy"
    initial = np.load(initial_file, allow_pickle=False)
    expected = earlier["arms"][label]["finite"]
    assert prior.digest_array(initial) == expected["delta_sha256"]
    first_size = frames[0][2].shape[1]
    basis = [frame[2] for frame in frames]
    start_normal = [fixed.row_component(right, portion)
                    for right, portion in zip(basis, np.split(initial, [first_size]), strict=True)]
    tangent = fixed.tangent_unit(initial, np.concatenate(start_normal))
    normal = start_normal
    original.copy_vector(torch, params, origin+torch.from_numpy(initial))
    assert prior.digest_array((flat(params).detach()-origin).numpy()) == expected["delta_sha256"]
    means = read_means(torch, actor, states, guard)
    baseline_raw = np.concatenate([raw for raw, _ in reference])
    baseline_executed = [command for _, command in reference]
    before_loss = prior.loss_for(baseline["common_mse"], baseline["response_mse"], weight)
    history = []
    for step in range(auth["iterations_per_arm"]):
        guard()
        residual = np.concatenate([raw for raw, _ in means])-baseline_raw
        row_terms = [fixed.remove_residual(frame, residual[:, axis])
                     for axis, frame in enumerate(frames)]
        corrections, unresolved = zip(*row_terms, strict=True)
        normal = [fixed.row_component(right, previous-correction)
                  for right, previous, correction in zip(basis, normal, corrections, strict=True)]
        row = dict(step=step+1, previous_raw_peak=float(np.abs(residual).max()),
                   row_correction_norms=[math.hypot(*change) for change in corrections],
                   unresolved_peak=[float(np.abs(error).max()) for error in unresolved],
                   total_normal_norm=math.hypot(*np.concatenate(normal)))
        history.append(row)
        try:
            point = fixed.sphere_point(np.concatenate(normal), tangent, auth["dose"])
        except ValueError as exc:
            row.update(rejection=str(exc), passed=False)
            break
        original.copy_vector(torch, params, origin+torch.from_numpy(point))
        delta = (flat(params).detach()-origin).numpy()
        assert delta.dtype == np.float64
        role = "audit" if audit else "main"
        with (RUN/f"{role}_{label}_{step+1}_delta.npy").open("xb") as stream:
            np.save(stream, delta, allow_pickle=False)
        means = read_means(torch, actor, states, guard)
        measured, commands = prior.readout(learner, actor, states, replay, groups, original, guard)
        assert all(np.array_equal(cmd.view(np.uint32), executed.view(np.uint32))
                   for cmd, (_, executed) in zip(commands, means, strict=True))
        changed = [int((cmd.view(np.uint32) != before.view(np.uint32)).any(axis=1).sum())
                   for cmd, before in zip(commands, baseline_executed, strict=True)]
        mse = prior.loss_for(measured["common_mse"], measured["response_mse"], weight)
        radius = math.hypot(*delta)
        ppo_delta = measured["ppo"]-baseline["ppo"]
        row.update(measured, objective_loss=mse, parameter_l2=radius, ppo_delta=ppo_delta,
                   changed_rows=changed,
                   raw_peak=float(np.abs(np.concatenate([raw for raw, _ in means])-baseline_raw).max()),
                   executed_peak=max(float(np.abs(cmd.astype(np.float64)-before).max())
                                     for cmd, before in zip(commands, baseline_executed, strict=True)),
                   delta_sha256=prior.digest_array(delta), policy_sha256=actor.phash(),
                   passed=(mse < before_loss and not any(changed) and ppo_delta >= 0
                           and abs(radius-auth["dose"]) <= 1e-11))
    assert history
    return dict(weight=weight, baseline_loss=before_loss, iterations=history,
                passed=len(history) == auth["iterations_per_arm"] and history[-1]["passed"])


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    deadline = min(auth["stop_epoch"], time.time()+limit)

    def guard():
        prior.guarded(deadline)

    def forbid(*_args, **_kwargs):
        raise RuntimeError("T857 prohibits physical work and optimizer steps")

    for folder in (prior.DOC, rounding.DOC, fixed.DOC):
        assert sync.read(folder/"EXECUTION.json")["audit_pass"]
        assert sync.read(folder/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    earlier = sync.read(prior.RUN/"main_result.json")
    rounding_reference = sync.read(rounding.RUN/"main_result.json")["arrays_sha256"]
    qualification = sync.read(fixed.RUN/"main_result.json")
    assert qualification["state"] == "FIXED_RADIUS_SYNTHETIC_QUALIFIED"
    assert not earlier["paired_gate"] and auth["iterations_per_arm"] == 2
    assert auth["dose"] == sync.read(prior.DOC/"AUTHORIZATION.json")["dose"]
    manifest = sync.read(prior.matched.RUN/"main_result.json")
    assert manifest["manifest_sha256"] == earlier["manifest_sha256"] and manifest["train_only"]
    panel, logic, _, _ = prior.study.modules()
    import outcome_margin as original

    learner, torch = logic.L, logic.L.torch
    logic.Native.start = logic.Native.collect = torch.Tensor.backward = torch.optim.Adam.step = forbid
    behavior, checkpoint = prior.load_actor(learner, prior.PARENT, auth["behavior"])
    actor, _ = prior.load_actor(learner, prior.W_PRIME, auth["w_prime"])
    behavior.requires_grad_(False)
    assert learner.M.L.fixed_hash(behavior) == learner.M.L.fixed_hash(actor)
    actor.drive_adapter.requires_grad_(True)
    actor.steer_adapter.requires_grad_(True)
    value = learner.M.Value(learner.C.read(learner.C.BASE)["baseline_seed"])
    value.load_state_dict(checkpoint["value"])
    value.requires_grad_(False)
    groups, states = prior.shared_batch(panel, logic, behavior, value, guard)
    assert learner.M.digest([group[-1] for group in groups]) == earlier["advantages_sha256"]
    assert [len(batch) for batch in states] == earlier["ppo_batches"]
    replay = prior.replay_data(torch, actor, behavior.phash(), manifest, guard)
    params = tuple(learner.M.L.variables(actor))
    origin = torch.nn.utils.parameters_to_vector(params).detach().clone()
    origin_hash = actor.phash()
    baseline, _ = prior.readout(learner, actor, states, replay, groups, original, guard)
    assert baseline == earlier["baseline"]
    reference = read_means(torch, actor, states, guard)
    for i, (raw, executed) in enumerate(reference):
        assert prior.digest_array(raw) == rounding_reference[f"reference_raw_{i}"]
        assert prior.digest_array(executed) == rounding_reference[f"reference_executed_{i}"]
    ranks = [axis["rank"] for axis in earlier["axes"]]
    frames = frames_for(learner, actor, states, params, ranks, guard)
    arms = {}
    for label, weight in prior.ARMS:
        try:
            arms[label] = refine_arm(label, weight, earlier, frames, learner, original, actor, params,
                                     origin, states, replay, groups, reference, baseline, auth, audit, guard)
        finally:
            original.copy_vector(torch, params, origin)
        assert actor.phash() == origin_hash
    guard()
    return dict(state="FIXED_RADIUS_RETROSPECTIVE_PAIR_MEASURED", paired_gate=all(
                    row["passed"] for row in arms.values()), arms=arms, baseline=baseline, axis_ranks=ranks,
                ppo_batches=earlier["ppo_batches"], native_physics_steps=0, optimizer_steps=0,
                duration_contract=dict(native=0, physics=0, commands=0, attempted_corrections=sum(
                    len(row["iterations"]) for row in arms.values())),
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
        with (RUN/f"{role}_result.json").open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
