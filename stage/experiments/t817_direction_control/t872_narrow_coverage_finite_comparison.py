"""Compare three fixed replay objectives under the same finite command contract."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np

from three_arm_backup import RECEIPT_STATE, sync
import t854_matched_finite_step as prior
import t857_matched_finite_residual_correction as correction


ROOT = prior.ROOT
DOC = prior.DOC.with_name("t872_narrow_coverage_finite_comparison")
RUN = prior.RUN.with_name("t872_narrow_coverage_finite_comparison")
INPUT_DOC = DOC.with_name("t871_narrow_coverage_ablation_inputs")
INPUT_RUN = RUN.with_name(INPUT_DOC.name)
supervisor = prior.supervisor
ARMS = ("nominal", "perturbed", "response_weighted")
WEIGHTS = {"perturbed": .5, "response_weighted": .75}


def load_replay(learner, actor, manifest, policy, guard):
    torch = learner.torch
    nominal, perturbed = [], []

    def source(task, entry):
        guard()
        path = ROOT / entry["path"]
        assert sync.file_sha(path) == entry["sha256"]
        rows = np.asarray(entry["rows"], dtype=np.int64)
        stop = int(rows[-1])+1
        assert entry["complete_history_start_row"] == 0 and np.all(np.diff(rows) > 0)
        with np.load(path, allow_pickle=False) as record:
            assert record["task"].item() == task and record["policy"].item() == policy
            assert not record["ownership"][rows].any() and not record["stochastic"].any()
            states, target = record["states"][:stop], record["actions"][rows]
        assert target.dtype == np.float32
        assert prior.digest_array(target) == entry["executable_f32_label_sha256"]
        assert prior.digest_array(states) == entry["complete_prefix_states_sha256"]
        features = {name: values[rows] for name, values in prior.recurrent_features(torch, actor, states).items()}
        return states, rows, features, torch.from_numpy(target).double()

    for family in manifest["families"]:
        assert family["qualified"] and family["labels_per_arm"] == 16
        center = source(family["task"], family["nominal"])
        pair = tuple(source(family["task"], family["perturbed"][side]) for side in prior.matched.BRANCHES)
        assert len(center[-1]) == 16 and all(len(part[-1]) == 8 for part in pair)
        nominal.append(center)
        perturbed.append(pair)
    assert len(nominal) == len(perturbed) == 2
    return nominal, perturbed


def objectives(learner, actor, replay, label, *, executed):
    torch = learner.torch

    def error(source):
        states, rows, features, target = source
        if executed:
            commands = torch.from_numpy(prior.commands(actor, torch, states)[rows]).double()
        else:
            commands = learner.M.location(actor, features).clamp(-1,1)
        return commands-target

    nominal, perturbed = replay
    if label == "nominal":
        return sum(error(source).square().mean() for source in nominal)*.5
    common, response = prior.loss_components([[error(source) for source in family] for family in perturbed])
    return prior.loss_for(common, response, WEIGHTS[label])


def common_factors(learner, actor, states, ranks, guard):
    torch = learner.torch
    features = [prior.recurrent_features(torch, actor, batch) for batch in states]
    batch = {key:torch.cat([part[key] for part in features]) for key in features[0]}
    blocks = (tuple(actor.drive_adapter.parameters()), tuple(actor.steer_adapter.parameters()))
    matrices, frames, residuals = [], [], []
    for axis, params in enumerate(blocks):
        jacobian = prior.command_jacobian(learner, actor, batch, axis, params, guard)
        left, spectrum, right = np.linalg.svd(jacobian,full_matrices=False)
        rank = int((spectrum > correction.fixed.RELATIVE_RANK*spectrum[0]).sum())
        assert rank == ranks[axis]
        residuals.append(float(np.linalg.norm(jacobian-(left*spectrum)@right)/np.linalg.norm(jacobian)))
        matrices.append(jacobian)
        frames.append((left[:,:rank],spectrum[:rank],right[:rank]))
        guard()
    jacobian = prior.pack_axes(matrices)
    basis = prior.pack_axes([part[2] for part in frames])
    uncertainty = 8*np.finfo(np.float64).eps*max(jacobian.shape)+2*max(residuals)
    return jacobian,basis,frames,residuals,float(uncertainty)


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    deadline = min(auth["stop_epoch"],time.time()+limit)

    def guard():
        prior.guarded(deadline)

    def forbid(*_args, **_kwargs):
        raise RuntimeError("Coverage ablation only permits a bounded offline parameter calculation")

    for folder in (INPUT_DOC, prior.DOC, correction.DOC):
        assert sync.read(folder/"EXECUTION.json")["audit_pass"]
        assert sync.read(folder/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    manifest = sync.read(INPUT_RUN/"main_result.json")
    assert manifest["qualified"] and manifest["manifest_sha256"] == auth["manifest_sha256"]
    assert manifest["duration_contract"]["labels_per_arm"] == 32
    historical = sync.read(prior.RUN/"main_result.json")
    radii = sync.read(correction.DOC/"AUTHORIZATION.json")
    assert auth["dose"] == radii["dose"] and auth["iterations_per_arm"] == radii["iterations_per_arm"] == 2
    panel, logic, _, _ = prior.study.modules()
    import outcome_margin as original

    learner, torch = logic.L, logic.L.torch
    logic.Native.start = logic.Native.collect = torch.Tensor.backward = torch.optim.Adam.step = forbid
    behavior, checkpoint = prior.load_actor(learner, prior.PARENT, auth["behavior"])
    actor, _ = prior.load_actor(learner, prior.W_PRIME, auth["w_prime"])
    assert learner.M.L.fixed_hash(behavior) == learner.M.L.fixed_hash(actor)
    behavior.requires_grad_(False)
    actor.drive_adapter.requires_grad_(True)
    actor.steer_adapter.requires_grad_(True)
    value = learner.M.Value(learner.C.read(learner.C.BASE)["baseline_seed"])
    value.load_state_dict(checkpoint["value"])
    value.requires_grad_(False)
    groups, states = prior.shared_batch(panel,logic,behavior,value,guard)
    advantages = learner.M.digest([group[-1] for group in groups])
    assert advantages == historical["advantages_sha256"] and [len(batch) for batch in states] == historical["ppo_batches"]
    replay = load_replay(learner,actor,manifest,behavior.phash(),guard)
    params = tuple(learner.M.L.variables(actor))
    flat = torch.nn.utils.parameters_to_vector
    origin = flat(params).detach().clone()
    origin_hash = actor.phash()
    baseline_ppo = original.projection.ppo_objective(learner,actor,groups)
    assert baseline_ppo == historical["baseline"]["ppo"]
    frozen = correction.read_means(torch,actor,states,guard)
    rounding = sync.read(correction.rounding.RUN/"main_result.json")["arrays_sha256"]
    for index,(raw,command) in enumerate(frozen):
        assert prior.digest_array(raw) == rounding[f"reference_raw_{index}"]
        assert prior.digest_array(command) == rounding[f"reference_executed_{index}"]
    reference_raw = np.concatenate([raw for raw,_ in frozen])
    ppo_gradient = original.ppo_gradient(learner,actor,groups,params).numpy()
    ranks = [report["rank"] for report in historical["axes"]]
    jacobian,basis,frames,residuals,uncertainty = common_factors(learner,actor,states,ranks,guard)
    assert residuals == [report["relative_reconstruction_error"] for report in historical["axes"]]
    role = "audit" if audit else "main"

    def write_vector(label, step, delta):
        with (RUN/f"{role}_{label}_{step}_delta.npy").open("xb") as stream:
            np.save(stream,delta,allow_pickle=False)
        return prior.digest_array(delta)

    def apply(label, step, offset, before_loss):
        guard()
        original.copy_vector(torch,params,origin+torch.from_numpy(offset))
        delta = (flat(params).detach()-origin).numpy()
        sha = write_vector(label,step,delta)
        means = correction.read_means(torch,actor,states,guard)
        loss = float(objectives(learner,actor,replay,label,executed=True))
        difference = original.projection.ppo_objective(learner,actor,groups)-baseline_ppo
        changed = [int((after.view(np.uint32)!=before.view(np.uint32)).any(axis=1).sum())
                   for (_,after),(_,before) in zip(means,frozen,strict=True)]
        radius = math.hypot(*delta)
        raw = np.concatenate([part for part,_ in means])
        peak = max(float(np.abs(after.astype(np.float64)-before).max())
                   for (_,after),(_,before) in zip(means,frozen,strict=True))
        return (dict(step=step, objective_loss=loss, parameter_l2=radius, ppo_delta=difference,
                     changed_rows=changed, raw_peak=float(np.abs(raw-reference_raw).max()),
                     executed_peak=peak, delta_sha256=sha, policy_sha256=actor.phash(),
                     passed=loss<before_loss and difference>=0 and not any(changed)
                     and abs(radius-auth["dose"])<=1e-11), delta, raw)

    def evaluate(label):
        guard()
        before_loss = float(objectives(learner,actor,replay,label,executed=True))
        gradient = torch.autograd.grad(objectives(learner,actor,replay,label,executed=False),params)
        descent = -flat(gradient).detach().numpy()
        proposed = prior.guarded_direction(jacobian,basis,descent,ppo_gradient,auth["dose"],
                                          projector_uncertainty=uncertainty,max_row_residual=auth["raw_row_limit"])
        fields = asdict(proposed)
        fields.pop("direction")
        result = dict(baseline_loss=before_loss,linear=fields,initial=None,corrections=[],passed=False)
        if proposed.direction is None:
            return result
        record,delta,raw = apply(label,0,proposed.direction,before_loss)
        result["initial"] = record
        right = [frame[2] for frame in frames]
        split = right[0].shape[1]
        fixed = correction.fixed
        normal = [fixed.row_component(frame, block) for frame,block in zip(right,np.split(delta,[split]),strict=True)]
        try:
            tangent = fixed.tangent_unit(delta,np.concatenate(normal))
            for step in range(1,auth["iterations_per_arm"]+1):
                guard()
                residual = raw-reference_raw
                changes,unresolved = zip(*(fixed.remove_residual(frame,residual[:,axis])
                                          for axis,frame in enumerate(frames)),strict=True)
                normal = [fixed.row_component(rows,old-change)
                          for rows,old,change in zip(right,normal,changes,strict=True)]
                point = fixed.sphere_point(np.concatenate(normal),tangent,auth["dose"])
                row,_,raw = apply(label,step,point,before_loss)
                row.update(previous_raw_peak=float(np.abs(residual).max()),
                           unresolved_peak=[float(np.abs(error).max()) for error in unresolved])
                result["corrections"].append(row)
        except ValueError as exc:
            result["rejection"] = str(exc)
        result["passed"] = (len(result["corrections"]) == auth["iterations_per_arm"]
                            and result["corrections"][-1]["passed"])
        return result

    proposals = {}
    for arm in ARMS:
        try:
            proposals[arm] = evaluate(arm)
        finally:
            original.copy_vector(torch,params,origin)
        assert actor.phash() == origin_hash
    guard()
    return dict(state="NARROW_COVERAGE_FINITE_COMPARISON_MEASURED", arms=proposals,
                all_arms_qualified=all(row["passed"] for row in proposals.values()),
                baseline_policy_sha256=origin_hash, baseline_ppo=baseline_ppo, ranks=ranks,
                reconstruction_errors=residuals, uncertainty=uncertainty, advantages_sha256=advantages,
                manifest_sha256=manifest["manifest_sha256"], native_physics_steps=0, optimizer_steps=0,
                duration_contract=dict(native=0,physics=0,commands=0,
                                       proposals=sum(row["initial"] is not None for row in proposals.values()),
                                       residual_corrections=sum(len(row["corrections"]) for row in proposals.values())),
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise",action="store_true")
    mode.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    auth = sync.read(DOC/"AUTHORIZATION.json")
    if args.supervise:
        supervisor.DOC,supervisor.RUN,supervisor.ENTRY = DOC,RUN,Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        result = solve(auth,args.audit)
        role = "audit" if args.audit else "main"
        with (RUN/f"{role}_result.json").open("x") as stream:
            json.dump(result,stream,indent=2,allow_nan=False)
            stream.write("\n")
