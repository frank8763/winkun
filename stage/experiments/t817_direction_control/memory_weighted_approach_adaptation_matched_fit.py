"""Run the fixed matched approach weighting comparison without native interaction."""

import argparse
from fractions import Fraction
from pathlib import Path
import time

import numpy as np

import memory_weighted_approach_adaptation_source_contract as sources
import memory_weighted_fork as core
import memory_weighted_steering_shadow as shadow
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "approach_adaptation_matched_fit"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
ARMS = ("uniform", "approach")
STEPS = 4


def datasets(learner, actor, auth, guard):
    torch = learner.torch
    assert core.read(sources.DOC / "EXECUTION.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    receipt = core.read(sources.DOC / "BACKUP_READBACK_RECEIPT.json")
    assert receipt["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    prior = core.read(sources.RUN / "main_result.json")
    assert prior["eligible_for_optimizer_preflight"] and prior["training_rows"] == 583
    output = []
    for row in prior["rows"]:
        sample = row["sampled"]
        path = core.ROOT / sample["source"]
        assert auth["inputs_sha256"][sample["source"]] == core.sha(path.read_bytes()) == sample["sha256"]
        with np.load(path, allow_pickle=False) as archive:
            data = {key: archive[key] for key in ("states", "actions", "locations")}
        assert core.sha(data["states"].tobytes()) == sample["states_sha256"]
        assert core.sha(data["actions"].tobytes()) == sample["actions_sha256"]
        before = shadow.executed(actor, torch, data["states"], guard)
        assert core.same(before, data["locations"].clip(-1., 1.).astype(np.float32))
        segment = row["uniform_and_segment_weights"]
        split = segment["split_row"]
        # A fresh prefix evaluation must reproduce the complete trajectory's earlier commands.
        assert core.same(before[:split], shadow.executed(actor, torch, data["states"][:split], guard))
        features = learner.M.features(actor, data, row["task"], sample["sha256"])
        count = sample["rows"]
        weights = (torch.full((count,), float(Fraction(segment["uniform_per_row"])), dtype=torch.float64),
                   torch.cat([torch.full((n,), float(Fraction(segment[key])), dtype=torch.float64)
                              for n, key in ((split, "pre_entry_per_row"), (count-split, "approach_per_row"))]))
        assert all(abs(float(w.sum())-.5) < 1e-14 for w in weights)
        output.append(dict(features=features, data=data, before=before, split=split, weights=weights))
    return output, prior["next_qualification"]


def fit(learner, data, auth, arm, index, audit, guard):
    torch = learner.torch
    actor = shadow.load_actor(learner, core.ADAPTED, auth["source_policy"])
    actor.drive_adapter.requires_grad_(True)
    actor.steer_adapter.requires_grad_(True)
    params = tuple(p for p in actor.parameters() if p.requires_grad)
    assert sum(p.numel() for p in params) == 11906
    assert learner.M.L.fixed_hash(actor) == auth["backbone"]
    optimizer = torch.optim.Adam(params, lr=3e-5, foreach=False, fused=False)
    history = []
    for step in range(1, STEPS+1):
        guard()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for row in data:
            features = row["features"]
            loc = learner.M.location(actor, features)
            errors = learner.M.P.action_loss(loc, features["target"]).mean(dim=1)
            losses.append((row["weights"][index]*errors).sum())
        loss = sum(losses)
        if audit:
            loss.backward()
        else:
            for param, gradient in zip(params, torch.autograd.grad(loss, params), strict=True):
                param.grad = gradient
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        assert float(norm) > 0.
        old_params = learner.M.digest(learner.adapters(actor))
        optimizer.step()
        new_params = learner.M.digest(learner.adapters(actor))
        assert old_params != new_params
        history.append(dict(step=step, loss=float(loss.detach()), gradient_norm=float(norm),
                            adapters_sha256=new_params, adam_sha256=learner.M.digest(optimizer.state_dict())))

    assert learner.M.L.fixed_hash(actor) == auth["backbone"]
    result = dict(adapters=learner.adapters(actor), adam=optimizer.state_dict(), policy_hash=actor.phash())
    path = RUN / f"{arm}.pt"
    if not audit:
        with path.open("xb") as stream:
            torch.save(result, stream)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert learner.M.digest(saved) == learner.M.digest(result)
    reloaded = shadow.load_actor(learner, path, result["policy_hash"])
    assert learner.M.L.fixed_hash(reloaded) == auth["backbone"]
    diagnostics = []
    for row in data:
        target = row["data"]["actions"]
        before = row["before"]
        after = shadow.executed(reloaded, torch, row["data"]["states"], guard)
        split = row["split"]
        def errors(sl):
            rms = lambda x: np.sqrt(np.mean(x.astype(np.float64)**2, axis=0)).tolist()
            return dict(before=rms(before[sl]-target[sl]), after=rms(after[sl]-target[sl]),
                        saturated_before=(np.abs(before[sl]) == 1.).sum(axis=0).tolist(),
                        saturated_after=(np.abs(after[sl]) == 1.).sum(axis=0).tolist())
        diagnostics.append(dict(task=row["features"]["id"], pre_entry=errors(slice(0,split)),
                                approach=errors(slice(split,None)),
                                changed_rows=int(np.any(before.view(np.uint32)!=after.view(np.uint32),axis=1).sum())))
    return dict(arm=arm, policy_sha256=result["policy_hash"], diagnostics=diagnostics, updates=history,
                checkpoint_sha256=core.sha(path.read_bytes()))


def solve(auth, audit):
    isolation = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    deadline = min(auth["stop_epoch"], time.time()+limit)
    guard = make_guard(deadline, audit=True)
    from g_seed0_pressure import modules

    _, logic, _, _ = modules()
    learner, torch = logic.L, logic.L.torch
    logic.Native.start = logic.Native.collect = core.forbid
    assert torch.get_num_threads() == 1 and not torch.cuda.is_initialized()
    guard()
    initial = shadow.load_actor(learner, core.ADAPTED, auth["source_policy"])
    assert learner.M.L.fixed_hash(initial) == auth["backbone"]
    data, qualification = datasets(learner, initial, auth, guard)
    arms = [fit(learner, data, auth, arm, i, audit, guard) for i, arm in enumerate(ARMS)]
    guard()
    distinct = len({r["policy_sha256"] for r in arms} | {auth["source_policy"]}) == 3
    return dict(state="MATCHED_APPROACH_ADAPTATION_FROZEN", arms=arms, qualification=qualification, distinct=distinct,
                native_qualification_ready=distinct and any(row["changed_rows"] for row in arms[1]["diagnostics"]),
                native=0, native_physics_steps=0, optimizer_steps=len(arms)*STEPS,
                value_updates=0, elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC / "AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN / f"{role}_result.json", solve(auth, args.audit))
