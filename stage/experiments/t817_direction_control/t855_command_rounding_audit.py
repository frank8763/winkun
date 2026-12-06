"""Locate float32 command-cell crossings in the two archived T854 deltas."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from three_arm_backup import RECEIPT_STATE, sync
import t854_matched_finite_step as prior


ROOT = prior.ROOT
DOC = prior.DOC.with_name("t855_command_rounding_audit")
RUN = prior.RUN.with_name("t855_command_rounding_audit")
supervisor = prior.supervisor


def controls(torch, actor, states):
    actor.reset_noise()
    actor.sample = False
    actor.rng = None
    raw, executed, hidden = [], [], None
    with torch.no_grad():
        for state in torch.from_numpy(states):
            cmd, location, hidden, _ = actor.step(state[None], hidden)
            raw.append(location[0].numpy().copy())
            executed.append(cmd[0].numpy().copy())
    raw, executed = np.stack(raw), np.stack(executed)
    assert raw.dtype == np.float64 and executed.dtype == np.float32
    assert np.array_equal(raw.clip(-1, 1).astype(np.float32).view(np.uint32), executed.view(np.uint32))
    return raw, executed


def compare(raw0, cmd0, raw1, cmd1):
    origin, candidate = raw0.clip(-1, 1), raw1.clip(-1, 1)
    previous = np.nextafter(cmd0, np.float32(-np.inf))
    following = np.nextafter(cmd0, np.float32(np.inf))
    lower = (cmd0.astype(np.float64)+previous.astype(np.float64))*.5
    upper = (cmd0.astype(np.float64)+following.astype(np.float64))*.5
    bits0, bits1 = cmd0.view(np.uint32), cmd1.view(np.uint32)
    changed = bits0 != bits1
    inside = (lower < candidate) & (candidate < upper)
    outside = (candidate < lower) | (candidate > upper)
    ties = (candidate == lower) | (candidate == upper)
    signed_zero = changed & (cmd0 == 0) & (cmd1 == 0)
    assert not (outside & ~changed).any()
    assert not (inside & changed & ~signed_zero).any()
    assert np.array_equal(changed, outside | (ties & changed) | signed_zero)
    margin = np.minimum(origin-lower, upper-origin)
    assert (margin >= 0).all()
    unit = changed & ((bits1 == previous.view(np.uint32)) | (bits1 == following.view(np.uint32)))
    return dict(changed_rows=int(changed.any(axis=1).sum()), changed_axes=changed.sum(axis=0).tolist(),
                strict_crossings=int(outside.sum()), midpoint_tie_changes=int((ties & changed).sum()),
                signed_zero_changes=int(signed_zero.sum()), adjacent_changes=int(unit.sum()),
                max_raw_delta=float(np.abs(raw1-raw0).max()),
                max_clipped_delta=float(np.abs(candidate-origin).max()),
                max_executed_delta=float(np.abs(cmd1.astype(np.float64)-cmd0).max()),
                minimum_origin_margin=float(margin.min()),
                maximum_crossed_origin_margin=float(margin[changed].max()) if changed.any() else None)


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    end = min(auth["stop_epoch"], time.time()+limit)

    def guard():
        prior.guarded(end)

    def forbid(*_args, **_kwargs):
        raise RuntimeError("Fixed-vector diagnosis cannot fit a new vector or start native work")

    assert sync.read(prior.DOC/"EXECUTION.json")["audit_pass"]
    assert sync.read(prior.DOC/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    earlier = sync.read(prior.RUN/"main_result.json")
    assert not earlier["paired_gate"]
    _, logic, _, _ = prior.study.modules()
    from outcome_margin import copy_vector

    learner, torch = logic.L, logic.L.torch
    logic.Native.start = logic.Native.collect = torch.autograd.grad = torch.optim.Adam.step = forbid
    actor, _ = prior.load_actor(learner, prior.W_PRIME, auth["w_prime"])
    actor.requires_grad_(False)
    params = tuple(learner.M.L.variables(actor))
    flatten = torch.nn.utils.parameters_to_vector
    origin = flatten(params).detach().clone()
    hash0 = actor.phash()
    states = []
    for i, item in enumerate(sync.read(prior.PROOF)["shared_training"]):
        path = prior.RAW/f"episode_{i:02d}.npz"
        assert sync.file_sha(path) == item["sha256"]
        with np.load(path, allow_pickle=False) as archive:
            states.append(archive["states"])
    assert [len(batch) for batch in states] == earlier["ppo_batches"]
    reference = [controls(torch, actor, batch) for batch in states]
    arrays = {f"reference_{kind}_{i}": value for i, pair in enumerate(reference)
              for kind, value in zip(("raw", "executed"), pair, strict=True)}
    arms = {}
    for label, _ in prior.ARMS:
        guard()
        path = prior.RUN/f"main_{label}_delta.npy"
        finite = earlier["arms"][label]["finite"]
        delta = np.load(path, allow_pickle=False)
        assert prior.digest_array(delta) == finite["delta_sha256"]
        try:
            copy_vector(torch, params, origin+torch.from_numpy(delta))
            assert prior.digest_array((flatten(params).detach()-origin).numpy()) == finite["delta_sha256"]
            rows = []
            for i, (batch, (raw0, cmd0)) in enumerate(zip(states, reference, strict=True)):
                guard()
                raw1, cmd1 = controls(torch, actor, batch)
                rows.append(compare(raw0, cmd0, raw1, cmd1))
                arrays[f"{label}_raw_{i}"] = raw1
                arrays[f"{label}_executed_{i}"] = cmd1
            assert [r["changed_rows"] for r in rows] == finite["changed_rows"]
            assert [r["max_executed_delta"] for r in rows] == finite["peak_command_delta"]
            arms[label] = dict(batches=rows, linear_row_limit=earlier["arms"][label]["linear"]["row_max_residual"],
                               delta_sha256=finite["delta_sha256"])
        finally:
            copy_vector(torch, params, origin)
        assert actor.phash() == hash0
    role = "audit" if audit else "main"
    with (RUN/f"{role}_commands.npz").open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    guard()
    return dict(state="FIXED_T854_ROUNDING_DIAGNOSED", arms=arms,
                arrays_sha256={key: prior.digest_array(value) for key, value in arrays.items()},
                native_physics_steps=0, optimizer_steps=0, proposals=0,
                duration_contract=dict(native=0, physics=0, commands=0, archived_decisions=1165),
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
