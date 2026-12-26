"""Qualify two frozen branch endpoints on new training-only reset families."""

import argparse
import io
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_fork as prior


ROOT = prior.ROOT
DOC = prior.DOC / "endpoint_qualification"
RUN = prior.BASE_RUN / "endpoint_qualification"
supervisor = prior.supervisor
ARMS = (0., 1.)


def whole_episode_weight(_decision, _fork, weight):
    return weight


def pack(path, data):
    payload = io.BytesIO()
    np.savez_compressed(payload, **data)
    assert payload.tell() <= prior.SLOT
    with path.open("xb") as stream:
        stream.write(payload.getbuffer())


def capture_partial(path, session, worker, error):
    charged = session.steps if session is not None else 0
    prior.write(path.with_suffix(".json"), dict(steps=charged, error=str(error),
                finished_decisions=len(session.rows) if session is not None else 0))
    if session is not None and session.rows:
        native = worker["owner"].E.N.K.R.integration
        pack(path.with_suffix(".npz"), dict(session.arrays(actor_fields=False),
             actual_integration=native(session.env).copy(), actual_packet=session.packet(),
             hold_hash=np.asarray(session.digests)))


def collect(logic, factory, config, mix, auth, guard, deadline):
    runtime, session_type, worker = prior.setup_native(logic, factory, RUN, deadline)
    resets = []
    total = 0

    def charge():
        nonlocal total
        total += 1
        assert total <= auth["max_physics"]

    try:
        for row, job in zip(config["roots"], prior.jobs(config), strict=True):
            guard()
            session = prior.open_session(session_type, worker, job, guard, prior.forbid)
            try:
                identity = prior.inspect_reset(session)
                assert identity["native_steps"] == session.env.step_count == 0
                assert not session.env._collision()
                assert identity["goal_xy"] == job["fullfield_goal_xy"]
                assert np.max(np.abs(np.asarray(identity["actual_execution_pose"])-job["fullfield_start_pose"])) < 1e-10
                resets.append(dict(identity, root=row["id"]))
            finally:
                session.close()
        assert len({row["integration_sha256"] for row in resets}) == len(resets)
        assert len({tuple(row["goal_xy"]) for row in resets}) == len(resets)
        assert len({row["scene_sha256"] for row in resets}) == 1
        prior.write(RUN/"RESET_CHECKS.json", dict(resets=resets, runtime=runtime))
        for row, job, identity in zip(config["roots"], prior.jobs(config), resets, strict=True):
            for weight in ARMS:
                guard()
                with (RUN/"ATTEMPTS.txt").open("a") as log:
                    log.write(f"{row['id']} {int(weight)}\n")
                session = None
                path = RUN/f"{row['id']}_{int(weight)}"
                try:
                    session = prior.open_session(session_type, worker, job, guard, charge)
                    assert prior.inspect_reset(session) == {k:v for k,v in identity.items() if k != "root"}
                    assert session.steps == 0
                    record = prior.episode(session, worker, mix, row, weight)
                    pack(path.with_suffix(".npz"), record)
                except BaseException as error:
                    capture_partial(path.with_name(path.name+"_partial"), session, worker, error)
                    raise
                finally:
                    if session is not None:
                        session.close()
    finally:
        assert logic.Native.close() == os.getpid()


def compare(logic, models, mix, row, identity, audit, guard):
    torch = logic.L.torch
    endpoints, outcomes = [], []
    for i, weight in enumerate(ARMS):
        guard()
        path = RUN/f"{row['id']}_{i}.npz"
        with np.load(path, allow_pickle=False) as data:
            record = dict(data)
        result = prior.verify_episode(record, mix, identity, row, weight)
        assert prior.same(record["fork_integration"], record["initial_native_integration"])
        assert np.all(record["weights"] == weight)
        if audit:
            original = models[i]
            original.reset_noise()
            original.sample = False
            hidden = None
            with torch.no_grad():
                for packet, expected in zip(record["states"], record["actions"], strict=True):
                    action, _, hidden, _ = original.step(torch.from_numpy(packet[None]), hidden)
                    assert prior.same(action[0].numpy(), expected)
        gap = float(np.abs(record["blend"][:, 0]-record["blend"][:, 1]).max())
        remaining = float(np.linalg.norm(record["next_poses"][-1, :2]-record["goal"]))
        outcomes.append(dict(weight=weight, **result, max_same_history_command_gap=gap, final_distance_m=remaining,
                             file_sha256=prior.sha(path.read_bytes())))
        endpoints.append(record)

    left, right = endpoints
    common = min(len(left["actions"]), len(right["actions"]))
    different = np.flatnonzero(np.any(left["actions"][:common].view(np.uint32) !=
                                      right["actions"][:common].view(np.uint32), axis=1))
    first = int(different[0]) if len(different) else None
    prefix = common if first is None else first
    assert prior.same(left["hold_hash"][:prefix], right["hold_hash"][:prefix])
    if first is not None:
        assert prior.same(left["states"][first], right["states"][first])
    outcome_a, outcome_b = outcomes
    unambiguous = ((outcome_a["safe"] and not outcome_b["reached"]) or
                   (outcome_b["safe"] and not outcome_a["reached"]))
    assert not unambiguous or first is not None
    return dict(root=row["id"], family=row["family"], endpoints=outcomes,
                first_distinct_command_decision=first, prefix_holds_exact=prefix,
                qualifies_safe_vs_nonarrival=unambiguous)


def solve(auth, audit):
    isolated = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    start = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time()+auth["audit_limit_s" if audit else "main_limit_s"])
    next_check = 0.

    def guard(physical=False):
        nonlocal next_check
        if physical and audit:
            prior.forbid()
        if time.time() >= deadline-5:
            raise TimeoutError("Frozen endpoint qualification deadline")
        now = time.monotonic()
        if now >= next_check:
            supervisor.check_resources()
            next_check = now+.5

    from g_seed0_pressure import modules

    _, logic, _, factory = modules()
    keep, adapt, backbone = prior.load_models(logic, auth)
    mix = prior.Mixture(logic.L.torch, keep, adapt)
    config = prior.read(DOC/"ROOTS.json")
    roots = config["roots"]
    assert len({r["family"] for r in roots}) == len(roots) == 4
    assert 2*sum(r["cap"] for r in roots) == auth["max_physics"]
    with patch.object(prior, "intended_weight", whole_episode_weight):
        if audit:
            logic.Native.start = logic.Native.collect = prior.forbid
        else:
            collect(logic, factory, config, mix, auth, guard, deadline)
        resets = prior.read(RUN/"RESET_CHECKS.json")["resets"]
        rows = [compare(logic, (keep, adapt), mix, row, identity, audit, guard)
                for row, identity in zip(roots, resets, strict=True)]
    assert (RUN/"ATTEMPTS.txt").read_text().splitlines() == [f"{r['id']} {int(w)}" for r in roots for w in ARMS]
    assert [keep.phash(), adapt.phash()] == auth["policies"]
    physics = sum(ep["physics"] for row in rows for ep in row["endpoints"])
    assert 0 < physics <= auth["max_physics"]
    supported = [row["family"] for row in rows if row["qualifies_safe_vs_nonarrival"]]
    return dict(state="FROZEN_ENDPOINT_QUALIFICATION_COMPLETE", native=8, native_commands=14, rows=rows,
                qualifying_families=supported, qualification_pass=len(supported) >= 2,
                native_physics_steps=physics, optimizer_steps=0, backbone_sha256=backbone,
                policies=auth["policies"], elapsed_seconds=time.monotonic()-start, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = prior.read(DOC/"AUTHORIZATION.json")
    if args.supervise:
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = DOC, RUN, Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.main()
    else:
        role = "audit" if args.audit else "main"
        prior.write(RUN/f"{role}_result.json", solve(auth, args.audit))
