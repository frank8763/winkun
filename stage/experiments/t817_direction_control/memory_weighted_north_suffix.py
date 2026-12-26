"""Two fixed suffix interventions on the audited north-wall collision."""

import argparse
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_endpoint_qualification as endpoints
import memory_weighted_fork as prior


SUPERVISOR = prior.supervisor
DOC = prior.DOC/"north_suffix"
RUN = prior.BASE_RUN/"north_suffix"
WEIGHTS = (0., .5)
ROOT_ID = "train_endpoint_north_turn"
FORK = 55
CAP = 34697


def suffix_weight(decision, fork, weight):
    return 1. if decision < fork else weight


def reference():
    report = prior.read(endpoints.RUN/"main_result.json")
    assert prior.read(endpoints.DOC/"EXECUTION.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    assert prior.read(endpoints.DOC/"BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    original = next(row for row in prior.read(endpoints.DOC/"ROOTS.json")["roots"] if row["id"] == ROOT_ID)
    identity = next(row for row in prior.read(endpoints.RUN/"RESET_CHECKS.json")["resets"] if row["root"] == ROOT_ID)
    outcome = next(row["endpoints"] for row in report["rows"] if row["root"] == ROOT_ID)
    assert outcome[0]["safe"] and outcome[1]["contact"] and original["cap"] == CAP
    path = endpoints.RUN/f"{ROOT_ID}_1.npz"
    assert prior.sha(path.read_bytes()) == outcome[1]["file_sha256"]
    with np.load(path, allow_pickle=False) as original_run:
        baseline = {k:original_run[k] for k in ("states", "hold_hash", "actions")}
    identity.pop("root")
    return dict(original, fork_decision=FORK), identity, outcome, baseline


def collect(logic, factory, mix, row, identity, guard, deadline):
    _, session_type, worker = prior.setup_native(logic, factory, RUN, deadline)
    total = 0

    def charge():
        nonlocal total
        total += 1
        assert total <= 2*CAP

    job, = prior.jobs(dict(roots=[row]))
    try:
        guard()
        check = prior.open_session(session_type, worker, job, guard, prior.forbid)
        try:
            assert prior.inspect_reset(check) == identity and check.env.step_count == 0
        finally:
            check.close()
        prior.write(RUN/"RESET.json", identity)
        for i, weight in enumerate(WEIGHTS):
            guard()
            with (RUN/"ATTEMPTS.txt").open("a") as stream:
                stream.write(f"{i} {weight}\n")
            path = RUN/f"episode_{i:02d}"
            session = None
            try:
                session = prior.open_session(session_type, worker, job, guard, charge)
                assert prior.inspect_reset(session) == identity
                record = prior.episode(session, worker, mix, row, weight)
                endpoints.pack(path.with_suffix(".npz"), record)
            except BaseException as error:
                endpoints.capture_partial(path.with_name(path.name+"_partial"), session, worker, error)
                raise
            finally:
                if session is not None:
                    session.close()
    finally:
        assert logic.Native.close() == os.getpid()


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    start = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time()+auth["audit_limit_s" if audit else "main_limit_s"])
    next_check = 0.

    def guard(physical=False):
        nonlocal next_check
        if physical and audit:
            prior.forbid()
        if time.time() >= deadline-5:
            raise TimeoutError("North suffix cutoff")
        now = time.monotonic()
        if now >= next_check:
            SUPERVISOR.check_resources()
            next_check = now+.5

    from g_seed0_pressure import modules

    _, logic, _, factory = modules()
    row, identity, archived, baseline = reference()
    keep, adapt, backbone = prior.load_models(logic, auth)
    mix = prior.Mixture(logic.L.torch, keep, adapt)
    output, forks = [], []
    with patch.object(prior, "intended_weight", suffix_weight):
        if audit:
            logic.Native.start = logic.Native.collect = prior.forbid
        else:
            collect(logic, factory, mix, row, identity, guard, deadline)
        assert prior.read(RUN/"RESET.json") == identity
        for i, weight in enumerate(WEIGHTS):
            guard()
            path = RUN/f"episode_{i:02d}.npz"
            with np.load(path, allow_pickle=False) as stored:
                record = dict(stored)
            result = prior.verify_episode(record, mix, identity, row, weight)
            assert result["fork_reached"] and prior.same(record["hold_hash"][:FORK], baseline["hold_hash"][:FORK])
            assert prior.same(record["states"][FORK], baseline["states"][FORK])
            assert prior.same(record["actions"][:FORK], baseline["actions"][:FORK])
            forks.append(record["fork_integration"])
            first_gap = float(np.abs(record["actions"][FORK]-baseline["actions"][FORK]).max())
            remaining = float(np.linalg.norm(record["next_poses"][-1, :2]-record["goal"]))
            output.append(dict(weight=weight, **result, decision_55_command_gap=first_gap,
                               final_distance_m=remaining, file_sha256=prior.sha(path.read_bytes())))
    assert prior.same(forks[0], forks[1])
    assert [keep.phash(), adapt.phash()] == auth["policies"]
    return dict(state="FROZEN_NORTH_SUSTAINED_SUFFIX_COMPLETE", rows=output, archived_endpoints=archived,
                matched_prefix_decisions=FORK, exact_fork_integration_sha256=prior.sha(forks[0].tobytes()),
                native_physics_steps=sum(r["physics"] for r in output), native=2, native_commands=5,
                optimizer_steps=0, backbone_sha256=backbone, isolated_scope="single training family",
                elapsed_seconds=time.monotonic()-start, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = prior.read(DOC/"AUTHORIZATION.json")
    if args.supervise:
        SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        prior.write(RUN/f"{role}_result.json", solve(auth, args.audit))
