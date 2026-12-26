"""Qualify one frozen steering shadow on the fitting root and an independent root."""

import argparse
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_endpoint_qualification as endpoint
import memory_weighted_fork as core
import memory_weighted_steering_shadow as shadow
from three_arm_backup import sync


DOC = core.DOC / "steering_shadow_native"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor


class SingleActor:
    def __init__(self, actor, torch):
        self.actor = actor
        self.torch = torch

    def reset(self):
        self.actor.reset_noise()
        self.actor.sample = False
        self.hidden = None

    def commands(self, packet):
        with self.torch.no_grad():
            command, _, self.hidden, _ = self.actor.step(self.torch.from_numpy(packet[None]), self.hidden)
        return np.repeat(command.numpy(), 2, axis=0)


def contracts(auth):
    assert core.read(shadow.DOC / "EXECUTION.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    assert core.read(shadow.DOC / "BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    offline = core.read(shadow.RUN / "main_result.json")
    assert offline["passed"] and offline["shadow_policy_sha256"] == auth["shadow_policy"]
    assert sync.file_sha(shadow.RUN / "shadow_adapters.pt") == offline["checkpoint_sha256"]

    fit = "t865_narrow_training_root_reference"
    doc, run = core.DOC.parent / fit, core.BASE_RUN.parent / fit
    assert core.read(doc / "EXECUTION.json")["audit_pass"]
    assert core.read(doc / "REMOTE_HEAD.json")["backup"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    fit_job = core.read(run / "INPUT_CONTRACT.json")["tasks"][shadow.TRAIN_ROOT]["job"]
    fit_result = next(row for row in core.read(run / "main_result.json")["rows"] if row["task"] == shadow.TRAIN_ROOT)
    assert fit_result["timeout"] and fit_result["physics"] == fit_job["case"]["step_cap"] == 64112
    fit_identity = fit_job["initial_contract"]
    fit_job = dict(fit_job, circle_shift_x_m=0.)

    rev = "reverse_qualification"
    doc, run = core.DOC / rev, core.BASE_RUN / rev
    assert core.read(doc / "EXECUTION.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    assert core.read(doc / "BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    east = next(row for row in core.read(doc / "ROOTS.json")["roots"] if row["id"] == "train_reverse_east")
    assert east == auth["independent_root"] and east["cap"] == 40000
    east_result = next(row for row in core.read(run / "main_result.json")["rows"] if row["root"] == east["id"])
    assert all(row["timeout"] and not row["safe"] for row in east_result["endpoints"])
    east_job, = core.jobs(dict(roots=[east]))
    east_identity = next(row for row in core.read(run / "RESET_CHECKS.json")["resets"] if row["root"] == east["id"])
    east_identity = {key:value for key,value in east_identity.items() if key != "root"}
    assert fit_identity["scene_sha256"] == east_identity["scene_sha256"]
    assert fit_identity["integration_sha256"] != east_identity["integration_sha256"]
    assert fit_identity["goal_xy"] != east_identity["goal_xy"]
    return ((fit_job, fit_identity, [fit_result]), (east_job, east_identity, east_result["endpoints"]))


def collect(logic, factory, jobs, controller, guard, deadline):
    _, session_type, worker = core.setup_native(logic, factory, RUN, deadline)
    measured = []
    try:
        for job, expected, _ in jobs:
            guard()
            zero = core.open_session(session_type, worker, job, guard, core.forbid)
            try:
                reset = core.inspect_reset(zero)
                assert all(reset[key] == value for key,value in expected.items())
                assert zero.steps == zero.env.step_count == 0 and not zero.env._collision()
                measured.append(reset)
            finally:
                zero.close()
        core.write(RUN / "RESET_CHECKS.json", measured)
        for index, ((job, _, _), reset) in enumerate(zip(jobs, measured, strict=True)):
            guard()
            charged, session = 0, None
            cap = job["case"]["step_cap"]

            def charge():
                nonlocal charged
                charged += 1
                assert charged <= cap

            core.write(RUN / f"ATTEMPT_{index}.json", dict(root=job["id"], cap=cap))
            try:
                session = core.open_session(session_type, worker, job, guard, charge)
                assert core.inspect_reset(session) == reset
                record = core.episode(session, worker, controller, dict(fork_decision=0, cap=cap), 1.)
                assert int(record["native_counts"].sum()) == charged
                endpoint.pack(RUN / f"episode_{index}.npz", record)
            except BaseException as exc:
                endpoint.capture_partial(RUN / f"partial_{index}", session, worker, exc)
                raise
            finally:
                if session is not None:
                    session.close()
    finally:
        assert logic.Native.close() == os.getpid()


def solve(auth, audit):
    isolation = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time() + auth["audit_limit_s" if audit else "main_limit_s"])
    next_check = 0.

    def guard(physical=False):
        nonlocal next_check
        if audit and physical:
            core.forbid()
        if time.time() >= deadline - 5:
            raise TimeoutError("Steering shadow native qualification cutoff")
        now = time.monotonic()
        if now >= next_check:
            SUPERVISOR.check_resources()
            next_check = now + .5

    from g_seed0_pressure import modules

    _, logic, _, factory = modules()
    learner, torch = logic.L, logic.L.torch
    torch.autograd.grad = torch.Tensor.backward = torch.optim.Adam.step = core.forbid
    jobs = contracts(auth)
    actor = shadow.load_actor(learner, shadow.RUN / "shadow_adapters.pt", auth["shadow_policy"])
    assert learner.M.L.fixed_hash(actor) == auth["backbone"]
    assert not torch.cuda.is_initialized()
    controller = SingleActor(actor, torch)
    if audit:
        logic.Native.start = logic.Native.collect = core.forbid
    rows = []
    with patch.object(core, "intended_weight", endpoint.whole_episode_weight):
        if not audit:
            collect(logic, factory, jobs, controller, guard, deadline)
        resets = core.read(RUN / "RESET_CHECKS.json")
        for index, ((job, expected, predecessors), reset) in enumerate(zip(jobs,resets,strict=True)):
            guard()
            assert all(reset[key] == value for key,value in expected.items())
            path = RUN / f"episode_{index}.npz"
            with np.load(path,allow_pickle=False) as data:
                record = dict(data)
            row = core.verify_episode(record, controller, reset, dict(cap=job["case"]["step_cap"]), 1.)
            assert core.same(record["fork_integration"],record["initial_native_integration"])
            if audit:
                independent = shadow.executed(actor, torch, record["states"], guard)
                assert core.same(independent,record["actions"])
            rows.append(dict(root=job["id"], **row, reference_physics=[x["physics"] for x in predecessors],
                             reference_timeout=[x["timeout"] for x in predecessors], file_sha256=sync.file_sha(path),
                             remaining_m=float(np.linalg.norm(record["next_poses"][-1,:2]-record["goal"]))))
    return dict(state="STEERING_SHADOW_TRAINING_SIDE_NATIVE_MEASURED", rows=rows,
                policy_sha256=actor.phash(), new_independent_safe_arrival=rows[1]["safe"],
                native=len(rows), native_physics_steps=sum(row["physics"] for row in rows), native_commands=6,
                optimizer_steps=0, elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC / "AUTHORIZATION.json")
    if args.supervise:
        SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN / f"{role}_result.json", solve(auth, args.audit))
