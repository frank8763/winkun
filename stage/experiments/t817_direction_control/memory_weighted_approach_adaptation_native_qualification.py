"""Measure matched frozen adaptation candidates on their prespecified distinct root."""

import argparse
from pathlib import Path
import time
from unittest.mock import patch

import memory_weighted_approach_adaptation_matched_fit as fit
import memory_weighted_endpoint_qualification as endpoints
import memory_weighted_fork as core
import memory_weighted_steering_shadow as shadow
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "approach_adaptation_native_qualification"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor


def solve(auth, audit):
    isolation = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    deadline = min(auth["stop_epoch"], time.time()+limit)
    guard = make_guard(deadline-5, audit=audit)
    reference_doc = core.DOC / "reverse_qualification"
    reference_run = core.BASE_RUN / reference_doc.name
    assert core.read(fit.DOC / "EXECUTION.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    receipt = core.read(fit.DOC / "BACKUP_READBACK_RECEIPT.json")
    assert receipt["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    fitted = core.read(fit.RUN / "main_result.json")
    assert fitted["native_qualification_ready"]
    identity = fitted["qualification"]
    assert identity == auth["qualification"]
    root, = (row for row in core.read(reference_doc / "ROOTS.json")["roots"] if row["id"] == identity["task"])
    old_reset, = (row for row in core.read(reference_run / "RESET_CHECKS.json")["resets"] if row["root"] == identity["task"])
    assert old_reset["scene_sha256"] == identity["scene_sha256"]
    assert old_reset["integration_sha256"] == identity["reset_sha256"]
    assert old_reset["initial120_sha256"] == identity["initial120_sha256"]
    assert old_reset["goal_xy"] == root["goal"] == identity["goal_xy"]
    assert 2*root["cap"] == auth["max_physics"] == 80000 and root["cap"] == identity["physics_cap"]

    from g_seed0_pressure import modules

    _, logic, _, factory = modules()
    learner, torch = logic.L, logic.L.torch
    torch.autograd.grad = torch.Tensor.backward = torch.optim.Adam.step = core.forbid
    assert torch.get_num_threads() == 1 and not torch.cuda.is_initialized()
    actors = []
    for label, row in zip(fit.ARMS, fitted["arms"], strict=True):
        path = fit.RUN / f"{label}.pt"
        assert row["arm"] == label and core.sha(path.read_bytes()) == row["checkpoint_sha256"]
        actor = shadow.load_actor(learner, path, row["policy_sha256"])
        assert learner.M.L.fixed_hash(actor) == auth["backbone"]
        actors.append(actor)
    mix = core.Mixture(torch, *actors)
    open_session = core.open_session

    def checked_session(session_type, worker, job, check, charge):
        session = open_session(session_type, worker, job, check, charge)
        try:
            observed = core.inspect_reset(session)
            assert observed == {key:value for key,value in old_reset.items() if key != "root"}
            return session
        except BaseException:
            session.close()
            raise

    with patch.object(core, "intended_weight", endpoints.whole_episode_weight), patch.object(endpoints, "RUN", RUN):
        if audit:
            logic.Native.start = logic.Native.collect = core.forbid
        else:
            with patch.object(core, "open_session", checked_session):
                endpoints.collect(logic, factory, dict(roots=[root]), mix, auth, guard, deadline)
        reset, = core.read(RUN / "RESET_CHECKS.json")["resets"]
        assert reset == old_reset
        row = endpoints.compare(logic, actors, mix, root, reset, audit, guard)
    assert (RUN / "ATTEMPTS.txt").read_text().splitlines() == [f"{root['id']} 0", f"{root['id']} 1"]
    ordinary, approach = row["endpoints"]
    physics = sum(outcome["physics"] for outcome in row["endpoints"])
    assert 0 < physics <= auth["max_physics"]
    assert all(not ep["timeout"] or ep["physics"] == root["cap"] for ep in row["endpoints"])
    guard()
    return dict(state="MATCHED_APPROACH_ADAPTATION_NATIVE_QUALIFICATION", row=row, reset=reset,
                ordinary_safe=ordinary["safe"], approach_safe=approach["safe"],
                approach_only_safe=approach["safe"] and not ordinary["reached"],
                archived_frozen_controls=identity["controls"], native=2, native_commands=5,
                native_physics_steps=physics, optimizer_steps=0, missing=0,
                policies=[actor.phash() for actor in actors],
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolation)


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
