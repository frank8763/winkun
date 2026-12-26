"""Qualify the missing T501 endpoint on the archived T837 training goal."""

import argparse
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_endpoint_qualification as endpoints
import memory_weighted_fork as core


DOC = core.DOC/"short_goal_control"
RUN = core.BASE_RUN/"short_goal_control"
SOURCE = core.DOC.parent/"t837_deterministic_donor_goal"
SOURCE_RUN = core.BASE_RUN.parent/SOURCE.name
TASK = "t834_training_prefix_3"
CAP = 34697
SUPERVISOR = core.supervisor


def source():
    assert core.read(SOURCE/"EXECUTION.json")["audit_pass"]
    assert core.read(SOURCE/"REMOTE_HEAD.json")["backup"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    report = core.read(SOURCE_RUN/"main_result.json")
    assert report["training_label_eligible"] and report["row"]["safe"] and report["row"]["task"] == TASK
    job = core.read(SOURCE_RUN/"INPUT_CONTRACT.json")
    assert job["id"] == job["source_reset_id"] == TASK and job["case"]["step_cap"] == CAP
    path = SOURCE_RUN/"episode_00.npz"
    assert core.sha(path.read_bytes()) == report["row"]["raw_sha256"]
    with np.load(path, allow_pickle=False) as archive:
        fields = {key:archive[key] for key in ("states", "actions", "end_flags", "initial_native_integration")}
    assert fields["end_flags"][-1].tolist() == [0, 1, 0] and not fields["end_flags"][:-1].any()
    assert core.sha(fields["states"][0].tobytes()) == job["initial_contract"]["initial120_sha256"]
    assert core.sha(fields["initial_native_integration"].tobytes()) == job["initial_contract"]["integration_sha256"]
    return job, report["row"], fields


def collect(logic, factory, job, mix, row, guard, deadline):
    _, session_type, worker = core.setup_native(logic, factory, RUN, deadline)
    worker["module"].ACTIVE = dict(worker["original"], circle_shift_x_m=job["circle_shift_x_m"])
    charged = 0

    def charge():
        nonlocal charged
        charged += 1
        assert charged <= CAP

    session = None
    try:
        guard()
        session = session_type(job, worker["native"], worker["create"], worker["wrapper"], guard, charge)
        identity = core.inspect_reset(session)
        assert all(identity[k] == v for k,v in job["initial_contract"].items())
        assert identity["native_steps"] == session.env.step_count == 0 and not session.env._collision()
        core.write(RUN/"RESET.json", identity)
        core.write(RUN/"ATTEMPT.json", dict(task=TASK, branch="T501", cap=CAP))
        record = core.episode(session, worker, mix, row, 0.)
        assert int(record["native_counts"].sum()) == charged
        endpoints.pack(RUN/"t501.npz", record)
    except BaseException as error:
        endpoints.capture_partial(RUN/"partial", session, worker, error)
        raise
    finally:
        if session is not None:
            session.close()
        assert logic.Native.close() == os.getpid()


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    start = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time()+auth["audit_limit_s" if audit else "main_limit_s"])
    next_check = 0.

    def guard(physical=False):
        nonlocal next_check
        if physical and audit:
            core.forbid()
        if time.time() >= deadline-5:
            raise TimeoutError("Short goal control deadline")
        now = time.monotonic()
        if now >= next_check:
            SUPERVISOR.check_resources()
            next_check = now+.5

    from g_seed0_pressure import modules

    _, logic, _, factory = modules()
    keep, adapt, backbone = core.load_models(logic, auth)
    mix = core.Mixture(logic.L.torch, keep, adapt)
    job, archived, record = source()
    alternatives = []
    for x, action in zip(record["states"], record["actions"], strict=True):
        guard()
        endpoints_at_state = mix.commands(x)
        assert core.same(endpoints_at_state[1], action)
        alternatives.append(endpoints_at_state[0])
    changed = np.flatnonzero(np.any(np.asarray(alternatives).view(np.uint32) != record["actions"].view(np.uint32), axis=1))
    result = None
    if len(changed):
        row = dict(fork_decision=0, cap=CAP)
        with patch.object(core, "intended_weight", endpoints.whole_episode_weight):
            if audit:
                logic.Native.start = logic.Native.collect = core.forbid
            else:
                collect(logic, factory, job, mix, row, guard, deadline)
            identity = core.read(RUN/"RESET.json")
            assert all(identity[k] == v for k,v in job["initial_contract"].items())
            path = RUN/"t501.npz"
            with np.load(path, allow_pickle=False) as archive:
                observed = dict(archive)
            result = core.verify_episode(observed, mix, identity, row, 0.)
            assert core.same(observed["initial_native_integration"], record["initial_native_integration"])
            if audit:
                keep.reset_noise()
                keep.sample = False
                hidden = None
                torch = logic.L.torch
                with torch.no_grad():
                    for x, command in zip(observed["states"], observed["actions"], strict=True):
                        out, _, hidden, _ = keep.step(torch.from_numpy(x[None]), hidden)
                        assert core.same(out[0].numpy(),command)
            result = dict(result, file_sha256=core.sha(path.read_bytes()),
                          final_distance_m=float(np.linalg.norm(observed["next_poses"][-1,:2]-observed["goal"])))
    assert [keep.phash(), adapt.phash()] == auth["policies"]
    return dict(state="EXACT_TRAINING_SHORT_GOAL_BASELINE", task=TASK, archived_t786=archived, t501=result,
                reverse_qualification=bool(result and not result["reached"]),
                on_donor_rows=len(record["states"]), changed_rows=len(changed),
                first_change=int(changed[0]) if len(changed) else None,
                backbone_sha256=backbone, native=int(result is not None), native_commands=4 if result else 0,
                native_physics_steps=result["physics"] if result else 0, optimizer_steps=0,
                elapsed_seconds=time.monotonic()-start, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC/"AUTHORIZATION.json")
    if args.supervise:
        SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN/f"{role}_result.json", solve(auth,args.audit))
