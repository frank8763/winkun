"""Qualify the saved T852 PPO policy once on a predetermined training-only root."""

import argparse
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard
from memory_weighted_steering_shadow import executed
from memory_weighted_steering_shadow_native import SingleActor, collect


DOC = core.DOC / "ppo_branch_source"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
TASK = "t502_field_sector0_offset1"
CAP = 34697


def verify_reference(path, identity, actor, torch, check, *, legacy=False):
    with np.load(path, allow_pickle=False) as record:
        assert record["end_flags"][-1].tolist() == [0,0,1] and not record["end_flags"][:-1].any()
        assert int(record["native_counts"].sum()) == CAP
        assert not record["stochastic"].any() and not record["ownership"].any()
        assert core.sha(record["initial_native_integration"].tobytes()) == identity["integration_sha256"]
        assert core.sha(record["states"][0].tobytes()) == identity["initial120_sha256"]
        assert core.same(record["states"][1:,117:119],record["actions"][:-1])
        assert record["task_goal_xy"].tolist() == identity["goal_xy"]
        scene = record["scene_sha256"].tobytes().hex() if legacy else record["scene"].item()
        assert scene == identity["scene_sha256"]
        actions = executed(actor,torch,record["states"],check)
        assert core.same(actions,record["actions"])
        return record["states"],actions


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    deadline = min(auth["stop_epoch"],time.time()+limit)
    check = make_guard(deadline-5,audit=audit)
    sources = core.read(DOC/"SOURCES.json")
    assert sources["task"] == TASK and sources["training_only"]
    job = sources["job"]
    identity = job["initial_contract"]
    assert job["case"]["step_cap"] == CAP and job["circle_shift_x_m"] == 0.

    from g_seed0_pressure import modules

    _, logic, _, factory = modules()
    learner,torch = logic.L,logic.L.torch
    keep,adapt,backbone = core.load_models(logic,auth)
    checkpoint = sources["candidate"]
    saved = torch.load(core.ROOT/checkpoint["path"], map_location="cpu", weights_only=True)
    assert learner.M.digest(saved) == checkpoint["state_sha256"]
    actor = learner.make_actor().eval().requires_grad_(False)
    learner.set_adapters(actor,saved["adapters"])
    assert actor.phash() == saved["policy_hash"] == checkpoint["policy_sha256"]
    assert learner.M.L.fixed_hash(actor) == backbone
    assert actor.phash() not in auth["policies"]
    assert not torch.cuda.is_initialized()

    references = sources["frozen_references"]
    verify_reference(core.ROOT/references[0]["path"],identity,keep,torch,check,legacy=True)
    states, anchor = verify_reference(core.ROOT/references[1]["path"],identity,adapt,torch,check)
    candidate = executed(actor,torch,states,check)
    differences = np.any(anchor.view(np.uint32)!=candidate.view(np.uint32),axis=1)
    observed = None
    if differences.any():
        controller = SingleActor(actor,torch)
        if audit:
            logic.Native.start = logic.Native.collect = core.forbid
        else:
            # The prior collector creates and checks two sessions and keeps any partial record.
            with patch("memory_weighted_steering_shadow_native.RUN",RUN):
                collect(logic,factory,[(job,identity,references)],controller,check,deadline)
        reset, = core.read(RUN/"RESET_CHECKS.json")
        assert all(reset[k]==v for k,v in identity.items())
        path = RUN/"episode_0.npz"
        with np.load(path,allow_pickle=False) as disk:
            record = dict(disk)
        observed = core.verify_episode(record,controller,reset,dict(fork_decision=0,cap=CAP),1.)
        assert core.same(record["initial_native_integration"],record["fork_integration"])
        if audit:
            assert core.same(executed(actor,torch,record["states"],check),record["actions"])
        observed.update(file_sha256=core.sha(path.read_bytes()),
            remaining_m=float(np.linalg.norm(record["next_poses"][-1,:2]-record["goal"])))
    return dict(state="ARCHIVED_PPO_BRANCH_TRAINING_CAPABILITY_MEASURED", task=TASK,
                source_policy=checkpoint["policy_sha256"],backbone_sha256=backbone,
                on_reference_rows=len(anchor), changed_rows=int(differences.sum()),candidate=observed,
                safe=bool(observed and observed["safe"]),native=int(observed is not None),
                native_physics_steps=observed["physics"] if observed else 0,
                native_commands=4 if observed else 0,optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise",action="store_true")
    mode.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC/"AUTHORIZATION.json")
    if args.supervise:
        SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC,RUN,Path(__file__).resolve()
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN/f"{role}_result.json",solve(auth,args.audit))
