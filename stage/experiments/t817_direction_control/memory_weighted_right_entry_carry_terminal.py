"""Diagnose a single frozen recurrent-state reset at the audited right approach."""

import argparse
import os
from pathlib import Path
import time

import numpy as np

import memory_weighted_endpoint_qualification as records
import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "right_entry_carry_terminal"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
CUT = 3


def read_arrays(path):
    with np.load(path, allow_pickle=False) as stored:
        return dict(stored)


class CarryReset:
    def __init__(self, actor, baseline, alternate, verify_state=None):
        self.actor = actor
        self.baseline = baseline
        self.alternate = alternate
        self.verify_state = verify_state

    def reset(self):
        self.decision = 0
        self.actor.reset()

    def commands(self, packet):
        step = self.decision
        if step <= CUT:
            assert core.same(packet, self.baseline["states"][step])
        if self.verify_state is not None and step in (CUT,CUT+1):
            self.verify_state(step)
        if step == CUT:
            self.actor.reset()
        proposals = self.actor.commands(packet)
        if step < CUT:
            assert core.same(proposals[1], self.baseline["actions"][step])
        if step == CUT:
            assert core.same(proposals[1], self.alternate["actions"][step])
        self.decision += 1
        return proposals


def collect(auth, root, baseline, alternate, logic, factory, mix, guard, deadline):
    folder = RUN/"factory"
    folder.mkdir()
    _, session_type, worker = core.setup_native(logic,factory,folder,deadline)
    job, = core.jobs(dict(roots=[root]))
    job["fullfield_start_pose"] = [*root["start"],root["start_yaw_rad"]]
    charged = 0

    def charge():
        nonlocal charged
        charged += 1
        assert charged <= auth["max_physics"]

    session = None
    try:
        guard()
        session = core.open_session(session_type,worker,job,guard,charge)
        assert core.inspect_reset(session)==auth["identity"] and session.steps==0
        assert session.cap==root["cap"] and not session.env._collision()
        integration = worker["owner"].E.N.K.R.integration

        def verify_state(step):
            assert session.steps == charged == 100*step
            assert core.same(np.asarray(session.digests),alternate["hold_hash"][:step])
            expected = "matched_integration" if step==CUT else "final_native_integration"
            assert core.same(integration(session.env),alternate[expected])

        core.write(RUN/"ATTEMPT.json",dict(root=root["id"],decision=CUT,physics_cap=auth["max_physics"]))
        wrapped = CarryReset(mix,baseline,alternate,verify_state)
        original_step = session.step

        def step_with_provenance(forced):
            return original_step(forced=forced, owner=int(wrapped.decision == CUT+1))

        session.step = step_with_provenance
        data = core.episode(session,worker,wrapped,dict(root,fork_decision=CUT),1.)
        assert charged==session.steps and wrapped.decision>CUT+1
        records.pack(RUN/"episode.npz",data)
    except BaseException as error:
        records.capture_partial(RUN/"partial",session,worker,error)
        raise
    finally:
        if session is not None:
            session.close()
        assert logic.Native.close()==os.getpid()


def solve(auth, audit):
    isolation = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    deadline = min(auth["stop_epoch"],time.time()+limit)
    guard = make_guard(deadline-5,audit=audit)
    from g_seed0_pressure import modules

    root = core.read(core.ROOT/auth["original_root"])
    assert root["split"]=="training_only" and auth["max_physics"]==root["cap"]==34697
    baseline = read_arrays(core.ROOT/auth["baseline"])
    alternate = read_arrays(core.ROOT/auth["early_hold"])
    assert baseline["end_flags"][-1].tolist() == [1,0,0]
    assert core.score(baseline)["physics"]==32594
    assert core.same(baseline["states"][:CUT+1],alternate["states"][:CUT+1])
    assert core.same(baseline["hold_hash"][:CUT],alternate["hold_hash"][:CUT])
    assert not core.same(baseline["actions"][CUT],alternate["actions"][CUT])
    _,logic,_,factory = modules()
    anchor,adapt,_ = core.load_models(logic,auth)
    torch = logic.L.torch
    mix = core.Mixture(torch,anchor,adapt)
    if not audit:
        collect(auth,root,baseline,alternate,logic,factory,mix,guard,deadline)
    path = RUN/"episode.npz"
    saved = read_arrays(path)
    for key in ("actions","states","hold_hash","native_counts","next_poses"):
        assert core.same(saved[key][:CUT+1],alternate[key][:CUT+1])
    assert core.same(saved["fork_integration"],alternate["matched_integration"])
    row = dict(root,fork_decision=CUT)
    outcome = core.verify_episode(saved,CarryReset(mix,baseline,alternate),auth["identity"],row,1.)
    if audit:
        adapt.reset_noise()
        adapt.sample = False
        hidden = None
        with torch.no_grad():
            for i,(packet,expected) in enumerate(zip(saved["states"],saved["actions"],strict=True)):
                guard()
                if i == CUT:
                    hidden = None
                action,_,hidden,_ = adapt.step(torch.from_numpy(packet[None]),hidden)
                assert core.same(action[0].numpy(),expected)
    assert not outcome["timeout"] or outcome["physics"]==root["cap"]
    guard()
    return dict(state="RIGHT_ENTRY_CARRY_TERMINAL_MEASURED",decision=CUT,prefix_physics=300,
                source_terminal=core.score(baseline),outcome=outcome,archive_sha256=core.sha(path.read_bytes()),
                intervention_action=saved["actions"][CUT].tolist(),qualifying_frozen_families=1,
                native=1,native_commands=4,native_physics_steps=outcome["physics"],optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC/"AUTHORIZATION.json")
    SUPERVISOR.DOC,SUPERVISOR.RUN,SUPERVISOR.ENTRY = DOC,RUN,Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN/f"{role}_result.json",solve(auth,args.audit))
