"""Probe the recurrent contribution at one pinned archived decision."""

import argparse
from pathlib import Path
import time

import numpy as np

import memory_weighted_first_goal_response as reset_probe
import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "right_approach_carry_probe"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
DECISION = 19


def read_history(item, pin):
    path=core.ROOT/item["path"]
    assert core.sha(path.read_bytes())==item["sha256"]
    with np.load(path,allow_pickle=False) as archive:
        assert archive["scene"].item()==pin["identity"]["scene_sha256"]
        assert archive["goal"].tolist()==pin["original_goal"]
        assert core.sha(archive["initial_native_integration"].tobytes())==pin["identity"]["integration_sha256"]
        assert core.sha(archive["states"][0].tobytes())==pin["identity"]["initial120_sha256"]
        assert archive["end_flags"][-1].tolist()==[1,0,0] and not archive["end_flags"][:-1].any()
        states=archive["states"][:DECISION+1]
        commands=archive["actions"][:DECISION+1]
        assert states.shape==(DECISION+1,120) and core.same(states[1:,117:119],commands[:-1])
        assert np.all(archive["native_counts"][:DECISION+1]==100)
        return states,commands


def replay(logic,actors,states,audit,guard):
    torch=logic.L.torch
    if not audit:
        mix=core.Mixture(torch,*actors)
        mix.reset()
        result=[]
        for packet in states:
            guard()
            result.append(mix.commands(packet))
        return np.stack(result)
    all_commands=[]
    for actor in actors:
        actor.reset_noise()
        actor.sample=False
        actor.rng=None
        carry=None
        commands=[]
        with torch.no_grad():
            for packet in states:
                guard()
                output,_,carry,_=actor.step(torch.from_numpy(packet[None]),carry)
                commands.append(output[0].numpy().copy())
        all_commands.append(np.stack(commands))
    return np.stack(all_commands,axis=1)


def solve(auth,audit):
    isolation=SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started=time.monotonic()
    limit=auth["audit_limit_s" if audit else "main_limit_s"]
    guard=make_guard(min(auth["stop_epoch"],time.time()+limit),audit=True)
    from g_seed0_pressure import modules

    assert auth["decision"]==DECISION
    pin=core.read(core.DOC/"archived_right_turn_goal/NEXT_INPUT_PIN.json")
    assert pin["policies"]==auth["policies"]
    _,logic,_,_=modules()
    actors=core.load_models(logic,auth)[:2]
    rows=[]
    for arm,item in enumerate(pin["first_command_archive_sources"]):
        guard()
        assert item["weight"]==float(arm)
        states,commands=read_history(item,pin)
        original=replay(logic,actors,states,audit,guard)
        assert core.same(original[:,arm],commands)
        blank,=reset_probe.observe(logic,actors,[(None,states[DECISION])],audit,guard)
        rows.append(dict(history=("T501","T786")[arm],commands=[
            dict(policy=label,first=original[0,i].tolist(),carried=original[-1,i].tolist(),no_carry=blank[i].tolist(),
                 no_carry_minus_carried=(blank[i].astype(np.float64)-original[-1,i]).tolist())
            for i,label in enumerate(("T501","T786"))]))
    guard()
    return dict(state="RIGHT_APPROACH_CARRY_PROBE_MEASURED",decision=DECISION,histories=rows,native=0,native_physics_steps=0,
                native_initializations=0,optimizer_steps=0,effective_endpoint_forward_calls=84,
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise",action="store_true")
    mode.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    auth=core.read(DOC/"AUTHORIZATION.json")
    SUPERVISOR.DOC,SUPERVISOR.RUN,SUPERVISOR.ENTRY=DOC,RUN,Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE=auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP=True
        SUPERVISOR.main()
    else:
        role="audit" if args.audit else "main"
        core.write(RUN/f"{role}_result.json",solve(auth,args.audit))
