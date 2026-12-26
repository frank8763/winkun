"""Isolate commands affected by one carry reset on two fixed input streams."""

import argparse
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "right_entry_fixed_input_replay"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
CUT = 3
OFFSETS = (0, 1, 8, 16)


def actions(logic, model, mix, packets, erase, audit, guard):
    output = []
    if audit:
        model.reset_noise()
        model.sample = False
        model.rng = None
        hidden = None
        torch = logic.L.torch
        with torch.no_grad():
            for i,packet in enumerate(packets):
                guard()
                if erase and i == CUT:
                    hidden = None
                command,_,hidden,_ = model.step(torch.from_numpy(packet[None]),hidden)
                output.append(command[0].numpy().copy())
    else:
        mix.reset()
        for i,packet in enumerate(packets):
            guard()
            if erase and i == CUT:
                mix.reset()
            output.append(mix.commands(packet)[1].copy())
    return np.stack(output)


def replay(item, identity, index, logic, model, mix, audit, guard):
    path = core.ROOT/item["path"]
    assert core.sha(path.read_bytes())==item["sha256"]
    with np.load(path,allow_pickle=False) as archive:
        packets,commands,counts = (archive[key] for key in ("states","actions","native_counts"))
        assert archive["scene"].item()==identity["scene_sha256"] and archive["goal"].tolist()==identity["goal_xy"]
        assert core.sha(archive["initial_native_integration"].tobytes())==identity["integration_sha256"]
        assert core.sha(packets[0].tobytes())==identity["initial120_sha256"]
        assert len(packets)==item["decisions"] and int(counts.sum())==item["physics"]
        assert np.isfinite(packets).all() and core.same(packets[1:,117:119],commands[:-1])
        assert np.all(archive["weights"]==1.) and archive["end_flags"][-1].tolist()==[1,0,0]
    normal = actions(logic,model,mix,packets,False,audit,guard)
    reset = actions(logic,model,mix,packets,True,audit,guard)
    assert core.same((normal,reset)[index],commands) and core.same(normal[:CUT],reset[:CUT])
    return normal.astype(np.float64),reset.astype(np.float64),counts


def measure(delta):
    strong = np.flatnonzero(np.max(np.abs(delta),axis=1)>=.05)
    return dict(at_offsets={str(offset):delta[offset].round(8).tolist() for offset in OFFSETS},
                rms=np.sqrt(np.square(delta).mean(axis=0)).round(8).tolist(),
                last_abs_ge_005=(CUT+int(strong[-1])) if len(strong) else None)


def solve(auth,audit):
    isolation = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    guard = make_guard(min(auth["stop_epoch"],time.time()+limit)-5,audit=True)
    from g_seed0_pressure import modules

    _,logic,_,_ = modules()
    keep,adapt,_ = core.load_models(logic,auth)
    mix = core.Mixture(logic.L.torch,keep,adapt)
    archived = [replay(item,auth["identity"],index,logic,adapt,mix,audit,guard)
                for index,item in enumerate(auth["records"])]
    stop = auth["stop_before_decision"]
    assert stop > CUT+max(OFFSETS)
    assert core.same(archived[0][2][:stop],archived[1][2][:stop])
    only = slice(CUT,stop)
    (normal_o,reset_o),(normal_r,reset_r) = [(normal[only],reset[only]) for normal,reset,_ in archived]
    actual = reset_r-normal_o
    direct_o,direct_r = reset_o-normal_o,reset_r-normal_r
    stream_reset,stream_normal = reset_r-reset_o,normal_r-normal_o
    np.testing.assert_allclose(direct_o+stream_reset,actual,atol=1e-15,rtol=0)
    np.testing.assert_allclose(stream_normal+direct_r,actual,atol=1e-15,rtol=0)
    forward = 2*sum(len(arrays[2]) for arrays in archived)
    assert forward==auth["max_forward_per_role"]==1316
    guard()
    return dict(state="RIGHT_ENTRY_FIXED_INPUT_REPLAY_MEASURED",stop_before_decision=stop,
                compared_decisions=stop-CUT,actual=measure(actual),fixed_original=measure(direct_o),
                fixed_intervention=measure(direct_r),input_gap_under_normal=measure(stream_normal),
                input_gap_under_reset=measure(stream_reset),interaction=measure(direct_r-direct_o),
                t786_forward=forward,native=0,native_physics_steps=0,optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise",action="store_true")
    mode.add_argument("--audit",action="store_true")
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
