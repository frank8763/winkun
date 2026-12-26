"""One geometry-calibrated steering intervention on a frozen training-only failure."""

import argparse
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_endpoint_qualification as endpoint
import memory_weighted_fork as core


DOC = core.DOC/"terminal_steering"
RUN = core.BASE_RUN/"terminal_steering"
REVERSE = core.BASE_RUN/"reverse_qualification"
SCREEN = core.BASE_RUN/"terminal_geometry"
SUPERVISOR = core.supervisor
FORK, WINDOW = 261, 26
CAP = 34697


class SteeringProbe:
    def __init__(self,mix,steer):
        self.mix = mix
        self.steer = np.float32(steer)

    def reset(self):
        self.mix.reset()
        self.index = 0

    def commands(self,packet):
        outputs = self.mix.commands(packet)
        if FORK <= self.index < FORK+WINDOW:
            outputs[1,1] = self.steer
        self.index += 1
        return outputs


def locked_source(auth):
    screen_doc = core.DOC/"terminal_geometry"
    assert core.read(screen_doc/"EXECUTION.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    assert core.read(screen_doc/"BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    result = core.read(SCREEN/"main_result.json")
    atom = next(row for row in result["rows"] if row["role"] == "north_timeout_1")
    entry, close = atom["bands"]
    assert (entry["index"],close["index"]-entry["index"]) == (FORK,WINDOW)
    assert not entry["target_disk_excluded_on_targetward_constant_curvature"] and close["target_disk_excluded_on_targetward_constant_curvature"]
    shape = result["shape"]
    steer = math.copysign(math.atan(shape["axle_m"]/entry["exact_center_hit_arc_radius_m"])/
                          shape["center_steer_limit_rad"],entry["target_angle_deg"])
    assert -1. < steer < 0. and float(np.float32(steer)) == auth["steer_float32"]
    path = REVERSE/"train_reverse_north_1.npz"
    assert core.sha(path.read_bytes()) == atom["file_sha256"]
    with np.load(path,allow_pickle=False) as archive:
        baseline = {k:archive[k] for k in ("states","actions","hold_hash","end_flags","native_counts","next_poses","goal")}
    assert baseline["end_flags"][-1].tolist() == [0,0,1] and int(baseline["native_counts"].sum()) == CAP
    root = next(row for row in core.read(core.DOC/"reverse_qualification/ROOTS.json")["roots"] if row["id"] == "train_reverse_north")
    identity = next(row for row in core.read(REVERSE/"RESET_CHECKS.json")["resets"] if row["root"] == root["id"])
    return dict(root,fork_decision=FORK), {k:v for k,v in identity.items() if k != "root"}, baseline


def collect(logic,factory,row,identity,controller,guard,deadline):
    _,kind,worker = core.setup_native(logic,factory,RUN,deadline)
    job, = core.jobs(dict(roots=[row]))
    session = None
    charged = 0

    def charge():
        nonlocal charged
        charged += 1
        assert charged <= CAP

    try:
        zero = core.open_session(kind,worker,job,guard,core.forbid)
        try:
            assert core.inspect_reset(zero) == identity and zero.env.step_count == 0
        finally:
            zero.close()
        core.write(RUN/"ATTEMPT.json",dict(root=row["id"],fork_decision=FORK,window=WINDOW))
        session = core.open_session(kind,worker,job,guard,charge)
        assert core.inspect_reset(session) == identity
        with patch.object(core,"intended_weight",endpoint.whole_episode_weight):
            arrays = core.episode(session,worker,controller,row,1.)
        assert int(arrays["native_counts"].sum()) == charged
        endpoint.pack(RUN/"episode.npz",arrays)
    except BaseException as error:
        endpoint.capture_partial(RUN/"partial",session,worker,error)
        raise
    finally:
        if session is not None:
            session.close()
        assert logic.Native.close() == os.getpid()


def solve(auth,audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    start = time.monotonic()
    deadline = min(auth["stop_epoch"],time.time()+auth["audit_limit_s" if audit else "main_limit_s"])
    next_check = 0.

    def guard(physical=False):
        nonlocal next_check
        if audit and physical:
            core.forbid()
        if time.time() >= deadline-5:
            raise TimeoutError("Terminal steering diagnostic cutoff")
        now = time.monotonic()
        if now >= next_check:
            SUPERVISOR.check_resources()
            next_check = now+.5

    from g_seed0_pressure import modules

    row, identity, baseline = locked_source(auth)
    _,logic,_,factory = modules()
    keep,adapt,backbone = core.load_models(logic,auth)
    controller = SteeringProbe(core.Mixture(logic.L.torch,keep,adapt),auth["steer_float32"])
    if audit:
        logic.Native.start = logic.Native.collect = core.forbid
    else:
        collect(logic,factory,row,identity,controller,guard,deadline)
    path = RUN/"episode.npz"
    with np.load(path,allow_pickle=False) as original:
        record = dict(original)
    with patch.object(core,"intended_weight",endpoint.whole_episode_weight):
        outcome = core.verify_episode(record,controller,identity,row,1.)
    assert outcome["fork_reached"]
    for field in ("hold_hash","actions","states"):
        assert core.same(record[field][:FORK],baseline[field][:FORK])
    assert core.same(record["states"][FORK],baseline["states"][FORK])
    if audit:
        torch = logic.L.torch
        adapt.reset_noise()
        adapt.sample = False
        hidden = None
        with torch.no_grad():
            for i,(packet,actual) in enumerate(zip(record["states"],record["actions"],strict=True)):
                guard()
                action,_,hidden,_ = adapt.step(torch.from_numpy(packet[None]),hidden)
                expected = action[0].numpy().copy()
                if FORK <= i < FORK+WINDOW:
                    expected[1] = controller.steer
                assert core.same(actual,expected)
    pose = np.vstack((record["poses"],record["next_poses"][-1:]))
    distances = np.linalg.norm(pose[:,:2]-record["goal"],axis=1)
    return dict(state="ONE_TERMINAL_STEERING_PROBE_COMPLETE",outcome=outcome,
                reference_state="TIMEOUT",reference_final_distance_m=float(np.linalg.norm(baseline["next_poses"][-1,:2]-baseline["goal"])),
                nearest_decision_distance_m=float(distances.min()),final_distance_m=float(distances[-1]),
                unchanged_prefix_decisions=FORK,window_decisions=min(WINDOW,len(record["states"])-FORK),
                first_steer_change=float(record["actions"][FORK,1]-baseline["actions"][FORK,1]),
                steer_float32=auth["steer_float32"],file_sha256=core.sha(path.read_bytes()),
                native=1,native_commands=4,native_physics_steps=outcome["physics"],optimizer_steps=0,
                backbone_sha256=backbone,elapsed_seconds=time.monotonic()-start,isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise",action="store_true")
    mode.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    auth=core.read(DOC/"AUTHORIZATION.json")
    if args.supervise:
        SUPERVISOR.DOC,SUPERVISOR.RUN,SUPERVISOR.ENTRY=DOC,RUN,Path(__file__).resolve()
        SUPERVISOR.SCOUT_WAIT_DEADLINE=auth["scout_wait_stop_epoch"]
        SUPERVISOR.main()
    else:
        role="audit" if args.audit else "main"
        core.write(RUN/f"{role}_result.json",solve(auth,args.audit))
