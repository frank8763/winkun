"""Compare a fixed left/right target pair on the same zero-step Stage state."""

import argparse
import math
import os
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "first_goal_response"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
GOAL_FIELDS = (48, 49, 50, 51, 52, 72, 73, 84, 85, 96, 97, 108, 109)


def archives(pin):
    states, commands = [], []
    for i,item in enumerate(pin["first_command_archive_sources"]):
        path = core.ROOT / item["path"]
        assert item["weight"] == float(i) and core.sha(path.read_bytes()) == item["sha256"]
        with np.load(path,allow_pickle=False) as original:
            assert float(original["weights"][0]) == float(i)
            assert original["scene"].item() == pin["identity"]["scene_sha256"]
            assert original["goal"].tolist() == pin["original_goal"]
            assert core.sha(original["initial_native_integration"].tobytes()) == pin["identity"]["integration_sha256"]
            states.append(original["states"][0])
            commands.append(original["actions"][0])
    assert len(states)==2 and core.same(states[0],states[1])
    return states[0],np.stack(commands)


def packets(logic, factory, root, pin, audit, guard, deadline):
    import mujoco

    mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = core.forbid
    assert mujoco.get_mjcb_control() is None
    logic.L.make_actor = lambda: None
    folder = RUN / ("audit_factory" if audit else "main_factory")
    folder.mkdir()
    _, session_type, worker = core.setup_native(logic, factory, folder, deadline)
    output = []
    try:
        assert worker["actor"] is None
        for label in ("original_goal","mirrored_goal"):
            job, = core.jobs({"roots":[root]})
            goal = pin[label]
            job["fullfield_goal_xy"] = goal
            job["fullfield_start_pose"] = pin["identity"]["actual_execution_pose"]
            guard()
            session = core.open_session(session_type,worker,job,guard,core.forbid)
            try:
                identity = core.inspect_reset(session)
                expected = pin["identity"]
                assert identity["scene_sha256"]==expected["scene_sha256"]
                assert identity["integration_sha256"]==expected["integration_sha256"]
                assert identity["actual_execution_pose"]==expected["actual_execution_pose"]
                assert identity["goal_xy"]==goal and identity["native_steps"]==0
                assert session.steps==session.env.step_count==session.env.data.time==0
                assert session.cap==session.env.max_steps==root["cap"] and not session.env._collision()
                from reset_contract import check_history

                check_history(*worker["wrapper"].get(session.env), expected["actual_execution_pose"], goal)
                packet = session.packet().copy()
                assert packet.shape==(120,) and np.isfinite(packet).all() and not packet[117:119].any()
                assert core.same(packet[:48],session.env._lidar48())
                output.append((identity,packet))
            finally:
                session.close()
    finally:
        assert logic.Native.close()==os.getpid()
    return output


def observe(logic, actors, rows, audit, guard):
    torch = logic.L.torch
    commands = []
    if not audit:
        mix = core.Mixture(torch,*actors)
    for _,packet in rows:
        guard()
        if not audit:
            mix.reset()
            commands.append(mix.commands(packet))
            continue
        paired = []
        for actor in actors:
            actor.reset_noise()
            actor.sample = False
            actor.rng = None
            with torch.no_grad():
                output,_,_,_ = actor.step(torch.from_numpy(packet[None]),None)
            paired.append(output[0].numpy().copy())
        commands.append(np.stack(paired))
    return commands


def solve(auth,audit):
    isolation = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    deadline = min(auth["stop_epoch"],time.time()+limit)
    guard = make_guard(deadline-5,audit=True)
    from g_seed0_pressure import modules

    _,logic,_,factory = modules()
    root = core.read(core.DOC/"right_side_approach_identity/ROOT.json")
    path = core.DOC/"archived_right_turn_goal/NEXT_INPUT_PIN.json"
    pin = core.read(path)
    assert auth["policies"]==pin["policies"] and auth["mask"]==list(GOAL_FIELDS)
    assert root["goal"]==pin["original_goal"] and root["start_yaw_rad"]==0.
    dx = pin["original_goal"][0]-root["start"][0]
    dy = pin["original_goal"][1]-root["start"][1]
    assert dx>0. and dy<0.
    assert pin["mirrored_goal"][0]==pin["original_goal"][0]
    assert math.isclose(pin["mirrored_goal"][1]-root["start"][1],-dy,abs_tol=1e-12)
    original,actions = archives(pin)
    actors = core.load_models(logic,auth)[:2]
    rows = packets(logic,factory,root,pin,audit,guard,deadline)
    assert rows[0][0]==pin["identity"] and core.same(original,rows[0][1])
    a,b = (row[1] for row in rows)
    changed = np.flatnonzero(a.view(np.uint32)!=b.view(np.uint32)).tolist()
    assert changed and set(changed)<=set(GOAL_FIELDS)
    assert a[48]==b[48] and a[49]==-b[49] and a[50]==b[50]
    action_right,action_left = observe(logic,actors,rows,audit,guard)
    assert core.same(action_right,actions)
    guard()
    details = []
    for i,label in enumerate(("T501","T786")):
        r = action_right[i]
        l = action_left[i]
        details.append(dict(policy=label,right=r.tolist(),left=l.tolist(),
                            abs_left_minus_right_steer=abs(float(l[1]))-abs(float(r[1])),
                            steer_sign_follows_goal=bool(r[1]<0<l[1])))
    return dict(state="FIRST_GOAL_RESPONSE_MEASURED",resets=[row[0] for row in rows],
                target_angle_magnitude_deg=round(math.degrees(math.atan2(-dy,dx)),8),
                changed_indices=changed,commands=details,effective_endpoint_forward_calls=4,native_initializations=2,
                native=0,native_physics_steps=0,optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise",action="store_true")
    mode.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    auth=core.read(DOC/"AUTHORIZATION.json")
    SUPERVISOR.DOC,SUPERVISOR.RUN,SUPERVISOR.ENTRY = DOC,RUN,Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role="audit" if args.audit else "main"
        core.write(RUN/f"{role}_result.json",solve(auth,args.audit))
