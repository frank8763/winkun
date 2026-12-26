"""Zero-step axle and constant-steering geometry readout for legal Stage training rows."""

import argparse
import math
import os
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core


DOC = core.DOC/"terminal_geometry"
RUN = core.BASE_RUN/"terminal_geometry"
REVERSE = core.BASE_RUN/"reverse_qualification"
SUCCESS = core.BASE_RUN/"short_goal_control"
SUPERVISOR = core.supervisor
BANDS = (1.3, .65)


def actuator_geometry(logic, factory, audit, guard, deadline):
    import inspect
    import mujoco

    roots = core.read(core.DOC/"reverse_qualification/ROOTS.json")["roots"]
    job, = core.jobs(dict(roots=[next(row for row in roots if row["id"] == "train_reverse_north")]))
    identity = next(row for row in core.read(REVERSE/"RESET_CHECKS.json")["resets"] if row["root"] == job["id"])
    folder = RUN/("audit_factory" if audit else "main_factory")
    folder.mkdir()
    _, session_type, worker = core.setup_native(logic, factory, folder, deadline)
    try:
        session = core.open_session(session_type, worker, job, guard, core.forbid)
        try:
            assert core.inspect_reset(session) == {k:v for k,v in identity.items() if k != "root"}
            env = session.env
            before = session.initial.copy()
            pose = np.asarray(env._pose()[:3])
            forward = np.array([math.cos(pose[2]),math.sin(pose[2])])

            def longitudinal(name):
                index = mujoco.mj_name2id(env.model,mujoco.mjtObj.mjOBJ_ACTUATOR,name)
                assert index >= 0
                joint = int(env.model.actuator_trnid[index,0])
                return float((env.data.xanchor[joint,:2]-pose[:2])@forward)

            front = [longitudinal(f"{side}_front_steer_act") for side in ("left","right")]
            rear = [longitudinal(f"{side}_rear_wheel_act") for side in ("left","right")]
            axle = float(np.mean(front)-np.mean(rear))
            offset = -float(np.mean(rear))
            assert abs(axle-.6) < .005 and abs(offset-.3) < .005
            commands = {}
            for label, act in (("straight",[1.,0.]),("full_right",[1.,-1.]),("full_left",[1.,1.])):
                commands[label] = [float(x) for x in env._policy_to_commands(np.array(act,np.float32))]
            steer = abs(commands["full_right"][0])
            assert abs(commands["full_left"][0]) == steer and abs(math.degrees(steer)-25.) < .05
            after = worker["owner"].E.N.K.R.integration(env)
            assert core.same(before, after) and session.steps == env.step_count == 0
            method = inspect.getsource(env._policy_to_commands)
            return dict(scene_sha256=session.scene, axle_m=round(axle,10), rear_to_target_reference_m=round(offset,10),
                        center_steer_limit_rad=steer, commanded_rear_turn_radius_m=round(axle/math.tan(steer),10),
                        command_source_sha256=core.sha(method.encode()), command_probes=commands,
                        factory_integral_unchanged=True)
        finally:
            session.close()
    finally:
        assert logic.Native.close() == os.getpid()


def screen(path, role, shape, audit):
    with np.load(path,allow_pickle=False) as record:
        poses, states = record["poses"], record["states"]
        goals = record["goal"] if "goal" in record.files else record["task_goal_xy"]
        clock = np.r_[0, np.cumsum(record["native_counts"])[:-1]]*.002
    vec = goals-poses[:,:2]
    distance = np.linalg.norm(vec,axis=1)
    assert np.max(np.abs(10.*states[:,48]-np.minimum(20.,distance))) < 2.5e-5
    results = []
    radius, offset = shape["commanded_rear_turn_radius_m"], shape["rear_to_target_reference_m"]
    base_radius = math.hypot(radius,offset)
    angles = np.linspace(-.75*math.pi,.75*math.pi,48)
    for band in BANDS:
        index = int(np.flatnonzero(distance <= band)[0])
        yaw = float(poses[index,2])
        x = float(vec[index,0]*math.cos(yaw)+vec[index,1]*math.sin(yaw))
        y = float(-vec[index,0]*math.sin(yaw)+vec[index,1]*math.cos(yaw))
        heading = math.atan2(y,x)
        miss = base_radius-math.hypot(x+offset,abs(y)-radius)
        if audit:
            center = poses[index,:2] + np.array([-offset*math.cos(yaw)-math.copysign(radius,y)*math.sin(yaw),
                                                 -offset*math.sin(yaw)+math.copysign(radius,y)*math.cos(yaw)])
            assert abs(miss-(base_radius-float(np.linalg.norm(goals-center)))) < 1e-9
        assert abs(math.sin(heading)-float(states[index,49])) < 2e-5
        assert abs(math.cos(heading)-float(states[index,50])) < 2e-5
        rays = abs(angles-heading) <= math.radians(15.)
        assert rays.any()
        target_radius = (x*x+y*y+2.*offset*x)/(2.*abs(y)) if abs(y) > 1e-9 else None
        results.append(dict(band_m=band,index=index,time_s=round(float(clock[index]),8),
             distance_m=round(float(distance[index]),8),target_angle_deg=round(math.degrees(heading),8),
             exact_center_hit_arc_radius_m=None if target_radius is None else round(target_radius,8),
             innermost_turn_circle_signed_clearance_m=round(miss,8),
             target_disk_excluded_on_targetward_constant_curvature=bool(x>=0 and abs(y)<radius and miss>.2),
             goal_sector_min_lidar_m=round(float(states[index,:48][rays].min())*6.,8)))
    return dict(role=role,file_sha256=core.sha(path.read_bytes()),bands=results)


def solve(auth,audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    start = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time()+auth["audit_limit_s" if audit else "main_limit_s"])

    def guard(physical=False):
        if physical:
            core.forbid()
        if time.time() >= deadline-5:
            raise TimeoutError("Terminal geometry zero-step cutoff")
        SUPERVISOR.check_resources()

    from g_seed0_pressure import modules

    _, logic, _, factory = modules()
    logic.L.torch.autograd.grad = logic.L.torch.Tensor.backward = logic.L.torch.optim.Adam.step = core.forbid
    for phase in ("reverse_qualification","short_goal_control"):
        assert core.read(core.DOC/phase/"EXECUTION.json")["state"] == "INDEPENDENT_AUDIT_PASS"
        assert core.read(core.DOC/phase/"BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    shape = actuator_geometry(logic,factory,audit,guard,deadline)
    rows = []
    for item in auth["trajectories"]:
        guard()
        result = screen(core.ROOT/item["path"],item["role"],shape,audit)
        assert result["file_sha256"] == item["sha256"]
        rows.append(result)
    return dict(state="ZERO_PHYSICS_TERMINAL_ARC_SCREEN",shape=shape,rows=rows,
                native=0,native_physics_steps=0,optimizer_steps=0,
                elapsed_seconds=time.monotonic()-start,isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    flags=parser.add_mutually_exclusive_group()
    flags.add_argument("--supervise",action="store_true")
    flags.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    auth=core.read(DOC/"AUTHORIZATION.json")
    if args.supervise:
        SUPERVISOR.DOC,SUPERVISOR.RUN,SUPERVISOR.ENTRY=DOC,RUN,Path(__file__).resolve()
        SUPERVISOR.SCOUT_WAIT_DEADLINE=auth["scout_wait_stop_epoch"]
        SUPERVISOR.main()
    else:
        role="audit" if args.audit else "main"
        core.write(RUN/f"{role}_result.json",solve(auth,args.audit))
