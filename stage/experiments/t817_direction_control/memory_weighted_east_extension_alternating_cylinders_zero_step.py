"""Verify the east-extension two-cylinder Stage reset without stepping time."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_west_extension_reset_contract as field
import memory_weighted_training_geometry_inventory as inventory
from memory_weighted_drive_domain_stop_contract import domain_violations
from memory_weighted_north_inner_southbound_zero_step import initial_body
from memory_weighted_northeast_cluster_zero_step import ray_readback
from memory_weighted_remaining_endpoint_role_audit import eval_registry, match_role
from memory_weighted_south_extension_rect8_eastbound_zero_step import contact_controls

runner, core = field.runner, field.core
DOC = runner.DOC.with_name("east_extension_alternating_cylinders_zero_step")
RUN = runner.RUN.with_name(DOC.name)


def open_training_session(session_type, worker, job, root, guard, charge, audit):
    import mujoco
    from t665_native import Base
    import t881_off_axis_scene_identity_recovery as scene

    sys.path.insert(0,str(core.ROOT/"stage/experiments/t761_shared_native_transfer"))
    from t761_geometry import refit_world

    native, witness = worker["owner"].E.N.K, worker["wrapper"]
    lower, upper = map(tuple,job["stage_field_xy"])
    assert lower == (-7.,-7.) and upper == (9.,7.)
    reset = field.field_factory(Base.F.BASE_TASK,native,witness,mujoco)
    with patch.multiple(field,LOWER=lower,UPPER=upper), patch.object(native.R,"task_env",reset):
        session = core.open_session(session_type,worker,job,guard,charge)
    try:
        before = core.inspect_reset(session)
        moved, old = {}, {}
        env = session.env
        for post in root["posts"]:
            name = post["name"]
            ref = env.model.geom(name).id
            delta = np.asarray(post["xy"])-env.data.geom_xpos[ref,:2]
            guard()
            with patch.object(scene.original,"CIRCLE",name):
                original, translated = scene.translate(session,witness,native,delta,mujoco,np,refit_world)
            old[name], moved[name] = original.tolist(), translated.tolist()
        return session,before,old,moved,None
    except BaseException:
        session.close()
        raise


def second_post_control(env, geom, mujoco):
    probe = mujoco.MjData(env.model)
    probe.qpos[:] = env.data.qpos
    probe.qpos[:2] = env.data.geom_xpos[geom,:2]
    mujoco.mj_forward(env.model,probe)
    assert probe.time == env.data.time == 0.
    contacts = set()
    for raw in probe.contact[:probe.ncon]:
        pair = {int(raw.geom1),int(raw.geom2)}
        if geom in pair:
            contacts.update(i for i in pair-{geom} if env.model.geom_bodyid[i] in env.robot_body_ids)
    return sorted(contacts)


def solve(auth, role):
    progress = core.read(RUN/"PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    deadline = progress["roles_deadline_epoch"]
    guard = runner.front.make_guard(deadline-5,audit=True)
    audit = role=="audit"
    root = core.read(core.ROOT/auth["root_file"])
    static, atlas, height = (core.read(core.ROOT/auth[key][role]) for key in ("static","geometry","height_domain"))
    assert static["static_qualified"] and static["admit"]=="conditioned" and static["root"]==root["id"]
    assert root["split"]=="training_only" and atlas["identity"]==height["identity"]
    job, = core.jobs(dict(roots=[root]))
    job["fullfield_start_pose"] = [*root["start"],root["start_yaw_rad"]]
    job["stage_field_xy"] = [root["field_xy_m"]["lower"],root["field_xy_m"]["upper"]]
    from g_seed0_pressure import modules
    import mujoco

    _,logic,_,factory = modules()
    torch = logic.L.torch
    assert torch.get_num_threads()==1 and not torch.cuda.is_initialized()
    torch.nn.Module._call_impl = torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = core.forbid
    logic.L.make_actor = lambda: None
    mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = core.forbid
    folder = RUN/f"{role}_factory"
    folder.mkdir()
    runtime,session_type,worker = core.setup_native(logic,factory,folder,deadline)
    try:
        assert worker["actor"] is None
        session,before,old,moved,_ = open_training_session(session_type,worker,job,root,guard,core.forbid,audit)
        try:
            after = core.inspect_reset(session)
            env, native = session.env, worker["owner"].E.N.K
            integral = native.R.integration(env).copy()
            assert before["scene_sha256"]==atlas["identity"]["scene_sha256"]
            assert before["integration_sha256"]==after["integration_sha256"]==core.sha(integral.tobytes())
            assert core.same(integral,session.initial) and after["goal_xy"]==before["goal_xy"]==root["goal"]
            np.testing.assert_allclose(after["actual_execution_pose"],job["fullfield_start_pose"],rtol=0.,atol=1e-10)
            assert session.steps==env.step_count==env.data.time==0 and not session.rows
            assert session.cap==env.max_steps==root["cap"]
            expected = dict(atlas["obstacles"])
            for post in root["posts"]:
                name=post["name"]
                assert old[name]==expected[name]["position"]
                np.testing.assert_allclose(moved[name],[*post["xy"],old[name][2]],rtol=0.,atol=1e-12)
                expected[name]=dict(expected[name],position=moved[name])
            obstacles=inventory.geometry(env,mujoco,audit)
            assert obstacles==expected
            (first,second)=(post["name"] for post in root["posts"])
            controls=contact_controls(env,env.model.geom(first).id,mujoco)
            contacts={first:controls.pop("box_robot_contacts"),second:second_post_control(env,env.model.geom(second).id,mujoco)}
            assert int(env.model.jnt_qposadr[0])==0 and env.model.jnt_bodyid[0]==1
            cols=[int(env.model.jnt_qposadr[env.model.joint(f"fr3_joint{i}").id]) for i in range(1,8)]
            assert cols==list(range(13,20))
            qpos=env.data.qpos.copy()
            violations=domain_violations(qpos,cols,np.array(height["reference_joint_positions"]),height["domain"],audit)
            footprint=initial_body(env,mujoco,root,obstacles,audit)
            lower,upper=map(np.asarray,job["stage_field_xy"])
            boundary_gap=float(min((np.asarray(footprint["world_xy_lower_m"])-lower).min(),
                                   (upper-np.asarray(footprint["world_xy_upper_m"])).min()))
            obs=session.packet().copy()
            assert obs.shape==(120,) and obs.dtype==np.float32 and np.isfinite(obs).all()
            assert core.same(obs[:48],env._lidar48()) and not obs[117:119].any()
            x,y,yaw=after["actual_execution_pose"]
            dx,dy=np.asarray(root["goal"])-[x,y]
            bearing=math.atan2(dy,dx)-yaw
            expected_goal=[math.hypot(dx,dy)/10,math.sin(bearing),math.cos(bearing),
                           (math.cos(yaw)*dx+math.sin(yaw)*dy)/10,(-math.sin(yaw)*dx+math.cos(yaw)*dy)/10]
            np.testing.assert_allclose(obs[48:53],expected_goal,rtol=0.,atol=2e-6)
            rays=ray_readback(obs,after["actual_execution_pose"],obstacles,mujoco,audit)
            near=[r for r in rays if r["verified"] and r["predicted_surface"]==first
                  and 15<=r["bearing_deg"]<=115 and r["measured_m"]<=2.20]
            roles=match_role(root,after,eval_registry(auth),.65,audit)
            gates=dict(no_contact=not env._collision(),boundary=boundary_gap>0.,posture=not violations,
                       ground=controls["all_wheels_supported"],both_posts=all(contacts.values()),
                       distinct_scene=after["scene_sha256"] not in auth["known_scenes"],
                       distinct_integration=after["integration_sha256"] not in auth["known_integrals"],
                       role=not roles["exact"] and not roles["joint_near"],rays=all(r["verified"] for r in rays),
                       near_left=bool(near))
            guard()
            assert core.inspect_reset(session)==after and core.same(integral,native.R.integration(env))
            core.write(folder/"ZERO_STEP.json",dict(reset=after,integral=integral.tolist(),
                                                    observation=obs.tolist(),qpos=qpos.tolist()))
        finally:
            session.close()
    finally:
        assert logic.Native.close()==os.getpid()
    return dict(state="STAGE_EAST_EXTENSION_ALTERNATING_CYLINDERS_ZERO_AUDITED",root=root["id"],
                qualified=all(gates.values()),gates=gates,before=before,reset=after,field=job["stage_field_xy"],
                moved=moved,ground=controls,contacts=contacts,domain_violations=violations,base_z_m=float(qpos[2]),
                boundary_gap_m=round(boundary_gap,8),rays=rays,near_left=min(near,key=lambda r:r["measured_m"],default=None),
                evaluation_metadata=roles,runtime=runtime,native_initializations=1,native=0,native_physics_steps=0,
                model_calls=0,sampling_calls=0,optimizer_steps=0,acceptance=0)


if __name__=="__main__":
    auth=core.read(DOC/"AUTHORIZATION.json")
    role,=sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role=="supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN/f"{role}_result.json",solve(auth,role))
