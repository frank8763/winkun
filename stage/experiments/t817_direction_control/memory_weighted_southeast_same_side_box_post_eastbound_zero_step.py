"""Qualify the fixed same-side box and post reset without advancing Stage time."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_extension_alternating_cylinders_zero_step as original
from memory_weighted_southeast_extension_longitudinal_box_zero_step import refit_translated_box

runner, core, field = original.runner, original.core, original.field
DOC = runner.DOC.with_name("southeast_same_side_box_post_eastbound_zero_step")
RUN = runner.RUN.with_name(DOC.name)
LOWER, UPPER = (-7.,-10.), (9.,7.)


def open_training_session(session_type, worker, job, root, guard, charge, audit):
    import mujoco
    from t665_native import Base
    import t881_off_axis_scene_identity_recovery as scene

    sys.path.insert(0,str(core.ROOT/"stage/experiments/t761_shared_native_transfer"))
    from t761_geometry import refit_world

    native,witness = worker["owner"].E.N.K,worker["wrapper"]
    assert job["stage_field_xy"]==[list(LOWER),list(UPPER)]
    factory = field.field_factory(Base.F.BASE_TASK,native,witness,mujoco)
    with patch.multiple(field, LOWER=LOWER, UPPER=UPPER), patch.object(native.R,"task_env",factory):
        session = core.open_session(session_type,worker,job,guard,charge)
    try:
        before = core.inspect_reset(session)
        env = session.env
        model = env.model
        old,moved = {},{}
        for name,change in root["obstacles"].items():
            guard()
            geom = model.geom(name).id
            delta = np.asarray(change["xy"])-env.data.geom_xpos[geom,:2]

            def refit(model, changed):
                assert changed==[geom]
                if change["kind"]=="box":
                    refit_translated_box(model,geom,mujoco,audit)
                else:
                    assert change["kind"]=="cylinder"
                    refit_world(model,changed)

            with patch.object(scene.original,"CIRCLE",name):
                prior,updated = scene.translate(session,witness,native,delta,mujoco,np,refit)
            old[name],moved[name] = prior.tolist(),updated.tolist()
        return session,before,old,moved
    except BaseException:
        session.close()
        raise


def matching_leaves(env, names):
    model = env.model
    start,count = (int(model.body_bvhadr[0]),int(model.body_bvhnum[0]))
    leaves = {}
    for name in names:
        geom = model.geom(name).id
        idx, = [i for i in range(start,start+count) if model.bvh_nodeid[i]==geom
                and (model.bvh_child[i]==-1).all()]
        assert np.array_equal(model.bvh_aabb[idx,:3],env.data.geom_xpos[geom])
        leaves[name] = dict(id=idx,box=model.bvh_aabb[idx].tolist())
    return leaves


def boundary_controls(audit):
    left,bottom = LOWER
    right,top = UPPER
    points = [(left,bottom),(right,top),(math.nextafter(left,-math.inf),0.),
              (0.,math.nextafter(bottom,-math.inf)),(math.nextafter(right,math.inf),0.),
              (0.,math.nextafter(top,math.inf))]
    with patch.multiple(field,LOWER=LOWER,UPPER=UPPER):
        result = field.boundary_summary(points,audit)
    assert result["first_by_side"]==dict(west=2,south=3,east=4,north=5)
    return result


def inspect(session, worker, before, old, moved, root, source, atlas, height, auth, audit, folder, guard):
    import mujoco

    env,native = session.env,worker["owner"].E.N.K
    after = core.inspect_reset(session)
    integral = native.R.integration(env).copy()
    assert before["scene_sha256"]==atlas["identity"]["scene_sha256"]
    assert before["integration_sha256"]==after["integration_sha256"]==core.sha(integral.tobytes())
    assert core.same(integral,session.initial) and after["goal_xy"]==before["goal_xy"]==root["goal"]
    np.testing.assert_allclose(after["actual_execution_pose"],[*root["start"],root["start_yaw_rad"]],rtol=0.,atol=1e-10)
    assert session.steps==env.step_count==env.data.time==0 and not session.rows
    assert session.cap==env.max_steps==root["cap"] and env.model.opt.timestep==.002
    expected = dict(atlas["obstacles"])
    for name,change in root["obstacles"].items():
        assert old[name]==expected[name]["position"]
        np.testing.assert_allclose(moved[name],[*change["xy"],old[name][2]],rtol=0.,atol=1e-12)
        expected[name] = dict(expected[name],position=moved[name])
    obstacles = original.inventory.geometry(env,mujoco,audit)
    assert obstacles==expected
    leaves = matching_leaves(env,root["obstacles"])
    box,post = root["obstacles"]
    ground = original.contact_controls(env,env.model.geom(box).id,mujoco)
    contacts = {box:ground.pop("box_robot_contacts"),
                post:original.second_post_control(env,env.model.geom(post).id,mujoco)}

    qpos = env.data.qpos.copy()
    columns = [int(env.model.jnt_qposadr[env.model.joint(f"fr3_joint{i}").id]) for i in range(1,8)]
    assert columns==list(range(13,20)) and int(env.model.jnt_qposadr[0])==0
    violations = original.domain_violations(qpos,columns,np.asarray(height["reference_joint_positions"]),
                                            height["domain"],audit)
    body = original.initial_body(env,mujoco,root,obstacles,audit)
    boundary = float(min((np.asarray(body["world_xy_lower_m"])-LOWER).min(),
                         (UPPER-np.asarray(body["world_xy_upper_m"])).min()))
    packet = session.packet().copy()
    assert packet.shape==(120,) and packet.dtype==np.float32 and np.isfinite(packet).all()
    assert core.same(packet[:48],env._lidar48()) and not packet[117:119].any()
    x,y,yaw = after["actual_execution_pose"]
    dx,dy = np.asarray(root["goal"])-[x,y]
    bearing = math.atan2(dy,dx)-yaw
    expected_goal = [math.hypot(dx,dy)/10,math.sin(bearing),math.cos(bearing),
                     (math.cos(yaw)*dx+math.sin(yaw)*dy)/10,(-math.sin(yaw)*dx+math.cos(yaw)*dy)/10]
    np.testing.assert_allclose(packet[48:53],expected_goal,rtol=0.,atol=2e-6)
    rays = original.ray_readback(packet,after["actual_execution_pose"],obstacles,mujoco,audit)
    beam,distance = source["echoes"][0][box]
    target_return = rays[beam]
    role_match = original.match_role(root,after,original.eval_registry(auth),.65,audit)
    gates = dict(ground=ground["all_wheels_supported"],contacts=all(contacts.values()),
                 empty_initial_contact=not env._collision(),boundary=boundary>=.30,posture=not violations,
                 distinct_scene=after["scene_sha256"] not in auth["known_scenes"],
                 distinct_integration=after["integration_sha256"] not in auth["known_integrals"],
                 role=not role_match["exact"] and not role_match["joint_near"],
                 rays=all(row["verified"] for row in rays),
                 early_box=target_return["predicted_surface"]==box and abs(target_return["measured_m"]-distance)<=2e-6,
                 post_outside_near_sector=not any(row["predicted_surface"]==post and 15.<=row["bearing_deg"]<=80.
                                                  and row["measured_m"]<=2.20 for row in rays))
    guard()
    assert core.inspect_reset(session)==after and core.same(integral,native.R.integration(env))
    core.write(folder/"ZERO_STEP.json",dict(reset=after,integral=integral.tolist(),observation=packet.tolist(),qpos=qpos.tolist()))
    return dict(gates=gates,qualified=all(gates.values()),before=before,reset=after,moved=moved,
                collision_tree_leaves=leaves,contacts=contacts,ground=ground,domain_violations=violations,
                boundary_m=round(boundary,8),boundary_scoring=boundary_controls(audit),
                body=body,rays=rays,early_box_return=target_return,evaluation_metadata=role_match)


def solve(auth, role):
    status = core.read(RUN/"PROGRESS.json")
    assert os.getppid()==status["supervisor_pid"] and os.sched_getaffinity(0)=={auth["role_cpus"][role]}
    deadline = status["roles_deadline_epoch"]
    guard = runner.front.make_guard(deadline-5,audit=True)
    audit = role=="audit"
    root = core.read(core.ROOT/auth["root_file"])
    static,atlas,height = (core.read(core.ROOT/auth[key][role]) for key in ("static","geometry","height_domain"))
    assert root["split"]=="training_only" and static["static_qualified"] and static["root"]==root["id"]
    assert atlas["identity"]==height["identity"]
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
    os.chdir(folder)
    runtime,session_type,worker = core.setup_native(logic,factory,folder,deadline)
    try:
        assert worker["actor"] is None
        session,before,old,moved = open_training_session(session_type,worker,job,root,guard,core.forbid,audit)
        try:
            result = inspect(session,worker,before,old,moved,root,static,atlas,height,auth,audit,folder,guard)
        finally:
            session.close()
    finally:
        assert logic.Native.close()==os.getpid()
    return dict(state="STAGE_SOUTHEAST_SAME_SIDE_BOX_POST_EASTBOUND_ZERO_AUDITED",root=root["id"],
                runtime=runtime,field=job["stage_field_xy"],**result,native_initializations=1,native=0,
                native_physics_steps=0,model_calls=0,sampling_calls=0,optimizer_steps=0,acceptance=0)


if __name__=="__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role=="supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN/f"{role}_result.json",solve(auth,role))
