"""Compare the two frozen Stage endpoints and audit every saved arm pose."""

import math
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import mujoco
import numpy as np

import memory_weighted_arm_height_audit as arm
import memory_weighted_endpoint_qualification as endpoint
import memory_weighted_vehicle_envelope as runner
from g_seed0_pressure import modules


core = runner.core
DOC = runner.DOC.with_name("north_inner_southbound_endpoints")
RUN = runner.RUN.with_name(DOC.name)
ROLE_WEIGHT = {"main": 0, "audit": 1}


def position_layout(model, topology):
    joints = [j["id"] for j in topology["joints"] if (j["name"] or "").startswith("fr3_joint")]
    assert len(joints) == 7
    geoms = np.array([g["id"] for g in topology["geometries"] if set(joints).intersection(g["ancestor_joints"])])
    assert len(geoms) == 18
    return model.jnt_qposadr[joints].tolist(), model.jnt_dofadr[joints].tolist(), geoms


def record_episode(session, worker, mix, root, weight, qvel_columns, folder):
    data = session.env.data
    model = session.env.model
    assert (model.nq + len(qvel_columns) + 1) * 8 * (root["cap"] + 1) < 8*2**20
    core.write(folder/"ATTEMPT.json",dict(weight=weight, cap=root["cap"], nq=model.nq,
                                        qvel_columns=qvel_columns, pid=os.getpid()))
    with (folder/"physics.f64").open("xb") as stream:
        original_charge = session.physics
        row = np.empty(1 + model.nq + len(qvel_columns),dtype="<f8")

        def sample():
            row[0] = data.time
            row[1:1+model.nq] = data.qpos
            row[1+model.nq:] = data.qvel[qvel_columns]
            stream.write(row.tobytes())

        def charge():
            original_charge()
            assert session.steps <= root["cap"]
            sample()
            if session.steps % 100 == 0:
                stream.flush()

        sample()
        session.physics = charge
        try:
            with patch.object(core,"intended_weight",endpoint.whole_episode_weight):
                records = core.episode(session,worker,mix,root,float(weight))
            endpoint.pack(RUN/f"{root['id']}_{weight}.npz",records)
        except BaseException as error:
            endpoint.capture_partial(folder/"partial",session,worker,error)
            raise
        finally:
            session.physics = original_charge
    core.write(folder/"COMPLETE.json",dict(steps=session.steps, telemetry_bytes=(folder/"physics.f64").stat().st_size))


def audit_physics(model, path, episode_path, qcols, vcols, geoms, guard, audit):
    stride = 1+model.nq+len(vcols)
    raw = np.fromfile(path,dtype="<f8").reshape(-1,stride)
    samples = raw[:,1:1+model.nq]
    speeds = raw[:,1+model.nq:]
    with np.load(episode_path,allow_pickle=False) as episode:
        physics = int(episode["native_counts"].sum())
        holds = np.cumsum(episode["native_counts"],dtype=np.int64)
        pose = episode["next_poses"].copy()
        initial,final = episode["initial_native_integration"],episode["final_native_integration"]
        limits = episode["max_xy"].copy()
    assert len(raw) == physics+1 and np.isfinite(raw).all()
    np.testing.assert_allclose(raw[:,0],np.arange(len(raw))*model.opt.timestep,atol=1e-8,rtol=0)
    np.testing.assert_allclose(samples[holds,:2],pose[:,:2],atol=1e-10,rtol=0)
    peaks = [abs(samples[a:b+1,:2]).max() for a,b in zip(np.r_[0,holds[:-1]],holds,strict=True)]
    np.testing.assert_array_equal(peaks,limits)
    scratch = mujoco.MjData(model)
    for index,state in ((0,initial),(-1,final)):
        mujoco.mj_setState(model,scratch,state,mujoco.mjtState.mjSTATE_INTEGRATION)
        np.testing.assert_array_equal(samples[index],scratch.qpos)
        np.testing.assert_array_equal(speeds[index],scratch.qvel[vcols])

    lower = np.full(len(geoms),np.inf)
    size = model.geom_size[geoms]
    kinds = model.geom_type[geoms]
    shape = mujoco.mjtGeom
    assert set(kinds) <= {shape.mjGEOM_SPHERE,shape.mjGEOM_BOX,shape.mjGEOM_CAPSULE}
    z = np.array([0.,0.,1.])
    for i,qpos in enumerate(samples):
        if i % 100 == 0:
            guard()
        scratch.qpos[:] = qpos
        mujoco.mj_kinematics(model,scratch)
        if audit:
            width = [arm.geom_width(mujoco,model,scratch,g,z,True) for g in geoms]
        else:
            axes = np.abs(scratch.geom_xmat[geoms,6:9])
            width = np.where(kinds==shape.mjGEOM_SPHERE,size[:,0],
                       np.where(kinds==shape.mjGEOM_CAPSULE,size[:,0]+size[:,1]*axes[:,2],
                                (axes*size).sum(axis=1)))
        lower = np.minimum(lower,scratch.geom_xpos[geoms,2]-width)
    angles = samples[:,qcols]
    tilt = 2.*np.arcsin(np.clip(np.linalg.norm(samples[:,4:6],axis=1),0.,1.))
    return dict(samples=len(raw), q_min_rad=angles.min(axis=0).round(9).tolist(),
                q_max_rad=angles.max(axis=0).round(9).tolist(),
                max_from_initial_deg=np.degrees(abs(angles-angles[0]).max(axis=0)).round(7).tolist(),
                max_abs_vel_rad_s=abs(speeds).max(axis=0).round(9).tolist(),
                base_z_range_m=[round(float(ext(samples[:,2])),8) for ext in (min,max)],
                max_base_tilt_deg=round(math.degrees(float(tilt.max())),7),
                min_z_by_geom_m={int(g):round(float(h),8) for g,h in zip(geoms,lower,strict=True)},
                telemetry_sha256=runner.front.sync.file_sha(path))


def solve(auth, role):
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    progress = core.read(RUN/"PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    deadline = progress["roles_deadline_epoch"]
    guard = runner.front.make_guard(deadline-7)
    root = dict(core.read(DOC/"ROOT.json"),fork_decision=0)
    folder = RUN/role
    folder.mkdir()
    accepted = core.read(core.ROOT/auth["zero_step"][role])
    assert accepted["qualified"] and accepted["root"] == root["id"]
    identity = accepted["reset"]
    topology = core.read(core.ROOT/auth["topology"][role])
    assert topology["identity"]["scene_sha256"] == identity["scene_sha256"]
    _,logic,_,factory = modules()
    torch = logic.L.torch
    assert torch.get_num_threads() == 1 and not torch.cuda.is_initialized()
    anchor,adapted,backbone = core.load_models(logic,auth)
    mix = core.Mixture(torch,anchor,adapted)
    job, = core.jobs(dict(roots=[root]))
    job["fullfield_start_pose"] = [*root["start"],root["start_yaw_rad"]]
    runtime,session_type,worker = core.setup_native(logic,factory,folder,deadline)
    weight = ROLE_WEIGHT[role]
    try:
        session = core.open_session(session_type,worker,job,guard,lambda: None)
        try:
            assert core.inspect_reset(session) == identity and session.cap == root["cap"]
            assert not session.env._collision() and session.env.data.time == 0.
            model = session.env.model
            qcols,vcols,geoms = position_layout(model,topology)
            stage_step = float(model.opt.timestep)
            assert stage_step == .002
            record_episode(session,worker,mix,root,weight,vcols,folder)
            while not all((RUN/r/"COMPLETE.json").is_file() for r in ROLE_WEIGHT):
                guard()
                time.sleep(.25)
            with patch.multiple(endpoint,RUN=RUN),patch.object(core,"intended_weight",endpoint.whole_episode_weight):
                results = endpoint.compare(logic,(anchor,adapted),mix,root,identity,role=="audit",guard)
            telemetry = []
            for tag,w in ROLE_WEIGHT.items():
                path = RUN/tag/"physics.f64"
                case = RUN/f"{root['id']}_{w}.npz"
                telemetry.append(audit_physics(model,path,case,qcols,vcols,geoms,guard,role=="audit"))
        finally:
            session.close()
    finally:
        assert logic.Native.close() == os.getpid()
    assert [anchor.phash(),adapted.phash()] == auth["policies"]
    assert sum(x["physics"] for x in results["endpoints"]) <= auth["max_physics"]
    return dict(state="STAGE_NORTH_INNER_SOUTHBOUND_ENDPOINTS_AUDITED", outcomes=results, telemetry=telemetry,
                dt=stage_step,backbone_sha256=backbone,policies=auth["policies"],native=2,
                native_physics_steps=sum(x["physics"] for x in results["endpoints"]),optimizer_steps=0,
                acceptance=0)


def supervise(auth):
    original_save = runner.supervisor.save

    def save_with_count(file,status):
        if status.get("state") == "INDEPENDENT_AUDIT_PASS":
            report = core.read(RUN/"main_result.json")
            status["native_physics_steps"] = report["native_physics_steps"]
        elif status.get("roles"):
            status["native_physics_steps"] = None
        original_save(file,status)

    with patch.object(runner.supervisor,"save",save_with_count):
        runner.supervise(auth)


if __name__ == "__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            supervise(auth)
        else:
            assert role in ROLE_WEIGHT
            core.write(RUN/f"{role}_result.json",solve(auth,role))
