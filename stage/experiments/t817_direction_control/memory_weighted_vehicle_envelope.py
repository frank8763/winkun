"""Audit the Stage vehicle's horizontal occupancy, without advancing physics."""

from contextlib import ExitStack
import fcntl
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np

import memory_weighted_front_steering_geometry_contract as front
from memory_weighted_south_inner_passage_footprint import halfwidths

core = front.CORE
supervisor = core.supervisor
DOC = core.DOC / "vehicle_envelope"
RUN = core.BASE_RUN / DOC.name
ENTRY = Path(__file__).resolve()


def startticks(pid):
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]


def measure(env, mujoco, prior, audit, guard):
    model, data = env.model, env.data
    root = env.base_body_id
    bodies = sorted(env.robot_body_ids)
    object_types = mujoco.mjtObj
    kind = mujoco.mjtGeom
    root_frame = data.xmat[root].reshape(3, 3)
    poses = data.geom_xmat.reshape(-1, 3, 3)
    offsets = data.geom_xpos - data.xpos[root]
    if audit:
        frames = np.stack([np.stack([axis @ pose for axis in root_frame.T]) for pose in poses])
        centers = np.stack([root_frame.T @ offset for offset in offsets])
        indices = [i for i, body in enumerate(model.geom_bodyid) if body in bodies]
    else:
        frames = root_frame.T @ poses
        centers = offsets @ root_frame
        indices = [i for body in bodies for i in range(int(model.body_geomadr[body]),
                   int(model.body_geomadr[body] + model.body_geomnum[body]))]
    wheels = [front.steering_geometry(env, mujoco, name, actuator, audit, guard) for name, actuator in (
        ("left_front_steer_act", env.id_lf_steer), ("right_front_steer_act", env.id_rf_steer))]
    assert wheels == prior["wheels"] and prior["front_bound_complete"]
    front_by_geom = {g["id"]: wheel for wheel in wheels for g in wheel["geometries"]}
    rear_actuators = [env.id_lr_wheel, env.id_rr_wheel]
    assert all(model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT for i in rear_actuators)
    rear_joints = {int(model.actuator_trnid[i, 0]) for i in rear_actuators}
    assert len(rear_joints) == 2
    covered_rear = set()
    pose_view = SimpleNamespace(geom_xmat=frames.reshape(-1, 9))
    rows = []
    for geom in sorted(indices):
        guard()
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        body = int(model.geom_bodyid[geom])
        chain = front.body_chain(model, body)
        joints = [j for b in chain[:chain.index(root)] for j in front.body_joints(model, b)]
        center = centers[geom, :2]
        halfwidth = halfwidths(model, pose_view, geom, kind, audit)
        static_lo, static_hi = center - halfwidth, center + halfwidth
        adjustment = 0.
        if geom in front_by_geom:
            wheel = front_by_geom[geom]
            center = np.asarray(wheel["anchor_body_m"][:2])
            halfwidth = np.full(2, wheel["all_angle_bound_m"])
            bound = "front_all_angle"
        elif joints:
            joint, = joints
            assert joint in rear_joints and joint not in covered_rear
            covered_rear.add(joint)
            assert model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_HINGE
            assert model.geom_type[geom] == kind.mjGEOM_CYLINDER
            axle = data.xaxis[joint]
            cylinder_axis = poses[geom, :, 2]
            delta = data.geom_xpos[geom] - data.xanchor[joint]
            offset = math.hypot(*(np.cross(delta, axle) if audit else delta - (delta @ axle)*axle))
            axis_error = min(math.hypot(*(axle - cylinder_axis)), math.hypot(*(axle + cylinder_axis)))
            assert max(offset, axis_error) < 1e-7, "Rear cylinder must be coaxial with its wheel hinge"
            adjustment = 2*offset + 4*float(model.geom_rbound[geom])*axis_error
            halfwidth = halfwidth + adjustment
            bound = "rear_cylinder_spin"
        else:
            bound = "body_rigid"
        rows.append(dict(id=geom, name=mujoco.mj_id2name(model, object_types.mjOBJ_GEOM, geom),
                         body=mujoco.mj_id2name(model, object_types.mjOBJ_BODY, body),
                         geom_type=int(model.geom_type[geom]), joint_names=[
                             mujoco.mj_id2name(model, object_types.mjOBJ_JOINT, j) for j in joints],
                         bound=bound, spin_expansion_m=front.upper(adjustment) if adjustment else 0.,
                         static_lower_m=[-front.upper(-x) for x in static_lo],
                         static_upper_m=[front.upper(x) for x in static_hi],
                         all_angle_lower_m=[-front.upper(-x) for x in center-halfwidth],
                         all_angle_upper_m=[front.upper(x) for x in center+halfwidth]))
    assert len(rows) == 26 and len({row["id"] for row in rows}) == len(rows)
    assert sum(row["bound"] == "front_all_angle" for row in rows) == len(front_by_geom) == 2
    assert covered_rear == rear_joints
    lo = np.min([row["all_angle_lower_m"] for row in rows], axis=0)
    hi = np.max([row["all_angle_upper_m"] for row in rows], axis=0)
    assert np.all(lo <= np.min([row["static_lower_m"] for row in rows], axis=0))
    assert np.all(hi >= np.max([row["static_upper_m"] for row in rows], axis=0))
    return dict(geometries=rows, planar_lower_m=lo.tolist(), planar_upper_m=hi.tolist())


def solve(auth, role):
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    assert os.getppid() == core.read(RUN / "PROGRESS.json")["supervisor_pid"]
    deadline = min(auth["stop_epoch"], time.time() + auth["role_limit_s"])
    guard = front.make_guard(deadline - 5, audit=True)
    audit = role == "audit"
    pinned = {key: core.ROOT / value for key, value in auth["files"].items()}
    index = front.verified_index(pinned["front_index"], pinned["front_receipt"])
    archived = pinned[f"front_{role}"]
    assert front.sync.file_sha(archived) == index[str(archived.relative_to(core.ROOT))]
    prior = core.read(archived)
    atlas = core.read(pinned[f"atlas_{role}"])
    source = core.read(pinned["atlas_auth"])
    assert source["root"]["id"] == front.inventory.ROOT_ID and source["source_identity"] == prior["identity"]

    from g_seed0_pressure import modules
    import mujoco

    _, logic, _, factory = modules()
    torch = logic.L.torch
    assert torch.get_num_threads() == 1 and not torch.cuda.is_initialized()
    torch.nn.Module._call_impl = torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = core.forbid
    logic.L.make_actor = lambda: None
    mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = core.forbid
    assert mujoco.get_mjcb_control() is None
    job, = core.jobs(dict(roots=[source["root"]]))
    work = RUN / f"{role}_factory"
    work.mkdir()
    guard()
    _, session_type, worker = core.setup_native(logic, factory, work, deadline)
    try:
        assert worker["actor"] is None
        session = core.open_session(session_type, worker, job, guard, core.forbid)
        try:
            env = session.env
            identity = core.inspect_reset(session)
            integral = worker["owner"].E.N.K.R.integration
            initial = integral(env).copy()
            assert identity == prior["identity"] == atlas["identity"] and not env._collision()
            assert core.sha(initial.tobytes()) == identity["integration_sha256"]
            assert session.steps == env.step_count == env.data.time == 0 and not session.rows
            assert front.inventory.geometry(env, mujoco, audit) == atlas["obstacles"]
            result = measure(env, mujoco, prior, audit, guard)
            assert core.same(initial, integral(env)) and core.inspect_reset(session) == identity
        finally:
            session.close()
    finally:
        assert logic.Native.close() == os.getpid()
    guard()
    return dict(state="STAGE_VEHICLE_ENVELOPE_AUDITED", identity=identity, **result,
                native_initializations=1, native=0, native_physics_steps=0, model_calls=0,
                optimizer_steps=0, sampling=0, acceptance=0)


def supervise(auth):
    supervisor.RUN = RUN
    cpus = auth["role_cpus"]
    siblings = [set(Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
                    .read_text().strip().split(",")) for cpu in cpus.values()]
    assert set(cpus.values()) <= set(range(8, 16)) and not siblings[0].intersection(siblings[1])
    assert os.sched_getaffinity(0) == {cpus["main"]}
    with (RUN.parent / "dinner_model.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        RUN.mkdir()
        status = dict(state="ADMISSION", supervisor_pid=os.getpid(), supervisor_startticks=startticks(os.getpid()),
                      role_cpus=cpus, roles={}, native_physics_steps=0, optimizer_steps=0)
        children = {}
        signal.signal(signal.SIGTERM, supervisor.on_stop)
        try:
            for path, sha in auth["inputs_sha256"].items():
                assert front.sync.file_sha(core.ROOT / path) == sha, path
            used = int(subprocess.check_output(["du", "-sb", str(supervisor.RUNS)]).split()[0])
            assert used + auth["run_bytes_max"] + 128*2**20 < int(9.95*2**30)
            assert shutil.disk_usage(core.ROOT).free > 40*2**30
            resource.setrlimit(resource.RLIMIT_FSIZE, (auth["max_file_bytes"], auth["max_file_bytes"]))
            status.update(runs_bytes_before=used, threads_per_role=1)
            supervisor.save("PROGRESS.json", status)
            status["isolation_sampled_seconds"] = supervisor.wait_for_clear_cores(auth["scout_wait_stop_epoch"])
            deadline = min(auth["stop_epoch"], time.time()+auth["role_limit_s"])
            status.update(state="ROLES_RUNNING", isolation_finished_epoch=time.time(), roles_deadline_epoch=deadline)
            supervisor.save("PROGRESS.json", status)
            with ExitStack() as logs:
                for role, cpu in cpus.items():
                    supervisor.check_resources()
                    out = logs.enter_context((RUN / f"{role}.stdout").open("xb"))
                    err = logs.enter_context((RUN / f"{role}.stderr").open("xb"))
                    child = subprocess.Popen(["taskset", "-c", str(cpu), sys.executable, str(ENTRY), role],
                                             cwd=core.ROOT, stdout=out, stderr=err)
                    children[role] = child
                    status["roles"][role] = dict(pid=child.pid, startticks=startticks(child.pid),
                                                 cpu=cpu, start_epoch=time.time())
                    supervisor.save("PROGRESS.json", status)
                while any(child.poll() is None for child in children.values()):
                    supervisor.check_resources()
                    if time.time() >= deadline:
                        raise TimeoutError("Stage parallel roles reached the fixed deadline")
                    time.sleep(.2)
            supervisor.check_resources()
            assert all(child.returncode == 0 for child in children.values())
            main, audit = (core.read(RUN / f"{role}_result.json") for role in ("main", "audit"))
            assert main == audit, "INDEPENDENT_AUDIT_MISMATCH"
            assert sum(p.stat().st_size for p in RUN.rglob("*") if p.is_file()) <= auth["run_bytes_max"]
            status.update(state="INDEPENDENT_AUDIT_PASS", scientific_state=main["state"])
        except BaseException as exc:
            status.update(state="INCOMPLETE", error=repr(exc))
            raise
        finally:
            for role, child in children.items():
                if child.poll() is None:
                    child.kill()
                status["roles"].setdefault(role, {}).update(returncode=child.wait(), exited=True)
            status["exit_epoch"] = time.time()
            supervisor.save("PROGRESS.json", status)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    if role == "supervise":
        supervise(auth)
    else:
        assert role in auth["role_cpus"]
        core.write(RUN / f"{role}_result.json", solve(auth, role))
