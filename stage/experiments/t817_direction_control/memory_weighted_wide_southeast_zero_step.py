"""Validate the fixed southeast approach on the actual Stage vehicle at zero time."""

import argparse
import inspect
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard
from memory_weighted_north_suffix_path_alignment_resource_recovery import supervise_role
from memory_weighted_remaining_endpoint_role_audit import eval_registry, match_role
from memory_weighted_south_inner_passage_footprint import footprint
from memory_weighted_southwest_cylinder_identity import cylinder_returns
from memory_weighted_training_geometry_inventory import geometry


DOC = core.DOC/"wide_southeast_zero_step"
RUN = core.BASE_RUN/DOC.name
SUPERVISOR = core.supervisor
BEARING = (-45., 45.)


def packet_and_identity(session, env, root):
    identity = core.inspect_reset(session)
    assert identity["goal_xy"] == root["goal"]
    assert identity["native_steps"] == env.step_count == env.data.time == 0 and not session.rows
    assert session.cap == env.max_steps == root["cap"] and not env._collision()
    x, y, yaw = identity["actual_execution_pose"]
    assert math.dist((x, y), root["start"]) <= 1e-10
    assert abs(math.remainder(yaw-root["start_yaw_rad"], math.tau)) <= 1e-10
    packet = session.packet().copy()
    assert packet.dtype == np.float32 and packet.shape == (120,) and np.isfinite(packet).all()
    assert not packet[117:119].any() and core.same(packet[:48], env._lidar48())
    assert np.all((0 <= packet[:48]) & (packet[:48] <= 1.))
    np.testing.assert_allclose(packet[48:51], [math.dist(root["start"],root["goal"])/10,0.,1.], atol=2e-6, rtol=0.)
    return packet, identity


def measure(auth, root, audit, guard, deadline):
    from g_seed0_pressure import modules
    import mujoco

    _, logic, _, factory = modules()
    torch = logic.L.torch
    torch.nn.Module._call_impl = torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = core.forbid
    logic.L.make_actor = lambda: None
    mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = core.forbid
    assert mujoco.get_mjcb_control() is None
    job, = core.jobs(dict(roots=[root]))
    job["fullfield_start_pose"] = [*root["start"], root["start_yaw_rad"]]
    folder = RUN/("audit_factory" if audit else "main_factory")
    folder.mkdir()
    guard()
    runtime, session_type, worker = core.setup_native(logic, factory, folder, deadline)
    try:
        assert worker["actor"] is None
        guard()
        core.write(folder/"RESET_INTENT.json",dict(root=root["id"],cap=root["cap"],native_physics_max=0))
        session = core.open_session(session_type, worker, job, guard, core.forbid)
        try:
            env, module = session.env, worker["module"]
            native = worker["owner"].E.N.K
            old_packet, old_identity = packet_and_identity(session, env, root)
            assert old_identity["scene_sha256"] == auth["narrow_scene_sha256"]
            integration = native.R.integration(env).copy()
            assert core.sha(integration.tobytes()) == old_identity["integration_sha256"]
            narrow = geometry(env, mujoco, audit)
            baseline = core.read(core.ROOT/auth["geometry"]["audit" if audit else "main"])
            assert narrow == baseline["obstacles"] and len(narrow)==21
            cylinder = root["cylinder"]
            core.write(folder/"NARROW_ZERO_STEP.json",
                       dict(identity=old_identity, observation=old_packet.tolist(),integral=integration.tolist()))
            guard()
            module.ACTIVE["circle_shift_x_m"] = auth["explicit_shift_m"]
            session.obs = module.widen(env, worker["wrapper"])
            session.scene = native.C.model_hash(env)
            new_packet, new_identity = packet_and_identity(session, env, root)
            assert new_identity["scene_sha256"] == auth["wide_scene_sha256"]
            assert new_identity["integration_sha256"] == old_identity["integration_sha256"]
            assert core.same(native.R.integration(env),integration)
            wide = geometry(env, mujoco, audit)
            np.testing.assert_allclose(np.asarray(wide[cylinder]["position"])-narrow[cylinder]["position"],
                                       [auth["explicit_shift_m"],0.,0.],atol=1e-12,rtol=0.)
            assert wide == dict(narrow, **{cylinder:dict(narrow[cylinder],position=wide[cylinder]["position"])})
            core.write(folder/"WIDE_ZERO_STEP.json",
                       dict(identity=new_identity,observation=new_packet.tolist(),integral=integration.tolist()))
            older = cylinder_returns(old_packet, old_identity["actual_execution_pose"], narrow[cylinder], BEARING, audit)
            newer = cylinder_returns(new_packet, new_identity["actual_execution_pose"], wide[cylinder], BEARING, audit)
            nominal_end = [root["critical_x"][0], root["start"][1]]
            swept = footprint(env, mujoco, dict(root,goal=nominal_end), wide, audit)
            assert core.same(native.R.integration(env),integration) and core.inspect_reset(session)==new_identity
            mapping = core.sha(inspect.getsource(env._policy_to_commands).encode())
        finally:
            session.close()
    finally:
        assert logic.Native.close() == os.getpid()
    return dict(narrow_identity=old_identity,wide_identity=new_identity,footprint=swept,runtime=runtime,
                command_source_sha256=mapping, actual_cylinder_first_returns={"narrow":older,"wide":newer},
                changed_observation_fields=np.flatnonzero(old_packet.view(np.uint32)!=new_packet.view(np.uint32)).tolist(),
                fixed_reference_goal_entry=nominal_end,
                entry_from_reset_m=round(math.dist(root["start"],nominal_end),8))


def solve(auth, role, isolated):
    started = time.monotonic()
    audit = role=="audit"
    deadline = min(auth["stop_epoch"],time.time()+auth[f"{role}_limit_s"])
    guard = make_guard(deadline-5,audit=True)
    root = core.read(core.ROOT/auth["root"])
    screening = core.read(core.ROOT/auth["screening"][role])
    assert screening["root"]==root["id"] and screening["static_qualified"]
    assert auth["explicit_shift_m"]==.6 and screening["scene_sha256"]==auth["wide_scene_sha256"]
    result = measure(auth,root,audit,guard,deadline)
    wide_hash = result["wide_identity"]["integration_sha256"]
    roles = core.read(core.ROOT/auth["role_source"][role])
    old_hashes = {row["integration_sha256"] for row in roles["checked"]}
    matches = match_role(root,result["wide_identity"],eval_registry(auth),.65,audit)
    visible=result["actual_cylinder_first_returns"]
    narrow_min=min((row["distance_m"] for row in visible["narrow"]),default=None)
    wide_min=min((row["distance_m"] for row in visible["wide"]),default=None)
    gates=dict(training_lineage=wide_hash not in old_hashes,role=not matches["exact"] and not matches["joint_near"],
               footprint=result["footprint"]["swept_planar_clearance_lower_m"]>0.,
               observation=bool(narrow_min is not None and wide_min is not None and
                                wide_min<=1.30 and narrow_min-wide_min>=.20))
    guard()
    return dict(state="WIDE_SOUTHEAST_ZERO_STEP_MEASURED",root=root["id"],qualified=all(gates.values()),gates=gates,
                **result,evaluation_metadata=matches,narrow_min_cylinder_return_m=narrow_min,
                wide_min_cylinder_return_m=wide_min,
                predeclared_goal_entry_return=screening["first_returns"],
                native_initializations=1,native=0,native_physics_steps=0,model_calls=0,
                sampling_calls=0,optimizer_steps=0,acceptance=0,
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise",action="store_true")
    modes.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC/"AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        with patch.object(SUPERVISOR,"run_once",supervise_role):
            SUPERVISOR.main()
    else:
        role="audit" if args.audit else "main"
        progress=core.read(RUN/"PROGRESS.json")
        gate=progress["role_isolation"][role]
        assert progress["supervisor_pid"]==os.getppid()
        assert gate["sampled_seconds"]>=30 and auth["start_epoch"]<=gate["end_epoch"]<auth["stop_epoch"]
        isolated=gate["sampled_seconds"]
        if any(SUPERVISOR.overlapping_pids().values()):
            isolated=SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
        core.write(RUN/f"{role}_result.json",solve(auth,role,isolated))
