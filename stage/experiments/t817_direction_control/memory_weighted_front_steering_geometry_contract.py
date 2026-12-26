"""Read the canonical Stage front hinge and collision geometry at zero time."""

import argparse
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_training_geometry_inventory as inventory
from memory_weighted_hold_guard import make_guard
from memory_weighted_north_suffix_path_alignment_resource_recovery import supervise_role
from memory_weighted_t786_original_training_lineage import verified_index
from three_arm_backup import sync


CORE = inventory.core
SUPERVISOR = inventory.SUPERVISOR
DOC = CORE.DOC / "front_steering_geometry_contract"
RUN = CORE.BASE_RUN / DOC.name


def upper(value):
    return math.ceil((value + 1e-12) * 1e9) / 1e9


def body_chain(model, body):
    chain = []
    while body:
        chain.append(int(body))
        body = model.body_parentid[body]
    return chain


def body_joints(model, body):
    start = int(model.body_jntadr[body])
    return range(start, start + int(model.body_jntnum[body]))


def steering_geometry(env, mujoco, name, aid, audit, guard):
    model, data = env.model, env.data
    object_types = mujoco.mjtObj
    hinge = mujoco.mjtJoint.mjJNT_HINGE
    assert mujoco.mj_id2name(model, object_types.mjOBJ_ACTUATOR, aid) == name
    assert model.actuator_trntype[aid] == mujoco.mjtTrn.mjTRN_JOINT
    j = int(model.actuator_trnid[aid, 0])
    body = int(model.jnt_bodyid[j])
    root = env.base_body_id
    ancestors = body_chain(model, body)
    assert root in ancestors
    assert model.jnt_type[j] == hinge
    ancestors_ok = all(not list(body_joints(model, b)) for b in ancestors[1:ancestors.index(root)])
    joint_alone = list(body_joints(model, body)) == [j]
    root_frame = data.xmat[root].reshape(3, 3)
    delta = data.xanchor[j] - data.xpos[root]
    anchor = [math.fsum(x * v for x, v in zip(axis, delta, strict=True)) for axis in root_frame.T] if audit else root_frame.T @ delta
    axis = root_frame.T @ data.xaxis[j]
    assert math.isclose(math.hypot(*axis), 1., abs_tol=1e-10)
    by_body = {
        b: [g for g in range(model.ngeom) if model.geom_bodyid[g] == b] if audit
        else list(range(int(model.body_geomadr[b]), int(model.body_geomadr[b] + model.body_geomnum[b])))
        for b in range(1, model.nbody)
    }
    records = []
    for descendant, geom_ids in by_body.items():
        guard()
        chain = body_chain(model, descendant)
        if body not in chain:
            continue
        child_bodies = chain[:chain.index(body)]
        joints = [child for b in child_bodies for child in body_joints(model, b)]
        hinges_only = all(model.jnt_type[child] == hinge for child in joints)
        local_run = [math.hypot(*model.body_pos[b]) for b in child_bodies]
        anchor_motion = [2. * math.hypot(*model.jnt_pos[child]) for child in joints]
        for g in geom_ids:
            if not (model.geom_contype[g] or model.geom_conaffinity[g]):
                continue
            radius = float(model.geom_rbound[g])
            valid = bool(ancestors_ok and joint_alone and hinges_only and math.isfinite(radius) and radius > 0.)
            extent = None
            if valid:
                local = (math.hypot(*(model.geom_pos[g] - model.jnt_pos[j])) if not child_bodies
                         else math.hypot(*model.geom_pos[g]) + math.hypot(*model.jnt_pos[j]))
                terms = [radius, local, *local_run, *anchor_motion]
                extent = upper(math.fsum(reversed(terms)) if audit else sum(terms))
            records.append(dict(id=g, name=mujoco.mj_id2name(model, object_types.mjOBJ_GEOM, g),
                                body=mujoco.mj_id2name(model, object_types.mjOBJ_BODY, descendant),
                                type=int(model.geom_type[g]), local_center_m=model.geom_pos[g].tolist(),
                                size=model.geom_size[g].tolist(), radius_m=radius, hinge_bound_m=extent,
                                descendant_joints=[mujoco.mj_id2name(model, object_types.mjOBJ_JOINT, k) for k in joints]))
    records.sort(key=lambda row: row["id"])
    complete = bool(records and all(row["hinge_bound_m"] is not None for row in records))
    extent = max(row["hinge_bound_m"] for row in records) if complete else None
    return dict(actuator=name, actuator_id=aid, joint=mujoco.mj_id2name(model, object_types.mjOBJ_JOINT, j),
                joint_id=j, joint_body=mujoco.mj_id2name(model, object_types.mjOBJ_BODY, body),
                body_chain=[mujoco.mj_id2name(model, object_types.mjOBJ_BODY, b) for b in ancestors],
                control_limited=bool(model.actuator_ctrllimited[aid]), control_range=model.actuator_ctrlrange[aid].tolist(),
                gear=model.actuator_gear[aid].tolist(), joint_limited=bool(model.jnt_limited[j]),
                configuration_range_rad=model.jnt_range[j].tolist(), joint_zero_step_angle_rad=float(data.qpos[model.jnt_qposadr[j]]),
                joint_reference_rad=float(model.qpos0[model.jnt_qposadr[j]]), axis_body=np.round(axis, 10).tolist(),
                anchor_body_m=np.round(anchor, 10).tolist(), rooted_hinge=ancestors_ok and joint_alone,
                geometries=records, all_angle_bound_m=extent, articulation_missing=not complete)


def solve(auth, role, isolated):
    started = time.monotonic()
    audit = role == "audit"
    deadline = min(auth["stop_epoch"], time.time() + auth[f"{role}_limit_s"])
    guard = make_guard(deadline - 5, audit=True)
    files = {key: CORE.ROOT / value for key, value in auth["files"].items()}
    members = verified_index(files["atlas_index"], files["atlas_receipt"])
    assert sync.file_sha(files[role]) == members[str(files[role].relative_to(CORE.ROOT))]
    atlas = CORE.read(files[role])
    old = CORE.read(files["atlas_auth"])
    assert old["root"]["id"] == inventory.ROOT_ID and atlas["identity"] == old["source_identity"]

    from g_seed0_pressure import modules
    import mujoco

    _, logic, _, factory = modules()
    torch = logic.L.torch
    torch.nn.Module._call_impl = torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = CORE.forbid
    logic.L.make_actor = lambda: None
    mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = CORE.forbid
    assert mujoco.get_mjcb_control() is None
    job, = CORE.jobs(dict(roots=[old["root"]]))
    folder = RUN / f"{role}_factory"
    folder.mkdir()
    guard()
    _, session_type, worker = CORE.setup_native(logic, factory, folder, deadline)
    try:
        assert worker["actor"] is None
        CORE.write(folder/"RESET_INTENT.json", dict(root=old["root"]["id"], native_physics_max=0))
        session = CORE.open_session(session_type, worker, job, guard, CORE.forbid)
        try:
            env = session.env
            native = worker["owner"].E.N.K
            identity = CORE.inspect_reset(session)
            assert identity == atlas["identity"] and not env._collision()
            assert session.steps == env.step_count == env.data.time == 0
            assert inventory.geometry(env, mujoco, audit) == atlas["obstacles"]
            command_limit = float(env.max_steer)
            integral = native.R.integration(env).copy()
            assert CORE.sha(integral.tobytes()) == identity["integration_sha256"]
            rows = [steering_geometry(env, mujoco, name, aid, audit, guard) for name, aid in (
                ("left_front_steer_act", env.id_lf_steer), ("right_front_steer_act", env.id_rf_steer))]
            assert rows[0]["joint_id"] != rows[1]["joint_id"]
            assert {g["id"] for g in rows[0]["geometries"]}.isdisjoint(g["id"] for g in rows[1]["geometries"])
            assert CORE.same(integral, native.R.integration(env)) and CORE.inspect_reset(session) == identity
        finally:
            session.close()
    finally:
        assert logic.Native.close() == os.getpid()
    guard()
    return dict(state="STAGE_FRONT_STEERING_GEOMETRY_AUDITED", identity=identity,
                policy_command_limit_rad=command_limit, wheels=rows,
                front_bound_complete=all(not row["articulation_missing"] for row in rows),
                native_initializations=1, native=0, native_physics_steps=0, model_calls=0, sampling_calls=0,
                optimizer_steps=0, acceptance=0, elapsed_seconds=time.monotonic()-started,
                isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = CORE.read(DOC/"AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        with patch.object(SUPERVISOR, "run_once", supervise_role):
            SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        progress = CORE.read(RUN/"PROGRESS.json")
        gate = progress["role_isolation"][role]
        assert progress["supervisor_pid"] == os.getppid() and os.sched_getaffinity(0) == {14}
        assert gate["sampled_seconds"] >= 30 and auth["start_epoch"] <= gate["end_epoch"] < auth["stop_epoch"]
        isolated = gate["sampled_seconds"]
        if any(SUPERVISOR.overlapping_pids().values()):
            isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
        CORE.write(RUN/f"{role}_result.json", solve(auth, role, isolated))
