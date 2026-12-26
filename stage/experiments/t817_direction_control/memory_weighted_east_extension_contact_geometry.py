"""Read two audited east-extension collisions without integrating any state."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_extension_alternating_cylinders_zero_step as east
import memory_weighted_obstacle_departure_windows as windows
import memory_weighted_obstacle_visibility_transition as prior

runner, core = east.runner, east.core
DOC = runner.DOC.with_name("east_extension_contact_geometry")
RUN = runner.RUN.with_name(DOC.name)
POSE_COLUMNS = [*range(7), *range(13, 20)]


def contact_witness(env, integral, terminal, posts, mujoco, audit):
    model = env.model
    data = mujoco.MjData(model)
    state = mujoco.mjtState.mjSTATE_INTEGRATION
    mujoco.mj_setState(model, data, integral, state)
    assert core.same(data.qpos[POSE_COLUMNS], terminal[2:16])
    assert data.time == terminal[1]
    if audit:
        mujoco.mj_fwdPosition(model, data)
    else:
        mujoco.mj_forward(model, data)
    assert data.time == terminal[1] and core.same(data.qpos[POSE_COLUMNS], terminal[2:16])
    robot = env.robot_body_ids
    pairs = {}
    for row in data.contact[:data.ncon]:
        a, b = int(row.geom1), int(row.geom2)
        a_robot, b_robot = (int(model.geom_bodyid[g]) in robot for g in (a, b))
        if a_robot == b_robot:
            continue
        body, other = (a, b) if a_robot else (b, a)
        name = model.geom(other).name
        label = (name + " " + model.body(int(model.geom_bodyid[other])).name).lower()
        if any(token in label for token in ("floor", "ground", "plane")):
            continue
        key = (body, other)
        pairs[key] = min(pairs.get(key, math.inf), float(row.dist))
    contacts = [dict(robot_id=a, robot=model.geom(a).name, obstacle_id=b,
                     obstacle=model.geom(b).name, distance_m=round(d, 8), threshold_pass=d <= .002)
                for (a, b), d in sorted(pairs.items())]
    geoms = [i for i in range(model.ngeom) if int(model.geom_bodyid[i]) in robot
             and (model.geom_contype[i] or model.geom_conaffinity[i])]
    assert len(geoms) == 26
    nearest = []
    for name in posts:
        obstacle = model.geom(name).id
        distance, g = min((round(float(mujoco.mj_geomDistance(model, data, g, obstacle, 2., None)), 8), g)
                          for g in geoms)
        nearest.append(dict(obstacle=name, robot_id=g, robot=model.geom(g).name, distance_m=distance))
    confirming = sorted({row["obstacle"] for row in contacts if row["threshold_pass"]})
    return dict(recomputed_contacts=contacts, scratch_threshold_obstacles=confirming, nearest_post_geoms=nearest,
                witness="CONTACT_RECOMPUTED" if confirming else "TERMINAL_ATTRIBUTION_MISSING")


def event_windows(arm, posts, obstacles, audit, mujoco, guard):
    left, right = [windows.echoes(arm, obstacles, name, audit, None if audit else mujoco, guard)
                   for name in posts]
    left_rows, left_missing = left
    right_rows, right_missing = right
    right_closer = []
    for a, b in zip(left_rows, right_rows, strict=True):
        if b["state"] != "visible" or a["state"] == "missing":
            label = "absent" if a["state"] != "missing" and b["state"] != "missing" else "missing"
        else:
            label = "visible" if a["state"] == "absent" or b["distance_m"] < a["distance_m"] else "absent"
        right_closer.append(dict(state=label))
    steps = np.r_[0, np.cumsum(arm["native_counts"], dtype=np.int64)]
    out = {}
    for name, series in (("left_seen", left_rows), ("right_seen", right_rows), ("right_dominant", right_closer)):
        center = windows.first_pair(series, "visible", 0, audit)
        if center is None:
            out[name] = dict(state="MISSING_OR_NO_EVENT" if any(r["state"] == "missing" for r in series)
                             else "NO_EVENT")
            continue
        rows = []
        for i in range(center-2, center+3):
            if not 0 <= i < len(arm["poses"]):
                rows.append(dict(decision=i, missing="outside_archive"))
                continue
            diff = arm["blend"][i, 1].astype(np.float64) - arm["blend"][i, 0].astype(np.float64)
            rows.append(dict(decision=i, step=int(steps[i]), left=left_rows[i], right=right_rows[i],
                             pose=arm["poses"][i].tolist(), applied=arm["actions"][i].tolist(),
                             t786_minus_t501=diff.tolist()))
        out[name] = dict(state="OBSERVED", decision=center, step=int(steps[center]), frames=rows)
    return dict(events=out, ray_missing_by_post=[left_missing,right_missing])


def record_witness(item, auth, root, passed, obstacles, env, mujoco, audit, guard):
    identity = passed["reset"]
    arm = prior.record(item, identity["scene_sha256"], guard)
    path = core.ROOT/item["path"]
    with np.load(path, allow_pickle=False) as data:
        end = data["final_native_integration"].copy()
    assert core.sha(arm["initial_native_integration"].tobytes()) == identity["integration_sha256"]
    assert core.sha(arm["states"][0].tobytes()) == identity["initial120_sha256"]
    assert arm["goal"].tolist() == identity["goal_xy"] == root["goal"]
    telemetry = np.fromfile(core.ROOT/item["telemetry"], dtype="<f8").reshape(-1,20)
    assert len(telemetry) == item["physics"] and np.isfinite(telemetry).all()
    np.testing.assert_array_equal(telemetry[:, 0], np.arange(1,len(telemetry)+1))
    np.testing.assert_array_equal(telemetry[-1,16:], [1.,0.,0.,1.])
    assert not telemetry[:-1,16:].any()
    np.testing.assert_allclose(telemetry[-1,2:4], arm["next_poses"][-1,:2], rtol=0., atol=1e-10)
    offsets = telemetry[:,2] - root["start"][0]
    if audit:
        crossing = next((n for n, v in enumerate(offsets, 1) if v >= auth["straight_clearance_m"]), None)
    else:
        valid = np.flatnonzero(offsets >= auth["straight_clearance_m"])
        crossing = int(valid[0])+1 if valid.size else None
    posts = [row["name"] for row in root["posts"]]
    return dict(arm=item["arm"], original_outcome="collision", original_physics=len(telemetry),
                saved_decisions=len(arm["poses"]), eastward_scale_crossing_step=crossing,
                peak_eastward_m=round(float(offsets.max()),8),
                peak_eastward_step=int(offsets.argmax())+1,
                final_eastward_m=round(float(offsets[-1]),8),
                final_pose=arm["next_poses"][-1].tolist(),
                **event_windows(arm,posts,obstacles,audit,mujoco,guard),
                terminal=contact_witness(env,end,telemetry[-1],posts,mujoco,audit))


def solve(auth, role):
    progress = core.read(RUN/"PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    deadline = progress["roles_deadline_epoch"]
    audit = role == "audit"
    guard = runner.front.make_guard(deadline-5,audit=True)
    root = core.read(core.ROOT/auth["root_file"])
    passed = core.read(core.ROOT/auth["zero_step"][role])
    atlas = core.read(core.ROOT/auth["geometry"][role])
    assert root["split"] == "training_only" and passed["qualified"] and passed["root"] == root["id"]
    job, = core.jobs(dict(roots=[root]))
    job["fullfield_start_pose"] = [*root["start"],root["start_yaw_rad"]]
    job["stage_field_xy"] = [root["field_xy_m"]["lower"],root["field_xy_m"]["upper"]]
    from g_seed0_pressure import modules
    import mujoco

    _,logic,_,factory = modules()
    torch = logic.L.torch
    assert torch.get_num_threads() == 1 and not torch.cuda.is_initialized()
    torch.nn.Module._call_impl = torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = core.forbid
    logic.L.make_actor = lambda: None
    mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = core.forbid
    folder = RUN/f"{role}_factory"
    folder.mkdir()
    _,session_type,worker = core.setup_native(logic,factory,folder,deadline)
    try:
        assert worker["actor"] is None
        session,before,_,moved,_ = east.open_training_session(session_type,worker,job,root,guard,core.forbid,audit)
        try:
            assert core.inspect_reset(session) == passed["reset"] and not session.env._collision()
            assert before["scene_sha256"] == atlas["identity"]["scene_sha256"] and moved == passed["moved"]
            obstacles = dict(atlas["obstacles"])
            obstacles.update({name:dict(obstacles[name], position=point) for name,point in moved.items()})
            outcomes = [record_witness(item,auth,root,passed,obstacles,session.env,mujoco,audit,guard)
                        for item in auth["records"]]
            assert core.inspect_reset(session) == passed["reset"]
            integral = worker["owner"].E.N.K.R.integration(session.env)
            assert core.same(integral, session.initial)
        finally:
            session.close()
    finally:
        assert logic.Native.close() == os.getpid()
    assert sum(x["saved_decisions"] for x in outcomes) == 328
    assert sum(x["original_physics"] for x in outcomes) == 32617
    return dict(state="STAGE_EAST_EXTENSION_CONTACT_GEOMETRY_AUDITED", root=root["id"],
                straight_clearance_m=auth["straight_clearance_m"], arms=outcomes,
                native_initializations=1, terminal_scratch_queries=2,native=0,
                native_physics_steps=0, model_calls=0, sampling_calls=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN/f"{role}_result.json",solve(auth,role))
