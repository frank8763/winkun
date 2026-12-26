"""Reconstruct collision pairs from the final saved Stage poses without integration."""

import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_vehicle_envelope as runner
from memory_weighted_arm_height_audit import core_pose

core = runner.core
DOC = runner.DOC.with_name("north_inner_southbound_contacts")
RUN = runner.RUN.with_name(DOC.name)


def contact_pairs(env, model, state, mujoco):
    pairs = {}
    object_types = mujoco.mjtObj
    for contact in state.contact[:state.ncon]:
        a,b = int(contact.geom1),int(contact.geom2)
        if min(a,b)<0:
            continue
        a_is_vehicle = model.geom_bodyid[a] in env.robot_body_ids
        b_is_vehicle = model.geom_bodyid[b] in env.robot_body_ids
        if a_is_vehicle == b_is_vehicle or contact.dist > .002:
            continue
        vehicle,external = (a,b) if a_is_vehicle else (b,a)
        external_name = mujoco.mj_id2name(model,object_types.mjOBJ_GEOM,external) or ""
        body = int(model.geom_bodyid[external])
        body_name = mujoco.mj_id2name(model,object_types.mjOBJ_BODY,body) or ""
        if any(x in (external_name+" "+body_name).lower() for x in ("floor","ground","plane")):
            continue
        key = (vehicle,external)
        depth = pairs.get(key,math.inf)
        pairs[key] = min(depth,float(contact.dist))
    return [dict(vehicle_geom=a,vehicle_body=mujoco.mj_id2name(model,object_types.mjOBJ_BODY,int(model.geom_bodyid[a])),
                 obstacle_geom=b,obstacle_name=mujoco.mj_id2name(model,object_types.mjOBJ_GEOM,b),
                 minimum_distance_m=round(pairs[(a,b)],8))
            for a,b in sorted(pairs)]


def measure(env,mujoco,prior,audit,guard):
    auth = core.read(DOC/"AUTHORIZATION.json")
    note = core.read(core.ROOT/auth["terminal_outcomes"])
    model = env.model
    scratch = mujoco.MjData(model)
    row_length = 1 + model.nq + 7
    rows = []
    for source in auth["episodes"]:
        guard()
        path = core.ROOT/source["telemetry"]
        raw = np.fromfile(path,dtype="<f8").reshape(-1,row_length)
        with np.load(core.ROOT/source["record"],allow_pickle=False) as record:
            n = int(record["native_counts"].sum())
            assert record["end_flags"][-1].tolist()==[1,0,0]
            assert record["scene"].item()==prior["identity"]["scene_sha256"]
            final = record["final_native_integration"]
            target = record["goal"]
            last_pose = record["next_poses"][-1]
        assert len(raw)==n+1 and n>=auth["lookback_steps"]
        assert note["outcomes"]["endpoints"][source["weight"]]["physics"]==n
        mujoco.mj_setState(model,scratch,final,mujoco.mjtState.mjSTATE_INTEGRATION)
        q = raw[:,1:1+model.nq]
        np.testing.assert_array_equal(q[-1],scratch.qpos)
        np.testing.assert_allclose(core_pose(q[-1]),last_pose,rtol=0.,atol=1e-10)
        contacts = []
        for index in range(n-auth["lookback_steps"],n+1):
            guard()
            scratch.qpos[:] = q[index]
            if audit:
                mujoco.mj_fwdPosition(model,scratch)
            else:
                mujoco.mj_forward(model,scratch)
            pairs = contact_pairs(env,model,scratch,mujoco)
            if pairs:
                contacts.append(dict(step=index,pairs=pairs))
        final_heading = math.remainder(float(last_pose[2])+math.pi/2,2*math.pi)
        rows.append(dict(weight=source["weight"],physics=n,
                         lateral_abs_max_m=round(float(abs(q[:,0]-q[0,0]).max()),8),
                         terminal_lateral_offset_m=round(float(q[-1,0]-q[0,0]),8),
                         terminal_heading_offset_deg=round(math.degrees(final_heading),8),
                         terminal_goal_distance_m=round(math.dist(q[-1,:2],target),8),
                         contact_snapshots=contacts))
    return dict(rows=rows,position_queries=2*(auth["lookback_steps"]+1))


if __name__ == "__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve(),measure=measure):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            result = runner.solve(auth,role)
            result["state"] = "STAGE_NORTH_INNER_SOUTHBOUND_COLLISION_CONTACTS_AUDITED"
            core.write(RUN/f"{role}_result.json",result)
