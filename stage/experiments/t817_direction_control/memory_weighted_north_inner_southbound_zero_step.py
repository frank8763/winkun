"""Verify the registered southbound Stage training reset and initial ray identities."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_northeast_cluster_zero_step as zero
import memory_weighted_vehicle_envelope as runner
from memory_weighted_remaining_endpoint_role_audit import eval_registry, match_role


core = runner.core
DOC = runner.DOC.with_name("north_inner_southbound_zero_step")
RUN = runner.RUN.with_name(DOC.name)


def initial_body(env, mujoco, root, obstacles, audit):
    model, data = env.model, env.data
    geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] in env.robot_body_ids
             and (model.geom_contype[g] or model.geom_conaffinity[g])]
    assert len(geoms) == 26
    horizontal_extents = np.array([zero.halfwidths(model,data,g,mujoco.mjtGeom,audit) for g in geoms])
    centers = data.geom_xpos[geoms,:2]
    lo = (centers-horizontal_extents).min(axis=0)
    hi = (centers+horizontal_extents).max(axis=0)
    return dict(world_xy_lower_m=lo.round(8).tolist(),world_xy_upper_m=hi.round(8).tolist())


def solve(auth, role):
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    p = core.read(RUN/"PROGRESS.json")
    assert os.getppid() == p["supervisor_pid"]
    deadline = p["roles_deadline_epoch"]
    guard = runner.front.make_guard(deadline-5,audit=True)
    audit = role == "audit"
    root = core.read(DOC/"ROOT.json")
    atlas = core.read(core.ROOT/auth["geometry"][role])
    static = core.read(core.ROOT/auth["static"][role])
    assert root["split"] == "training_only" and static["static_qualified"] and static["root"] == root["id"]
    with patch.multiple(zero,RUN=RUN,initial_footprint=initial_body):
        reading = zero.measure(auth,root,atlas,audit,guard,deadline,role)
    reset = reading["reset"]
    trained = {r["identity"]["integration_sha256"] for r in auth["prior_paths"]}
    roles = match_role(root,reset,eval_registry(auth),.65,audit)
    by_index = {r["ray"]:r for r in reading["rays"]}
    sides = {}
    for side, expected in static["nominal_sides"].items():
        row = by_index[expected["ray"]]
        agrees = (row["predicted_surface"] == expected["geom"] and
                  abs(row["measured_m"]-expected["distance_m"]) <= 2e-6)
        sides[side] = dict(expected=expected,actual=row,agrees=agrees)
    body = reading["body"]
    lo,hi = static["swept_lower_m"],static["swept_upper_m"]
    body_inside = all(lo[i]<=body["world_xy_lower_m"][i]<=body["world_xy_upper_m"][i]<=hi[i] for i in range(2))
    gates = dict(no_contact=not reading["initial_contact"], unique_integral=reset["integration_sha256"] not in trained,
                 role=not roles["exact"] and not roles["joint_near"],
                 body_inside_swept_rectangle=body_inside,rays=all(r["verified"] for r in reading["rays"]),
                 lateral_visibility=all(r["agrees"] for r in sides.values()))
    guard()
    return dict(state="STAGE_NORTH_INNER_SOUTHBOUND_ZERO_STEP_AUDITED", root=root["id"],
                qualified=all(gates.values()),gates=gates,**reading,sides=sides,evaluation_metadata=roles,
                native_initializations=1,native=0,native_physics_steps=0,model_calls=0,optimizer_steps=0,
                sampling=0,acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN/f"{role}_result.json",solve(auth,role))
