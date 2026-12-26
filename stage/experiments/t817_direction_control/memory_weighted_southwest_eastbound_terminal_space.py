"""Compute continuous full-vehicle clearance for a fixed eastbound terminal segment."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_north_interior_left_arc as prior
import memory_weighted_south_interior_right_arc as right

runner, core = prior.runner, prior.core
DOC = runner.DOC.with_name("southwest_eastbound_terminal_space")
RUN = runner.RUN.with_name(DOC.name)
CELL_HALF = .25
LOWER = np.array([-9., -9.])
UPPER = np.array([7., 7.])


def lower(value):
    return math.floor((float(value) - 1e-6)*1e6)/1e6


def scalar_gap(lo, hi, name, shape):
    point = shape["position"][:2]
    if shape["kind"] == "cylinder":
        offsets = [max(a-v, v-b, 0.) for a, b, v in zip(lo, hi, point, strict=True)]
        return math.hypot(*offsets) - shape["size"][0]
    assert shape["kind"] == "box" and shape["quaternion"] == [1., 0., 0., 0.], name
    h = shape["size"][:2]
    axis = [max(a-v-s, v-s-b) for a,b,v,s in zip(lo,hi,point,h,strict=True)]
    return math.hypot(*(max(v,0.) for v in axis)) if max(axis)>=0. else max(axis)


def vector_gaps(lo, hi, shape):
    point = np.asarray(shape["position"][:2])
    if shape["kind"] == "cylinder":
        offsets = np.maximum(np.maximum(lo-point, point-hi), 0.)
        return np.linalg.norm(offsets, axis=1) - shape["size"][0]
    assert shape["kind"] == "box" and shape["quaternion"] == [1., 0., 0., 0.]
    h = np.asarray(shape["size"][:2])
    axis = np.maximum(lo-(point+h), (point-h)-hi)
    return np.where(axis.max(axis=1)>=0., np.linalg.norm(np.maximum(axis,0.),axis=1), axis.max(axis=1))


def solve(auth, role):
    s = core.read(RUN/"PROGRESS.json")
    assert os.getppid() == s["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN/role
    work.mkdir()
    os.chdir(work)
    audit = role == "audit"
    guard = runner.front.make_guard(s["roles_deadline_epoch"]-4, audit=True)
    atlas, top, env, height = (core.read(core.ROOT/auth[k][role]) for k in
                               ("geometry","topology","envelope","height_domain"))
    assert atlas["identity"] == top["identity"] == env["identity"] == height["identity"]
    obstacles = atlas["obstacles"]
    assert len(obstacles) == 21
    geoms = {g["id"]:g for g in top["geometries"]}
    joints = {j["id"]:j for j in top["joints"]}
    ids = [row["id"] for row in env["rows"]]
    assert len(geoms) == len(ids) == 26
    tilt = np.array([right.tilt_pad(geoms[i],joints,height["domain"]["tilt_deg_max"],audit) for i in ids])
    from_point = np.asarray([row["lower_m"] for row in env["rows"]]) - tilt[:,None] + [-1.30,0.] - CELL_HALF
    to_point = np.asarray([row["upper_m"] for row in env["rows"]]) + tilt[:,None] + [1.,0.] + CELL_HALF

    goals = auth["historical_goals"] + [core.read(core.ROOT / src)["goal"] for src in auth["closed_roots"]]
    centers = [(-7.25 + .5*i,-7.75 + .5*j) for i in range(8) for j in range(9)]
    rows = []
    for x,y in centers:
        guard()
        point = np.array([x,y])
        lo, hi = point+from_point, point+to_point
        if audit:
            geometry_distance = min((lower(scalar_gap(a,b,name,shape)),name,i)
                for name,shape in obstacles.items() for i,a,b in zip(ids,lo,hi,strict=True))
        else:
            geometry_distance = min((lower(gap),name,i) for name,shape in obstacles.items()
                for gap,i in zip(vector_gaps(lo,hi,shape),ids,strict=True))
        field = lower(min((lo-LOWER).min(),(UPPER-hi).min()))
        lo_goal, hi_goal = point-CELL_HALF, point+CELL_HALF
        if audit:
            goal_surface = lower(min(scalar_gap(lo_goal,hi_goal,name,shape) for name,shape in obstacles.items()))
        else:
            goal_surface = lower(min(vector_gaps(lo_goal[None],hi_goal[None],shape)[0] for shape in obstacles.values()))
        lineage = lower(min(math.hypot(*(max(a-v,v-b,0.) for a,b,v in zip(lo_goal,hi_goal,g,strict=True))) for g in goals))
        gates = dict(obstacles=geometry_distance[0]>0.,field=field>=.30,goal=goal_surface>=.50,lineage=lineage>=.65)
        rows.append(dict(center=[x,y],body_lower_m=geometry_distance[0],nearest_obstacle=geometry_distance[1],
                         nearest_geometry=geometry_distance[2],field_lower_m=field,goal_lower_m=goal_surface,
                         previous_goal_lower_m=lineage,gates=gates,qualified=all(gates.values())))
    guard()
    return dict(state="STAGE_SOUTHWEST_EASTBOUND_TERMINAL_SPACE_AUDITED",
                rows=rows,qualifying_cells=[row["center"] for row in rows if row["qualified"]],
                native_initializations=0,native=0,native_physics_steps=0,model_calls=0,
                sampling_calls=0,optimizer_steps=0,acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN/f"{role}_result.json",solve(auth,role))
