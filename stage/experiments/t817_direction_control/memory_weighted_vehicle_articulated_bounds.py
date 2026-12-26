"""Compute all-angle shape occupancy from the audited Stage vehicle inventory."""

from itertools import product
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_vehicle_envelope as envelope


DOC = envelope.DOC.with_name("vehicle_articulated_bounds")
RUN = envelope.RUN.with_name(DOC.name)
SCALE = 10**7
PAD = 1e-7


def dot(a, b):
    return math.fsum(x*y for x, y in zip(a,b,strict=True))


def difference(a, b):
    return tuple(x-y for x,y in zip(a,b,strict=True))


def norm(v):
    return math.hypot(*v)


def fixed_width(g, i, audit):
    size = g["size_m"]
    direction = [axis[i] for axis in g["axes_body"]]
    if g["type"] == 6:
        if audit:
            return max(dot(direction, corner) for corner in product(*[(-s, s) for s in size]))
        return dot([abs(x) for x in direction], size)
    if g["type"] == 5:
        radial = norm(direction[:2]) if audit else math.sqrt(max(0., 1.-direction[2]**2))
        return size[0]*radial + size[1]*abs(direction[2])
    raise ValueError(f"Unsupported fixed geometry: {g['id']}")


def extremities(center, widths):
    lower = [math.floor((c-r-PAD)*SCALE)/SCALE for c,r in zip(center,widths,strict=True)]
    upper = [math.ceil((c+r+PAD)*SCALE)/SCALE for c,r in zip(center,widths,strict=True)]
    return lower, upper


def solve(auth, role):
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    progress = envelope.core.read(RUN/"PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    guard = envelope.front.make_guard(progress["roles_deadline_epoch"]-2,audit=True)
    audit = role == "audit"
    model = envelope.core.read(envelope.core.ROOT/auth["topology_files"][role])
    front = envelope.core.read(envelope.core.ROOT/auth["front_files"][role])
    assert model["identity"] == front["identity"]
    assert model["state"] == "STAGE_VEHICLE_COLLISION_TOPOLOGY_AUDITED"
    assert front["front_bound_complete"]
    front_geoms = {g["id"]: wheel for wheel in front["wheels"] for g in wheel["geometries"]}
    joints = {j["id"]:j for j in model["joints"]}
    rear_joints = {a["joint_id"] for a in model["actuators"] if "rear" in a["name"]}
    rows = []
    for geom in model["geometries"]:
        guard()
        chain = [joints[j] for j in geom["ancestor_joints"]]
        assert all(j["type"] == 3 for j in chain)
        center = geom["center_body_m"]
        size = geom["size_m"]
        if geom["id"] in front_geoms:
            mode = "front_verified_bound"
            wheel = front_geoms[geom["id"]]
            center = wheel["anchor_body_m"]
            widths = [wheel["all_angle_bound_m"]]*2
        elif len(chain) == 1 and chain[0]["id"] in rear_joints:
            mode = "rear_single_hinge"
            joint, = chain
            assert geom["type"] == 5
            axis = joint["axis_body"]
            assert abs(norm(axis)-1.) <= 1e-9
            anchor = joint["anchor_body_m"]
            delta = difference(center,anchor)
            projection = dot(delta,axis)
            center = [a+projection*d for a,d in zip(anchor,axis,strict=True)]
            radial = norm(difference(delta,[projection*d for d in axis]))
            shape = norm(size[:2]) if audit else math.sqrt(size[0]**2+size[1]**2)
            widths = [shape+radial]*2
        elif chain:
            mode = "serial_hinges"
            assert chain[0]["name"] == "fr3_joint1"
            assert len({j["body"] for j in chain}) == len(chain)
            path = [j["anchor_body_m"] for j in chain]+[center]
            shape = {2:size[0],3:size[0]+size[1],6:norm(size)}[geom["type"]]
            assert geom["radius_m"] >= shape-1e-12
            if audit:
                distances = [math.dist(a,b) for a,b in zip(path[:-1],path[1:],strict=True)]
                radius = math.fsum([shape,*reversed(distances)])
            else:
                radius = shape+sum(norm(difference(a,b)) for a,b in zip(path[:-1],path[1:],strict=True))
            center = path[0]
            widths = [radius]*2
        else:
            mode = "fixed"
            widths = [fixed_width(geom,i,audit) for i in range(2)]
        lo,hi = extremities(center[:2],widths)
        rows.append(dict(id=geom["id"],body=geom["body_name"],mode=mode,lower_m=lo,upper_m=hi))
    assert len(rows) == len({r["id"] for r in rows}) == 26
    result = {}
    for include_arm in (False, True):
        group = [r for r in rows if include_arm or r["mode"] != "serial_hinges"]
        sides = [(min(group,key=lambda r:r["lower_m"][i]),max(group,key=lambda r:r["upper_m"][i]))
                 for i in range(2)]
        result["all_geometries" if include_arm else "base_and_wheels"] = dict(
            lower_m=[side[0]["lower_m"][i] for i,side in enumerate(sides)],
            upper_m=[side[1]["upper_m"][i] for i,side in enumerate(sides)],
            limits_by_geom_id=[[r["id"] for r in side] for side in sides])
    guard()
    return dict(state="STAGE_ARTICULATED_BODY_BOUND_AUDITED",identity=model["identity"],
                rows=rows,bounds=result,native_initializations=0,native=0,native_physics_steps=0,
                model_calls=0,optimizer_steps=0,sampling=0,acceptance=0)


if __name__ == "__main__":
    auth = envelope.core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(envelope,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            envelope.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            envelope.core.write(RUN/f"{role}_result.json",solve(auth,role))
