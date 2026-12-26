"""Compare continuous Stage west-middle arc bounds without selecting a new root."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_west_middle_inward_arc_space as previous

runner, core = previous.runner, previous.core
DOC = runner.DOC.with_name("west_middle_arc_bound_readback")
RUN = runner.RUN.with_name(DOC.name)


def route_upper(points, begins, ends, edges, length2, audit):
    """A concrete archived point witnesses a bound for every shift in the cell."""
    distances = []
    half = previous.HALF
    for point in points:
        delta = point - begins
        dot = np.sum(delta * edges, axis=1)
        if audit:
            inner = (dot > 0.) & (dot < length2)
            gaps = np.linalg.norm(delta, axis=1)
            after = (dot >= length2) & (length2 > 0.)
            gaps[after] = np.hypot(*(point - ends[after]).T)
            cross = delta[inner, 0]*edges[inner, 1] - delta[inner, 1]*edges[inner, 0]
            gaps[inner] = abs(cross) / np.sqrt(length2[inner])
            index = int(np.argmin(gaps))
            fraction = min(1., max(0., dot[index]/length2[index])) if length2[index] else 0.
            source = begins[index] + fraction*edges[index]
            farthest = math.hypot(*(abs(point - source) + half))
        else:
            fraction = np.clip(np.divide(dot,length2,out=np.zeros_like(dot),where=length2>0.),0.,1.)
            offsets = delta - fraction[:, None]*edges
            nearest = offsets[np.argmin(np.linalg.norm(offsets, axis=1))]
            farthest = float(np.linalg.norm(abs(nearest) + half))
        distances.append(farthest)
    return math.ceil((min(distances) + 1e-6)*1e6)/1e6


def per_pose_boxes(poses, yaws, envelope, topology, height, arc_ref, audit):
    geoms = {row["id"]: row for row in topology["geometries"]}
    joints = {row["id"]: row for row in topology["joints"]}
    output = []
    for body in envelope["rows"]:
        i = body["id"]
        lower, upper = body["lower_m"], body["upper_m"]
        corners = [(x,y) for x in (lower[0],upper[0]) for y in (lower[1],upper[1])]
        reach = max(math.hypot(*point) for point in corners)
        inside = (arc_ref+reach)*previous.ANGLE/(2*(len(poses)-1))
        pad = previous.HALF+inside+previous.sweep.right.tilt_pad(
            geoms[i], joints, height["domain"]["tilt_deg_max"], audit)
        if audit:
            values = np.array([[(x+a*math.cos(yaw)-b*math.sin(yaw),
                                 y+a*math.sin(yaw)+b*math.cos(yaw)) for a,b in corners]
                               for (x,y),yaw in zip(poses,yaws,strict=True)])
        else:
            c,s = np.cos(yaws),np.sin(yaws)
            rotation = np.stack((np.column_stack((c,-s)),np.column_stack((s,c))),axis=1)
            values = poses[:,None,:]+np.asarray(corners) @ rotation.transpose(0,2,1)
        output.append((i, values.min(axis=1)-pad, values.max(axis=1)+pad))
    ids,lo,hi = zip(*output,strict=True)
    assert len(ids)==26
    return np.repeat(ids,len(poses)), np.concatenate(lo), np.concatenate(hi)


def obstacle_gap(lo, hi, ids, obstacles, audit):
    lower = previous.sweep.lower
    if audit:
        return min((lower(previous.sweep.scalar_gap(a,b,name,shape)),name,int(i))
                   for name,shape in obstacles.items() for a,b,i in zip(lo,hi,ids,strict=True))
    return min((lower(gap),name,int(i))
               for name,shape in obstacles.items()
               for gap,i in zip(previous.sweep.vector_gaps(lo,hi,shape),ids,strict=True))


def solve(auth, role):
    status = core.read(RUN/"PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"] and os.sched_getaffinity(0)=={auth["role_cpus"][role]}
    work = RUN/role
    work.mkdir()
    os.chdir(work)
    audit = role=="audit"
    guard = runner.front.make_guard(status["roles_deadline_epoch"]-4,audit=True)
    atlas,top,env,height,shape,prior = (core.read(core.ROOT/auth[k][role]) for k in
        ("geometry","topology","envelope","height_domain","turn_shape","original_results"))
    assert atlas["identity"] == top["identity"] == env["identity"] == height["identity"]
    turn = shape["shape"]
    assert turn["scene_sha256"] == atlas["identity"]["scene_sha256"]
    assert prior["qualified_cells"]==[] and len(prior["rows"])==81
    radius, offset = 2.4, turn["rear_to_target_reference_m"]
    assert radius >= turn["commanded_rear_turn_radius_m"]
    span = np.linspace(0.,previous.ANGLE,33)
    poses = previous.witness.arc(np.zeros(2),previous.ANGLE,span,radius,offset,audit)
    arc_ref = math.hypot(radius,offset)
    ids,base_lo,base_hi = per_pose_boxes(poses,previous.ANGLE-span,env,top,height,arc_ref,audit)
    starts,ends,edges,length2,_,_ = previous.audit_sources(auth,guard,audit)
    rows = []
    for row in prior["rows"]:
        guard()
        shift = np.asarray(row["center"])
        upper = route_upper(poses+shift,starts,ends,edges,length2,audit)
        assert row["route_m"] <= upper
        lo,hi = base_lo+shift,base_hi+shift
        field = previous.sweep.lower(min((lo-previous.FIELD_LOW).min(),(previous.FIELD_HIGH-hi).min()))
        assert field==row["field_m"]
        body,name,i = obstacle_gap(lo,hi,ids,atlas["obstacles"],audit)
        assert body>=row["obstacle"]["lower_m"]
        certified = bool(row["gates"]["route"] and row["gates"]["origin"] and field>=.30 and body>0.)
        rows.append(dict(cell=row["cell"],center=row["center"],route_lower_m=row["route_m"],
                         route_witness_upper_m=upper,full_cell_route_rejected=upper<.65,
                         old_body_lower_m=row["obstacle"]["lower_m"],pose_body_lower_m=body,
                         limiting_obstacle=name,limiting_geometry=i,field_lower_m=field,
                         certified=certified))
    guard()
    return dict(state="STAGE_WEST_MIDDLE_ARC_BOUND_READBACK_AUDITED",rows=rows,
                route_refuted=sum(row["full_cell_route_rejected"] for row in rows),
                body_recovered=sum(row["old_body_lower_m"]<=0.<row["pose_body_lower_m"] for row in rows),
                certified_cells=[row["cell"] for row in rows if row["certified"]],
                native_initializations=0,native=0,native_physics_steps=0,model_calls=0,
                sampling_calls=0,optimizer_steps=0,acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role=="supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN/f"{role}_result.json",solve(auth,role))
