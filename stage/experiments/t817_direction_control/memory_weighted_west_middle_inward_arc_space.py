"""Prepare fixed Stage early-arc cells with route and vehicle separation."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_extension_alternating_cylinders as east
import memory_weighted_north_band_route_screen as archives
import memory_weighted_northeast_reentry_two_post as witness
import memory_weighted_southwest_eastbound_terminal_space as sweep

runner, core = witness.runner, witness.core
DOC = runner.DOC.with_name("west_middle_inward_arc_space")
RUN = runner.RUN.with_name(DOC.name)
HALF = .25
ANGLE = math.pi/6
FIELD_LOW = np.array([-9.,-7.])
FIELD_HIGH = np.array([7.,7.])


def swept(poses, headings, env, top, height, arc_ref, audit):
    geoms = {row["id"]:row for row in top["geometries"]}
    joints = {row["id"]:row for row in top["joints"]}
    boxes = []
    for row in env["rows"]:
        gid = row["id"]
        lo, hi = row["lower_m"], row["upper_m"]
        corners = [(x,y) for x in (lo[0],hi[0]) for y in (lo[1],hi[1])]
        reach = max(math.hypot(*p) for p in corners)
        delta = .5*(arc_ref+reach)*ANGLE/(len(poses)-1)
        pad = delta + sweep.right.tilt_pad(geoms[gid],joints,height["domain"]["tilt_deg_max"],audit) + HALF
        if audit:
            points = [(x + a*math.cos(t)-b*math.sin(t), y + a*math.sin(t)+b*math.cos(t))
                      for (x,y),t in zip(poses,headings,strict=True) for a,b in corners]
            low = np.array([min(p[i] for p in points) for i in (0,1)])
            high = np.array([max(p[i] for p in points) for i in (0,1)])
        else:
            cos, sin = np.cos(headings), np.sin(headings)
            rotation = np.stack((np.column_stack((cos,-sin)),np.column_stack((sin,cos))),axis=1)
            points = (poses[:,None,:]+np.asarray(corners)@rotation.transpose(0,2,1)).reshape(-1,2)
            low, high = points.min(axis=0), points.max(axis=0)
        boxes.append((gid,low-pad,high+pad))
    assert len(boxes) == 26
    return [row[0] for row in boxes], np.array([row[1] for row in boxes]), np.array([row[2] for row in boxes])


def audit_sources(auth, guard, audit):
    paths, starts = [], list(auth["known_starts"])
    for item in auth["prior_paths"] + auth["extended_records"]:
        guard()
        if "restore_index" in item:
            data = east.visibility.record(item,item["identity"]["scene_sha256"],guard)
            path = np.vstack((data["poses"][0,:2],data["next_poses"][:,:2]))
        else:
            path = archives.tiles.prior.route(item,audit)
        starts.append(path[0])
        paths.append(path)
    assert len(paths) == 42
    old_lo, old_hi = (np.concatenate([p[s] for p in paths]) for s in (slice(None,-1),slice(1,None)))
    edges = old_hi-old_lo
    squares = (edges*edges).sum(axis=1)
    pooled = []
    for source in auth["telemetry"]:
        pooled.extend(archives.telemetry_boxes(source,guard,audit))
    assert len(auth["telemetry"]) == 8
    for src in auth["closed_roots"]:
        starts.append(core.read(core.ROOT/src)["start"])
    return old_lo, old_hi, edges, squares, np.asarray(pooled).transpose(1,0,2), starts


def solve(auth, role):
    status = core.read(RUN/"PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN/role
    work.mkdir()
    os.chdir(work)
    audit = role == "audit"
    guard = runner.front.make_guard(status["roles_deadline_epoch"]-4,audit=True)
    atlas,top,env,height,turn_data = (core.read(core.ROOT/auth[k][role]) for k in
                                    ("geometry","topology","envelope","height_domain","turn_shape"))
    turn = turn_data["shape"]
    assert atlas["identity"] == top["identity"] == env["identity"] == height["identity"]
    assert atlas["identity"]["scene_sha256"] == turn["scene_sha256"]
    obstacles = atlas["obstacles"]
    radius = 2.4
    assert len(obstacles) == 21 and radius >= turn["commanded_rear_turn_radius_m"]
    offset = turn["rear_to_target_reference_m"]
    arc_ref = math.hypot(radius, offset)
    angles = np.linspace(0.,ANGLE,33)
    pose = witness.arc(np.zeros(2),ANGLE,angles,radius,offset,audit)
    ids, base_lo, base_hi = swept(pose,ANGLE-angles,env,top,height,arc_ref,audit)
    a,b,edge,length2,boxes,starts = audit_sources(auth,guard,audit)
    pad = math.sqrt(2.)*HALF + .5*arc_ref*ANGLE/(len(pose)-1)
    rows, valid = [], []
    for i in range(-3,6):
        for j in range(10,19):
            guard()
            p = (np.asarray([i,j])+.5)*.5-7.
            tail = min(min(float(archives.tiles.segment_distances(q,a,b,edge,length2,audit).min()),
                           archives.box_distance(q,boxes,audit)) for q in pose+p)
            route = sweep.lower(tail-pad)
            origin = sweep.lower(min(math.hypot(*(max(abs(p[k]-q[k])-HALF,0.) for k in (0,1))) for q in starts))
            lo,hi = base_lo+p,base_hi+p
            if audit:
                obstacle = min((sweep.lower(sweep.scalar_gap(lo0,hi0,n,shape)),n,g)
                    for lo0,hi0,g in zip(lo,hi,ids,strict=True) for n,shape in obstacles.items())
            else:
                obstacle = min((sweep.lower(gap),n,g) for n,shape in obstacles.items()
                    for g,gap in zip(ids,sweep.vector_gaps(lo,hi,shape),strict=True))
            field = sweep.lower(min((lo-FIELD_LOW).min(),(FIELD_HIGH-hi).min()))
            gates = dict(route=route>=.65,origin=origin>=.65,body=obstacle[0]>0.,field=field>=.30)
            if all(gates.values()):
                valid.append((i,j))
            rows.append(dict(cell=[i,j],center=p.tolist(),route_m=route,origin_m=origin,
                obstacle=dict(lower_m=obstacle[0],name=obstacle[1],geometry=obstacle[2]),field_m=field,gates=gates))
    guard()
    return dict(state="STAGE_WEST_MIDDLE_INWARD_ARC_SPACE_AUDITED",rows=rows,
                qualified_cells=[list(cell) for cell in valid],regions=archives.tiles.regions(valid),
                native_initializations=0,native=0,native_physics_steps=0,model_calls=0,sampling_calls=0,
                optimizer_steps=0,acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN/f"{role}_result.json",solve(auth,role))
