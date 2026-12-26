"""Certify fixed-heading Stage terminal space with all admitted route exclusions."""

from collections import Counter
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_south_band_northbound_terminal_space as previous

runner, core, grid = previous.runner, previous.core, previous.grid
DOC = runner.DOC.with_name("diagonal_terminal_space")
RUN = runner.RUN.with_name(DOC.name)
YAW = 3*math.pi/4
FRAME = np.array([[math.cos(YAW),math.sin(YAW)],[-math.sin(YAW),math.cos(YAW)]])
CELL_HALF = .125
RESET_BACK = 2.40
TERMINAL_BACK = 1.30
TERMINAL_SIDE = .18
BEYOND = 1.
FIELD_LOW = np.array([-9.,-10.])
FIELD_HIGH = np.array([9.,9.])


def bounds_for_field(lo, hi):
    center,half = (lo+hi)/2,(hi-lo)/2
    world_half = half@abs(FRAME)
    return center@FRAME-world_half,center@FRAME+world_half


def shape_reader(lo, hi, obstacles, audit):
    centers,halves = (lo+hi)/2,(hi-lo)/2
    world_center,world_half = centers@FRAME,halves@abs(FRAME)
    rects = [s for s in obstacles.values() if s["kind"]=="box"]
    cylinders = [s for s in obstacles.values() if s["kind"]=="cylinder"]
    assert len(rects)==10 and len(cylinders)==11
    assert all(s["quaternion"]==[1.,0.,0.,0.] for s in obstacles.values())
    rect_ctr,rect_half = (np.asarray([s[k][:2] for s in rects]) for k in ("position","size"))
    cylinder_ctr = np.asarray([s["position"][:2] for s in cylinders])
    cylinder_r = np.asarray([s["size"][0] for s in cylinders])
    if audit:
        corners = np.stack((lo,np.column_stack((lo[:,0],hi[:,1])),hi,
                            np.column_stack((hi[:,0],lo[:,1]))),axis=1)
        axes = np.vstack((np.eye(2),FRAME))
        rect_corners = rect_ctr[:,None,:]+rect_half[:,None,:]*[[-1,-1],[-1,1],[1,-1],[1,1]]
        obstacle_projection = rect_corners@axes.T
        body_projection = (corners@FRAME)@axes.T
        rect_lo,rect_hi = obstacle_projection.min(axis=1),obstacle_projection.max(axis=1)
        body_lo,body_hi = body_projection.min(axis=1),body_projection.max(axis=1)
    else:
        rect_local_half = rect_half@abs(FRAME).T

    def read(goal):
        local = (cylinder_ctr-goal)@FRAME.T
        outside = np.maximum(np.maximum(lo[:,None,:]-local,local-hi[:,None,:]),0.)
        if audit:
            cylinder_gap = np.hypot(outside[...,0],outside[...,1])-cylinder_r
            shift = goal@axes.T
            rectangle_gap = np.maximum(body_lo[:,None,:]+shift-rect_hi,rect_lo-body_hi[:,None,:]-shift)
        else:
            cylinder_gap = np.linalg.norm(outside,axis=-1)-cylinder_r
            world_delta = rect_ctr-goal-world_center[:,None,:]
            world_gap = abs(world_delta)-world_half[:,None,:]-rect_half
            local_gap = abs(world_delta@FRAME.T)-halves[:,None,:]-rect_local_half
            rectangle_gap = np.concatenate((world_gap,local_gap),axis=-1)
        return previous.sweep.lower(min(cylinder_gap.min(),rectangle_gap.max(axis=-1).min()))

    return read


def west_exclusion(source, guard, audit):
    assert source["flags"]==[0,0,0,0] and source["boundary"]=={"axis":"x","side":"west","limit_m":-9.}
    path = core.ROOT/source["path"]
    rows = np.fromfile(path,dtype="<f8").reshape(-1,20)
    assert len(rows)==source["physics"] and np.isfinite(rows).all()
    assert np.array_equal(rows[:,0],np.arange(1,len(rows)+1)) and not rows[:,16:].any()
    assert np.all(rows[:-1,2]>=-9.) and rows[-1,2]<-9.
    root = core.read(core.ROOT/source["root"])
    assert root["split"]=="training_only" and root["field_xy_m"]["lower"][0]==-9.
    points = np.vstack((root["start"],rows[:,2:4]))
    boxes = []
    for i in range(0,len(rows),100):
        guard()
        section = points[i:i+101]
        if audit:
            x,y = section.T
            boxes.append(((min(x),min(y)),(max(x),max(y))))
        else:
            boxes.append((section.min(axis=0),section.max(axis=0)))
    return boxes


def route_arrays(auth, guard, audit):
    begins,ends,edges,squared,boxes,starts = previous.archive.audit_sources(auth,guard,audit)
    other = [box for entry in auth["newest_telemetry"]+auth["new_telemetry"]
             for box in grid.telemetry_boxes(entry,guard,audit)]
    exclusion = [box for entry in auth["west_exclusions"] for box in west_exclusion(entry,guard,audit)]
    extra = other+exclusion
    return (begins,ends,edges,squared,np.concatenate((boxes,np.asarray(extra).transpose(1,0,2)),axis=1),
            np.asarray(starts),len(exclusion))


def solve(auth, role):
    status = core.read(RUN/"PROGRESS.json")
    assert os.getppid()==status["supervisor_pid"] and os.sched_getaffinity(0)=={auth["role_cpus"][role]}
    worker = RUN/role
    worker.mkdir()
    os.chdir(worker)
    guard = runner.front.make_guard(status["roles_deadline_epoch"]-4,audit=True)
    audit = role=="audit"
    atlas,topology,envelope,height = (core.read(core.ROOT/auth[k][role]) for k in
                                    ("geometry","topology","envelope","height_domain"))
    assert atlas["identity"]==topology["identity"]==envelope["identity"]==height["identity"]
    assert height["observed_domain_complete"]
    geoms = {row["id"]:row for row in topology["geometries"]}
    joints = {row["id"]:row for row in topology["joints"]}
    geometries = envelope["rows"]
    assert len(geometries)==len(geoms)==26
    tilt = np.array([previous.sweep.right.tilt_pad(geoms[row["id"]],joints,height["domain"]["tilt_deg_max"],audit)
                     for row in geometries])[:,None]
    cell = math.hypot(CELL_HALF,CELL_HALF)
    local_pad = cell+tilt
    lo = np.asarray([row["lower_m"] for row in geometries])-local_pad
    hi = np.asarray([row["upper_m"] for row in geometries])+local_pad
    lo = np.vstack((lo-[RESET_BACK,0.],lo-[TERMINAL_BACK,TERMINAL_SIDE]))
    hi = np.vstack((hi,hi+[BEYOND,TERMINAL_SIDE]))
    body_gap = shape_reader(lo,hi,atlas["obstacles"],audit)
    point_gap = shape_reader(np.full((1,2),-cell),np.full((1,2),cell),atlas["obstacles"],audit)
    reference_gap = shape_reader(np.array([[-RESET_BACK-cell,-cell]]),
                                 np.array([[BEYOND+cell,cell]]),atlas["obstacles"],audit)
    field_lo,field_hi = bounds_for_field(lo,hi)
    begins,ends,edges,squared,boxes,starts,exclusion_count = route_arrays(auth,guard,audit)
    assert sum(len(auth[k]) for k in ("prior_paths","extended_records","telemetry","newest_telemetry",
                                      "new_telemetry","west_exclusions"))==56
    goals = np.asarray([*auth["known_goals"],*(r["identity"]["goal_xy"] for r in auth["prior_paths"]+auth["extended_records"]),
                        *(core.read(core.ROOT/p)["goal"] for p in auth["closed_roots"])])
    jobs = previous.sweep.prior.eval_registry(auth)
    check_start = np.array([j["fullfield_start_pose"][:2] for j in jobs])
    check_goal = np.array([j["fullfield_goal_xy"] for j in jobs])
    phase_full = np.linspace(-RESET_BACK,0.,17)
    phase_critical = np.linspace(-RESET_BACK+.15,-.65,13)
    phases = np.unique(np.r_[phase_full,phase_critical])
    full_mask,critical_mask = np.isin(phases,phase_full),np.isin(phases,phase_critical)
    failures = Counter()
    rows,eligible = [],[]
    for x in np.linspace(-6.75,6.75,28):
        for y in np.linspace(-6.75,6.75,28):
            guard()
            goal = np.array([x,y])
            start = goal-RESET_BACK*FRAME[0]
            path = goal+phases[:,None]*FRAME[0]
            route = np.array([min(grid.tiles.segment_distances(q,begins,ends,edges,squared,audit).min(),
                                  grid.box_distance(q,boxes,audit)) for q in path])
            lower = previous.sweep.lower
            critical = lower(route[critical_mask].min()-cell-(phase_critical[1]-phase_critical[0])/2)
            overall = lower(route[full_mask].min()-cell-(phase_full[1]-phase_full[0])/2)
            start_gap = lower(previous.box_to_points(start,starts,audit).min())
            goal_gap = lower(previous.box_to_points(goal,goals,audit).min())
            eval_gap = lower(np.maximum(previous.box_to_points(start,check_start,audit),
                                        previous.box_to_points(goal,check_goal,audit)).min())
            field = lower(min((goal+field_lo-FIELD_LOW).min(),(FIELD_HIGH-goal-field_hi).min()))
            body,target,reference = body_gap(goal),point_gap(goal),reference_gap(goal)
            gates = dict(route=critical>=.65,field=field>=.30,body=body>0.,target=target>=.50,reference=reference>=.30,
                         lineage=min(start_gap,goal_gap)>=.65,evaluation=eval_gap>.65)
            failures.update(k for k,v in gates.items() if not v)
            coords = [float(x),float(y)]
            rows.append([*coords,critical,overall,field,body,target,reference,start_gap,goal_gap,eval_gap])
            if all(gates.values()):
                eligible.append(dict(goal=coords,start=start.round(8).tolist(),critical_m=critical,overall_m=overall,
                                     body_m=body,field_m=field))
    guard()
    eligible.sort(key=lambda row:(-row["overall_m"],-row["body_m"],-row["field_m"],row["goal"]))
    return dict(state="STAGE_DIAGONAL_TERMINAL_SPACE_AUDITED",cells=rows,qualified=eligible,
                columns=["x","y","critical_route_m","whole_route_m","field_m","body_m","goal_m",
                         "reference_m","start_role_m","goal_role_m","evaluation_joint_m"],
                field_envelope=[FIELD_LOW.tolist(),FIELD_HIGH.tolist()],heading_deg=135.,
                route_count=56,west_exclusion_boxes=exclusion_count,collision_geometries=len(geometries),
                evaluation_identities=len(jobs),failure_counts=dict(sorted(failures.items())),
                native_initializations=0,native=0,native_physics_steps=0,model_calls=0,
                sampling_calls=0,optimizer_steps=0,acceptance=0)


if __name__=="__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role=="supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            result = solve(auth, role)
            payload = json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n"
            assert len(payload.encode()) <= auth["max_file_bytes"], "RESULT_EXCEEDS_FILE_CAP"
            with (RUN / f"{role}_result.json").open("x") as stream:
                stream.write(payload)
