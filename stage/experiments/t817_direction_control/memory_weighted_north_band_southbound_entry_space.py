"""Update Stage north-band exclusions and evaluate one fixed inward entry template."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_west_middle_arc_bound_readback as bounds

previous = bounds.previous
runner, core = bounds.runner, bounds.core
grid = previous.archives
sweep = previous.sweep
DOC = runner.DOC.with_name("north_band_southbound_entry_space")
RUN = runner.RUN.with_name(DOC.name)
LOWER, UPPER = np.array([-7.,-7.]), np.array([7.,9.])


def update_band(original, boxes, guard, audit):
    assert len(original["cells"])==224
    updated, available = [], []
    for x,y,_,_,route,obstacle,boundary in original["cells"]:
        guard()
        center=(np.array([x,y])+.5)*.5-7.
        recent=grid.tiles.lower(grid.box_distance(center,boxes,audit))
        lower=min(route,recent)
        updated.append([x,y,route,recent,lower,obstacle,boundary])
        if lower>=.80 and min(obstacle,boundary)>=.45:
            available.append((x,y))
    return updated,available


def start_and_goal(center, records):
    return sweep.lower(min(math.hypot(*(max(abs(center[j]-r[j])-previous.HALF,0.)
                                      for j in (0,1))) for r in records))


def terminal_boxes(env, top, height, end, audit):
    geoms={r["id"]:r for r in top["geometries"]}
    joints={r["id"]:r for r in top["joints"]}
    ids,low,high=[],[],[]
    for row in env["rows"]:
        i=row["id"]
        lo,hi=row["lower_m"],row["upper_m"]
        tilt=sweep.right.tilt_pad(geoms[i],joints,height["domain"]["tilt_deg_max"],audit)
        pad=tilt+previous.HALF
        ids.append(i)
        low.append(end+np.array([lo[1],-hi[0]-3.])-pad)
        high.append(end+np.array([hi[1],-lo[0]])+pad)
    return np.array(ids),np.array(low),np.array(high)


def solve(auth,role):
    status=core.read(RUN/"PROGRESS.json")
    assert os.getppid()==status["supervisor_pid"] and os.sched_getaffinity(0)=={auth["role_cpus"][role]}
    worker=RUN/role
    worker.mkdir()
    os.chdir(worker)
    guard=runner.front.make_guard(status["roles_deadline_epoch"]-4,audit=True)
    audit=role=="audit"
    atlas,top,env,height,turn_data,original=(core.read(core.ROOT/auth[k][role]) for k in
        ("geometry","topology","envelope","height_domain","turn_shape","original_north_band"))
    turn=turn_data["shape"]
    assert atlas["identity"]==top["identity"]==env["identity"]==height["identity"]
    assert atlas["identity"]["scene_sha256"]==turn["scene_sha256"]
    obstacles=atlas["obstacles"]
    assert len(obstacles)==21
    radius,offset=2.4,turn["rear_to_target_reference_m"]
    assert radius>=turn["commanded_rear_turn_radius_m"]
    angle=previous.ANGLE
    yaw=-math.pi/2+angle
    curve_span=np.linspace(0.,angle,33)
    curve=previous.witness.arc(np.zeros(2),yaw,curve_span,radius,offset,audit)
    arc_ref=math.hypot(radius,offset)
    ids,lo,hi=bounds.per_pose_boxes(curve,yaw-curve_span,env,top,height,arc_ref,audit)
    body_ids,direct_lo,direct_hi=terminal_boxes(env,top,height,curve[-1],audit)
    lo=np.concatenate((lo,direct_lo))-.01
    hi=np.concatenate((hi,direct_hi))+.01
    ids=np.concatenate((ids,body_ids))
    tail=curve[-1]-np.column_stack((np.zeros(33),np.linspace(0.,2.,33)))
    path=np.vstack((curve,tail[1:]))
    goal=tail[-1]
    pad=math.hypot(previous.HALF,previous.HALF)+max(arc_ref*angle/64,2./64)

    recent=[]
    for record in auth["additional_telemetry"]:
        recent.extend(grid.telemetry_boxes(record,guard,audit))
    assert len(auth["additional_telemetry"])==6
    recent_boxes=np.asarray(recent).transpose(1,0,2)
    updated,available=update_band(original,recent_boxes,guard,audit)
    a,b,edges,length2,old_boxes,starts=previous.audit_sources(auth,guard,audit)
    boxes=np.concatenate((old_boxes,recent_boxes),axis=1)
    goals=auth["historical_goals"]
    assert len(auth["telemetry"])==4 and len(auth["prior_paths"])+len(auth["extended_records"])==42
    results=[]
    for x in range(2,26):
        for y in (28,29):
            guard()
            p=(np.array([x,y])+.5)*.5-7.
            shifted_lo,shifted_hi=lo+p,hi+p
            field=sweep.lower(min((shifted_lo-LOWER).min(),(UPPER-shifted_hi).min()))
            minimum,start_gap,goal_gap=(
                sweep.lower(min(min(float(grid.tiles.segment_distances(q,a,b,edges,length2,audit).min()),
                                    grid.box_distance(q,boxes,audit)) for q in path+p)-pad),
                start_and_goal(p,starts),start_and_goal(p+goal,goals))
            body_gap,name,geom=bounds.obstacle_gap(shifted_lo,shifted_hi,ids,obstacles,audit)
            target=p+goal
            target_gap=sweep.lower(min(min(sweep.scalar_gap(target-previous.HALF,target+previous.HALF,n,s)
                                              if audit else sweep.vector_gaps((target-previous.HALF)[None],
                                                                           (target+previous.HALF)[None],s)[0]
                                              for n,s in obstacles.items()),
                                       (target-previous.HALF-LOWER).min(),
                                       (UPPER-target-previous.HALF).min()))
            gates=dict(route=minimum>=.65,lineage=min(start_gap,goal_gap)>=.65,
                       field=field>=.30,body=body_gap>0.,target=target_gap>=.50)
            results.append(dict(cell=[x,y],route_lower_m=minimum,start_lower_m=start_gap,goal_lower_m=goal_gap,
                                field_lower_m=field,body_lower_m=body_gap,limiting_body=[name,geom],
                                target_clearance_lower_m=target_gap,gates=gates,qualified=all(gates.values())))
    guard()
    return dict(state="STAGE_NORTH_BAND_SOUTHBOUND_ENTRY_SPACE_AUDITED",
                updated_band=updated,reference_count=len(available),outside_north=sum(y>=28 for _,y in available),
                reference_regions=grid.tiles.regions(available),template_shift_m=np.round(goal,8).tolist(),
                entry_results=results,qualified_entry_cells=[r["cell"] for r in results if r["qualified"]],
                native_initializations=0,native=0,native_physics_steps=0,model_calls=0,sampling_calls=0,
                optimizer_steps=0,acceptance=0)


if __name__=="__main__":
    auth=core.read(DOC/"AUTHORIZATION.json")
    role,=sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role=="supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN/f"{role}_result.json",solve(auth,role))
