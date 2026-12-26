"""Screen one surveyed east-cylinder westbound root with a fixed southward arc witness."""

import argparse
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_fork as core
from memory_weighted_cylinder_goal_direction_contrast import projection
from memory_weighted_center_gap_identity import clearance
from memory_weighted_hold_guard import make_guard
from memory_weighted_north_suffix_path_alignment_resource_recovery import supervise_role
from memory_weighted_northwest_lineage_screen import lower_bound
from memory_weighted_northwest_lineage_screen_recovery import scalar_clearance
from memory_weighted_remaining_endpoint_role_audit import eval_registry,match_role
from memory_weighted_south_rect_rear_lineage import route
from memory_weighted_west_flank_path_separation import distances
from memory_weighted_wide_southeast_short_approach import envelope_clearance,first_returns


DOC=core.DOC/"east_cylinder_one_side_bypass"
RUN=core.BASE_RUN/DOC.name
SUPERVISOR=core.supervisor
ARC_SEGMENTS=32
STRAIGHT_SEGMENTS=8
LATERAL=.55
BODY_LO=np.array([-.43,-.25])
BODY_HI=np.array([.60,.25])


def arc_witness(root,vehicle,audit):
    start=np.asarray(root["start"])
    goal=np.asarray(root["goal"])
    radius=vehicle["commanded_rear_turn_radius_m"]
    offset=vehicle["rear_to_target_reference_m"]
    assert radius>0. and offset==.30
    assert root["start_yaw_rad"]==math.pi and start[1]==goal[1] and start[0]>goal[0]
    theta=math.acos(1.-LATERAL/(2*radius))
    runout=float(start[0]-goal[0])-4*radius*math.sin(theta)
    assert runout>=0.
    axle=np.asarray([-offset,0.])
    heading=0.
    local=[(axle.copy(),heading)]
    for n,sign in enumerate((1,-1,0,-1,1)):
        steps=ARC_SEGMENTS if sign else STRAIGHT_SEGMENTS
        for i in range(1,steps+1):
            delta=sign*theta*i/steps
            if not sign:
                step=np.array([runout*i/steps,0.])
            elif audit:
                middle=heading+delta/2.
                chord=2*radius*math.sin(abs(delta)/2.)
                step=chord*np.array([math.cos(middle),math.sin(middle)])
            else:
                step=sign*radius*np.array([math.sin(heading+delta)-math.sin(heading),
                                           math.cos(heading)-math.cos(heading+delta)])
            local.append((axle+step,heading+delta))
        axle,heading=local[-1]
    points=np.array([start-rear-offset*np.array([math.cos(yaw),math.sin(yaw)]) for rear,yaw in local])
    yaws=np.array([math.pi+yaw for _,yaw in local])
    np.testing.assert_allclose(points[[0,-1]],[start,goal],atol=1e-10,rtol=0.)
    assert len(points)==4*ARC_SEGMENTS+STRAIGHT_SEGMENTS+1
    pad=max(math.hypot(radius,offset)*theta/ARC_SEGMENTS,runout/STRAIGHT_SEGMENTS)/2.
    radius_body=float(np.linalg.norm(np.maximum(-BODY_LO,BODY_HI)))
    body_pad=pad+radius_body*theta/(2.*ARC_SEGMENTS)
    return points,yaws,pad,body_pad,runout


def template_clearances(points,yaws,obstacles,body_pad,guard,audit):
    gaps={key:math.inf for key in (*obstacles,"arena_boundary")}
    corners=np.array([[BODY_LO[0],BODY_LO[1]],[BODY_LO[0],BODY_HI[1]],
                      [BODY_HI[0],BODY_LO[1]],[BODY_HI[0],BODY_HI[1]]])
    for point,yaw in zip(points,yaws,strict=True):
        guard()
        c,s=math.cos(yaw),math.sin(yaw)
        rotation=np.asarray([[c,-s],[s,c]])
        if audit:
            world=np.array([[point[0]+c*x-s*y,point[1]+s*x+c*y] for x,y in corners])
        else:
            world=corners @ rotation.T+point
        lo,hi=world.min(axis=0),world.max(axis=0)
        gaps["arena_boundary"]=min(gaps["arena_boundary"],min(float((lo+7).min()),float((7-hi).min())))
        for name,obj in obstacles.items():
            if obj["kind"]=="cylinder":
                center=(np.asarray(obj["position"][:2])-point)@rotation
                local=np.maximum(np.maximum(BODY_LO-center,center-BODY_HI),0.)
                gap=math.hypot(*local)-obj["size"][0]
            else:
                gap=envelope_clearance(lo,hi,obj,audit)
            gaps[name]=min(float(gap),gaps[name])
    return {name:round(gap-body_pad,8) for name,gap in gaps.items()}


def solve(auth,role,isolated):
    started=time.monotonic()
    audit=role=="audit"
    guard=make_guard(min(auth["stop_epoch"],time.time()+auth[f"{role}_limit_s"])-5,audit=True)
    root=core.read(DOC/"ROOT.json")
    atlas=core.read(core.ROOT/auth["geometry"][role])
    assert atlas["identity"]["scene_sha256"]==auth["scene_sha256"]
    obstacles=atlas["obstacles"]
    cylinder,w=obstacles[root["cylinder"]],obstacles[root["north_wall"]]
    assert abs(cylinder["position"][1]-root["start"][1])<=2e-7
    returns,count=first_returns(root["start"],obstacles,root["cylinder"],audit)
    ahead_c=projection((*root["start"],math.pi),cylinder["position"],cylinder["size"][0],audit)
    ahead_g=projection((*root["start"],math.pi),root["goal"],.20,audit)
    point_gap=scalar_clearance if audit else clearance
    goal_gap=min(point_gap(root["goal"],{name:obj}) for name,obj in obstacles.items())
    points,yaws,pad,body_pad,runout=arc_witness(root,auth["vehicle"],audit)
    reference=min(min(point_gap(p,{name:obj}) for name,obj in obstacles.items()) for p in points)-pad
    template=template_clearances(points,yaws,obstacles,body_pad,guard,audit)
    critical=points[ARC_SEGMENTS:3*ARC_SEGMENTS+STRAIGHT_SEGMENTS+1]
    roles=core.read(core.ROOT/auth["role_source"][role])["checked"]
    allowed={row["root"] for row in roles if row["role"]=="clear_in_fixed_scope"}
    allowed.add("train_wide_southeast_rect9_westbound")
    jobs=eval_registry(auth)
    eval_match=match_role(root,{"integration_sha256":"pending_zero_step"},jobs,.65,audit)
    gaps,starts,goals=[],[],[]
    for item in auth["prior_paths"]:
        guard()
        assert item["root"] in allowed or item.get("format")=="t792"
        trace=route(item,audit)
        starts.append(trace[0])
        goals.append(item["identity"]["goal_xy"])
        gap=float(distances(critical,trace,guard,audit).min())-pad
        gaps.append(dict(root=item["root"],arm=item["weight"],lower_m=round(gap,8)))
    start_gap=min(math.dist(root["start"],p) for p in starts)
    goal_lineage_gap=min(math.dist(root["goal"],p) for p in goals)
    gates=dict(role=not eval_match["exact"] and not eval_match["joint_near"],
               lineage=min(start_gap,goal_lineage_gap)>=.65,route=min(g["lower_m"] for g in gaps)>=.65,
               static_goal=goal_gap>=.50,reference=reference>=.30,body=min(template.values())>0.,
               return_visible=bool(returns and .80<=returns["distance_m"]<=1.10),
               cylinder_first=ahead_c["entry_m"] is not None and ahead_g["entry_m"] is not None and
               ahead_c["entry_m"]<ahead_g["entry_m"])
    guard()
    return dict(state="EAST_CYLINDER_SOUTH_SIDE_STATIC_SCREEN",root=root["id"],gates=gates,
                static_qualified=all(gates.values()),scene_sha256=auth["scene_sha256"],first_return=returns,
                confirmed_rays=count,north_slot_m=round(w["position"][1]-w["size"][1]-
                                                       cylinder["position"][1]-cylinder["size"][0],8),
                goal_clearance_m=round(goal_gap,8),reference_lower_m=round(reference,8),
                body_lower_m=template,cylinder_ray=ahead_c,goal_ray=ahead_g,straight_length_m=round(runout,8),
                maximum_body_padding_m=round(body_pad,8),start_lineage_m=round(start_gap,8),
                goal_lineage_m=round(goal_lineage_gap,8),separation=gaps,evaluation_metadata=eval_match,
                native=0,native_initializations=0,native_physics_steps=0,model_calls=0,sampling_calls=0,
                optimizer_steps=0,acceptance=0,elapsed_seconds=time.monotonic()-started,
                isolation_sampled_seconds=isolated)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise",action="store_true")
    modes.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    auth=core.read(DOC/"AUTHORIZATION.json")
    SUPERVISOR.DOC,SUPERVISOR.RUN,SUPERVISOR.ENTRY=DOC,RUN,Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE=auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP=True
        with patch.object(SUPERVISOR,"run_once",supervise_role):
            SUPERVISOR.main()
    else:
        role="audit" if args.audit else "main"
        progress=core.read(RUN/"PROGRESS.json")
        gate=progress["role_isolation"][role]
        assert progress["supervisor_pid"]==os.getppid()
        assert gate["sampled_seconds"]>=30 and auth["start_epoch"]<=gate["end_epoch"]<auth["stop_epoch"]
        isolated=gate["sampled_seconds"]
        if any(SUPERVISOR.overlapping_pids().values()):
            isolated=SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
        core.write(RUN/f"{role}_result.json",solve(auth,role,isolated))
