"""Attribute one archived north-wall lidar jump to a first surface when supported."""

import argparse
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_fork as core
from memory_weighted_fixed_intervention_evidence import load_record,shared_prefix
from memory_weighted_hold_guard import make_guard
from memory_weighted_north_suffix_path_alignment_resource_recovery import supervise_role


DOC=core.DOC/"north_suffix_ray_transition"
RUN=core.BASE_RUN/DOC.name
SUPERVISOR=core.supervisor
ANGLES=np.linspace(-.75*math.pi,.75*math.pi,48,dtype=np.float32)
MAX_RANGE=6.
FORK=55


def ray_box(origin,direction,center,size):
    entry,exit_=-math.inf,math.inf
    for point,velocity,c,h in zip(origin,direction,center,size,strict=True):
        low,high=c-h,c+h
        if abs(velocity)<1e-14:
            if not low<=point<=high:
                return -1.
        else:
            first,second=sorted(((low-point)/velocity,(high-point)/velocity))
            entry,exit_=max(first,entry),min(second,exit_)
            if exit_<entry:
                return -1.
    if exit_<0.:
        return -1.
    return entry if entry>=0. else exit_


def ray_cylinder(origin,direction,center,size):
    if abs(origin[2]-center[2])>size[1]:
        return -1.
    x,y=(float(c-p) for c,p in zip(center[:2],origin[:2],strict=True))
    dx,dy=direction[:2]
    ahead=x*dx+y*dy
    disc=size[0]**2-(x*dy-y*dx)**2
    if disc<0.:
        return -1.
    half=math.sqrt(disc)
    return next((float(d) for d in (ahead-half,ahead+half) if d>=0.),-1.)


def ray_row(archive,i,ray,obstacles,audit,engine):
    p=archive["poses"][i]
    x,y,yaw=map(float,p[:3])
    angle=yaw+float(ANGLES[ray])
    origin=np.array([x+.48*math.cos(yaw),y+.48*math.sin(yaw),.36])
    direction=np.array([math.cos(angle),math.sin(angle),0.])
    distances=[]
    for name,shape in obstacles.items():
        assert shape["quaternion"]==[1.,0.,0.,0.]
        c,s=np.asarray(shape["position"]),np.asarray(shape["size"])
        if audit:
            fn=ray_box if shape["kind"]=="box" else ray_cylinder
            distance=fn(origin,direction,c,s)
        else:
            kind=engine.mjtGeom.mjGEOM_BOX if shape["kind"]=="box" else engine.mjtGeom.mjGEOM_CYLINDER
            distance=float(engine.mju_rayGeom(c,np.eye(3).ravel(),s,origin,direction,kind))
        if 0.<=distance<MAX_RANGE:
            distances.append((distance,name))
    predicted,geom=min(distances,default=(MAX_RANGE,"RANGE_LIMIT"))
    observed=MAX_RANGE*float(archive["states"][i,ray])
    consistent=abs(observed-predicted)<=2e-6
    boundary=ray_box(origin,direction,np.array([0.,0.,.36]),np.array([7.,7.,1.]))
    return dict(physics=100*i,decision=i,ray=ray,relative_bearing_deg=round(math.degrees(float(ANGLES[ray])),8),
                origin_m=origin.round(9).tolist(),heading_deg=round(math.degrees(angle),9),
                measured_m=round(observed,8),predicted_m=round(predicted,8),predicted_surface=geom,
                verified_surface=geom if consistent else None,residual_m=round(observed-predicted,8),
                field_limit_ray_m=round(boundary,8),actual_command=archive["actions"][i].tolist())


def solve(auth,role,isolated):
    started=time.monotonic()
    audit=role=="audit"
    if audit:
        engine=None
    else:
        import mujoco as engine
    guard=make_guard(min(auth["stop_epoch"],time.time()+auth[f"{role}_limit_s"])-5,audit=True)
    ledger=core.read(core.ROOT/auth["ledger"][role])
    history=core.read(core.ROOT/auth["short_window"][role])
    atlas=core.read(core.ROOT/auth["atlas"][role])
    assert atlas["identity"]["scene_sha256"]==auth["scene_sha256"] and len(atlas["obstacles"])==21
    a,*others=(load_record(item) for item in auth["raw"])
    assert all(record["scene"].item()==auth["scene_sha256"] for record in (a,*others))
    assert shared_prefix((a,*others),55,5500,"hold_hash",audit)==ledger["records"][2]["prefix"]
    results=[]
    for other,expected,weight in zip(others,history["tracks"][1:],(0.,.5),strict=True):
        guard()
        diff=np.abs(a["states"][FORK+8,:48].astype(np.float64)-other["states"][FORK+8,:48])
        if audit:
            ray=max(range(len(diff)),key=lambda idx:float(diff[idx]))
        else:
            ray=int(np.argmax(diff))
        assert expected["weight"]==weight
        assert abs(diff[ray]*MAX_RANGE-expected["rows"][8]["max_lidar_gap_m"])<1e-8
        rows=[]
        for i in range(FORK,FORK+10):
            guard()
            left=ray_row(a,i,ray,atlas["obstacles"],audit,engine)
            right=ray_row(other,i,ray,atlas["obstacles"],audit,engine)
            gap=round(abs(right["measured_m"]-left["measured_m"]),8)
            rows.append(dict(relative_decision=i-FORK,baseline=left,intervention=right,
                             absolute_range_gap_m=gap,command_gap=max(abs(x-y) for x,y in
                                                zip(left["actual_command"],right["actual_command"],strict=True))))
        transition=next((row for row in rows if row["absolute_range_gap_m"]>1.),None)
        results.append(dict(weight=weight,max_ray_at_offset_eight=ray,first_gap_over_1m=transition,rows=rows,
                            confirmed=sum(row[side]["verified_surface"] is not None
                                          for row in rows for side in ("baseline","intervention"))))
    guard()
    return dict(state="NORTH_SUFFIX_RAY_TRANSITION_AUDITED",comparisons=results,
                original_outcomes=dict(arrival=0,collision=3,timeout=0,boundary=0,missing=0),
                native=0,native_initializations=0,native_physics_steps=0,model_calls=0,
                sampling_calls=0,optimizer_steps=0,acceptance=0,elapsed_seconds=time.monotonic()-started,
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
