"""Compare goal and cylinder intersections along the measured heading in four archives."""

import argparse
from collections import Counter
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_fork as core
from memory_weighted_center_gap_collision_trace import read_record
from memory_weighted_hold_guard import make_guard
from memory_weighted_north_suffix_path_alignment_resource_recovery import supervise_role
from memory_weighted_southwest_cylinder_control_window import read_arm
from memory_weighted_southwest_cylinder_identity import cylinder_returns


DOC=core.DOC/"cylinder_goal_direction_contrast"
RUN=core.BASE_RUN/DOC.name
SUPERVISOR=core.supervisor
BANDS=((.45,.55),(.30,.40))


def projection(pose, center, radius, audit):
    x,y,yaw=map(float,pose[:3])
    dx,dy=float(center[0])-x,float(center[1])-y
    c,s=math.cos(yaw),math.sin(yaw)
    side=-s*dx+c*dy
    along=c*dx+s*dy
    if audit:
        r2=dx**2+dy**2-radius**2
        disc=along**2-r2
    else:
        r2=dx**2+dy**2-radius**2
        along=float(np.dot([c,s],[dx,dy]))
        side=float(np.dot([-s,c],[dx,dy]))
        disc=radius**2-side**2
    entry=None
    if r2<=0.:
        entry=0.
    elif disc>=0. and along>=0.:
        entry=round(max(0.,along-math.sqrt(disc)),8)
    return dict(lateral_m=round(side,8),lateral_margin_m=round(abs(side)-radius,8),entry_m=entry)


def ordering(goal, cylinder):
    a,b=goal["entry_m"],cylinder["entry_m"]
    if a is None:
        return "NEITHER" if b is None else "CYLINDER_ONLY"
    if b is None:
        return "GOAL_ONLY"
    return "GOAL_FIRST" if a<b else "CYLINDER_FIRST" if b<a else "TIE"


def analyze(arm, obstacle, guard, audit):
    before=np.r_[0,np.cumsum(arm["native_counts"],dtype=np.int64)[:-1]]
    rows=[]
    for i,(pose,packet) in enumerate(zip(arm["poses"],arm["states"],strict=True)):
        guard()
        hits=cylinder_returns(packet,pose,obstacle,(-45.,45.),audit)
        hit=min(hits,key=lambda item:(float(packet[item["ray"]]),item["ray"]),default=None)
        if hit is None:
            continue
        value=6.*float(packet[hit["ray"]])
        band=next((j for j,(a,b) in enumerate(BANDS) if a<=value<=b),None)
        if band is None:
            continue
        goal=projection(pose,arm["goal"],.20,audit)
        cylinder=projection(pose,obstacle["position"],obstacle["size"][0],audit)
        rows.append(dict(band=band,decision=i,physics=int(before[i]),return_m=round(value,8),
                         bearing_deg=hit["bearing_deg"],action=arm["actions"][i].tolist(),
                         order=ordering(goal,cylinder),goal=goal,cylinder=cylinder))
    summaries=[]
    for j,band in enumerate(BANDS):
        selected=[row for row in rows if row["band"]==j]
        counts=Counter(row["order"] for row in selected)
        extents={}
        if selected:
            for label in ("goal","cylinder"):
                values=[row[label]["lateral_margin_m"] for row in selected]
                extents[label]=[min(values),max(values)]
        summaries.append(dict(band_m=band,count=len(selected),orders=dict(sorted(counts.items())),
                              lateral_margin_ranges_m=extents))
    return summaries,rows


def solve(auth,role,isolated):
    started=time.monotonic()
    audit=role=="audit"
    guard=make_guard(min(auth["stop_epoch"],time.time()+auth[f"{role}_limit_s"])-5,audit=True)
    geometry=core.read(core.ROOT/auth["atlas"][role])
    base=geometry["obstacles"]["real_circle_obs_9"]
    results=[]
    for item in auth["blocks"]:
        d=core.DOC/item["label"]
        r=core.BASE_RUN/item["label"]
        members={row["path"]:row["sha256"] for row in core.read(d/"RESTORE_INDEX.json")["members"]}
        report=core.read(r/f"{role}_result.json")
        reset,=core.read(r/"RESET_CHECKS.json")["resets"]
        assert reset["scene_sha256"]==item["scene_sha256"]
        obstacle=dict(base,position=[*item["cylinder_xy"],base["position"][2]])
        for weight,ep in enumerate(report["row"]["endpoints"]):
            guard()
            name=report["row"]["root"]
            path=str((r/f"{name}_{weight}.npz").relative_to(core.ROOT))
            assert members[path]==ep["file_sha256"]
            params=dict(path=path,sha256=ep["file_sha256"],physics=ep["physics"])
            if item["safe"]:
                assert ep["safe"]
                arm=read_arm(dict(params,weight=weight),reset)
            else:
                assert ep["contact"] and not ep["safe"]
                arm=read_record(dict(params,arm=weight),reset)
            windows,rows=analyze(arm,obstacle,guard,audit)
            prefer="GOAL" if item["safe"] else "CYLINDER"
            matches=[all(key.startswith(prefer) for key in w["orders"]) and w["count"]>0 for w in windows]
            results.append(dict(family=report["row"]["family"],arm=weight,windows=windows,rows=rows,
                                expected_order_pass=matches,terminal="arrival" if item["safe"] else "collision"))
    assert len(results)==4
    guard()
    return dict(state="CYLINDER_GOAL_DIRECTION_CONTRAST_AUDITED",tracks=results,
                primary_pass=all(r["expected_order_pass"][0] for r in results),
                secondary_pass=all(r["expected_order_pass"][1] for r in results),
                original_outcomes=dict(arrival=2,collision=2,timeout=0,boundary=0,missing=0),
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
