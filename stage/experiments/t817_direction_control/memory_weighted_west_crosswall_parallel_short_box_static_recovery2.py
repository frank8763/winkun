"""Static qualification for one west crosswall dual-box entry."""

import os
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

import memory_weighted_northeast_eastbound_terminal_space_preparation as space
import memory_weighted_parallel_stage_pause as pause
from memory_weighted_southwest_eastbound_terminal_space import lower, scalar_gap, vector_gaps

runner, core = space.runner, space.core
DOC = runner.DOC.with_name("west_crosswall_parallel_short_box_static_recovery2")
RUN = runner.RUN.with_name(DOC.name)
START=np.array([-7.2850000596,-1.35])
GOAL=np.array([-3.5850000596,-1.35])
BOXES=("real_rect_obs_4","real_rect_obs_5")
SHAPES={BOXES[0]: dict(position=[-2.299000012,1.911], kind="box"),
        BOXES[1]: dict(position=[-2.299000012,-1.911], kind="box")}


def solve(auth, role):
    status=core.read(RUN/"PROGRESS.json")
    assert os.getppid()==status["supervisor_pid"] and os.sched_getaffinity(0)=={auth["role_cpus"][role]}
    work=RUN/role; work.mkdir(); os.chdir(work)
    guard=runner.front.make_guard(status["roles_deadline_epoch"]-4,audit=True)
    audit=role=="audit"
    boxes,starts,goals,body_lo,body_hi=space.geometry(auth,role,guard,audit)
    assert len(boxes) <= 20000 and len(body_lo)==len(body_hi)==26
    atlas=core.read(core.ROOT/auth["geometry"][role])["obstacles"]
    assert len(atlas)==21
    obstacles={k:dict(v) for k,v in atlas.items()}
    for name,move in SHAPES.items():
        src=atlas[name]
        assert src["kind"]=="box" and src["quaternion"]==[1.,0.,0.,0.]
        obstacles[name]=dict(src,position=[*move["position"],src["position"][2]])
    terminal_start=GOAL-np.array([1.30,.18]); overrun=GOAL+np.array([1.,.18])
    swept_lo=np.vstack((body_lo+START,body_lo+terminal_start))
    swept_hi=np.vstack((body_hi+GOAL,body_hi+overrun))
    route=lower(space.prior.rect_gap(START+np.array([.65,0.]),GOAL-np.array([.15,0.]),boxes,audit))
    full=lower(space.prior.rect_gap(START,GOAL,boxes,audit))
    start_gap=lower(space.prior.rect_gap(START,START,starts,audit))
    goal_gap=lower(space.prior.rect_gap(GOAL,GOAL,goals,audit))
    geometry={}
    for name,shape in obstacles.items():
        if audit:
            corridor=min(scalar_gap(a,b,name,shape) for a,b in zip(swept_lo,swept_hi,strict=True))
            reference=scalar_gap(START,GOAL+np.array([1.,0.]),name,shape)
            target=scalar_gap(GOAL,GOAL,name,shape)
        else:
            corridor=float(vector_gaps(swept_lo,swept_hi,shape).min())
            reference=float(vector_gaps(START[None],(GOAL+np.array([1.,0.]))[None],shape)[0])
            target=float(vector_gaps(GOAL[None],GOAL[None],shape)[0])
        geometry[name]=dict(corridor=lower(corridor),reference=lower(reference),target=lower(target))
    field=lower(min((swept_lo-np.asarray(auth["field_box"][0])).min(),(np.asarray(auth["field_box"][1])-swept_hi).min()))
    frame={"poses":np.column_stack((START+np.array([[0,0],[.15,0],[.30,0],[.45,0],[1.75,0],[2.05,0]]),np.zeros(6)))}
    frame["states"]=np.zeros((6,120)); frame["actions"]=np.zeros((6,2))
    import memory_weighted_north_suffix_ray_transition as rays
    engine=None if audit else __import__("mujoco")
    echoes=[]
    for i in range(6):
        guard()
        rows=[rays.ray_row(frame,i,j,obstacles,audit,engine) for j in range(48)]
        per={}
        for name,side in zip(BOXES,(1,-1),strict=True):
            hit=[(r["predicted_m"],r["ray"]) for r in rows if r["predicted_surface"]==name and 15<=side*r["relative_bearing_deg"]<=80 and r["predicted_m"]<=2.20]
            per[name]=min(hit) if hit else None
        echoes.append(dict(progress_m=[0,.15,.3,.45,1.75,2.05][i],first=per))
    early=all(echoes[0]["first"][n] is not None and sum(e["first"][n] is not None for e in echoes[:4])>=3 for n in BOXES)
    late=all(echoes[i]["first"][n] is None for i in (4,5) for n in BOXES)
    gates=dict(route=route>=.65,full=full>=.65,start=start_gap>=.65,goal=goal_gap>=.65,field=field>=.30,
               body=min(v["corridor"] for v in geometry.values())>0,reference=min(v["reference"] for v in geometry.values())>=.30,
               target=min(v["target"] for v in geometry.values())>=.50,early=early,late=late)
    guard()
    return dict(state="STAGE_WEST_CROSSWALL_PARALLEL_SHORT_BOX_STATIC_AUDITED",start=START.tolist(),goal=GOAL.tolist(),boxes=SHAPES,
                route_m=route,full_route_m=full,start_gap_m=start_gap,goal_gap_m=goal_gap,field_m=field,geometry=geometry,
                echoes=echoes,gates=gates,static_qualified=all(gates.values()),new_root=False,native_initializations=0,native=0,native_physics_steps=0,model_calls=0,optimizer_steps=0,sampling_calls=0,acceptance=0)

if __name__=="__main__":
    auth=core.read(DOC/"AUTHORIZATION.json"); role,=sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role=="supervise":
            with pause.pause_on_overlap(runner,RUN): runner.supervise(auth)
        else: core.write(RUN/f"{role}_result.json",solve(auth,role))
