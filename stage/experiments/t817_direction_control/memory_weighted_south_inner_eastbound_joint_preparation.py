"""Certify an eastbound translation region for one early box and cylinder layout."""

from copy import deepcopy
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_north_apron_opposed_post_wall as apron
import memory_weighted_northeast_eastbound_terminal_space_preparation as space
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core = space.runner, space.core
DOC = runner.DOC.with_name("south_inner_eastbound_joint_preparation")
RUN = runner.RUN.with_name(DOC.name)
ORIGIN = np.array([-2., -7.75])
SIZE = (35, 11)
CELL = .25
PROBES = (.0, .15, .30, .45, 1.75, 2.05)
SHIFTS = {"real_rect_obs_8": (0.498617, 1.45), "real_circle_obs_8": (1.068617, -1.45)}


def detect(lo, hi, local, fixed, guard, audit):
    start = (lo+hi)/2
    obstacles = dict(fixed)
    for name, shape in local.items():
        x,y,z = shape["position"]
        obstacles[name] = dict(shape, position=[x+start[0],y+start[1],z])
    packet_positions = start+np.column_stack((PROBES,np.zeros(len(PROBES))))
    echoes = apron.slots.first_returns(packet_positions, 0., obstacles,
                                      {name: int(np.sign(y)) for name,(_,y) in SHIFTS.items()}, guard, audit)
    passed = (all(echoes[0][name] is not None and sum(row[name] is not None for row in echoes[:4]) >= 3
                  for name in local) and all(value is None for row in echoes[4:] for value in row.values()))
    return passed, echoes


def solve(auth, role):
    status = core.read(RUN/"PROGRESS.json")
    assert os.getppid()==status["supervisor_pid"] and os.sched_getaffinity(0)=={auth["role_cpus"][role]}
    work = RUN/role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(status["roles_deadline_epoch"]-4, audit=True)
    audit = role=="audit"
    assert auth["goal_origin"]==ORIGIN.tolist() and auth["grid_shape"]==list(SIZE) and auth["cell_m"]==CELL
    assert auth["shape_shifts"]=={name:list(shift) for name,shift in SHIFTS.items()}
    boxes, starts, goals, east_lo, east_hi = space.geometry(auth, role, guard, audit)
    closed = core.read(core.ROOT/auth["new_closed_root"])
    assert closed["split"]=="training_only"
    starts = np.concatenate((starts,[[closed["start"],closed["start"]]]))
    goals = np.concatenate((goals,[[closed["goal"],closed["goal"]]]))

    atlas = core.read(core.ROOT/auth["geometry"][role])["obstacles"]
    fixed = {key:value for key,value in atlas.items() if key not in SHIFTS}
    local = {key:deepcopy(atlas[key]) for key in SHIFTS}
    assert len(fixed)==19 and len(east_lo)==26
    for key,shape in local.items():
        shape["position"][:2] = SHIFTS[key]
        assert shape["quaternion"]==[1.,0.,0.,0.]
    span = auth["span_m"]
    assert span==3.7
    tail = float((east_lo+np.array([span-1.3,-.18]))[:,0].min())
    release = min(tail-shape["position"][0]-shape["size"][0] for shape in local.values())
    local_lo = np.vstack((east_lo,east_lo+[span-1.3,-.18]))
    local_hi = np.vstack((east_hi+[span,0.],east_hi+[span+1.,.18]))
    lower = space.prior.access.screen.prior.lower
    local_clearance = apron.straight.gap(local_lo,local_hi,local,audit)
    assert release>0. and local_clearance>0.
    # Report shape/world separation conservatively using rectangular outer bounds.
    centers = np.asarray([shape["position"][:2] for shape in local.values()])
    extent = np.asarray([shape["size"][:2] if shape["kind"]=="box" else [shape["size"][0]]*2
                         for shape in local.values()])
    field_lo,field_hi = np.asarray(auth["field_box"])
    rows,admitted = [],[]
    for x,y in np.ndindex(SIZE):
        guard()
        goal_lo = ORIGIN+CELL*np.array([x,y])
        goal_hi = goal_lo+CELL
        start_lo,start_hi = goal_lo-[span,0.],goal_hi-[span,0.]
        rect = space.prior.rect_gap
        route = lower(rect(start_lo+[.15,0.],goal_hi-[.65,0.],boxes,audit))
        full_route = lower(rect(start_lo,goal_hi,boxes,audit))
        start_gap = lower(rect(start_lo,start_hi,starts,audit))
        goal_gap = lower(rect(goal_lo,goal_hi,goals,audit))
        swept_lo,swept_hi = local_lo+start_lo,local_hi+start_hi
        field = lower(min((swept_lo-field_lo).min(),(field_hi-swept_hi).min()))
        body_gap = apron.straight.gap(swept_lo,swept_hi,fixed,audit)
        shape_lo,shape_hi = centers-extent+start_lo,centers+extent+start_hi
        shape_gap = apron.straight.gap(shape_lo,shape_hi,fixed,audit)
        shape_field = lower(min((shape_lo-field_lo).min(),(field_hi-shape_hi).min()))
        gates = dict(route=route>=.65,start=start_gap>=.65,goal=goal_gap>=.65,field=field>=.3,
                     body=body_gap>0.,shapes=shape_gap>0. and shape_field>0.)
        visible,echoes = None,None
        if all(gates.values()):
            visible,echoes = detect(start_lo,start_hi,local,fixed,guard,audit)
            if visible:
                admitted.append((x,y))
        rows.append(dict(cell=[x,y],goal_lower_m=goal_lo.tolist(),goal_upper_m=goal_hi.tolist(),
                         margins_m=dict(route=route,full_route=full_route,start=start_gap,goal=goal_gap,
                                        field=field,vehicle_obstacle=min(body_gap,local_clearance),
                                        obstacle_obstacle=shape_gap,obstacle_field=shape_field),
                         static_space_pass=all(gates.values()),failed_gates=[k for k,v in gates.items() if not v],
                         center_echo_pass=visible,center_echoes=echoes))
    assert len(rows)==385
    components = space.prior.apron.diagonal.grid.tiles.regions(admitted)
    guard()
    return dict(state="STAGE_SOUTH_INNER_EASTBOUND_JOINT_PREPARATION_AUDITED",
                cells=rows,route_boxes=len(boxes),source_routes=60,exclusion_only=7,
                terminal_longitudinal_release_m=lower(release),local_clearance_m=local_clearance,
                qualified_cells=len(admitted),components=components,native_initializations=0,
                native=0,native_physics_steps=0,model_calls=0,optimizer_steps=0,sampling_calls=0,acceptance=0)


if __name__=="__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role=="supervise":
            with pause_on_overlap(runner,RUN):
                runner.supervise(auth)
        else:
            core.write(RUN/f"{role}_result.json",solve(auth,role))
