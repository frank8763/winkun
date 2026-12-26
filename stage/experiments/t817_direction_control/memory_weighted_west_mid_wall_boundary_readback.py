"""Locate the route departure and boundary stop in the archived west-wall pair."""

from bisect import bisect_left
import math
import os
from pathlib import Path
import struct
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_north_band_terminal_approach as terminal
import memory_weighted_northeast_reentry_two_post as witness

runner, core = terminal.runner, terminal.core
DOC = runner.DOC.with_name("west_mid_wall_boundary_readback")
RUN = runner.RUN.with_name(DOC.name)
ROW = struct.Struct("<20d")
DT = .002


def vector_events(raw, goal, arc_end_y, lower, upper, reserve):
    rows = np.frombuffer(raw,dtype="<f8").reshape(-1,20)
    x,y = rows[:,2:4].T
    distance = np.hypot(x-goal[0],y-goal[1])
    assert np.isfinite(rows).all() and not rows[:,16:].any()
    assert np.array_equal(rows[:,0],np.arange(1,len(rows)+1))
    np.testing.assert_allclose(rows[:,1],rows[:,0]*DT,atol=1e-8,rtol=0.)
    west, = np.flatnonzero(x < lower[0])
    assert west==len(rows)-1 and not ((x>upper[0])|(y<lower[1])|(y>upper[1])).any()

    def first(mask):
        found = np.flatnonzero(mask)
        return int(found[0]) if len(found) else None

    closest = int(distance.argmin())
    return rows,distance,dict(arc_end_y=first(y>=arc_end_y),
        west_of_centerline=first((y>=arc_end_y)&(x<goal[0]-reserve)),
        enter_130_m=first(distance<=1.30),enter_065_m=first(distance<=.65),
        goal_y=first(y>=goal[1]),closest=closest,after_closest_500=min(closest+500,int(west)),
        last_inside=int(west)-1,west_crossing=int(west))


def scalar_events(raw, goal, arc_end_y, lower, upper, reserve):
    rows = list(ROW.iter_unpack(raw))
    distance,west = [],[]
    for i,row in enumerate(rows,1):
        assert all(map(math.isfinite,row)) and row[16:]==(0.,0.,0.,0.)
        assert row[0]==i and abs(row[1]-i*DT)<=1e-8
        x,y = row[2:4]
        assert x<=upper[0] and lower[1]<=y<=upper[1]
        if x<lower[0]:
            west.append(i-1)
        distance.append(math.dist((x,y),goal))
    cross, = west
    assert cross==len(rows)-1
    closest = min(range(len(rows)),key=distance.__getitem__)
    return rows,distance,dict(
        arc_end_y=next((i for i,r in enumerate(rows) if r[3]>=arc_end_y),None),
        west_of_centerline=next((i for i,r in enumerate(rows) if r[3]>=arc_end_y and r[2]<goal[0]-reserve),None),
        enter_130_m=next((i for i,d in enumerate(distance) if d<=1.30),None),
        enter_065_m=next((i for i,d in enumerate(distance) if d<=.65),None),
        goal_y=next((i for i,r in enumerate(rows) if r[3]>=goal[1]),None),
        closest=closest,after_closest_500=min(closest+500,cross),last_inside=cross-1,west_crossing=cross)


def event(rows, distances, index, actions, starts, goal, audit):
    if index is None:
        return None
    row = rows[index]
    step,x,y = int(row[0]),float(row[2]),float(row[3])
    qw,qx,qy,qz = map(float,row[5:9])
    forward_x = qw*qw+qx*qx-qy*qy-qz*qz if audit else 1.-2.*(qy*qy+qz*qz)
    forward_y = 2.*(qw*qz+qx*qy)
    yaw = math.atan2(forward_y,forward_x)
    angle = terminal.scalar_angle(row,goal) if audit else terminal.vector_angle(row,goal)
    hold = bisect_left(starts,step)-1
    assert 0<=hold<len(actions) and 1<=step-starts[hold]<=100
    earlier = max(0,index-100)
    delta_t = (index-earlier)*DT
    movement = ([(x-float(rows[earlier][2]))/delta_t,(y-float(rows[earlier][3]))/delta_t]
                if delta_t else None)
    return dict(step=step,time_s=round(step*DT,6),xy_m=[round(x,8),round(y,8)],
                west_centerline_delta_m=round(float(goal[0])-x,8),distance_m=round(float(distances[index]),8),
                yaw_deg=round(math.degrees(yaw),7),target_bearing_deg=round(math.degrees(angle),7),
                mean_world_velocity_mps=[round(v,8) for v in movement] if movement else None,
                prior_hold=starts[hold],actual_normalized_command=actions[hold].tolist())


def inspect(source, arm, root, arc_y, first_packet, guard, audit):
    guard()
    commands_path = core.ROOT/source["commands"]
    telemetry_path = core.ROOT/source["path"]
    raw = telemetry_path.read_bytes()
    assert core.sha(raw)==arm["telemetry_sha256"]==source["member_sha256"]
    assert core.sha(commands_path.read_bytes())==arm["commands_sha256"]
    account = core.read(core.ROOT/source["account"])
    assert arm["outcome"]==source["outcome"]=="boundary" and arm["complete_sha256"] is None
    assert arm["last_step"]==account["last_step"] and arm["last_step"]["boundary_sides"]==["west"]
    goal = np.asarray(root["goal"])
    bounds = root["field_xy_m"]
    calculate = scalar_events if audit else vector_events
    rows,distances,events = calculate(raw,goal,arc_y,bounds["lower"],bounds["upper"],
                                     root["terminal_lateral_halfwidth_m"])
    assert len(rows)==arm["physics"]==source["physics"]==account["physics"] and events["last_inside"]>=0
    with np.load(commands_path,allow_pickle=False) as saved:
        actions,starts,packets = (saved[k] for k in ("commands","start_steps","packets"))
        completed = saved["completed_hold_hashes"]
    assert len(actions)==len(starts)==len(packets)==account["attempted_holds"]
    assert len(completed)==account["completed_holds"]==arm["completed_holds"]==len(actions)-1
    assert (actions.shape[1:],packets.shape[1:])==((2,),(120,))
    assert core.sha(packets[0].tobytes())==first_packet and np.array_equal(starts,np.arange(len(starts))*100)
    guard()
    result = {name:event(rows,distances,i,actions,starts.tolist(),goal,audit) for name,i in events.items()}
    lateral_exit,nearest = (result[key] for key in ("west_of_centerline","closest"))
    return dict(outcome="boundary",physics=len(rows),events=result,
                west_departure_before_closest=lateral_exit is not None and lateral_exit["step"]<nearest["step"],
                setback_m=round(result["west_crossing"]["distance_m"]-nearest["distance_m"],8))


def solve(auth, role):
    status = core.read(RUN/"PROGRESS.json")
    assert os.getppid()==status["supervisor_pid"] and os.sched_getaffinity(0)=={auth["role_cpus"][role]}
    worker = RUN/role
    worker.mkdir()
    os.chdir(worker)
    guard = runner.front.make_guard(status["roles_deadline_epoch"]-4,audit=True)
    audit = role=="audit"
    root = core.read(core.ROOT/auth["root"])
    archived = core.read(core.ROOT/auth["endpoint"][role])
    static = core.read(core.ROOT/auth["static"][role])
    reset = core.read(core.ROOT/auth["zero"][role])
    assert archived["root"]==static["root"]==reset["root"]==root["id"] and root["split"]=="training_only"
    assert static["static_qualified"] and reset["qualified"] and not archived["qualifies_safe_vs_nonarrival"]
    angle = root["early_turn_rad"]
    start = np.asarray(root["start"])
    offset = core.read(core.ROOT/auth["turn"][role])["shape"]["rear_to_target_reference_m"]
    arc_end = witness.arc(start,root["start_yaw_rad"],np.array([angle]),root["arc_radius_m"],offset,audit)[0]
    np.testing.assert_allclose(arc_end+[0.,root["straight_m"]],root["goal"],atol=1e-10,rtol=0.)
    additions = core.read(core.ROOT/auth["exclusions"])
    assert additions["total_routes"]==56 and len(additions["boundary_only"])==2
    for row in additions["boundary_only"]:
        assert row["flags"]==[0,0,0,0] and row["boundary"]=={"axis":"x","side":"west","limit_m":-9.}
    packet = reset["reset"]["initial120_sha256"]
    evidence = [inspect(src,arm,root,arc_end[1],packet,guard,audit)
                for src,arm in zip(additions["boundary_only"],archived["arms"],strict=True)]
    guard()
    return dict(state="STAGE_WEST_MID_WALL_BOUNDARY_READBACK_AUDITED",root=root["id"],
                nominal_arc_end_m=arc_end.round(8).tolist(),static_boundary_m=static["field_m"],
                arms=dict(zip(("T501","T786"),evidence,strict=True)),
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
            core.write(RUN/f"{role}_result.json",solve(auth,role))
