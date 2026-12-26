"""Audit one eastbound Stage entry with a near box and a later same-side post."""

from copy import deepcopy
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_south_staggered_wall_slot as slots
import memory_weighted_southwest_eastbound_terminal_space as geometry

runner, core, prior = slots.runner, slots.core, slots.prior
DOC = runner.DOC.with_name("southeast_same_side_box_post_eastbound")
RUN = runner.RUN.with_name(DOC.name)


def gap(lo, hi, obstacles, audit):
    if audit:
        return min(geometry.lower(geometry.scalar_gap(a,b,name,shape))
                   for name,shape in obstacles.items() for a,b in zip(lo,hi,strict=True))
    return min(geometry.lower(geometry.vector_gaps(lo,hi,shape).min()) for shape in obstacles.values())


def solve(auth, role):
    progress = core.read(RUN/"PROGRESS.json")
    assert os.getppid()==progress["supervisor_pid"] and os.sched_getaffinity(0)=={auth["role_cpus"][role]}
    worker = RUN/role
    worker.mkdir()
    os.chdir(worker)
    guard = runner.front.make_guard(progress["roles_deadline_epoch"]-4,audit=True)
    audit = role=="audit"
    root = core.read(DOC/"ROOT.json")
    atlas,topology,envelope,height = (core.read(core.ROOT/auth[key][role])
                                     for key in ("geometry","topology","envelope","height_domain"))
    assert atlas["identity"]==topology["identity"]==envelope["identity"]==height["identity"]
    assert root["split"]=="training_only" and root["start_yaw_rad"]==0.
    start,goal = (np.asarray(root[k]) for k in ("start","goal"))
    assert start[1]==goal[1] and start[0]<goal[0]
    start_gap,goal_gap = slots.source.base.north.lineage(auth,root,guard,audit)
    match = prior.match_role(root,{"integration_sha256":"pending"},prior.eval_registry(auth),.65,audit)

    def line(left,right,count):
        return np.column_stack((np.linspace(left,right,count),np.full(count,goal[1])))

    first,last = root["critical_x_m"]
    routes = slots.source.route_separation(auth,line(first,last,65),line(start[0],goal[0],65),
                                           ((last-first)/128,(goal[0]-start[0])/128),guard,audit)
    obstacles = deepcopy(atlas["obstacles"])
    assert len(obstacles)==21 and len(root["obstacles"])==2
    for name,change in root["obstacles"].items():
        assert obstacles[name]["kind"]==change["kind"] and obstacles[name]["quaternion"]==[1.,0.,0.,0.]
        obstacles[name]["position"][:2] = change["xy"]
    geoms = {row["id"]:row for row in topology["geometries"]}
    joints = {row["id"]:row for row in topology["joints"]}
    assert len(geoms)==len(envelope["rows"])==26 and height["observed_domain_complete"]
    local_lo,local_hi = [],[]
    for row in envelope["rows"]:
        pad = geometry.right.tilt_pad(geoms[row["id"]],joints,height["domain"]["tilt_deg_max"],audit)
        local_lo.append(np.asarray(row["lower_m"])-pad)
        local_hi.append(np.asarray(row["upper_m"])+pad)
    local_lo,local_hi = np.asarray(local_lo),np.asarray(local_hi)
    terminal_start = goal - [root["terminal_approach_m"],root["terminal_lateral_halfwidth_m"]]
    terminal_end = goal + [root["beyond_goal_m"],root["terminal_lateral_halfwidth_m"]]
    lo = np.vstack((local_lo+start,local_lo+terminal_start))
    hi = np.vstack((local_hi+goal,local_hi+terminal_end))
    field_lo,field_hi = (np.asarray(root["field_xy_m"][key]) for key in ("lower","upper"))
    boundary = geometry.lower(min((lo-field_lo).min(),(field_hi-hi).min()))
    corridor_gap = gap(lo[:26],hi[:26],obstacles,audit)
    terminal_gap = gap(lo[26:],hi[26:],obstacles,audit)
    reference_gap = gap(start[None],(goal+[root["beyond_goal_m"],0.])[None],obstacles,audit)
    target_gap = gap(goal[None],goal[None],obstacles,audit)
    probes = [*root["early_probes_m"],*root["late_probes_m"]]
    echo = slots.first_returns(start + np.column_stack((probes,np.zeros(len(probes)))),0.,obstacles,
                               {name:1 for name in root["obstacles"]},guard,audit)
    box,post = root["obstacles"]
    early = echo[0][box] is not None and sum(row[box] is not None for row in echo[:4])>=3
    late = echo[0][post] is None and all(row[post] is not None for row in echo[4:])
    gates = dict(lineage=min(start_gap,goal_gap)>=.65,role=not match["exact"] and not match["joint_near"],
                 route=min(row["critical_m"] for row in routes)>=.65,
                 clearance=min(corridor_gap,terminal_gap)>0.,boundary=boundary>=.30,
                 reference=reference_gap>=.30,target=target_gap>=.50,visibility=early and late)
    guard()
    return dict(state="STAGE_SOUTHEAST_SAME_SIDE_BOX_POST_EASTBOUND_STATIC_AUDITED",root=root["id"],
                gates=gates,static_qualified=all(gates.values()),route=routes,evaluation_metadata=match,
                start_gap_m=round(start_gap,8),goal_gap_m=round(goal_gap,8),corridor_gap_m=corridor_gap,
                terminal_gap_m=terminal_gap,boundary_m=boundary,reference_m=reference_gap,target_m=target_gap,
                early_box_seen=early,late_post_seen=late,echoes=echo,
                swept_lower_m=np.round(lo,8).tolist(),swept_upper_m=np.round(hi,8).tolist(),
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
