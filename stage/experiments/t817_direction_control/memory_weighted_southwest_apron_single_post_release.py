"""Static Stage checks for one westbound south-apron training root."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_northeast_release_route_bound_readback as distance
import memory_weighted_north_apron_opposed_post_wall as apron


runner, core, slots = apron.runner, apron.core, apron.slots
DOC = runner.DOC.with_name("southwest_apron_single_post_release")
RUN = runner.RUN.with_name(DOC.name)
ROUNDING_PAD_M = .000001


def lower(value):
    return round(round(float(value), 8)-ROUNDING_PAD_M, 8)


def path_min(path, region, guard, audit):
    if not audit:
        return float(distance.endpoint_distances(path, *region).min())
    best = math.inf
    for start in range(0, len(path)-1, 1000):
        guard()
        window = path[start:start+1001]
        best = min(best, min(distance.piece_distance(p, q, *region)
                             for p,q in zip(window[:-1], window[1:], strict=True)))
    return best


def box_min(boxes, region, audit):
    left,right,y = region
    if audit:
        return min(math.hypot(max(a-right, left-b, 0.), max(c-y, y-d, 0.))
                   for (a,c),(b,d) in boxes)
    lo,hi = np.asarray(boxes).transpose(1,0,2)
    dx = np.maximum(np.maximum(lo[:, 0]-right, left-hi[:, 0]), 0.)
    dy = np.maximum(np.maximum(lo[:, 1]-y, y-hi[:, 1]), 0.)
    return float(np.hypot(dx,dy).min())


def route_bounds(auth, start, goal, guard, audit):
    regions = ((goal[0]+.65, start[0]-.15, start[1]), (goal[0], start[0], start[1]))
    grid = apron.diagonal.grid
    records = []
    for item in auth["prior_paths"] + auth["extended_records"]:
        guard()
        if "restore_index" in item:
            arc = grid.east.visibility.record(item,item["identity"]["scene_sha256"],guard)
            path = np.vstack((arc["poses"][0,:2], arc["next_poses"][:,:2]))
        else:
            path = grid.tiles.prior.route(item, audit)
        assert len(path) >= 2 and np.isfinite(path).all()
        critical,whole = (lower(path_min(path, region, guard, audit)) for region in regions)
        records.append(dict(source=item["path"], method="decision_polyline", critical_m=critical, whole_m=whole))
    assert len(records) == 42
    telemetry = auth["telemetry"] + auth["newest_telemetry"] + auth["new_telemetry"]
    for item in telemetry + auth["west_exclusions"]:
        guard()
        read = apron.diagonal.west_exclusion if "boundary" in item else grid.telemetry_boxes
        boxes = read(item, guard, audit)
        critical,whole = (lower(box_min(boxes, region, audit)) for region in regions)
        records.append(dict(source=item["path"], method="physics_box", exclusion_only=item["outcome"]=="boundary",
                            critical_m=critical, whole_m=whole))
    assert len(records) == 56 and sum(row.get("exclusion_only", False) for row in records) == 4
    return records


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    worker = RUN / role
    worker.mkdir()
    os.chdir(worker)
    guard = runner.front.make_guard(progress["roles_deadline_epoch"]-4, audit=True)
    audit = role == "audit"
    root = core.read(DOC / "ROOT.json")
    atlas, topology, envelope, height = (
        core.read(core.ROOT / auth[key][role]) for key in ("geometry","topology","envelope","height_domain")
    )
    assert atlas["identity"] == topology["identity"] == envelope["identity"] == height["identity"]
    assert root["split"]=="training_only" and height["observed_domain_complete"]
    start,goal = (np.asarray(root[key]) for key in ("start","goal"))
    assert root["start_yaw_rad"]==math.pi and start[1]==goal[1] and start[0]>goal[0]
    routes = route_bounds(auth,start,goal,guard,audit)
    start_gap,goal_gap = slots.source.base.north.lineage(auth,root,guard,audit)
    roles = slots.prior.match_role(root,{"integration_sha256":"pending"},slots.prior.eval_registry(auth),.65,audit)
    obstacles = atlas["obstacles"]
    name = root["obstacle"]
    post = obstacles[name]
    assert len(obstacles)==21 and post["kind"]=="cylinder" and post["quaternion"]==[1.,0.,0.,0.]
    post["position"][:2] = root["obstacle_xy"]
    geoms = {row["id"]:row for row in topology["geometries"]}
    joints = {row["id"]:row for row in topology["joints"]}
    rows = envelope["rows"]
    ids = [row["id"] for row in rows]
    assert len(ids)==len(geoms)==26 and set(ids)==set(geoms)
    tilt = apron.straight.geometry.right.tilt_pad
    pad = np.asarray([tilt(geoms[i],joints,height["domain"]["tilt_deg_max"],audit) for i in ids])[:,None]
    lo = -np.asarray([row["upper_m"] for row in rows])-pad
    hi = -np.asarray([row["lower_m"] for row in rows])+pad
    beyond = np.asarray([root["beyond_goal_m"],0.])
    side = root["terminal_lateral_halfwidth_m"]
    bounds = {
        "corridor": (lo+goal,hi+start),
        "terminal": (lo+goal-beyond-[0.,side],hi+goal+[root["terminal_approach_m"],side]),
    }
    field_lo,field_hi = (np.asarray(root["field_xy_m"][key]) for key in ("lower","upper"))
    field = lower(min(min((a-field_lo).min(),(field_hi-b).min()) for a,b in bounds.values()))
    gaps = {zone:apron.geometry_gaps(*limits,obstacles,ids,guard,audit) for zone,limits in bounds.items()}
    minima = {zone:min(value for group in values.values() for value in group.values()) for zone,values in gaps.items()}
    release = lower(post["position"][0]-post["size"][0]-bounds["terminal"][1][:,0].max())
    reference = apron.straight.gap((goal-beyond)[None],start[None],obstacles,audit)
    target = apron.straight.gap(goal[None],goal[None],obstacles,audit)
    probes = root["early_probes_m"]
    echoes = slots.first_returns(start-np.column_stack((probes,np.zeros(len(probes)))),
                                math.pi,obstacles,{name:-1},guard,audit)
    gates = dict(
        route=min(row["critical_m"] for row in routes)>=.65,
        lineage=min(start_gap,goal_gap)>=.65, evaluation=not roles["exact"] and not roles["joint_near"],
        clearance=min(minima.values())>0., terminal_release=release>0., boundary=field>=.30,
        reference=reference>=.30, target=target>=.50,
        early_post=echoes[0][name] is not None and sum(row[name] is not None for row in echoes)>=3,
    )
    guard()
    return dict(state="STAGE_SOUTHWEST_APRON_SINGLE_POST_RELEASE_STATIC_AUDITED",root=root["id"],
                static_qualified=all(gates.values()),gates=gates,routes=routes,
                start_gap_m=round(start_gap,8),goal_gap_m=round(goal_gap,8),evaluation_metadata=roles,
                minimum_m=minima,geometry_gaps_m=gaps,terminal_release_x_m=release,
                field_m=field,reference_m=reference,target_m=target,echoes=echoes,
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
