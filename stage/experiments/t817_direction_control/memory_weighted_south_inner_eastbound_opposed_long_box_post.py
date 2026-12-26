"""Qualify the one archived South grid-center design without native execution."""

import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_south_inner_eastbound_joint_preparation as prep
import memory_weighted_southwest_apron_single_post_release as distance
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core = prep.runner, prep.core
apron, space = prep.apron, prep.space
DOC = runner.DOC.with_name("south_inner_eastbound_opposed_long_box_post")
RUN = runner.RUN.with_name(DOC.name)


def boxes_for_physics(auth, role, guard, audit):
    base = space.prior
    grid = base.apron.diagonal.grid
    routes = {}
    sources = (
        (auth["telemetry"]+auth["newest_telemetry"]+auth["new_telemetry"],grid.telemetry_boxes),
        (auth["west_exclusions"], base.apron.diagonal.west_exclusion),
        (auth["southwest_addition"], base.access.telemetry_boxes),
    )
    for group,reader in sources:
        for source in group:
            guard()
            root = core.read(core.ROOT/source["root"])
            routes[source["path"]] = (source["physics"], root["start"], reader(source,guard,audit))
    registry = core.read(core.ROOT/auth["route_registry"][role])["archive_registry"]
    east = registry["new_closed_root"]
    for source in registry["routes"][58:]:
        guard()
        routes[source["path"]] = (source["historical_physics_steps"],east["start"],
                                  space.east_failure_boxes(source,east,guard,audit))
    assert len(routes)==18
    return routes, registry["routes"]


def measure_all(auth, role, start, goal, guard, audit):
    regions = ((start[0]+.15,goal[0]-.65,start[1]),(start[0],goal[0],start[1]))
    grid = space.prior.apron.diagonal.grid
    records = {}
    for source in auth["prior_paths"]+auth["extended_records"]:
        guard()
        if "restore_index" in source:
            record = grid.east.visibility.record(source,source["identity"]["scene_sha256"],guard)
            path = np.vstack((record["poses"][0,:2],record["next_poses"][:,:2]))
        else:
            path = grid.tiles.prior.route(source,audit)
        assert len(path)>1 and np.isfinite(path).all()
        critical,whole = (distance.lower(distance.path_min(path,region,guard,audit)) for region in regions)
        records[source["path"]] = dict(critical_m=critical,whole_m=whole)
    assert len(records)==42

    physics, inventory = boxes_for_physics(auth,role,guard,audit)
    for path,(steps,start_xy,coarse) in physics.items():
        guard()
        rows = np.fromfile(core.ROOT/path,dtype="<f8").reshape(-1,20)
        assert len(rows)==steps
        points = np.vstack((start_xy,rows[:,2:4]))
        first,second = points[:-1],points[1:]
        tight = np.stack((np.minimum(first,second),np.maximum(first,second)),axis=1)
        critical,whole = (distance.lower(distance.box_min(tight,region,audit)) for region in regions)
        coarse_critical = distance.lower(distance.box_min(coarse,regions[0],audit))
        assert critical >= coarse_critical-1e-8
        records[path] = dict(critical_m=critical,whole_m=whole,coarse_critical_m=coarse_critical)
    assert set(records)=={row["path"] for row in inventory} and len(records)==60
    return [dict(source=row["path"],method=row["method"],exclusion_only=row["exclusion_only"],
                 **records[row["path"]]) for row in inventory]


def solve(auth, role):
    status = core.read(RUN/"PROGRESS.json")
    assert os.getppid()==status["supervisor_pid"] and os.sched_getaffinity(0)=={auth["role_cpus"][role]}
    work = RUN/role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(status["roles_deadline_epoch"]-4,audit=True)
    audit = role=="audit"
    root = core.read(DOC/"ROOT.json")
    assert root["split"]=="training_only" and root["hold_physics_steps"]==100 and root["physics_step_s"]==.002
    assert root["fork_decision"]==0 and root["cap"]==34697 and root["start_yaw_rad"]==0.
    start,goal = map(np.asarray,(root["start"],root["goal"]))
    np.testing.assert_allclose(goal-start,[3.7,0.],rtol=0.,atol=1e-12)
    prepared = core.read(core.ROOT/auth["prepared"][role])
    cell, = (row for row in prepared["cells"] if row["cell"]==[15,3])
    assert cell["failed_gates"]==["route"] and cell["center_echo_pass"] is None
    np.testing.assert_array_equal(goal,(np.asarray(cell["goal_lower_m"])+cell["goal_upper_m"])/2)
    _,starts,goals,body_lo,body_hi = space.geometry(auth,role,guard,audit)
    closed = core.read(core.ROOT/auth["new_closed_root"])
    starts = np.concatenate((starts,[[closed["start"],closed["start"]]]))
    goals = np.concatenate((goals,[[closed["goal"],closed["goal"]]]))
    lower, rect = distance.lower, space.prior.rect_gap
    start_gap = lower(rect(start,start,starts,audit))
    goal_gap = lower(rect(goal,goal,goals,audit))
    distances=measure_all(auth,role,start,goal,guard,audit)
    limiting=min(distances,key=lambda row:row["critical_m"])

    shapes = core.read(core.ROOT/auth["geometry"][role])["obstacles"]
    for name,move in root["obstacles"].items():
        assert shapes[name]["kind"]==move["kind"] and shapes[name]["quaternion"]==[1.,0.,0.,0.]
        np.testing.assert_allclose(np.asarray(move["xy"])-start,prep.SHIFTS[name],rtol=0.,atol=1e-12)
        shapes[name]["position"][:2]=move["xy"]
    env = core.read(core.ROOT/auth["envelope"][role])
    ids = [row["id"] for row in env["rows"]]
    assert len(ids)==len(body_lo)==len(body_hi)==26 and len(shapes)==21
    flank = root["terminal_lateral_halfwidth_m"]
    beyond = np.array([root["beyond_goal_m"],0.])
    bounds = dict(corridor=(body_lo+start,body_hi+goal),
                  terminal=(body_lo+goal-[root["terminal_approach_m"],flank],body_hi+goal+beyond+[0.,flank]))
    field_lo,field_hi=np.asarray(auth["field_box"])
    assert auth["field_box"]==[root["field_xy_m"][key] for key in ("lower","upper")]
    field = lower(min(min((lo-field_lo).min(),(field_hi-hi).min()) for lo,hi in bounds.values()))
    geometry_gaps = {key:apron.geometry_gaps(*pair,shapes,ids,guard,audit) for key,pair in bounds.items()}
    body_gap = min(gap for zone in geometry_gaps.values() for by_geom in zone.values() for gap in by_geom.values())
    fixed = {name:shape for name,shape in shapes.items() if name not in root["obstacles"]}
    obstacle_lo,obstacle_hi=[],[]
    for name in root["obstacles"]:
        shape = shapes[name]
        center = np.asarray(shape["position"][:2])
        size = shape["size"][:2] if shape["kind"]=="box" else [shape["size"][0]]*2
        obstacle_lo.append(center-size)
        obstacle_hi.append(center+size)
    obstacle_lo, obstacle_hi=map(np.asarray,(obstacle_lo,obstacle_hi))
    obstacle_field = lower(min((obstacle_lo-field_lo).min(),(field_hi-obstacle_hi).min()))
    obstacle_gap=apron.straight.gap(obstacle_lo,obstacle_hi,fixed,audit)
    release = lower(bounds["terminal"][0][:,0].min()-obstacle_hi[:,0].max())
    reference = apron.straight.gap(start[None],(goal+beyond)[None],shapes,audit)
    target = apron.straight.gap(goal[None],goal[None],shapes,audit)
    probes = root["early_probes_m"]+root["release_probes_m"]
    echoes = apron.slots.first_returns(start+np.column_stack((probes,np.zeros(len(probes)))),0.,shapes,
                                      {name:move["side"] for name,move in root["obstacles"].items()},guard,audit)
    early = all(echoes[0][name] is not None and sum(packet[name] is not None for packet in echoes[:4])>=3
                for name in root["obstacles"])
    late = all(value is None for packet in echoes[4:] for value in packet.values())
    roles = apron.slots.prior
    evaluation=roles.match_role(root,{"integration_sha256":"pending"},roles.eval_registry(auth),.65,audit)
    gates=dict(route=limiting["critical_m"]>=.65,lineage=min(start_gap,goal_gap)>=.65,
               role=not evaluation["exact"] and not evaluation["joint_near"],boundary=field>=.30,
               body=body_gap>0.,scene_objects=min(obstacle_gap,obstacle_field)>0.,release=release>0.,
               reference=reference>=.30,target=target>=.50,early=early,late=late)
    guard()
    return dict(state="STAGE_SOUTH_INNER_EASTBOUND_OPPOSED_LONG_BOX_POST_STATIC_AUDITED",
                root=root["id"],static_qualified=all(gates.values()),gates=gates,source_routes=60,exclusion_only=7,
                limiting_route=limiting,routes=distances,start_gap_m=start_gap,goal_gap_m=goal_gap,
                boundary_m=field,body_gap_m=body_gap,scene_obstacle_gap_m=obstacle_gap,release_m=release,
                reference_m=reference,target_m=target,geometry_gaps_m=geometry_gaps,echoes=echoes,
                evaluation_metadata=evaluation,native_initializations=0,native=0,native_physics_steps=0,
                model_calls=0,optimizer_steps=0,sampling_calls=0,acceptance=0)


if __name__=="__main__":
    auth=core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role=="supervise":
            with pause_on_overlap(runner,RUN):
                runner.supervise(auth)
        else:
            core.write(RUN/f"{role}_result.json",solve(auth,role))
