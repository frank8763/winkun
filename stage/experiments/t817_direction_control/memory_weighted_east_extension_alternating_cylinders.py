"""Audit one fixed Stage corridor east of the original field."""

from copy import deepcopy
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_north_interior_left_arc as prior
import memory_weighted_obstacle_visibility_transition as visibility
from memory_weighted_south_interior_right_arc import tilt_pad
from memory_weighted_west_extension_northbound import field_boxes

runner, core, occupied = prior.runner, prior.core, prior.occupied
DOC = runner.DOC.with_name("east_extension_alternating_cylinders")
RUN = runner.RUN.with_name(DOC.name)


def corridor_bounds(line, obstacles, field, topology, envelope, height, audit, guard):
    geoms = {row["id"]: row for row in topology["geometries"]}
    joints = {row["id"]: row for row in topology["joints"]}
    floors = {row["id"]: row["floor_m"] for row in height["conditional_heights"]}
    assert len(geoms) == len(envelope["rows"]) == 26
    lower, upper = {}, {}
    pad = float(line[1, 1]-line[0, 1])/2+.01000001
    for row in envelope["rows"]:
        guard()
        geom = row["id"]
        lo, hi = row["lower_m"], row["upper_m"]
        if row["mode"] == "serial_hinges":
            center, radius = occupied.disk_from_chain(geoms[geom], joints, audit)
            assert np.all(lo <= center-radius+1e-12) and np.all(hi >= center+radius-1e-12)
            center = np.array([-center[1], center[0]])
        else:
            center, radius = None, None
        a, b = np.array([-hi[1],lo[0]]), np.array([-lo[1],hi[0]])
        tilt = tilt_pad(geoms[geom], joints, height["domain"]["tilt_deg_max"], audit)
        for name, shape in {**obstacles, **field}.items():
            top = shape["position"][2] + shape["size"][2 if shape["kind"] == "box" else 1]
            assert name in field or top <= .5
            gaps = occupied.component_gap(line, {name:shape}, center, radius, a, b, audit)
            lower.setdefault(name, {})[geom] = round(float(gaps.min())-pad, 8)
            if name in field or floors.get(geom, -math.inf) < top+.01:
                upper.setdefault(name, {})[geom] = round(float(gaps.min())-pad-tilt, 8)
    result = {}
    for name in lower:
        lo, hi = lower[name], upper[name]
        a = min(lo, key=lambda i: (lo[i], i))
        b = min(hi, key=lambda i: (hi[i], i))
        result[name] = dict(full_m=lo[a], full_id=a, conditional_m=hi[b], conditional_id=b,
                            full_by_geometry_m=lo, conditional_by_geometry_m=hi)
    return result


def post_echo(post, point, obstacles, audit, engine):
    archive = dict(poses=np.array([[*point, math.pi/2]]), states=np.zeros((1,120)), actions=np.zeros((1,2)))
    hits = []
    for i, theta in enumerate(prior.ANGLES):
        if 15 <= math.degrees(float(theta))*post["side"] <= 115:
            ray = prior.ray_row(archive, 0, i, obstacles, audit, engine)
            if ray["predicted_surface"] == post["name"] and ray["predicted_m"] <= 2.20:
                hits.append(dict(ray=i, distance_m=ray["predicted_m"]))
    return min(hits, key=lambda hit: (hit["distance_m"], hit["ray"]), default=None)


def solve(auth, role):
    progress = core.read(RUN/"PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    guard = runner.front.make_guard(progress["roles_deadline_epoch"]-4, audit=True)
    audit = role == "audit"
    engine = None
    if not audit:
        import mujoco as engine
    atlas, topology, envelope, height = (core.read(core.ROOT/auth[key][role]) for key in
                                         ("geometry","topology","envelope","height_domain"))
    assert atlas["identity"] == topology["identity"] == envelope["identity"] == height["identity"]
    assert height["camera_certified"] and height["observed_domain_complete"]
    root = core.read(DOC/"ROOT.json")
    assert root["split"] == "training_only" and root["start_yaw_rad"] == math.pi/2
    assert root["start"][0] == root["goal"][0] and root["field_xy_m"] == {
        "lower": [-7.,-7.], "upper": [9.,7.]}
    start, goal = (np.asarray(root[key]) for key in ("start","goal"))
    line = np.linspace(start, goal, 65)
    critical = np.column_stack((np.full(65,start[0]),np.linspace(*root["critical_y_m"],65)))
    critical_pad = float(critical[1,1]-critical[0,1])/2
    starts, goals, separations = list(auth["known_starts"]), list(auth["known_goals"]), []
    for path in auth["closed_roots"]:
        closed = core.read(core.ROOT/path)
        starts.append(closed["start"])
        goals.append(closed["goal"])
    routes = [(item, prior.route(item,audit)) for item in auth["prior_paths"]]
    for item in auth["south_records"]:
        arm = visibility.record(item,item["identity"]["scene_sha256"],guard)
        track = np.vstack((arm["poses"][0,:2],arm["next_poses"][:,:2]))
        routes.append((item,track))
    assert len(routes) == 40
    for item, track in routes:
        guard()
        starts.append(track[0])
        goals.append(item["identity"]["goal_xy"])
        gap = float(prior.distances(critical,track,guard,audit).min())-critical_pad
        separations.append(dict(root=item["root"],weight=item.get("weight",item.get("arm")),lower_m=round(gap,8)))
    start_gap = min(math.dist(start,p) for p in starts)
    goal_gap = min(math.dist(goal,p) for p in goals)
    roles = prior.match_role(root,{"integration_sha256":"pending"},prior.eval_registry(auth),.65,audit)
    shapes = deepcopy(atlas["obstacles"])
    assert len(shapes) == 21
    for post in root["posts"]:
        shape = shapes[post["name"]]
        assert shape["kind"] == "cylinder" and abs(shape["size"][0]-.25)<1e-7
        shape["position"][:2] = post["xy"]
    field = field_boxes(**root["field_xy_m"])
    bounds = corridor_bounds(line,shapes,field,topology,envelope,height,audit,guard)
    distance = occupied.scalar_clearance if audit else occupied.clearance
    solids = [{k:v} for k,v in {**shapes,**field}.items()]
    reference_gap = min(distance(p,shape) for p in line for shape in solids)-float(line[1,1]-line[0,1])/2
    goal_gap_to_shape = min(distance(goal,shape) for shape in solids)
    echoes = {post["name"]:[post_echo(post,(start[0],y),shapes,audit,engine)
                            for y in post["sample_y_m"]] for post in root["posts"]}
    full = all(value["full_m"]>0. for value in bounds.values())
    conditioned = (all(value["conditional_m"]>0. for value in bounds.values())
                   and all(bounds[key]["full_m"]>0. for key in field))
    gates = dict(lineage=min(start_gap,goal_gap)>=.65,route=min(v["lower_m"] for v in separations)>=.65,
                 role=not roles["exact"] and not roles["joint_near"],clearance=full or conditioned,
                 reference=reference_gap>=.30,target=goal_gap_to_shape>=.50,
                 visibility=all(sum(bool(hit) for hit in result)>=3 for result in echoes.values()))
    guard()
    return dict(state="STAGE_EAST_EXTENSION_ALTERNATING_CYLINDERS_STATIC_AUDITED",
                root=root["id"],gates=gates,static_qualified=all(gates.values()),
                admit="full" if full else "conditioned" if conditioned else "none",bounds=bounds,echoes=echoes,
                start_gap_m=round(start_gap,8),goal_gap_m=round(goal_gap,8),route_separations=separations,
                reference_gap_m=round(reference_gap,8),target_gap_m=round(goal_gap_to_shape,8),roles=roles,
                native_initializations=0,native=0,native_physics_steps=0,model_calls=0,
                sampling_calls=0,optimizer_steps=0,acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN/f"{role}_result.json",solve(auth,role))
