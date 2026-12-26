"""Screen one north-inner southbound training corridor with full vehicle bounds."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_vehicle_envelope as execution
from memory_weighted_center_gap_identity import clearance
from memory_weighted_northwest_lineage_screen import lower_bound
from memory_weighted_northwest_lineage_screen_recovery import scalar_clearance
from memory_weighted_remaining_endpoint_role_audit import eval_registry, match_role
from memory_weighted_south_rect_rear_lineage import route, slab_intersection
from memory_weighted_west_flank_path_separation import distances
from memory_weighted_wide_southeast_short_approach import circle_hit, envelope_clearance


core = execution.core
DOC = execution.DOC.with_name("north_inner_southbound")
RUN = execution.RUN.with_name(DOC.name)


def nominal_sides(start, obstacles, audit):
    origin = np.array([start[0],start[1]-.48])
    sides = {"left": [], "right": []}
    for ray, theta in enumerate(np.linspace(-.75*math.pi,.75*math.pi,48)):
        direction = np.array([math.sin(theta),-math.cos(theta)])
        candidates = []
        for name, shape in obstacles.items():
            if shape["kind"] == "cylinder":
                distance = circle_hit(origin,direction,shape,audit)
            else:
                distance = slab_intersection(origin,direction,shape["position"],shape["size"])
            if 0. <= distance < 6.:
                candidates.append((distance,name))
        if candidates and abs(theta) > math.pi/4:
            nearest, name = min(candidates)
            sides["left" if theta > 0 else "right"].append((nearest,ray,name))
    return {side: dict(ray=i,geom=name,distance_m=round(d,8)) if rows else None
            for side,rows in sides.items() for d,i,name in [min(rows,default=(0,None,None))]}


def solve(auth, role):
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    progress = core.read(RUN/"PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    guard = execution.front.make_guard(progress["roles_deadline_epoch"]-2,audit=True)
    audit = role == "audit"
    load = lambda key: core.read(core.ROOT/key)
    root = core.read(DOC/"ROOT.json")
    atlas = load(auth["geometry"][role])
    body = load(auth["envelope"][role])
    assert atlas["identity"] == body["identity"]
    obstacles = atlas["obstacles"]
    assert len(obstacles) == 21 and all(g["quaternion"] == [1.,0.,0.,0.] for g in obstacles.values())
    start,goal = root["start"],root["goal"]
    west,east = (obstacles[n] for n in ("real_rect_obs_0","real_rect_obs_5"))
    center = (west["position"][0]+west["size"][0]+east["position"][0]-east["size"][0])/2.
    assert start[0] == goal[0] == round(center,9)
    assert root["start_yaw_rad"] == -math.pi/2 and root["split"] == "training_only"
    bound = body["bounds"]["all_geometries"]
    xmin,ymin = bound["lower_m"]
    xmax,ymax = bound["upper_m"]
    lo = np.array([start[0]+ymin,goal[1]-xmax])
    hi = np.array([start[0]+ymax,start[1]-xmin])
    body_gaps = {name: round(envelope_clearance(lo,hi,g,audit)-.01,8) for name,g in obstacles.items()}
    body_gaps["arena_boundary"] = round(min(float((7-hi).min()),float((7+lo).min()))-.01,8)
    point_gap = scalar_clearance if audit else clearance
    ref_gap = min(point_gap((start[0],max(goal[1],min(start[1],g["position"][1]))),{n:g})
                  for n,g in obstacles.items())
    goal_gap = point_gap(goal,obstacles)
    critical = np.array([[start[0],y] for y in np.linspace(*root["critical_y_m"],65)])
    roles = load(auth["role_source"][role])["checked"]
    permitted = {r["root"] for r in roles if r["role"]=="clear_in_fixed_scope"} | {
        "train_wide_southeast_rect9_westbound"}
    gaps = []
    starts,goals = list(auth["known_starts"]),list(auth["known_goals"])
    for item in auth["prior_paths"]:
        guard()
        assert item["root"] in permitted or item.get("format")=="t792"
        track = route(item,audit)
        starts.append(track[0])
        goals.append(item["identity"]["goal_xy"])
        gaps.append(dict(root=item["root"],arm=item["weight"],
                         lower_m=lower_bound(distances(critical,track,guard,audit),critical)))
    nearest_start = min(math.dist(start,v) for v in starts)
    nearest_goal = min(math.dist(goal,v) for v in goals)
    roles = match_role(root,{"integration_sha256":"pending"},eval_registry(auth),.65,audit)
    sides = nominal_sides(start,obstacles,audit)
    gates = dict(clearance=min(body_gaps.values())>0., reference=ref_gap>=.30, goal=goal_gap>=.50,
                 lineage=min(nearest_goal,nearest_start)>=.65, route=min(r["lower_m"] for r in gaps)>=.65,
                 role=not roles["exact"] and not roles["joint_near"],
                 visibility=all(s and .8<=s["distance_m"]<=1.8 for s in sides.values()) and
                 sides["right"]["geom"]=="real_rect_obs_0" and sides["left"]["geom"] in
                 {"real_rect_obs_5","real_circle_obs_4","real_circle_obs_6"})
    guard()
    return dict(state="STAGE_NORTH_INNER_SOUTHBOUND_STATIC_AUDITED", root=root["id"], gates=gates,
                static_qualified=all(gates.values()), swept_lower_m=lo.round(9).tolist(),
                swept_upper_m=hi.round(9).tolist(), body_gaps_m=body_gaps,
                reference_gap_m=round(ref_gap,8), goal_gap_m=round(goal_gap,8), nominal_sides=sides,
                route_separations=gaps, min_start_m=round(nearest_start,8), min_goal_m=round(nearest_goal,8),
                evaluation_metadata=roles, native_initializations=0, native=0,
                native_physics_steps=0, model_calls=0, optimizer_steps=0, sampling=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(execution,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            execution.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN/f"{role}_result.json",solve(auth,role))
