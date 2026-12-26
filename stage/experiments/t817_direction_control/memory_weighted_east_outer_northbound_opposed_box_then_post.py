"""Certify the locked east-outer Stage reset using continuous and discrete gates."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_midband_shifted_cluster as cluster
import memory_weighted_east_outer_northbound_space_preparation as space
import memory_weighted_north_apron_opposed_post_wall as vehicle
import memory_weighted_northwest_inner_eastbound_route_attribution as routes
from memory_weighted_north_suffix_ray_transition import ANGLES, ray_row
from memory_weighted_parallel_stage_pause import pause_on_overlap
from memory_weighted_southwest_eastbound_terminal_space import lower

runner, core = space.runner, space.core
DOC = space.DOC.with_name("east_outer_northbound_opposed_box_then_post")
RUN = space.RUN.with_name(DOC.name)
BOX, POST = "real_rect_obs_4", "real_circle_obs_4"


def packets(root, start, obstacles, guard, audit):
    probes = root["early_probes_m"] + root["late_probes_m"]
    assert len(ANGLES) == 48 and len(probes) == 6
    engine = None
    if not audit:
        import mujoco as engine
    frames = dict(poses=np.column_stack((np.full(6, start[0]), start[1]+np.array(probes),
                                        np.full(6, root["start_yaw_rad"]))),
                  states=np.zeros((6, 120)), actions=np.zeros((6, 2)))
    observations = []
    for i, progress in enumerate(probes):
        guard()
        rows = [ray_row(frames, i, j, obstacles, audit, engine) for j in range(48)]
        first = {}
        for name, change in root["obstacles"].items():
            side = change["side"]
            first[name] = min(((row["predicted_m"],row["ray"]) for row in rows
                               if row["predicted_surface"] == name and row["predicted_m"] <= 2.20
                               and 15. <= side*row["relative_bearing_deg"] <= 80.), default=None)
        observations.append(dict(progress_m=progress, origin_m=rows[0]["origin_m"], first=first,
                                 beams=[[row["ray"],row["relative_bearing_deg"],row["predicted_surface"],
                                         row["predicted_m"]] for row in rows]))
    return observations


def solve(auth, role):
    status = core.read(RUN/"PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    folder = RUN/role
    folder.mkdir()
    os.chdir(folder)
    guard = runner.front.make_guard(status["roles_deadline_epoch"]-4,audit=True)
    audit = role == "audit"
    root = core.read(DOC/"ROOT.json")
    assert root["split"] == "training_only" and root["start_yaw_rad"] == math.pi/2
    start, goal = (np.asarray(root[key]) for key in ("start","goal"))
    prep = core.read(core.ROOT/auth["space_result"][role])
    cells = [row for row in prep["cells"] if not row["failed"] and row["original_obstacles_pass"]]
    best = min(cells, key=lambda row: (-row["margins_m"]["critical"],-row["margins_m"]["field"],row["cell"]))
    assert best["cell"] == [0,1]
    np.testing.assert_array_equal(goal,(np.asarray(best["lower"])+best["upper"])/2)
    np.testing.assert_allclose(start,goal-[0.,2.90],rtol=0.,atol=1e-12)
    labels, groups, starts, goals, lo, hi = space.sources(auth,role,guard,audit)
    assert len(labels) == 66 and sum(map(len,groups)) == 14674
    field_lo, field_hi = np.asarray(auth["field_box"])
    assert [field_lo.tolist(),field_hi.tolist()] == [root["field_xy_m"][key] for key in ("lower","upper")]
    ids = [row["id"] for row in core.read(core.ROOT/auth["envelope"][role])["rows"]]
    assert lo.shape == hi.shape == (len(ids),2) == (26,2)
    atlas = core.read(core.ROOT/auth["geometry"][role])["obstacles"]
    assert len(atlas) == 21 and tuple(root["obstacles"]) == (BOX,POST)
    obstacles = dict(atlas)
    for name, change in root["obstacles"].items():
        shape = atlas[name]
        assert shape["kind"] == change["kind"] and shape["quaternion"] == [1.,0.,0.,0.]
        obstacles[name] = dict(shape,position=[*change["xy"],shape["position"][2]])
    box, post = obstacles[BOX], obstacles[POST]
    lateral = root["terminal_lateral_halfwidth_m"]
    body_east = float(hi[:,0].max()) + lateral
    post_inner_limit = float(field_hi[0]-start[0]-2*post["size"][0])
    post_inner = round((body_east+post_inner_limit)/2,3)
    np.testing.assert_allclose([start[0]-1.25-box["size"][0], start[1]+1.15],
                               box["position"][:2],atol=2e-8,rtol=0.)
    np.testing.assert_allclose([start[0]+post_inner+post["size"][0],start[1]+2.65],
                               post["position"][:2],atol=2e-8,rtol=0.)
    terminal = goal-[0.,root["terminal_approach_m"]]
    beyond = goal+[0.,root["beyond_goal_m"]]
    sweeps = dict(nominal=(lo+start,hi+goal),
                  terminal=(lo+terminal-[lateral,0.],hi+beyond+[lateral,0.]))
    gaps = {key: vehicle.geometry_gaps(*pair,obstacles,ids,guard,audit) for key,pair in sweeps.items()}
    minimum = {key: min((v,name,gid) for name,row in vals.items() for gid,v in row.items())
               for key,vals in gaps.items()}
    witnesses = {}
    for key, a, b in (("early",start+[0.,.15],terminal),("late",terminal,goal-[0.,.65]),("full",start,goal)):
        margin,i,j,ties = routes.witness(a,b,groups,audit)
        witnesses[key] = dict(margin_m=margin,source=labels[i],coverage=groups[i][j].tolist(),ties=ties)
    rect = space.screen.attribution.reuse.space.prior.rect_gap
    gap = vehicle.straight.gap
    margins = dict(start=lower(rect(start,start,starts,audit)),goal=lower(rect(goal,goal,goals,audit)),
                   field=lower(min(min((a-field_lo).min(),(field_hi-b).min()) for a,b in sweeps.values())),
                   reference=gap(start[None],beyond[None],obstacles,audit),
                   target=gap(goal[None],goal[None],obstacles,audit))
    shapes = {}
    for name in (BOX,POST):
        shape = obstacles[name]
        center = np.array(shape["position"][:2])
        extent = np.array(shape["size"][:2] if name == BOX else [shape["size"][0]]*2)
        shapes[name] = dict(field_m=lower(min((center-extent-field_lo).min(),(field_hi-center-extent).min())),
                            other_m={key: lower(round(cluster.solid_gap(shape,v,audit),10))
                                     for key,v in obstacles.items() if key != name})
    jobs = core.read(core.ROOT/auth["evaluation_ids"])["jobs"]
    match = cluster.roles.match_role(root,{"integration_sha256":"pending_zero_step"},jobs,.65,audit)
    closed = core.read(core.ROOT/auth["closed_ids"])["roots"]
    closed += [core.read(core.ROOT/path) for path in auth["supplement_closed_ids"]]
    matches = [row["id"] for row in closed if
               any(row.get(k) == root[k] for k in ("id","family","parent_reset","goal_lineage","seed"))
               or max(math.dist(start,row["start"]),math.dist(goal,row["goal"])) <= .65]
    sightings = packets(root,start,obstacles,guard,audit)
    echoes = [p["first"] for p in sightings]
    gates = dict(route=min(witnesses[k]["margin_m"] for k in ("early","late")) >= .65,
                 endpoints=min(margins["start"],margins["goal"]) >= .65, training_identity=not matches,
                 evaluation_identity=not match["exact"] and not match["joint_near"],
                 field=margins["field"] >= .30, body=min(row[0] for row in minimum.values()) > 0.,
                 reference=margins["reference"] >= .30,target=margins["target"] >= .50,
                 obstacle_separation=all(min(v["field_m"],*v["other_m"].values()) > 0. for v in shapes.values()),
                 early_box=echoes[0][BOX] is not None and sum(row[BOX] is not None for row in echoes[:4]) >= 3,
                 later_post=echoes[0][POST] is None and all(row[POST] is not None for row in echoes[4:]))
    guard()
    return dict(state="STAGE_EAST_OUTER_OPPOSED_BOX_POST_STATIC_AUDITED", root=root["id"],
                static_qualified=all(gates.values()),gates=gates,margins_m=margins,minimum_body_m=minimum,
                per_geometry_m=gaps,shapes=shapes,packets=sightings,route_witnesses=witnesses,
                route_count=len(labels),coverage_boxes=sum(map(len,groups)),out_of_bounds_exclusions=7,
                box_terminal_longitudinal_m=lower(float(sweeps["terminal"][0][:,1].min())-
                                                  box["position"][1]-box["size"][1]),
                post_inner_domain_m=[round(body_east,8),round(post_inner_limit,8)],
                evaluation_count=len(jobs),evaluation_match=match,closed_matches=matches,
                native_initializations=0,native=0,native_physics_steps=0,model_calls=0,
                optimizer_steps=0,sampling_calls=0,acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner,RUN):
                runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN/f"{role}_result.json",solve(auth,role))
