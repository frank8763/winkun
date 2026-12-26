"""Static qualification of one remaining central-north cluster region."""
import sys
import math, os, subprocess, time
from pathlib import Path
from unittest.mock import patch
import numpy as np

import memory_weighted_remaining_regions_after_three_boxes as screen
import memory_weighted_south_middle_three_obstacle_static as previous
import memory_weighted_southwest_apron_driver as driver
from memory_weighted_parallel_stage_pause import pause_on_overlap
from memory_weighted_south_interior_right_arc import tilt_pad
from memory_weighted_north_suffix_ray_transition import ray_row

runner, core, prior = previous.runner, previous.core, previous.prior
DOC = core.ROOT / "stage/docs/day_20261206/memory_weighted_fork/central_left_north_cluster_static"
RUN = core.ROOT / "stage/runs/t817_direction_control/memory_weighted_fork/central_left_north_cluster_static"
ENTRY = Path(__file__).resolve()
ROOT = core.ROOT

def packets(root,start,obstacles,guard,audit):
    engine=None
    if not audit:
        import mujoco as engine
    probes=root["early_probes_m"]+root["late_probes_m"]
    poses=np.column_stack((np.full(len(probes),start[0]),start[1]+np.asarray(probes),np.full(len(probes),root["start_yaw_rad"])))
    frames=dict(poses=poses,states=np.zeros((len(probes),120)),actions=np.zeros((len(probes),2)))
    out=[]
    for i,progress in enumerate(probes):
        guard()
        rays=[ray_row(frames,i,b,obstacles,audit,engine) for b in range(48)]
        first={name:min(((r["predicted_m"],r["ray"]) for r in rays if r["predicted_surface"]==name and r["predicted_m"]<=2.20 and 15.<=shape["side"]*r["relative_bearing_deg"]<=80.),default=None) for name,shape in root["obstacles"].items()}
        out.append(dict(progress_m=progress,origin_m=rays[0]["origin_m"],first=first,beams=[[r["ray"],r["relative_bearing_deg"],r["predicted_surface"],r["predicted_m"]] for r in rays]))
    return out

def solve(auth,role):
    st=core.read(RUN/"PROGRESS.json"); assert os.getppid()==st["supervisor_pid"] and os.sched_getaffinity(0)=={auth["role_cpus"][role]}
    (RUN/role).mkdir(); audit=role=="audit"; guard=runner.front.make_guard(st["roles_deadline_epoch"]-4,audit=True)
    root=core.read(DOC/"ROOT.json"); start=np.asarray(root["start"]); goal=np.asarray(root["goal"])
    source_run = ROOT / "stage/runs/t817_direction_control/memory_weighted_fork/post_gate_paired_source_screen"
    prior_result = core.read(source_run / f"{role}_result.json")
    chunks = []
    for part in prior_result["coverage"]["chunks"]:
        path = source_run / role / part["file"]
        assert runner.front.sync.file_sha(path) == part["sha256"]
        chunks.append(np.fromfile(path, dtype="<f8").reshape(-1,2,2))
    boxes = np.concatenate(chunks)
    groups = list(np.split(boxes, prior_result["coverage"]["group_offsets"][1:-1]))
    index = {key: prior_result[key] for key in ("route_index","start_identity_boxes","goal_identity_boxes","admitted")}
    assert len(groups) == 78 and len(boxes) == 17274
    candidate=next(row for row in index["admitted"] if row["start_center"]==root["start"] and row["goal_center"]==root["goal"])
    atlas,topology,envelope,height=(core.read(ROOT/auth[k][role]) for k in ("geometry","topology","envelope","height_domain"))
    geoms={g["id"]:g for g in topology["geometries"]}; joints={j["id"]:j for j in topology["joints"]}; ids=[r["id"] for r in envelope["rows"]]
    pads=np.array([tilt_pad(geoms[i],joints,height["domain"]["tilt_deg_max"],audit) for i in ids])[:,None]
    lo=np.column_stack((-np.array([r["upper_m"][1] for r in envelope["rows"]]),np.array([r["lower_m"][0] for r in envelope["rows"]]))) - pads
    hi=np.column_stack((-np.array([r["lower_m"][1] for r in envelope["rows"]]),np.array([r["upper_m"][0] for r in envelope["rows"]]))) + pads
    obstacles=dict(atlas["obstacles"])
    for name,spec in root["obstacles"].items(): obstacles[name]=dict(obstacles[name],position=[*spec["xy"],obstacles[name]["position"][2]])
    terminal=goal-np.array([0.,root["terminal_approach_m"]]); beyond=goal+np.array([0.,root["beyond_goal_m"]]); lateral=np.array([root["terminal_lateral_halfwidth_m"],0.])
    sweeps={"nominal":(lo+start,hi+goal),"terminal":(lo+terminal-lateral,hi+beyond+lateral)}
    gaps={k:prior.vehicle.geometry_gaps(*s,obstacles,ids,guard,audit) for k,s in sweeps.items()}
    minima={k:min((v,n,g) for n,row in vals.items() for g,v in row.items()) for k,vals in gaps.items()}
    witnesses={}
    direction=np.array([0.,1.])
    for name,a,b in (("early",start+.15*direction,terminal),("late",terminal,goal-.65*direction),("full",start,goal)):
        w=screen.canonical_distance(np.minimum(a,b),np.maximum(a,b),boxes,audit); witnesses[name]=dict(margin_m=w["margin_m"],box_index=w["box_index"],ties=w["ties"],coverage=boxes[w["box_index"]].tolist())
    rect=prior.space.screen.attribution.reuse.space.prior.rect_gap; gap=prior.vehicle.straight.gap
    low,high=np.asarray(root["field_xy_m"]["lower"]),np.asarray(root["field_xy_m"]["upper"])
    starts=np.asarray(index["start_identity_boxes"]); goals=np.asarray(index["goal_identity_boxes"])
    margins={"start":prior.lower(rect(start,start,starts,audit)),"goal":prior.lower(rect(goal,goal,goals,audit)),"field":prior.lower(min(min((a-low).min(),(high-b).min()) for a,b in sweeps.values())),"reference":gap(start[None],beyond[None],obstacles,audit),"target":gap(goal[None],goal[None],obstacles,audit)}
    sep={}
    for name in root["obstacles"]:
        shape=obstacles[name]; center=np.asarray(shape["position"][:2]); extent=np.asarray(shape["size"][:2] if shape["kind"]=="box" else [shape["size"][0]]*2)
        sep[name]={"field_m":prior.lower(min((center-extent-low).min(),(high-center-extent).min())),"other_m":prior.lower(min(prior.cluster.solid_gap(shape,v,audit) for k,v in obstacles.items() if k!=name))}
    jobs=core.read(ROOT/auth["evaluation_ids"])["jobs"]; match=prior.cluster.roles.match_role(root,{"integration_sha256":"pending_zero_step"},jobs,.65,audit)
    closed=core.read(ROOT/auth["closed_root_file"])["roots"] if "closed_root_file" in auth else []
    duplicates=[r["id"] for r in closed if any(r.get(k)==root[k] for k in ("id","family","parent_reset","goal_lineage","seed")) or max(math.dist(start,r["start"]),math.dist(goal,r["goal"]))<=.65]
    obs=packets(root,start,obstacles,guard,audit); early=obs[:4]; late=obs[4:]
    gates={"route":min(witnesses["early"]["margin_m"],witnesses["late"]["margin_m"])>=.65,"endpoint_separation":min(margins["start"],margins["goal"])>=.65,"training_identity":not duplicates,"evaluation_identity":not match["exact"] and not match["joint_near"],"field":margins["field"]>=.30,"body":min(v[0] for v in minima.values())>0.,"reference":margins["reference"]>=.30,"target":margins["target"]>=.50,"obstacle_separation":all(min(v.values())>0. for v in sep.values()),"early_cluster":all(sum(p["first"][name] is not None for p in early)>=3 for name in ("real_circle_obs_0","real_circle_obs_1","real_circle_obs_2","real_circle_obs_3")),"late_box":all(p["first"]["real_rect_obs_4"] is not None for p in late)}
    return dict(state="STAGE_CENTRAL_LEFT_NORTH_CLUSTER_STATIC_AUDITED",root=root["id"],static_qualified=all(gates.values()),gates=gates,margins_m=margins,minimum_body_m=minima,per_geometry_m=gaps,obstacle_separation=sep,route_witnesses=witnesses,packets=obs,route_count=len(groups),coverage_boxes=len(boxes),candidate=candidate,closed_matches=duplicates,evaluation_match=match,native_initializations=0,native=0,native_physics_steps=0,model_calls=0,optimizer_steps=0,sampling_calls=0,acceptance=0)

def register():
    assert not RUN.exists() and not (DOC/"AUTHORIZATION.json").exists()
    active=subprocess.check_output(["systemctl","--user","list-units","stage-*.service","--state=active,activating,deactivating","--no-legend"],text=True); assert not active.strip()
    base=core.read(core.ROOT/"stage/docs/day_20261206/memory_weighted_fork/remaining_regions_after_three_boxes/AUTHORIZATION.json")
    auth=dict(base)
    auth.update(state="REGISTERED_STAGE_CENTRAL_LEFT_NORTH_CLUSTER_STATIC",unit="stage-memory-weighted-central-left-north-cluster-static.service",root_file=str(DOC/"ROOT.json"),closed_root_file=base["closed_ids"],region_run=base["coverage_run"],arrival_run=base["latest_run"],arrival_root=base["latest_root"],latest_root=base["latest_root"],latest_run=base["latest_run"],role_cpus={"main":14,"audit":15},role_limit_s=85,stop_epoch=time.time()+240,scout_wait_stop_epoch=time.time()+120,start_epoch=time.time(),run_bytes_max=2**21,max_file_bytes=192*1024,max_initializations_per_role=0,max_native=0,max_physics=0,max_model_calls=0,max_optimizer_steps=0,max_sampling_calls=0,max_acceptance=0)
    # lock all code and contract inputs used by this static-only block
    paths=[ENTRY,DOC/"PROTOCOL.md",DOC/"ROOT.json",ROOT/"stage/experiments/t817_direction_control/memory_weighted_block_readback.py"]
    auth["inputs_sha256"]={str(p.relative_to(ROOT)):runner.front.sync.file_sha(p) for p in paths}
    core.write(DOC/"AUTHORIZATION.json",auth)
    driver.launch(auth["unit"].removesuffix(".service"),"14-15",245,(ENTRY,"supervise"),DOC/"LAUNCH.json")
if __name__=="__main__":
    mode=sys.argv[1:]
    if mode==["register"]: register()
    elif mode==["supervise"]:
        auth=core.read(DOC/"AUTHORIZATION.json")
        with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=ENTRY):
            with pause_on_overlap(runner,RUN): runner.supervise(auth)
    else:
        auth=core.read(DOC/"AUTHORIZATION.json")
        with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=ENTRY): core.write(RUN/f"{mode[0]}_result.json",solve(auth,mode[0]))
