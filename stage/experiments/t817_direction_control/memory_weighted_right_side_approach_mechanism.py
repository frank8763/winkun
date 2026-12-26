"""Read the first approach and nominal arc margin of two archived collisions."""

import argparse
import math
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "right_side_approach_mechanism"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
HISTORY = 8


def first(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0]) if len(hits) else None


def summarize(item, auth, audit):
    path = core.ROOT / item["path"]
    assert core.sha(path.read_bytes()) == item["sha256"]
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in ("poses","next_poses","goal","states","actions","scene",
                  "initial_native_integration","native_counts","end_flags","max_xy")}
    identity = auth["identity"]
    assert arrays["scene"].item() == identity["scene_sha256"]
    assert core.sha(arrays["initial_native_integration"].tobytes()) == identity["integration_sha256"]
    assert arrays["goal"].tolist()==identity["goal_xy"]
    assert core.sha(arrays["states"][0].tobytes()) == identity["initial120_sha256"]
    assert arrays["max_xy"].max()<=7
    assert not arrays["end_flags"][:-1].any() and arrays["end_flags"][-1].tolist()==[1,0,0]
    assert int(arrays["native_counts"].sum())==item["physics"]
    assert core.same(arrays["states"][1:,117:119],arrays["actions"][:-1])
    pose = arrays["poses"]
    vector = arrays["goal"] - pose[:,:2]
    d = np.linalg.norm(vector,axis=1)
    along = np.column_stack((np.cos(pose[:,2]), np.sin(pose[:,2])))
    left = np.column_stack((-along[:,1],along[:,0]))
    x = (along*vector).sum(axis=1)
    y = (left*vector).sum(axis=1)
    heading = np.arctan2(y,x)
    lidar = arrays["states"][:,:48].astype(np.float64)*6.
    ray = np.linspace(-.75*math.pi,.75*math.pi,48)
    assert np.max(np.abs(d - arrays["states"][:,48]*10.)) < 2.5e-5
    assert np.max(np.abs(np.sin(heading)-arrays["states"][:,49]))<2.5e-5
    radius = auth["vehicle"]["commanded_rear_turn_radius_m"]
    offset = auth["vehicle"]["rear_to_target_reference_m"]
    rho = math.hypot(radius,offset)
    if audit:
        centers = pose[:,:2]-offset*along+(np.copysign(radius,y)[:,None])*left
        remaining = np.linalg.norm(arrays["goal"]-centers,axis=1)
    else:
        remaining = np.hypot(x+offset,np.abs(y)-radius)
    miss = np.round(rho-remaining,8)
    outer = first(d<=1.30)
    stop = len(d)
    if outer is not None:
        leaving = first(d[outer+1:]>1.30)
        if leaving is not None:
            stop = outer+1+leaving
    inner = first(d[:stop]<=.65)
    lost = first((x[:stop]>=0)&(np.abs(y[:stop])<radius)&(miss[:stop]>.20))
    nearest = int(np.argmin(d[:stop]))
    clock = np.r_[0, np.cumsum(arrays["native_counts"])]
    commands = arrays["actions"].astype(np.float64)

    def at(i):
        if i is None:
            return None
        return dict(decision=i,physics=int(clock[i]),distance_m=round(float(d[i]),8),
                    target_angle_deg=round(math.degrees(float(heading[i])),8), signed_inner_circle_miss_m=float(miss[i]),
                    drive_and_steer=commands[i].tolist())

    assert stop>=HISTORY and len(pose)>=HISTORY
    early_angles = np.abs(ray-heading[:HISTORY,None])<=math.radians(15)
    assert early_angles.any(axis=1).all()
    yaw = arrays["next_poses"][HISTORY-1,2]-pose[0,2]
    return dict(role=item["role"],physics=item["physics"],first_commands=commands[0].tolist(),
                early_mean_command=commands[:HISTORY].mean(axis=0).round(8).tolist(),
                early_steer_range=np.array([commands[:HISTORY,1].min(),commands[:HISTORY,1].max()]).round(8).tolist(),
                early_yaw_change_deg=round(math.degrees(math.atan2(math.sin(yaw),math.cos(yaw))),8),
                early_displacement_m=round(math.dist(pose[0,:2],arrays["next_poses"][HISTORY-1,:2]),8),
                early_goal_sector_min_lidar_m=round(float(lidar[:HISTORY][early_angles].min()),8),
                outer=at(outer),inner=at(inner),nearest_in_first_approach=at(nearest),first_arc_exclusion=at(lost))


def solve(auth,audit):
    isolation = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    guard = make_guard(min(auth["stop_epoch"],time.time()+limit),audit=True)
    assert tuple(item["role"] for item in auth["records"]) == ("T501","T786")
    rows = []
    for row in auth["records"]:
        guard()
        rows.append(summarize(row,auth,audit))
    guard()
    return dict(state="RIGHT_SIDE_APPROACH_FIRST_APPROACH_DIAGNOSIS",rows=rows,
                native=0,native_physics_steps=0,model_calls=0,optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise",action="store_true")
    mode.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC/"AUTHORIZATION.json")
    SUPERVISOR.DOC,SUPERVISOR.RUN,SUPERVISOR.ENTRY = DOC,RUN,Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role="audit" if args.audit else "main"
        core.write(RUN/f"{role}_result.json",solve(auth,args.audit))
