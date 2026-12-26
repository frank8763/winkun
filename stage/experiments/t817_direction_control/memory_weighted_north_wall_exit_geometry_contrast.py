"""Compare two audited training approaches to the same Stage wall."""

from collections import Counter
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import mujoco
import numpy as np

import memory_weighted_north_suffix_ray_transition as rays
import memory_weighted_vehicle_envelope as runner

core = runner.core
DOC = runner.DOC.with_name("north_wall_exit_geometry_contrast")
RUN = runner.RUN.with_name(DOC.name)
WALL = "real_rect_obs_0"


def face(hit, min_xy, max_xy):
    origin = hit["origin_m"]
    angle = math.radians(hit["heading_deg"])
    d = hit["predicted_m"]
    x = origin[0] + d*math.cos(angle)
    y = origin[1] + d*math.sin(angle)
    faces = [name for name,residual in (
        ("west_face", x-min_xy[0]), ("east_face", x-max_xy[0]),
        ("south_end", y-min_xy[1]), ("north_end", y-max_xy[1]))
        if abs(residual)<=1e-6]
    assert faces, (x,y,hit)
    return "/".join(faces)


def passage(poses, axis, audit):
    for i,(first,second) in enumerate(zip(poses[:-1],poses[1:],strict=True)):
        if first[0]>axis>=second[0]:
            fraction=(axis-first[0])/(second[0]-first[0])
            y = math.fsum((first[1]*(1.-fraction),second[1]*fraction)) if audit else first[1]+fraction*(second[1]-first[1])
            return dict(step_before_segment=i, crossing_y_m=round(float(y),7))
    return None


def measure(item, atlas, guard, audit):
    with np.load(core.ROOT/item["path"],allow_pickle=False) as file:
        a = {k:file[k] for k in ("scene","goal","poses","next_poses","states","actions","blend","weights",
                                "native_counts","end_flags","initial_native_integration")}
    assert core.sha(a["initial_native_integration"].tobytes())==item["integration_sha256"]
    assert a["scene"].item()==atlas["identity"]["scene_sha256"]
    assert core.sha(a["states"][0].tobytes())==item["initial120_sha256"] and a["goal"].tolist()==item["goal_xy"]
    assert np.array_equal(a["actions"],a["blend"][:,item["weight"]]) and np.all(a["weights"]==item["weight"])
    assert not a["end_flags"][:-1].any() and a["end_flags"][-1].tolist()==item["flags"]
    assert int(a["native_counts"].sum())==item["physics"] and np.all(a["native_counts"][:-1]==100)
    wall = atlas["obstacles"][WALL]
    assert wall["kind"]=="box" and wall["quaternion"]==[1.,0.,0.,0.]
    origin = np.asarray(wall["position"][:2])
    extent = np.asarray(wall["size"][:2])
    lo,hi = origin-extent,origin+extent
    rows = []
    missing = 0
    all_wall = []
    for i,(pose,action,blend) in enumerate(zip(a["poses"],a["actions"],a["blend"],strict=True)):
        guard()
        observations = [rays.ray_row(a,i,j,atlas["obstacles"],audit,mujoco) for j in range(48)]
        missing += sum(row["verified_surface"] is None for row in observations)
        wall_hits = [row for row in observations if row["verified_surface"]==WALL]
        if not wall_hits:
            continue
        hit = min(wall_hits,key=lambda v:(v["measured_m"],v["ray"]))
        all_wall.append(hit["measured_m"])
        if hit["measured_m"]>.50:
            continue
        nearest = np.clip(pose[:2],lo,hi) if not audit else [min(max(value,low),high)
                                     for value,low,high in zip(pose[:2],lo,hi,strict=True)]
        dx,dy = nearest-pose[:2]
        wall_relative = math.remainder(math.atan2(dy,dx)-pose[2],2*math.pi)
        gx,gy = a["goal"]-pose[:2]
        target_relative = math.remainder(math.atan2(gy,gx)-pose[2],2*math.pi)
        away = (float(action[1])*wall_relative < 0.) if abs(wall_relative)>1e-8 else None
        rows.append(dict(decision=i,time_s=round(i*.2,4),beam=hit["ray"],beam_face=face(hit,lo,hi),
                         wall_m=round(hit["measured_m"],6),wall_relative_deg=round(math.degrees(wall_relative),7),
                         goal_relative_deg=round(math.degrees(target_relative),7),
                         position_m=pose[:2].round(8).tolist(), steer=float(action[1]),steering_away=away,
                         either_endpoint_away=bool(any(float(s)*wall_relative<0. for s in blend[:,1]))))
    poses = np.vstack((a["poses"][:,:2],a["next_poses"][-1:,:2]))
    pass_event = passage(poses,origin[0],audit)
    if pass_event:
        pass_event["north_of_tip_m"]=round(pass_event["crossing_y_m"]-hi[1],7)
    return dict(label=item["label"],weight=item["weight"],flags=item["flags"],observed_wall_packets=len(all_wall),
                minimum_wall_m=round(min(all_wall),6) if all_wall else None,ray_missing=missing,
                axis_crossing=pass_event,opposite_wall_axis_goal=bool((poses[0,0]-origin[0])*(a["goal"][0]-origin[0])<0.),
                near_packets=len(rows), near_face_counts=dict(sorted(Counter(x["beam_face"] for x in rows).items())),
                first_near=rows[0] if rows else None,first_away=next((x for x in rows if x["steering_away"]),None),
                away_count=sum(x["steering_away"] is True for x in rows),rows=rows)


def solve(auth,role):
    assert os.sched_getaffinity(0)=={auth["role_cpus"][role]}
    p = core.read(RUN/"PROGRESS.json")
    assert os.getppid()==p["supervisor_pid"]
    guard = runner.front.make_guard(p["roles_deadline_epoch"]-4,audit=True)
    atlas = core.read(core.ROOT/auth["atlas"][role])
    assert len(atlas["obstacles"])==21
    observations=[measure(item,atlas,guard,role=="audit") for item in auth["records"]]
    return dict(state="STAGE_NORTH_WALL_EXIT_GEOMETRY_CONTRAST_AUDITED",observations=observations,
                native=0,native_initializations=0,native_physics_steps=0,model_calls=0,optimizer_steps=0,acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role=="supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN/f"{role}_result.json",solve(auth,role))
