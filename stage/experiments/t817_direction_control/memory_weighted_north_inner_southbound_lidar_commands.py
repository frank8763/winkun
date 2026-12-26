"""Measure first returns, archived steering authority, and drift on the southbound root."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import mujoco
import numpy as np

import memory_weighted_north_suffix_ray_transition as ray
import memory_weighted_vehicle_envelope as runner

core = runner.core
DOC = runner.DOC.with_name("north_inner_southbound_lidar_commands")
RUN = runner.RUN.with_name(DOC.name)
WALL = "real_rect_obs_0"


def slice_returns(rays, indices):
    selected = [rays[i] for i in indices]
    nearest = min(selected,key=lambda row:(row["measured_m"],row["ray"]))
    wall = [row for row in selected if row["verified_surface"] == WALL]
    return dict(distance_m=round(nearest["measured_m"],6), geom=nearest["verified_surface"],
                wall_m=round(min(row["measured_m"] for row in wall),6) if wall else None)


def summarize(rows):
    bands = []
    for limit in (1.,.75,.50,.35):
        selected = [row for row in rows if row["right"]["wall_m"] is not None and row["right"]["wall_m"]<=limit]
        counts = dict(west=sum(row["actual"][1]<0. for row in selected),
                      east=sum(row["actual"][1]>0. for row in selected),
                      either_east=sum(row["steer_high"]>0. for row in selected),
                      both_west=sum(row["steer_high"]<0. for row in selected))
        bands.append(dict(limit_m=limit,count=len(selected),first=selected[0] if selected else None,**counts))
    return dict(rows=len(rows),bands=bands,
                max_drive_span=max(row["drive_span"] for row in rows),
                max_steer_span=max(row["steer_span"] for row in rows),
                first_west_offset_ge_0p10=next((r for r in rows if r["lateral_offset_m"]<=-.1),None),
                first_west_offset_ge_0p30=next((r for r in rows if r["lateral_offset_m"]<=-.3),None),
                max_abs_ray_residual_m=max(row["residual_max_m"] for row in rows),
                ray_assignments_missing=sum(row["missing_rays"] for row in rows),
                first=rows[0],last=rows[-1])


def measure(path, source, atlas, audit, guard):
    with np.load(path,allow_pickle=False) as archive:
        a = {k:archive[k] for k in ("scene","goal","poses","states","actions","blend","weights","end_flags","native_counts","initial_native_integration")}
    assert a["scene"].item()==atlas["identity"]["scene_sha256"]
    assert np.array_equal(a["goal"],source["goal_xy"])
    assert core.sha(a["initial_native_integration"].tobytes())==source["integration_sha256"]
    assert core.sha(a["states"][0].tobytes())==source["initial120_sha256"]
    assert a["states"].shape==(len(a["actions"]),120) and np.isfinite(a["states"]).all()
    assert np.array_equal(a["actions"],a["blend"][:,source["weight"]])
    assert np.all(a["weights"]==source["weight"])
    assert a["end_flags"][-1].tolist()==[1,0,0] and not a["end_flags"][:-1].any()
    assert int(a["native_counts"].sum())==source["physics"] and np.all(a["native_counts"][:-1]==100)
    sides = dict(right=np.flatnonzero(ray.ANGLES< -math.pi/4),
                 left=np.flatnonzero(ray.ANGLES>math.pi/4),
                 front=np.flatnonzero(abs(ray.ANGLES)<=math.pi/4))
    initial = a["poses"][0,:3]
    rows = []
    for i,(pose,commands,actual) in enumerate(zip(a["poses"],a["blend"],a["actions"],strict=True)):
        guard()
        rays = [ray.ray_row(a,i,j,atlas["obstacles"],audit,mujoco) for j in range(48)]
        spans = abs(commands[1].astype(np.float64)-commands[0])
        rows.append(dict(decision=i,time_s=round(i*.20,3),
                         lateral_offset_m=round(float(pose[0]-initial[0]),8),
                         relative_heading_deg=round(math.degrees(math.remainder(float(pose[2]-initial[2]),2*math.pi)),6),
                         actual=actual.tolist(),drive_span=round(float(spans[0]),9),steer_span=round(float(spans[1]),9),
                         steer_low=float(min(commands[:,1])),steer_high=float(max(commands[:,1])),
                         residual_max_m=round(max(abs(v["residual_m"]) for v in rays),6),
                         missing_rays=sum(v["verified_surface"] is None for v in rays),
                         **{key:slice_returns(rays,idx) for key,idx in sides.items()}))
    return rows


def solve(auth, role):
    assert os.sched_getaffinity(0)=={auth["role_cpus"][role]}
    p = core.read(RUN/"PROGRESS.json")
    assert os.getppid()==p["supervisor_pid"]
    guard = runner.front.make_guard(p["roles_deadline_epoch"]-4,audit=True)
    atlas = core.read(core.ROOT/auth["atlas"][role])
    assert len(atlas["obstacles"])==21
    rows = [measure(core.ROOT/c["path"],c,atlas,role=="audit",guard) for c in auth["records"]]
    comparison = [abs(a["lateral_offset_m"]-b["lateral_offset_m"]) for a,b in zip(*rows)]
    return dict(state="STAGE_SOUTHBOUND_LIDAR_COMMANDS_AUDITED",rows=rows,
                summaries=[summarize(r) for r in rows],
                max_same_decision_lateral_separation_m=round(max(comparison),8),
                native=0,native_initializations=0,native_physics_steps=0,model_calls=0,optimizer_steps=0,acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN/f"{role}_result.json",solve(auth,role))
