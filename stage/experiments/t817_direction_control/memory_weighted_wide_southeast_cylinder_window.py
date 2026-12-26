"""Audit confirmed close cylinder returns on the two archived wide approaches."""

import argparse
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard
from memory_weighted_north_suffix_path_alignment_resource_recovery import supervise_role
from memory_weighted_southwest_cylinder_control_window import read_arm
from memory_weighted_southwest_cylinder_identity import cylinder_returns


DOC = core.DOC/"wide_southeast_cylinder_window"
RUN = core.BASE_RUN/DOC.name
SUPERVISOR = core.supervisor
SECTOR = (-45., 45.)
NEAR, CLOSE = .65, .35


def audit_history(arm, clock, obstacle, guard, audit):
    rows = {}
    for i, (pose, packet) in enumerate(zip(arm["poses"],arm["states"],strict=True)):
        guard()
        returns = cylinder_returns(packet,pose,obstacle,SECTOR,audit)
        hit = min(returns,key=lambda entry:(float(packet[entry["ray"]]),entry["ray"]),default=None)
        count = int(arm["native_counts"][i])
        prior_steps = int(clock[i])-count
        left, right = pose[:2], arm["next_poses"][i,:2]
        if audit:
            travel=math.dist(left,right)
        else:
            travel=float(np.linalg.norm(right.astype(np.float64)-left))
        rows[prior_steps]=dict(decision=i,physics=prior_steps,pose=pose.tolist(),
                               action=arm["actions"][i].tolist(),hold_physics=count,
                               reference_speed_m_s=round(travel/(.002*count),8),return_m=None,
                               ray=None,bearing_deg=None,near=False,close=False)
        if hit is not None:
            distance=6.*float(packet[hit["ray"]])
            rows[prior_steps].update(return_m=round(distance,8),ray=hit["ray"],bearing_deg=hit["bearing_deg"],
                                     near=distance<NEAR,close=distance<=CLOSE)
    return rows


def summary(label, rows, end):
    hits = [row for row in rows.values() if row["return_m"] is not None]
    near = [row for row in hits if row["near"]]
    close = [row for row in hits if row["close"]]
    return dict(arm=label,original_terminal=end,decisions=len(rows),confirmed=len(hits),
                near_count=len(near),close_count=len(close),
                first_near=next(iter(near),None),first_close=next(iter(close),None),
                minimum=min(hits,key=lambda row:row["return_m"],default=None),
                rows=list(rows.values()))


def synchronized(left,right):
    shared = sorted(left.keys() & right.keys())
    near = [i for i in shared if left[i]["near"] and right[i]["near"]]
    rows = []
    for i in near:
        a,b=left[i],right[i]
        rows.append(dict(physics=i,xy_gap_m=round(math.dist(a["pose"][:2],b["pose"][:2]),8),
                         t786_minus_t501_return_m=round(b["return_m"]-a["return_m"],8),
                         t786_minus_t501_speed_m_s=round(b["reference_speed_m_s"]-a["reference_speed_m_s"],8),
                         t786_minus_t501_command=[round(y-x,10) for x,y in zip(a["action"],b["action"],strict=True)]))
    return dict(shared_clocks=len(shared),both_near=len(rows),
                both_close=sum(left[i]["close"] and right[i]["close"] for i in shared),rows=rows)


def solve(auth, role, isolated):
    started=time.monotonic()
    audit=role=="audit"
    guard=make_guard(min(auth["stop_epoch"],time.time()+auth[f"{role}_limit_s"])-5,audit=True)
    source=core.DOC/"wide_southeast_endpoints"
    run=core.BASE_RUN/source.name
    atlas=core.read(core.ROOT/auth["geometry"][role])
    assert atlas["identity"]["scene_sha256"]==auth["narrow_scene_sha256"]
    scene=core.read(core.ROOT/auth["zero_step"][role])
    assert scene["qualified"] and scene["wide_identity"]==auth["identity"]
    orig=atlas["obstacles"][auth["cylinder"]]
    obstacle=dict(orig,position=[orig["position"][0]+auth["explicit_shift_m"],*orig["position"][1:]])
    idx={item["path"]:item for item in core.read(source/"RESTORE_INDEX.json")["members"]}
    report=core.read(run/f"{role}_result.json")
    assert report["outcomes"]==dict(arrival=2,collision=0,timeout=0,boundary=0,missing=0)
    identity=dict(report["reset"])
    key=identity.pop("root")
    assert identity==auth["identity"] and report["row"]["root"]==key
    histories, summaries=[],[]
    for weight,label in enumerate(("T501","T786")):
        guard()
        path=str((run/f"{key}_{weight}.npz").relative_to(core.ROOT))
        endpoint=report["row"]["endpoints"][weight]
        assert idx[path]["sha256"]==endpoint["file_sha256"] and endpoint["safe"]
        arm=read_arm(dict(path=path,sha256=endpoint["file_sha256"],weight=weight,physics=endpoint["physics"]),identity)
        clock=np.cumsum(arm["native_counts"],dtype=np.int64)
        assert int(clock[-1])==auth["steps"][weight]
        terminal="safe"
        rows=audit_history(arm,clock,obstacle,guard,audit)
        start=rows[0]
        assert start["return_m"]==scene["wide_min_cylinder_return_m"]
        histories.append(rows)
        summaries.append(summary(label,rows,terminal))
    same_time=synchronized(*histories)
    guard()
    return dict(state="WIDE_SOUTHEAST_CYLINDER_COVERAGE_AUDITED",arms=summaries,same_time=same_time,
                goal_entry_static=scene["predeclared_goal_entry_return"],archived_outcomes=report["outcomes"],
                native=0,native_initializations=0,native_physics_steps=0,model_calls=0,
                sampling_calls=0,optimizer_steps=0,acceptance=0,elapsed_seconds=time.monotonic()-started,
                isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise",action="store_true")
    modes.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    auth=core.read(DOC/"AUTHORIZATION.json")
    SUPERVISOR.DOC,SUPERVISOR.RUN,SUPERVISOR.ENTRY=DOC,RUN,Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE=auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP=True
        with patch.object(SUPERVISOR,"run_once",supervise_role):
            SUPERVISOR.main()
    else:
        role="audit" if args.audit else "main"
        progress=core.read(RUN/"PROGRESS.json")
        gate=progress["role_isolation"][role]
        assert progress["supervisor_pid"]==os.getppid()
        assert gate["sampled_seconds"]>=30 and auth["start_epoch"]<=gate["end_epoch"]<auth["stop_epoch"]
        isolated=gate["sampled_seconds"]
        if any(SUPERVISOR.overlapping_pids().values()):
            isolated=SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
        core.write(RUN/f"{role}_result.json",solve(auth,role,isolated))
