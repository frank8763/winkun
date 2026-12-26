"""Audit reachable actuator requests on the predeclared matched-return histories."""

import argparse
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_fork as core
from memory_weighted_center_gap_collision_trace import read_record
from memory_weighted_center_gap_mixture_range import physical_endpoints
from memory_weighted_hold_guard import make_guard
from memory_weighted_north_suffix_path_alignment_resource_recovery import supervise_role
from memory_weighted_southwest_cylinder_control_window import read_arm


DOC=core.DOC/"matched_range_frozen_control"
RUN=core.BASE_RUN/DOC.name
SUPERVISOR=core.supervisor


def extrema(value):
    return [round(float(value.min()),10),round(float(value.max()),10)]


def controls(arm, track, mapping, audit):
    counts=arm["native_counts"]
    before=np.r_[0,np.cumsum(counts,dtype=np.int64)[:-1]]
    rows=track["rows"]
    selected=[row["decision"] for row in rows]
    assert selected==sorted(set(selected))
    for row,i in zip(rows,selected,strict=True):
        assert before[i]==row["physics"] and row["action"]==arm["actions"][i].tolist()
        assert core.same(arm["actions"][i],arm["blend"][i,track["arm"]])
    blend=arm["blend"][selected].astype(np.float64)
    wheel,steer=physical_endpoints(blend,mapping,audit)
    wheel_lo,wheel_hi=wheel.min(axis=1),wheel.max(axis=1)
    steer_lo,steer_hi=steer.min(axis=1),steer.max(axis=1)
    by_band=[]
    for band in (0,1):
        mask=[row["band"]==band for row in rows]
        count=sum(mask)
        assert count==track["windows"][band]["count"] and count
        applied=track["arm"]
        by_band.append(dict(band_m=track["windows"][band]["band_m"],decisions=count,
                            half_wheel_supported=int(np.count_nonzero(wheel_lo[mask]<=2.5)),
                            minimum_available_wheel_rad_s=round(float(wheel_lo[mask].min()),10),
                            max_wheel_span_rad_s=round(float((wheel_hi[mask]-wheel_lo[mask]).max()),10),
                            max_steer_span_deg=round(math.degrees(float((steer_hi[mask]-steer_lo[mask]).max())),10),
                            actual_wheel_rad_s=extrema(wheel[mask,applied]),
                            actual_steer_deg=extrema(np.rad2deg(steer[mask,applied]))))
    return by_band


def solve(auth,role,isolated):
    started=time.monotonic()
    audit=role=="audit"
    guard=make_guard(min(auth["stop_epoch"],time.time()+auth[f"{role}_limit_s"])-5,audit=True)
    geometry=core.read(core.ROOT/auth["geometry_contrast"][role])
    assert geometry["primary_pass"] and geometry["secondary_pass"]
    assert auth["mapping"]["max_wheel"]==5. and auth["half_wheel_rad_s"]==2.5
    selected={(row["family"],row["arm"]):row for row in geometry["tracks"]}
    result=[]
    for spec in auth["blocks"]:
        r=core.BASE_RUN/spec["label"]
        report=core.read(r/f"{role}_result.json")["row"]
        reset,=core.read(r/"RESET_CHECKS.json")["resets"]
        assert reset["scene_sha256"]==spec["scene"]
        for arm,ep in enumerate(report["endpoints"]):
            guard()
            track=selected[report["family"],arm]
            path=str((r/f"{report['root']}_{arm}.npz").relative_to(core.ROOT))
            assert spec["archive_sha256"][path]==ep["file_sha256"]
            item=dict(path=path,sha256=ep["file_sha256"],physics=ep["physics"])
            if spec["arrival"]:
                assert track["terminal"]=="arrival" and ep["safe"]
                record=read_arm(dict(item,weight=arm),reset)
            else:
                assert track["terminal"]=="collision" and ep["contact"]
                record=read_record(dict(item,arm=arm),reset)
            result.append(dict(family=track["family"],arm=arm,terminal=track["terminal"],
                               by_band=controls(record,track,auth["mapping"],audit)))
    assert len(result)==4
    guard()
    return dict(state="MATCHED_RANGE_FROZEN_CONTROL_AUDITED",tracks=result,
                original_outcomes=dict(arrival=2,collision=2,timeout=0,boundary=0,missing=0),
                native=0,native_initializations=0,native_physics_steps=0,model_calls=0,
                sampling_calls=0,optimizer_steps=0,acceptance=0,elapsed_seconds=time.monotonic()-started,
                isolation_sampled_seconds=isolated)


if __name__=="__main__":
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
