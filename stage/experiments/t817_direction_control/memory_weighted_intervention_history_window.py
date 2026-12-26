"""Measure observable changes in the first nine archived decisions after intervention."""

import argparse
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_fork as core
from memory_weighted_fixed_intervention_evidence import load_record, shared_prefix
from memory_weighted_hold_guard import make_guard
from memory_weighted_north_suffix_path_alignment_resource_recovery import supervise_role
from memory_weighted_t792_single_hold_prefix import query


DOC=core.DOC/"intervention_history_window"
RUN=core.BASE_RUN/DOC.name
SUPERVISOR=core.supervisor
HISTORY=8
LAST=9


def examine(baseline,other,fork,expected,audit):
    observations, commands = baseline["states"], baseline["actions"]
    alt_observations, alt_commands = other["states"], other["actions"]
    n=baseline["native_counts"]
    assert np.array_equal(n[fork:fork+LAST],other["native_counts"][fork:fork+LAST])
    assert np.all(n[fork:fork+LAST]==100)
    assert len(alt_observations)>fork+LAST and len(observations)>fork+LAST
    rows=[]
    for offset in range(LAST+1):
        i=fork+offset
        a,b=baseline["poses"][i],other["poses"][i]
        if audit:
            plane=math.dist(a[:2],b[:2])
        else:
            plane=float(np.linalg.norm(a[:2].astype(np.float64)-b[:2]))
        yaw=math.degrees(math.remainder(float(b[2])-float(a[2]),math.tau))
        first=observations[i].view(np.uint32)
        second=alt_observations[i].view(np.uint32)
        action_a=commands[i-HISTORY:i].view(np.uint32)
        action_b=alt_commands[i-HISTORY:i].view(np.uint32)
        qa,qb=query(baseline,i,audit),query(other,i,audit)
        assert len(qa)==len(qb)==4384
        if audit:
            changed=int(sum(x!=y for x,y in zip(first,second,strict=True)))
            changed_actions=sum(not core.same(a,b) for a,b in zip(action_a,action_b,strict=True))
            changed_bytes=sum(x!=y for x,y in zip(qa,qb,strict=True))
        else:
            changed=int(np.count_nonzero(first!=second))
            changed_actions=int(np.count_nonzero(np.any(action_a!=action_b,axis=1)))
            changed_bytes=int(np.count_nonzero(np.frombuffer(qa,np.uint8)!=np.frombuffer(qb,np.uint8)))
        step=int(sum(map(int,n[:i])))
        assert step==expected+100*offset
        lidar=6.*float(np.abs(observations[i,:48].astype(np.float64)-alt_observations[i,:48]).max())
        action=float(np.abs(commands[i].astype(np.float64)-alt_commands[i]).max())
        rows.append(dict(offset=offset,physics=step,xy_gap_m=round(plane,10),yaw_gap_deg=round(yaw,10),
                         current_packet_changed=changed,max_lidar_gap_m=round(lidar,10),
                         changed_prior_action_frames=changed_actions,query_changed_bytes=changed_bytes,
                         actual_current_max_axis_gap=round(action,10),contains_fork_action=i-HISTORY<=fork<i))
    assert rows[0]["query_changed_bytes"]==0 and rows[HISTORY]["contains_fork_action"]
    assert not rows[LAST]["contains_fork_action"]
    return rows


def solve(auth,role,isolated):
    started=time.monotonic()
    audit=role=="audit"
    guard=make_guard(min(auth["stop_epoch"],time.time()+auth[f"{role}_limit_s"])-5,audit=True)
    ledger=core.read(core.ROOT/auth["ledger"][role])
    fixed,north=ledger["records"][1:]
    guard()
    a,b=(load_record(item) for item in auth["raw"]["t792"])
    assert shared_prefix((a,b),20,2000,"hold_sha256",audit)==fixed["prefix"]
    assert core.same(a["innovations"][:fixed["shared_noise_rows"]],b["innovations"][:fixed["shared_noise_rows"]])
    assert np.flatnonzero(b["ownership"]).tolist()==[20] and not a["ownership"].any()
    tracks=[dict(source="t792_seed3_single_hold",condition="fixed_sampled",baseline=fixed["baseline_outcome"],
                 intervention=fixed["intervention_outcome"],rows=examine(a,b,20,2000,audit))]
    guard()
    a,*alternates=(load_record(item) for item in auth["raw"]["north"])
    assert shared_prefix((a,*alternates),55,5500,"hold_hash",audit)==north["prefix"]
    for arm,item in zip(alternates,north["interventions"],strict=True):
        guard()
        assert np.all(arm["weights"][55:55+LAST+1]==item["weight"])
        tracks.append(dict(source="north_wall_sustained_suffix",condition="deterministic",weight=item["weight"],
                           baseline=north["baseline_outcome"],intervention=item["outcome"],
                           rows=examine(a,arm,55,5500,audit)))
    guard()
    return dict(state="INTERVENTION_HISTORY_WINDOW_AUDITED",tracks=tracks,short_time_history=8,
                central_limited_to_one_hold=True,deterministic_safe_terminal_pairs=0,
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
