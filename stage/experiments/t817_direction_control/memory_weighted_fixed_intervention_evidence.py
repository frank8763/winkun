"""Verify the original archive evidence for three fixed intervention histories."""

import argparse
import json
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard
from memory_weighted_north_suffix_path_alignment_resource_recovery import supervise_role
from memory_weighted_t792_single_hold_prefix import query, terminal


DOC=core.DOC/"fixed_intervention_evidence"
RUN=core.BASE_RUN/DOC.name
SUPERVISOR=core.supervisor


def load_record(item):
    path=core.ROOT/item["path"]
    assert core.sha(path.read_bytes())==item["sha256"]
    with np.load(path,allow_pickle=False) as saved:
        return dict(saved)


def shared_prefix(arms,fork,expected,hold_key,audit):
    baseline=arms[0]
    assert sum(map(int,baseline["native_counts"][:fork]))==expected
    for arm in arms[1:]:
        for field in ("actions","native_counts","poses","next_poses",hold_key):
            assert core.same(arm[field][:fork],baseline[field][:fork]),field
        assert core.same(arm["states"][:fork+1],baseline["states"][:fork+1])
        assert core.same(arm["poses"][fork],baseline["poses"][fork])
    queries=[query(arm,fork,audit) for arm in arms]
    assert len(queries[0])==4384 and all(q==queries[0] for q in queries)
    return dict(prefix_decisions=fork,prefix_physics=expected,query_bytes=len(queries[0]),
                query_sha256=core.sha(queries[0]))


def response(arm,fork,goal,audit):
    a,b=arm["poses"][fork],arm["next_poses"][fork]
    if audit:
        travel=math.dist(a[:2],b[:2])
    else:
        travel=float(np.linalg.norm(b[:2].astype(np.float64)-a[:2]))
    held=int(arm["native_counts"][fork])
    yaw=math.remainder(float(b[2])-float(a[2]),math.tau)
    return dict(actual_command=arm["actions"][fork].tolist(),held_physics=held,
                displacement_m=round(travel,8),yaw_deg=round(math.degrees(yaw),8),
                mean_reference_speed_m_s=round(travel/(.002*held),8),
                goal_distance_change_m=round(math.dist(b[:2],goal)-math.dist(a[:2],goal),8))


def outcome(arm,expected=None):
    raw=arm["end_flags"][-1]
    assert not arm["end_flags"][:-1].any()
    steps=sum(map(int,arm["native_counts"]))
    result=dict(physics=steps,collision=bool(raw[0]),reached=bool(raw[1]),timeout=bool(raw[2]),
                boundary=bool(arm["max_xy"].max()>7.) if "max_xy" in arm else None,censored=False)
    if expected is not None:
        assert result==dict(physics=expected["physics"],collision=expected["contact"],
                            reached=expected["reached"],timeout=expected["timeout"],
                            boundary=expected["boundary"],censored=False)
    return result


def central(src,proof,local,audit):
    base,other=(load_record(row) for row in src)
    at=43
    prefix=shared_prefix((base,other),at,4300,"hold_hash",audit)
    assert proof["qualification_pass"] and proof["decision"]==local["decision"]==at
    assert proof["before_packet_sha256"]==core.sha(base["states"][at].tobytes())
    assert proof["prefix_hold_sha256"]==core.sha(base["hold_hash"][:at].tobytes())
    assert core.same(base["initial_native_integration"],other["initial_native_integration"])
    assert len(other["matched_integration"])>0 and other["owner"].tolist()==[0]*at+[1]
    first,second=(response(arm,at,base["goal"],audit) for arm in (base,other))
    assert first["actual_command"]==proof["original_command"] and second["actual_command"]==local["alternate_command"]
    assert first["held_physics"]==second["held_physics"]==local["held"]==100
    assert all(second[key]==local["alternate"][key] for key in ("displacement_m","yaw_deg","goal_distance_change_m"))
    assert core.same(base["blend"][at,:,0],np.array([1.,1.],np.float32))
    assert second["actual_command"][0]<1. and not other["end_flags"][at].any()
    return dict(source="central_gap_half_wheel",sampling="deterministic",prefix=prefix,
                integration_sha256=core.sha(other["matched_integration"].tobytes()),
                baseline=first,intervention=second,baseline_outcome=outcome(base),intervention_outcome=None,
                missing="No alternate complete terminal rollout",available_in_frozen_mix=False,
                nominal_endpoints=base["blend"][at].tolist(),original_requested_wheel=local["original_mapping"][1],
                alternate_requested_wheel=local["alternate_mapping"][1],conditional_terminal_pairs=0,
                deterministic_safe_terminal_pairs=0)


def t792(src,proof,hull,audit):
    a,b=(load_record(row) for row in src)
    at=20
    prefix=shared_prefix((a,b),at,2000,"hold_sha256",audit)
    assert prefix["query_sha256"]==proof["query_sha256"] and proof["query_bytes"]==4384
    common=proof["common_noise_rows"]
    assert core.same(a["innovations"][:common],b["innovations"][:common]) and proof["reference_carry_exact"]
    assert core.same(a["sigma"],b["sigma"]) and core.same(a["seed"],b["seed"])
    baseline,alternative=(response(arm,at,a["task_goal_xy"],audit) for arm in (a,b))
    assert baseline["actual_command"]==proof["action"]["baseline"]
    assert alternative["actual_command"]==proof["action"]["intervention"]==hull["successful_archived_command"]
    assert alternative["held_physics"]==100 and int(b["intervention_index"])==at
    events=[terminal(arm,int(arm["step_cap"]),audit) for arm in (a,b)]
    assert events==proof["outcomes"][:2]==hull["original_outcomes"][:2]
    bounds=hull["bounds"]
    assert bounds["exact_successful_command_excluded"] and not proof["baseline_standalone_fork_integration"]
    assert proof["fork_integration_sha256"]==core.sha(b["fork_integration"].tobytes())
    return dict(source="t792_seed3_single_hold",sampling="fixed_sampled",seed=b["seed"].tolist(),
                sigma=b["sigma"].tolist(),shared_noise_rows=common,prefix=prefix,
                integration_sha256=proof["fork_integration_sha256"],baseline=baseline,intervention=alternative,
                baseline_outcome=events[0],intervention_outcome=events[1],
                missing="Baseline standalone fork integration vector",available_in_frozen_mix=False,
                nominal_per_axis_gap=bounds["per_axis_gap"],nominal_distance_lower=bounds["distance_to_mixture_lower_bound"],
                conditional_terminal_pairs=1,deterministic_safe_terminal_pairs=0)


def north(src,proof,audit):
    base,*arms=(load_record(row) for row in src)
    at=55
    prefix=shared_prefix((base,*arms),at,5500,"hold_hash",audit)
    assert proof["matched_prefix_decisions"]==at and len(arms)==2
    first=response(base,at,base["goal"],audit)
    result=[]
    for arm,registered in zip(arms,proof["rows"],strict=True):
        assert core.sha(arm["fork_integration"].tobytes())==proof["exact_fork_integration_sha256"]
        weight=registered["weight"]
        assert core.same(arm["actions"][at],core.command(base["blend"][at],weight))
        assert np.all(arm["weights"][:at]==1.) and np.all(arm["weights"][at:]==weight)
        second=response(arm,at,base["goal"],audit)
        result.append(dict(weight=weight,intervention=second,outcome=outcome(arm,registered)))
    event=outcome(base,proof["archived_endpoints"][1])
    return dict(source="north_wall_sustained_suffix",sampling="deterministic",prefix=prefix,
                integration_sha256=proof["exact_fork_integration_sha256"],
                baseline=first,baseline_outcome=event,interventions=result,
                historical_t501_full_episode_step_count=proof["archived_endpoints"][0]["physics"],
                available_in_frozen_mix=True,conditional_terminal_pairs=0,deterministic_safe_terminal_pairs=0)


def solve(auth,role,isolated):
    started=time.monotonic()
    audit=role=="audit"
    guard=make_guard(min(auth["stop_epoch"],time.time()+auth[f"{role}_limit_s"])-5,audit=True)
    reports={name:core.read(core.ROOT/p[role]) for name,p in auth["reports"].items()}
    guard()
    local=central(auth["raw"]["central"],reports["center_gap_drive_source"],
                  reports["center_gap_drive_hold_mapping_repair"],audit)
    guard()
    fixed=t792(auth["raw"]["t792"],reports["t792_single_hold_prefix"],reports["t792_nominal_hull"],audit)
    guard()
    suffix=north(auth["raw"]["north"],reports["north_suffix"],audit)
    guard()
    return dict(state="FIXED_INTERVENTION_EVIDENCE_AUDITED",records=[local,fixed,suffix],
                deterministic_endpoint_families=1,conditional_safe_terminal_pairs=1,
                eligible_deterministic_safe_terminal_pairs=0,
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
