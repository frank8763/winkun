"""Separate spatial deviation from time delay in two archived Stage trajectories."""

import argparse
from bisect import bisect_right
import math
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "center_gap_carry_path_alignment"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
AT = 43
GRID = 101


def read_trace(item, identity):
    path = core.ROOT / item["path"]
    assert core.sha(path.read_bytes()) == item["sha256"]
    with np.load(path, allow_pickle=False) as stored:
        record = dict(stored)
    assert record["scene"].item() == identity["scene_sha256"]
    assert core.sha(record["initial_native_integration"].tobytes()) == identity["integration_sha256"]
    assert core.sha(record["states"][0].tobytes()) == identity["initial120_sha256"]
    assert record["goal"].tolist() == identity["goal_xy"]
    assert np.all(record["weights"] == 1.)
    assert core.same(record["actions"], record["blend"][:,1])
    assert core.same(record["poses"][1:], record["next_poses"][:-1])
    assert core.same(record["states"][1:,117:119], record["actions"][:-1])
    outcome = core.score(record)
    assert outcome["contact"] and outcome["physics"] == item["physics"]
    assert not any(outcome[k] for k in ("safe", "reached", "boundary", "timeout"))
    return record


def progress(positions, audit):
    if audit:
        lengths = [math.dist(a,b) for a,b in zip(positions[:-1],positions[1:],strict=True)]
        return np.asarray([0., *(math.fsum(lengths[:i+1]) for i in range(len(lengths)))])
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(positions,axis=0),axis=1))]


def interpolate(axis, values, queries, audit):
    assert np.all(np.diff(axis) > 0.) and axis[0] <= queries[0] <= queries[-1] <= axis[-1]
    if audit:
        knots = axis.tolist()
        result = []
        for point in queries:
            lower = min(len(knots)-2, bisect_right(knots, point)-1)
            fraction = (point-knots[lower])/(knots[lower+1]-knots[lower])
            result.append(values[lower] + fraction*(values[lower+1]-values[lower]))
        return np.asarray(result)
    return np.column_stack([np.interp(queries, axis, values[:,i]) for i in range(values.shape[1])])


def summarize(record, audit):
    path = np.vstack([record["poses"][AT:,:2],record["next_poses"][-1:,:2]]).astype(np.float64)
    distance = progress(path,audit)
    clock = np.r_[0,np.cumsum(record["native_counts"][AT:])]*.002
    assert len(path) == len(clock) and np.isfinite(path).all() and clock[-1] > 0.
    hits = np.flatnonzero(record["actions"][AT:,0] == 1.)
    first = None
    if len(hits):
        i = int(hits[0])
        first = dict(decision=AT+i, physics=4300+int(record["native_counts"][AT:AT+i].sum()),
                     progress_m=round(float(distance[i]),8))
    return path,distance,clock,first


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    role = "audit" if audit else "main"
    guard = make_guard(min(auth["stop_epoch"],time.time()+auth[f"{role}_limit_s"]),audit=True)
    guard()
    report = core.read(core.BASE_RUN / "center_gap_front_carry_terminal" / f"{role}_result.json")
    assert report["decision"] == AT and report["prefix_physics"] == 4300
    records = [read_trace(source,auth["identity"]) for source in auth["sources"]]
    assert records[1]["actions"][AT].tolist() == report["intervention_action"]
    for key in ("actions","native_counts","hold_hash","states","poses","next_poses"):
        assert core.same(records[0][key][:AT],records[1][key][:AT])
    assert core.same(records[0]["states"][AT],records[1]["states"][AT])
    a,b = (summarize(record,audit) for record in records)
    length = min(a[1][-1],b[1][-1])
    duration = min(a[2][-1],b[2][-1])
    arc_q = np.linspace(0.,length,GRID)
    time_q = np.linspace(0.,duration,GRID)
    at_arc = [interpolate(item[1],np.column_stack([item[0],item[2]]),arc_q,audit) for item in (a,b)]
    at_time = [interpolate(item[2],item[0],time_q,audit) for item in (a,b)]
    if audit:
        arc_gap = np.asarray([math.dist(x[:2],y[:2]) for x,y in zip(*at_arc,strict=True)])
        time_gap = np.asarray([math.dist(x,y) for x,y in zip(*at_time,strict=True)])
    else:
        arc_gap = np.linalg.norm(at_arc[0][:,:2]-at_arc[1][:,:2],axis=1)
        time_gap = np.linalg.norm(at_time[0]-at_time[1],axis=1)
    shift = at_arc[1][:,2] - at_arc[0][:,2]
    guard()
    return dict(state="CENTER_GAP_CARRY_PATH_ALIGNMENT_MEASURED",
                compared_arc_m=round(float(length),8), compared_time_s=round(float(duration),8),
                maximum_same_progress_distance_m=round(float(arc_gap.max()),8),
                maximum_same_time_distance_m=round(float(time_gap.max()),8),
                terminal_distance_m=round(math.dist(a[0][-1],b[0][-1]),8),
                first_full_drive=[a[3],b[3]], post_anchor_length_m=[round(float(item[1][-1]),8) for item in (a,b)],
                time_at_last_common_progress_delay_s=round(float(shift[-1]),8),
                terminal_delay_s=round(float(b[2][-1]-a[2][-1]),8), samples_per_alignment=GRID,
                native=0,native_physics_steps=0,model_calls=0,sampling_calls=0,optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise",action="store_true")
    modes.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC / "AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC,RUN,Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN / f"{role}_result.json",solve(auth,args.audit))
