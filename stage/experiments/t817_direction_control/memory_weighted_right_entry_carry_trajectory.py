"""Quantify the first-approach changes after one recurrent-state reset."""

import argparse
import math
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard
from memory_weighted_right_side_approach_mechanism import summarize
from memory_weighted_west_flank_path_separation import distances


DOC = core.DOC / "right_entry_carry_trajectory"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
CUT = 3
EARLY_HOLDS = 8


def load(source):
    path = core.ROOT/source["path"]
    assert core.sha(path.read_bytes()) == source["sha256"]
    fields = ("states","actions","poses","next_poses","hold_hash","native_counts","goal")
    with np.load(path,allow_pickle=False) as stored:
        result = {name:stored[name] for name in fields}
    assert core.same(result["poses"][1:],result["next_poses"][:-1])
    return result


def exit_point(record, outer, audit):
    pose,goal = record["poses"],record["goal"]
    if audit:
        index = next(i for i in range(outer+1,len(pose)) if math.dist(pose[i,:2],goal)>1.30)
        distance = math.dist(pose[index,:2],goal)
    else:
        distances_to_goal = np.linalg.norm(pose[:,:2]-goal,axis=1)
        index = outer+1+int(np.flatnonzero(distances_to_goal[outer+1:]>1.30)[0])
        distance = distances_to_goal[index]
    return dict(decision=index,physics=int(record["native_counts"][:index].sum()),distance_m=round(float(distance),8))


def synchronized(reference, alternate, stop, audit):
    assert stop > CUT+EARLY_HOLDS
    assert core.same(reference["native_counts"][:stop],alternate["native_counts"][:stop])
    points = slice(CUT,stop)
    displacement = alternate["poses"][points,:2].astype(np.float64) - reference["poses"][points,:2].astype(np.float64)
    pose_gap = np.asarray([math.hypot(*row) for row in displacement]) if audit else np.linalg.norm(displacement,axis=1)
    command = alternate["actions"][points].astype(np.float64) - reference["actions"][points].astype(np.float64)
    command_abs = np.abs(command)
    return dict(last_decision=stop-1,peak_pose_separation_m=round(float(pose_gap.max()),8),
                reset_command_difference=command[0].round(8).tolist(),
                after_eight_command_difference=command[EARLY_HOLDS].round(8).tolist(),
                mean_absolute_first_eight=command_abs[:EARLY_HOLDS].mean(axis=0).round(8).tolist(),
                mean_absolute_after_eight=command_abs[EARLY_HOLDS:].mean(axis=0).round(8).tolist())


def solve(auth,audit):
    isolation = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    guard = make_guard(min(auth["stop_epoch"],time.time()+limit),audit=True)
    rows,archives = [],[]
    for item in auth["records"]:
        guard()
        record = load(item)
        summary = summarize(item,auth,audit)
        assert summary["outer"]["decision"]==CUT
        summary["first_exit"] = exit_point(record,CUT,audit)
        rows.append(summary)
        archives.append(record)
    reference,alternate = archives
    for field in ("actions","hold_hash","native_counts"):
        assert core.same(reference[field][:CUT],alternate[field][:CUT])
    for field in ("states","poses"):
        assert core.same(reference[field][:CUT+1],alternate[field][:CUT+1])
    assert not core.same(reference["actions"][CUT],alternate["actions"][CUT])
    exits = [row["first_exit"]["decision"] for row in rows]
    first,second = (record["poses"][CUT:stop,:2].astype(np.float64)
                    for record,stop in zip(archives,exits,strict=True))
    spatial = [round(float(distances(points,path,guard,audit).max()),8)
               for points,path in ((first,second),(second,first))]
    same_clock = synchronized(reference,alternate,min(exits),audit)
    guard()
    return dict(state="RIGHT_ENTRY_CARRY_TRAJECTORY_MEASURED",approaches=rows,
                synchronized=same_clock,max_nearest_polyline_m=spatial,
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
        role = "audit" if args.audit else "main"
        core.write(RUN/f"{role}_result.json",solve(auth,args.audit))
