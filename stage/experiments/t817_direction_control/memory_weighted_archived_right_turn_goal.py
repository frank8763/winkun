"""Screen one retrospective goal from the single pinned safe training track."""

import argparse
from pathlib import Path
import time

import numpy as np

import memory_weighted_alternate_goal_source_qualification as coverage
import memory_weighted_approach_alignment as geometry
import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "archived_right_turn_goal"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
TRAIN_ROOT = "train_reverse_center"
WINDOW = 8
STEER_THRESHOLD = -.25


def first(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0]) if len(hits) else None


def screen(a, auth, audit):
    old_distance, _ = geometry.geometry(a["poses"], a["goal"], audit)
    old_outer = first(old_distance <= 1.30)
    assert old_outer is not None and old_outer >= WINDOW
    right = a["actions"][:old_outer,1] <= STEER_THRESHOLD
    if audit:
        start = next((i for i in range(len(right)-WINDOW+1)
                      if all(bool(v) for v in right[i:i+WINDOW])), None)
    else:
        start = first(np.lib.stride_tricks.sliding_window_view(right, WINDOW).all(axis=1))
    if start is None:
        return dict(reason="NO_FIXED_TURN_WINDOW",eligible=False,old_outer=old_outer)
    last = start+WINDOW-1
    candidate = a["next_poses"][last,:2].copy()
    goal_xy = candidate.tolist()
    separation, heading = geometry.geometry(a["poses"][:last+1], candidate, audit)
    outer = first(separation<=1.30)
    inner = first(separation<=.65)
    lo, hi = auth["negative_heading_range_deg"]
    turns = heading[outer:inner+1].round(8).tolist() if outer is not None and inner is not None else []
    longest = coverage.longest_run([lo<=theta<=hi for theta in turns],audit)
    clock = int(a["native_counts"][:last+1].sum())
    admissible = separation[0]>1.30 and goal_xy not in auth["excluded_goals"]
    return dict(reason="FIXED_CANDIDATE_EVALUATED",eligible=bool(admissible and longest>=WINDOW),
                old_outer=old_outer,start=start,last=last,goal_xy=goal_xy,goal_was_visited_at_physics=clock,
                nonoverlap_and_start_distance_pass=bool(admissible),start_distance_m=round(float(separation[0]),8),
                new_outer=outer,new_inner=inner,decisions_in_band=len(turns),max_consecutive_in_heading_span=longest,
                heading_range_deg=[min(turns),max(turns)] if turns else None)


def solve(auth,audit):
    isolation = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    guard = make_guard(min(auth["stop_epoch"],time.time()+limit),audit=True)
    guard()
    item=auth["source"]
    identity=item["identity"]
    assert identity["root"]==TRAIN_ROOT
    path=core.ROOT/item["path"]
    assert core.sha(path.read_bytes())==item["sha256"]
    with np.load(path,allow_pickle=False) as file:
        a={k:file[k] for k in ("states","initial_native_integration","scene","poses","next_poses","actions","goal",
                               "native_counts","end_flags","max_xy","weights")}
    assert core.sha(a["states"][0].tobytes())==identity["initial120_sha256"]
    assert core.sha(a["initial_native_integration"].tobytes())==identity["integration_sha256"]
    assert a["scene"].item()==identity["scene_sha256"] and a["goal"].tolist()==identity["goal_xy"]
    assert core.same(a["states"][1:,117:119],a["actions"][:-1]) and (a["weights"]==1.).all()
    assert not a["end_flags"][:-1].any() and a["end_flags"][-1].tolist()==[0,1,0] and a["max_xy"].max()<=7
    assert int(a["native_counts"].sum())==item["physics"]
    result=screen(a,auth,audit)
    guard()
    return dict(state="ARCHIVED_RIGHT_TURN_GOAL_SCREEN",source=TRAIN_ROOT,result=result,
                native=0,native_physics_steps=0,model_calls=0,optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise",action="store_true")
    mode.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    auth=core.read(DOC/"AUTHORIZATION.json")
    SUPERVISOR.DOC,SUPERVISOR.RUN,SUPERVISOR.ENTRY=DOC,RUN,Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE=auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP=True
        SUPERVISOR.main()
    else:
        role="audit" if args.audit else "main"
        core.write(RUN/f"{role}_result.json",solve(auth,args.audit))
