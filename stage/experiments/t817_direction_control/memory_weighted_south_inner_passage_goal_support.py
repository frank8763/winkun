"""Screen actual training positions using the complete matched control path."""

import argparse
import math
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard
from memory_weighted_west_flank_path_separation import distances


DOC = core.DOC / "south_inner_passage_goal_support"
RUN = core.BASE_RUN / DOC.name
ENDPOINTS = core.DOC / "south_inner_passage_endpoints"
COVERAGE = core.DOC / "south_inner_passage_coverage"
SUPERVISOR = core.supervisor


def load(root, expected, policy_index):
    path = core.BASE_RUN/ENDPOINTS.name/f"{root['id']}_{policy_index}.npz"
    assert core.sha(path.read_bytes())==expected["file_sha256"]
    with np.load(path,allow_pickle=False) as stored:
        assert stored["end_flags"][-1].tolist()==[0,1,0] and not stored["end_flags"][:-1].any()
        assert stored["goal"].tolist()==root["goal"] and expected["safe"]
        assert core.same(stored["poses"][1:],stored["next_poses"][:-1])
        assert np.all(stored["weights"]==float(policy_index))
        counts = stored["native_counts"]
        assert len(counts)==expected["decisions"] and int(counts.sum())==expected["physics"]
        pose = np.vstack([stored["poses"][:,:2],stored["next_poses"][-1:,:2]]).astype(np.float64)
        assert np.isfinite(pose).all()
    return pose,np.r_[0,np.cumsum(counts)]


def solve(auth,audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    guard = make_guard(min(auth["stop_epoch"],time.time()+limit),audit=True)
    role = "audit" if audit else "main"
    root = core.read(ENDPOINTS/"ROOT.json")
    assert root["split"]=="training_only"
    episode = core.read(core.BASE_RUN/ENDPOINTS.name/f"{role}_result.json")
    coverage = core.read(core.BASE_RUN/COVERAGE.name/f"{role}_result.json")["summaries"][1]
    assert coverage["policy"]=="T786" and coverage["exit_decision"] is not None
    assert coverage["archive_sha256"]==episode["row"]["endpoints"][1]["file_sha256"]
    (control,_),(path,clock) = [load(root,row,i) for i,row in enumerate(episode["row"]["endpoints"])]
    assert core.same(path[0],control[0])
    if audit:
        indices = np.asarray([i for i,point in enumerate(path) if i>=coverage["exit_decision"] and
                              math.dist(point,root["start"])>=1.30 and math.dist(point,root["goal"])>.65],dtype=np.int64)
    else:
        indices = np.flatnonzero((np.arange(len(path))>=coverage["exit_decision"]) &
                                 (np.linalg.norm(path-root["start"],axis=1)>=1.30) &
                                 (np.linalg.norm(path-root["goal"],axis=1)>.65))
    gaps = distances(path[indices],control,guard,audit) if len(indices) else np.asarray([])
    hits = np.flatnonzero(gaps>.20)
    proposal = None
    if len(hits):
        j = int(hits[0])
        i = int(indices[j])
        proposal = dict(decision=i,physics=int(clock[i]),goal_xy=path[i].tolist(),
                        nearest_control_polyline_m=round(float(gaps[j]),8))
    guard()
    return dict(state="SOUTH_INNER_PASSAGE_GOAL_SUPPORT_MEASURED",considered=len(indices),
                max_nearest_control_polyline_m=round(float(gaps.max()),8) if len(gaps) else None,
                proposal=proposal,native=0,native_physics_steps=0,model_calls=0,optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolated)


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
