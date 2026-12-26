"""Measure bilateral narrow-clearance support in two audited training episodes."""

import argparse
from itertools import groupby
import math
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "south_inner_passage_coverage"
RUN = core.BASE_RUN / DOC.name
SOURCE = core.DOC / "south_inner_passage_endpoints"
SUPERVISOR = core.supervisor


def summaries(path, expected, identity, audit, guard):
    assert expected["safe"] and expected["file_sha256"] == core.sha(path.read_bytes())
    with np.load(path, allow_pickle=False) as data:
        assert data["goal"].tolist() == identity["goal_xy"]
        assert data["scene"].item() == identity["scene_sha256"]
        assert core.sha(data["initial_native_integration"].tobytes()) == identity["integration_sha256"]
        states, actions, counts = (data[key] for key in ("states", "actions", "native_counts"))
        before, after = (data[key] for key in ("poses", "next_poses"))
        assert core.sha(states[0].tobytes()) == identity["initial120_sha256"]
        assert core.same(before[1:], after[:-1])
        assert not states[0,117:119].any() and core.same(states[1:,117:119], actions[:-1])
        assert int(counts.sum()) == expected["physics"] and len(states) == expected["decisions"]
        assert np.all(data["weights"] == expected["weight"]) and np.all(counts > 0)
        assert not data["end_flags"][:-1].any() and data["end_flags"][-1].tolist() == [0,1,0]
    steps = np.r_[0, np.cumsum(counts)]
    assert before[0,1] < -1.50 < after[-1,1]
    if audit:
        exit_at = next((i for i, pose in enumerate(before) if pose[1] > -1.50), None)
    else:
        hits = np.flatnonzero(before[:,1] > -1.50)
        exit_at = int(hits[0]) if len(hits) else None
    cutoff = len(states) if exit_at is None else exit_at
    angle = np.linspace(-135., 135., 48)
    mask = [(sign*angle >= 35) & (sign*angle <= 100) for sign in (1,-1)]
    rows = []
    if not audit:
        lateral = np.column_stack([6 * states[:cutoff,:48][:,side].astype(np.float64).min(axis=1) for side in mask])
        heading = np.degrees(np.arctan2(states[:cutoff,49].astype(np.float64), states[:cutoff,50].astype(np.float64)))
        offsets = after[:cutoff,:2].astype(np.float64) - before[:cutoff,:2].astype(np.float64)
        displacement = np.linalg.norm(offsets, axis=1)
    for i in range(cutoff):
        guard()
        if audit:
            distances = [min(float(states[i,j])*6 for j,flag in enumerate(side) if flag) for side in mask]
            target = math.degrees(math.atan2(float(states[i,49]), float(states[i,50])))
            travelled = math.dist(before[i,:2], after[i,:2])
        else:
            distances = lateral[i].tolist()
            target = float(heading[i])
            travelled = float(displacement[i])
        assert all(math.isfinite(value) for value in (*distances,target,travelled))
        rows.append(dict(decision=i, first_physics=int(steps[i]), last_physics=int(steps[i+1]),
                         left_m=round(distances[0],8), right_m=round(distances[1],8),
                         target_bearing_deg=round(target,8), previous_command=states[i,117:119].tolist(),
                         actual_command=actions[i].tolist(), displacement_m=round(travelled,8),
                         matched=max(distances)<=1.))
    longest = max((sum(1 for _ in group) for hit,group in groupby(row["matched"] for row in rows) if hit), default=0)
    return dict(exit_decision=exit_at, exit_sample_missing=exit_at is None, rows=rows,
                eligible=exit_at is not None and longest>=8, longest_match=longest,
                match_count=sum(row["matched"] for row in rows), archive_sha256=expected["file_sha256"])


def solve(auth, audit):
    isolation = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    guard = make_guard(min(auth["stop_epoch"],time.time()+limit),audit=True)
    assert core.read(SOURCE/"EXECUTION.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    receipt = core.read(SOURCE/"BACKUP_READBACK_RECEIPT.json")
    assert receipt["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    assert core.sha((SOURCE/"RESTORE_INDEX.json").read_bytes()) == receipt["restore_index"]["sha256"]
    root = core.read(SOURCE/"ROOT.json")
    assert root["split"] == "training_only"
    role = "audit" if audit else "main"
    original = core.read(core.BASE_RUN/SOURCE.name/f"{role}_result.json")
    assert original["row"]["root"] == root["id"] and original["policies"] == auth["policies"]
    rows = []
    for arm,(policy,expected) in enumerate(zip(("T501","T786"),original["row"]["endpoints"],strict=True)):
        guard()
        path = core.BASE_RUN/SOURCE.name/f"{root['id']}_{arm}.npz"
        rows.append(dict(policy=policy, **summaries(path,expected,original["reset"],audit,guard)))
    guard()
    return dict(state="SOUTH_INNER_PASSAGE_COVERAGE_MEASURED", summaries=rows,
                eligible_records=sum(row["eligible"] for row in rows),
                native=0,native_physics_steps=0,model_calls=0,optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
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
