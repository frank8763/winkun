"""Check two fixed safe training histories for slow frontal-approach support."""

import argparse
from itertools import groupby
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_center_gap_collision_trace import FRONT
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "independent_front_drive_sources"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
SOURCE = "reverse_qualification"


def support(item, endpoint, limit, audit):
    path = core.ROOT / item["path"]
    assert core.sha(path.read_bytes()) == item["sha256"] == endpoint["file_sha256"]
    reset = item["identity"]
    with np.load(path, allow_pickle=False) as data:
        assert data["scene"].item() == reset["scene_sha256"] and data["goal"].tolist() == reset["goal_xy"]
        assert core.sha(data["states"][0].tobytes()) == reset["initial120_sha256"]
        assert core.sha(data["initial_native_integration"].tobytes()) == reset["integration_sha256"]
        assert data["end_flags"][-1].tolist() == [0,1,0] and not data["end_flags"][:-1].any()
        assert data["max_xy"].max() <= 7 and np.all(data["weights"] == 1.)
        assert core.same(data["actions"], data["blend"][:,1])
        assert core.same(data["states"][1:,117:119], data["actions"][:-1])
        assert core.same(data["poses"][1:], data["next_poses"][:-1])
        states, commands, counts = (data[key] for key in ("states","actions","native_counts"))
    assert endpoint["safe"] and int(counts.sum()) == endpoint["physics"] and len(counts) == endpoint["decisions"]
    if audit:
        forward = np.asarray([min(float(row[j])*6. for j in FRONT) for row in states])
        low = np.asarray([float(row[0]) <= limit for row in commands])
    else:
        forward = 6. * states[:,FRONT].astype(np.float64).min(axis=1)
        low = commands[:,0].astype(np.float64) <= limit
    near = forward <= 1.0
    joint = near & low
    longest = max((sum(1 for _ in group) for hit,group in groupby(joint) if hit),default=0)
    first = next((i for i in range(len(joint)-7) if joint[i:i+8].all()),None)
    return dict(root=item["root"],family=item["family"],physics=int(counts.sum()),decisions=len(counts),
                forward_min_m=round(float(forward.min()),8), near_count=int(near.sum()),low_count=int(low.sum()),
                joint_count=int(joint.sum()), longest_joint=longest, first_window_start=first)


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    role = "audit" if audit else "main"
    guard = make_guard(min(auth["stop_epoch"],time.time()+auth[f"{role}_limit_s"]),audit=True)
    prior = core.read(core.BASE_RUN / SOURCE / f"{role}_result.json")
    assert prior["policies"] == auth["policies"]
    summary = []
    for item in auth["sources"]:
        guard()
        row, = [row for row in prior["rows"] if row["root"]==item["root"]]
        assert row["family"]==item["family"]
        summary.append(support(item,row["endpoints"][1],auth["drive_cap"],audit))
    guard()
    return dict(state="INDEPENDENT_FRONT_DRIVE_SOURCES_MEASURED",rows=summary,
                eligible=sum(row["first_window_start"] is not None for row in summary),
                native=0,native_physics_steps=0,model_calls=0,sampling_calls=0,optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise",action="store_true")
    modes.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC/"AUTHORIZATION.json")
    SUPERVISOR.DOC,SUPERVISOR.RUN,SUPERVISOR.ENTRY=DOC,RUN,Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE=auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP=True
        SUPERVISOR.main()
    else:
        role="audit" if args.audit else "main"
        core.write(RUN/f"{role}_result.json",solve(auth,args.audit))
