"""Check two archived safe training entries for low drive and forward proximity."""

import argparse
from itertools import groupby
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_center_gap_collision_trace import FRONT
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "south_passage_front_drive_support"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
ENDPOINTS = "south_inner_passage_endpoints"
COVERAGE = "south_inner_passage_coverage"


def screen(path, end, cover, identity, index, limit, guard, audit):
    assert end["safe"] and end["file_sha256"] == cover["archive_sha256"] == core.sha(path.read_bytes())
    with np.load(path, allow_pickle=False) as data:
        assert data["scene"].item() == identity["scene_sha256"] and data["goal"].tolist() == identity["goal_xy"]
        assert core.sha(data["initial_native_integration"].tobytes()) == identity["integration_sha256"]
        assert core.sha(data["states"][0].tobytes()) == identity["initial120_sha256"]
        assert data["end_flags"][-1].tolist() == [0,1,0] and not data["end_flags"][:-1].any()
        assert data["max_xy"].max() <= 7. and np.all(data["weights"] == index)
        assert core.same(data["actions"], data["blend"][:, index])
        assert core.same(data["next_poses"][:-1], data["poses"][1:])
        assert core.same(data["states"][1:,117:119], data["actions"][:-1])
        cutoff = cover["exit_decision"]
        assert cutoff and len(cover["rows"]) == cutoff
        assert all(row["actual_command"] == data["actions"][row["decision"]].tolist() for row in cover["rows"])
        assert np.all(data["poses"][:cutoff, 1] <= -1.50) and data["poses"][cutoff,1] > -1.50
        states = data["states"][:cutoff, :48]
        commands = data["actions"][:cutoff]
        counts = data["native_counts"]
        assert len(counts) == end["decisions"] and int(counts.sum()) == end["physics"]
        assert np.all(counts[:cutoff] == 100)
    assert np.isfinite(states).all() and np.isfinite(commands).all()
    guard()
    if audit:
        forward = np.asarray([min(float(row[beam]) * 6. for beam in FRONT) for row in states])
        low = np.asarray([float(command[0]) <= limit for command in commands], dtype=bool)
    else:
        forward = 6. * states[:, FRONT].astype(np.float64).min(axis=1)
        low = commands[:, 0].astype(np.float64) <= limit
    near = forward <= 1.
    hit = near & low
    longest = max((sum(1 for _ in group) for okay, group in groupby(hit) if okay), default=0)
    near_drive = commands[near,0]
    return dict(policy=cover["policy"], terminal="arrival", physics=end["physics"], exit_decision=cutoff,
                forward_min_m=round(float(forward.min()), 8), lowest_drive=float(commands[:,0].min()),
                lowest_drive_in_near=float(near_drive.min()) if len(near_drive) else None,
                near_front_count=int(near.sum()), low_drive_count=int(low.sum()), joint_count=int(hit.sum()),
                longest_joint=longest, eligible=longest>=8,
                joint_decisions=np.flatnonzero(hit).tolist())


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    role = "audit" if audit else "main"
    guard = make_guard(min(auth["stop_epoch"], time.time() + auth[f"{role}_limit_s"]), audit=True)
    guard()
    root = core.read(core.DOC / ENDPOINTS / "ROOT.json")
    assert root["split"] == "training_only"
    end = core.read(core.BASE_RUN / ENDPOINTS / f"{role}_result.json")
    cover = core.read(core.BASE_RUN / COVERAGE / f"{role}_result.json")
    local = core.read(core.BASE_RUN / "center_gap_drive_hold_mapping_repair" / f"{role}_result.json")
    assert local["alternate_command"][0] == auth["drive_cap"] and local["held"] == 100
    assert end["row"]["root"] == root["id"] and end["policies"] == auth["policies"]
    rows = []
    for i, (endpoint, event) in enumerate(zip(end["row"]["endpoints"], cover["summaries"], strict=True)):
        path = core.BASE_RUN / ENDPOINTS / f"{root['id']}_{i}.npz"
        rows.append(screen(path, endpoint, event, end["reset"], i, auth["drive_cap"], guard, audit))
    guard()
    return dict(state="SOUTH_PASSAGE_FRONT_DRIVE_SUPPORT_MEASURED", root=root["id"], drive_cap=auth["drive_cap"],
                rows=rows, eligible=sum(row["eligible"] for row in rows),
                native=0, native_physics_steps=0, model_calls=0, sampling_calls=0, optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC / "AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN / f"{role}_result.json", solve(auth, args.audit))
