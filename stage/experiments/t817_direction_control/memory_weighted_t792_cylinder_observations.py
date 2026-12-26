"""Compare observed cylinder returns before the archived T792 collision."""

import argparse
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard
from memory_weighted_southwest_cylinder_control_window import pull_returns
from memory_weighted_t792_rescue_path import positions
from memory_weighted_t792_single_hold_prefix import record, terminal


DOC = core.DOC / "t792_cylinder_observations"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor


def event(index, clock, travel, hits, fork):
    return dict(decision=fork+int(index), physics=int(clock[index]),
                postfork_travel_m=round(float(travel[index]), 8),
                nearest_cylinder_return=hits.get(index))


def summarize(clock, travel, hits, fork, near_m):
    if not hits:
        return dict(packets=len(clock), matched=0, unmatched=len(clock), below_1m=0,
                    first=None, closest=None, last=None)
    nearest = min(hits, key=lambda i: (hits[i]["distance_m"], i))
    return dict(packets=len(clock), matched=len(hits), unmatched=len(clock)-len(hits),
                below_1m=sum(hit["distance_m"] < near_m for hit in hits.values()),
                first=event(next(iter(hits)), clock, travel, hits, fork),
                closest=event(nearest, clock, travel, hits, fork),
                last=event(next(reversed(hits)), clock, travel, hits, fork))


def verify(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    role = "audit" if audit else "main"
    deadline = min(auth["stop_epoch"], time.time()+auth[f"{role}_limit_s"])
    guard = make_guard(deadline-5, audit=True)
    prefix = core.read(core.ROOT / auth["prefix"][role])
    contacts = core.read(core.ROOT / auth["contacts"][role])
    geometry = core.read(core.ROOT / auth["geometry"][role])
    cylinder = auth["cylinder"]
    assert geometry["identity"]["scene_sha256"] == auth["identity"]["scene_sha256"]
    obstacle = geometry["obstacles"][cylinder]
    collision_match, = contacts["arms"][0]["obstacle_matches"]
    assert collision_match["name"] == cylinder and collision_match["geometry"] == obstacle
    assert contacts["arms"][1]["obstacle_matches"] == []
    fork, fork_physics = prefix["prefix_decisions"], prefix["prefix_physics"]
    assert fork == 20 and fork_physics == 2000 and auth["near_m"] == 1.

    arms, clocks, travels, returns = [], [], [], []
    for path in auth["records"]:
        guard()
        arm = record(path)
        assert arm["record_origin"].item() == "LIVE_NATIVE"
        assert arm["task"].item() == auth["task"] and arm["seed"].tolist() == auth["seed"]
        assert bytes(arm["scene_sha256"]).hex() == auth["identity"]["scene_sha256"]
        assert core.sha(arm["initial_native_integration"].tobytes()) == auth["identity"]["integration_sha256"]
        assert core.sha(arm["states"][0].tobytes()) == auth["identity"]["initial120_sha256"]
        assert arm["task_goal_xy"].tolist() == auth["identity"]["goal_xy"]
        assert arm["states"].shape == (len(arm["poses"]), 120)
        assert np.isfinite(arm["states"][:, :48]).all()
        assert core.same(arm["states"][1:], arm["next_states"][:-1])
        assert core.same(arm["states"][1:, 117:119], arm["actions"][:-1])
        _, steps, distance = positions(arm, fork, audit)
        clocks.append(fork_physics + steps[:-1])
        travels.append(distance[:-1])
        full_returns = pull_returns(arm, obstacle, guard, audit)
        returns.append({i-fork: hit for i, hit in full_returns.items() if i >= fork})
        arms.append(arm)

    outcomes = [terminal(arm, auth["clock"], audit) for arm in arms]
    assert outcomes == prefix["outcomes"][:2]
    assert core.same(arms[0]["states"][:fork+1], arms[1]["states"][:fork+1])
    assert core.same(arms[0]["poses"][:fork+1], arms[1]["poses"][:fork+1])
    assert core.same(arms[0]["hold_sha256"][:fork], arms[1]["hold_sha256"][:fork])
    assert returns[0].get(0) == returns[1].get(0)

    def row(arm, i):
        return event(i, clocks[arm], travels[arm], returns[arm], fork)

    last = len(clocks[0])-1
    same_time = next((i for i, step in enumerate(clocks[1]) if step == clocks[0][last]), None)
    same_distance = min(range(len(travels[1])), key=lambda i: (abs(travels[1][i]-travels[0][last]), i))
    summaries = [summarize(clock, travel, hits, fork, auth["near_m"])
                 for clock, travel, hits in zip(clocks, travels, returns, strict=True)]
    guard()
    return dict(state="T792_CYLINDER_OBSERVATIONS_MEASURED", fork_physics=fork_physics,
                archived_outcomes=outcomes, postfork_windows=summaries,
                last_preimpact_packet=row(0, last),
                rescue_same_clock=None if same_time is None else row(1, same_time),
                rescue_nearest_progress=row(1, same_distance),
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
        core.write(RUN / f"{role}_result.json", verify(auth, args.audit))
