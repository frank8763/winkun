"""Identify near-obstacle histories in the fixed archived training sources."""

import argparse
import math
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core


LABEL = "wide_training_obstacle_sources"
DOC = core.DOC / LABEL
RUN = core.BASE_RUN / LABEL
SUPERVISOR = core.supervisor
FRONT = np.flatnonzero(np.abs(np.linspace(-.75 * math.pi, .75 * math.pi, 48)) <= math.radians(15))
HISTORY = 8
EXIT_ROWS = 5


def load(source, auth):
    path = core.ROOT / source["path"]
    assert core.sha(path.read_bytes()) == source["sha256"]
    keys = ("states", "actions", "native_counts", "stochastic", "seed", "end_flags", "max_abs_xy", "policy",
            "scene", "task", "step_cap", "goal", "initial_native_integration")
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in keys}
    assert data["task"].item() == source["task"] and data["scene"].item() == auth["scene"]
    assert data["policy"].item() == auth["policy"] and data["step_cap"].item() == source["cap"]
    assert data["seed"].tolist() == [source["seed"], -1]
    assert (data["stochastic"] == (source["seed"] >= 0)).all()
    counts = data["native_counts"]
    assert int(counts.sum()) == source["physics"] and (counts[:-1] == 100).all() and 0 < counts[-1] <= 100
    assert core.same(data["states"][1:, 117:119], data["actions"][:-1])
    flags = data["end_flags"]
    expected = [0, 1, 0] if source["safe"] else [0, 0, 1]
    assert not flags[:-1].any() and flags[-1].tolist() == expected and data["max_abs_xy"].max() <= 7.
    return data


def summarize(data, safe, audit):
    states = data["states"]
    if audit:
        ranges = np.array([6. * min(float(row[ray]) for ray in FRONT) for row in states])
    else:
        ranges = 6. * states[:, FRONT].astype(np.float64).min(axis=1)
    assert np.isfinite(ranges).all()
    clock = np.r_[0, np.cumsum(data["native_counts"])[:-1]]

    def first(band):
        return next((index for index, distance in enumerate(ranges) if distance <= band), None)

    def event(index):
        if index is None:
            return None
        return dict(decision=index, physics=int(clock[index]), range_m=round(float(ranges[index]), 8),
                    commands=data["actions"][index].tolist())

    near = first(.5)
    clear = None
    if near is not None:
        if audit:
            clear = next((index for index in range(near+1, len(ranges)-EXIT_ROWS+1)
                          if all(float(ranges[j]) > 1. for j in range(index, index+EXIT_ROWS))), None)
        else:
            windows = np.lib.stride_tricks.sliding_window_view(ranges > 1., EXIT_ROWS)
            candidates = np.flatnonzero(windows[near+1:].all(axis=1))
            clear = int(candidates[0]) + near + 1 if len(candidates) else None
    eligible = safe and near is not None and near >= HISTORY and clear is not None
    return dict(first_within_1m=event(first(1.)), first_within_half_m=event(near), first_clear_window=event(clear),
                minimum_front_m=round(float(ranges.min()), 8), train_history_available=eligible,
                decisions=len(states), physics=int(data["native_counts"].sum()), safe=safe)


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    rows = []
    for pair in auth["pairs"]:
        SUPERVISOR.check_resources()
        control, sampled = [load(source, auth) for source in pair]
        for key in ("initial_native_integration", "goal", "step_cap"):
            assert core.same(control[key], sampled[key])
        assert core.same(control["states"][0], sampled["states"][0])
        rows.append(dict(task=pair[0]["task"], deterministic=summarize(control, False, audit),
                         sampled=summarize(sampled, True, audit)))
    return dict(state="WIDE_TRAINING_OBSTACLE_SOURCES_MEASURED", rows=rows,
                safe_source_histories=sum(row["sampled"]["train_history_available"] for row in rows),
                native=0, native_physics_steps=0, model_calls=0, optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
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
