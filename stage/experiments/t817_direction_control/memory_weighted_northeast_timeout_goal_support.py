"""Screen complete northeast training timeout records for one prospective goal."""

import argparse
import math
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard
from memory_weighted_west_flank_path_separation import distances


LABEL = "northeast_timeout_goal_support"
DOC = core.DOC / LABEL
RUN = core.BASE_RUN / LABEL
SOURCE = "reverse_qualification"
ROOT_ID = "train_reverse_east"
SUPERVISOR = core.supervisor


def load_trace(root, endpoint, index):
    path = core.BASE_RUN / SOURCE / f"{ROOT_ID}_{index}.npz"
    assert core.sha(path.read_bytes()) == endpoint["file_sha256"]
    assert endpoint["timeout"] and not any(endpoint[key] for key in ("contact", "reached", "boundary", "safe"))
    assert endpoint["weight"] == index and endpoint["physics"] == root["cap"] == 40000

    with np.load(path, allow_pickle=False) as stored:
        flags = stored["end_flags"]
        assert flags[-1].tolist() == [0, 0, 1] and not flags[:-1].any()
        assert stored["goal"].tolist() == root["goal"]
        assert stored["max_xy"].max() <= 7.0
        assert np.all(stored["weights"] == index)
        assert core.same(stored["poses"][1:], stored["next_poses"][:-1])
        counts = stored["native_counts"]
        assert len(counts) == len(flags) == endpoint["decisions"] == 400
        assert np.all(counts == 100)
        poses = np.vstack([stored["poses"][:, :2], stored["next_poses"][-1:, :2]]).astype(np.float64)
        assert np.isfinite(poses).all()
        assert math.isclose(math.dist(poses[-1], root["goal"]), endpoint["final_distance_m"], abs_tol=1e-7)
        reset = core.sha(stored["initial_native_integration"].tobytes())
        scene = stored["scene"].item()

    return poses, np.r_[0, np.cumsum(counts)], reset, scene


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    role = "audit" if audit else "main"
    limit = auth[f"{role}_limit_s"]
    guard = make_guard(min(auth["stop_epoch"], time.time() + limit), audit=True)
    guard()
    roots = core.read(core.DOC / SOURCE / "ROOTS.json")
    assert roots["state"] == "NEW_TRAINING_ONLY_ROUTE_FAMILIES_LOCKED_BEFORE_EXECUTION"
    root, = [row for row in roots["roots"] if row["id"] == ROOT_ID]
    prior = core.read(core.BASE_RUN / SOURCE / f"{role}_result.json")
    assert prior["policies"] == auth["policies"]
    pair, = [row for row in prior["rows"] if row["root"] == ROOT_ID]
    assert pair["family"] == root["family"] and not pair["qualifies_safe_vs_nonarrival"]
    control, treatment = [load_trace(root, endpoint, index) for index, endpoint in enumerate(pair["endpoints"])]
    assert control[2:] == treatment[2:] and core.same(control[0][0], treatment[0][0])
    path, clock = treatment[:2]
    decisions = path[:-1]
    if audit:
        eligible = np.asarray([
            i for i, point in enumerate(decisions)
            if math.dist(point, root["start"]) >= 1.30 and math.dist(point, root["goal"]) > 0.65
        ], dtype=np.int64)
    else:
        eligible = np.flatnonzero(
            (np.linalg.norm(decisions - root["start"], axis=1) >= 1.30)
            & (np.linalg.norm(decisions - root["goal"], axis=1) > 0.65)
        )
    gaps = distances(decisions[eligible], control[0], guard, audit) if len(eligible) else np.array([])
    hits = np.flatnonzero(gaps > 0.20)
    proposal = None
    if len(hits):
        first = int(hits[0])
        i = int(eligible[first])
        proposal = dict(decision=i, physics=int(clock[i]), goal_xy=decisions[i].tolist(),
                        nearest_control_polyline_m=round(float(gaps[first]), 8))
    guard()
    return dict(
        state="NORTHEAST_TIMEOUT_GOAL_SUPPORT_MEASURED",
        family=root["family"], root=ROOT_ID, reset_sha256=control[2], scene_sha256=control[3],
        original_archives=[arm["file_sha256"] for arm in pair["endpoints"]],
        original_outcomes=dict(arrival=0, collision=0, timeout=2, boundary=0, missing=0),
        considered=len(eligible), control_vertices=len(control[0]),
        max_nearest_control_polyline_m=round(float(gaps.max()), 8) if len(gaps) else None,
        proposal=proposal, native=0, native_physics_steps=0, model_calls=0, sampling_calls=0, optimizer_steps=0,
        elapsed_seconds=time.monotonic() - started, isolation_sampled_seconds=isolated,
    )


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
