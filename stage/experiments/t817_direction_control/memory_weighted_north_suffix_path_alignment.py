"""Align the four archived north-wall routes by native clock and traveled distance."""

import argparse
import io
from itertools import combinations
import json
import math
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_center_gap_carry_path_alignment import interpolate, progress
from memory_weighted_early_endpoint_commands import archived
from memory_weighted_hold_guard import make_guard
from memory_weighted_northwest_lineage_screen_recovery import scalar_clearance


DOC = core.DOC / "north_suffix_path_alignment"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
FORK = 55
START = 5500
GRID = 101
DT = .002
LABELS = ("T501", "T786", "suffix_w0", "suffix_w0.5")


def read_records(auth, role):
    records, outcomes = [], []
    for block in ("endpoint_qualification", "north_suffix"):
        r, d = core.BASE_RUN / block, core.DOC / block
        index = {row["path"]: row for row in core.read(d / "RESTORE_INDEX.json")["members"]}
        result = core.read(r / f"{role}_result.json")
        if block == "endpoint_qualification":
            root = auth["root"]
            identity = next(row for row in core.read(r / "RESET_CHECKS.json")["resets"] if row["root"] == root)
            expected = next(row["endpoints"] for row in result["rows"] if row["root"] == root)
            start_identity = {k: v for k, v in identity.items() if k != "root"}
            names = [f"{root}_{i}.npz" for i in range(2)]
        else:
            identity = core.read(r / "RESET.json")
            assert identity == start_identity and result["archived_endpoints"] == outcomes
            assert result["matched_prefix_decisions"] == FORK
            expected = result["rows"]
            names = [f"episode_{i:02d}.npz" for i in range(2)]
        for filename, outcome in zip(names, expected, strict=True):
            payload = archived(index, str((r / filename).relative_to(core.ROOT)))
            assert core.sha(payload) == outcome["file_sha256"]
            with np.load(io.BytesIO(payload), allow_pickle=False) as stored:
                keys = ("actions", "blend", "poses", "next_poses", "states", "goal", "scene", "weights",
                        "native_counts", "hold_hash", "end_flags", "max_xy", "initial_native_integration",
                        "fork_integration")
                arm = {key: stored[key] for key in keys}
                terminal = json.loads(stored["terminal_json"].tobytes()) if "terminal_json" in stored else {}
                arm["contacts"] = terminal.get("terminal_contacts")
            assert arm["scene"].item() == identity["scene_sha256"] == auth["scene_sha256"]
            assert core.sha(arm["initial_native_integration"].tobytes()) == identity["integration_sha256"]
            assert core.sha(arm["states"][0].tobytes()) == identity["initial120_sha256"]
            assert arm["goal"].tolist() == identity["goal_xy"]
            assert core.same(arm["next_poses"][:-1], arm["poses"][1:])
            assert core.same(arm["states"][1:, 117:119], arm["actions"][:-1])
            assert np.all(arm["native_counts"][:-1] == 100) and 0 < arm["native_counts"][-1] <= 100
            assert all(outcome[key] == value for key, value in core.score(arm).items())
            changed = block == "north_suffix"
            weights = np.full_like(arm["weights"], outcome["weight"])
            if changed:
                weights[:FORK] = 1.
                assert core.sha(arm["fork_integration"].tobytes()) == result["exact_fork_integration_sha256"]
            assert np.array_equal(arm["weights"], weights)
            expected_actions = np.stack([core.command(ends, w) for ends, w in zip(arm["blend"], weights, strict=True)])
            assert core.same(arm["actions"], expected_actions)
            records.append(arm)
            outcomes.append(outcome)
    assert len(records) == 4
    baseline = records[1]
    for arm in records[2:]:
        for key in ("actions", "hold_hash", "poses", "next_poses", "native_counts"):
            assert core.same(arm[key][:FORK], baseline[key][:FORK])
        assert core.same(arm["states"][:FORK+1], baseline["states"][:FORK+1])
        assert int(arm["native_counts"][:FORK].sum()) == START
    return records, outcomes


def clip(arm, end, audit):
    clock = np.r_[0, np.cumsum(arm["native_counts"])]
    poses = np.vstack((arm["poses"][:1, :2], arm["next_poses"][:, :2])).astype(np.float64)
    assert np.isfinite(poses).all()
    inside = (START < clock) & (clock < end)
    bounds = interpolate(clock, poses, np.asarray([START, end]), audit)
    return np.r_[START, clock[inside], end], np.vstack((bounds[0], poses[inside], bounds[1]))


def wall_distances(points, wall, name, audit):
    assert wall["kind"] == "box" and wall["quaternion"] == [1., 0., 0., 0.]
    if audit:
        return np.asarray([scalar_clearance(point, {name:wall}) for point in points])
    delta = np.abs(points - wall["position"][:2]) - wall["size"][:2]
    return np.linalg.norm(np.maximum(delta, 0.), axis=1) + np.minimum(delta.max(axis=1), 0.)


def pair_distances(a, b, audit):
    if audit:
        return np.asarray([math.dist(x, y) for x, y in zip(a, b, strict=True)])
    return np.linalg.norm(a-b, axis=1)


def distances_report(values):
    return dict(maximum_m=round(float(values.max()), 8), at_common_end_m=round(float(values[-1]), 8))


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    role = "audit" if audit else "main"
    guard = make_guard(min(auth["stop_epoch"], time.time()+auth[f"{role}_limit_s"])-5, audit=True)
    guard()
    atlas = core.read(core.ROOT / auth["geometry"][role])
    assert atlas["identity"]["scene_sha256"] == auth["scene_sha256"]
    name = auth["wall"]
    wall = atlas["obstacles"][name]
    records, outcomes = read_records(auth, role)
    end = min(row["physics"] for row in outcomes)
    assert end == auth["end_physics"] and auth["start_physics"] == START and auth["grid"] == GRID
    clipped = [clip(arm, end, audit) for arm in records]
    arcs = [progress(points, audit) for _, points in clipped]
    length = min(arc[-1] for arc in arcs)
    assert length > 0.
    time_query = np.linspace(START, end, GRID)
    arc_query = np.linspace(0, length, GRID)
    time_aligned, arc_aligned, rows = [], [], []
    for label, (clock, points), arc, arm, outcome in zip(LABELS, clipped, arcs, records, outcomes, strict=True):
        guard()
        time_aligned.append(interpolate(clock, points, time_query, audit))
        arc_aligned.append(interpolate(arc, np.column_stack((points, clock)), arc_query, audit))
        gaps = wall_distances(points, wall, name, audit)
        lower = np.minimum(gaps[:-1], gaps[1:]) - np.diff(arc)/2.
        last_gap, = wall_distances(arm["next_poses"][-1:, :2], wall, name, audit)
        contacts = arm["contacts"]
        obstacle_names = None
        if contacts is not None:
            obstacle_names = sorted({item[field] for item in contacts for field in ("geom1", "geom2")
                                     if item[field] in atlas["obstacles"]})
        rows.append(dict(arm=label, outcome={key:outcome[key] for key in ("safe","contact","timeout","boundary","physics")},
                         window_travel_m=round(float(arc[-1]), 8), minimum_sample_wall_m=round(float(gaps.min()), 8),
                         minimum_polyline_wall_lower_m=round(float(lower.min()), 8),
                         terminal_wall_m=round(float(last_gap), 8), terminal_contact_obstacles=obstacle_names))
    pairs = []
    for a, b in combinations(range(len(LABELS)), 2):
        time_gap = pair_distances(time_aligned[a], time_aligned[b], audit)
        arc_gap = pair_distances(arc_aligned[a][:,:2], arc_aligned[b][:,:2], audit)
        delay = float(arc_aligned[b][-1,2]-arc_aligned[a][-1,2])*DT
        pairs.append(dict(a=LABELS[a], b=LABELS[b], same_time=distances_report(time_gap),
                          same_distance=distances_report(arc_gap), b_minus_a_at_common_distance_s=round(delay,8)))
    guard()
    return dict(state="NORTH_SUFFIX_PATHS_ALIGNED", start_physics=START, end_physics=end, samples=GRID,
                common_progress_m=round(float(length),8), rows=rows, pairs=pairs,
                original_outcomes=dict(arrival=sum(x["safe"] for x in outcomes),
                                       collision=sum(x["contact"] for x in outcomes),
                                       timeout=sum(x["timeout"] for x in outcomes),
                                       boundary=sum(x["boundary"] for x in outcomes), missing=0),
                exact_prefix_physics=START, native=0, native_initializations=0, native_physics_steps=0,
                model_calls=0, sampling_calls=0, optimizer_steps=0, acceptance=0,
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
