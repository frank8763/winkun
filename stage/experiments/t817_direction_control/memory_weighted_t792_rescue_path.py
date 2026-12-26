"""Measure spatial and clock differences in the archived T792 rescue."""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_center_gap_carry_path_alignment import GRID, interpolate, progress
from memory_weighted_hold_guard import make_guard
from memory_weighted_t792_single_hold_prefix import record, terminal
from memory_weighted_west_flank_path_separation import distances


DOC = core.DOC / "t792_rescue_path"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor


def row_distances(left, right, audit):
    if audit:
        return np.asarray([math.dist(a, b) for a, b in zip(left, right, strict=True)])
    return np.linalg.norm(left - right, axis=1)


def positions(arm, fork, audit):
    poses = np.vstack((arm["poses"][fork:], arm["next_poses"][-1]))
    assert poses.shape == (len(arm["native_counts"]) - fork + 1, 3)
    assert np.isfinite(poses).all() and core.same(arm["poses"][1:], arm["next_poses"][:-1])
    xy = poses[:, :2]
    relative_steps = np.r_[0, np.cumsum(arm["native_counts"][fork:])]
    travel = progress(xy, audit)
    return poses, relative_steps, travel


def align(paths, audit):
    by_arc, by_clock = [], []
    last_arc = min(travel[-1] for _, _, travel in paths)
    last_step = min(steps[-1] for _, steps, _ in paths)
    assert last_arc > 0. and last_step > 0
    grid_m = np.linspace(0., last_arc, GRID)
    grid_steps = np.linspace(0., last_step, GRID)
    for poses, steps, travel in paths:
        distinct = np.r_[True, np.diff(travel) > 0.]
        by_arc.append(interpolate(travel[distinct], np.column_stack((poses[:, :2], steps))[distinct], grid_m, audit))
        by_clock.append(interpolate(steps, poses[:, :2], grid_steps, audit))
    space_gap = row_distances(by_arc[0][:, :2], by_arc[1][:, :2], audit)
    clock_gap = row_distances(*by_clock, audit)
    return dict(samples=GRID, common_progress_m=round(float(last_arc), 8), common_postfork_physics=int(last_step),
                max_same_progress_gap_m=round(float(space_gap.max()), 8),
                last_same_progress_gap_m=round(float(space_gap[-1]), 8),
                last_same_progress_delay_s=round(float(by_arc[1][-1, 2]-by_arc[0][-1, 2])*.002, 8),
                max_same_clock_gap_m=round(float(clock_gap.max()), 8),
                last_same_clock_gap_m=round(float(clock_gap[-1]), 8))


def first_decision_separation(paths, fork, physics, audit):
    common_decisions = min(len(poses) - 1 for poses, _, _ in paths)
    assert core.same(paths[0][1][:common_decisions], paths[1][1][:common_decisions])
    gap = row_distances(*(poses[:common_decisions, :2] for poses, _, _ in paths), audit)
    result = {}
    for threshold in (.01, .05):
        i = next((i for i, distance in enumerate(gap) if distance > threshold), None)
        result[str(threshold)] = None if i is None else dict(
            decision=fork+i, physics=physics+int(paths[0][1][i]), gap_m=round(float(gap[i]), 8))
    return result


def contacts(arm, atlas):
    saved = json.loads(arm["terminal_json"].tobytes())
    pairs = sorted({tuple(sorted((row["geom1"], row["geom2"]))) for row in saved["terminal_contacts"]
                    if isinstance(row.get("geom1"), str) and isinstance(row.get("geom2"), str)})
    identified = sorted({name for pair in pairs for name in pair if name in atlas})
    return dict(contact_record_rows=len(saved["terminal_contacts"]), named_pairs=[list(pair) for pair in pairs],
                matched_static_obstacles=[dict(name=name, **atlas[name]) for name in identified])


def verify(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    role = "audit" if audit else "main"
    guard = make_guard(min(auth["stop_epoch"], time.time() + auth[f"{role}_limit_s"]) - 5, audit=True)
    prefix = core.read(core.ROOT / auth["prefix"][role])
    atlas = core.read(core.ROOT / auth["geometry"][role])
    fork, physics = prefix["prefix_decisions"], prefix["prefix_physics"]
    assert prefix["conditional_pairs"] == 1 and fork == 20 and physics == 2000
    assert atlas["identity"]["scene_sha256"] == auth["identity"]["scene_sha256"]
    arms = []
    for path in auth["records"]:
        guard()
        arm = record(path)
        assert arm["task"].item() == auth["task"] and arm["seed"].tolist() == auth["seed"]
        assert bytes(arm["scene_sha256"]).hex() == auth["identity"]["scene_sha256"]
        assert core.sha(arm["initial_native_integration"].tobytes()) == auth["identity"]["integration_sha256"]
        assert arm["task_goal_xy"].tolist() == auth["identity"]["goal_xy"]
        arms.append(arm)
    baseline, rescue = arms
    assert [terminal(arm, auth["clock"], audit) for arm in arms] == prefix["outcomes"][:2]
    assert core.same(baseline["poses"][fork], rescue["poses"][fork])
    assert core.same(baseline["actions"][:fork], rescue["actions"][:fork])
    assert core.same(baseline["hold_sha256"][:fork], rescue["hold_sha256"][:fork])
    for arm, key in zip(arms, ("baseline", "intervention"), strict=True):
        assert arm["actions"][fork].tolist() == prefix["action"][key]
    paths = [positions(arm, fork, audit) for arm in arms]
    report = align(paths, audit)
    first = first_decision_separation(paths, fork, physics, audit)
    after_a, after_b = (poses[1] for poses, _, _ in paths)
    impact, arrived = (poses[-1, :2] for poses, _, _ in paths)
    impact_gap, = distances(impact[None], paths[1][0][:, :2], guard, audit)
    yaw = math.atan2(math.sin(after_b[2]-after_a[2]), math.cos(after_b[2]-after_a[2]))
    goal = np.asarray(auth["identity"]["goal_xy"])
    goal_minima = []
    for arm in arms:
        poses = np.vstack((arm["poses"][:, :2], arm["next_poses"][-1, :2]))
        goal_minima.append(round(float(row_distances(poses, np.broadcast_to(goal, poses.shape), audit).min()), 8))
    obstacle = [contacts(arm, atlas["obstacles"]) for arm in arms]
    guard()
    return dict(state="T792_RESCUE_PATH_MEASURED", fork_physics=physics, alignment=report,
                first_decision_separation=first, after_hold_xy_gap_m=round(math.dist(after_a[:2], after_b[:2]), 8),
                after_hold_yaw_change_deg=round(math.degrees(yaw), 8),
                rescue_path_min_distance_to_collision_reference_m=round(float(impact_gap), 8),
                terminal_xy_distance_m=round(math.dist(impact, arrived), 8),
                minimum_recorded_goal_distance_m=goal_minima, terminal_contact_records=obstacle,
                terminal_position_xy=[impact.tolist(), arrived.tolist()], original_outcomes=prefix["outcomes"][:2],
                postfork_distance_m=[round(float(travel[-1]), 8) for _, _, travel in paths],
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
