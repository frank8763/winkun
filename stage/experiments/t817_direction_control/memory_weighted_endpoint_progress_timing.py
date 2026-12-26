"""Check the fixed north-wall progress anchor across eight archived training roots."""

import argparse
from collections import Counter
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_fork as core
from memory_weighted_center_gap_carry_path_alignment import progress
from memory_weighted_early_endpoint_commands import archived, read_arm
from memory_weighted_hold_guard import make_guard
from memory_weighted_north_suffix_path_alignment import clip
from memory_weighted_north_suffix_path_alignment_resource_recovery import supervise_role


DOC = core.DOC / "endpoint_progress_timing"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
START, END = 5500, 15093
DT = .002
DISTANCE = 2.65044860
MATCH_DELAY = 1.29702772
OUTCOMES = ("safe", "contact", "timeout", "boundary", "missing")


def arc_position(arm, arc, clock, positions, audit):
    if arc[-1] < DISTANCE:
        return None
    if audit:
        upper = next(i for i, distance in enumerate(arc) if distance >= DISTANCE)
    else:
        upper = int(np.searchsorted(arc, DISTANCE, side="left"))
    lower = upper - 1
    assert lower >= 0 and arc[upper] > arc[lower]
    fraction = (DISTANCE - arc[lower]) / (arc[upper] - arc[lower])
    physics = float(clock[lower] + fraction * (clock[upper] - clock[lower]))
    position = positions[lower] + fraction * (positions[upper] - positions[lower])
    step = int(clock[lower])
    hold, remainder = divmod(step, 100)
    assert remainder == 0 and step <= physics <= step + arm["native_counts"][hold]
    before, after = arm["poses"][hold], arm["next_poses"][hold]
    if audit:
        displacement = math.dist(before[:2], after[:2])
    else:
        displacement = float(np.linalg.norm(after[:2].astype(np.float64) - before[:2]))
    seconds = float(arm["native_counts"][hold])*DT
    yaw_delta = math.remainder(float(after[2]) - float(before[2]), math.tau)
    yaw = float(before[2]) + (physics-step)*DT/seconds*yaw_delta
    return dict(hold=hold, physics=physics, position=position, yaw=yaw,
                reference_speed_m_s=displacement/seconds, action=arm["actions"][hold].astype(np.float64))


def summarize_pair(root, family, arms, end_states, audit):
    travels, anchors = [], []
    for arm in arms:
        clock, positions = clip(arm, END, audit)
        assert int(clock[0]) == START and int(clock[-1]) == END
        arc = progress(positions, audit)
        travels.append(round(float(arc[-1]), 8))
        anchors.append(arc_position(arm, arc, clock, positions, audit))
    pair = None
    if all(anchor is not None for anchor in anchors):
        a, b = anchors
        pair = dict(delay_s=round((b["physics"]-a["physics"])*DT, 8),
                    xy_separation_m=round(math.dist(a["position"], b["position"]), 8),
                    t786_minus_t501_yaw_deg=round(math.degrees(math.remainder(b["yaw"]-a["yaw"], math.tau)), 8),
                    t786_minus_t501_drive_steer=(b["action"]-a["action"]).round(10).tolist(),
                    t786_minus_t501_speed_m_s=round(b["reference_speed_m_s"]-a["reference_speed_m_s"], 8))
    end = []
    for anchor in anchors:
        if anchor is None:
            end.append(None)
        else:
            end.append(dict(hold=anchor["hold"], physics=round(anchor["physics"], 6),
                            position_m=anchor["position"].round(8).tolist(),
                            yaw_deg=round(math.degrees(anchor["yaw"]), 8),
                            reference_speed_m_s=round(anchor["reference_speed_m_s"], 8),
                            action=anchor["action"].tolist()))
    return dict(root=root, family=family, terminal=end_states, window_travel_m=travels,
                anchor_by_arm=end, pair=pair)


def solve(auth, role, isolated):
    started = time.monotonic()
    audit = role == "audit"
    guard = make_guard(min(auth["stop_epoch"], time.time()+auth[f"{role}_limit_s"])-5, audit=True)
    assert (auth["start_physics"], auth["end_physics"], auth["anchor_m"], auth["near_delay_s"]) == (
        START, END, DISTANCE, MATCH_DELAY)
    previous = core.read(core.ROOT / auth["early_controls"][role])
    roles = core.read(core.ROOT / auth["role_source"][role])
    allowed = {(row["root"], row["family"]) for row in roles["checked"] if row["role"] == "clear_in_fixed_scope"}
    rows = []
    for label in auth["blocks"]:
        d, r = core.DOC/label, core.BASE_RUN/label
        index = {row["path"]:row for row in core.read(d/"RESTORE_INDEX.json")["members"]}
        identities = core.read(r/"RESET_CHECKS.json")["resets"]
        result = core.read(r/f"{role}_result.json")
        for row, identity in zip(result["rows"], identities, strict=True):
            guard()
            root, family = row["root"], row["family"]
            assert identity["root"] == root and (root, family) in allowed
            arms, end_states = [], []
            for arm, endpoint in enumerate(row["endpoints"]):
                path = str((r/f"{root}_{arm}.npz").relative_to(core.ROOT))
                record, clock, ending = read_arm(archived(index, path), identity, endpoint, arm)
                assert clock[-1] >= END
                arms.append(record)
                end_states.append(ending)
            rows.append(summarize_pair(root, family, arms, end_states, audit))
    assert len(rows) == 8 and [(row["root"], row["terminal"]) for row in rows] == [
        (row["root"], row["terminal"]) for row in previous["rows"]]
    north, = (row for row in rows if row["family"] == "north_wall_top_pass_westbound")
    assert north["pair"] and abs(north["pair"]["delay_s"] - 1.49702772) <= 1e-6
    covered = Counter()
    peers, reverse = [], []
    for row in rows:
        if row["pair"] is None or row is north:
            continue
        group = "both_arrived" if row["terminal"] == ["safe","safe"] else "both_failed"
        assert group == "both_arrived" or "safe" not in row["terminal"]
        covered[group] += 1
        delay = row["pair"]["delay_s"]
        if delay >= MATCH_DELAY:
            peers.append(row["root"])
        if delay <= -MATCH_DELAY:
            reverse.append(row["root"])
    if peers:
        screen = "TIMING_ALONE_NOT_DISCRIMINATIVE"
    elif min(covered["both_arrived"], covered["both_failed"]) >= 2:
        screen = "NO_COMPARABLE_SAME_DIRECTION_DELAY_IN_FIXED_PANEL"
    else:
        screen = "INSUFFICIENT_COMPARABLE_COVERAGE"
    guard()
    counts = Counter(outcome for row in rows for outcome in row["terminal"])
    return dict(state="FIXED_PROGRESS_TIMING_AUDITED", rows=rows, screen=screen,
                source_window_physics=[START, END], anchor_m=DISTANCE,
                both_arrived_covered=covered["both_arrived"], both_failed_covered=covered["both_failed"],
                comparable_same_direction_roots=peers, comparable_reverse_roots=reverse,
                original_outcomes={name:counts[name] for name in OUTCOMES},
                native=0, native_initializations=0, native_physics_steps=0, model_calls=0,
                sampling_calls=0, optimizer_steps=0, acceptance=0,
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC/"AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        with patch.object(SUPERVISOR, "run_once", supervise_role):
            SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        p = core.read(RUN/"PROGRESS.json")
        gate = p["role_isolation"][role]
        assert p["supervisor_pid"] == os.getppid()
        assert gate["sampled_seconds"] >= 30 and auth["start_epoch"] <= gate["end_epoch"] < auth["stop_epoch"]
        seconds = gate["sampled_seconds"]
        if any(SUPERVISOR.overlapping_pids().values()):
            seconds = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
        core.write(RUN/f"{role}_result.json", solve(auth, role, seconds))
