"""Measure the attainable frozen mixture command range on fixed archived histories."""

import argparse
import math
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_center_gap_collision_trace import read_record
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "center_gap_mixture_range"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor


def closest_steer(commands, wheel_cap, max_wheel, actual_steer):
    raw_cap = 2. * math.sqrt(wheel_cap / max_wheel) - 1.
    first, second = commands[:, 0]
    if first == second:
        lo, hi = 0., 1.
    else:
        crossing = (raw_cap - first) / (second - first)
        lo, hi = (0., min(1., crossing)) if first < second else (max(0., crossing), 1.)
    assert lo <= hi
    a, b = commands[:, 1]
    left, right = sorted(((1. - lo)*a + lo*b, (1. - hi)*a + hi*b))
    return max(left - actual_steer, actual_steer - right, 0.)


def physical_endpoints(commands, mapping, audit):
    if audit:
        wheels, angles = [], []
        for pair in commands:
            wheels.append([(.5 * (float(drive) + 1.))**2 * mapping["max_wheel"] for drive, _ in pair])
            angles.append([float(steer) * mapping["max_steer"] for _, steer in pair])
        return np.asarray(wheels), np.asarray(angles)
    return (.5 * (commands[:, :, 0] + 1.))**2 * mapping["max_wheel"], commands[:, :, 1] * mapping["max_steer"]


def window(record, events, arm, mapping, wheel_cap, audit):
    begin, stop = (events[name] for name in ("first_within_1m", "first_within_half_m"))
    lo, hi = begin["decision"], stop["decision"]
    assert 0 <= lo <= hi < events["continuous_from_first"]
    assert begin["range_m"] <= 1. and stop["range_m"] <= .5
    clock = np.r_[0, np.cumsum(record["native_counts"])]
    for event in (begin, stop):
        at = event["decision"]
        assert event["step"] == clock[at]
        assert event["applied"] == record["actions"][at].tolist()
        assert event["both_endpoints"] == record["blend"][at].tolist()
    blend = record["blend"][lo:hi+1].astype(np.float64)
    assert np.isfinite(blend).all() and np.abs(blend).max() <= 1.
    wheel, steer = physical_endpoints(blend, mapping, audit)
    wheel_low, wheel_high = wheel.min(axis=1), wheel.max(axis=1)
    steer_low, steer_high = steer.min(axis=1), steer.max(axis=1)
    supported = wheel_low <= wheel_cap
    rows = []
    for i, commands in enumerate(blend):
        delta = None
        if supported[i]:
            delta = closest_steer(commands, wheel_cap, mapping["max_wheel"], commands[arm, 1])
            delta = round(float(delta) * mapping["max_steer"], 10)
        rows.append(dict(decision=lo+i, lower_wheel_request=round(float(wheel_low[i]), 10),
                         upper_wheel_request=round(float(wheel_high[i]), 10),
                         lower_steer_rad=round(float(steer_low[i]), 10),
                         upper_steer_rad=round(float(steer_high[i]), 10),
                         minimum_steer_change_at_cap_rad=delta))
    return dict(arm=arm, range_decisions=[lo, hi], decisions=len(rows), terminal="collision",
                smallest_wheel_request=round(float(wheel_low.min()), 10),
                max_wheel_reduction_from_actual=round(float((wheel[:, arm] - wheel_low).max()), 10),
                largest_same_history_steer_span_rad=round(float((steer_high - steer_low).max()), 10),
                half_wheel_supported=int(supported.sum()), by_decision=rows)


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    role = "audit" if audit else "main"
    guard = make_guard(min(auth["stop_epoch"], time.time() + auth[f"{role}_limit_s"]), audit=True)
    guard()
    events = core.read(core.BASE_RUN / "center_gap_collision_trace_recovery" / f"{role}_result.json")["rows"]
    response = core.read(core.BASE_RUN / "center_gap_drive_hold_mapping_repair" / f"{role}_result.json")
    assert response["held"] == 100 and response["decision"] == events[1]["first_within_half_m"]["decision"] == 43
    assert response["alternate_mapping"][0] == response["original_mapping"][0]
    assert response["cylinder_center_change_m"] > response["original_cylinder_center_change_m"]
    assert response["alternate_mapping"][1] == auth["wheel_cap"]
    rows = []
    for source, history in zip(auth["sources"], events, strict=True):
        guard()
        record = read_record(source, auth["identity"])
        rows.append(window(record, history, source["arm"], auth["mapping"], auth["wheel_cap"], audit))
    assert rows[1]["by_decision"][-1]["lower_wheel_request"] == rows[1]["by_decision"][-1]["upper_wheel_request"]
    guard()
    return dict(state="CENTER_GAP_MIXTURE_RANGE_MEASURED", rows=rows, wheel_cap=auth["wheel_cap"],
                half_wheel_supported=sum(row["half_wheel_supported"] for row in rows),
                complete_pair_outcomes=dict(arrival=0, collision=2, timeout=0, boundary=0, missing=0),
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
