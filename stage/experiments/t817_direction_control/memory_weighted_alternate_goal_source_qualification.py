"""Check whether either fixed safe archive covers the observed approach headings."""

import argparse
from itertools import groupby
from pathlib import Path
import time

import memory_weighted_approach_transfer_support as transfer
import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "alternate_goal_source_qualification"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
ROOTS = ("train_reverse_south", "train_reverse_center")
MIN_RUN = 8


def longest_run(mask, audit):
    if not audit:
        return max((sum(on for on in run) for value, run in groupby(mask) if value), default=0)
    current = longest = 0
    for member in mask:
        current = current + 1 if member else 0
        longest = max(longest, current)
    return longest


def solve(auth, audit):
    isolation = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    guard = make_guard(min(auth["stop_epoch"], time.time()+limit), audit=True)
    assert tuple(row["role"] for row in auth["records"]) == ROOTS
    assert auth["minimum_consecutive_rows"] == MIN_RUN
    lo, hi = auth["northeast_heading_range_deg"]
    assert -180 <= lo <= hi < 0
    results = []
    for item in auth["records"]:
        guard()
        assert item["safe"]
        observed, headings = transfer.readout(item, audit)
        mask = [lo <= heading <= hi for heading in headings]
        longest = longest_run(mask, audit)
        results.append(dict(observed, decisions_in_band=len(headings),
                            heading_range_deg=[min(headings), max(headings)] if headings else None,
                            interval_matches=sum(mask), longest_match=longest, eligible=longest >= MIN_RUN))
    guard()
    return dict(state="ALTERNATE_GOAL_SAFE_SOURCE_COVERAGE_MEASURED",
                interval=[lo, hi], rows=results, eligible_sources=sum(row["eligible"] for row in results),
                native=0, native_physics_steps=0, model_calls=0, optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolation)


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
