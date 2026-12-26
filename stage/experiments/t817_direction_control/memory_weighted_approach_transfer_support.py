"""Compare archived goal-relative heading coverage at fixed approach bands."""

import argparse
import math
from pathlib import Path
import time

import numpy as np

import memory_weighted_approach_alignment as alignment
import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "approach_transfer_support"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor


def readout(item, audit):
    path = core.ROOT / item["path"]
    assert core.sha(path.read_bytes()) == item["sha256"]
    with np.load(path, allow_pickle=False) as record:
        assert record["scene"].item() == item["scene_sha256"]
        assert record["goal"].tolist() == item["goal"]
        assert core.sha(record["initial_native_integration"].tobytes()) == item["reset_sha256"]
        assert core.sha(record["states"][0].tobytes()) == item["initial120_sha256"]
        assert core.same(record["states"][1:, 117:119], record["actions"][:-1])
        flags = [0, 1, 0] if item["safe"] else [0, 0, 1]
        assert not record["end_flags"][:-1].any() and record["end_flags"][-1].tolist() == flags
        assert int(record["native_counts"].sum()) == item["physics"]
        assert record["max_xy" if "max_xy" in record else "max_abs_xy"].max() <= 7.
        d, theta = alignment.geometry(record["poses"], record["goal"], audit)
        theta = theta.round(8)

        def first(band):
            hits = np.flatnonzero(d <= band)
            if not len(hits):
                return None
            i = int(hits[0])
            return dict(decision=i, distance_m=round(float(d[i]), 8),
                        heading_deg=float(theta[i]), command=record["actions"][i].tolist())

        outer, inner = (first(band) for band in (1.30, .65))
        rows = []
        if outer and inner:
            assert outer["decision"] <= inner["decision"]
            rows = theta[outer["decision"]:inner["decision"]+1].tolist()
        return dict(role=item["role"], terminal="safe_arrival" if item["safe"] else "timeout",
                    physics=item["physics"], outer=outer, inner=inner), rows


def solve(auth, audit):
    isolation = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    guard = make_guard(min(auth["stop_epoch"], time.time()+limit), audit=True)
    rows = []
    for item in auth["records"]:
        guard()
        rows.append(readout(item, audit))
    assert len(rows) == 5
    train = [theta for _, track in rows[:2] for theta in track]
    supported = all(track for _, track in rows[:2]) and max(train)-min(train) <= 180
    span = [min(train), max(train)] if supported else None
    summaries = []
    for row, track in rows:
        row["between_bands_rows"] = len(track)
        row["between_bands_min_max_deg"] = [min(track), max(track)] if track else None
        row["rows_outside_training_heading_span"] = (
            sum(theta < span[0] or theta > span[1] for theta in track) if supported and track else None)
        summaries.append(row)
    assert train == [] or all(math.isfinite(theta) for theta in train)
    guard()
    return dict(state="ARCHIVED_APPROACH_HEADING_COVERAGE_MEASURED", rows=summaries, source_heading_span_deg=span,
                native=0,native_physics_steps=0, model_calls=0, optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolation)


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
        core.write(RUN / f"{role}_result.json", solve(auth,args.audit))
