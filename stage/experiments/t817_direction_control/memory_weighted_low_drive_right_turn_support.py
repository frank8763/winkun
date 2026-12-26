"""Check joint action and approach coverage on four completed training records."""

import argparse
from itertools import groupby
from pathlib import Path
import time

import numpy as np

import memory_weighted_approach_alignment as alignment
import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "low_drive_right_turn_support"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor


def extent(mask, audit):
    if not audit:
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        return int(mask.sum()), int(np.max(edges[1::2] - edges[::2], initial=0))
    runs = [sum(run) for matches, run in groupby(mask.tolist()) if matches]
    return sum(runs), max(runs, default=0)


def summarize(item, audit):
    path = core.ROOT / item["path"]
    assert core.sha(path.read_bytes()) == item["sha256"]
    with np.load(path, allow_pickle=False) as record:
        assert record["goal"].tolist() == item["goal"]
        assert int(record["native_counts"].sum()) == item["steps"]
        assert not record["end_flags"][:-1].any() and record["end_flags"][-1].tolist() == [0, 1, 0]
        identity = [record["scene"].item(), core.sha(record["initial_native_integration"].tobytes()),
                    core.sha(record["states"][0].tobytes())]
        actions = record["actions"].astype(np.float64)
        assert core.same(record["states"][1:, 117:119], record["actions"][:-1])
        assert actions.shape == (len(record["poses"]), 2) and np.isfinite(actions).all()
        distance, heading = alignment.geometry(record["poses"], record["goal"], audit)
    in_band = (distance >= .65) & (distance <= 1.30)
    target_right = (heading >= -78.52) & (heading <= -32.12)
    low_drive_right = (actions[:, 0] <= .62) & (actions[:, 1] <= -.41)
    matched_rows, matched_longest = extent(in_band & target_right & low_drive_right, audit)
    action_rows, action_longest = extent(low_drive_right, audit)
    return dict(family=item["family"], policy=item["policy"], steps=item["steps"],
                identity=identity, total_rows=len(actions), in_band=int(in_band.sum()),
                in_band_target_right=int((in_band & target_right).sum()),
                action_min=actions.min(axis=0).tolist(), action_max=actions.max(axis=0).tolist(),
                action_rows=action_rows, action_longest=action_longest,
                matched_rows=matched_rows, matched_longest=matched_longest)


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    guard = make_guard(min(auth["stop_epoch"], time.time() + limit), audit=True)
    assert len(auth["records"]) == 4
    rows = []
    for item in auth["records"]:
        guard()
        rows.append(summarize(item, audit))
    for first, second in ((rows[0], rows[1]), (rows[2], rows[3])):
        assert (first["policy"], second["policy"]) == ("T501", "T786")
        assert first["identity"] == second["identity"] and first["family"] == second["family"]
    assert rows[0]["family"] != rows[2]["family"] and rows[0]["identity"][1] != rows[2]["identity"][1]
    guard()
    return dict(state="LOW_DRIVE_RIGHT_TURN_SUPPORT_MEASURED", rows=rows,
                eligible_records=sum(row["matched_longest"] >= 8 for row in rows),
                native=0, native_physics_steps=0, model_calls=0, optimizer_steps=0,
                elapsed_seconds=time.monotonic() - started, isolation_sampled_seconds=isolated)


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
