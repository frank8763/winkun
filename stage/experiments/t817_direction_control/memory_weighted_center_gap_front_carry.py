"""Compare retained and zero recurrent state at two fixed frontal obstacle packets."""

import argparse
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_center_gap_collision_trace import read_record
from memory_weighted_first_goal_response import observe
from memory_weighted_hold_guard import make_guard
from memory_weighted_right_approach_carry_probe import replay


DOC = core.DOC / "center_gap_front_carry"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    role = "audit" if audit else "main"
    deadline = min(auth["stop_epoch"], time.time() + auth[f"{role}_limit_s"])
    guard = make_guard(deadline - 5, audit=True)
    guard()
    from g_seed0_pressure import modules

    events = core.read(core.BASE_RUN / "center_gap_collision_trace_recovery" / f"{role}_result.json")["rows"]
    _, logic, _, _ = modules()
    keep, adapt, backbone = core.load_models(logic, auth)
    logic.Native.start = logic.Native.collect = core.forbid
    assert [keep.phash(), adapt.phash()] == auth["policies"]
    rows = []
    count = 0
    for source, history, planned in zip(auth["sources"], events, auth["anchors"], strict=True):
        guard()
        arm = source["arm"]
        event = history["first_within_half_m"]
        at = event["decision"]
        assert at == planned and event["step"] == 100 * at and event["range_m"] <= .5
        record = read_record(source, auth["identity"])
        assert np.all(record["native_counts"][:at+1] == 100)
        states = record["states"][:at+1]
        assert event["applied"] == record["actions"][at].tolist()
        played = replay(logic, (keep, adapt), states, audit, guard)
        assert core.same(played, record["blend"][:at+1])
        assert core.same(played[:, arm], record["actions"][:at+1])
        guard()
        cleared, = observe(logic, (keep, adapt), [(None, states[-1])], audit, guard)
        count += 2 * (len(states) + 1)
        assert count <= auth["max_model_calls"]
        assert np.isfinite(cleared).all() and np.abs(cleared).max() <= 1.
        retained = played[-1].astype(np.float64)
        delta = cleared.astype(np.float64) - retained
        ratio = (.5 * (cleared[:,0].astype(np.float64) + 1.))**2
        rows.append(dict(history_arm=arm, decision=at, physics=event["step"],
                         retained=retained.tolist(), zero_carry=cleared.tolist(),
                         difference=delta.tolist(), wheel_fraction=ratio.tolist(),
                         half_wheel=[bool(drive <= auth["drive_cap"]) for drive in cleared[:,0].astype(np.float64)],
                         below_retained_drive=[bool(drive < retained[:,0].min()) for drive in cleared[:,0]]))
    assert count == auth["max_model_calls"] and [keep.phash(), adapt.phash()] == auth["policies"]
    guard()
    return dict(state="CENTER_GAP_FRONT_CARRY_MEASURED", rows=rows, backbone_sha256=backbone,
                half_wheel_supported=sum(sum(row["half_wheel"]) for row in rows),
                native=0, native_physics_steps=0, model_calls=count, sampling_calls=0, optimizer_steps=0,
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
