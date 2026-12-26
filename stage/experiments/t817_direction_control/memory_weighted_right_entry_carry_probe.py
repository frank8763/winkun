"""Check early approach commands on one unchanged archived observation history."""

import argparse
from pathlib import Path
import time

import numpy as np

from memory_weighted_first_goal_response import observe
import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard
from memory_weighted_right_approach_carry_probe import replay


DOC = core.DOC / "right_entry_carry_probe"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
DECISION = 3
TOLERANCE = 1e-6


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    guard = make_guard(min(auth["stop_epoch"], time.time()+limit), audit=True)
    report = core.read(core.ROOT / auth["approach_reports"]["audit" if audit else "main"])
    entry = report["rows"][1]["outer"]
    assert entry["decision"] == DECISION and entry["physics"] == 300
    assert entry["signed_inner_circle_miss_m"] < 0.
    path = core.ROOT / auth["trace"]
    assert core.sha(path.read_bytes()) == auth["trace_sha256"]
    identity = auth["identity"]
    with np.load(path, allow_pickle=False) as disk:
        assert disk["scene"].item() == identity["scene_sha256"]
        assert disk["goal"].tolist() == identity["goal_xy"]
        assert core.sha(disk["initial_native_integration"].tobytes()) == identity["integration_sha256"]
        assert core.sha(disk["states"][0].tobytes()) == identity["initial120_sha256"]
        assert not disk["end_flags"][:-1].any() and disk["end_flags"][-1].tolist() == [1, 0, 0]
        archived = disk["actions"][:DECISION+1]
        states = disk["states"][:DECISION+1]
        assert (disk["native_counts"][:DECISION+1] == 100).all()
        assert (disk["weights"] == 1.).all()
    assert core.same(states[1:,117:119], archived[:-1])
    assert core.same(archived[-1], np.asarray(entry["drive_and_steer"], dtype=np.float32))
    from g_seed0_pressure import modules

    _, logic, _, _ = modules()
    actors = core.load_models(logic, auth)[:2]
    predictions = replay(logic, actors, states, audit, guard)
    assert core.same(predictions[:, 1], archived)
    guard()
    alternate, = observe(logic, actors, [(None, states[-1])], audit, guard)
    carried = predictions[-1].astype(np.float64)
    alternate = alternate.astype(np.float64)
    interval_low = carried.min(axis=0)
    interval_high = carried.max(axis=0)
    excess_of_t786 = alternate[1] - interval_low
    guard()
    return dict(state="RIGHT_ENTRY_CARRY_PROBE_MEASURED", decision=DECISION,
                original_distance_m=entry["distance_m"], original_angle_deg=entry["target_angle_deg"],
                carried_t501_t786=carried.tolist(), no_carry_t501_t786=alternate.tolist(),
                carried_axis_range=(interval_high - interval_low).tolist(),
                no_carry_minus_carried=(alternate-carried).tolist(),
                t786_minus_carried_axis_min=excess_of_t786.tolist(),
                t786_both_below_carried=bool((excess_of_t786 < -TOLERANCE).all()),
                effective_endpoint_forward_calls=10, native=0, native_physics_steps=0, optimizer_steps=0,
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
