"""Bound the deterministic mixture commands at the archived T792 rescue state."""

import argparse
import math
from pathlib import Path
import struct
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard
from memory_weighted_t792_archive_qualification import first_command
from memory_weighted_t792_single_hold_prefix import record


DOC = core.DOC / "t792_nominal_hull"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor


def float32_rounding_interval(value, audit):
    assert 0. < abs(value) < 1.
    if audit:
        bits, = struct.unpack("<I", struct.pack("<f", value))
        direction = 1 if value > 0 else -1
        prior, = struct.unpack("<f", struct.pack("<I", bits-direction))
        following, = struct.unpack("<f", struct.pack("<I", bits+direction))
    else:
        prior = float(np.nextafter(value, np.float32(-np.inf)))
        following = float(np.nextafter(value, np.float32(np.inf)))
    return (.5*(prior+float(value)), .5*(following+float(value)))


def hull_bounds(executed, innovation, mean, sigma, audit):
    assert executed.dtype == np.float32 and executed.shape == innovation.shape == mean.shape == (2,)
    anchor = []
    # Enclose both FP32 endpoint conversion and FP32 final mixture conversion.
    pad32 = 2.**-23
    pad64 = 4.*np.finfo(np.float64).eps
    for action, noise in zip(executed, innovation, strict=True):
        lo, hi = float32_rounding_interval(action, audit)
        shift = float(noise)*sigma
        assert abs(shift) <= 1.
        lo, hi = (max(-1., min(1., value)) for value in (lo-shift-pad64, hi-shift+pad64))
        anchor.append((lo,hi))
    t786 = np.clip(mean, -1., 1.).astype(np.float32)
    enclosing = [(max(-1., min(lo,float(other))-pad32), min(1., max(hi,float(other))+pad32))
                 for (lo, hi), other in zip(anchor,t786,strict=True)]
    axis_gaps = [max(lo-float(action), float(action)-hi, 0.)
                 for action, (lo, hi) in zip(executed, enclosing, strict=True)]
    return dict(t501_clipped_location_interval=anchor, t786_nominal=t786.tolist(),
                rounded_mixture_enclosing_intervals=enclosing, per_axis_gap=axis_gaps,
                distance_to_mixture_lower_bound=math.hypot(*axis_gaps),
                exact_successful_command_excluded=any(value > 0. for value in axis_gaps))


def verify(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    role = "audit" if audit else "main"
    guard = make_guard(min(auth["stop_epoch"], time.time()+auth[f"{role}_limit_s"])-5, audit=True)
    parent = core.read(core.ROOT / auth["prefix"][role])
    assert parent["conditional_pairs"] == 1 and parent["prefix_decisions"] == 20
    i = parent["prefix_decisions"]
    baseline, rescue = [record(item) for item in auth["records"]]
    assert baseline["task"].item() == rescue["task"].item() == auth["task"]
    assert baseline["seed"].tolist() == rescue["seed"].tolist() == auth["seed"]
    assert baseline["policy"].item() == rescue["policy"].item() == auth["policy"]
    assert core.same(baseline["initial_native_integration"], rescue["initial_native_integration"])
    assert core.same(baseline["states"][:i+1], rescue["states"][:i+1])
    assert core.same(baseline["hold_sha256"][:i], rescue["hold_sha256"][:i])
    assert core.same(baseline["hidden_before"][i], rescue["candidate_hidden_before"])
    assert core.same(baseline["hidden_before"][i], rescue["reference_hidden_before"])
    assert core.same(baseline["innovations"][i], rescue["innovation"])
    assert core.same(baseline["innovations"][i], rescue["innovations"][i])
    assert core.same(baseline["sigma"], rescue["sigma"])
    assert core.same(rescue["sigma"], np.asarray([auth["sigma"]]*2))
    assert core.same(np.asarray(rescue["actions"][i]), rescue["reference_command"])
    assert core.same(rescue["simulator_command"], rescue["reference_command"])
    assert core.same(rescue["candidate_command"], baseline["actions"][i])
    assert core.same(baseline["locations"][i], rescue["locations"][i])
    executed, innovation, mean = rescue["simulator_command"], rescue["innovation"], baseline["locations"][i]
    assert core.same(first_command(mean, innovation, auth["sigma"], audit), baseline["actions"][i])
    assert executed.tolist() == parent["action"]["intervention"]
    bounds = hull_bounds(executed, innovation, mean, auth["sigma"], audit)
    guard()
    return dict(state="T792_NOMINAL_HULL_MEASURED", fork_decision=i, fork_physics=parent["prefix_physics"],
                successful_archived_command=executed.tolist(), bounds=bounds, original_outcomes=parent["outcomes"][:2],
                new_deterministic_families=0, same_prefix_stage_one_pairs=0, native=0, native_physics_steps=0,
                model_calls=0, sampling_calls=0, optimizer_steps=0,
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
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN/f"{role}_result.json", verify(auth, args.audit))
