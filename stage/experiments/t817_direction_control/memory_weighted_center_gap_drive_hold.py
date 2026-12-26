"""Measure a single matched Stage hold with half requested wheel speed."""

import argparse
import math
import os
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_center_gap_endpoint import scene_opener
from memory_weighted_endpoint_qualification import capture_partial, pack
from memory_weighted_hold_guard import make_guard
from memory_weighted_right_response_state_preflight import baseline


DOC = core.DOC / "center_gap_drive_hold"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
PARAMS = ("max_wheel", "speed_gain", "wheelbase", "max_steer")


def mapped(command, params):
    drive, turn = (float(value) for value in command)
    wheel = .5 * (drive + 1.) * params["max_wheel"]
    speed = params["speed_gain"] * wheel
    yaw_rate = 1.2 * turn
    raw = math.atan2(params["wheelbase"] * yaw_rate, max(speed, .05))
    limit = params["max_steer"]
    return [min(limit, max(-limit, raw)), wheel, speed, yaw_rate]


def replacement(original, params):
    steer, wheel, speed, _ = mapped(original, params)
    assert original[0] == 1. and wheel > 0. and speed > 0.
    turn = float(original[1]) * max(.5 * speed, .05) / max(speed, .05)
    alt = np.asarray([0., turn], np.float32)
    new = mapped(alt, params)
    assert abs(new[0] - steer) <= 1e-7 and new[1] == .5 * wheel
    return alt


def collect(auth, root, proof, source, anchor, guard, deadline):
    from g_seed0_pressure import modules

    _, logic, _, factory = modules()
    logic.L.make_actor = lambda: None
    _, session_type, worker = core.setup_native(logic, factory, RUN, deadline)
    assert worker["actor"] is None
    job, = core.jobs(dict(roots=[root]))
    at = anchor["decision"]
    prefix_steps = anchor["prefix_physics"]
    count = 0
    alternate_xy = []

    def charge():
        nonlocal count
        count += 1
        assert count <= auth["max_physics"]
        if count > prefix_steps:
            alternate_xy.append(session.env.data.qpos[:2].copy())

    session = None
    try:
        session = scene_opener(root, proof)(session_type, worker, job, guard, charge)
        assert core.inspect_reset(session) == auth["identity"]
        core.write(RUN / "ATTEMPT.json", dict(task=root["id"], decision=at, local_hold=100, prefix=prefix_steps))
        for i in range(at):
            assert core.same(session.packet(), source["states"][i])
            row, digest = session.step(forced=source["actions"][i])
            assert core.same(row[1], source["actions"][i]) and row[2] == 100
            assert core.same(digest, source["hold_hash"][i]) and not session.done()
        assert count == session.steps == session.env.step_count == prefix_steps
        assert core.same(session.packet(), source["states"][at])
        params = {name: float(getattr(session.env, name)) for name in PARAMS}
        original = source["actions"][at]
        alternate = replacement(original, params)
        old = session.env._policy_to_commands(original)
        new = session.env._policy_to_commands(alternate)
        np.testing.assert_allclose(old, mapped(original, params), atol=1e-12, rtol=0.)
        np.testing.assert_allclose(new, mapped(alternate, params), atol=1e-12, rtol=0.)
        core.write(RUN / "MAPPING.json", dict(parameters=params, original=list(old), alternate=list(new)))
        integration = worker["owner"].E.N.K.R.integration(session.env).copy()
        row, _ = session.step(forced=alternate, owner=1)
        assert core.same(row[1], alternate) and count == prefix_steps + row[2]
        arrays = session.arrays(actor_fields=False)
        pack(RUN / "response.npz", dict(arrays, matched_integration=integration,
             alternate_xy=np.asarray(alternate_xy), hold_hash=np.asarray(session.digests),
             owner=np.asarray(session.owner, dtype=np.uint8)))
    except BaseException as error:
        capture_partial(RUN / "partial", session, worker, error)
        raise
    finally:
        if session is not None:
            session.close()
        assert logic.Native.close() == os.getpid()


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    role = "audit" if audit else "main"
    deadline = min(auth["stop_epoch"], time.time() + auth[f"{role}_limit_s"])
    guard = make_guard(deadline - 5, audit=audit)
    anchor = core.read(core.BASE_RUN / "center_gap_drive_source" / f"{role}_result.json")
    assert anchor["qualification_pass"] and anchor["prefix_physics"] == 4300
    root = core.read(core.DOC / "center_gap_identity" / "ROOT.json")
    proof = core.read(core.BASE_RUN / "center_gap_identity" / f"{role}_result.json")
    assert root["split"] == "training_only" and proof["identity"] == auth["identity"]
    path = core.ROOT / auth["trace"]["path"]
    assert core.sha(path.read_bytes()) == auth["trace"]["sha256"]
    with np.load(path, allow_pickle=False) as archived:
        source = dict(archived)
    at = anchor["decision"]
    assert at == 43 and not source["end_flags"][:at+1].any()
    assert core.sha(source["hold_hash"][:at].tobytes()) == anchor["prefix_hold_sha256"]
    assert core.sha(source["states"][at].tobytes()) == anchor["before_packet_sha256"]
    assert core.sha(source["states"][at+1].tobytes()) == anchor["after_packet_sha256"]
    if not audit:
        collect(auth, root, proof, source, anchor, guard, deadline)
    with np.load(RUN / "response.npz", allow_pickle=False) as record:
        result = dict(record)
    for key in ("states", "actions", "hold_hash", "native_counts", "poses", "next_poses"):
        assert core.same(result[key][:at], source[key][:at])
    assert core.same(result["states"][at], source["states"][at]) and core.same(result["poses"][at], source["poses"][at])
    assert core.same(result["initial_native_integration"], source["initial_native_integration"])
    assert np.isfinite(result["matched_integration"]).all()
    assert result["owner"].tolist() == [0]*at + [1]
    mapping = core.read(RUN / "MAPPING.json")
    params = mapping["parameters"]
    original = source["actions"][at]
    alternate = replacement(original, params)
    assert core.same(result["actions"][at], alternate)
    np.testing.assert_allclose(mapping["original"], mapped(original, params), atol=1e-12, rtol=0.)
    np.testing.assert_allclose(mapping["alternate"], mapped(alternate, params), atol=1e-12, rtol=0.)
    total = int(result["native_counts"].sum())
    held = int(result["native_counts"][at])
    assert 1 <= held <= 100 and total == 4300 + held
    collision, arrival, timeout = map(bool, result["end_flags"][at])
    assert not result["end_flags"][:at].any() and (held == 100 or collision or arrival or timeout)
    assert result["alternate_xy"].shape == (held, 2) and np.isfinite(result["alternate_xy"]).all()
    boundary = bool(np.abs(result["alternate_xy"]).max() > 7.)
    start, end = result["poses"][at], result["next_poses"][at]
    change = baseline(start, end, source["goal"], audit)
    center = root["cylinder_xy"]
    gap = math.dist(end[:2], center) - math.dist(start[:2], center)
    guard()
    return dict(state="CENTER_GAP_DRIVE_HOLD_MEASURED", task=root["id"], decision=at,
                original=anchor["original_response"], alternate=change, alternate_mapping=mapping["alternate"],
                original_mapping=mapping["original"], alternate_command=alternate.tolist(),
                mean_speed_m_s=round(change["displacement_m"] / (.002 * held), 8),
                original_mean_speed_m_s=anchor["original_mean_reference_speed_m_s"],
                cylinder_center_change_m=round(gap, 8),
                original_cylinder_center_change_m=anchor["cylinder_center_distance_change_m"],
                arrival=arrival, collision=collision, timeout=timeout, boundary=boundary, missing=False,
                held=held, native=0, native_commands=4, native_physics_steps=total,
                model_calls=0, sampling_calls=0, optimizer_steps=0,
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
