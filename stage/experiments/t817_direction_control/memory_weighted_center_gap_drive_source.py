"""Lock the archived center-gap state and the locally observed drive response."""

import argparse
import math
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_center_gap_collision_trace import read_record
from memory_weighted_hold_guard import make_guard
from memory_weighted_right_response_state_preflight import baseline


DOC = core.DOC / "center_gap_drive_source"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    role = "audit" if audit else "main"
    guard = make_guard(min(auth["stop_epoch"], time.time() + auth[f"{role}_limit_s"]), audit=True)
    guard()
    prior = core.read(core.BASE_RUN / "center_gap_collision_trace_recovery" / f"{role}_result.json")
    seen = prior["rows"][1]
    event = seen["first_within_half_m"]
    decision = auth["decision"]
    assert decision == event["decision"] == 43
    assert event["range_m"] <= .50 and seen["continuous_from_first"] > decision
    source = auth["trace"]
    trace = read_record(source, auth["identity"])
    assert not trace["end_flags"][:decision+1].any()
    assert np.all(trace["native_counts"][:decision+1] == 100)
    assert core.same(trace["poses"][1:decision+2], trace["next_poses"][:decision+1])
    assert np.isfinite(trace["states"][:decision+2]).all()
    command = trace["actions"][decision].tolist()
    assert command == event["applied"] and command[0] == 1.
    prefix_physics = int(trace["native_counts"][:decision].sum())
    assert prefix_physics == event["step"] == auth["prefix_physics"]
    root = core.read(core.DOC / "center_gap_identity" / "ROOT.json")
    assert root["split"] == "training_only" and root["goal"] == auth["identity"]["goal_xy"]
    cylinder = root["cylinder_xy"]
    current = baseline(trace["poses"][decision], trace["next_poses"][decision], trace["goal"], audit)
    previous = baseline(trace["poses"][decision-1], trace["next_poses"][decision-1], trace["goal"], audit)
    start = trace["poses"][decision, :2]
    end = trace["next_poses"][decision, :2]
    if audit:
        range_change = math.dist(end, cylinder) - math.dist(start, cylinder)
    else:
        gaps = np.linalg.norm(np.stack([start, end]) - cylinder, axis=1)
        range_change = gaps[1] - gaps[0]
    with np.load(core.ROOT / source["path"], allow_pickle=False) as stored:
        digest = stored["hold_hash"][:decision]
        assert len(digest) == decision
        assert np.unique(digest, axis=0).shape[0] == decision
    guard()
    return dict(state="CENTER_GAP_DRIVE_SOURCE_LOCKED", task=root["id"], qualification_pass=True,
                decision=decision, prefix_physics=prefix_physics, original_hold_physics=100,
                original_command=command, original_front_return_m=event["range_m"],
                previous_mean_reference_speed_m_s=round(previous["displacement_m"] / .2, 8),
                original_mean_reference_speed_m_s=round(current["displacement_m"] / .2, 8),
                original_response=current, cylinder_center_distance_change_m=round(float(range_change), 8),
                prefix_hold_sha256=core.sha(digest.tobytes()),
                before_packet_sha256=core.sha(trace["states"][decision].tobytes()),
                after_packet_sha256=core.sha(trace["states"][decision+1].tobytes()),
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
