"""Compare the two completed holds without advancing the simulator."""

import argparse
import math
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "right_hold_geometry_compare"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor


def geometry(pose, goal, vehicle, audit):
    yaw = float(pose[2])
    along = np.array([math.cos(yaw), math.sin(yaw)])
    left = np.array([-along[1], along[0]])
    relative = goal - pose[:2]
    radius = vehicle["commanded_rear_turn_radius_m"]
    offset = vehicle["rear_to_target_reference_m"]
    if audit:
        bearing = math.atan2(relative[1], relative[0]) - yaw
        angle = math.atan2(math.sin(bearing), math.cos(bearing))
        center = pose[:2] - offset * along - radius * left
        center_distance = math.dist(goal, center)
    else:
        forward, lateral = float(relative @ along), float(relative @ left)
        angle = math.atan2(lateral, forward)
        center_distance = math.hypot(forward + offset, lateral + radius)
    return dict(target_bearing_deg=round(math.degrees(angle), 6),
                nominal_inner_circle_miss_m=round(math.hypot(radius, offset) - center_distance, 6))


def response(start, stop, goal, vehicle, audit):
    yaw = float(stop[2] - start[2])
    chord = math.dist(start[:2], stop[:2]) if audit else np.linalg.norm(stop[:2] - start[:2])
    yaw_deg = math.degrees(math.atan2(math.sin(yaw), math.cos(yaw)))
    assert chord > 0 and yaw_deg < 0
    return dict(right_turn_deg_per_chord_m=round(-yaw_deg / chord, 6),
                ending_geometry=geometry(stop, goal, vehicle, audit))


def compare(name, decision, original, vehicle, audit):
    source = core.DOC / name
    run = core.BASE_RUN / name
    assert core.read(source / "EXECUTION.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    receipt = core.read(source / "BACKUP_READBACK_RECEIPT.json")
    assert receipt["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    index = source / "RESTORE_INDEX.json"
    assert core.sha(index.read_bytes()) == receipt["restore_index"]["sha256"]
    result = core.read(run / ("audit_result.json" if audit else "main_result.json"))
    assert result["decision"] == decision and result["alternate_hold_physics"] == 100
    assert not any(result[key] for key in ("arrival", "collision", "timeout", "boundary", "full_episodes"))
    path = run / "local_response.npz"
    assert core.sha(path.read_bytes()) == result["file_sha256"]
    with np.load(path, allow_pickle=False) as alternate:
        start = original["poses"][decision]
        assert core.same(start, alternate["poses"][decision])
        for key in ("goal", "scene", "initial_native_integration"):
            assert core.same(original[key], alternate[key])
        for record in (original, alternate):
            assert int(record["native_counts"][decision]) == 100
            assert not record["end_flags"][decision].any()
        goal = original["goal"]
        return dict(decision=decision, initial_geometry=geometry(start, goal, vehicle, audit),
                    reference=response(start, original["next_poses"][decision], goal, vehicle, audit),
                    alternate=response(start, alternate["next_poses"][decision], goal, vehicle, audit))


def solve(auth, audit):
    isolation = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    guard = make_guard(min(auth["stop_epoch"], time.time() + limit), audit=True)
    source = core.read(core.DOC / "right_side_approach_mechanism" / "AUTHORIZATION.json")
    vehicle = source["vehicle"]
    original_path = core.ROOT / auth["original_trace"]
    guard()
    with np.load(original_path, allow_pickle=False) as original:
        rows = [compare(name, decision, original, vehicle, audit) for name, decision in auth["holds"]]
    guard()
    return dict(state="RIGHT_HOLD_GEOMETRY_COMPARED", rows=rows,
                native=0, native_physics_steps=0, model_calls=0, optimizer_steps=0,
                elapsed_seconds=time.monotonic() - started, isolation_sampled_seconds=isolation)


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
