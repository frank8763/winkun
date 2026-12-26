"""Audit the action range on two observed close cylinder passes."""

import argparse
import math
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_center_gap_mixture_range import physical_endpoints
from memory_weighted_hold_guard import make_guard
from memory_weighted_southwest_cylinder_identity import cylinder_returns
from memory_weighted_t792_rescue_path import row_distances
from memory_weighted_west_flank_path_separation import distances


DOC = core.DOC / "southwest_cylinder_control_window"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor


def read_arm(item, identity):
    path = core.ROOT / item["path"]
    assert core.sha(path.read_bytes()) == item["sha256"]
    keys = ("poses", "next_poses", "states", "actions", "blend", "weights", "native_counts",
            "initial_native_integration", "end_flags", "scene", "max_xy", "goal")
    with np.load(path, allow_pickle=False) as stored:
        arm = {key: stored[key] for key in keys}
    assert arm["scene"].item() == identity["scene_sha256"] and arm["goal"].tolist() == identity["goal_xy"]
    assert core.sha(arm["states"][0].tobytes()) == identity["initial120_sha256"]
    assert core.sha(arm["initial_native_integration"].tobytes()) == identity["integration_sha256"]
    assert np.all(arm["weights"] == item["weight"])
    assert core.same(arm["actions"], arm["blend"][:, item["weight"]])
    assert core.same(arm["states"][1:, 117:119], arm["actions"][:-1])
    assert core.same(arm["poses"][1:], arm["next_poses"][:-1])
    assert np.isfinite(arm["blend"]).all() and np.abs(arm["blend"]).max() <= 1.
    assert arm["end_flags"][-1].tolist() == [0, 1, 0] and not arm["end_flags"][:-1].any()
    assert int(arm["native_counts"].sum()) == item["physics"] and arm["max_xy"].max() <= 7.
    return arm


def pull_returns(arm, obstacle, guard, audit):
    returns = {}
    for i, (pose, packet) in enumerate(zip(arm["poses"], arm["states"], strict=True)):
        guard()
        hits = cylinder_returns(packet, pose, obstacle, (-135.001, 135.001), audit)
        if hits:
            returns[i] = min(hits, key=lambda hit: (hit["distance_m"], hit["ray"]))
    return returns


def magnitude(differences, audit):
    if audit:
        maximum = max(abs(float(x)) for x in differences)
        rms = math.sqrt(math.fsum(float(x)**2 for x in differences)/len(differences))
    else:
        maximum = float(np.abs(differences).max())
        rms = float(np.sqrt(np.mean(differences**2)))
    return dict(max_abs=round(maximum, 10), rms=round(rms, 10))


def summarize(arm, item, returns, obstacle, auth, guard, audit):
    clock = np.r_[0, np.cumsum(arm["native_counts"])]

    def event(i):
        if i is None:
            return None
        return dict(decision=int(i), physics=int(clock[i]), **returns[i],
                    command=arm["actions"][i].tolist(), yaw_rad=round(float(arm["poses"][i, 2]), 8))

    nearby = [i for i, hit in returns.items() if hit["distance_m"] < auth["near_m"]]
    first = next(iter(returns), None)
    closest = min(returns, key=lambda i: (returns[i]["distance_m"], i)) if returns else None
    tail = next(reversed(returns), None)
    window = None
    if nearby:
        blend = arm["blend"][nearby].astype(np.float64)
        delta = blend[:, 1] - blend[:, 0]
        wheel, steer = physical_endpoints(blend, auth["mapping"], audit)
        raw = [magnitude(delta[:, axis], audit) for axis in (0, 1)]
        wheel_span = magnitude(wheel[:, 1] - wheel[:, 0], audit)
        steer_span = magnitude(np.rad2deg(steer[:, 1] - steer[:, 0]), audit)
        window = dict(samples=len(nearby), decision_bounds=[nearby[0], nearby[-1]],
                      full_wheel_on_both=int(np.count_nonzero((blend[:, :, 0] == 1.).all(axis=1))),
                      t786_reduces_wheel=int(np.count_nonzero(wheel[:, 1] < wheel[:, 0])),
                      t786_increases_wheel=int(np.count_nonzero(wheel[:, 1] > wheel[:, 0])),
                      normalized_drive=raw[0], normalized_steer=raw[1], wheel_span_rad_s=wheel_span,
                      steer_angle_span_deg=steer_span)
    path = np.vstack((arm["poses"][:, :2], arm["next_poses"][-1, :2]))
    center = np.asarray(obstacle["position"][:2])[None]
    center_distance, = distances(center, path, guard, audit)
    return dict(weight=item["weight"], visible_decisions=len(returns), first=event(first),
                first_strictly_within_1m=event(nearby[0] if nearby else None),
                closest=event(closest), last=event(tail), near_window=window,
                reference_axis_min_circle_surface_gap_m=round(float(center_distance-obstacle["size"][0]), 8),
                expected_safe_goal_physics=item["physics"]), nearby


def verify(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    role = "audit" if audit else "main"
    guard = make_guard(min(auth["stop_epoch"], time.time()+auth[f"{role}_limit_s"])-5,audit=True)
    geometry = core.read(core.ROOT / auth["geometry"][role])
    assert geometry["identity"]["scene_sha256"] == auth["identity"]["scene_sha256"]
    obstacle = geometry["obstacles"][auth["cylinder"]]
    assert [item["weight"] for item in auth["sources"]] == [0, 1] and auth["near_m"] == 1.
    rows, arms, indices = [], [], []
    for item in auth["sources"]:
        guard()
        arm = read_arm(item, auth["identity"])
        row, near = summarize(arm, item, pull_returns(arm, obstacle, guard, audit), obstacle, auth, guard, audit)
        rows.append(row)
        arms.append(arm)
        indices.append(set(near))
    shared_near = sorted(indices[0] & indices[1])
    same_time = None
    if shared_near:
        holds = [np.r_[0, np.cumsum(arm["native_counts"])[:-1]] for arm in arms]
        assert core.same(holds[0][shared_near], holds[1][shared_near])
        poses = [arm["poses"][shared_near] for arm in arms]
        position = row_distances(poses[0][:, :2], poses[1][:, :2], audit)
        angular = [math.atan2(math.sin(float(b-a)), math.cos(float(b-a))) for a,b in zip(poses[0][:, 2],
                                                                                      poses[1][:, 2], strict=True)]
        same_time = dict(samples=len(shared_near), maximum_xy_gap_m=round(float(position.max()), 8),
                         maximum_yaw_gap_deg=round(math.degrees(max(map(abs, angular))), 8))
    guard()
    return dict(state="SOUTHWEST_CYLINDER_CONTROL_WINDOW_MEASURED", rows=rows, same_time_near=same_time,
                archived_arrival=2, archived_collision=0, archived_timeout=0, archived_boundary=0, archived_missing=0,
                native=0, native_physics_steps=0, model_calls=0, sampling_calls=0, optimizer_steps=0,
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
