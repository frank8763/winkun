"""Compare static clearance certificates at two fixed archived surfaces."""

import argparse
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_northeast_cluster_turn_static as prior
from memory_weighted_t786_original_training_lineage import verified_index
from three_arm_backup import sync


CORE = prior.core
DOC = prior.DOC.with_name("northeast_cluster_clearance_diagnostic")
RUN = prior.RUN.with_name(DOC.name)
SUPERVISOR = prior.SUPERVISOR


def circle_gaps(points, root, vehicle, circle, audit):
    center = np.asarray(circle["position"][:2])
    radius = circle["size"][0]
    start, bend, finish = points[0], points[prior.STRAIGHT_SEGMENTS], points[-1]
    yaw = root["start_yaw_rad"]
    assert yaw == math.pi / 2
    forward = np.array([math.cos(yaw), math.sin(yaw)])
    left = np.array([-math.sin(yaw), math.cos(yaw)])
    turn_center = bend - vehicle["rear_to_target_reference_m"] * forward + root["nominal_radius_m"] * left
    bend_relative = bend - turn_center
    to_circle = center - turn_center
    if audit:
        closest = (start[0], min(max(float(center[1]), start[1]), bend[1]))
        angle = (math.atan2(*to_circle[::-1]) - math.atan2(*bend_relative[::-1])) % (2 * math.pi)
    else:
        lead = bend - start
        fraction = float((center - start) @ lead / (lead @ lead))
        closest = start + min(max(fraction, 0.), 1.) * lead
        cross = bend_relative[0] * to_circle[1] - bend_relative[1] * to_circle[0]
        angle = math.atan2(cross, float(bend_relative @ to_circle)) % (2 * math.pi)
    arc = min(math.dist(bend, center), math.dist(finish, center))
    if angle <= math.radians(root["turn_deg"]):
        arc = min(arc, abs(math.hypot(*bend_relative) - math.hypot(*to_circle)))
    return math.dist(closest, center) - radius, arc - radius


def axis_gap(point, yaw, wall, audit):
    forward = np.array([math.cos(yaw), math.sin(yaw)])
    left = np.array([-math.sin(yaw), math.cos(yaw)])
    axes = np.asarray(([1., 0.], [0., 1.], forward, left))
    center, widths = np.asarray(wall["position"][:2]), np.asarray(wall["size"][:2])
    lo, hi = prior.BODY_LO, prior.BODY_HI
    assert wall["quaternion"] == [1., 0., 0., 0.]
    if audit:
        car = np.array([point + x * forward + y * left for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])
        box = np.array([center + [x, y] for x in (-widths[0], widths[0]) for y in (-widths[1], widths[1])])
        car_projection, box_projection = car @ axes.T, box @ axes.T
        gaps = np.maximum(box_projection.min(axis=0) - car_projection.max(axis=0),
                          car_projection.min(axis=0) - box_projection.max(axis=0))
    else:
        longitudinal, lateral = (lo + hi) / 2
        car_center = point + longitudinal * forward + lateral * left
        half_length, half_width = (hi - lo) / 2
        car_support = half_length * np.abs(axes @ forward) + half_width * np.abs(axes @ left)
        gaps = np.abs(axes @ (center - car_center)) - car_support - np.abs(axes) @ widths
    return float(gaps.max())


def solve(auth, role, isolated):
    started = time.monotonic()
    audit = role == "audit"
    guard = prior.make_guard(min(auth["stop_epoch"], time.time() + auth[f"{role}_limit_s"]) - 5, audit=True)
    paths = {name: CORE.ROOT / path for name, path in auth["files"].items()}
    for prefix, selections in (("static", ("root", "original_" + role)), ("atlas", ("geometry_" + role,))):
        members = verified_index(paths[prefix + "_index"], paths[prefix + "_receipt"])
        for key in selections:
            path = paths[key]
            assert members[str(path.relative_to(CORE.ROOT))] == sync.file_sha(path)
    root = CORE.read(paths["root"])
    original = CORE.read(paths["original_" + role])
    atlas = CORE.read(paths["geometry_" + role])
    assert atlas["identity"]["scene_sha256"] == auth["scene_sha256"]
    assert not original["qualified"] and original["reference_obstacle"] == auth["cylinder"]
    assert min(original["body_clearance_m"], key=original["body_clearance_m"].get) == auth["wall"]
    points, yaws, _, _, body_pad = prior.poses(root, auth["vehicle"], audit)
    assert round(body_pad, 8) == original["body_pad_m"]
    cylinder, wall = (atlas["obstacles"][auth[key]] for key in ("cylinder", "wall"))
    straight_gap, arc_gap = circle_gaps(points, root, auth["vehicle"], cylinder, audit)
    separated = []
    for point, yaw in zip(points, yaws, strict=True):
        guard()
        separated.append(axis_gap(point, yaw, wall, audit))
    sample_index = min(range(len(separated)), key=separated.__getitem__)
    min_sample = separated[sample_index]
    min_bound = math.floor((min_sample - body_pad) * 1e8) / 1e8
    guard()
    return dict(state="NORTHEAST_CLEARANCE_DIAGNOSTIC_AUDITED", reference_obstacle=auth["cylinder"],
                reference_prior_m=original["reference_clearance_m"], reference_exact_m=round(min(straight_gap, arc_gap), 8),
                straight_m=round(straight_gap, 8), arc_m=round(arc_gap, 8), body_obstacle=auth["wall"],
                body_prior_m=original["body_clearance_m"][auth["wall"]], separating_sample_m=round(min_sample, 8),
                separating_sample_index=sample_index, separating_lower_bound_m=min_bound,
                sampled_overlap_count=sum(gap <= 0 for gap in separated), sampled_poses=len(points),
                model_calls=0, native_physics_steps=0, optimizer_steps=0, native_initializations=0, native=0,
                sampling_calls=0, acceptance=0, elapsed_seconds=time.monotonic() - started,
                isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    arguments = parser.parse_args()
    auth = CORE.read(DOC / "AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if arguments.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        with patch.object(SUPERVISOR, "run_once", prior.supervise_role):
            SUPERVISOR.main()
    else:
        role = "audit" if arguments.audit else "main"
        progress = CORE.read(RUN / "PROGRESS.json")
        gate = progress["role_isolation"][role]
        assert progress["supervisor_pid"] == os.getppid() and os.sched_getaffinity(0) == {14}
        assert gate["sampled_seconds"] >= 30 and auth["start_epoch"] <= gate["end_epoch"] < auth["stop_epoch"]
        isolated = gate["sampled_seconds"]
        if any(SUPERVISOR.overlapping_pids().values()):
            isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
        CORE.write(RUN / f"{role}_result.json", solve(auth, role, isolated))
