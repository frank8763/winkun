"""Apply the measured rest envelope to the previously closed northeast witness."""

import argparse
import ast
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_northeast_cluster_full_clearance as full
from memory_weighted_wide_southeast_short_approach import envelope_clearance


CORE = full.CORE
SUPERVISOR = full.SUPERVISOR
DOC = full.DOC.with_name("northeast_measured_body_clearance")
RUN = full.RUN.with_name(DOC.name)


def separation(vertices, axes, center, widths, audit):
    if audit:
        obstacle_vertices = [center + (x, y) for x in (-widths[0], widths[0]) for y in (-widths[1], widths[1])]
        obstacle = np.asarray(obstacle_vertices) @ axes.T
        vehicle = vertices @ axes.T
        return float(np.maximum(obstacle.min(axis=0) - vehicle.max(axis=0),
                                vehicle.min(axis=0) - obstacle.max(axis=0)).max())
    car_center = vertices.mean(axis=0)
    car_support = np.max(np.abs((vertices - car_center) @ axes.T), axis=0)
    return float((np.abs(axes @ (center - car_center)) - car_support - np.abs(axes) @ widths).max())


def clearances(points, yaws, obstacles, lo, hi, pad, audit, guard):
    local = np.asarray([(x, y) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])
    rows = {name: [] for name in (*obstacles, "arena_boundary")}
    overlaps = {name: 0 for name in rows}
    for point, yaw in zip(points, yaws, strict=True):
        guard()
        forward = (math.cos(yaw), math.sin(yaw))
        left = (-forward[1], forward[0])
        rotation = np.asarray([forward, left])
        vertices = point + local @ rotation
        low, high = vertices.min(axis=0), vertices.max(axis=0)
        rows["arena_boundary"].append(float(min((7. - high).min(), (7. + low).min())))
        axes = np.asarray([(1., 0.), (0., 1.), forward, left])
        for name, geometry in obstacles.items():
            assert geometry["quaternion"] == [1., 0., 0., 0.]
            center = np.asarray(geometry["position"][:2])
            if geometry["kind"] == "box":
                widths = np.asarray(geometry["size"][:2])
                projected = separation(vertices, axes, center, widths, audit)
                gap = max(projected, envelope_clearance(low, high, geometry, audit))
            else:
                assert geometry["kind"] == "cylinder"
                offset = center - point
                if audit:
                    coords = [math.fsum(a * b for a, b in zip(offset, axis, strict=True)) for axis in rotation]
                    distance = math.hypot(*(max(l - x, x - h, 0.) for x, l, h in zip(coords, lo, hi, strict=True)))
                else:
                    coords = rotation @ offset
                    distance = float(np.linalg.norm(coords - np.clip(coords, lo, hi)))
                gap = distance - geometry["size"][0]
            rows[name].append(gap)
            overlaps[name] += int(gap <= 0.)
    return {
        name: dict(sample_lower_m=round(min(values), 8), continuous_lower_m=full.lower(min(values) - pad - 1e-10),
                   first_minimum_pose=min(range(len(values)), key=lambda i: round(values[i], 8)),
                   nonpositive_samples=overlaps[name] if name != "arena_boundary" else sum(x <= 0 for x in values))
        for name, values in rows.items()
    }


def steering_channels(path, command_limit):
    parsed = ast.parse(path.read_text())
    method, = (node for node in ast.walk(parsed)
               if isinstance(node, ast.FunctionDef) and node.name == "_write_vehicle_ctrl")
    channels = []
    for item in method.body:
        if not isinstance(item, ast.Assign) or not isinstance(item.value, ast.Name) or item.value.id != "steer":
            continue
        target, = item.targets
        assert isinstance(target, ast.Subscript) and ast.unparse(target.value) == "self.data.ctrl"
        channels.append(ast.unparse(target.slice))
    assert channels == ["self.id_lf_steer", "self.id_rf_steer"] and math.isclose(command_limit, math.radians(25))
    return dict(steering_channels=channels, command_limit_rad=command_limit,
                articulated_motion_bound_m=None, articulated_motion_missing=True)


def solve(auth, role, isolated):
    started = time.monotonic()
    audit = role == "audit"
    guard = full.PRIOR.make_guard(min(auth["stop_epoch"], time.time() + auth[f"{role}_limit_s"]) - 5, audit=True)
    paths = {key: CORE.ROOT / value for key, value in auth["files"].items()}
    for prefix, key in (("static", "root"), ("atlas", f"geometry_{role}"),
                        ("zero", f"zero_{role}"), ("full", f"full_{role}")):
        members = full.diagnostic.verified_index(paths[f"{prefix}_index"], paths[f"{prefix}_receipt"])
        path = paths[key]
        assert members[str(path.relative_to(CORE.ROOT))] == full.diagnostic.sync.file_sha(path)
    root = CORE.read(paths["root"])
    atlas = CORE.read(paths[f"geometry_{role}"])
    zero = CORE.read(paths[f"zero_{role}"])["original"]
    previous = CORE.read(paths[f"full_{role}"])
    assert zero["reset"]["scene_sha256"] == atlas["identity"]["scene_sha256"] == auth["scene_sha256"]
    assert zero["reset"]["goal_xy"] == root["goal"] and previous["static_qualified"]
    assert not zero["qualified"] and not zero["gates"]["body_template"] and zero["body"]["vehicle_geom_count"] == 26
    lo = np.asarray(zero["body"]["local_lower_m"]) - 1e-9
    hi = np.asarray(zero["body"]["local_upper_m"]) + 1e-9
    points, yaws, _, point_pad, _ = full.PRIOR.poses(root, auth["vehicle"], audit)
    angular_pad = math.radians(root["turn_deg"]) / (2 * full.PRIOR.ARC_SEGMENTS)
    pad = point_pad + angular_pad * math.hypot(*np.maximum(-lo, hi))
    rows = clearances(points, yaws, atlas["obstacles"], lo, hi, pad, audit, guard)
    assert len(rows) == len(previous["rows"]) == 22
    for key, row in rows.items():
        row["previous_template_lower_m"] = previous["rows"][key]["body_lower_m"]
        row["difference_m"] = round(row["continuous_lower_m"] - row["previous_template_lower_m"], 8)
    body_limiter = min(rows, key=lambda key: rows[key]["continuous_lower_m"])
    largest_drop = min(rows, key=lambda key: rows[key]["difference_m"])
    steer = steering_channels(paths["runtime"], auth["vehicle"]["center_steer_limit_rad"])
    guard()
    return dict(state="NORTHEAST_MEASURED_RIGID_BODY_AUDITED", root=root["id"], rows=rows, poses=len(points),
                envelope_lower_m=lo.tolist(), envelope_upper_m=hi.tolist(), motion_pad_m=round(pad, 8),
                rigid_lower_m=rows[body_limiter]["continuous_lower_m"], rigid_limiter=body_limiter,
                largest_drop_surface=largest_drop, largest_drop_m=rows[largest_drop]["difference_m"],
                **steer, native_initializations=0, native=0, native_physics_steps=0, model_calls=0,
                sampling_calls=0, optimizer_steps=0, acceptance=0, elapsed_seconds=time.monotonic()-started,
                isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = CORE.read(DOC/"AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        with patch.object(SUPERVISOR, "run_once", full.PRIOR.supervise_role):
            SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        progress = CORE.read(RUN/"PROGRESS.json")
        gate = progress["role_isolation"][role]
        assert progress["supervisor_pid"] == os.getppid() and os.sched_getaffinity(0) == {14}
        assert gate["sampled_seconds"] >= 30 and auth["start_epoch"] <= gate["end_epoch"] < auth["stop_epoch"]
        isolated = gate["sampled_seconds"]
        if any(SUPERVISOR.overlapping_pids().values()):
            isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
        CORE.write(RUN/f"{role}_result.json", solve(auth, role, isolated))
