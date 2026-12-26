"""Separate translation and heading contributions to one archived ray transition."""

import argparse
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_north_suffix_ray_transition as prior


CORE = prior.core
SUPERVISOR = prior.SUPERVISOR
DOC = prior.DOC.with_name("north_suffix_ray_pose_components")
RUN = prior.RUN.with_name(DOC.name)
RAY = 27
OFFSETS = (7, 8)


def first_return(x, y, yaw, obstacles, engine):
    angle = yaw + float(prior.ANGLES[RAY])
    origin = np.array([x + .48 * math.cos(yaw), y + .48 * math.sin(yaw), .36])
    direction = np.array([math.cos(angle), math.sin(angle), 0.])
    distance, surface = prior.MAX_RANGE, "RANGE_LIMIT"
    for name, shape in obstacles.items():
        assert shape["quaternion"] == [1., 0., 0., 0.]
        assert shape["kind"] in ("box", "cylinder")
        center, size = np.asarray(shape["position"]), np.asarray(shape["size"])
        if engine is None:
            intersect = prior.ray_box if shape["kind"] == "box" else prior.ray_cylinder
            candidate = intersect(origin, direction, center, size)
        else:
            kind = engine.mjtGeom.mjGEOM_BOX if shape["kind"] == "box" else engine.mjtGeom.mjGEOM_CYLINDER
            candidate = float(engine.mju_rayGeom(center, np.eye(3).ravel(), size, origin, direction, kind))
        if 0. <= candidate < distance:
            distance, surface = candidate, name
    return {"distance_m": round(distance, 8), "surface": surface}


def solve(auth, role, isolated):
    started = time.monotonic()
    if role == "main":
        import mujoco as engine
    else:
        engine = None
    deadline = min(auth["stop_epoch"], time.time() + auth[f"{role}_limit_s"]) - 5
    guard = prior.make_guard(deadline, audit=True)
    source = CORE.read(CORE.ROOT / auth["previous_results"][role])
    atlas = CORE.read(CORE.ROOT / auth["atlas"][role])
    assert source["state"] == "NORTH_SUFFIX_RAY_TRANSITION_AUDITED"
    assert source["original_outcomes"] == dict(arrival=0, collision=3, timeout=0, boundary=0, missing=0)
    assert atlas["identity"]["scene_sha256"] == auth["scene_sha256"] and len(atlas["obstacles"]) == 21
    original, *interventions = (prior.load_record(item) for item in auth["raw"])
    assert all(record["scene"].item() == auth["scene_sha256"] for record in (original, *interventions))
    rows = []
    for proposed, track in zip(interventions, source["comparisons"], strict=True):
        assert track["max_ray_at_offset_eight"] == RAY
        for offset in OFFSETS:
            guard()
            packet = prior.FORK + offset
            x, y, yaw = map(float, original["poses"][packet, :3])
            alt_x, alt_y, alt_yaw = map(float, proposed["poses"][packet, :3])
            geometries = {
                "original": (x, y, yaw),
                "translation_only": (alt_x, alt_y, yaw),
                "heading_only": (x, y, alt_yaw),
                "intervention": (alt_x, alt_y, alt_yaw),
            }
            returns = {name: first_return(*pose, atlas["obstacles"], engine)
                       for name, pose in geometries.items()}
            archived = track["rows"][offset]
            assert archived["relative_decision"] == offset
            for name, original_key in (("original", "baseline"), ("intervention", "intervention")):
                expected = archived[original_key]
                assert returns[name]["surface"] == expected["verified_surface"]
                assert abs(returns[name]["distance_m"] - expected["measured_m"]) <= 2e-6
            rows.append(dict(weight=track["weight"], offset=offset, physics=100 * packet,
                             position_delta_m=round(math.hypot(alt_x - x, alt_y - y), 9),
                             heading_delta_deg=round(math.degrees(alt_yaw - yaw), 9), returns=returns))
    guard()
    return dict(state="NORTH_SUFFIX_RAY_POSE_COMPONENTS_AUDITED", rows=rows, ray=RAY,
                original_outcomes=source["original_outcomes"], native=0, native_initializations=0,
                native_physics_steps=0, model_calls=0, sampling_calls=0, optimizer_steps=0,
                acceptance=0, elapsed_seconds=time.monotonic() - started,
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
        assert progress["supervisor_pid"] == os.getppid()
        assert gate["sampled_seconds"] >= 30 and auth["start_epoch"] <= gate["end_epoch"] < auth["stop_epoch"]
        isolated = gate["sampled_seconds"]
        if any(SUPERVISOR.overlapping_pids().values()):
            isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
        CORE.write(RUN / f"{role}_result.json", solve(auth, role, isolated))
