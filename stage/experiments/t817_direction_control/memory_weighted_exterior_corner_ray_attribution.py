"""Attribute four fixed static ray misses without reopening a closed root."""

from copy import deepcopy
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_north_suffix_ray_transition as rays
import memory_weighted_south_extension_rect8_eastbound as south

runner, core = south.runner, south.core
DOC = runner.DOC.with_name("exterior_corner_ray_attribution")
RUN = runner.RUN.with_name(DOC.name)


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    worker = RUN / role
    worker.mkdir()
    os.chdir(worker)
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    engine = None
    if not audit:
        import mujoco as engine

    root = core.read(core.ROOT / auth["root"])
    atlas = core.read(core.ROOT / auth["geometry"][role])
    shape = core.read(core.ROOT / auth["turn_shape"][role])["shape"]
    baseline = core.read(core.ROOT / auth["baseline"][role])
    index = runner.front.verified_index(core.ROOT / auth["index"], core.ROOT / auth["receipt"])
    for key in (auth["root"], auth["baseline"][role]):
        assert runner.front.sync.file_sha(core.ROOT / key) == index[key]
    assert not baseline["static_qualified"] and not baseline["gates"]["visibility"]
    assert root["split"] == "training_only" and root["early_probe_fractions"] == [0., .125, .25, .375]
    assert shape["scene_sha256"] == atlas["identity"]["scene_sha256"]
    start, goal = (np.asarray(root[key]) for key in ("start", "goal"))
    forward, sideways = goal-start
    offset = shape["rear_to_target_reference_m"]
    radius = float((forward**2+sideways**2+2*offset*forward)/(-2*sideways))
    end = math.atan2(forward+offset, radius+sideways)-math.atan2(offset, radius)
    angles = end*np.asarray(root["early_probe_fractions"])
    if audit:
        positions = np.asarray([(start[0]+radius*math.sin(a)+offset*(math.cos(a)-1),
                                 start[1]-radius*(1-math.cos(a))-offset*math.sin(a)) for a in angles])
    else:
        positions = 2*start-south.right.arc(start, radius, offset, angles, False)
    obstacles = deepcopy(atlas["obstacles"])
    target = root["obstacle"]
    obstacles[target]["position"][:2] = root["obstacle_xy"]
    center, size = (np.asarray(obstacles[target][key]) for key in ("position", "size"))
    assert obstacles[target]["kind"] == "cylinder" and len(obstacles) == 21

    probes = []
    for i, (point, angle) in enumerate(zip(positions, angles, strict=True)):
        guard()
        yaw = -float(angle)
        origin = np.array([point[0]+.48*math.cos(yaw), point[1]+.48*math.sin(yaw), .36])
        dx, dy = center[:2]-origin[:2]
        distance = math.hypot(dx, dy)
        assert distance > size[0] and abs(origin[2]-center[2]) < size[1]
        bearing = math.atan2(math.sin(math.atan2(dy, dx)-yaw), math.cos(math.atan2(dy, dx)-yaw))
        half = (math.atan2(size[0], math.sqrt(distance**2-size[0]**2)) if audit
                else math.asin(size[0]/distance))
        support = [math.degrees(bearing-half), math.degrees(bearing+half)]
        assert -180 < support[0] < support[1] < 180
        data = dict(poses=np.array([[*point, yaw]]), states=np.zeros((1, 120)), actions=np.zeros((1, 2)))
        beams = []
        for j, relative in enumerate(rays.ANGLES):
            direction = np.array([math.cos(yaw+float(relative)), math.sin(yaw+float(relative)), 0.])
            if audit:
                only = rays.ray_cylinder(origin, direction, center, size)
            else:
                only = float(engine.mju_rayGeom(center, np.eye(3).ravel(), size, origin, direction,
                                                engine.mjtGeom.mjGEOM_CYLINDER))
            delta = math.atan2(math.sin(float(relative)-bearing), math.cos(float(relative)-bearing))
            assert (only >= 0) == (abs(delta) <= half)
            scene = rays.ray_row(data, 0, j, obstacles, audit, engine)
            inside = -80 <= math.degrees(float(relative)) <= -15
            beams.append(dict(ray=j, relative_deg=scene["relative_bearing_deg"], registered_sector=inside,
                              target_only_m=None if only < 0 else round(only, 8),
                              scene_first_surface=scene["predicted_surface"], scene_first_m=scene["predicted_m"]))
        all_hits = [b for b in beams if b["scene_first_surface"] == target and b["scene_first_m"] <= 2.20]
        sector_hits = [b for b in all_hits if b["registered_sector"]]
        target_sector = [b for b in beams if b["registered_sector"] and b["target_only_m"] is not None]
        near_sector = [b for b in target_sector if b["target_only_m"] <= 2.20]
        hit = min(sector_hits, key=lambda b: (b["scene_first_m"], b["ray"]), default=None)
        reproduced = None if hit is None else dict(ray=hit["ray"], distance_m=hit["scene_first_m"])
        assert reproduced == baseline["early_right_returns"][i]
        intersects_sector = max(support[0], -80.) <= min(support[1], -15.)
        if sector_hits:
            reason = "registered_hit"
        elif not intersects_sector:
            reason = "angular_sector_exclusion"
        elif not target_sector:
            reason = "discrete_beam_gap"
        elif not near_sector:
            reason = "beyond_registered_range"
        else:
            reason = "occlusion"
            assert all(b["scene_first_surface"] != target and b["scene_first_m"] < b["target_only_m"]
                       for b in near_sector)
        probes.append(dict(probe=i, progress_fraction=root["early_probe_fractions"][i],
                           position_m=np.round(point, 9).tolist(), yaw_deg=round(math.degrees(yaw), 8),
                           sensor_origin_m=np.round(origin, 9).tolist(),
                           center_distance_m=round(distance, 8), center_relative_deg=round(math.degrees(bearing), 8),
                           silhouette_deg=[round(v, 8) for v in support], reason=reason,
                           all_48_near_hit_rays=[b["ray"] for b in all_hits],
                           registered_near_hit_rays=[b["ray"] for b in sector_hits], beams=beams))
    guard()
    return dict(state="STAGE_EXTERIOR_CORNER_RAY_ATTRIBUTION_AUDITED", closed_root=root["id"],
                root_reopened=False, original_static_qualified=False, probes=probes,
                probe_count=4, beam_count=192, isolated_target_geometry_queries=192,
                full_scene_geometry_queries=4032, unexplained_misses=0,
                native_initializations=0, native=0, native_physics_steps=0, model_calls=0,
                sampling_calls=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN / f"{role}_result.json", solve(auth, role))
