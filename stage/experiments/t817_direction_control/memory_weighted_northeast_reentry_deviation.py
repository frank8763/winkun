"""Measure archived Stage motion relative to the predeclared northeast witnesses."""

from copy import deepcopy
import itertools
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_north_band_terminal_approach as terminal
import memory_weighted_south_extension_rect8_eastbound as geometry

runner, core = terminal.runner, terminal.core
DOC = runner.DOC.with_name("northeast_reentry_deviation")
RUN = runner.RUN.with_name(DOC.name)


def center(point, yaw, radius, offset):
    u = np.array([math.cos(yaw), math.sin(yaw)])
    return point - offset*u + radius*np.array([u[1], -u[0]])


def arc_distance(points, start, goal, origin, radians, audit):
    anchor = start - origin
    radius = math.hypot(*anchor)
    if audit:
        result = []
        for point in points:
            x, y = point - origin
            polar = math.atan2(x*anchor[1] - y*anchor[0], x*anchor[0] + y*anchor[1]) % math.tau
            direct = abs(math.hypot(x, y)-radius)
            result.append(direct if polar <= radians else min(math.dist(point, start), math.dist(point, goal)))
        return np.array(result)
    vectors = points - origin
    base = math.atan2(anchor[1], anchor[0])
    polar = (base - np.arctan2(vectors[:, 1], vectors[:, 0])) % math.tau
    radial = abs(np.linalg.norm(vectors, axis=1) - radius)
    endpoint = np.minimum(np.linalg.norm(points-start, axis=1), np.linalg.norm(points-goal, axis=1))
    return np.where(polar <= radians, radial, endpoint)


def first_sustained(mask, audit):
    required = 100
    if audit:
        at = 0
        for on, group in itertools.groupby(mask):
            length = sum(1 for _ in group)
            if on and length >= required:
                return at
            at += length
        return None
    changes = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    starts, ends = changes[::2], changes[1::2]
    good = np.flatnonzero(ends-starts >= required)
    return int(starts[good[0]]) if len(good) else None


def point_report(point, root, shapes, field, loop_center, loop_radius, audit):
    gap = geometry.prior.occupied.scalar_clearance if audit else geometry.prior.occupied.clearance
    solids = {**shapes, **field}
    values = [(round(gap(point, {name: val}), 8), name) for name, val in solids.items()]
    ranked = sorted(values)[:3]
    return dict(xy=point.tolist(), loop_distance_m=round(abs(math.dist(point, loop_center)-loop_radius), 8),
                nearest_surfaces=[dict(name=name, reference_gap_m=g) for g, name in ranked],
                posts={post["name"]: next(g for g, name in values if name == post["name"]) for post in root["posts"]},
                boundaries={name: next(g for g, key in values if key == name) for name in field})


def inspect(source, auth, root, shapes, field, turn, guard, role):
    audit = role == "audit"
    original = terminal.inspect(source, guard, audit)
    rows = np.fromfile(core.ROOT / source["telemetry"], dtype="<f8").reshape(-1, 20)
    points = rows[:, 2:4]
    start, goal = np.asarray(root["start"]), np.asarray(root["goal"])
    sideways, forward = start-goal
    offset = turn["rear_to_target_reference_m"]
    radius = (forward**2 + sideways**2 + 2*offset*forward)/(2*sideways)
    angle = math.atan2(forward + offset, radius - sideways) - math.atan2(offset, radius)
    yaw = root["start_yaw_rad"]
    origin = center(start, yaw, radius, offset)
    loop_radius = 1.05*turn["commanded_rear_turn_radius_m"]
    loop = center(goal, yaw-angle, loop_radius, offset)
    loop_reference_radius = math.hypot(loop_radius, offset)

    distances = arc_distance(points, start, goal, origin, angle, audit)
    index = first_sustained(distances > .25, audit)
    band = original["bands"]["1.3"]
    departure = None if index is None else dict(step=index+1, arc_gap_m=round(float(distances[index]), 8),
        target_distance_m=round(math.dist(points[index], goal), 8), before_1_30m=(band is None or index+1<band["first_step"]))
    closest = points[original["nearest_step"]-1]
    final = points[-1]
    qw, qx, qy, qz = rows[-1, 5:9]
    final_yaw = math.atan2(2*(qw*qz+qx*qy), 1-2*(qy*qy+qz*qz))
    bounds = geometry.occupancy(auth, role, np.stack((final, final)), [final_yaw, final_yaw],
                                0., shapes, field, guard)
    guard()
    return dict(**original, departure=departure, terminal_arc_gap_m=round(float(distances[-1]), 8),
                nearest_pose_geometry=point_report(closest, root, shapes, field, loop, loop_reference_radius, audit),
                final_pose_geometry=point_report(final, root, shapes, field, loop, loop_reference_radius, audit),
                terminal_conditional_candidates=[dict(name=k, gap_m=v["conditional_m"], geom=v["conditional_id"])
                    for k,v in sorted(bounds.items()) if v["conditional_m"]<=0.],
                directly_recorded_collision_object=None)


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN / role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    root = core.read(core.ROOT / auth["root_file"])
    atlas = core.read(core.ROOT / auth["geometry"][role])
    turn = core.read(core.ROOT / auth["turn_shape"][role])["shape"]
    assert atlas["identity"]["scene_sha256"] == turn["scene_sha256"]
    obstacles = deepcopy(atlas["obstacles"])
    for post in root["posts"]:
        obstacles[post["name"]]["position"][:2] = post["xy"]
    field = geometry.field_boxes(**root["field_xy_m"])
    results = [inspect(source, auth, root, obstacles, field, turn, guard, role) for source in auth["sources"]]
    assert [r["outcome"] for r in results] == ["timeout", "collision"]
    guard()
    return dict(state="STAGE_NORTHEAST_REENTRY_DEVIATION_AUDITED", outcomes=results,
                missing_bands=sum(v is None for row in results for v in row["bands"].values()),
                native_initializations=0, native=0, native_physics_steps=0, model_calls=0,
                sampling_calls=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN/f"{role}_result.json",solve(auth,role))
