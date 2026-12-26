"""Validate a rigid box against a vertical cylinder in planar Stage screening."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_vehicle_envelope as runner

core = runner.core
DOC = runner.DOC.with_name("chassis_oriented_circle_clearance")
RUN = runner.RUN.with_name(DOC.name)


def box_corners(center, yaw, half):
    forward = np.array([math.cos(yaw), math.sin(yaw)])
    left = np.array([-forward[1], forward[0]])
    return np.array([center + x*half[0]*forward + y*half[1]*left
                     for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def clearance(center, yaw, half, circle, radius, audit=False):
    if not audit:
        x, y = circle - center
        cos, sin = math.cos(yaw), math.sin(yaw)
        local = abs(np.array([x*cos + y*sin, -x*sin + y*cos]))
        return float(np.linalg.norm(np.maximum(local - half, 0.))) - radius

    corners = box_corners(center, yaw, half)
    cross, distances = [], []
    for a, b in zip(corners, np.roll(corners, -1, axis=0), strict=True):
        edge = b - a
        delta = circle - a
        cross.append(float(edge[0]*delta[1] - edge[1]*delta[0]))
        t = min(1., max(0., float(delta @ edge / (edge @ edge))))
        distances.append(math.dist(circle, a + t*edge))
    return (0. if min(cross) >= 0. else min(distances)) - radius


def aabb_clearance(center, yaw, half, circle, radius):
    corners = box_corners(center, yaw, half)
    low, high = corners.min(axis=0), corners.max(axis=0)
    return float(np.linalg.norm(np.maximum(np.maximum(low - circle, circle - high), 0.))) - radius


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    topology = core.read(core.ROOT / auth["topology"][role])
    chassis, = [g for g in topology["geometries"] if g["id"] == 23]
    assert chassis["name"] == "chassis_collision" and chassis["type"] == 6
    assert chassis["center_body_m"] == [0., 0., 0.] and chassis["ancestor_joints"] == []
    assert np.array_equal(chassis["axes_body"], np.eye(3))
    half = np.asarray(chassis["size_m"][:2])
    center = np.zeros(2)
    theta = math.pi / 4
    radius = .25
    side = .55 * np.array([-math.sin(theta), math.cos(theta)])
    cases = []
    for name, yaw, circle, expected in (
        ("tangent", 0., np.array([half[0] + radius, 0.]), 0.),
        ("overlap", 0., center.copy(), -radius),
        ("rotated_side", theta, side, .03),
    ):
        exact = clearance(center, yaw, half, circle, radius, audit)
        bound = aabb_clearance(center, yaw, half, circle, radius)
        assert abs(exact - expected) < 1e-12 and bound <= exact + 1e-12
        cases.append(dict(name=name, exact_gap_m=round(exact, 8) + 0., aabb_gap_m=round(bound, 8) + 0.))
    assert cases[-1]["exact_gap_m"] > 0 >= cases[-1]["aabb_gap_m"]

    def arc_clearance(n):
        values = []
        for angle in np.linspace(-.2, .2, n):
            point = np.array([4.*math.sin(angle), 4.*(1 - math.cos(angle))])
            values.append(clearance(point, angle, half, np.array([0., .57]), radius, audit))
        return min(values)

    sparse = arc_clearance(65)
    dense = arc_clearance(1025)
    arc_pad = .5 * .4/64 * (4. + math.hypot(*half))
    tilt_pad = 2 * math.hypot(*chassis["size_m"]) * math.sin(math.radians(1.) / 2)
    lower = sparse - arc_pad - tilt_pad - .010001
    assert 0 < lower <= dense <= sparse + 1e-12
    guard()
    return dict(state="STAGE_CHASSIS_ORIENTED_CIRCLE_CLEARANCE_AUDITED", cases=cases,
                arc=dict(sparse_m=round(sparse, 8), dense_m=round(dense, 8), arc_pad_m=round(arc_pad, 8),
                         tilt_pad_m=round(tilt_pad, 8), continuous_lower_m=math.floor(lower * 1e8) / 1e8),
                native_initializations=0, native=0, native_physics_steps=0,
                model_calls=0, sampling_calls=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
