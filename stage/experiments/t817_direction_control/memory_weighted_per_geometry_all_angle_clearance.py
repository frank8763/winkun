"""Compare the whole-vehicle rectangle with per-geometry all-angle occupancy."""

from itertools import product
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_vehicle_envelope as runner
from memory_weighted_center_gap_identity import clearance
from memory_weighted_northwest_lineage_screen import lower_bound
from memory_weighted_northwest_lineage_screen_recovery import scalar_clearance
from memory_weighted_wide_southeast_short_approach import envelope_clearance

core = runner.core
DOC = runner.DOC.with_name("per_geometry_all_angle_clearance")
RUN = runner.RUN.with_name(DOC.name)


def disk_from_chain(geom, joints, audit):
    anchors = [joints[j]["anchor_body_m"] for j in geom["ancestor_joints"]]
    assert len(anchors) and joints[geom["ancestor_joints"][0]]["name"] == "fr3_joint1"
    points = [*anchors, geom["center_body_m"]]
    size = geom["size_m"]
    if geom["type"] == 6:
        sphere = math.hypot(*size) if audit else float(np.linalg.norm(size))
    else:
        assert geom["type"] in (2, 3)
        sphere = size[0] if geom["type"] == 2 else size[0] + size[1]
    if audit:
        radius = math.fsum([sphere, *(math.dist(a, b) for a, b in zip(points[:-1], points[1:], strict=True))])
    else:
        radius = sphere + float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    return np.asarray(anchors[0][:2]), radius + 1e-7


def component_gap(line, obstacle, center, radius, lo, hi, audit):
    if radius is not None:
        if obstacle is None:
            return np.array([7. - max(abs(point + center)) - radius for point in line])
        gap = scalar_clearance if audit else clearance
        return np.array([gap(point + center, obstacle) - radius for point in line])
    if obstacle is None:
        return np.array([min((7. - point - hi).min(), (7. + point + lo).min()) for point in line])
    shape, = obstacle.values()
    return np.array([envelope_clearance(point + lo, point + hi, shape, audit) for point in line])


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"

    def read(name):
        return core.read(core.ROOT / auth[name][role])

    topology, envelope, atlas, original = (read(name) for name in ("topology", "envelope", "geometry", "original"))
    assert topology["identity"] == envelope["identity"] == atlas["identity"]
    root = core.read(core.ROOT / auth["root_file"])
    assert root["id"] == original["root"] and not original["static_qualified"]
    assert [k for k, v in original["gates"].items() if not v] == ["clearance"]
    line = np.linspace(root["start"], root["goal"], 65)
    yaw = root["start_yaw_rad"]
    cos, sin = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[cos, -sin], [sin, cos]])
    joints = {j["id"]: j for j in topology["joints"]}
    geometry = {g["id"]: g for g in topology["geometries"]}
    obstacles = {key: {key: shape} for key, shape in atlas["obstacles"].items()}
    assert len(geometry) == len(envelope["rows"]) == 26 and len(obstacles) == 21
    obstacles["arena_boundary"] = None
    rows = []

    for old in envelope["rows"]:
        guard()
        g = geometry[old["id"]]
        lo, hi = np.array(old["lower_m"]), np.array(old["upper_m"])
        radius = None
        center = np.zeros(2)
        if old["mode"] == "serial_hinges":
            center, radius = disk_from_chain(g, joints, audit)
            assert np.all(lo <= center - radius + 1e-12) and np.all(hi >= center + radius - 1e-12)
            assert np.max(np.abs(np.r_[lo - center + radius, hi - center - radius])) <= 3e-7
            center = rotation @ center
        else:
            corners = list(product((lo[0], hi[0]), (lo[1], hi[1])))
            if audit:
                points = np.array([(cos*x - sin*y, sin*x + cos*y) for x, y in corners])
            else:
                points = np.asarray(corners) @ rotation.T
            lo, hi = points.min(axis=0), points.max(axis=0)
        lower = {key: round(lower_bound(component_gap(line, shape, center, radius, lo, hi, audit), line) - .01, 8)
                 for key, shape in obstacles.items()}
        rows.append(dict(id=g["id"], body=g["body_name"], mode=old["mode"],
                         radius_m=round(radius, 9) if radius is not None else None, clearance_m=lower))

    assert sum(row["radius_m"] is not None for row in rows) == 18
    limiting = {}
    for key in obstacles:
        row = min(rows, key=lambda row: (row["clearance_m"][key], row["id"]))
        limiting[key] = dict(id=row["id"], lower_m=row["clearance_m"][key])
    guard()
    return dict(state="STAGE_PER_GEOMETRY_ALL_ANGLE_CLEARANCE_AUDITED", witness=root["id"],
                original_clearance_m=original["body_gaps_m"], per_geometry=rows, limiting=limiting,
                all_obstacles_positive=all(v["lower_m"] > 0 for v in limiting.values()),
                native_initializations=0, native=0, native_physics_steps=0,
                model_calls=0, sampling=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN / f"{role}_result.json", solve(auth, role))
