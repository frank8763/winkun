"""Re-screen the west-cluster training reset with per-geometry occupancy."""

import math
import os
from itertools import product
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_per_geometry_all_angle_clearance as occupied
import memory_weighted_vehicle_envelope as runner
import memory_weighted_west_inner_cluster_identity as original


CORE = runner.core
DOC = CORE.DOC / "west_inner_cluster_per_geometry_recovery"
RUN = CORE.BASE_RUN / DOC.name
ENTRY = Path(__file__).resolve()
ACTIVE_TOPOLOGY = None
ACTIVE_ENVELOPE = None


def per_geometry_swept_footprint(env, mujoco, arc, angle, half_step, obstacles, audit, guard):
    del env, mujoco
    topology = ACTIVE_TOPOLOGY
    envelope = ACTIVE_ENVELOPE
    assert topology is not None and envelope is not None
    geometry = {row["id"]: row for row in topology["geometries"]}
    joints = {row["id"]: row for row in topology["joints"]}
    shapes = {name: {name: shape} for name, shape in obstacles.items()}
    shapes["arena_boundary"] = None
    yaws = np.linspace(0.0, angle, len(arc))
    rows = []
    for old in envelope["rows"]:
        guard()
        geom = geometry[old["id"]]
        serial = old["mode"] == "serial_hinges"
        if serial:
            center0, radius = occupied.disk_from_chain(geom, joints, audit)
            corners = None
        else:
            lo = np.asarray(old["lower_m"], dtype=np.float64)
            hi = np.asarray(old["upper_m"], dtype=np.float64)
            corners = np.asarray(tuple(product((lo[0], hi[0]), (lo[1], hi[1]))), dtype=np.float64)
            center0, radius = None, None
        lower = {}
        for name, obstacle in shapes.items():
            values = []
            for point, yaw in zip(arc, yaws, strict=True):
                c, s = math.cos(float(yaw)), math.sin(float(yaw))
                rotation = np.asarray(((c, -s), (s, c)))
                if serial:
                    center = rotation @ center0
                    value = occupied.component_gap(point[None], obstacle, center, radius, None, None, audit)[0]
                else:
                    moved = corners @ rotation.T
                    lo_rot, hi_rot = moved.min(axis=0), moved.max(axis=0)
                    value = occupied.component_gap(point[None], obstacle, None, None, lo_rot, hi_rot, audit)[0]
                values.append(float(value))
            lower[name] = round(min(values) - half_step - 0.01, 8)
        rows.append(dict(id=geom["id"], body=geom["body_name"], mode=old["mode"], clearance_m=lower))
    limiting = {}
    for name in shapes:
        row = min(rows, key=lambda item: (item["clearance_m"][name], item["id"]))
        limiting[name] = dict(id=row["id"], lower_m=row["clearance_m"][name])
    worst = min(limiting.items(), key=lambda item: (item[1]["lower_m"], item[0]))
    return dict(geom_count=len(rows), rows=rows, limiting=limiting,
                limiting_obstacle=worst[0], clearance_lower_m=worst[1]["lower_m"],
                all_obstacles_positive=all(item["lower_m"] > 0.0 for item in limiting.values()))


def solve(auth, role):
    global ACTIVE_TOPOLOGY, ACTIVE_ENVELOPE
    progress = CORE.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"

    def load(key):
        return CORE.read(CORE.ROOT / auth[key][role])

    baseline = load("geometry")
    ACTIVE_TOPOLOGY = load("topology")
    ACTIVE_ENVELOPE = load("envelope")
    root = CORE.read(DOC / "ROOT.json")
    assert root["split"] == "training_only" and root["start_yaw_rad"] == 0.0
    assert baseline["identity"]["scene_sha256"] == auth["vehicle"]["scene_sha256"]
    report, arc, angle, half_step = original.qualification_geometry(auth, root, baseline, audit, guard)
    static = per_geometry_swept_footprint(None, None, arc, angle, half_step,
                                          baseline["obstacles"], audit, guard)
    static_qualified = bool(report["qualified"] and static["all_obstacles_positive"])
    identity = None
    footprint = None
    front = None
    bearing = None
    if static_qualified:
        with patch.multiple(original, DOC=DOC, RUN=RUN,
                            swept_footprint=per_geometry_swept_footprint):
            identity, footprint, front, bearing = original.inspect_reset(
                auth, root, baseline, arc, angle, half_step, audit,
                guard, progress["roles_deadline_epoch"] - 4)
    qualified = bool(identity and footprint and footprint["clearance_lower_m"] > 0.0
                     and front is not None and 0.65 <= front <= 1.10
                     and 25.0 <= bearing <= 55.0)
    guard()
    return dict(state="WEST_INNER_CLUSTER_PER_GEOMETRY_RECOVERY_SCREENED",
                root=root["id"], original_static=report, per_geometry=static,
                reset=identity, footprint=footprint,
                front_first_return_m=round(float(front), 8) if front is not None else None,
                goal_left_bearing_deg=round(float(bearing), 8) if bearing is not None else None,
                static_qualified=static_qualified, qualified=qualified,
                native_initializations=int(identity is not None), native=0,
                native_physics_steps=0, model_calls=0, sampling=0,
                optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = CORE.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=ENTRY):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            CORE.write(RUN / f"{role}_result.json", solve(auth, role))
