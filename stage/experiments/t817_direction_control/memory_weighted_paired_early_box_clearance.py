"""Bound total vehicle clearance at two fixed, archived box passages."""

from itertools import product
import math
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_five_pair_approach_audit as prior
import memory_weighted_north_terminal_reserve_preparation as vehicle
from memory_weighted_drive_domain_stop_contract import domain_violations

driver, runner, ROOT = prior.driver, prior.runner, prior.ROOT
KEY = "paired_early_box_clearance"
ENTRY = Path(__file__).resolve()
DOC, RUN = ROOT / driver.DOC / KEY, ROOT / driver.RUN / KEY
SOURCES = prior.SOURCES[2:4]
MODELS = dict(geometry="training_geometry_inventory", topology="vehicle_geometry_topology",
              envelope="vehicle_articulated_bounds", height_domain="arm_drive_height_domain")


def envelope_support(yaw, normal, lower, upper, audit):
    if audit:
        def support(angle):
            x = float(normal[0])*math.cos(angle) + float(normal[1])*math.sin(angle)
            y = float(normal[1])*math.cos(angle) - float(normal[0])*math.sin(angle)
            return min(min(x*a, x*c) + min(y*b, y*d)
                       for (a, b), (c, d) in zip(lower, upper, strict=True))
        return np.array([support(angle) for angle in yaw])
    cos, sin = np.cos(yaw[:, None]), np.sin(yaw[:, None])
    x, y = normal[0]*cos+normal[1]*sin, normal[1]*cos-normal[0]*sin
    return (np.minimum(x*lower[:, 0], x*upper[:, 0])
            + np.minimum(y*lower[:, 1], y*upper[:, 1])).min(axis=1)


def chassis_upper(rows, corners, box_center, extent, audit):
    if audit:
        def point_gap(sample, point):
            center, (w, x, y, z) = sample[2:5], sample[5:9]
            u, v, t = point
            dx, dy, dz = 2*np.asarray([y*t-z*v, z*u-x*t, x*v-y*u])
            rotated = point + w*np.array([dx, dy, dz]) + [y*dz-z*dy, z*dx-x*dz, x*dy-y*dx]
            return math.hypot(*np.maximum(np.abs(center + rotated - box_center) - extent, 0.))
        return min(point_gap(row, corner) for row in rows for corner in corners)
    w, x, y, z = rows[:, 5:9].T
    rotation = np.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                         2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                         2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), axis=1).reshape(-1, 3, 3)
    vertices = rows[:, None, 2:5] + corners @ rotation.transpose(0, 2, 1)
    return float(np.linalg.norm(np.maximum(np.abs(vertices - box_center) - extent, 0.), axis=-1).min())


def passage(rows, root, obstacle, bounds, corners, height, audit, guard):
    center = np.asarray([*root["obstacles"][obstacle["name"]]["xy"], obstacle["position"][2]])
    extent = np.asarray(obstacle["size"])
    theta = root["start_yaw_rad"]
    forward = np.array([math.cos(theta), math.sin(theta)])
    left = np.array([-forward[1], forward[0]])
    normal = left * np.sign((np.asarray(root["start"]) - center[:2]) @ left)
    assert math.isclose(float(np.linalg.norm(normal)), 1., abs_tol=1e-12)
    along = (rows[:, 2:4] - center[:2]) @ forward
    edge = float(np.abs(forward) @ extent[:2])
    enter, exit_ = (prior.first(along >= plane) for plane in (-edge, edge))
    assert enter is not None and exit_ is not None and 0 < enter < exit_
    assert np.all(np.diff(along[enter-1:exit_+1]) > 0)
    samples = rows[enter-1:exit_+1]
    home, domain = np.asarray(height["reference_joint_positions"]), height["domain"]
    for index, row in enumerate(samples):
        if index % 128 == 0:
            guard()
        assert not domain_violations(row[2:16], list(range(7, 14)), home, domain, audit)
    assert not samples[:, 16:].any()
    w, x, y, z = samples[:, 5:9].T
    yaw = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    lower, upper = bounds
    normal_gap = (samples[:, 2:4]-center[:2]) @ normal - np.abs(normal) @ extent[:2]
    support = envelope_support(yaw, normal, lower, upper, audit)
    sample_lower = normal_gap + support
    radius = float(np.linalg.norm(np.maximum(abs(lower), abs(upper)), axis=1).max())
    delta_yaw = np.diff(yaw)
    rotation = abs(np.arctan2(np.sin(delta_yaw), np.cos(delta_yaw)))
    sweep = .5*(abs(np.diff(normal_gap)) + radius*rotation)
    low = float((np.minimum(sample_lower[:-1], sample_lower[1:])-sweep).min())
    high = chassis_upper(rows[enter:exit_], corners, center, extent, audit)
    assert low <= high
    guard()
    return dict(entry_step=int(rows[enter, 0]), exit_step=int(rows[exit_, 0]), samples=len(samples),
                clearance_lower_m=math.floor(low*1e6)/1e6,
                clearance_upper_m=math.ceil(high*1e6)/1e6)


def solve(auth, role):
    progress = driver.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    guard = runner.front.make_guard(progress["roles_deadline_epoch"]-4, audit=True)
    audit = role == "audit"
    west_lo, west_hi = vehicle.body_bounds(auth, role, audit)
    bounds = -west_hi, -west_lo
    height = driver.read(ROOT / auth["height_domain"][role])
    topology = driver.read(ROOT / auth["topology"][role])
    chassis, = [geom for geom in topology["geometries"] if geom["name"] == "chassis_collision"]
    assert chassis["center_body_m"] == [0., 0., 0.] and chassis["ancestor_joints"] == []
    assert chassis["type"] == 6 and np.array_equal(chassis["axes_body"], np.eye(3))
    corners = np.asarray(list(product((-1, 1), repeat=3))) * chassis["size_m"]
    atlas = driver.read(ROOT / auth["geometry"][role])["obstacles"]
    results, steps = [], 0
    for key, obstacle in SOURCES:
        root = driver.read(ROOT / driver.DOC / key / "ROOT.json")
        assert root["split"] == "training_only"
        shape = dict(atlas[obstacle], name=obstacle)
        assert shape["kind"] == "box" and shape["quaternion"] == [1., 0., 0., 0.]
        endpoint = ROOT / driver.RUN / (key + "_endpoints")
        summary = driver.read(endpoint / "main_result.json")
        assert summary == driver.read(endpoint / "audit_result.json") and summary["root"] == root["id"]
        arms = []
        for index, (folder, arm) in enumerate(zip(("main", "audit"), summary["arms"], strict=True)):
            assert arm["weight"] == index and arm["outcome"] == "arrival"
            rows, *_ = prior.load_arm(endpoint / folder, arm, root, guard)
            steps += len(rows)
            arms.append(passage(rows, root, shape, bounds, corners, height, audit, guard))
        a, b = arms
        limits = [b["clearance_lower_m"]-a["clearance_upper_m"],
                  b["clearance_upper_m"]-a["clearance_lower_m"]]
        direction = "T786" if limits[0] > 0. else "T501" if limits[1] < 0. else None
        results.append(dict(root=root["id"], box=obstacle, arms=arms, direction=direction,
                            t786_minus_t501_clearance_interval_m=[round(v, 6) for v in limits]))
    assert steps <= auth["max_archived_steps"]
    return dict(state="STAGE_PAIRED_EARLY_BOX_CLEARANCE_AUDITED", results=results, archived_steps=steps,
                native_initializations=0, native=0, native_physics_steps=0, model_calls=0,
                sampling_calls=0, optimizer_steps=0, acceptance=0)


def register():
    assert not RUN.exists() and not (DOC / "AUTHORIZATION.json").exists()
    evidence = driver.read(prior.DOC / "BACKUP_READBACK_RECEIPT.json")
    assert evidence["state"] == driver.VERIFIED
    proof = driver.read(prior.DOC / "AUTHORIZATION.json")["inputs_sha256"]
    roots = tuple(key for key, _ in SOURCES)
    hashes = {name: sha for name, sha in proof.items() if any("/" + key in name for key in roots)}
    fields = {field: {role: str(driver.RUN / key / (role + "_result.json")) for role in ("main", "audit")}
              for field, key in MODELS.items()}
    inputs = [ENTRY, prior.ENTRY, DOC / "PROTOCOL.md", prior.DOC / "BACKUP_READBACK_RECEIPT.json",
              prior.DOC / "RESTORE_INDEX.json", prior.RUN / "main_result.json",
              *(ROOT / name for pair in fields.values() for name in pair.values())]
    assert driver.file_sha(prior.DOC / "RESTORE_INDEX.json") == evidence["restore_index"]["sha256"]
    assert driver.file_sha(prior.RUN / "main_result.json") == driver.read(prior.DOC / "EXECUTION.json")["result_sha256"]
    for key in MODELS.values():
        doc = ROOT / driver.DOC / key
        index, receipt = doc / "RESTORE_INDEX.json", doc / "BACKUP_READBACK_RECEIPT.json"
        assert driver.read(receipt)["state"] == driver.VERIFIED
        assert driver.file_sha(index) == driver.read(receipt)["restore_index"]["sha256"]
        members = {row["path"]: row["sha256"] for row in driver.read(index)["members"]}
        for role in ("main", "audit"):
            result = driver.RUN / key / (role + "_result.json")
            assert driver.file_sha(ROOT / result) == members[str(result)], result
        inputs.extend((index, receipt))
    inputs.extend(Path(module.__file__).resolve() for module in (driver, runner, vehicle, runner.supervisor))
    inputs.extend(ENTRY.with_name(name + ".py") for name in (
        "memory_weighted_block_readback", "memory_weighted_drive_domain_stop_contract", "three_arm_backup",
        "memory_weighted_parallel_stage_pause",
    ))
    hashes.update({str(path.relative_to(ROOT)): driver.file_sha(path) for path in inputs})
    unit = "stage-memory-weighted-paired-early-box-clearance"
    now = time.time()
    auth = dict(state="REGISTERED_STAGE_PAIRED_EARLY_BOX_CLEARANCE", unit=unit + ".service",
                role_cpus={"main": 14, "audit": 15}, start_epoch=now, scout_wait_stop_epoch=now+120,
                stop_epoch=now+240, role_limit_s=85, run_bytes_max=2*2**20, max_file_bytes=192*2**10,
                max_archived_steps=41000, max_native=0, max_physics=0, max_model_calls=0,
                max_optimizer_steps=0, transport_admission_limit_s=40, transport_limit_s=150,
                inputs_sha256=hashes, **fields)
    driver.write(DOC / "AUTHORIZATION.json", auth)
    driver.launch(unit, "14-15", 245, (ENTRY, "supervise"), DOC / "LAUNCH.json")


if __name__ == "__main__":
    mode, = sys.argv[1:]
    if mode == "register":
        register()
    else:
        auth = driver.read(DOC / "AUTHORIZATION.json")
        with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=ENTRY):
            if mode == "supervise":
                with prior.pause_on_overlap(runner, RUN):
                    runner.supervise(auth)
            else:
                assert mode in auth["role_cpus"]
                runner.core.write(RUN / (mode + "_result.json"), solve(auth, mode))
