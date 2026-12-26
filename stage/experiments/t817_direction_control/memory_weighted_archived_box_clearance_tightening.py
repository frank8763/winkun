"""Tighten seven read-only, matched-passage Stage box clearance certificates."""

from itertools import product
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_paired_early_box_clearance as old

prior, driver, runner = old.prior, old.driver, old.runner
ROOT, ENTRY = driver.ROOT, Path(__file__).resolve()
KEY = "archived_box_clearance_tightening"
DOC, RUN = ROOT / driver.DOC / KEY, ROOT / driver.RUN / KEY
POST = "post_gate_paired_source_screen"
SOURCES = (
    ("east_outer_northbound_opposed_box_then_post", "", "arrival", (4,)),
    ("southeast_same_side_box_post_eastbound", "", "arrival", (9,)),
    ("east_midband_post_then_wall_gate", "_static", "timeout", (3,)),
    ("central_east_perpendicular_boxes", "_static", "arrival", (2, 6)),
    ("south_west_wall_box_post", "_static", "arrival", (8, 1)),
)
ROUNDING_PAD_M = 2e-6


def rotations(quats, audit):
    quats = quats / np.linalg.norm(quats, axis=1)[:, None]
    vector = quats[:, None, 1:]
    scalar = quats[:, None, :1]
    if audit:
        axes = np.eye(3)[None, :, :]
        cross = 2 * np.cross(vector, axes)
        return (axes + scalar * cross + np.cross(vector, cross)).transpose(0, 2, 1)
    w, x, y, z = quats.T
    elements = (1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y))
    return np.column_stack(elements).reshape(-1, 3, 3)


def ball_radius(geom, joints, domain, audit):
    center = np.asarray(geom["center_body_m"])
    radius = geom["radius_m"]
    terms = []
    for joint in geom["ancestor_joints"]:
        assert joints[joint]["type"] == 3 and joint >= 7
        anchor = np.asarray(joints[joint]["anchor_body_m"])
        distance = math.hypot(*(center - anchor)) if audit else np.linalg.norm(center - anchor)
        angle = math.radians(domain["joint_degrees"][joint - 7])
        terms.append(2 * math.sin(angle / 2) * (distance + radius))
    # Rotation factors are replaced one at a time, starting from each nominal joint anchor.
    return radius + math.fsum(terms)


def box_gap(center, width, half_box, audit):
    if audit:
        excess = np.maximum(np.maximum(center - width - half_box, -half_box - (center + width)), 0.)
    else:
        excess = np.maximum(np.abs(center) - (width + half_box), 0.)
    return np.sqrt(np.sum(excess * excess, axis=-1))


def rounded_bound(value, upper):
    round_out = math.ceil if upper else math.floor
    margin = ROUNDING_PAD_M if upper else -ROUNDING_PAD_M
    return round_out((round(float(value), 10) + margin) * 1e6) / 1e6


def clearance(samples, center, half_box, topology, domain, audit, guard):
    translation = samples[:, 2:5]
    quats = samples[:, 5:9]
    normalized = quats / np.linalg.norm(quats, axis=1)[:, None]
    signs = np.where(np.sum(normalized[1:] * normalized[:-1], axis=1) < 0., -1., 1.)
    chord = np.linalg.norm(normalized[1:] - signs[:, None] * normalized[:-1], axis=1)
    half_angle = 2 * np.arcsin(np.minimum(chord / 2, 1.))
    half_translation = .5 * np.linalg.norm(np.diff(translation, axis=0), axis=1)
    matrix = rotations(quats, audit)
    joints = {joint["id"]: joint for joint in topology["joints"]}
    bounds, witnesses = [], []
    assert len(topology["geometries"]) == 26
    for geom in topology["geometries"]:
        guard()
        gid = geom["id"]
        anchors = geom["ancestor_joints"]
        local_center = np.asarray(geom["center_body_m"])
        world_center = matrix @ local_center + translation - center
        size = np.asarray(geom["size_m"])
        radius = geom["radius_m"]
        upper = None
        if gid == 23:
            assert geom["name"] == "chassis_collision" and geom["type"] == 6 and not anchors
            assert geom["axes_body"] == np.eye(3).tolist()
            width = abs(matrix) @ size
            nearest = np.clip(world_center, -half_box, half_box) - world_center
            interior = np.clip(np.einsum("nji,nj->ni", matrix, nearest), -size, size)
            corners = np.asarray(list(product((-1, 1), repeat=3))) * size
            points = world_center[:, None] + corners @ matrix.transpose(0, 2, 1)
            point = world_center + np.einsum("nij,nj->ni", matrix, interior)
            upper = np.minimum(box_gap(points, 0., half_box, audit).min(axis=1),
                               box_gap(point, 0., half_box, audit))
        elif gid in (29, 31):
            assert geom["type"] == 5 and len(anchors) == 1 and anchors[0] in (5, 6)
            joint = joints[anchors[0]]
            assert joint["anchor_body_m"] == geom["center_body_m"] and joint["axis_body"] == [0., 1., 0.]
            assert math.hypot(*(np.asarray(geom["axes_body"][2]) + [0., 1., 0.])) < 4e-6
            axis = matrix[:, :, 1]
            radial = np.sqrt(np.maximum(1. - axis ** 2, 0.))
            width = size[0] * radial + size[1] * abs(axis) + ROUNDING_PAD_M
            nearest = np.clip(world_center, -half_box, half_box) - world_center
            along = np.sum(nearest * axis, axis=1)[:, None]
            across = nearest - along * axis
            inner = across * np.minimum(1., (size[0] - ROUNDING_PAD_M) /
                                       np.maximum(np.linalg.norm(across, axis=1), 1e-12))[:, None]
            point = world_center + inner + np.clip(along, -size[1]+ROUNDING_PAD_M, size[1]-ROUNDING_PAD_M) * axis
            upper = box_gap(point, 0., half_box, audit)
        else:
            if anchors and anchors[0] < 7:
                assert gid in (25, 27) and geom["type"] == 5
                assert all(joints[index]["anchor_body_m"] == geom["center_body_m"] for index in anchors)
                radius = max(radius, math.hypot(*size[:2]))
                upper = np.maximum(box_gap(world_center, 0., half_box, audit) - min(size[:2]), 0.)
            else:
                radius = ball_radius(geom, joints, domain, audit)
            width = radius
        sample_lower = box_gap(world_center, width, half_box, audit)
        local_reach = math.hypot(*local_center) + radius + ROUNDING_PAD_M
        motion = half_translation + local_reach * half_angle
        lower = (np.minimum(sample_lower[:-1], sample_lower[1:]) - motion).min()
        bounds.append((rounded_bound(max(0., lower), upper=False), gid))
        if upper is not None:
            witnesses.append((rounded_bound(upper[1:-1].min(), upper=True), gid))
    low, low_id = min(bounds)
    high, high_id = min(witnesses)
    assert low <= high
    other_low = min(value for value, gid in bounds if gid not in (25, 27))
    return dict(interval_m=[low, high], lower_geometry=low_id, upper_geometry=high_id,
                lower_without_front_wheels_m=other_low)


def solve(auth, role):
    state = driver.read(RUN / "PROGRESS.json")
    assert os.getppid() == state["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    guard = runner.front.make_guard(state["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    atlas = driver.read(ROOT / auth["geometry"][role])["obstacles"]
    topology = driver.read(ROOT / auth["topology"][role])
    domain = driver.read(ROOT / auth["height_domain"][role])
    home = np.asarray(domain["reference_joint_positions"])
    original = driver.read(ROOT / driver.RUN / old.KEY / f"{role}_result.json")["results"]
    post = driver.read(ROOT / driver.RUN / POST / f"{role}_result.json")["evidence"]["pairs"]
    records, steps, packets = [], 0, 0
    for source_index, (key, suffix, outcome, boxes) in enumerate(SOURCES):
        root = driver.read(ROOT / driver.DOC / (key + suffix) / "ROOT.json")
        path = ROOT / driver.RUN / (key + "_endpoints")
        summary = driver.read(path / f"{role}_result.json")
        assert root["split"] == "training_only" and root["id"] == summary["root"]
        arms, resets = [], []
        for index, (folder, arm) in enumerate(zip(("main", "audit"), summary["arms"], strict=True)):
            assert arm["outcome"] == outcome and arm["weight"] == index
            rows, obs, _, _, reset = prior.load_arm(path / folder, arm, root, guard)
            arms.append(rows)
            resets.append(reset)
            steps += len(rows)
            packets += len(obs)
        assert resets[0] == resets[1]
        for box in boxes:
            name = f"real_rect_obs_{box}"
            shape = atlas[name]
            assert shape["kind"] == "box" and shape["quaternion"] == [1., 0., 0., 0.]
            center = np.asarray([*root["obstacles"][name]["xy"], shape["position"][2]])
            half_box = np.asarray(shape["size"])
            window = []
            if source_index < 2:
                old_pair = original[source_index]
                assert old_pair["root"] == root["id"] and old_pair["box"] == name
                old_difference = old_pair["t786_minus_t501_clearance_interval_m"]
                for arm in old_pair["arms"]:
                    window.append((arm["entry_step"], arm["exit_step"]))
            else:
                old_pair = post[source_index - 2]
                assert old_pair["root"] == root["id"]
                obstacle, = [item for item in old_pair["obstacles"] if item["obstacle"] == name]
                old_difference = obstacle["clearance_difference_interval_m"]
                for arm in old_pair["arms"]:
                    passage = arm["passages"][name]
                    window.append((passage["entered"]["step"], passage["exited"]["step"]))
            measurements = []
            for rows, (entry, exit_) in zip(arms, window, strict=True):
                assert 1 < entry < exit_ - 1 <= len(rows) - 1
                samples = rows[entry - 2:exit_]
                assert samples[0, 0] == entry - 1 and samples[-1, 0] == exit_
                assert not samples[:, 16:].any()
                for row in samples:
                    if int(row[0]) % 128 == 0:
                        guard()
                    assert not old.domain_violations(row[2:16], list(range(7, 14)), home, domain["domain"], audit)
                check = clearance(samples, center, half_box, topology, domain["domain"], audit, guard)
                measurements.append(dict(entry_step=entry, exit_step=exit_, **check))
            a, b = (record["interval_m"] for record in measurements)
            difference = [round(b[0] - a[1], 6), round(b[1] - a[0], 6)]
            direction = "T786" if difference[0] > 0 else "T501" if difference[1] < 0 else None
            records.append(dict(root=root["id"], obstacle=name, arms=measurements,
                                prior_difference_m=old_difference, difference_m=difference, direction=direction))
    assert len(records) == 7 and steps <= auth["max_archived_steps"] and packets <= auth["max_archived_packets"]
    return dict(state="STAGE_ARCHIVED_BOX_CLEARANCE_TIGHTENING_AUDITED", results=records,
                archived_steps=steps, archived_packets=packets,
                directional_count=sum(row["direction"] is not None for row in records),
                native_initializations=0, native=0, native_physics_steps=0,
                model_calls=0, sampling_calls=0, optimizer_steps=0, acceptance=0)


def register():
    assert not RUN.exists() and not (DOC / "AUTHORIZATION.json").exists()
    status = subprocess.check_output(["systemctl", "--user", "list-units", "stage-*.service",
                                      "--state=active,activating,deactivating", "--no-legend"], text=True)
    assert not status.strip()
    inputs = {}

    def lock(path, expected=None):
        path = ROOT / path
        assert not any(token in str(path) for token in ("dev_task6_00", "dev_task6_23", "dev_task6_21"))
        sha = driver.file_sha(path)
        assert expected is None or sha == expected, path
        inputs[str(path.relative_to(ROOT))] = sha

    def archived(key, paths):
        folder = driver.DOC / key
        receipt, index = (folder / name for name in ("BACKUP_READBACK_RECEIPT.json", "RESTORE_INDEX.json"))
        record = driver.read(ROOT / receipt)
        assert record["state"] == driver.VERIFIED
        lock(receipt)
        lock(index, record["restore_index"]["sha256"])
        members = {item["path"]: item["sha256"] for item in driver.read(ROOT / index)["members"]}
        for path in paths:
            lock(path, members[str(path)])

    roles = ("main", "audit")
    fields = {field: {role: str(driver.RUN / key / f"{role}_result.json") for role in roles}
              for field, key in old.MODELS.items()}
    for field, key in old.MODELS.items():
        archived(key, list(map(Path, fields[field].values())))
    for evidence in (old.KEY, POST):
        archived(evidence, [driver.RUN / evidence / f"{role}_result.json" for role in roles])
    for key, suffix, _, _ in SOURCES:
        endpoint = key + "_endpoints"
        path = driver.RUN / endpoint
        paths = [path / f"{role}_result.json" for role in roles]
        paths.extend(path / role / filename for role in roles for filename in
                     ("ACCOUNT.json", "ATTEMPT.json", "physics.f64", "commands.npz"))
        archived(endpoint, paths)
        root = driver.DOC / (key + suffix) / "ROOT.json"
        registered = driver.read(ROOT / driver.DOC / endpoint / "AUTHORIZATION.json")
        lock(root, registered["inputs_sha256"][str(root)])
    lock(DOC / "PROTOCOL.md")
    for module in tuple(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename is not None:
            path = Path(filename).resolve()
            if path.is_relative_to(ROOT / "stage/experiments") and path.suffix == ".py":
                lock(path)
    for filename in ("memory_weighted_block_readback.py", "three_arm_backup.py"):
        lock(ENTRY.with_name(filename))
    now = time.time()
    unit = "stage-memory-weighted-" + KEY.replace("_", "-")
    auth = dict(state="REGISTERED_STAGE_ARCHIVED_BOX_CLEARANCE_TIGHTENING", unit=unit + ".service",
                role_cpus={"main": 14, "audit": 15}, start_epoch=now, scout_wait_stop_epoch=now+120,
                stop_epoch=now+250, role_limit_s=100, run_bytes_max=2*2**20, max_file_bytes=192*2**10,
                max_archived_steps=165861, max_archived_packets=1670, max_native=0, max_physics=0,
                max_model_calls=0, max_optimizer_steps=0, transport_admission_limit_s=40, transport_limit_s=150,
                inputs_sha256=inputs, **fields)
    driver.write(DOC / "AUTHORIZATION.json", auth)
    driver.launch(unit, "14-15", 255, (ENTRY, "supervise"), DOC / "LAUNCH.json")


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
                runner.core.write(RUN / f"{mode}_result.json", solve(auth, mode))
