"""Measure fixed obstacle-relative windows in six archived training trajectories."""

from copy import deepcopy
from itertools import pairwise
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_obstacle_visibility_transition as prior
from memory_weighted_north_suffix_ray_transition import ANGLES, ray_row

runner, core = prior.runner, prior.core
DOC = runner.DOC.with_name("obstacle_departure_windows")
RUN = runner.RUN.with_name(DOC.name)
SECTOR = np.flatnonzero(np.abs(ANGLES) <= math.pi / 2)
WINDOW = 4
POSTURE_WIDTH = 14


def surface(points, shape, audit):
    center = shape["position"][:2]
    size = shape["size"][:2]
    assert shape["quaternion"] == [1., 0., 0., 0.]
    if audit:
        output, offsets = [], []
        for point in points:
            dx, dy = (float(x)-c for x, c in zip(point, center, strict=True))
            if shape["kind"] == "box":
                x, y = (math.copysign(max(abs(d)-h, 0.), d) for d, h in zip((dx, dy), size, strict=True))
                signed = math.hypot(x, y) + min(max(abs(dx)-size[0], abs(dy)-size[1]), 0.)
            else:
                assert shape["kind"] == "cylinder"
                x, y = dx, dy
                signed = math.hypot(x, y)-size[0]
            output.append(signed)
            offsets.append((x, y))
        return np.asarray(output), np.asarray(offsets)
    delta = np.asarray(points) - center
    if shape["kind"] == "cylinder":
        return np.linalg.norm(delta, axis=1)-size[0], delta
    assert shape["kind"] == "box"
    rim = np.abs(delta)-size
    outside = np.maximum(rim, 0.)
    return np.linalg.norm(outside, axis=1)+np.minimum(rim.max(axis=1), 0.), np.copysign(outside, delta)


def echoes(arm, obstacles, target, audit, engine, guard):
    matches, missing = [], 0
    for index, distances in enumerate(arm["states"][:, :48]):
        guard()
        candidates = SECTOR[6.*distances[SECTOR].astype(np.float64) <= 2.]
        samples = [ray_row(arm, index, int(ray), obstacles, audit, engine) for ray in candidates]
        absent = sum(row["verified_surface"] is None for row in samples)
        missing += absent
        hits = [row for row in samples if row["verified_surface"] == target]
        if hits:
            first = min(hits, key=lambda row: (row["measured_m"], row["ray"]))
            matches.append(dict(state="visible", ray=first["ray"], distance_m=first["measured_m"]))
        else:
            matches.append(dict(state="missing" if absent else "absent"))
    return matches, missing


def first_pair(visibility, wanted, start, audit):
    bits = np.asarray([row["state"] == wanted for row in visibility[start:]])
    if audit:
        return next((i+start for i, (a, b) in enumerate(pairwise(bits)) if a and b), None)
    found = np.flatnonzero(bits[:-1] & bits[1:])
    return int(found[0])+start if found.size else None


def measure(arm, obstacles, target, audit, engine, guard):
    geometry = obstacles[target]
    pos = arm["poses"]
    gaps, delta = surface(pos[:, :2], geometry, audit)
    after_gaps, _ = surface(arm["next_poses"][:, :2], geometry, audit)
    visibility, missing = echoes(arm, obstacles, target, audit, engine, guard)
    enter = first_pair(visibility, "visible", 0, audit)
    closest = None if enter is None else int(np.argmin(np.round(gaps[enter:], 8)))+enter
    leave = None if closest is None else first_pair(visibility, "absent", closest, audit)
    switch = arm["blend"][:, 1].astype(np.float64)-arm["blend"][:, 0].astype(np.float64)
    charge = np.r_[0, np.cumsum(arm["native_counts"], dtype=np.int64)]
    outward = np.linalg.norm(delta, axis=1)
    valid = (outward > 1e-12) & (gaps > 0.)
    local_left = np.column_stack((-np.sin(pos[:, 2]), np.cos(pos[:, 2])))
    projection = np.einsum("ij,ij->i", local_left, delta)
    steers = np.divide(25.*switch[:, 1]*projection, outward, out=np.zeros_like(projection), where=valid)

    def window(at):
        if at is None:
            return None
        rows = []
        for i in range(at-2, at+3):
            if not 0 <= i < len(gaps):
                rows.append(dict(decision=i, missing="outside_archive"))
                continue
            rows.append(dict(decision=i, step=int(charge[i]), echo=visibility[i],
                             gap_m=round(float(gaps[i]), 8),
                             drive_delta=round(float(switch[i, 0]), 8),
                             steer_delta_deg=round(float(25.*switch[i, 1]), 8),
                             actual_command=arm["actions"][i].tolist(),
                             outward_steer_delta_deg=round(float(steers[i]), 8) if valid[i] else None))
        return dict(decision=at, rows=rows)

    effect = dict(state="NO_STABLE_ENTRY")
    if closest is not None:
        end = closest+WINDOW
        if end > len(pos) or not np.all(arm["native_counts"][closest:end] == 100):
            effect = dict(state="INCOMPLETE_HOLD_WINDOW")
        elif not np.all(valid[closest:end]) or not all(row["state"] != "missing" for row in visibility[closest:end]):
            effect = dict(state="NORMAL_OR_ECHO_MISSING")
        else:
            excursion = arm["next_poses"][end-1, :2]-pos[closest, :2]
            effect = dict(state="COMPLETE", frames=WINDOW,
                          gap_gain_m=round(float(after_gaps[end-1]-gaps[closest]), 8),
                          start_normal_displacement_m=round(float(excursion @ delta[closest]/outward[closest]), 8),
                          mean_outward_steer_delta_deg=round(float(steers[closest:end].mean()), 8),
                          mean_drive_delta=round(float(switch[closest:end, 0].mean()), 8))
    return dict(decisions=len(gaps), rays_missing=missing,
                visible=sum(row["state"] == "visible" for row in visibility),
                entry=window(enter), closest=window(closest), departure=window(leave), effect=effect)


def posture(path, expected, height, audit):
    raw = np.fromfile(path, dtype="<f8").reshape(-1, 20)
    assert len(raw) == expected and np.isfinite(raw).all()
    np.testing.assert_array_equal(raw[:, 0], np.arange(1, len(raw)+1))
    np.testing.assert_allclose(raw[:, 1], raw[:, 0]*.002, rtol=0., atol=1e-8)
    values = raw[:, 2:2+POSTURE_WIDTH]
    joints = np.degrees(np.abs(values[:, 7:]-height["reference_joint_positions"]))
    squared = values[:, 4]**2+values[:, 5]**2
    tilts = np.degrees(np.arccos(np.clip(1.-2.*squared, -1., 1.))) if audit else np.degrees(
        2.*np.arctan2(np.sqrt(squared), np.hypot(values[:, 3], values[:, 6])))
    domain = height["domain"]
    matches = (values[:, 2] >= domain["base_z_min"]) & (tilts <= domain["tilt_deg_max"]+1e-10)
    matches &= np.all(joints <= domain["joint_degrees"],axis=1)
    return dict(samples=len(raw), outside=int((~matches).sum()),
                min_base_z_m=round(float(values[:, 2].min()), 8),
                peak_tilt_deg=round(float(tilts.max()), 8),
                joint_peak_deg=joints.max(axis=0).round(8).tolist())


def solve(auth, role):
    progress = core.read(RUN/"PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    guard = runner.front.make_guard(progress["roles_deadline_epoch"]-4, audit=True)
    audit = role == "audit"
    engine = None
    if not audit:
        import mujoco as engine
    atlas = core.read(core.ROOT/auth["atlas"][role])
    height = core.read(core.ROOT/auth["height"][role])
    assert len(atlas["obstacles"]) == 21 and atlas["identity"] == height["identity"]
    groups = []
    original = dict(arrival=0, collision=0, timeout=0, boundary=0, missing=0)
    for group in auth["groups"]:
        obstacles = deepcopy(atlas["obstacles"])
        target = group["obstacle"]
        if group.get("position") is not None:
            obstacles[target]["position"] = group["position"]
        outputs = []
        arms = [prior.record(item, group["scene"], guard) for item in group["records"]]
        for key in ("goal", "initial_native_integration"):
            assert core.same(arms[0][key], arms[1][key])
        assert core.same(arms[0]["states"][0], arms[1]["states"][0])
        for arm, item in zip(arms, group["records"], strict=True):
            for key, expected in (
                ("initial_native_integration", item["identity"]["integration_sha256"]),
                ("states", item["identity"]["initial120_sha256"]),
            ):
                value = arm[key] if key != "states" else arm[key][0]
                assert core.sha(value.tobytes()) == expected
            assert arm["goal"].tolist() == item["identity"]["goal_xy"]
            measured = measure(arm, obstacles, target, audit, engine, guard)
            tracked = None if item.get("telemetry") is None else posture(
                core.ROOT/item["telemetry"], item["physics"], height, audit)
            if tracked is not None:
                assert tracked["outside"] == 0
            outcome = item["original"]
            original[outcome] += 1
            outputs.append(dict(arm=item["arm"], original_outcome=outcome, posture=tracked, **measured))
        left, right = (entry["effect"] for entry in outputs)
        complete = left["state"] == right["state"] == "COMPLETE"
        gain = round(right["gap_gain_m"]-left["gap_gain_m"], 8) if complete else None
        supported = bool(complete and min(left["mean_outward_steer_delta_deg"],right["mean_outward_steer_delta_deg"])
                         >= .05 and right["gap_gain_m"] >= .05 and gain >= .05)
        groups.append(dict(root=group["root"], obstacle=target, geometry=obstacles[target]["kind"],
                           arms=outputs, t786_gap_gain_advantage_m=gain, supported=supported))
    supporting = [group for group in groups if group["supported"]]
    gate = len(supporting) >= 2 and {group["geometry"] for group in supporting} == {"box","cylinder"}
    gate = gate and any(group["arms"][1]["original_outcome"] == "arrival" for group in supporting)
    decisions = sum(row["decisions"] for group in groups for row in group["arms"])
    assert decisions <= 1200 and sum(original.values()) == 6
    guard()
    return dict(state="STAGE_OBSTACLE_DEPARTURE_WINDOWS_AUDITED", covered_decisions=decisions,
                groups=groups, mechanism_gate=gate, source_outcomes=original, native_initializations=0,
                native=0, native_physics_steps=0, model_calls=0, sampling_calls=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN/f"{role}_result.json", solve(auth, role))
