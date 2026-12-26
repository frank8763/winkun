"""Screen joint close-range, wheel-request and obstacle departure coverage."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from memory_weighted_center_gap_identity import clearance
from memory_weighted_center_gap_mixture_range import physical_endpoints
from memory_weighted_north_suffix_ray_transition import ANGLES, ray_row
from memory_weighted_northwest_lineage_screen_recovery import scalar_clearance
import memory_weighted_obstacle_visibility_transition as prior

runner, core = prior.runner, prior.core
DOC = core.DOC / "near_obstacle_departure_coverage"
RUN = core.BASE_RUN / DOC.name
FRONT = np.flatnonzero(abs(ANGLES) <= math.radians(15))
SIDE = np.flatnonzero(abs(ANGLES) > math.radians(30))
HALF = 2.5


def front_minimum(states, audit):
    if audit:
        return np.array([min(FRONT, key=lambda ray: (float(row[ray]), ray)) for row in states])
    return FRONT[np.argmin(states[:, FRONT], axis=1)]


def departure(arm, index, beam, obstacles, audit, engine):
    first = ray_row(arm, index, beam, obstacles, audit, engine)
    target = first["verified_surface"]
    seen = []
    if target is None or target not in obstacles:
        return dict(state="FRONT_ATTRIBUTION_MISSING", decision=index, ray=int(beam))
    for j in range(index, index + 4):
        rays = [ray_row(arm, j, ray, obstacles, audit, engine)
                for ray in SIDE if 6. * float(arm["states"][j, ray]) <= 1.8]
        found = any(row["verified_surface"] == target for row in rays)
        seen.append("visible" if found else "unknown" if any(
            row["verified_surface"] is None for row in rays) else "absent")
    shape = {target: obstacles[target]}
    gap = scalar_clearance if audit else clearance
    delta = gap(arm["next_poses"][index + 3, :2], shape) - gap(arm["poses"][index, :2], shape)
    return dict(state="CONFIRMED" if seen == ["visible"] * 4 and delta >= .05 else "GATE_MISS",
                decision=index, obstacle=target, ray=int(beam), front_m=first["measured_m"],
                side=seen, reference_departure_m=round(float(delta), 8))


def screen(archive, item, obstacles, audit, engine, guard):
    n = len(archive["states"])
    beams = front_minimum(archive["states"], audit)
    near = archive["states"][np.arange(n), beams].astype(float) * 6 <= 1.
    wheels, _ = physical_endpoints(archive["blend"].astype(float), dict(max_wheel=5., max_steer=math.radians(25)), audit)
    low = wheels <= HALF
    actual = low[:, item["arm"]]
    joint = np.flatnonzero(near & actual)
    selected = np.flatnonzero(near & low[:, 1] & ~low[:, 0])
    first, first_favorable = None, None
    confirmations = missing = incomplete = 0
    favorable = set(selected.tolist())
    for i in joint:
        guard()
        if i + 4 > n:
            incomplete += 1
            continue
        event = departure(archive, int(i), beams[i], obstacles, audit, engine)
        if event["state"] == "CONFIRMED":
            confirmations += 1
            first = first or event
            if i in favorable:
                first_favorable = first_favorable or event
        elif event["state"] == "FRONT_ATTRIBUTION_MISSING" or "unknown" in event["side"]:
            missing += 1
    return dict(root=item["root"], arm=item["arm"], original=item["original"], decisions=n,
                front_near=int(near.sum()), near_half_available=int((near & low.any(axis=1)).sum()),
                near_threshold_split=int((near & (low[:, 0] != low[:, 1])).sum()),
                near_t786_favorable=len(selected), near_half_actual=len(joint),
                incomplete=incomplete, attribution_missing=missing, confirmed_departures=confirmations,
                first_departure=first, first_favorable=first_favorable)


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    engine = None
    if not audit:
        import mujoco as engine
    atlas = core.read(core.ROOT / auth["atlas"][role])
    assert atlas["identity"]["scene_sha256"] == auth["scene"] and len(atlas["obstacles"]) == 21
    outcomes = dict(arrival=0, collision=0, timeout=0, boundary=0, missing=0)
    results, eligible = [], []
    for item in auth["records"]:
        arm = prior.record(item, auth["scene"], guard)
        assert core.sha(arm["initial_native_integration"].tobytes()) == item["identity"]["integration_sha256"]
        assert core.sha(arm["states"][0].tobytes()) == item["identity"]["initial120_sha256"]
        assert arm["goal"].tolist() == item["identity"]["goal_xy"]
        assert bool(arm["max_xy"].max() > 7.) == (item["original"] == "boundary")
        row = screen(arm, item, atlas["obstacles"], audit, engine, guard)
        outcomes[item["original"]] += 1
        results.append(row)
        if item["eligible"] and item["arm"] == 1 and item["original"] == "arrival" and row["first_favorable"]:
            eligible.append(row["root"])
    guard()
    return dict(state="STAGE_NEAR_OBSTACLE_DEPARTURE_COVERAGE_AUDITED", selected=eligible[:1],
                eligible_roots=eligible, rows=results, original_outcomes=outcomes, native=0,
                native_initializations=0, native_physics_steps=0, model_calls=0,
                sampling_calls=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
