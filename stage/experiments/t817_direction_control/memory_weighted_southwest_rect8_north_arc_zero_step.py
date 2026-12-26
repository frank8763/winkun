"""Qualify the fixed southwest training reset at zero simulation time."""

import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_northeast_cluster_zero_step as zero
import memory_weighted_vehicle_envelope as runner
from memory_weighted_north_inner_southbound_zero_step import initial_body
from memory_weighted_remaining_endpoint_role_audit import eval_registry, match_role
from memory_weighted_wide_southeast_short_approach import envelope_clearance

core = runner.core
DOC = runner.DOC.with_name("southwest_rect8_north_arc_zero_step")
RUN = runner.RUN.with_name(DOC.name)


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    deadline = progress["roles_deadline_epoch"]
    guard = runner.front.make_guard(deadline - 5, audit=True)
    audit = role == "audit"
    root = core.read(core.ROOT / auth["root_file"])
    static, atlas, envelope = (core.read(core.ROOT / auth[key][role])
                               for key in ("static", "geometry", "envelope"))
    assert root["split"] == "training_only" and root["start_yaw_rad"] == 0.
    assert static["static_qualified"] and static["root"] == root["id"]
    assert atlas["identity"] == envelope["identity"] and atlas["identity"]["scene_sha256"] == auth["scene_sha256"]
    expected = static["initial_right_return"]
    assert expected["ray"] == 8
    with patch.multiple(zero, RUN=RUN, initial_footprint=initial_body):
        reading = zero.measure(auth, root, atlas, audit, guard, deadline, role)
    reset = reading["reset"]
    roles = match_role(root, reset, eval_registry(auth), .65, audit)
    actual = reading["rays"][expected["ray"]]
    lo = np.asarray(reading["body"]["world_xy_lower_m"])
    hi = np.asarray(reading["body"]["world_xy_upper_m"])
    old = envelope["bounds"]["all_geometries"]
    start = np.asarray(root["start"])
    body_inside = bool(np.all(start + old["lower_m"] <= lo) and np.all(hi <= start + old["upper_m"]))
    gaps = {name: round(envelope_clearance(lo, hi, shape, audit) - .01, 8)
            for name, shape in atlas["obstacles"].items()}
    gaps["arena_boundary"] = round(float(min((7. - hi).min(), (7. + lo).min())) - .01, 8)
    gates = dict(
        no_contact=not reading["initial_contact"], unique_integral=reset["integration_sha256"] not in auth["known_integrals"],
        role=not roles["exact"] and not roles["joint_near"], body_inside_all_angle_box=body_inside,
        positive_reset_clearance=min(gaps.values()) > 0., rays=all(r["verified"] for r in reading["rays"]),
        fixed_reflection=actual["predicted_surface"] == root["obstacle"] and
        abs(actual["measured_m"] - expected["distance_m"]) <= 2e-6,
    )
    guard()
    return dict(state="STAGE_SOUTHWEST_RECT8_NORTH_ARC_ZERO_STEP_AUDITED", root=root["id"],
                qualified=all(gates.values()), gates=gates, **reading,
                selected_reflection=dict(expected=expected, actual=actual),
                clearance_m=gaps, evaluation_metadata=roles,
                native_initializations=1, native=0, native_physics_steps=0,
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
