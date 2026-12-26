"""Correct the signed arc-spacing deduction using only audited source records."""

from decimal import Decimal
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from memory_weighted_vehicle_envelope import core, supervise
import memory_weighted_vehicle_envelope as runner


DOC = runner.DOC.with_name("southeast_extension_longitudinal_box_clearance_readback")
RUN = runner.RUN.with_name(DOC.name)
FIELD = {"west_limit", "south_limit", "east_limit", "north_limit"}
CORRECTION = Decimal("0.072")


def rotation_bounds(root, offset, envelope, audit):
    boxes = [(g["lower_m"], g["upper_m"]) for g in envelope["rows"]]
    assert len(boxes) == 26
    if audit:
        d = lambda x: Decimal(str(x))
        x, y = (d(s) - d(g) for s, g in zip(root["start"], root["goal"], strict=True))
        offset = d(offset)
        radius = (x*x + y*y + 2*offset*x)/(2*y)
        assert radius*radius + offset*offset < d(26.5)**2
        # For the positive heading change, atan(tan(theta)) <= tan(theta).
        numerator = x*radius + offset*y
        denominator = radius*(radius-y) + offset*(x+offset)
        assert 0 < numerator < denominator
        assert numerator/denominator/64 + d(1e-12) < d(.0025)
        for low, high in boxes:
            x, y = (max(abs(d(a)), abs(d(b))) for a, b in zip(low, high, strict=True))
            assert x*x + y*y < d(1.4)**2
    else:
        x, y = np.subtract(root["start"], root["goal"])
        radius = (x*x + y*y + 2*offset*x)/(2*y)
        end = math.atan2(x+offset, radius-y) - math.atan2(offset, radius)
        headings = (math.pi + np.linspace(0., end, 65))[::-1]
        spacings = np.diff(headings)
        assert np.all(spacings < 0) and np.abs(spacings).max() < .0025
        assert math.hypot(radius, offset) < 26.5
        far_corners = np.abs(np.asarray(boxes)).max(axis=1)
        assert np.hypot(*far_corners.T).max() < 1.4


def solve(auth, role):
    progress = core.read(RUN/"PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    worker = RUN/role
    worker.mkdir()
    os.chdir(worker)
    guard = runner.front.make_guard(progress["roles_deadline_epoch"]-4, audit=True)
    guard()
    root = core.read(core.ROOT/auth["root_file"])
    assert root["split"] == "training_only" and root["start_yaw_rad"] == math.pi
    prior = core.read(core.ROOT/auth["static"][role])
    envelope = core.read(core.ROOT/auth["envelope"][role])
    shape = core.read(core.ROOT/auth["turn_shape"][role])["shape"]
    assert envelope["identity"]["scene_sha256"] == shape["scene_sha256"]
    assert prior["root"] == root["id"] and prior["static_qualified"]
    rotation_bounds(root, shape["rear_to_target_reference_m"], envelope, role == "audit")

    # Removing the wrong-sign credit and applying the intended deduction costs
    # at most delta*(reference_radius + sqrt(2)*component_reach). The fixed
    # correction also covers the archived decimals and the smallest step roundoff.
    assert Decimal(".0025")*(Decimal("26.5") + Decimal("1.42")*Decimal("1.4")) + Decimal("1e-7") < CORRECTION
    bounds = prior["bounds"]
    assert len(bounds) == 25 and FIELD <= bounds.keys()
    corrected = {}
    for label, values in bounds.items():
        guard()
        full = Decimal(str(values["full_m"])) - CORRECTION
        conditioned = Decimal(str(values["conditional_m"])) - CORRECTION
        corrected[label] = dict(full_m=float(full), conditional_m=float(conditioned))
    clearance = all(b["full_m"] > 0 for b in corrected.values()) or (
        all(b["conditional_m"] > 0 for b in corrected.values()) and
        all(corrected[label]["full_m"] > 0 for label in FIELD)
    )
    gates = dict(prior["gates"], clearance=clearance)
    return dict(state="STAGE_ARC_SPACING_CORRECTION_AUDITED", root=root["id"],
                correction_m=float(CORRECTION), reference_radius_upper_m=26.5,
                angular_gap_upper_rad=.0025, geometry_reach_upper_m=1.4,
                corrected_bounds=corrected, gates=gates, static_qualified=all(gates.values()),
                native_initializations=0, native=0, native_physics_steps=0,
                model_calls=0, sampling_calls=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    authorization = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            supervise(authorization)
        else:
            assert role in authorization["role_cpus"]
            core.write(RUN/f"{role}_result.json", solve(authorization, role))
