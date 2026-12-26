"""Verify accounting on the existing native hold loop with synthetic successors."""

from copy import copy
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_vehicle_envelope as runner
from memory_weighted_west_extension_reset_contract import boundary_summary

core = runner.core
DOC = runner.DOC.with_name("drive_domain_stop_contract")
RUN = runner.RUN.with_name(DOC.name)


def domain_violations(qpos, cols, home, domain, audit):
    if not np.isfinite(qpos).all():
        return ["missing"]
    w, x, y, z = qpos[3:7]
    assert abs(math.hypot(w, x, y, z) - 1.) < 1e-10
    if audit:
        tilt = math.degrees(math.acos(min(1., max(-1., 1. - 2.*(x*x + y*y)))))
        delta = [math.degrees(abs(qpos[col] - value)) for col, value in zip(cols, home, strict=True)]
    else:
        tilt = math.degrees(2.*math.atan2(math.hypot(x, y), math.hypot(w, z)))
        delta = np.degrees(abs(qpos[cols] - home))
    limit = domain["joint_degrees"]
    result = ["base_height"] if qpos[2] < domain["base_z_min"] else []
    if tilt > domain["tilt_deg_max"] + 1e-10:
        result.append("base_tilt")
    for i, (value, cap) in enumerate(zip(delta, limit, strict=True), 1):
        if value > cap:
            result.append(f"joint_{i}")
    return result


class AdministrativeStop(Exception):
    """A charged successor invalidated the registered geometric domain."""


def observation_record(step, qpos, raw, cols, home, domain, audit):
    domain_flags = domain_violations(qpos, cols, home, domain, audit)
    if domain_flags == ["missing"]:
        sides = []
    else:
        bounds = boundary_summary([qpos[:2]], audit)["first_by_side"]
        sides = [key for key, event in bounds.items() if event is not None]
    return dict(step=step, domain=domain_flags, boundary_sides=sides,
                raw_collision=bool(raw.get("collision")), raw_arrival=bool(raw.get("reach_goal")),
                raw_timeout=bool(raw.get("timeout")))


def fixed_cases(session, cols, home, domain, audit, guard):
    original = session.env.data.qpos.copy()
    assert not domain_violations(original, cols, home, domain, audit)
    tilted = original.copy()
    tilted[3:7] = [math.cos(math.radians(1.)), math.sin(math.radians(1.)), 0., 0.]
    assert domain_violations(tilted, cols, home, domain, audit) == ["base_tilt"]
    missing = original.copy()
    missing[2] = math.nan
    assert domain_violations(missing, cols, home, domain, audit) == ["missing"]

    combined, lowered, outside = (original.copy() for _ in range(3))
    combined[0] = -9.01
    combined[cols[1]] += math.radians(4.)
    lowered[2] = .20
    outside[1] = 7.01
    tests = [
        (3, combined, dict(reach_goal=True), ["joint_2"], ["west"]),
        (2, lowered, dict(collision=True), ["base_height"], []),
        (1, outside, dict(timeout=True), [], ["north"]),
    ]
    results = []
    for count, invalid, raw, violations, sides in tests:
        guard()
        probe = copy(session)
        probe.guard = lambda physical=False: guard()
        calls, charged = [], []

        def fake_successor(env, action):
            assert env is session.env and np.array_equal(action, [0., 0.])
            index = len(calls) + 1
            assert index <= count
            evidence = raw if index == count else {}
            calls.append(invalid if index == count else original)
            term = evidence.get("reach_goal", False) or evidence.get("collision", False)
            return session.obs, 0., term, evidence.get("timeout", False), evidence

        def charge():
            assert probe.steps == len(calls) == len(charged) + 1
            row = observation_record(probe.steps, calls[-1], probe.info, cols, home, domain, audit)
            charged.append(row)
            if row["domain"] or row["boundary_sides"]:
                raise AdministrativeStop

        probe.physics = charge
        with patch.object(probe.native, "step_checked", fake_successor):
            try:
                probe.step(forced=np.zeros(2, dtype=np.float32))
            except AdministrativeStop:
                pass
            else:
                raise AssertionError("the normal decision row must not complete")
        assert len(calls) == len(charged) == count and not probe.rows
        assert all(not row["domain"] and not row["boundary_sides"] for row in charged[:-1])
        assert charged[-1]["domain"] == violations and charged[-1]["boundary_sides"] == sides
        results.append(dict(steps=charged, stop_step=count, regular_decisions=0, admittable_trajectory=False))
    assert core.same(original, session.env.data.qpos) and session.steps == 0 and not session.rows
    return results


def solve(auth, role):
    height = core.read(core.ROOT / auth["height_domain"][role])
    topology = core.read(core.ROOT / auth["topology"][role])
    assert height["camera_certified"] and height["observed_domain_complete"]
    assert topology["identity"] == height["identity"]
    original_setup = core.setup_native
    original_open = core.open_session
    captured = {}

    def setup(*args, **kwargs):
        value = original_setup(*args, **kwargs)
        captured["worker"] = value[2]
        return value

    def opened(*args, **kwargs):
        session = original_open(*args, **kwargs)
        captured["session"] = session
        return session

    def measure(env, mujoco, _prior, audit, guard):
        session = captured["session"]
        assert session.env is env and captured["worker"]["actor"] is None
        model = env.model
        assert model.jnt_qposadr[0] == 0 and model.jnt_bodyid[0] == topology["root_body"] == 1
        joints = [row["id"] for row in topology["joints"] if (row["name"] or "").startswith("fr3_joint")]
        assert len(joints) == 7
        cols = model.jnt_qposadr[joints].tolist()
        home = env.data.qpos[cols].copy()
        assert home.tolist() == height["reference_joint_positions"]
        return dict(qpos_columns=cols, cases=fixed_cases(session, cols, home, height["domain"], audit, guard),
                    tilt_control_verified=True, missing_control_verified=True, synthetic_steps=6)

    with patch.multiple(core, setup_native=setup, open_session=opened), patch.object(runner, "measure", measure):
        output = runner.solve(auth, role)
    return dict(output, state="STAGE_DRIVE_DOMAIN_STOP_CONTRACT_AUDITED")


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role = sys.argv[1]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
