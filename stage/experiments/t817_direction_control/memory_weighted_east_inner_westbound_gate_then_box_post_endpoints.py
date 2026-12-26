"""Exactly one T501 and T786 episode, with raw front steering retained."""

from functools import partial
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import memory_weighted_east_inner_westbound_gate_then_box_post_zero_step as reset
import memory_weighted_east_midband_post_then_wall_gate_endpoints as prior

endpoints, metrics = prior.endpoints, prior.metrics
runner, core = endpoints.runner, endpoints.core
DOC = reset.DOC.with_name("east_inner_westbound_gate_then_box_post_endpoints")
RUN = reset.RUN.with_name(DOC.name)
ENTRY = Path(__file__).resolve()
BASE_COLLECT = endpoints.collect


def open_qualified_session(expected, session_type, worker, job, root, guard, charge, audit):
    import mujoco

    assert root["field_xy_m"] == {"lower": list(reset.LOWER), "upper": list(reset.UPPER)}
    assert root["physics_step_s"] == .002 and root["hold_physics_steps"] == 100 and root["cap"] == 34697
    assert mujoco.get_mjcb_control() is None
    with patch.multiple(reset.baseline, LOWER=reset.LOWER, UPPER=reset.UPPER):
        session, before, old, moved = reset.open_training_session(session_type, worker, job, root,
            guard, charge, audit, evidence_folder=RUN / ("audit" if audit else "main"))
    try:
        assert before == expected["before"] and moved == expected["moved"]
        assert session.construction_evidence == expected["construction"]
        assert reset.baseline.matching_leaves(session.env, root["obstacles"]) == expected["collision_tree_leaves"]
        assert core.inspect_reset(session) == expected["reset"] and not session.env._collision()
        return session, before, old, moved, None
    except BaseException:
        session.close()
        raise


def collect(session, worker, mix, root, weight, space, height, folder, audit):
    """Read actual front hinge positions after each charged physical step."""
    env = session.env
    model = env.model
    joints = [int(model.actuator_trnid[a, 0]) for a in (env.id_lf_steer, env.id_rf_steer)]
    columns = [int(model.jnt_qposadr[j]) for j in joints]
    assert len(set(columns)) == 2
    path = folder / "front_steering.f64"
    original = session.physics
    count = 0
    with path.open("xb") as stream:
        def charge():
            nonlocal count
            original()
            stream.write(np.array([session.steps, env.data.time, *env.data.qpos[columns]], dtype="<f8").tobytes())
            count += 1
            if count % 100 == 0: stream.flush()
        session.physics = charge
        try:
            BASE_COLLECT(session, worker, mix, root, weight, space, height, folder, audit)
        finally:
            session.physics = original
    assert count == session.steps and path.stat().st_size == count*32
    core.write(folder / "STEERING_ACCOUNT.json", dict(steps=count, columns=columns, joints=joints,
        fields=["step", "time_s", "left_front_steer_rad", "right_front_steer_rad"],
        sha256=runner.front.sync.file_sha(path), bytes=path.stat().st_size))


def steering_readback(auth):
    stop = core.read(RUN / "PROGRESS.json")["roles_deadline_epoch"] - 8
    guard = runner.front.make_guard(stop, audit=True)
    while not all((RUN / role / "STEERING_ACCOUNT.json").is_file() for role in endpoints.ROLE_WEIGHT):
        guard(); time.sleep(.1)
    result = []
    for role in endpoints.ROLE_WEIGHT:
        folder = RUN / role
        metadata = core.read(folder / "STEERING_ACCOUNT.json")
        rows = np.fromfile(folder / "front_steering.f64", dtype="<f8").reshape(-1, 4)
        physics = np.fromfile(folder / "physics.f64", dtype="<f8").reshape(-1, endpoints.ROW_SIZE)
        assert len(rows) == len(physics) == metadata["steps"] and np.isfinite(rows).all()
        np.testing.assert_array_equal(rows[:, :2], physics[:, :2])
        assert runner.front.sync.file_sha(folder / "front_steering.f64") == metadata["sha256"]
        result.append(metadata)
    return result


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    assert runner.front.sync.file_sha(core.ROOT / prior.ANCHOR_SOURCE) == prior.ANCHOR_SHA256
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=ENTRY), patch.multiple(endpoints.pair, DOC=DOC, RUN=RUN):
        if role == "supervise":
            with reset.pause_on_overlap(runner, RUN): endpoints.pair.supervise(auth)
        else:
            assert role in endpoints.ROLE_WEIGHT
            expected = core.read(core.ROOT / auth["zero_step"][role])
            adapter = SimpleNamespace(open_training_session=partial(open_qualified_session, expected))
            with patch.multiple(endpoints, DOC=DOC, RUN=RUN, zero=adapter, collect=collect), \
                 patch.object(metrics, "RUN", RUN), patch.object(prior, "RUN", RUN):
                result = endpoints.solve(auth, role)
                result["state"] = "STAGE_EAST_INNER_WESTBOUND_GATE_THEN_BOX_POST_ENDPOINTS_AUDITED"
                result["progress_readback"] = metrics.describe_progress(auth)
                root = core.read(core.ROOT / auth["root_file"])
                result["terminal_readback"] = prior.terminal_progress(root["goal"])
                result["steering_readback"] = steering_readback(auth)
            core.write(RUN / f"{role}_result.json", result)
