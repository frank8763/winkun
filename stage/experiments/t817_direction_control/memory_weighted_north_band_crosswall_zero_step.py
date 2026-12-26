"""Apply the audited Stage zero-step reset checks to a north-only expansion."""

import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_northwest_corner_box_departure_zero_step as legacy

runner, core, field = legacy.runner, legacy.core, legacy.field
DOC = runner.DOC.with_name("north_band_crosswall_zero_step")
RUN = runner.RUN.with_name(DOC.name)
LOWER = (-7., -7.)
UPPER = (7., 9.)


def open_training_session(session_type, worker, job, root, guard, charge, audit):
    import mujoco
    from t665_native import Base
    import t881_off_axis_scene_identity_recovery as scene

    native = worker["owner"].E.N.K
    witness = worker["wrapper"]
    assert job["stage_field_xy"] == [list(LOWER), list(UPPER)]
    factory = field.field_factory(Base.F.BASE_TASK, native, witness, mujoco)
    with patch.multiple(field, LOWER=LOWER, UPPER=UPPER), patch.object(native.R, "task_env", factory):
        session = core.open_session(session_type, worker, job, guard, charge)
    try:
        before = core.inspect_reset(session)
        env = session.env
        name = root["obstacle"]
        assert name == "real_rect_obs_2"
        geom = env.model.geom(name).id
        delta = np.asarray(root["obstacle_xy"]) - env.data.geom_xpos[geom, :2]
        bvh = {}

        def refit(model, changed):
            assert changed == [geom]
            bvh.update(legacy.refit_translated_box(model, geom, mujoco, audit))

        guard()
        with patch.object(scene.original, "CIRCLE", name):
            old, moved = scene.translate(session, witness, native, delta, mujoco, np, refit)
        return session, before, old.tolist(), moved.tolist(), bvh
    except BaseException:
        session.close()
        raise


def solve(auth, role):
    with patch.multiple(legacy, RUN=RUN, open_training_session=open_training_session):
        result = legacy.solve(auth, role)
    y_limit = UPPER[1]
    probes = [(0., y_limit), (0., math.nextafter(y_limit, math.inf))]
    with patch.multiple(field, LOWER=LOWER, UPPER=UPPER):
        exact = field.boundary_summary(probes[:1], role == "audit")
        upper = field.boundary_summary(probes, role == "audit")
    hit = exact["first_crossing"] is None and upper["first_by_side"] == dict(
        west=None, south=None, east=None, north=1)
    result["gates"]["north_boundary_scoring"] = hit
    result["qualified"] = all(result["gates"].values())
    result["north_boundary_probes"] = dict(exact=exact, outside=upper)
    result["state"] = "STAGE_NORTH_BAND_CROSSWALL_ZERO_STEP_AUDITED"
    return result


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN / f"{role}_result.json", solve(auth, role))
