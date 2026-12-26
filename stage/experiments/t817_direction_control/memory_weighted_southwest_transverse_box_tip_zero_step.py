"""Validate the registered southwest box reset before any Stage physics step."""

import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_northwest_corner_box_departure_zero_step as original

runner, core, field = original.runner, original.core, original.field
DOC = runner.DOC.with_name("southwest_transverse_box_tip_zero_step")
RUN = runner.RUN.with_name(DOC.name)
LOWER = (-9., -10.)
UPPER = (7., 7.)


def open_training_session(session_type, worker, job, root, guard, charge, audit):
    import mujoco
    from t665_native import Base
    import t881_off_axis_scene_identity_recovery as scene

    native, witness = worker["owner"].E.N.K, worker["wrapper"]
    assert job["stage_field_xy"] == [list(LOWER), list(UPPER)]
    factory = field.field_factory(Base.F.BASE_TASK,native,witness,mujoco)
    with patch.multiple(field,LOWER=LOWER,UPPER=UPPER), patch.object(native.R,"task_env",factory):
        session = core.open_session(session_type,worker,job,guard,charge)
    try:
        before = core.inspect_reset(session)
        env = session.env
        name = root["obstacle"]
        assert name=="real_rect_obs_6"
        geom = env.model.geom(name).id
        delta = np.asarray(root["obstacle_xy"])-env.data.geom_xpos[geom,:2]
        bvh = {}

        def refit(model, changed):
            assert changed==[geom]
            bvh.update(original.refit_translated_box(model,geom,mujoco,audit))

        guard()
        with patch.object(scene.original,"CIRCLE",name):
            before_xy,moved_xy = scene.translate(session,witness,native,delta,mujoco,np,refit)
        return session,before,before_xy.tolist(),moved_xy.tolist(),bvh
    except BaseException:
        session.close()
        raise


def solve(auth, role):
    lineage = core.read(core.ROOT / auth["lineage"][role])
    static = core.read(core.ROOT / auth["static"][role])
    assert lineage["qualified"] and lineage["root"]==static["root"]
    with patch.multiple(original,RUN=RUN,open_training_session=open_training_session):
        result = original.solve(auth,role)
    x,y = LOWER
    probes = [(x,y),(math.nextafter(x,-math.inf),y),(x,math.nextafter(y,-math.inf))]
    with patch.multiple(field,LOWER=LOWER,UPPER=UPPER):
        boundary = field.boundary_summary(probes,role=="audit")
    result["gates"]["boundary_scoring"] = boundary["first_by_side"] == dict(west=1,south=2,east=None,north=None)
    result["gates"] = {key:bool(value) for key,value in result["gates"].items()}
    result["qualified"] = all(result["gates"].values())
    result["boundary_scoring"] = boundary
    result["state"] = "STAGE_SOUTHWEST_TRANSVERSE_BOX_TIP_ZERO_STEP_AUDITED"
    return result


if __name__=="__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role=="supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN/f"{role}_result.json",solve(auth,role))
