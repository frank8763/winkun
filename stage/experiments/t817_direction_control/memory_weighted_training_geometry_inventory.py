"""Read Stage training-side static geometry without physical integration."""

import argparse
import os
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core


LABEL = "training_geometry_inventory"
DOC = core.DOC / LABEL
RUN = core.BASE_RUN / LABEL
SUPERVISOR = core.supervisor
ROOT_ID = "train_reverse_north"


def geometry(env, mujoco, audit):
    model = env.model
    rows = {}
    for index in range(model.ngeom):
        name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, index) if audit
                else model.geom(index).name)
        if not name or not name.startswith(("real_rect_obs_", "real_circle_obs_")):
            continue
        assert int(model.geom_bodyid[index]) == 0
        kind = "box" if name.startswith("real_rect_obs_") else "cylinder"
        expected_type = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER}[kind]
        assert int(model.geom_type[index]) == expected_type
        position = model.geom_pos[index] if audit else env.data.geom_xpos[index]
        assert np.array_equal(model.geom_pos[index], env.data.geom_xpos[index])
        quaternion = model.geom_quat[index]
        if audit:
            matrix = np.empty(9)
            mujoco.mju_quat2Mat(matrix, quaternion)
            np.testing.assert_allclose(matrix, env.data.geom_xmat[index], rtol=0., atol=1e-12)
        rows[name] = dict(kind=kind, position=position.tolist(), size=model.geom_size[index].tolist(),
                          quaternion=quaternion.tolist())
    assert rows and {row["kind"] for row in rows.values()} == {"box", "cylinder"}
    assert "real_circle_obs_9" in rows
    return rows


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    deadline = min(auth["stop_epoch"], time.time() + limit)

    def guard(*_args):
        if time.time() >= deadline - 5:
            raise TimeoutError("Training geometry initialization cutoff")
        SUPERVISOR.check_resources()

    from g_seed0_pressure import modules
    import mujoco

    _, logic, _, factory = modules()
    torch = logic.L.torch
    torch.nn.Module._call_impl = torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = core.forbid
    logic.L.make_actor = lambda: None
    mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = core.forbid
    assert mujoco.get_mjcb_control() is None
    assert auth["root"]["id"] == ROOT_ID
    job, = core.jobs(dict(roots=[auth["root"]]))
    output = RUN / ("audit_factory" if audit else "main_factory")
    output.mkdir()
    guard()
    runtime, session_type, worker = core.setup_native(logic, factory, output, deadline)
    try:
        assert worker["actor"] is None
        session = core.open_session(session_type, worker, job, guard, core.forbid)
        try:
            env = session.env
            identity = core.inspect_reset(session)
            assert identity == auth["source_identity"] and not env._collision()
            assert session.steps == env.step_count == env.data.time == 0
            before = worker["owner"].E.N.K.R.integration(env).copy()
            rows = geometry(env, mujoco, audit)
            lidar = env._lidar48()
            assert len(lidar) == 48 and np.isfinite(lidar).all()
            assert core.same(before, worker["owner"].E.N.K.R.integration(env))
            assert core.inspect_reset(session) == identity and not env._collision()
        finally:
            session.close()
    finally:
        assert logic.Native.close() == os.getpid()
    guard()
    return dict(state="TRAINING_STATIC_GEOMETRY_INVENTORIED", root=ROOT_ID, identity=identity, obstacles=rows,
                lidar_sha256=core.sha(np.asarray(lidar).tobytes()), runtime=runtime, mujoco_version=mujoco.__version__,
                zero_step_resets=1, native=0, native_physics_steps=0, model_calls=0, optimizer_steps=0,
                elapsed_seconds=time.monotonic() - started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC / "AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        SUPERVISOR.save(f"{role}_result.json", solve(auth, args.audit))
