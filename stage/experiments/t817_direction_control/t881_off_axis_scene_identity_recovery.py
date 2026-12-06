"""Recover T881 after a geometry enumeration assertion before mutation."""

import argparse
from collections import deque
import json
from pathlib import Path
from unittest.mock import patch

from three_arm_backup import RECEIPT_STATE, sync
import t881_off_axis_scene_identity as original


ROOT = original.ROOT
DOC = original.DOC.with_name("t881_off_axis_scene_identity_recovery")
RUN = original.RUN.with_name(DOC.name)
supervisor = original.supervisor

def translate(session, witness, native, delta, mujoco, np, refit_world):
    env, model = session.env, session.env.model
    geom = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,original.CIRCLE)
    assert geom >= 0 and int(model.geom_bodyid[geom]) == 0
    before = model.geom_pos.copy()
    before_world = env.data.geom_xpos[geom].copy()
    sizes = model.geom_size.copy()
    masks = model.geom_contype.copy(), model.geom_conaffinity.copy()
    integration = native.R.integration(env).copy()
    hp, hg, ht = witness.get(env)
    model.geom_pos[geom, :2] += delta
    refit_world(model, [geom])
    state = mujoco.mjtState.mjSTATE_INTEGRATION
    mujoco.mj_setState(model, env.data, integration, state)
    mujoco.mj_forward(model, env.data)
    mujoco.mj_setState(model, env.data, integration, state)
    assert np.array_equal(integration, native.R.integration(env))
    unchanged = np.arange(model.ngeom) != geom
    assert np.array_equal(model.geom_pos[unchanged], before[unchanged])
    assert np.array_equal(model.geom_size, sizes)
    assert np.array_equal(model.geom_contype, masks[0]) and np.array_equal(model.geom_conaffinity, masks[1])
    translated_world = env.data.geom_xpos[geom].copy()
    np.testing.assert_allclose(translated_world-before_world, np.r_[delta, 0.], rtol=0., atol=1e-12)
    start, count = (int(model.body_bvhadr[0]), int(model.body_bvhnum[0]))
    leaf = [idx for idx in range(start, start+count)
            if model.bvh_nodeid[idx] == geom and (model.bvh_child[idx] == -1).all()]
    assert len(leaf) == 1 and np.array_equal(model.bvh_aabb[leaf[0], :3], translated_world)

    lidar = env._lidar48()
    frame = env._history_frame(lidar, *env._goal_state()[1:])
    for history in env.history:
        history[:8] = frame[:8]
    witness.events[id(env)] = deque([(history, pose.copy(), goal.copy(), float(clock))
                                     for history, pose, goal, clock in zip(env.history, hp, hg, ht, strict=True)],
                                    maxlen=48)
    session.obs = np.asarray(env._observation(update_history=False), np.float32)
    session.scene = native.C.model_hash(env)
    return before_world, translated_world


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise",action="store_true")
    mode.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    auth = sync.read(DOC/"AUTHORIZATION.json")
    if args.supervise:
        supervisor.DOC,supervisor.RUN,supervisor.ENTRY = DOC,RUN,Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        first = sync.read(original.RUN/"main_result.json")
        assert first["qualified_count"] == 0 and first["delta_xy_m"] == auth["failed_attempt_delta_xy_m"]
        assert all("len(ids) == 1" in row["rejected"] for row in first["rows"].values())
        assert sync.read(original.DOC/"EXECUTION.json")["audit_pass"]
        assert sync.read(original.DOC/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
        with patch.multiple(original,RUN=RUN,translate=translate):
            result = original.solve(auth,args.audit)
        role = "audit" if args.audit else "main"
        with (RUN/f"{role}_result.json").open("x") as stream:
            json.dump(result,stream,indent=2,allow_nan=False)
            stream.write("\n")
