"""Qualify the six fixed T792 reset identities at zero scene offset."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time
import traceback

import supervise_model_validation as supervisor


ROOT = supervisor.ROOT
ENTRY = Path(__file__).resolve()
DOC = ROOT / "stage/docs/day_20261206/t851_zero_offset_scene_identity"
RUN = ROOT / "stage/runs/t817_direction_control/t851_zero_offset_scene_identity"
SOURCE = ROOT / "stage/docs/day_20261201/t792/fixed_batch_gate/INPUT_CONTRACT.json"
COURSE = ROOT / "stage/experiments/t331_policy_prefix_retry/protocol.json"
TRAIN = ("t502_field_sector0_offset1", "t502_field_sector7_offset2")
EVAL = ("dev_task6_21", "hold_task6_06", "t502_field_sector2_offset1", "t502_field_sector5_offset1")
UNIT = "stage-t851-zero-offset-scene-identity.service"


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def jobs(auth):
    source = read(SOURCE)["tasks"]
    assert tuple(source) == TRAIN + EVAL
    assert auth["training"] == list(TRAIN) and auth["evaluation"] == list(EVAL)
    assert auth["circle_shift_x_m"] == 0.0 and read(COURSE)["circle_shift_x_m"] == 0.6
    locked = {}
    for name in (*TRAIN, *EVAL):
        row = source[name]
        original = row["job"]
        assert original["id"] == name and original.get("circle_shift_x_m", 0.6) == 0.6
        snapshot = Path(original["exact_snapshot"]).resolve()
        assert str(snapshot.relative_to(ROOT)) in auth["inputs_sha256"]
        assert sha(snapshot.read_bytes()) == row["reset_snapshot_sha256"]
        job = {key: value for key, value in original.items()
               if key not in ("initial_contract", "expected_initial120_sha256")}
        job["circle_shift_x_m"] = auth["circle_shift_x_m"]
        locked[name] = dict(job=job, original_identity=original["initial_contract"])
    return locked


def identity(worker, job, mujoco, np, guard, forbid):
    # Use the same task factory and packet code without the subclass assertion
    # that requires the already registered scene. Check the new scene below.
    worker["module"].ACTIVE = dict(worker["original"], circle_shift_x_m=job["circle_shift_x_m"])
    session = worker["owner"].F.FieldSession(job, worker["native"], worker["create"],
                                             worker["wrapper"], guard, forbid)
    try:
        env = session.env
        packet = session.packet()
        assert session.steps == env.step_count == env.data.time == 0 and not session.rows
        assert session.q is None and not session.hidden.any() and not env._collision()
        assert session.cap == env.max_steps == job["case"]["step_cap"]
        assert session.initial.shape == (203,) and packet.shape == (120,) and packet.dtype == np.float32
        assert np.isfinite(session.initial).all() and np.isfinite(packet).all()
        obstacle = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "real_circle_obs_9")
        assert obstacle >= 0 and env.model.geom_bodyid[obstacle] == 0
        return dict(scene_sha256=session.scene, integration_sha256=sha(session.initial.tobytes()),
                    initial120_sha256=sha(packet.tobytes()), goal_xy=session.goal.tolist(),
                    start_pose=list(env._pose()[:3]), circle_xyz=env.data.geom_xpos[obstacle].tolist(),
                    timestep_seconds=float(env.model.opt.timestep), step_cap=session.cap,
                    collision=False, integration_dtype=session.initial.dtype.str,
                    observation_dtype=packet.dtype.str, integration=session.initial.tolist(),
                    observation=packet.tolist())
    finally:
        session.close()


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    deadline = min(auth["stop_epoch"], time.time() + limit)
    assert auth["max_native"] == auth["max_physics"] == auth["max_optimizer_steps"] == 0
    assert auth["max_resets_per_role"] == len(TRAIN) + len(EVAL)

    def guard():
        if time.time() >= deadline:
            raise TimeoutError("T851 reset deadline")
        supervisor.check_resources()

    def forbid(*_args, **_kwargs):
        raise RuntimeError("T851 permits initialization only")

    import mujoco
    from g_seed0_pressure import modules

    guard()
    panel, logic, _, factory = modules()
    torch = logic.L.torch
    torch.load = torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = forbid
    logic.L.make_actor = lambda: None
    mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = forbid
    assert mujoco.get_mjcb_control() is None
    root = RUN / ("audit_worker" if audit else "main_worker")
    root.mkdir()
    panel.OUT = logic.C.OUT = logic.C.DOC = root
    locked = jobs(auth)
    (root / "INPUT_CONTRACT.json").write_text(json.dumps(dict(tasks=locked), indent=2) + "\n")
    runtime = factory.install(logic)
    native = logic.Native
    native.start(6, deadline)
    rows = {}
    try:
        assert native.worker["actor"] is None
        for name, item in locked.items():
            guard()
            original = item["original_identity"]
            try:
                row = identity(native.worker, item["job"], mujoco, logic.np, guard, forbid)
            except AssertionError as exc:
                frame = traceback.extract_tb(exc.__traceback__)[-1]
                rows[name] = dict(rejected=str(exc) or frame.line, source=Path(frame.filename).name)
                continue
            row.update(original=original,
                       distinct_scene=row["scene_sha256"] != original["scene_sha256"],
                       same_mechanics=row["integration_sha256"] == original["integration_sha256"]
                       and row["goal_xy"] == original["goal_xy"] and row["timestep_seconds"] == 0.002)
            rows[name] = row
    finally:
        assert native.close() == os.getpid()
    guard()
    usable = all("scene_sha256" in row for row in rows.values())
    distinct = sum(row.get("distinct_scene", False) for row in rows.values())
    no_overlap = usable and len({(row["integration_sha256"], tuple(row["goal_xy"]))
                                for row in rows.values()}) == len(rows)
    passed = (no_overlap and distinct == len(rows) and all(row["same_mechanics"] for row in rows.values())
              and len({row["scene_sha256"] for row in rows.values()}) == 1
              and len({tuple(row["circle_xyz"]) for row in rows.values()}) == 1)
    assert mujoco.get_mjcb_control() is None
    return dict(state="ZERO_OFFSET_SCENE_QUALIFIED" if passed else "ZERO_OFFSET_SCENE_GATE_FAILED",
                qualified=passed, rows=rows, distinct_scene_count=distinct, reset_pairs_disjoint=no_overlap,
                original_course_scene_sha256=read(COURSE)["original_geometry"]["scene_sha256"],
                runtime=runtime, mujoco_version=mujoco.__version__, architecture=platform.machine(),
                integration_mask=int(mujoco.mjtState.mjSTATE_INTEGRATION), model_calls=0,
                native_physics_steps=0, optimizer_steps=0,
                duration_contract=dict(native=0, physics=0, commands=0, reset_identities=len(rows)),
                elapsed_seconds=time.monotonic() - started, isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = read(DOC / "AUTHORIZATION.json")
    if args.supervise:
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = DOC, RUN, ENTRY
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        role = "audit" if args.audit else "main"
        with (RUN / f"{role}_result.json").open("x") as stream:
            json.dump(solve(auth, args.audit), stream, indent=2, allow_nan=False)
            stream.write("\n")
