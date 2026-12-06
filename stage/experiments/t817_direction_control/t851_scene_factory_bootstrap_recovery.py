"""Complete the unconsumed T851 reset checks with the verified factory bootstrap."""

import argparse
import json
import os
from pathlib import Path
import platform
import time
import traceback

from t851_zero_offset_scene_identity import DOC as ORIGINAL_DOC, RUN as ORIGINAL_RUN
from t851_zero_offset_scene_identity import identity, jobs, read, supervisor


ENTRY = Path(__file__).resolve()
DOC = ORIGINAL_DOC / "factory_bootstrap_recovery"
RUN = ORIGINAL_RUN.with_name("t851_zero_offset_scene_identity_factory_bootstrap")


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    deadline = min(auth["stop_epoch"], time.time() + limit)
    assert auth["max_native"] == auth["max_physics"] == auth["max_optimizer_steps"] == 0
    assert auth["max_resets_per_role"] == 6
    assert read(ORIGINAL_DOC / "ENTRY_FAILURE.json")["resets_attempted"] == 0

    def guard():
        if time.time() >= deadline:
            raise TimeoutError("T851 reset deadline")
        supervisor.check_resources()

    def forbid(*_args, **_kwargs):
        raise RuntimeError("T851 permits initialization only")

    import mujoco
    from g_seed0_pressure import modules
    from t851_zero_offset_scene_identity import COURSE

    guard()
    panel, logic, _, factory = modules()
    torch = logic.L.torch
    # The verified native factory checks historical Stage bootstrap files on load.
    # Never instantiate the evaluation Actor or execute a Torch module.
    torch.nn.Module._call_impl = forbid
    torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = forbid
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
