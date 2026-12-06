"""Lock and check two new full-field resets without stepping or inference."""

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261206/t827_prospective_resets"
RUN = ROOT / "stage/runs/t817_direction_control/t827_prospective_resets"
UNIT = "stage-t827-prospective-resets.service"
GEOMETRY = ROOT / "stage/experiments/t502_fullfield_probe/protocol.json"
TEMPLATE = ROOT / "stage/runs/t817_direction_control/kl_solver_comparison/block-3/INPUT_CONTRACT.json"
TEMPLATE_ID = "t502_field_sector0_offset1"
ROOTS = ("t827_field_northeast", "t827_field_southwest")
START_ANGLES = (3 * math.pi / 8, 11 * math.pi / 8)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    geometry = read(GEOMETRY)["geometry_contract"]
    template = read(TEMPLATE)["tasks"][TEMPLATE_ID]
    original = template["job"]
    radius = math.hypot(*original["fullfield_start_pose"][:2])
    goal_angle = math.atan2(original["fullfield_goal_xy"][1], original["fullfield_goal_xy"][0])
    assert radius == 6.8 and original["case"]["step_cap"] == 34697
    assert original["fullfield_start_pose"][1] == 0 and original["fullfield_start_pose"][0] > 0
    assert sha(Path(original["exact_snapshot"])) == template["reset_snapshot_sha256"]
    used_positions = [position for item in geometry.values()
                      for position in (item["start_pose"][:2], item["goal_xy"])]
    tasks = {}
    for name, angle in zip(ROOTS, START_ANGLES, strict=True):
        start, goal = ([radius * math.cos(value), radius * math.sin(value)]
                       for value in (angle, angle + goal_angle))
        assert all(math.dist(used, candidate) > 2.6
                   for used in used_positions for candidate in (start, goal))
        yaw = original["fullfield_start_pose"][2] + angle
        turn = math.atan2(math.sin(yaw), math.cos(yaw))
        job = {key: value for key, value in original.items() if key not in ("initial_contract", "start_sector")}
        job.update(id=name, source_reset_id=name, fullfield_start_pose=[*start, turn], fullfield_goal_xy=goal)
        tasks[name] = job
    return dict(tasks=tasks, source_sha256={str(path.relative_to(ROOT)): sha(path) for path in (GEOMETRY, TEMPLATE)},
                expected_scene_sha256=original["initial_contract"]["scene_sha256"])


def measure(audit):
    import supervise_model_validation as supervisor
    from t823_fixed_new_reset import reset_identity, study

    assert os.sched_getaffinity(0) == {14}
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    auth = read(DOC / "AUTHORIZATION.json")
    assert auth["max_native"] == auth["max_physics"] == auth["max_optimizer_steps"] == 0
    locked = read(DOC / "RESET_DRAFT.json")
    assert locked == build()
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time() + auth["audit_limit_s" if audit else "main_limit_s"])

    def guard():
        assert time.time() < deadline
        supervisor.check_resources()

    def forbid(*_args, **_kwargs):
        raise RuntimeError("T827 is reset-only")

    guard()
    panel, logic, _, factory = study.modules()
    torch = logic.L.torch
    torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = forbid
    panel.OUT = logic.C.OUT = logic.C.DOC = RUN
    runtime = factory.install(logic)
    logic.Native.start(study.CPU - 8, deadline)
    try:
        identities = {}
        for name, job in locked["tasks"].items():
            guard()
            identity = reset_identity(logic, panel.P, None, job, guard, forbid)
            assert identity["scene_sha256"] == locked["expected_scene_sha256"]
            assert identity["goal_xy"] == job["fullfield_goal_xy"]
            identities[name] = identity
        for field in ("integration_sha256", "initial120_sha256", "goal_xy"):
            assert identities[ROOTS[0]][field] != identities[ROOTS[1]][field]
    finally:
        logic.Native.close()
    guard()
    return dict(state="ZERO_PHYSICS_RESET_IDENTITY", identities=identities, runtime=runtime,
                native_physics_steps=0, optimizer_steps=0, model_calls=0,
                duration_contract=dict(native=0, physics=0, commands=0, reset_identities=len(identities)),
                elapsed_seconds=time.monotonic() - started, isolation_sampled_seconds=isolation)


def drive():
    import three_arm_driver as driver
    from three_arm_backup import sync

    label = "t827-prospective-resets"
    auth = read(DOC / "AUTHORIZATION.json")
    driver.paths = lambda _: (DOC, RUN)
    with (RUN.parent / "t827_prospective_reset_driver.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        intent = DOC / "LAUNCH_INTENT.json"
        if not intent.exists():
            assert not RUN.exists()
            assert not driver.call(["systemctl", "--user", "list-units", "stage-*.service",
                                    "--state=active,activating,deactivating,reloading",
                                    "--no-legend", "--no-pager"], auth["stop_epoch"])
            remaining = int(auth["stop_epoch"] - time.time())
            assert remaining > auth["main_limit_s"] + auth["audit_limit_s"] + 115
            sync.save(intent, dict(unit=UNIT, epoch=time.time()))
            driver.call(["systemd-run", "--user", f"--unit={UNIT}", "-p", f"WorkingDirectory={ROOT}",
                         "-p", "MemoryMax=8G", "-p", "MemorySwapMax=0", "-p", "CPUQuota=100%",
                         "-p", "AllowedCPUs=14", "-p", "Nice=19", f"-p", f"RuntimeMaxSec={remaining}",
                         "/usr/bin/env", *driver.ENV, sys.executable, str(Path(__file__).resolve()),
                         "--supervise"], auth["outer_stop"], limit=15)
        driver.closeout(label, dict(all_stop=auth["outer_stop"]), auth)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--draft", action="store_true")
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--drive", action="store_true")
    args = parser.parse_args()
    if args.draft:
        print(json.dumps(build(), indent=2, allow_nan=False))
    elif args.drive:
        drive()
    elif args.supervise:
        import supervise_model_validation as supervisor

        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = DOC, RUN, Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = read(DOC / "AUTHORIZATION.json")["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        result = measure(args.audit)
        role = "audit" if args.audit else "main"
        with (RUN / f"{role}_result.json").open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
