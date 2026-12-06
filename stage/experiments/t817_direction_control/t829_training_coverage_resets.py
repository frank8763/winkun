"""Verify a fixed training-only reset split for the Stage coverage ablation."""

import argparse
import json
import math
from pathlib import Path

import supervise_model_validation as supervisor
import t827_prospective_resets as resets


DOC = resets.DOC.with_name("t829_training_coverage_resets")
RUN = resets.RUN.with_name("t829_training_coverage_resets")
EVAL = resets.DOC / "VERIFIED_RESET_INPUTS.json"
TRAINING = resets.ROOT / "stage/docs/day_20261130/t786/INPUT_CONTRACT.json"
ORIGIN = "t502_field_sector0_offset1"
ADDED = "t829_training_shifted_sector7"
SECOND_TRAINING_FAMILY = "t502_field_sector7_offset2"
ROTATION = -5 * math.pi / 24


def rotate(position):
    x, y = position
    return [x * math.cos(ROTATION) - y * math.sin(ROTATION),
            x * math.sin(ROTATION) + y * math.cos(ROTATION)]


def build():
    training = resets.read(TRAINING)
    requests = training["ordered_requests"][:16]
    assert any(ORIGIN in row for row in requests) and any(SECOND_TRAINING_FAMILY in row for row in requests)
    template = resets.read(resets.TEMPLATE)["tasks"][ORIGIN]
    nominal = template["job"]
    assert resets.sha(Path(nominal["exact_snapshot"])) == template["reset_snapshot_sha256"]
    rotated = {key: value for key, value in nominal.items() if key not in ("initial_contract", "start_sector")}
    x, y, yaw = nominal["fullfield_start_pose"]
    rotated.update(id=ADDED, source_reset_id=ADDED,
                   fullfield_start_pose=[*rotate((x, y)), yaw + ROTATION],
                   fullfield_goal_xy=rotate(nominal["fullfield_goal_xy"]))
    known_geometry = resets.read(resets.GEOMETRY)["geometry_contract"]
    known_endpoints = [position for row in known_geometry.values()
                       for position in (row["start_pose"][:2], row["goal_xy"])]
    assert min(math.dist(known, created) for known in known_endpoints
               for created in (rotated["fullfield_start_pose"][:2], rotated["fullfield_goal_xy"])) > 0.8
    tasks = {ORIGIN: nominal, ADDED: rotated}
    used = [job[key][:2] for job in tasks.values() for key in ("fullfield_start_pose", "fullfield_goal_xy")]
    holdout = resets.read(EVAL)
    assert holdout["state"] == "RESET_IDENTITY_INDEPENDENTLY_VERIFIED"
    evaluation = [task["job"][key][:2] for task in holdout["tasks"].values()
                  for key in ("fullfield_start_pose", "fullfield_goal_xy")]
    clearance = min(math.dist(train, test) for train in used for test in evaluation)
    assert clearance > 2.6
    assert math.isclose(math.dist(rotated["fullfield_start_pose"][:2], rotated["fullfield_goal_xy"]),
                        nominal["case"]["distance_m"], rel_tol=0., abs_tol=1e-12)
    assert all(job["case"]["step_cap"] == 34697 for job in tasks.values())
    return dict(tasks=tasks, min_training_evaluation_endpoint_distance_m=clearance,
                expected_scene_sha256=nominal["initial_contract"]["scene_sha256"],
                source_sha256={str(path.relative_to(resets.ROOT)): resets.sha(path)
                               for path in (TRAINING, resets.TEMPLATE, resets.GEOMETRY, EVAL)})


def run_role(audit):
    role = "audit" if audit else "main"
    resets.DOC, resets.RUN = DOC, RUN / f"{role}_worker"
    resets.ROOTS = (ORIGIN, ADDED)
    resets.build = build
    locked = resets.read(DOC / "RESET_DRAFT.json")
    assert locked == build()
    resets.RUN.mkdir()
    contract = dict(tasks={name: dict(job=job) for name, job in locked["tasks"].items()})
    with (resets.RUN / "INPUT_CONTRACT.json").open("x") as stream:
        json.dump(contract, stream, indent=2, allow_nan=False)
        stream.write("\n")
    result = resets.measure(audit)
    assert result["identities"][ORIGIN] == locked["tasks"][ORIGIN]["initial_contract"]
    with (RUN / f"{role}_result.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    for flag in ("draft", "supervise", "audit"):
        group.add_argument(f"--{flag}", action="store_true")
    args = parser.parse_args()
    if args.draft:
        print(json.dumps(build(), indent=2, allow_nan=False))
    elif args.supervise:
        auth = resets.read(DOC / "AUTHORIZATION.json")
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = DOC, RUN, Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        run_role(args.audit)
