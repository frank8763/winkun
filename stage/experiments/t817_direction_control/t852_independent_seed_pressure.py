"""Run the preregistered independent-seed PPO block in the historical scene."""

import argparse
import json
from pathlib import Path

import supervise_model_validation as supervisor
import t845_t786_baseline_provenance as baseline
import t846_t786_prospective_pressure as pressure
from three_arm_backup import RECEIPT_STATE, sync


DOC = pressure.DOC.with_name("t852_independent_seed_pressure")
RUN = pressure.RUN.with_name("t852_independent_seed_pressure")
T792 = baseline.ROOT / "stage/docs/day_20261201/t792/fixed_batch_gate/INPUT_CONTRACT.json"
TRAIN = baseline.TRAIN
EVALUATIONS = baseline.OLD + baseline.NEW
SEEDS = (202612068510, 202612068511, 202612068512, 202612068513)
REQUESTS = tuple(zip((TRAIN[0], TRAIN[0], TRAIN[1], TRAIN[1]), SEEDS, strict=True))


def inputs():
    for folder in (baseline.DOC, DOC.with_name("t850_t786_two_response_families")):
        assert sync.read(folder / "EXECUTION.json")["audit_pass"]
        assert sync.read(folder / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    historical = sync.read(baseline.RUN / "main_result.json")
    assert historical["independent_new_witnesses"] == 2
    assert tuple(pair["after"]["task"] for pair in historical["paired"]) == EVALUATIONS
    assert all(pair["after"]["safe"] for pair in historical["paired"])
    original = sync.read(baseline.T786 / "INPUT_CONTRACT.json")
    assert set(SEEDS).isdisjoint(seed for _, seed in original["ordered_requests"])
    original_pressure = sync.read(T792.with_name("AUTHORIZATION.json"))
    earlier_requests = original_pressure["train"]
    assert tuple(task for task, _ in earlier_requests) == tuple(task for task, _ in REQUESTS)
    assert set(SEEDS).isdisjoint(seed for _, seed in earlier_requests)
    cases = sync.read(T792)["tasks"]
    assert tuple(cases) == TRAIN + EVALUATIONS
    identities = []
    for task, case in cases.items():
        job = case["job"]
        assert job == original["tasks"][task]["job"]
        assert sync.file_sha(Path(job["exact_snapshot"])) == case["reset_snapshot_sha256"]
        reset = job["initial_contract"]
        identities.append((reset["integration_sha256"], tuple(reset["goal_xy"])))
    assert len(set(identities)) == len(cases)
    max_physics = sum(cases[task]["job"]["case"]["step_cap"] for task, _ in REQUESTS)
    max_physics += sum(cases[task]["job"]["case"]["step_cap"] for task in EVALUATIONS)
    assert max_physics == 313680
    return dict(tasks=cases, requests=[list(row) for row in REQUESTS],
                evaluation_order=list(EVALUATIONS)), historical


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--check-contract", action="store_true")
    args = parser.parse_args()
    if args.check_contract:
        contract, _ = inputs()
        print(json.dumps({key: contract[key] for key in ("requests", "evaluation_order")}))
    else:
        auth = sync.read(DOC / "AUTHORIZATION.json")
        if args.supervise:
            supervisor.DOC, supervisor.RUN = DOC, RUN
            supervisor.ENTRY = Path(__file__).resolve()
            supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
            supervisor.PAUSE_ON_OVERLAP = True
            supervisor.main()
        else:
            # Retain T846's frozen Value, behavior-density checks, and cold audit.
            # Only the locked contract and the output locations are replaced.
            pressure.RUN = RUN
            pressure.TRAINING, pressure.SEEDS, pressure.REQUESTS = TRAIN, SEEDS, REQUESTS
            pressure.inputs = inputs
            result = pressure.solve(auth, args.audit)
            role = "audit" if args.audit else "main"
            with (RUN / f"{role}_result.json").open("x") as stream:
                json.dump(result, stream, indent=2, allow_nan=False)
                stream.write("\n")
