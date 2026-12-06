"""Supply T827's immutable reset jobs to the worker before initialization."""

import argparse
import json
from pathlib import Path

import supervise_model_validation as supervisor
import t827_prospective_resets as experiment


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    role = parser.add_mutually_exclusive_group()
    role.add_argument("--supervise", action="store_true")
    role.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    experiment.DOC /= "runtime_contract_recovery"
    experiment.RUN = experiment.RUN.with_name("t827_prospective_resets_runtime_recovery")
    if args.supervise:
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = experiment.DOC, experiment.RUN, Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = experiment.read(experiment.DOC / "AUTHORIZATION.json")["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        locked = experiment.read(experiment.DOC / "RESET_DRAFT.json")
        assert locked == experiment.build()
        contract = {"tasks": {name: {"job": job} for name, job in locked["tasks"].items()}}
        input_path = experiment.RUN / "INPUT_CONTRACT.json"
        if args.audit:
            assert experiment.read(input_path) == contract
        else:
            with input_path.open("x") as stream:
                json.dump(contract, stream, indent=2, allow_nan=False)
                stream.write("\n")
        result = experiment.measure(args.audit)
        name = "audit" if args.audit else "main"
        with (experiment.RUN / f"{name}_result.json").open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
