"""Run the registered T827 reset contract after fixing launch affinity."""

import argparse
import json
from pathlib import Path

import supervise_model_validation as supervisor
import t827_prospective_resets as experiment


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--supervise", action="store_true")
    group.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    experiment.DOC = experiment.DOC / "affinity_recovery"
    experiment.RUN = experiment.RUN.with_name("t827_prospective_resets_affinity_recovery")
    if args.supervise:
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = experiment.DOC, experiment.RUN, Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = min(
            experiment.read(experiment.DOC / "AUTHORIZATION.json")["stop_epoch"] - 165,
            experiment.read(experiment.DOC / "AUTHORIZATION.json")["scout_wait_stop_epoch"],
        )
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        result = experiment.measure(args.audit)
        role = "audit" if args.audit else "main"
        with (experiment.RUN / f"{role}_result.json").open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
