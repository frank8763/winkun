"""Launch only a separately registered three-arm block."""

import argparse
import json
from pathlib import Path

import supervise_model_validation as supervisor
import three_arm_overnight as study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    args = parser.parse_args()
    supervisor.DOC, supervisor.RUN = study.paths(args.label)
    supervisor.ENTRY = Path(study.__file__).resolve()
    supervisor.ENTRY_ARGS = ("--label", args.label)
    auth = json.loads((supervisor.DOC/"AUTHORIZATION.json").read_text())
    supervisor.PAUSE_ON_OVERLAP = True
    supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
    supervisor.main()


if __name__ == "__main__":
    main()
