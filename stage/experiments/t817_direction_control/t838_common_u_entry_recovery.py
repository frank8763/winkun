"""Stage the verified input contract before the locked T838 entry starts."""

import argparse
import json
from pathlib import Path

import supervise_model_validation as supervisor
import t838_common_u_short_goal as original
from three_arm_backup import RECEIPT_STATE, sync


DOC = original.DOC / "entry_recovery"
RUN = original.RUN.with_name("t838_common_u_entry_recovery")
CONTRACTS = ("INPUT_CONTRACT.json", "RUNTIME_CONTRACT.json")


def stage_contracts(audit):
    for name in CONTRACTS:
        data = (original.prior.RUN / name).read_bytes()
        target = RUN / name
        if audit:
            assert target.read_bytes() == data
        else:
            with target.open("xb") as stream:
                stream.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = sync.read(DOC / "AUTHORIZATION.json")
    assert not sync.read(original.DOC / "EXECUTION.json")["audit_pass"]
    assert sync.read(original.DOC / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    if args.supervise:
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = DOC, RUN, Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        stage_contracts(args.audit)
        original.RUN = RUN
        result = original.solve(auth, args.audit)
        role = "audit" if args.audit else "main"
        with (RUN / f"{role}_result.json").open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
