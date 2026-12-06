"""Re-use the locked T840 fork with the canonical optional scene default."""

import argparse
import json
from pathlib import Path

import supervise_model_validation as supervisor
import t840_old_response_family as original
from three_arm_backup import RECEIPT_STATE, sync


DOC = original.DOC / "entry_recovery"
RUN = original.RUN.with_name("t840_old_response_entry_recovery")
collect = original.fork.collect


def inherited_job(job, worker):
    geometry = "circle_shift_x_m"
    return dict(job, **{geometry: job.get(geometry, worker["original"][geometry])})


def collect_with_default(logic, panel, actor, job, record, command, output, deadline):
    return collect(logic, panel, actor, inherited_job(job, logic.Native.worker), record, command, output, deadline)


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
        original.RUN = RUN
        original.fork.collect = collect_with_default
        result = original.solve(auth, args.audit)
        role = "audit" if args.audit else "main"
        with (RUN / f"{role}_result.json").open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
