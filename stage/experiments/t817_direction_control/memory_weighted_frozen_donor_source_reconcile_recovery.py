"""Recover the archived T884 nominal mode from its pinned collector contract."""

import argparse
from pathlib import Path
from unittest.mock import patch

import memory_weighted_frozen_donor_source_reconcile as original


core = original.core
DOC = original.DOC.with_name(original.DOC.name + "_recovery")
RUN = original.RUN.with_name(DOC.name)
supervisor = original.SUPERVISOR
read_source = original.read_source


def normalized_source(item, role):
    jobs, rows, report, members, run = read_source(item, role)
    if item["block"] == "t884_off_axis_t786_training_nominal":
        job = jobs["dev_task6_20"]
        assert "mode" not in job and item["mode"] == "deterministic"
        assert "seed" not in report and report["state"] == "OFF_AXIS_NOMINAL_TRAINING_ROOTS_MEASURED"
        assert all("seed" not in row for row in rows)
        jobs["dev_task6_20"] = dict(job, mode="deterministic")
    return jobs, rows, report, members, run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC / "AUTHORIZATION.json")
    supervisor.DOC, supervisor.RUN, supervisor.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        role = "audit" if args.audit else "main"
        with patch.object(original, "read_source", normalized_source):
            core.write(RUN / f"{role}_result.json", original.verify(auth, args.audit))
