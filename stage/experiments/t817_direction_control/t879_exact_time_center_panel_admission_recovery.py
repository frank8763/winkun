"""Run the unconsumed T879 panel once after its admission failed on a report hash."""

import argparse
from pathlib import Path
from unittest.mock import patch

import t879_exact_time_center_frozen_panel as original
from three_arm_backup import sync


DOC = original.DOC.with_name("t879_exact_time_center_panel_admission_recovery")
RUN = original.RUN.with_name(DOC.name)
supervisor = original.supervisor


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = sync.read(DOC / "AUTHORIZATION.json")
    if args.supervise:
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = DOC, RUN, Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        failed = sync.read(original.RUN / "PROGRESS.json")
        assert not failed["roles"] and failed["error"] == auth["first_admission_error"]
        assert sync.read(original.DOC/"BACKUP_READBACK_RECEIPT.json")["state"] == original.RECEIPT_STATE
        with patch.multiple(original, DOC=DOC, RUN=RUN):
            result = original.solve(auth, args.audit)
        role = "audit" if args.audit else "main"
        sync.save(RUN / f"{role}_result.json", result)
