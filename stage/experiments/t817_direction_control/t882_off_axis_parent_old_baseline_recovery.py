"""Use the original T882 science once after a zero-role resource timeout."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from three_arm_backup import RECEIPT_STATE, sync
import t882_off_axis_parent_old_baseline as original


DOC = original.DOC.with_name("t882_off_axis_parent_old_baseline_recovery")
RUN = original.RUN.with_name(DOC.name)
supervisor = original.supervisor


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise",action="store_true")
    mode.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    auth = sync.read(DOC/"AUTHORIZATION.json")
    if args.supervise:
        supervisor.DOC,supervisor.RUN,supervisor.ENTRY = DOC,RUN,Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        first = sync.read(original.RUN/"PROGRESS.json")
        assert first["state"] == "INCOMPLETE" and not first["roles"]
        assert first["error"] == "No continuously isolated 30-second resource window"
        assert sync.read(original.DOC/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
        with patch.object(original,"RUN",RUN):
            result = original.solve(auth,args.audit)
        role = "audit" if args.audit else "main"
        with (RUN/f"{role}_result.json").open("x") as stream:
            json.dump(result,stream,indent=2,allow_nan=False)
            stream.write("\n")
