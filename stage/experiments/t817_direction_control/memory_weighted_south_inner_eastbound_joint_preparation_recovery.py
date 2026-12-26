"""Write the unchanged South Stage preparation result without JSON indentation."""

import json
from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_south_inner_eastbound_joint_preparation as original
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core = original.runner, original.core
DOC = original.DOC.with_name(original.DOC.name+"_recovery")
RUN = original.RUN.with_name(DOC.name)


if __name__=="__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()), patch.object(original,"RUN",RUN):
        if role=="supervise":
            with pause_on_overlap(runner,RUN):
                runner.supervise(auth)
        else:
            result = original.solve(auth,role)
            payload = json.dumps(result,separators=(",",":"),allow_nan=False)+"\n"
            assert len(payload.encode()) <= auth["max_file_bytes"]
            with (RUN/f"{role}_result.json").open("x") as stream:
                stream.write(payload)
