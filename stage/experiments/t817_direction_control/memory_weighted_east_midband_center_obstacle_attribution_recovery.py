"""Run the original fixed-center calculation after the pre-admission failure."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_east_midband_center_obstacle_attribution as original
from memory_weighted_parallel_stage_pause import pause_on_overlap


DOC = original.DOC.with_name(original.DOC.name + "_recovery")
RUN = original.RUN.with_name(DOC.name)


if __name__ == "__main__":
    runner, core = original.runner, original.core
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        with patch.object(original, "RUN", RUN):
            if role == "supervise":
                with pause_on_overlap(runner, RUN):
                    runner.supervise(auth)
            else:
                core.write(RUN / f"{role}_result.json", original.solve(auth, role))
