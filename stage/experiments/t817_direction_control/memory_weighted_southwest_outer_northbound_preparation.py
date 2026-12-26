"""Screen the fixed southwest outer northbound Stage band."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_northeast_inboard_northbound_end_transition_preparation as screening
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core = screening.runner, screening.core
DOC = runner.DOC.with_name("southwest_outer_northbound_preparation")
RUN = runner.RUN.with_name(DOC.name)
ORIGIN = screening.np.array([-7.25, -5.25])
SIZE = (6, 6)

if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            with patch.multiple(screening, RUN=RUN, ORIGIN=ORIGIN, SIZE=SIZE):
                result = screening.solve(auth, role)
            result.update(state="STAGE_SOUTHWEST_OUTER_NORTHBOUND_PREPARATION_AUDITED",
                          target_origin_m=ORIGIN.tolist(), grid_shape=list(SIZE),
                          fixed_heading_rad=screening.math.pi/2)
            core.write(RUN / f"{role}_result.json", result)
