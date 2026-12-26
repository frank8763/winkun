"""Screen a fixed south-outer westbound Stage band."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_south_central_westbound_end_preparation as screening
from memory_weighted_parallel_stage_pause import pause_on_overlap


runner, core = screening.runner, screening.core
DOC = screening.DOC.with_name("south_outer_westbound_preparation")
RUN = screening.RUN.with_name(DOC.name)
ORIGIN = screening.np.array([-3.75, -8.50])
SIZE = (5, 5)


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
            result.update(state="STAGE_SOUTH_OUTER_WESTBOUND_PREPARATION_AUDITED",
                          added_endpoint_only_exclusion=auth["closed_id"],
                          fixed_heading_rad=screening.YAW, target_origin_m=ORIGIN.tolist(),
                          grid_shape=list(SIZE))
            core.write(RUN / f"{role}_result.json", result)
