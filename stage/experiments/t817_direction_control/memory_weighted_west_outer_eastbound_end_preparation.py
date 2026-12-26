"""Apply the audited eastbound spatial screen to the fixed western outer band."""

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_midband_eastbound_terminal_preparation as screening
from memory_weighted_parallel_stage_pause import pause_on_overlap


runner, core = screening.runner, screening.core
DOC = screening.DOC.with_name("west_outer_eastbound_end_preparation")
RUN = screening.RUN.with_name(DOC.name)
SOURCE_ROWS = screening.north.sources
ORIGIN = np.array([-4.75, 2.00])
SIZE = (4, 5)


def sources(auth, role, guard, audit):
    labels, groups, starts, goals, lo, hi = SOURCE_ROWS(auth, role, guard, audit)
    closed = core.read(core.ROOT / auth["endpoint_exclusion"])
    closure = core.read(core.ROOT / auth["endpoint_closure"])
    assert closed["split"] == "training_only" and closed["id"] == auth["closed_id"]
    assert closure["root_state"] == "CLOSED_STATIC_EARLY_BOX_REJECTED"
    assert not closure["static_qualified"] and closure["native_physics_steps"] == 0
    assert len(labels) == 64 and sum(len(group) for group in groups) == 14389
    starts = np.concatenate((starts, [[closed["start"], closed["start"]]]))
    goals = np.concatenate((goals, [[closed["goal"], closed["goal"]]]))
    return labels, groups, starts, goals, lo, hi


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            with patch.multiple(screening, RUN=RUN, ORIGIN=ORIGIN, SIZE=SIZE):
                with patch.object(screening.north, "sources", sources):
                    result = screening.solve(auth, role)
            result.update(state="STAGE_WEST_OUTER_EASTBOUND_END_PREPARATION_AUDITED",
                          added_endpoint_only_exclusion=auth["closed_id"],
                          fixed_heading_rad=0., target_origin_m=ORIGIN.tolist(), grid_shape=list(SIZE))
            core.write(RUN / f"{role}_result.json", result)
