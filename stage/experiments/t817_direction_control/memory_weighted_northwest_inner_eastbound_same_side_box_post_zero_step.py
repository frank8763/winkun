"""Use the audited same-side Stage reset with the locked northwest field."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_southeast_same_side_box_post_eastbound_zero_step as baseline
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core = baseline.runner, baseline.core
DOC = runner.DOC.with_name("northwest_inner_eastbound_same_side_box_post_zero_step")
RUN = runner.RUN.with_name(DOC.name)
INSPECT = baseline.inspect


def inspect(session, worker, before, old, moved, root, static, atlas, height, auth, audit, folder, guard):
    source = dict(static, echoes=static["observations"]["early"])
    return INSPECT(session, worker, before, old, moved, root, source, atlas, height, auth, audit, folder, guard)


if __name__ == "__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    root = core.read(core.ROOT/auth["root_file"])
    bounds = root["field_xy_m"]
    assert bounds == {"lower": [-9., -7.], "upper": [7., 9.]}
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()), patch.multiple(
        baseline, RUN=RUN, LOWER=tuple(bounds["lower"]), UPPER=tuple(bounds["upper"]), inspect=inspect,
    ):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            result = baseline.solve(auth, role)
            result["state"] = "STAGE_NORTHWEST_INNER_EASTBOUND_SAME_SIDE_ZERO_STEP_AUDITED"
            core.write(RUN/f"{role}_result.json", result)
