"""Verify the South opposed box and post at a native zero-step reset."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_southeast_same_side_box_post_eastbound_zero_step as baseline
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core = baseline.runner, baseline.core
DOC = runner.DOC.with_name("south_inner_eastbound_opposed_long_box_post_zero_step")
RUN = runner.RUN.with_name(DOC.name)
BASE_INSPECT = baseline.inspect


def inspect(session, worker, before, old, moved, root, static, atlas, height, auth, audit, folder, guard):
    result = BASE_INSPECT(session,worker,before,old,moved,root,static,atlas,height,auth,audit,folder,guard)
    post = "real_circle_obs_8"
    beam, distance = static["echoes"][0][post]
    assert beam==12 and static["echoes"][0]["real_rect_obs_8"][0]==37
    echo = result["rays"][beam]
    gate = (echo["verified"] and echo["predicted_surface"]==post and
            -80. <= echo["bearing_deg"] <= -15. and abs(echo["measured_m"]-distance)<=2e-6)
    result["gates"].pop("post_outside_near_sector")
    result["gates"]["early_right_post"] = gate
    result["early_post_return"] = echo
    result["qualified"] = all(result["gates"].values())
    return result


if __name__=="__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()),patch.multiple(
        baseline,RUN=RUN,inspect=inspect,
    ):
        if role=="supervise":
            with pause_on_overlap(runner,RUN):
                runner.supervise(auth)
        else:
            row=baseline.solve(auth,role)
            row["state"]="STAGE_SOUTH_INNER_EASTBOUND_OPPOSED_LONG_BOX_POST_ZERO_STEP_AUDITED"
            core.write(RUN/f"{role}_result.json",row)
