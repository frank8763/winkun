"""Run the two Stage endpoints on the fixed north-apron double-post reset."""

from functools import partial
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import memory_weighted_north_apron_eastbound_right_then_left_posts_zero_step as reset
import memory_weighted_south_extension_rect8_eastbound_endpoints as endpoints
import memory_weighted_southwest_apron_single_post_release_endpoints as metrics
from memory_weighted_parallel_stage_pause import pause_on_overlap


runner, core = endpoints.runner, endpoints.core
DOC = reset.DOC.with_name("north_apron_eastbound_right_then_left_posts_endpoints")
RUN = reset.RUN.with_name(DOC.name)
ENTRY = Path(__file__).resolve()
ANCHOR_SOURCE = "stage/runs/t501_joint_command_repair/joint/proposal.pt.gz"
ANCHOR_SHA256 = "6c8cf7128cd096801aed3a20c672791bcfa64ca0c50cc7bf1c4e3e77bea18187"


def open_qualified_session(expected, session_type, worker, job, root, guard, charge, audit):
    import mujoco

    assert root["field_xy_m"] == {"lower": list(reset.LOWER), "upper": list(reset.UPPER)}
    assert root["physics_step_s"] == .002 and root["hold_physics_steps"] == 100 and root["cap"] == 34697
    assert mujoco.get_mjcb_control() is None
    with patch.multiple(reset.baseline, LOWER=reset.LOWER, UPPER=reset.UPPER):
        session, before, old, moved = reset.baseline.open_training_session(
            session_type, worker, job, root, guard, charge, audit
        )
    try:
        assert before == expected["before"] and moved == expected["moved"]
        assert reset.baseline.matching_leaves(session.env, root["obstacles"]) == expected["collision_tree_leaves"]
        assert core.inspect_reset(session) == expected["reset"] and not session.env._collision()
        return session, before, old, moved, None
    except BaseException:
        session.close()
        raise


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    assert runner.front.sync.file_sha(core.ROOT / ANCHOR_SOURCE) == ANCHOR_SHA256
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=ENTRY), patch.multiple(endpoints.pair, DOC=DOC, RUN=RUN):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                endpoints.pair.supervise(auth)
        else:
            assert role in endpoints.ROLE_WEIGHT
            expected = core.read(core.ROOT / auth["zero_step"][role])
            adapter = SimpleNamespace(open_training_session=partial(open_qualified_session, expected))
            with patch.multiple(endpoints, DOC=DOC, RUN=RUN, zero=adapter), patch.object(metrics, "RUN", RUN):
                result = endpoints.solve(auth, role)
                result["state"] = "STAGE_NORTH_APRON_RIGHT_THEN_LEFT_ENDPOINTS_AUDITED"
                result["progress_readback"] = metrics.describe_progress(auth)
            core.write(RUN / f"{role}_result.json", result)
