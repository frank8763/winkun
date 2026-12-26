"""Run and audit the two fixed east-outer Stage endpoints once."""

from functools import partial
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import memory_weighted_south_extension_rect8_eastbound_endpoints as endpoints
import memory_weighted_southeast_same_side_box_post_eastbound_zero_step as reset
import memory_weighted_southwest_apron_single_post_release_endpoints as metrics
from memory_weighted_parallel_stage_pause import pause_on_overlap


runner, core = endpoints.runner, endpoints.core
DOC = runner.DOC.with_name("east_outer_northbound_opposed_box_then_post_endpoints")
RUN = runner.RUN.with_name(DOC.name)
ENTRY = Path(__file__).resolve()


def open_qualified_session(expected, session_type, worker, job, root, guard, charge, audit):
    import mujoco

    bounds = root["field_xy_m"]
    assert bounds == {"lower": [-7., -10.], "upper": [9., 7.]}
    assert root["physics_step_s"] == .002 and root["hold_physics_steps"] == 100 and root["cap"] == 34697
    assert mujoco.get_mjcb_control() is None
    with patch.multiple(reset, LOWER=tuple(bounds["lower"]), UPPER=tuple(bounds["upper"])):
        session, before, old, moved = reset.open_training_session(
            session_type, worker, job, root, guard, charge, audit
        )
    try:
        assert before == expected["before"] and moved == expected["moved"]
        assert reset.matching_leaves(session.env, root["obstacles"]) == expected["collision_tree_leaves"]
        assert core.inspect_reset(session) == expected["reset"] and not session.env._collision()
        return session, before, old, moved, None
    except BaseException:
        session.close()
        raise


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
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
                result["state"] = "STAGE_EAST_OUTER_OPPOSED_BOX_POST_ENDPOINTS_AUDITED"
                result["progress_readback"] = metrics.describe_progress(auth)
            core.write(RUN / f"{role}_result.json", result)
