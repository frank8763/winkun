"""Run one frozen Stage endpoint per admitted physical core."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from memory_weighted_parallel_stage_pause import pause_on_overlap
import memory_weighted_south_extension_rect8_eastbound_endpoints as endpoints
import memory_weighted_southwest_apron_single_post_release_zero_step_recovery as reset

runner, core = endpoints.runner, endpoints.core
DOC = runner.DOC.with_name("southwest_apron_single_post_release_endpoints")
RUN = runner.RUN.with_name(DOC.name)


def open_qualified_session(*args):
    session, before, old, moved = reset.open_training_session(*args)
    return session, before, old, moved, None



def describe_progress(auth):
    root = core.read(core.ROOT / auth["root_file"])
    goal = np.asarray(root["goal"])
    start = np.asarray(root["start"])
    paths = [np.fromfile(RUN / role / "physics.f64", dtype="<f8").reshape(-1, endpoints.ROW_SIZE)
             for role in endpoints.ROLE_WEIGHT]
    metrics = []
    for path in paths:
        positions = np.vstack((start, path[:, 2:4]))
        distances = np.linalg.norm(positions - goal, axis=1)
        best = int(np.argmin(distances))
        metrics.append(dict(closest_goal_m=round(float(distances[best]), 6), closest_step=best,
                            final_goal_m=round(float(distances[-1]), 6),
                            final_xy_m=[round(float(value), 6) for value in positions[-1]]))
    shared = min(map(len, paths))
    separation = np.linalg.norm(paths[0][:shared, 2:4] - paths[1][:shared, 2:4], axis=1)
    separated = np.flatnonzero(separation >= .05)
    return dict(arms=metrics, common_physics_steps=shared,
                max_common_time_xy_gap_m=round(float(separation.max()), 6),
                first_5cm_xy_gap_step=int(separated[0] + 1) if len(separated) else None)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()), patch.multiple(
        endpoints, DOC=DOC, RUN=RUN, zero=SimpleNamespace(open_training_session=open_qualified_session),
    ), patch.multiple(endpoints.pair, DOC=DOC, RUN=RUN):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                endpoints.pair.supervise(auth)
        else:
            assert role in endpoints.ROLE_WEIGHT
            result = endpoints.solve(auth, role)
            result["state"] = "STAGE_SOUTHWEST_APRON_SINGLE_POST_RELEASE_ENDPOINTS_AUDITED"
            result["progress_readback"] = describe_progress(auth)
            core.write(RUN / f"{role}_result.json", result)
