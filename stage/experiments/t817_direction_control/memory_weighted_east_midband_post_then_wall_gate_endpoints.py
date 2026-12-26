"""Run the two Stage endpoints on the fixed northbound post and opposed-wall reset."""

from functools import partial
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import memory_weighted_east_midband_post_then_wall_gate_zero_step as reset
import memory_weighted_south_extension_rect8_eastbound_endpoints as endpoints
import memory_weighted_southwest_apron_single_post_release_endpoints as metrics
from memory_weighted_parallel_stage_pause import pause_on_overlap


runner, core = endpoints.runner, endpoints.core
DOC = reset.DOC.with_name("east_midband_post_then_wall_gate_endpoints")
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
        session, before, old, moved = reset.open_training_session(
            session_type, worker, job, root, guard, charge, audit,
            evidence_folder=RUN / ("audit" if audit else "main")
        )
    try:
        assert before == expected["before"] and moved == expected["moved"]
        assert session.construction_evidence == expected["construction"]
        assert reset.baseline.matching_leaves(session.env, root["obstacles"]) == expected["collision_tree_leaves"]
        assert core.inspect_reset(session) == expected["reset"] and not session.env._collision()
        return session, before, old, moved, None
    except BaseException:
        session.close()
        raise


def terminal_progress(goal):
    reports = []
    for role in endpoints.ROLE_WEIGHT:
        rows = np.fromfile(RUN / role / "physics.f64", dtype="<f8").reshape(-1, endpoints.ROW_SIZE)
        dx, dy = (np.asarray(goal) - rows[:, 2:4]).T
        w, x, y, z = rows[:, 5:9].T
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        relative = np.arctan2(dy, dx) - yaw
        degrees = np.degrees(np.arctan2(np.sin(relative), np.cos(relative)))
        distance = np.hypot(dx, dy)

        def mark(i):
            return dict(step=int(rows[i, 0]), distance_m=round(float(distance[i]), 6),
                        heading_error_deg=round(float(degrees[i]), 6))

        events = {}
        for limit in (1.30, .65):
            inside = np.flatnonzero(distance <= limit)
            events[f"first_entry_{limit:g}m"] = mark(inside[0]) if len(inside) else None
        best = int(distance.argmin())
        events["closest"] = mark(best)
        if events["first_entry_0.65m"] is not None:
            start = events["first_entry_0.65m"]["step"] - 1
            rest = distance[start:]
            running_min = np.minimum.accumulate(rest)
            retreat = np.flatnonzero(rest - running_min >= .15)
            if len(retreat):
                j = int(retreat[0])
                events["retreat"] = mark(start + j)
                events["returned_to_prior_minimum"] = bool(np.any(rest[j + 1:] <= running_min[j]))
            else:
                events["retreat"] = None
                events["returned_to_prior_minimum"] = None
            gains = rest[:-500] - rest[500:]
            events["minimum_full_window_net_progress_m"] = round(float(gains.min()), 6) if len(gains) else None
            events["target_always_ahead_in_near_band"] = bool(np.all(np.abs(degrees[start:]) < math.degrees(math.pi / 2)))
        reports.append(events)
    return reports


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
                result["state"] = "STAGE_EAST_MIDBAND_POST_THEN_WALL_GATE_ENDPOINTS_AUDITED"
                result["progress_readback"] = metrics.describe_progress(auth)
                root = core.read(core.ROOT / auth["root_file"])
                result["terminal_readback"] = terminal_progress(root["goal"])
            core.write(RUN / f"{role}_result.json", result)
