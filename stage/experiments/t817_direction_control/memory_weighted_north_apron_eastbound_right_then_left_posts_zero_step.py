"""Verify the north-apron double-post reset without advancing simulation."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_east_outer_northbound_opposed_box_then_post_zero_step as prior
from memory_weighted_parallel_stage_pause import pause_on_overlap


runner, core, baseline = prior.runner, prior.core, prior.baseline
DOC = prior.DOC.with_name("north_apron_eastbound_right_then_left_posts_zero_step")
RUN = prior.RUN.with_name(DOC.name)
LOWER, UPPER = (-7., -7.), (9., 9.)
RIGHT, LEFT = "real_circle_obs_4", "real_circle_obs_5"


def inspect(session, worker, before, old, moved, root, static, atlas, height, auth, audit, folder, guard):
    assert list(root["obstacles"]) == [RIGHT, LEFT]
    assert root["physics_step_s"] == .002 and root["hold_physics_steps"] == 100 and root["cap"] == 34697
    initial = static["packets"][0]
    assert initial["progress_m"] == 0 and initial["origin_m"] == [4.705, 7.375, .36]
    distance, beam = initial["first"][RIGHT]
    assert initial["first"][LEFT] is None
    source = dict(static, echoes=[{RIGHT: [beam, distance]}])
    result = prior.BASE_INSPECT(session, worker, before, old, moved, root, source, atlas, height,
                                auth, audit, folder, guard)

    rays = result["rays"]
    gates = result["gates"]
    right_hit = result.pop("early_box_return")
    gates["early_right_post"] = gates.pop("early_box") and -80. <= right_hit["bearing_deg"] <= -15.
    gates["left_post_absent_at_start"] = gates.pop("post_outside_near_sector")
    gates["static_packet_agreement"] = all(
        ray["ray"] == index and ray["bearing_deg"] == bearing and ray["predicted_surface"] == surface
        and abs(ray["measured_m"] - metres) <= 2e-6
        for ray, (index, bearing, surface, metres) in zip(rays, initial["beams"], strict=True)
    )

    role = "audit" if audit else "main"
    envelope = core.read(core.ROOT / auth["envelope"][role])
    lo, hi = (envelope["bounds"]["all_geometries"][key] for key in ("lower_m", "upper_m"))
    body = result["body"]
    gates["inside_static_body_bounds"] = all(
        start + a <= x <= y <= start + b
        for start, a, x, y, b in zip(root["start"], lo, body["world_xy_lower_m"],
                                     body["world_xy_upper_m"], hi, strict=True)
    )
    guard()
    return dict(result, qualified=all(gates.values()), early_right_post_return=right_hit,
                sensor_origin_m=initial["origin_m"])


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    root = core.read(core.ROOT / auth["root_file"])
    assert root["field_xy_m"] == {"lower": list(LOWER), "upper": list(UPPER)}
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()), patch.multiple(
        baseline, RUN=RUN, LOWER=LOWER, UPPER=UPPER, inspect=inspect
    ), patch.object(baseline.original, "eval_registry", prior.evaluation_identities):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            result = baseline.solve(auth, role)
            result["state"] = "STAGE_NORTH_APRON_RIGHT_THEN_LEFT_ZERO_STEP_AUDITED"
            core.write(RUN / f"{role}_result.json", result)
