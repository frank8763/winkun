"""Verify the southwest open-terminal reset without advancing simulation."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_north_apron_eastbound_right_then_left_posts_zero_step as prior
from memory_weighted_parallel_stage_pause import pause_on_overlap


runner, core, baseline = prior.runner, prior.core, prior.baseline
DOC = prior.DOC.with_name("southwest_apron_open_terminal_box_post_zero_step")
RUN = prior.RUN.with_name(DOC.name)
LOWER, UPPER = (-9., -10.), (7., 7.)
BOX, POST = "real_rect_obs_4", "real_circle_obs_5"


def inspect(session, worker, before, old, moved, root, static, atlas, height, auth, audit, folder, guard):
    assert list(root["obstacles"]) == [BOX, POST]
    assert root["physics_step_s"] == .002 and root["hold_physics_steps"] == 100 and root["cap"] == 34697
    initial = static["packets"][0]
    assert initial["progress_m"] == 0 and initial["origin_m"] == [-6.625, -2.405, .36]
    distance, beam = initial["first"][BOX]
    source = dict(static, echoes=[{BOX: [beam, distance]}])
    result = prior.prior.BASE_INSPECT(session, worker, before, old, moved, root, source, atlas, height,
                                      auth, audit, folder, guard)
    rays = result["rays"]
    gates = result["gates"]
    box_hit = result["early_box_return"]
    post_distance, post_beam = initial["first"][POST]
    post_hit = rays[post_beam]
    del gates["post_outside_near_sector"]
    gates["early_box"] = gates["early_box"] and -80. <= box_hit["bearing_deg"] <= -15.
    gates["early_post"] = (post_hit["predicted_surface"] == POST and
                           15. <= post_hit["bearing_deg"] <= 80. and
                           abs(post_hit["measured_m"] - post_distance) <= 2e-6)
    gates["static_packet_agreement"] = all(
        ray["ray"] == index and ray["bearing_deg"] == bearing and ray["predicted_surface"] == surface
        and abs(ray["measured_m"] - metres) <= 2e-6
        for ray, (index, bearing, surface, metres) in zip(rays, initial["beams"], strict=True)
    )
    role = "audit" if audit else "main"
    envelope = core.read(core.ROOT / auth["envelope"][role])
    lo, hi = (envelope["bounds"]["all_geometries"][k] for k in ("lower_m", "upper_m"))
    lo_xy, hi_xy = (lo[1], -hi[0]), (hi[1], -lo[0])
    body = result["body"]
    gates["inside_static_body_bounds"] = all(
        s + a <= x <= y <= s + b
        for s, a, x, y, b in zip(root["start"], lo_xy, body["world_xy_lower_m"],
                                 body["world_xy_upper_m"], hi_xy, strict=True)
    )
    guard()
    return dict(result, qualified=all(gates.values()), early_post_return=post_hit,
                sensor_origin_m=initial["origin_m"])


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    root = core.read(core.ROOT / auth["root_file"])
    assert root["field_xy_m"] == {"lower": list(LOWER), "upper": list(UPPER)}
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()), patch.multiple(
        baseline, RUN=RUN, LOWER=LOWER, UPPER=UPPER, inspect=inspect
    ), patch.object(baseline.original, "eval_registry", prior.prior.evaluation_identities):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            result = baseline.solve(auth, role)
            result["state"] = "STAGE_SOUTHWEST_APRON_OPEN_TERMINAL_ZERO_STEP_AUDITED"
            core.write(RUN / f"{role}_result.json", result)
