"""Qualify the locked east-outer box and post reset without stepping Stage."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_southeast_same_side_box_post_eastbound_zero_step as baseline
from memory_weighted_parallel_stage_pause import pause_on_overlap


runner, core = baseline.runner, baseline.core
DOC = runner.DOC.with_name("east_outer_northbound_opposed_box_then_post_zero_step")
RUN = runner.RUN.with_name(DOC.name)
BOX = "real_rect_obs_4"
POST = "real_circle_obs_4"
BASE_INSPECT = baseline.inspect
BASE_OPEN = baseline.open_training_session


def open_training_session(session_type, worker, job, root, guard, charge, audit):
    import mujoco

    assert mujoco.get_mjcb_control() is None
    core.write(Path.cwd() / "RESET_INTENT.json",
               dict(root=root["id"], seed=root["seed"], cap=root["cap"], native_physics_max=0))
    return BASE_OPEN(session_type, worker, job, root, guard, charge, audit)


def evaluation_identities(auth):
    registry = core.read(core.ROOT / auth["evaluation_ids"])
    jobs = registry["jobs"]
    assert len(jobs) == len({job["id"] for job in jobs}) == 26
    return jobs


def inspect(session, worker, before, old, moved, root, static, atlas, height, auth, audit, folder, guard):
    assert list(root["obstacles"]) == [BOX, POST]
    assert root["obstacles"][BOX]["side"] == 1 and root["obstacles"][POST]["side"] == -1
    assert root["physics_step_s"] == .002 and root["hold_physics_steps"] == 100 and root["cap"] == 34697
    initial = static["packets"][0]
    assert initial["progress_m"] == 0 and initial["origin_m"] == [7.375, -7.295, .36]
    distance, beam = initial["first"][BOX]
    assert beam == 36 and initial["first"][POST] is None
    source = dict(static, echoes=[{BOX: [beam, distance]}])
    result = BASE_INSPECT(session, worker, before, old, moved, root, source, atlas, height, auth, audit, folder, guard)

    rays = result["rays"]
    gates = result["gates"]
    del gates["post_outside_near_sector"]
    gates["early_box"] &= 15. <= result["early_box_return"]["bearing_deg"] <= 80.
    gates["post_outside_right_near_sector"] = not any(
        ray["predicted_surface"] == POST and -80. <= ray["bearing_deg"] <= -15. and ray["measured_m"] <= 2.20
        for ray in rays
    )
    gates["static_packet_agreement"] = all(
        row["ray"] == index and row["bearing_deg"] == bearing and row["predicted_surface"] == surface
        and abs(row["measured_m"] - metres) <= 2e-6
        for row, (index, bearing, surface, metres) in zip(rays, initial["beams"], strict=True)
    )
    assert len(rays) == 48
    east_margin = root["field_xy_m"]["upper"][0] - moved[POST][0] - atlas["obstacles"][POST]["size"][0]
    gates["post_inside_east_boundary"] = east_margin >= static["shapes"][POST]["field_m"] > 0.
    guard()
    return dict(result, qualified=all(gates.values()), post_east_margin_m=round(east_margin, 8),
                sensor_origin_m=initial["origin_m"])


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    root = core.read(core.ROOT / auth["root_file"])
    bounds = root["field_xy_m"]
    assert bounds == {"lower": [-7., -10.], "upper": [9., 7.]}
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()), patch.multiple(
        baseline, RUN=RUN, LOWER=tuple(bounds["lower"]), UPPER=tuple(bounds["upper"]),
        inspect=inspect, open_training_session=open_training_session,
    ), patch.object(baseline.original, "eval_registry", evaluation_identities):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            result = baseline.solve(auth, role)
            result["state"] = "STAGE_EAST_OUTER_OPPOSED_BOX_POST_ZERO_STEP_AUDITED"
            core.write(RUN / f"{role}_result.json", result)
