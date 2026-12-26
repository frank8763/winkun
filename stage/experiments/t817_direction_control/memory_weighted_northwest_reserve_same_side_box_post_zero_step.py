"""Audit the fixed western box and post reset at zero physical steps."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_southeast_same_side_box_post_eastbound_zero_step as baseline
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core = baseline.runner, baseline.core
DOC = runner.DOC.with_name("northwest_reserve_same_side_box_post_zero_step")
RUN = runner.RUN.with_name(DOC.name)
LOWER, UPPER = (-9., -7.), (7., 9.)
ORIGINAL_OPEN = baseline.open_training_session
ORIGINAL_INSPECT = baseline.inspect


def obstacles_for_native(root):
    box, post = root["box"], root["post"]
    return dict(root, obstacles={
        box["name"]: dict(xy=box["xy"], kind="box"),
        post["name"]: dict(xy=post["xy"], kind="cylinder"),
    })


def open_training_session(session_type, worker, job, root, guard, charge, audit):
    with patch.multiple(baseline, LOWER=LOWER, UPPER=UPPER):
        return ORIGINAL_OPEN(session_type, worker, job, obstacles_for_native(root), guard, charge, audit)


def inspect(session, worker, before, old, moved, root, source, atlas, height, auth, audit, folder, guard):
    with patch.multiple(baseline, LOWER=LOWER, UPPER=UPPER):
        return ORIGINAL_INSPECT(session, worker, before, old, moved, obstacles_for_native(root),
                                source, atlas, height, auth, audit, folder, guard)


def register():
    import memory_weighted_southwest_apron_driver as driver

    initial_read = driver.read
    template = driver.DOC / "west_mid_wall_release_northbound_zero_step" / "AUTHORIZATION.json"
    southwest = driver.RUN / "southwest_apron_single_post_release_zero_step_isolation" / "main_result.json"
    receipt = driver.DOC / southwest.parent.name / "BACKUP_READBACK_RECEIPT.json"
    assert initial_read(receipt)["state"] == driver.VERIFIED
    reset = initial_read(southwest)["reset"]
    sibling_script = driver.CODE / "memory_weighted_parallel_stage_pause.py"

    def add_known_sw(path):
        value = initial_read(path)
        if path == template:
            value["known_scenes"] = sorted(set(value["known_scenes"]) | {reset["scene_sha256"]})
            value["known_integrals"] = sorted(set(value["known_integrals"]) | {reset["integration_sha256"]})
            for dependency in (southwest, receipt, sibling_script):
                value["inputs_sha256"][str(dependency)] = driver.file_sha(dependency)
        return value

    initial_doc = DOC.name.removesuffix("_zero_step")
    with patch.multiple(driver, SOURCE=initial_doc, read=add_known_sw):
        driver.register("zero_step")


if __name__ == "__main__":
    role, = sys.argv[1:]
    if role == "register":
        register()
    else:
        auth = core.read(DOC / "AUTHORIZATION.json")
        with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()), patch.multiple(
            baseline, RUN=RUN, open_training_session=open_training_session, inspect=inspect,
        ):
            if role == "supervise":
                with pause_on_overlap(runner, RUN):
                    runner.supervise(auth)
            else:
                assert role in auth["role_cpus"]
                result = baseline.solve(auth, role)
                result["state"] = "STAGE_NORTHWEST_RESERVE_SAME_SIDE_BOX_POST_ZERO_STEP_AUDITED"
                core.write(RUN / f"{role}_result.json", result)
