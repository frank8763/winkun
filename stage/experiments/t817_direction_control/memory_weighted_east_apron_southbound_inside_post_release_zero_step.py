"""Audit the frozen east-apron single-cylinder reset at zero physical steps."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_southwest_apron_single_post_release_zero_step as prior
from memory_weighted_parallel_stage_pause import pause_on_overlap

baseline, runner, core = prior.baseline, prior.runner, prior.core
DOC = runner.DOC.with_name("east_apron_southbound_inside_post_release_zero_step")
RUN = runner.RUN.with_name(DOC.name)
LOWER, UPPER = baseline.LOWER, baseline.UPPER
OPEN = baseline.open_training_session


def open_training_session(session_type, worker, job, root, guard, charge, audit):
    post = root["obstacle"]
    assert post == "real_circle_obs_10"
    native_root = dict(root, obstacles={post: dict(xy=root["obstacle_xy"], kind="cylinder")})
    return OPEN(session_type, worker, job, native_root, guard, charge, audit)


def inspect(session, worker, before, old, moved, root, source, atlas, height, auth, audit, folder, guard):
    with patch.multiple(prior, LOWER=LOWER, UPPER=UPPER):
        result = prior.inspect(session, worker, before, old, moved, root, source, atlas,
                               height, auth, audit, folder, guard)
    assert result["early_post_return"]["ray"] == 12
    return result


def register():
    import memory_weighted_southwest_apron_driver as driver

    initial_read = driver.read
    template = driver.DOC / "west_mid_wall_release_northbound_zero_step" / "AUTHORIZATION.json"
    inputs = (
        driver.CODE / "memory_weighted_southwest_apron_single_post_release_zero_step.py",
        driver.CODE / "memory_weighted_parallel_stage_pause.py",
    )
    existing = []
    for name in ("southwest_apron_single_post_release_zero_step_isolation",
                 "northwest_reserve_same_side_box_post_zero_step"):
        root = driver.DOC / name
        result = driver.RUN / name / "main_result.json"
        receipt, index = (root / file for file in ("BACKUP_READBACK_RECEIPT.json", "RESTORE_INDEX.json"))
        proof = initial_read(receipt)
        assert proof["state"] == driver.VERIFIED and proof["restore_index"]["sha256"] == driver.file_sha(index)
        members = {row["path"]: row["sha256"] for row in initial_read(index)["members"]}
        assert members[str(result)] == driver.file_sha(result)
        report = initial_read(result)
        assert report["qualified"]
        existing.append((report["reset"], (result, receipt, index)))

    def pin_predecessors(path):
        value = initial_read(path)
        if path == template:
            for item in inputs:
                value["inputs_sha256"][str(item)] = driver.file_sha(item)
            for reset, paths in existing:
                value["known_scenes"].append(reset["scene_sha256"])
                value["known_integrals"].append(reset["integration_sha256"])
                value["inputs_sha256"].update({str(item): driver.file_sha(item) for item in paths})
        return value

    with patch.multiple(driver, SOURCE=DOC.name.removesuffix("_zero_step"), read=pin_predecessors):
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
                result["state"] = "STAGE_EAST_APRON_SOUTHBOUND_INSIDE_POST_RELEASE_ZERO_STEP_AUDITED"
                core.write(RUN / f"{role}_result.json", result)
