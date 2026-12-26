"""Recover the southwest zero-step adapter without repeating physics."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_southwest_apron_single_post_release_zero_step as first

baseline, runner, core = first.baseline, first.runner, first.core
DOC = first.DOC.with_name(first.DOC.name + "_recovery")
RUN = first.RUN.with_name(DOC.name)
open_native = baseline.open_training_session


def open_training_session(session_type, worker, job, root, guard, charge, audit):
    obstacle = root["obstacle"]
    assert obstacle == "real_circle_obs_6"
    native_root = dict(root, obstacles={obstacle: dict(xy=root["obstacle_xy"], kind="cylinder")})
    with patch.multiple(baseline, LOWER=first.LOWER, UPPER=first.UPPER):
        return open_native(session_type, worker, job, native_root, guard, charge, audit)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()), patch.multiple(
        baseline, RUN=RUN, open_training_session=open_training_session, inspect=first.inspect,
    ):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            result = baseline.solve(auth, role)
            result["state"] = "STAGE_SOUTHWEST_APRON_SINGLE_POST_RELEASE_ZERO_STEP_RECOVERY_AUDITED"
            core.write(RUN / f"{role}_result.json", result)
