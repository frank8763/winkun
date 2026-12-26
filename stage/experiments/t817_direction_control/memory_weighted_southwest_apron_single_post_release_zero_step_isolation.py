"""Run the unchanged zero-step recovery under bounded Stage-only pauses."""

from pathlib import Path
import sys
from unittest.mock import patch

from memory_weighted_parallel_stage_pause import pause_on_overlap
import memory_weighted_southwest_apron_single_post_release_zero_step_recovery as recovery

baseline, runner, core = recovery.baseline, recovery.runner, recovery.core
DOC = recovery.DOC.with_name(recovery.DOC.name.replace("_recovery", "_isolation"))
RUN = recovery.RUN.with_name(DOC.name)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()), patch.multiple(
        baseline, RUN=RUN, open_training_session=recovery.open_training_session, inspect=recovery.first.inspect,
    ):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            result = baseline.solve(auth, role)
            result["state"] = "STAGE_SOUTHWEST_APRON_SINGLE_POST_RELEASE_ZERO_STEP_ISOLATION_AUDITED"
            core.write(RUN / f"{role}_result.json", result)
