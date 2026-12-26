"""Recover a Stage zero-time receipt after a NumPy boolean write error."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_northeast_reentry_two_post_zero_step as original

runner, core = original.runner, original.core
DOC = runner.DOC.with_name("northeast_reentry_two_post_zero_step_recovery")
RUN = runner.RUN.with_name(DOC.name)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            with patch.object(original, "RUN", RUN):
                result = original.solve(auth, role)
            current = RUN / f"{role}_factory/ZERO_STEP.json"
            previous = core.ROOT / auth["original_zero_steps"][role]
            assert current.read_bytes() == previous.read_bytes()
            result["gates"] = {key: bool(value) for key, value in result["gates"].items()}
            result["qualified"] = all(result["gates"].values())
            result["matched_original_reset_and_packet"] = True
            result["state"] = "STAGE_NORTHEAST_REENTRY_TWO_POST_ZERO_STEP_RECOVERED"
            core.write(RUN / f"{role}_result.json", result)
