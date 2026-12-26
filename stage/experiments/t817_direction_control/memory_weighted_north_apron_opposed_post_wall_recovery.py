"""Preserve the Stage static calculation and normalize its gate flags for JSON."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_north_apron_opposed_post_wall as original


core, runner = original.core, original.runner
DOC = original.DOC.with_name("north_apron_opposed_post_wall_recovery")
RUN = original.RUN.with_name(DOC.name)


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
            result["gates"] = {name: bool(passed) for name, passed in result["gates"].items()}
            core.write(RUN / f"{role}_result.json", result)
