"""Recover the fixed wall-slot screen with JSON-native gate scalars."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

import memory_weighted_east_south_staggered_wall_slot as original

DOC = original.DOC.with_name(original.DOC.name + "_recovery")
RUN = original.RUN.with_name(DOC.name)


if __name__ == "__main__":
    auth = original.core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    runner = original.runner
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()), patch.object(original, "RUN", RUN):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            result = original.solve(auth, role)
            result["gates"] = {key: bool(value) if isinstance(value, np.bool_) else value
                               for key, value in result["gates"].items()}
            original.core.write(RUN / f"{role}_result.json", result)
