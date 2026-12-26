"""Cold-audit one fixed corridor after a goal accumulator entry error."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_north_inner_southbound as original


DOC = original.DOC.with_name("north_inner_southbound_audit_recovery")
RUN = original.RUN.with_name(DOC.name)
source_clearance = original.scalar_clearance


def scalar_minimum(point, obstacles):
    return min(source_clearance(point,{name:shape}) for name,shape in obstacles.items())


if __name__ == "__main__":
    core = original.core
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    saved = original.RUN/"main_result.json"
    with patch.multiple(original.execution,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            original.execution.supervise(auth)
        elif role == "main":
            assert core.sha(saved.read_bytes()) == auth["inputs_sha256"][str(saved.relative_to(core.ROOT))]
            core.write(RUN/"main_result.json",core.read(saved))
        else:
            assert role == "audit"
            with patch.multiple(original,DOC=DOC,RUN=RUN,scalar_clearance=scalar_minimum):
                core.write(RUN/"audit_result.json",original.solve(auth,role))
