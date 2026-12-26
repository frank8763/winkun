"""Run the two frozen endpoints once from the qualified southwest arc reset."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_north_inner_southbound_endpoints as endpoints

runner = endpoints.runner
core = endpoints.core
DOC = runner.DOC.with_name("southwest_rect8_north_arc_endpoints")
RUN = runner.RUN.with_name(DOC.name)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(endpoints, DOC=DOC, RUN=RUN), patch.multiple(
            runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            endpoints.supervise(auth)
        else:
            assert role in endpoints.ROLE_WEIGHT
            result = endpoints.solve(auth, role)
            result["state"] = "STAGE_SOUTHWEST_RECT8_NORTH_ARC_ENDPOINTS_AUDITED"
            core.write(RUN / f"{role}_result.json", result)
