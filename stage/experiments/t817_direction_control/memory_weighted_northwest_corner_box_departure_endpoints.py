"""Run one comparison of the two frozen Stage branches on the qualified root."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_south_extension_rect8_eastbound_endpoints as endpoints
import memory_weighted_northwest_corner_box_departure_zero_step as reset


runner, core = endpoints.runner, endpoints.core
DOC = runner.DOC.with_name("northwest_corner_box_departure_endpoints")
RUN = runner.RUN.with_name(DOC.name)


if __name__ == "__main__":
    authorization = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()), patch.multiple(
        endpoints, DOC=DOC, RUN=RUN, zero=reset,
    ), patch.multiple(endpoints.pair, DOC=DOC, RUN=RUN):
        if role == "supervise":
            endpoints.pair.supervise(authorization)
        else:
            assert role in endpoints.ROLE_WEIGHT
            result = endpoints.solve(authorization, role)
            result["state"] = "STAGE_NORTHWEST_CORNER_BOX_ENDPOINTS_AUDITED"
            core.write(RUN / f"{role}_result.json", result)
