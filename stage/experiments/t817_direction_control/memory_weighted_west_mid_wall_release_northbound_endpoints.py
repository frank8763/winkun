"""Run two frozen endpoints on the audited west-mid side-wall layout."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_south_extension_rect8_eastbound_endpoints as endpoints
import memory_weighted_west_mid_wall_release_northbound_zero_step as reset

runner, core = endpoints.runner, endpoints.core
DOC = runner.DOC.with_name("west_mid_wall_release_northbound_endpoints")
RUN = runner.RUN.with_name(DOC.name)


if __name__ == "__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()), patch.multiple(
        endpoints,DOC=DOC,RUN=RUN,zero=reset,
    ), patch.multiple(endpoints.pair,DOC=DOC,RUN=RUN):
        if role == "supervise":
            endpoints.pair.supervise(auth)
        else:
            assert role in endpoints.ROLE_WEIGHT
            result = endpoints.solve(auth,role)
            result["state"] = "STAGE_WEST_MID_WALL_RELEASE_NORTHBOUND_ENDPOINTS_AUDITED"
            core.write(RUN/f"{role}_result.json",result)
