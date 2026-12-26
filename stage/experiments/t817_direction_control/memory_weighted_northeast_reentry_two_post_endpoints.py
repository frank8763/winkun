"""Run one audited pair of frozen Stage endpoints on the locked two-post layout."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_northeast_reentry_two_post_zero_step as reset
import memory_weighted_south_extension_rect8_eastbound_endpoints as endpoints

runner, core = endpoints.runner, endpoints.core
DOC = runner.DOC.with_name("northeast_reentry_two_post_endpoints")
RUN = runner.RUN.with_name(DOC.name)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()), patch.multiple(
        endpoints, DOC=DOC, RUN=RUN, zero=reset,
    ), patch.multiple(endpoints.pair, DOC=DOC, RUN=RUN):
        if role == "supervise":
            endpoints.pair.supervise(auth)
        else:
            assert role in endpoints.ROLE_WEIGHT
            result = endpoints.solve(auth, role)
            result["state"] = "STAGE_NORTHEAST_REENTRY_TWO_POST_ENDPOINTS_AUDITED"
            core.write(RUN / f"{role}_result.json", result)
