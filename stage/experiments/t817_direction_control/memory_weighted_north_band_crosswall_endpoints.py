"""Compare the two frozen Stage branches on the qualified north-band root."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_north_band_crosswall_zero_step as reset
import memory_weighted_south_extension_rect8_eastbound_endpoints as endpoints

runner, core = endpoints.runner, endpoints.core
DOC = runner.DOC.with_name("north_band_crosswall_endpoints")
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
            result["state"] = "STAGE_NORTH_BAND_CROSSWALL_ENDPOINTS_AUDITED"
            core.write(RUN / f"{role}_result.json", result)
