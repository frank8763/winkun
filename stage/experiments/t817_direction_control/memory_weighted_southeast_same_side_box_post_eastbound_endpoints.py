"""Run the two frozen Stage endpoints on the qualified same-side root."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import memory_weighted_southeast_same_side_box_post_eastbound_zero_step as reset
import memory_weighted_south_extension_rect8_eastbound_endpoints as endpoints

runner, core = endpoints.runner, endpoints.core
DOC = runner.DOC.with_name("southeast_same_side_box_post_eastbound_endpoints")
RUN = runner.RUN.with_name(DOC.name)


def open_qualified_session(*args):
    session, before, old, moved = reset.open_training_session(*args)
    return session, before, old, moved, None


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()), patch.multiple(
        endpoints, DOC=DOC, RUN=RUN, zero=reset,
    ), patch.multiple(endpoints.pair, DOC=DOC, RUN=RUN), patch.object(
        endpoints, "zero", SimpleNamespace(open_training_session=open_qualified_session),
    ):
        if role == "supervise":
            endpoints.pair.supervise(auth)
        else:
            assert role in endpoints.ROLE_WEIGHT
            result = endpoints.solve(auth, role)
            result["state"] = "STAGE_SOUTHEAST_SAME_SIDE_BOX_POST_EASTBOUND_ENDPOINTS_AUDITED"
            core.write(RUN / f"{role}_result.json", result)
