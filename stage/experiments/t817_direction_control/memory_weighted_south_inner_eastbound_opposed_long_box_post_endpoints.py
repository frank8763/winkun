"""Run and independently audit the two frozen South opposed box-post endpoints."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import memory_weighted_southeast_same_side_box_post_eastbound_zero_step as reset
import memory_weighted_south_extension_rect8_eastbound_endpoints as endpoints
import memory_weighted_southwest_apron_single_post_release_endpoints as metrics
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core = endpoints.runner, endpoints.core
DOC = runner.DOC.with_name("south_inner_eastbound_opposed_long_box_post_endpoints")
RUN = runner.RUN.with_name(DOC.name)


def open_qualified_session(*args):
    session, before, old, moved = reset.open_training_session(*args)
    return session, before, old, moved, None


if __name__ == "__main__":
    role, = sys.argv[1:]
    auth = core.read(DOC/"AUTHORIZATION.json")
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()), patch.multiple(
            endpoints,DOC=DOC,RUN=RUN,zero=SimpleNamespace(open_training_session=open_qualified_session),
    ), patch.multiple(endpoints.pair,DOC=DOC,RUN=RUN):
        if role=="supervise":
            with pause_on_overlap(runner,RUN):
                endpoints.pair.supervise(auth)
        else:
            assert role in endpoints.ROLE_WEIGHT
            result=endpoints.solve(auth,role)
            result["state"]="STAGE_SOUTH_INNER_EASTBOUND_OPPOSED_LONG_BOX_POST_ENDPOINTS_AUDITED"
            with patch.object(metrics,"RUN",RUN):
                result["progress_readback"]=metrics.describe_progress(auth)
            core.write(RUN/f"{role}_result.json",result)
