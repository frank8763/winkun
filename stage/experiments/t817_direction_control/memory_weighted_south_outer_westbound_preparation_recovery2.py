"""Screen the predeclared south-outer band using the audited westbound entry."""

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_west_crosswall_outer_end_westbound_preparation as screening
from memory_weighted_parallel_stage_pause import pause_on_overlap
from memory_weighted_west_outer_eastbound_end_preparation import sources


runner, core = screening.runner, screening.core
DOC = screening.DOC.with_name("south_outer_westbound_preparation_recovery2")
RUN = screening.RUN.with_name(DOC.name)
ORIGIN = np.array([-3.75, -8.50])
SIZE = (5, 5)
FIELD = [[-9., -10.], [7., 7.]]


def solve(auth, role):
    with patch.multiple(screening, RUN=RUN, ORIGIN=ORIGIN, SIZE=SIZE):
        with patch.object(screening.north, "sources", sources):
            result = screening.solve(auth, role)
    assert result["source_routes"] == 64 and result["route_boxes"] == 14389
    assert result["exclusion_only"] == 7 and len(result["cells"]) == 25
    result.update(
        state="STAGE_SOUTH_OUTER_WESTBOUND_PREPARATION_AUDITED",
        added_endpoint_only_exclusion=auth["closed_id"],
        fixed_heading_rad=screening.YAW,
        target_origin_m=ORIGIN.tolist(),
        grid_shape=list(SIZE),
    )
    return result


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    assert auth["field_box"] == FIELD
    assert auth["goal_origin"] == ORIGIN.tolist() and auth["grid_shape"] == list(SIZE)
    assert auth["heading_rad"] == screening.YAW and auth["span_m"] == screening.SPAN
    assert auth["cell_m"] == screening.CELL
    assert all(key in auth for key in (
        "inputs_sha256", "geometry", "telemetry", "new_telemetry", "newest_telemetry",
        "west_exclusions", "southwest_addition", "extended_records", "route_addition",
        "route_registry", "updated_registry", "endpoint_closure", "endpoint_exclusion",
    ))
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
