"""Screen a single fixed north-central entry against the Stage source archive."""

import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_southwest_inner_southbound_end_transition_preparation as screening
from memory_weighted_parallel_stage_pause import pause_on_overlap
from memory_weighted_west_outer_eastbound_end_preparation import sources


runner, core = screening.runner, screening.core
DOC = screening.DOC.with_name("north_central_southbound_preparation")
RUN = screening.RUN.with_name(DOC.name)
ORIGIN = np.array([-2.25, 3.50])
SIZE = (5, 5)


def solve(auth, role):
    assert auth["field_box"] == [[-7., -7.], [9., 9.]]
    with patch.multiple(screening, RUN=RUN, ORIGIN=ORIGIN, SIZE=SIZE):
        with patch.object(screening.north, "sources", sources):
            result = screening.solve(auth, role)
    assert result["route_boxes"] == 14389
    assert len(result["cells"]) == 25
    for row in result["cells"]:
        # The distance to a fixed archive is 1-Lipschitz under translation.
        diameter = math.dist(row["lower"], row["upper"])
        distances = row["margins_m"]
        bounds = {
            "early": row["witnesses"]["early"][0],
            "late": row["witnesses"]["late"][0],
            "start": distances["start"],
            "goal": distances["goal"],
        }
        row["upper_bounds_m"] = {
            name: round(value + diameter + .000002, 10) for name, value in bounds.items()
        }
        row["exclusion_witnesses"] = [
            name for name, upper in row["upper_bounds_m"].items() if upper < .65
        ]
    result.update(
        state="STAGE_NORTH_CENTRAL_SOUTHBOUND_PREPARATION_AUDITED",
        added_endpoint_only_exclusion=auth["closed_id"],
        fixed_heading_rad=screening.YAW,
        target_origin_m=ORIGIN.tolist(),
        grid_shape=list(SIZE),
    )
    return result


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
