"""Prepare one fixed Stage area using the updated training route exclusions."""

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_northwest_apron_inner_box_release_recovery as coverage
import memory_weighted_northeast_inboard_northbound_end_transition_preparation as screen
import memory_weighted_west_outer_eastbound_end_preparation as prior
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core = screen.runner, screen.core
DOC = screen.DOC.with_name("east_outer_northbound_space_preparation")
RUN = screen.RUN.with_name(DOC.name)


def sources(auth, role, guard, audit):
    labels, groups, starts, goals, lo, hi = prior.sources(auth, role, guard, audit)
    extension = core.read(core.ROOT / auth["northwest_route_addition"])
    root_path = extension["closed_root_file"]
    root = core.read(core.ROOT / root_path)
    assert root["split"] == "training_only" and extension["previous_routes"] == len(labels) == 64
    for row in extension["added_routes"]:
        assert row["root_file"] == root_path and row["outcome"] == "arrival" and not row["exclusion_only"]
        assert auth["inputs_sha256"][row["path"]] == row["sha256"]
        entry = dict(row, root=root_path, physics=row["historical_physics_steps"], flags=[0, 1, 0, 0])
        group = np.asarray(coverage.telemetry_boxes(entry, guard, audit))
        labels.append(dict(row, coverage_boxes=len(group)))
        groups.append(group)
    assert len(labels) == len({row["path"] for row in labels}) == extension["routes_after"] == 66
    assert sum(len(group) for group in groups) == 14674
    assert sum(row["exclusion_only"] for row in labels) == 7
    west = core.read(core.ROOT / auth["west_closed_root"])
    assert west["split"] == "training_only"
    for item in (root, west):
        starts = np.concatenate((starts, [[item["start"], item["start"]]]))
        goals = np.concatenate((goals, [[item["goal"], item["goal"]]]))
    return labels, groups, starts, goals, lo, hi


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    assert auth["field_box"] == [[-7., -10.], [9., 7.]]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            with patch.multiple(screen, RUN=RUN, ORIGIN=np.array([7.25, -5.25]),
                                SIZE=(2, 4), sources=sources):
                result = screen.solve(auth, role)
            result["state"] = "STAGE_EAST_OUTER_NORTHBOUND_SPACE_AUDITED"
            core.write(RUN / f"{role}_result.json", result)
