"""Read the completed Stage southwest timeout and north success archives."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_north_band_terminal_approach as original

runner, core = original.runner, original.core
DOC = runner.DOC.with_name("southwest_box_terminal_readback")
RUN = runner.RUN.with_name(DOC.name)


def solve(auth, role):
    with patch.object(original, "RUN", RUN):
        result = original.solve(auth, role)
    rows = result["outcomes"]
    del result["terminal_heading_screen"]
    arrival, timeouts = rows[:2], rows[2:]
    timeouts_both_entered = all(row["bands"]["0.65"] is not None for row in timeouts)
    retreat = all(value >= .25 for value in result["timeout_departures_m"])
    goal_gap = round(timeouts[0]["nearest_m"] - timeouts[1]["nearest_m"], 8)
    comparisons = []
    for good, bad in zip(arrival, timeouts, strict=True):
        assert good["branch"] == bad["branch"]
        first, second = (row["bands"]["0.65"] for row in (good, bad))
        comparisons.append(dict(branch=good["branch"],
            nearest_distance_increase_m=round(bad["nearest_m"]-good["nearest_m"],8),
            absolute_heading_increase_deg=(round(abs(second["target_heading_deg"])-abs(first["target_heading_deg"]),8)
                                           if first is not None and second is not None else None)))
    result.update(state="STAGE_SOUTHWEST_BOX_TERMINAL_READBACK_AUDITED",
                  both_timeouts_enter_065m=timeouts_both_entered,
                  early_entry_screen=not timeouts_both_entered,
                  reapproach_space_screen=timeouts_both_entered and retreat,
                  t786_nearest_advantage_m=goal_gap,
                  t786_nearest_selection_screen=timeouts_both_entered and goal_gap>=.05,
                  matched_branch_descriptors=comparisons)
    return result


if __name__ == "__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role=="supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN/f"{role}_result.json",solve(auth,role))
