"""Read the locked southwest exclusion using its own field bounds."""

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_northwest_apron_inner_box_release as screen
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core = screen.runner, screen.core
DOC = screen.DOC.with_name(screen.DOC.name + "_recovery")
RUN = screen.RUN.with_name(DOC.name)
original_boxes = screen.apron.diagonal.grid.telemetry_boxes


def telemetry_boxes(item, guard, audit):
    root_path = item["root"]
    if item["outcome"] != "boundary" or not root_path.endswith("/southwest_apron_single_post_release/ROOT.json"):
        return original_boxes(item, guard, audit)
    root = core.read(core.ROOT / root_path)
    assert root["split"] == "training_only"
    lower, upper = (np.asarray(root["field_xy_m"][key]) for key in ("lower", "upper"))
    assert lower[1] == -10.
    rows = np.fromfile(core.ROOT / item["path"], dtype="<f8").reshape(-1, 20)
    assert len(rows) == item["physics"] and np.isfinite(rows).all()
    np.testing.assert_array_equal(rows[:, 0], np.arange(1, len(rows) + 1))
    assert not rows[:, 16:].any() and item["flags"] == [0, 0, 0, 0]
    points = np.vstack((root["start"], rows[:, 2:4]))
    assert np.all(points[:-1] >= lower) and np.all(points[:-1] <= upper)
    assert points[-1, 1] < lower[1] and lower[0] <= points[-1, 0] <= upper[0]
    boxes = []
    for first in range(0, len(rows), 100):
        guard()
        section = points[first:first + 101]
        if audit:
            x, y = section.T
            boxes.append(((min(x), min(y)), (max(x), max(y))))
        else:
            boxes.append((section.min(axis=0), section.max(axis=0)))
    return boxes


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            with patch.object(screen, "RUN", RUN), patch.object(screen.apron.diagonal.grid, "telemetry_boxes", telemetry_boxes):
                result = screen.solve(auth, role)
            result["state"] = "STAGE_NORTHWEST_APRON_INNER_BOX_RELEASE_STATIC_RECOVERY_AUDITED"
            core.write(RUN / f"{role}_result.json", result)
