"""Perform the original cold audit once with per-obstacle scalar distances."""

import os
from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_northwest_rect4_north_face_departure as original

core = original.core
execution = original.execution
DOC = original.DOC.with_name("northwest_rect4_north_face_departure_audit_recovery")
RUN = original.RUN.with_name(DOC.name)
scalar_obstacle_gap = original.scalar_clearance


def scalar_scene_gap(point, obstacles):
    return min(scalar_obstacle_gap(point, {name: shape}) for name, shape in obstacles.items())


def read_preserved_main(auth):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"]["main"]}
    guard = execution.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    guard()
    path = core.ROOT / auth["preserved_main"]
    data = path.read_bytes()
    assert core.sha(data) == auth["inputs_sha256"][auth["preserved_main"]]
    guard()
    return core.read(path)


if __name__ == "__main__":
    role, = sys.argv[1:]
    auth = core.read(DOC / "AUTHORIZATION.json")
    with patch.multiple(execution, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            execution.supervise(auth)
        elif role == "main":
            core.write(RUN / "main_result.json", read_preserved_main(auth))
        else:
            assert role == "audit"
            with patch.multiple(original, RUN=RUN, scalar_clearance=scalar_scene_gap):
                core.write(RUN / "audit_result.json", original.solve(auth, role))
