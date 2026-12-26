"""Check westbound Stage geometry south of the unmoved southeast box."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_northeast_eastbound_terminal_space_preparation as space
import memory_weighted_east_south_staggered_wall_slot as lidar
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core = space.runner, space.core
DOC = runner.DOC.with_name("southeast_inner_westbound_box_exit_preparation")
RUN = runner.RUN.with_name(DOC.name)
ORIGIN = np.array([1., -6.25])
SIZE = (9, 6)
CELL = .25
SPAN = 3.70
BOX = "real_rect_obs_7"
PROBES = (0., .15, .30, .45, SPAN - 1.30)


def sources(auth, role, guard, audit):
    boxes, starts, goals, east_lo, east_hi = space.geometry(auth, role, guard, audit)
    registry = core.read(core.ROOT / auth["updated_registry"][role])["archive_registry"]
    old = core.read(core.ROOT / auth["route_registry"][role])["archive_registry"]
    assert len(registry["routes"]) == 62 and registry["routes"][:60] == old["routes"]
    assert sum(row["exclusion_only"] for row in registry["routes"]) == 7
    root = core.read(core.ROOT / auth["south_closed_root"])
    assert root == registry["south_closed_root"] and root["split"] == "training_only"
    latest = []
    for item in registry["routes"][60:]:
        assert item["outcome"] == "timeout" and not item["exclusion_only"]
        assert item["method"] == "physics_box" and auth["inputs_sha256"][item["path"]] == item["sha256"]
        entry = dict(item, root=auth["south_closed_root"], physics=root["cap"], flags=[0, 0, 1, 0])
        latest.extend(space.prior.apron.diagonal.grid.telemetry_boxes(entry, guard, audit))

    extras = [core.read(core.ROOT / path) for path in auth["additional_closed_roots"]]
    assert all(item["split"] == "training_only" for item in extras)
    starts = np.concatenate((starts, [[item["start"]] * 2 for item in (root, *extras)]))
    goals = np.concatenate((goals, [[item["goal"]] * 2 for item in (root, *extras)]))
    return np.concatenate((boxes, latest)), starts, goals, -east_hi, -east_lo


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN / role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(status["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    assert auth["goal_origin"] == ORIGIN.tolist() and auth["grid_shape"] == list(SIZE)
    assert auth["cell_m"] == CELL and auth["span_m"] == SPAN and auth["heading_rad"] == math.pi
    assert auth["fixed_box"] == BOX and auth["probes_m"] == list(PROBES)
    boxes, starts, goals, body_lo, body_hi = sources(auth, role, guard, audit)
    assert len(body_lo) == len(body_hi) == 26 and len(boxes) <= 20000
    obstacles = core.read(core.ROOT / auth["geometry"][role])["obstacles"]
    shape = obstacles[BOX]
    assert len(obstacles) == 21 and shape["kind"] == "box" and shape["quaternion"] == [1., 0., 0., 0.]
    field_lo, field_hi = np.asarray(auth["field_box"])
    release_x = shape["position"][0] - shape["size"][0] - float(body_hi[:, 0].max())
    gap = space.prior.apron.straight.gap
    lower = space.prior.access.screen.prior.lower
    rect = space.prior.rect_gap

    rows, admitted = [], []
    for i, j in np.ndindex(SIZE):
        guard()
        lo = ORIGIN + CELL * np.array([i, j])
        hi = lo + CELL
        start_lo, start_hi = lo + [SPAN, 0.], hi + [SPAN, 0.]
        align_start = min(float(start_lo[0]), release_x)
        lead = lower(align_start - float(hi[0]) - 1.30)
        slice_lo = lo - [1., .18]
        slice_hi = np.array([max(hi[0] + 1.30, align_start), hi[1] + .18])
        swept_lo = np.vstack((body_lo + lo, body_lo + slice_lo))
        swept_hi = np.vstack((body_hi + start_hi, body_hi + slice_hi))
        margins = dict(
            critical=lower(rect(lo + [.65, 0.], start_hi - [.15, 0.], boxes, audit)),
            full=lower(rect(lo, start_hi, boxes, audit)),
            start=lower(rect(start_lo, start_hi, starts, audit)),
            goal=lower(rect(lo, hi, goals, audit)),
            body=gap(swept_lo, swept_hi, obstacles, audit),
            field=lower(min((swept_lo-field_lo).min(), (field_hi-swept_hi).min())),
            reference=gap(lo[None, :], start_hi[None, :], obstacles, audit),
            target=gap(lo[None, :], hi[None, :], obstacles, audit),
            lead=lead,
        )
        gates = dict(critical=margins["critical"] >= .65, start=margins["start"] >= .65,
                     goal=margins["goal"] >= .65, body=margins["body"] > 0., field=margins["field"] >= .30,
                     reference=margins["reference"] >= .30, target=margins["target"] >= .50, lead=lead > 0.)
        echoes, early = None, None
        if all(gates.values()):
            start = (start_lo + start_hi) / 2
            points = [(start[0]-distance, start[1]) for distance in PROBES]
            echoes = [row[BOX] for row in lidar.first_returns(points, math.pi, obstacles, {BOX: -1}, guard, audit)]
            early = echoes[0] is not None and sum(hit is not None for hit in echoes[:4]) >= 3
            if early:
                admitted.append((i, j))
        rows.append(dict(cell=[i, j], lower=lo.tolist(), upper=hi.tolist(), margins_m=margins,
                         failed=[key for key, passes in gates.items() if not passes],
                         early=early, center_echoes=echoes))
    components = space.prior.apron.diagonal.grid.tiles.regions(admitted)
    for part in components:
        cells = np.asarray(part["cells"])
        part["lower_corner_m"] = (ORIGIN + CELL * cells.min(axis=0)).tolist()
        part["upper_corner_m"] = (ORIGIN + CELL * (1 + cells.max(axis=0))).tolist()
    guard()
    return dict(state="STAGE_SOUTHEAST_INNER_WESTBOUND_BOX_EXIT_PREPARATION_AUDITED",
                source_routes=62, exclusion_only=7, route_boxes=len(boxes), release_x_m=lower(release_x),
                cells=rows, qualified_cells=len(admitted), components=components, native_initializations=0,
                native=0, native_physics_steps=0, model_calls=0, optimizer_steps=0, sampling_calls=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
