"""Prepare a northbound same-side box and post source in a fixed Stage area."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_southeast_inner_westbound_box_exit_preparation as reuse
import memory_weighted_east_south_staggered_wall_slot as lidar
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core = reuse.runner, reuse.core
DOC = runner.DOC.with_name("east_inner_northbound_same_side_preparation")
RUN = runner.RUN.with_name(DOC.name)
ORIGIN = np.array([5.75, -1.75])
SIZE = (3, 11)
CELL = .25
SPAN = 2.90
YAW = math.pi / 2
BOX, POST = "real_rect_obs_9", "real_circle_obs_10"
SHIFTS = {BOX: (1.55, 1.50), POST: (1.60, 3.10)}
PROBES = (0., .15, .30, .45, 1.30, 1.60, 2.25, SPAN)


def echoes(center, fixed, local, guard, audit):
    obstacles = {**fixed, **{name: dict(shape, position=[*(center + shape["position"][:2]), shape["position"][2]])
                             for name, shape in local.items()}}
    probes = [center + [0., distance] for distance in PROBES]
    early = lidar.first_returns(probes[:6], YAW, obstacles, {BOX: -1, POST: -1}, guard, audit)
    box_pass = early[0][BOX] is not None and sum(row[BOX] is not None for row in early[:4]) >= 3
    post_pass = early[0][POST] is None and all(row[POST] is not None for row in early[4:])
    frame = dict(poses=np.column_stack((probes[6:], [YAW, YAW])),
                 states=np.ones((2, 120)), actions=np.zeros((2, 2)))
    engine = None
    if not audit:
        import mujoco as engine
    late = []
    for i in range(2):
        guard()
        rows = [lidar.prior.ray_row(frame, i, beam, obstacles, audit, engine) for beam in range(48)]
        hits = {}
        for name in SHIFTS:
            candidates = [row for row in rows if row["predicted_surface"] == name]
            hit = min(candidates, key=lambda row: (row["predicted_m"], row["ray"]), default=None)
            hits[name] = None if hit is None else [hit["ray"], hit["predicted_m"]]
        late.append(hits)
    return dict(box_pass=box_pass, post_pass=post_pass, early=early, late=late)


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN / role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(status["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    assert auth["goal_origin"] == ORIGIN.tolist() and auth["grid_shape"] == list(SIZE)
    assert auth["span_m"] == SPAN and auth["cell_m"] == CELL and auth["heading_rad"] == YAW
    assert auth["shape_shifts"] == {k: list(v) for k, v in SHIFTS.items()} and auth["probes_m"] == list(PROBES)
    boxes, starts, goals, west_lo, west_hi = reuse.sources(auth, role, guard, audit)
    assert len(west_lo) == len(west_hi) == 26 and len(boxes) == 14212
    body_lo = np.column_stack((west_lo[:, 1], -west_hi[:, 0]))
    body_hi = np.column_stack((west_hi[:, 1], -west_lo[:, 0]))
    code = reuse.space.prior
    rect, gap, lower = code.rect_gap, code.apron.straight.gap, code.access.screen.prior.lower
    atlas = core.read(core.ROOT / auth["geometry"][role])["obstacles"]
    local = {name: dict(atlas[name], position=[*xy, atlas[name]["position"][2]]) for name, xy in SHIFTS.items()}
    fixed = {name: shape for name, shape in atlas.items() if name not in local}
    assert len(fixed) == 19 and local[BOX]["kind"] == "box" and local[POST]["kind"] == "cylinder"
    local_lo = np.vstack((body_lo, body_lo + [-.18, SPAN - 1.30]))
    local_hi = np.vstack((body_hi + [0., SPAN], body_hi + [.18, SPAN + 1.]))
    body_gap = gap(local_lo, local_hi, local, audit)
    reference_gap = gap(np.zeros((1, 2)), np.array([[0., SPAN]]), local, audit)
    goal_gap = gap(np.array([[0., SPAN]]), np.array([[0., SPAN]]), local, audit)
    centers = np.array(list(SHIFTS.values()))
    extent = np.array([local[BOX]["size"][:2], [local[POST]["size"][0]] * 2])
    mutual_clearance = lower(float(centers[1, 1] - centers[0, 1] - extent[:, 1].sum()))
    field_lo, field_hi = np.asarray(auth["field_box"])
    rows, admitted = [], []
    for i, j in np.ndindex(SIZE):
        guard()
        lo = ORIGIN + CELL * np.array([i, j])
        hi = lo + CELL
        start_lo, start_hi = lo - [0., SPAN], hi - [0., SPAN]
        swept_lo, swept_hi = local_lo + start_lo, local_hi + start_hi
        shapes_lo, shapes_hi = centers - extent + start_lo, centers + extent + start_hi
        margins = dict(
            critical=lower(rect(start_lo + [0., .15], hi - [0., .65], boxes, audit)),
            full=lower(rect(start_lo, hi, boxes, audit)),
            start=lower(rect(start_lo, start_hi, starts, audit)),
            goal=lower(rect(lo, hi, goals, audit)),
            body=min(body_gap, gap(swept_lo, swept_hi, fixed, audit)),
            field=lower(min((swept_lo-field_lo).min(), (field_hi-swept_hi).min())),
            reference=min(reference_gap, gap(start_lo[None, :], hi[None, :], fixed, audit)),
            target=min(goal_gap, gap(lo[None, :], hi[None, :], fixed, audit)),
            shape_fixed=gap(shapes_lo, shapes_hi, fixed, audit),
            shape_field=lower(min((shapes_lo-field_lo).min(), (field_hi-shapes_hi).min())),
        )
        gates = dict(critical=margins["critical"] >= .65, start=margins["start"] >= .65,
                     goal=margins["goal"] >= .65, body=margins["body"] > 0., field=margins["field"] >= .30,
                     reference=margins["reference"] >= .30, target=margins["target"] >= .50,
                     shapes=min(margins["shape_fixed"], margins["shape_field"], mutual_clearance) > 0.)
        sensor = None
        if all(gates.values()):
            sensor = echoes((start_lo + start_hi) / 2, fixed, local, guard, audit)
            if sensor["box_pass"] and sensor["post_pass"]:
                admitted.append((i, j))
        rows.append(dict(cell=[i, j], lower=lo.tolist(), upper=hi.tolist(), margins_m=margins,
                         failed=[key for key, passes in gates.items() if not passes], center_echoes=sensor))
    components = code.apron.diagonal.grid.tiles.regions(admitted)
    for part in components:
        cells = np.asarray(part["cells"])
        part["lower_corner_m"] = (ORIGIN + CELL * cells.min(axis=0)).tolist()
        part["upper_corner_m"] = (ORIGIN + CELL * (1 + cells.max(axis=0))).tolist()
    guard()
    return dict(state="STAGE_EAST_INNER_NORTHBOUND_SAME_SIDE_PREPARATION_AUDITED", source_routes=62,
                exclusion_only=7, route_boxes=len(boxes), relative_body_clearance_m=body_gap,
                obstacle_mutual_clearance_m=mutual_clearance, cells=rows, qualified_cells=len(admitted),
                components=components, native_initializations=0, native=0, native_physics_steps=0,
                model_calls=0, optimizer_steps=0, sampling_calls=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
