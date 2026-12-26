"""Prepare a northbound Stage site using continuous space and finite-ray intervals."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_northeast_eastbound_terminal_space_preparation as prior
import memory_weighted_north_suffix_ray_transition as rays
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core = prior.runner, prior.core
DOC = runner.DOC.with_name("west_inner_northbound_release_preparation")
RUN = runner.RUN.with_name(DOC.name)
ORIGIN = np.array([-6.50, 1.00])
SIZE = (6, 14)
PROBES = (0., .15, .30, .45)
SIDE_OFFSET = 1.45


def merge(intervals):
    merged = []
    for lower, upper in sorted(intervals):
        if merged and lower <= merged[-1][1]:
            left, right = merged[-1]
            merged[-1] = left, max(upper, right)
        else:
            merged.append((lower, upper))
    return merged


def visibility(shape, side, tail, audit, engine):
    box = shape["kind"] == "box"
    size = np.asarray(shape["size"], dtype=float)
    if box:
        size[:2] = size[[1, 0]]
    half = size[0]
    z = shape["position"][2]
    assert abs(z-.36) < size[2 if box else 1]
    ceiling = tail-half
    sets = []
    for p in PROBES:
        slices = []
        for angle in rays.ANGLES:
            alpha = float(angle)
            if not 15. <= side*math.degrees(alpha) <= 80.:
                continue
            length = SIDE_OFFSET / abs(math.sin(alpha))
            if length >= 2.20:
                continue
            projected = SIDE_OFFSET / math.tan(abs(alpha)) if audit else length*math.cos(alpha)
            middle = p+.48+projected
            lower = math.ceil((middle-half)*1e6)/1e6
            upper = math.floor(min(middle+half, ceiling)*1e6)/1e6
            if lower < upper:
                slices.append((lower, upper))
        sets.append(merge(slices))

    points = sorted({pt for segments in sets for segment in segments for pt in segment})
    three, four = [], []
    for lo, hi in zip(points[:-1], points[1:], strict=True):
        middle = (lo+hi)/2
        supported = [any(a < middle < b for a,b in ranges) for ranges in sets]
        if supported[0] and sum(supported) >= 3:
            three.append((lo, hi))
        if all(supported):
            four.append((lo, hi))

    all_four = merge(four)
    witness, table = None, []
    if all_four:
        left, right = max(all_four, key=lambda pair: pair[1]-pair[0])
        witness = round((left+right)/2, 6)
        assert left < witness < right and witness+half < tail
        center = np.asarray([witness, SIDE_OFFSET*side, z])
        for p in PROBES:
            origin = np.asarray([p+.48, 0., .36])
            distances = []
            for beam, angle in enumerate(rays.ANGLES):
                alpha = float(angle)
                if not 15. <= side*math.degrees(alpha) <= 80.:
                    continue
                direction = np.asarray([math.cos(alpha), math.sin(alpha), 0.])
                if audit:
                    fn = rays.ray_box if box else rays.ray_cylinder
                    distance = fn(origin, direction, center, size)
                else:
                    geom = engine.mjtGeom.mjGEOM_BOX if box else engine.mjtGeom.mjGEOM_CYLINDER
                    distance = engine.mju_rayGeom(center, np.eye(3).ravel(), size, origin, direction, geom)
                if 0. <= distance <= 2.20:
                    distances.append((round(float(distance), 8), beam))
            assert distances
            distance, beam = min(distances)
            table.append(dict(probe_m=p, beam=beam, distance_m=distance))
    return dict(side=side, offset_m=SIDE_OFFSET, half_forward_m=round(float(half), 9),
                center_limit_m=round(float(ceiling), 8), three_probe_intervals_m=merge(three),
                four_probe_intervals_m=all_four, witness_m=witness, direct_intersections=table)


def solve(auth, role):
    status = core.read(RUN/"PROGRESS.json")
    assert os.getppid()==status["supervisor_pid"] and os.sched_getaffinity(0)=={auth["role_cpus"][role]}
    work = RUN/role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(status["roles_deadline_epoch"]-4, audit=True)
    audit = role=="audit"
    engine = None
    if not audit:
        import mujoco as engine
    assert auth["goal_origin"] == ORIGIN.tolist() and auth["grid_shape"] == list(SIZE)
    assert auth["heading_rad"] == math.pi/2 and auth["span_m"] == 3.70 and auth["cell_m"] == .25
    boxes, starts, goals, east_lo, east_hi = prior.geometry(auth, role, guard, audit)
    closed = core.read(core.ROOT/auth["new_closed_root"])
    assert closed["split"] == "training_only"
    starts = np.concatenate((starts, [[closed["start"], closed["start"]]]))
    goals = np.concatenate((goals, [[closed["goal"], closed["goal"]]]))
    body_lo = np.column_stack((-east_hi[:, 1], east_lo[:, 0]))
    body_hi = np.column_stack((-east_lo[:, 1], east_hi[:, 0]))
    lower = prior.prior.access.screen.prior.lower
    span = auth["span_m"]
    tail = lower(span-1.30+float(east_lo[:, 0].min()))
    obstacles = core.read(core.ROOT/auth["geometry"][role])["obstacles"]
    assert len(obstacles) == 21 and len(east_lo) == 26
    compatible = {name: visibility(obstacles[name], side, tail, audit, engine)
                  for name,side in (("real_rect_obs_7",1),("real_circle_obs_8",-1))}
    field_lo, field_hi = np.asarray(auth["field_box"])
    rows, admitted = [], []
    for x,y in np.ndindex(SIZE):
        guard()
        lo = ORIGIN+.25*np.array([x,y])
        hi = lo+.25
        start_lo, start_hi = lo-[0.,span], hi-[0.,span]
        rect = prior.prior.rect_gap
        margins = dict(
            route=lower(rect(start_lo+[0.,.15], hi-[0.,.65], boxes, audit)),
            full_route=lower(rect(start_lo,hi,boxes,audit)),
            start=lower(rect(start_lo,start_hi,starts,audit)),
            goal=lower(rect(lo,hi,goals,audit)))
        swept_lo = np.vstack((body_lo+start_lo, body_lo+lo-[.18,1.30]))
        swept_hi = np.vstack((body_hi+hi, body_hi+hi+[.18,1.]))
        margins["field"] = lower(min((swept_lo-field_lo).min(),(field_hi-swept_hi).min()))
        margins["obstacle"] = prior.prior.apron.straight.gap(swept_lo,swept_hi,obstacles,audit)
        if min(margins[k] for k in ("route","start","goal")) >= .65 and margins["field"] >= .30 and margins["obstacle"] > 0.:
            admitted.append((x,y))
        rows.append(dict(cell=[x,y],lo=lo.tolist(),hi=hi.tolist(),margins_m=margins))
    components = prior.prior.apron.diagonal.grid.tiles.regions(admitted)
    for part in components:
        coordinates = np.asarray(part["cells"])
        part["lower_corner_m"] = (ORIGIN+.25*coordinates.min(axis=0)).tolist()
        part["upper_corner_m"] = (ORIGIN+.25*(1+coordinates.max(axis=0))).tolist()
    assert len(rows) == 84
    guard()
    return dict(state="STAGE_WEST_INNER_NORTHBOUND_RELEASE_PREPARATION_AUDITED",source_routes=60,
                exclusion_only=7,route_boxes=len(boxes),new_closed_root=closed["id"],
                terminal_tail_from_reset_m=tail,compatible=compatible,qualified_cells=len(admitted),
                cells=rows,components=components,native_initializations=0,native=0,native_physics_steps=0,
                model_calls=0,optimizer_steps=0,sampling_calls=0,acceptance=0)


if __name__=="__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role=="supervise":
            with pause_on_overlap(runner,RUN):
                runner.supervise(auth)
        else:
            core.write(RUN/f"{role}_result.json",solve(auth,role))
