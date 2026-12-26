"""Screen fixed continuous training corridors before choosing obstacle topology."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_south_middle_three_obstacle_static as previous
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core, prior = previous.runner, previous.core, previous.prior
DOC = previous.DOC.with_name("independent_region_screen_20261209_recovery")
RUN = previous.RUN.with_name(DOC.name)
DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))


def lower(value):
    # Nanometre canonicalization plus a conservative two-micrometre reserve.
    return math.floor((round(float(value), 9) - 2e-6) * 1e6) / 1e6


def distance(lo, hi, boxes, audit):
    if audit:
        centers = (boxes[:, 0] + boxes[:, 1]) / 2
        extents = (boxes[:, 1] - boxes[:, 0]) / 2
        delta = np.maximum(np.abs(centers - (lo+hi)/2) - extents - (hi-lo)/2, 0.)
        values = np.sqrt(delta[:, 0]**2 + delta[:, 1]**2)
    else:
        delta = np.maximum(np.maximum(boxes[:, 0]-hi, lo-boxes[:, 1]), 0.)
        values = np.hypot(delta[:, 0], delta[:, 1])
    i = int(values.argmin())
    return lower(values[i]), i


def rotate_bounds(lo, hi, direction):
    if direction == 0:
        return lo, hi
    if direction == 1:
        return np.column_stack((-hi[:, 1], lo[:, 0])), np.column_stack((-lo[:, 1], hi[:, 0]))
    if direction == 2:
        return -hi, -lo
    return np.column_stack((lo[:, 1], -hi[:, 0])), np.column_stack((hi[:, 1], -lo[:, 0]))


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    (RUN / role).mkdir()
    guard = runner.front.make_guard(status["roles_deadline_epoch"]-4, audit=True)
    audit = role == "audit"
    index, groups = previous.coverage(auth, role, guard, audit)
    boxes = np.concatenate(groups)
    assert len(groups) == 72 and len(boxes) == 16016
    starts, goals = (list(index[k]) for k in ("start_identity_boxes", "goal_identity_boxes"))
    registry = core.read(core.ROOT/auth["closed_ids"])
    assert registry["scope"] == "training_root_identity_metadata_only"
    closed = registry["roots"]
    closed += [core.read(core.ROOT/p) for p in auth["supplement_closed_ids"]]
    for root in closed:
        assert root["id"].startswith("train_") and root.get("split", "training_only") == "training_only"
        starts.append([root["start"], root["start"]])
        goals.append([root["goal"], root["goal"]])
    starts, goals = np.asarray(starts), np.asarray(goals)
    atlas, topology, envelope, height = (core.read(core.ROOT/auth[k][role])
        for k in ("geometry", "topology", "envelope", "height_domain"))
    assert atlas["identity"] == topology["identity"] == envelope["identity"] == height["identity"]
    geoms = {g["id"]: g for g in topology["geometries"]}
    joints = {j["id"]: j for j in topology["joints"]}
    ids = [r["id"] for r in envelope["rows"]]
    pads = np.array([previous.previous.tilt_pad(geoms[i], joints, height["domain"]["tilt_deg_max"], audit)
                     for i in ids])[:, None]
    local_lo = np.array([r["lower_m"] for r in envelope["rows"]])-pads
    local_hi = np.array([r["upper_m"] for r in envelope["rows"]])+pads
    fields = np.asarray(auth["existing_field_boxes"])
    assert fields.shape == (4, 2, 2)
    assert auth["spans_m"] == [3.7, 2.9] and auth["goal_grid"] == dict(origin=[-8.5,-9.5], shape=[35,37], stride=.5, cell_width=.25)
    grid = auth["goal_grid"]
    half = grid["cell_width"]/2
    rows, admitted = [], []
    for span in auth["spans_m"]:
        for direction, vector in enumerate(DIRECTIONS):
            d = np.asarray(vector)
            side = np.abs(d[::-1])
            body_lo, body_hi = rotate_bounds(local_lo, local_hi, direction)
            for i,j in np.ndindex(tuple(grid["shape"])):
                if len(rows) % 32 == 0:
                    guard()
                goal = np.asarray(grid["origin"])+grid["stride"]*np.array([i,j])
                start = goal-span*d
                terminal, beyond = goal-1.30*d, goal+1.50*d
                sweep_lo = np.vstack((body_lo+np.minimum(start,goal)-half,
                                     body_lo+np.minimum(terminal,beyond)-half-.18*side))
                sweep_hi = np.vstack((body_hi+np.maximum(start,goal)+half,
                                     body_hi+np.maximum(terminal,beyond)+half+.18*side))
                field_values = [lower(min((sweep_lo-f[0]).min(),(f[1]-sweep_hi).min())) for f in fields]
                field_index = max(range(4),key=lambda k:field_values[k])
                field = field_values[field_index]
                start_gap = distance(start-half,start+half,starts,audit)[0]
                goal_gap = distance(goal-half,goal+half,goals,audit)[0]
                early_lo,early_hi = np.minimum(start+.15*d,terminal)-half,np.maximum(start+.15*d,terminal)+half
                late_lo,late_hi = np.minimum(terminal,goal-.65*d)-half,np.maximum(terminal,goal-.65*d)+half
                early, early_index = distance(early_lo,early_hi,boxes,audit)
                late, late_index = distance(late_lo,late_hi,boxes,audit)
                passed = min(early,late,start_gap,goal_gap)>=.65 and field>=.30
                rows.append([span,direction,i,j,early,late,start_gap,goal_gap,field,field_index,int(passed)])
                if not passed:
                    continue
                guard()
                # Inspect the two sweeps separately to preserve each geometry's bound.
                gaps1 = prior.vehicle.geometry_gaps(sweep_lo[:26],sweep_hi[:26],atlas["obstacles"],ids,guard,audit)
                gaps2 = prior.vehicle.geometry_gaps(sweep_lo[26:],sweep_hi[26:],atlas["obstacles"],ids,guard,audit)
                obstacles = {k:min(*gaps1[k].values(),*gaps2[k].values()) for k in atlas["obstacles"]}
                blockers = sorted(k for k,v in obstacles.items() if v<=0.)
                admitted.append(dict(span_m=span,direction=direction,cell=[i,j],goal_center=goal.tolist(),
                    start_center=start.tolist(),goal_lower=(goal-half).tolist(),goal_upper=(goal+half).tolist(),
                    field_index=field_index,margins_m=dict(early=early,late=late,start=start_gap,goal=goal_gap,field=field),
                    route_box_witnesses=[early_index,late_index],original_obstacle_minima_m=obstacles,
                    blocking_obstacles=blockers,original_body_pass=not blockers))
    # Ranking is frozen before observing the screen: fewer blocking original obstacles,
    # longer corridor, larger worst independence margin, then lattice order.
    admitted.sort(key=lambda r:(len(r["blocking_obstacles"]),-r["span_m"],
        -min(r["margins_m"][k] for k in ("early","late","start","goal")),r["direction"],r["cell"]))
    guard()
    return dict(state="STAGE_INDEPENDENT_REGIONS_SCREENED",source_routes=72,route_boxes=len(boxes),
        exclusion_only=9,closed_identity_records=len(closed),grid=grid,spans_m=auth["spans_m"],
        columns=["span_m","direction","i","j","early_m","late_m","start_m","goal_m","field_m","field_index","pass"],
        cells=rows,admitted=admitted,admitted_count=len(admitted),screened_count=len(rows),
        native_initializations=0,native=0,native_physics_steps=0,model_calls=0,optimizer_steps=0,sampling_calls=0,acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner,RUN):
                runner.supervise(auth)
        else:
            core.write(RUN/f"{role}_result.json",solve(auth,role))
