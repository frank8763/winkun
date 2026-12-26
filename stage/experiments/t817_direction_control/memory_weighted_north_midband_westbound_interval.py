"""Find continuous target-x intervals for one fixed westbound Stage reference."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_west_outer_eastbound_end_preparation as parent
from memory_weighted_east_midband_cluster_translation import horizontal_shape, meet, remove, round_floats, union
from memory_weighted_parallel_stage_pause import pause_on_overlap


runner, core = parent.runner, parent.core
DOC = parent.DOC.with_name("north_midband_westbound_interval")
RUN = parent.RUN.with_name(DOC.name)
EPSILON = 1e-6


def forbidden(moving, fixed, radius, pad, audit):
    """Project a closed rectangle distance constraint onto the translation axis."""
    a, b = moving
    lo, hi = fixed
    vertical = max(lo[1]-b[1], a[1]-hi[1], 0.)
    if radius == 0. and pad < 0.:
        # Only the strict vertical and horizontal interior can reject the outer set.
        if min(b[1]-lo[1], hi[1]-a[1]) <= -pad:
            return None
        reach = pad
    else:
        effective = radius+pad
        if vertical > effective:
            return None
        square = ((effective-vertical)*(effective+vertical) if audit
                  else effective**2-vertical**2)
        reach = math.sqrt(max(0., square))
    left, right = lo[0]-b[0]-reach, hi[0]-a[0]+reach
    return (left, right) if left <= right else None


def rectangle(x0, x1, y0, y1):
    return ((x0, y0), (x1, y1))


def overlaps(moving, stationary, radius, domain, pad, audit):
    intervals = (forbidden(moving, box, radius, pad, audit) for box in stationary)
    # Retain actual ends so subtraction cannot preserve a clipped domain boundary.
    return union(item for item in intervals if item is not None and meet(domain, [item]))


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN / role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(status["roles_deadline_epoch"]-4, audit=True)
    audit = role == "audit"
    labels, boxes, starts, goals, north_lo, north_hi = parent.sources(auth, role, guard, audit)
    body_lo = np.column_stack((-north_hi[:, 1], north_lo[:, 0]))
    body_hi = np.column_stack((-north_lo[:, 1], north_hi[:, 0]))
    assert body_lo.shape == body_hi.shape == (26, 2)
    assert len(labels) == 64 and sum(row["exclusion_only"] for row in labels) == 7
    domain = [tuple(auth["target_x_m"])]
    y = auth["fixed_y_m"]
    assert domain == [(2.25, 4.50)] and y == 5.25
    assert auth["heading_rad"] == math.pi and auth["span_m"] == 2.90
    early, late = rectangle(1.30, 2.75, y, y), rectangle(.65, 1.30, y, y)
    start, goal = rectangle(2.90, 2.90, y, y), rectangle(0., 0., y, y)
    nominal = [(a+[0., y], b+[2.90, y]) for a, b in zip(body_lo, body_hi, strict=True)]
    terminal = [(a+[-1., y-.18], b+[1.30, y+.18]) for a, b in zip(body_lo, body_hi, strict=True)]
    field_lo, field_hi = np.asarray(auth["field_box"])
    atlas = core.read(core.ROOT / auth["geometry"][role])["obstacles"]
    assert len(atlas) == 21

    def projection(pad):
        route = {}
        for row, group in zip(labels, boxes, strict=True):
            guard()
            cuts = dict(early=overlaps(early, group, .65, domain, pad, audit),
                        late=overlaps(late, group, .65, domain, pad, audit))
            if any(cuts.values()):
                route[row["path"]] = cuts
        identity = dict(start=overlaps(start, starts, .65, domain, pad, audit),
                        goal=overlaps(goal, goals, .65, domain, pad, audit))
        obstacle = {}
        for name, shape in atlas.items():
            guard()
            assert shape["quaternion"] == [1., 0., 0., 0.]
            x, cy, a, b, radius = horizontal_shape(shape)
            solid = [rectangle(x-a, x+a, cy-b, cy+b)]
            cuts = dict(body=union(cut for footprint in nominal+terminal
                                   for cut in overlaps(footprint, solid, radius, domain, pad, audit)),
                        reference=overlaps(rectangle(-1., 2.90, y, y), solid, radius+.30, domain, pad, audit),
                        target=overlaps(goal, solid, radius+.50, domain, pad, audit))
            if any(cuts.values()):
                obstacle[name] = cuts
        clearance = .30+pad
        footprints = nominal+terminal
        field = []
        if all(a[1]-field_lo[1] >= clearance and field_hi[1]-b[1] >= clearance for a, b in footprints):
            field = meet(domain, [(max(field_lo[0]+clearance-a[0] for a,b in footprints),
                                   min(field_hi[0]-clearance-b[0] for a,b in footprints))])
        route_cuts = [cut for item in route.values() for intervals in item.values() for cut in intervals]
        identity_cuts = [cut for intervals in identity.values() for cut in intervals]
        obstacle_cuts = [cut for item in obstacle.values() for intervals in item.values() for cut in intervals]
        return dict(field_m=field, after_routes_m=remove(domain, route_cuts),
                    after_identities_m=remove(domain, identity_cuts),
                    after_obstacles_m=remove(domain, obstacle_cuts),
                    joint_m=remove(field, route_cuts+identity_cuts+obstacle_cuts),
                    route_exclusions_m=route, identity_exclusions_m=identity, obstacle_exclusions_m=obstacle)

    inner, outer = projection(EPSILON), projection(-EPSILON)
    guard()
    return round_floats(dict(state="STAGE_NORTH_MIDBAND_WESTBOUND_INTERVAL_AUDITED",
                target_x_m=domain, fixed_y_m=y, epsilon_m=EPSILON,
                source_routes=len(labels), route_boxes=sum(map(len, boxes)), exclusion_only=7,
                inner=inner, outer=outer, candidate_has_strict_width=any(hi>lo for lo,hi in inner["joint_m"]),
                native_initializations=0, native=0, native_physics_steps=0, model_calls=0,
                optimizer_steps=0, sampling_calls=0, acceptance=0))


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
