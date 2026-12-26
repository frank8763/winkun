"""Screen the fixed central-west Stage entry using analytic northbound intervals."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_north_midband_westbound_interval as prior
from memory_weighted_parallel_stage_pause import pause_on_overlap


runner, core = prior.runner, prior.core
DOC = prior.DOC.with_name("central_west_northbound_interval")
RUN = prior.RUN.with_name(DOC.name)


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN / role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(progress["roles_deadline_epoch"]-4, audit=True)
    audit = role == "audit"
    labels, groups, starts, goals, body_lo, body_hi = prior.parent.sources(auth, role, guard, audit)
    assert body_lo.shape == body_hi.shape == (26, 2)
    assert len(labels) == 64 and sum(row["exclusion_only"] for row in labels) == 7
    groups = [group[:, :, ::-1] for group in groups]
    starts, goals = starts[:, :, ::-1], goals[:, :, ::-1]
    # Use (y, x) so translation remains on the first coordinate of the prior solver.
    body_lo, body_hi = body_lo[:, ::-1], body_hi[:, ::-1]
    x = auth["fixed_x_m"]
    domain = [tuple(auth["target_y_m"])]
    assert x == -1.10 and domain == [(-.50, .50)]
    assert auth["span_m"] == 2.90 and auth["heading_rad"] == math.pi/2
    rectangle, overlaps = prior.rectangle, prior.overlaps
    early, late = rectangle(-2.75, -1.30, x, x), rectangle(-1.30, -.65, x, x)
    start, goal = rectangle(-2.90, -2.90, x, x), rectangle(0., 0., x, x)
    reference = rectangle(-2.90, 1.0, x, x)
    nominal = [(a+[-2.90, x], b+[0., x]) for a,b in zip(body_lo,body_hi,strict=True)]
    terminal = [(a+[-1.30, x-.18], b+[1., x+.18]) for a,b in zip(body_lo,body_hi,strict=True)]
    footprints = nominal+terminal
    field_lo, field_hi = np.asarray(auth["field_box"])[:, ::-1]
    atlas = core.read(core.ROOT / auth["geometry"][role])["obstacles"]
    assert len(atlas) == 21

    def project(pad):
        route = {}
        for label, group in zip(labels, groups, strict=True):
            guard()
            cuts = {name: overlaps(window, group, .65, domain, pad, audit)
                    for name, window in (("early", early), ("late", late))}
            if any(cuts.values()):
                route[label["path"]] = cuts
        identity = dict(start=overlaps(start, starts, .65, domain, pad, audit),
                        goal=overlaps(goal, goals, .65, domain, pad, audit))
        obstacles = {}
        for name, shape in atlas.items():
            guard()
            assert shape["quaternion"] == [1., 0., 0., 0.]
            cx, y, a, b, radius = prior.horizontal_shape(shape)
            solid = [rectangle(y-b, y+b, cx-a, cx+a)]
            cuts = dict(body=prior.union(cut for footprint in footprints
                                         for cut in overlaps(footprint, solid, radius, domain, pad, audit)),
                        reference=overlaps(reference, solid, radius+.30, domain, pad, audit),
                        target=overlaps(goal, solid, radius+.50, domain, pad, audit))
            if any(cuts.values()):
                obstacles[name] = cuts
        clearance = .30+pad
        field = []
        if all(a[1]-field_lo[1] >= clearance and field_hi[1]-b[1] >= clearance for a,b in footprints):
            field = prior.meet(domain, [(max(field_lo[0]+clearance-a[0] for a,b in footprints),
                                         min(field_hi[0]-clearance-b[0] for a,b in footprints))])
        route_cuts = [cut for item in route.values() for intervals in item.values() for cut in intervals]
        identity_cuts = [cut for intervals in identity.values() for cut in intervals]
        obstacle_cuts = [cut for item in obstacles.values() for intervals in item.values() for cut in intervals]
        return dict(field_m=field, after_routes_m=prior.remove(domain, route_cuts),
                    after_identities_m=prior.remove(domain, identity_cuts),
                    after_obstacles_m=prior.remove(domain, obstacle_cuts),
                    joint_m=prior.remove(field, route_cuts+identity_cuts+obstacle_cuts),
                    route_exclusions_m=route, identity_exclusions_m=identity, obstacle_exclusions_m=obstacles)

    inner, outer = project(prior.EPSILON), project(-prior.EPSILON)
    guard()
    return prior.round_floats(dict(state="STAGE_CENTRAL_WEST_NORTHBOUND_INTERVAL_AUDITED",
                target_y_m=domain, fixed_x_m=x, epsilon_m=prior.EPSILON,
                source_routes=len(labels), route_boxes=sum(map(len, groups)), exclusion_only=7,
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
