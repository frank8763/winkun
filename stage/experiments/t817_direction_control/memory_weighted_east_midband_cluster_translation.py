"""Bound common lateral translation at the audited Stage center without sampling."""

from itertools import combinations
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_midband_center_obstacle_attribution as parent
import memory_weighted_north_terminal_reserve_preparation as bounds
from memory_weighted_north_suffix_ray_transition import ANGLES, ray_box, ray_cylinder
from memory_weighted_parallel_stage_pause import pause_on_overlap


runner, core = parent.runner, parent.core
DOC = parent.DOC.with_name("east_midband_cluster_translation")
RUN = parent.RUN.with_name(DOC.name)
CLUSTER = (parent.BOX, *(f"real_circle_obs_{i}" for i in range(4, 8)))
EPS = 1e-6


def union(intervals):
    merged = []
    for lo, hi in sorted(intervals):
        if lo > hi:
            continue
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
        else:
            merged.append((lo, hi))
    return merged


def meet(a, b):
    return union((max(lo, left), min(hi, right)) for lo, hi in a for left, right in b)


def remove(domain, forbidden):
    """Keep uncertain boundary points in the outer possible interval."""
    for left, right in union(forbidden):
        domain = union((a, b) for lo, hi in domain
                       for a, b in ((lo, min(hi, left)), (max(lo, right), hi)))
    return domain


def horizontal_shape(shape):
    x, y, _ = shape["position"]
    a, b, _ = shape["size"]
    return (x, y, a, b, 0.) if shape["kind"] == "box" else (x, y, 0., 0., a)


def rectangle(lo, hi):
    x, y = (lo + hi)/2
    a, b = (hi - lo)/2
    return x, y, a, b, 0.


def violation(mobile, fixed, threshold, audit):
    x, y, a, b, r = mobile
    u, v, c, d, s = fixed
    sep = max(0., abs(x-u)-a-c) if audit else max(u-c-(x+a), x-a-(u+c), 0.)
    radius = r + s + threshold
    # The entire projected interval is uncertain near horizontal tangency.
    if sep > radius or (radius > 0. and radius-sep <= EPS):
        return None
    reach = math.sqrt(max(0., (radius-sep)*(radius+sep))) if audit else math.sqrt(max(0., radius**2-sep**2))
    half = b+d+reach-EPS
    return (v-y-half, v-y+half) if half > 0. else None


def hit_interval(shape, origin, direction, limit, audit):
    """Offsets where the finite ray segment intersects a translated shape."""
    x, y, z = origin
    dx, dy, _ = direction
    cx, cy, cz = shape["position"]
    a, b, c = shape["size"]
    box = shape["kind"] == "box"
    if abs(z-cz) > (c if box else b) or limit <= 0.:
        return None
    left = max(0., (cx-a-x)/dx)
    right = min(limit, (cx+a-x)/dx)
    if left > right:
        return None
    if box:
        low, high = sorted((y+dy*left-cy, y+dy*right-cy))
        return low-b, high+b

    def support(sign):
        if audit:
            offset = min(x+dx*right-cx, max(x+dx*left-cx, sign*a*dy))
            rise = dy/dx*(cx+offset-x)
        else:
            t = min(right, max(left, (cx+sign*a*dy-x)/dx))
            offset = x+dx*t-cx
            rise = dy*t
        return y + rise - cy + sign*math.sqrt(max(0., (a-offset)*(a+offset)))

    return support(-1), support(1)


def ray_limits(obstacles, origin, direction, audit, engine):
    nearest = 6.
    nearest_name = None
    for name, shape in obstacles.items():
        center, size = (np.asarray(shape[key]) for key in ("position", "size"))
        box = shape["kind"] == "box"
        if audit:
            distance = (ray_box if box else ray_cylinder)(origin, direction, center, size)
        else:
            kind = engine.mjtGeom.mjGEOM_BOX if box else engine.mjtGeom.mjGEOM_CYLINDER
            distance = engine.mju_rayGeom(center, np.eye(3).ravel(), size, origin, direction, kind)
        if 0. <= distance < nearest:
            nearest, nearest_name = float(distance), name
    return nearest, nearest_name


def visibility(moving, fixed, start, probes, audit, guard):
    engine = None
    if not audit:
        import mujoco as engine
    each_probe = []
    for advance in probes:
        guard()
        origin = np.array([start[0]+advance+.48, start[1], .36])
        possible = {name: [] for name in moving}
        certain = []
        beams = []
        for beam, angle in enumerate(ANGLES):
            deg = math.degrees(float(angle))
            if not 15. <= abs(deg) <= 80.:
                continue
            direction = np.array([math.cos(angle), math.sin(angle), 0.])
            cutoff, blocker = ray_limits(fixed, origin, direction, audit, engine)
            side = 1 if deg > 0 else -1
            hit_names = []
            for name, shape in moving.items():
                switch = origin[1]-shape["position"][1]
                possible_side = [(switch-EPS, math.inf)] if side > 0 else [(-math.inf, switch+EPS)]
                certain_side = [(switch+EPS, math.inf)] if side > 0 else [(-math.inf, switch-EPS)]
                hit = hit_interval(shape, origin, direction, min(2.20, cutoff)+EPS, audit)
                if hit is not None:
                    intervals = meet([(hit[0]-EPS, hit[1]+EPS)], possible_side)
                    possible[name].extend(intervals)
                    if intervals:
                        hit_names.append(name)

                # A surface hit is definite only when no other moving primitive
                # can win this ray from the opposite side, regardless of range.
                if cutoff <= EPS:
                    continue
                hit = hit_interval(shape, origin, direction, min(2.20, cutoff)-EPS, audit)
                if hit is None:
                    continue
                uncertain = []
                for other in moving.values():
                    x, y, a, b, radius = horizontal_shape(other)
                    if abs(x-origin[0]) <= a+radius+EPS:
                        reach = b+radius+EPS
                        uncertain.append((origin[1]-y-reach, origin[1]-y+reach))
                    switch_other = origin[1]-y
                    opposite = [(-math.inf, switch_other+EPS)] if side > 0 else [(switch_other-EPS, math.inf)]
                    rival = hit_interval(other, origin, direction, min(2.20, cutoff)+EPS, audit)
                    if rival is not None:
                        uncertain.extend(meet([(rival[0]-EPS, rival[1]+EPS)], opposite))
                definite = meet([(hit[0]+EPS, hit[1]-EPS)], certain_side)
                certain.extend(remove(definite, uncertain))
            beams.append(dict(beam=beam, stationary_first=blocker, stationary_m=cutoff, possible=hit_names))
        each_probe.append(dict(progress_m=advance, possible={name: union(rows) for name, rows in possible.items()},
                               certain_cluster=union(certain), beams=beams))
    return each_probe


def early(probes, name=None):
    opts = [probe["possible"][name] if name else union(x for rows in probe["possible"].values() for x in rows)
            for probe in probes[:4]]
    return union(x for a, b in combinations(opts[1:], 2) for x in meet(opts[0], meet(a, b)))


def round_floats(value):
    if isinstance(value, dict):
        return {key: round_floats(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [round_floats(item) for item in value]
    return round(value, 8) if isinstance(value, (float, np.float64)) else value


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN / role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(progress["roles_deadline_epoch"]-4, audit=True)
    audit = role == "audit"
    prior = core.read(core.ROOT / auth["parent_result"][role])
    assert prior["fixed_reference"] == auth["fixed_reference"] and prior["spatial_pass"]
    assert prior["source_routes"] == 64 and prior["exclusion_only"] == 7
    assert tuple(prior["original_gate_blockers"]) == CLUSTER == tuple(auth["cluster"])
    reference = auth["fixed_reference"]
    start, goal = (np.asarray(reference[key]) for key in ("start_m", "goal_m"))
    assert reference["heading_rad"] == 0. and start[1] == goal[1]
    west_lo, west_hi = bounds.body_bounds(auth, role, audit)
    lo, hi = -west_hi, -west_lo
    terminal, overrun = goal-[1.30, 0.], goal+[1., 0.]
    areas = dict(nominal=(lo+start, hi+goal),
                 terminal=(lo+terminal-[0., .18], hi+overrun+[0., .18]))
    assert len(lo) == 26
    atlas = core.read(core.ROOT / auth["geometry"][role])["obstacles"]
    assert len(atlas) == 21 and all(s["quaternion"] == [1., 0., 0., 0.] for s in atlas.values())
    moving = {name: atlas[name] for name in CLUSTER}
    fixed = {name: shape for name, shape in atlas.items() if name not in moving}
    assert all(not prior["obstacle_rows"][name]["failed"] for name in fixed)
    field_lo, field_hi = auth["field_box"]
    field = [(-20., 20.)]
    spatial_failures = {}
    for name, shape in moving.items():
        guard()
        mobile = horizontal_shape(shape)
        x, y, a, b, r = mobile
        assert field_lo[0] <= x-a-r and x+a+r <= field_hi[0]
        field = meet(field, [(field_lo[1]-y+b+r-EPS, field_hi[1]-y-b-r+EPS)])
        failures = {}
        for window, (lower, upper) in areas.items():
            failures[window] = union(hit for p, q in zip(lower, upper, strict=True)
                                     if (hit := violation(mobile, rectangle(p, q), 0., audit)) is not None)
        for key, p, q, margin in (("reference", start, goal, .30), ("target", goal, goal, .50)):
            failures[key] = union(hit for hit in [violation(mobile, rectangle(p, q), margin, audit)] if hit is not None)
        failures["stationary"] = {key: hit for key, shape_fixed in fixed.items()
                                  if (hit := violation(mobile, horizontal_shape(shape_fixed), 0., audit)) is not None}
        spatial_failures[name] = failures

    def spatial_without(categories):
        fail = []
        for failures in spatial_failures.values():
            for key in categories:
                fail.extend(failures[key].values() if key == "stationary" else failures[key])
        return remove(field, fail)

    spatial = spatial_without(("nominal", "terminal", "reference", "target", "stationary"))
    probes = visibility(moving, fixed, start, reference["probes_m"], audit, guard)
    any_early, box_early = early(probes), early(probes, parent.BOX)
    early_spatial = meet(spatial, any_early)
    early_box_spatial = meet(spatial, box_early)
    late_certain = union(x for row in probes[4:] for x in row["certain_cluster"])
    joint = remove(early_box_spatial, late_certain)
    guard()
    return round_floats(dict(state="STAGE_EAST_MIDBAND_CLUSTER_TRANSLATION_AUDITED",
                source_routes=prior["source_routes"], exclusion_only=prior["exclusion_only"], fixed_reference=reference,
                cluster=list(CLUSTER), field_outer_m=field, forbidden_by_shape_m=spatial_failures,
                body_only_outer_m=spatial_without(("nominal", "terminal")), spatial_outer_m=spatial,
                early_cluster_outer_m=any_early, early_box_outer_m=box_early,
                spatial_and_early_cluster_outer_m=early_spatial, spatial_and_early_box_outer_m=early_box_spatial,
                late_certain_cluster_m=late_certain, joint_outer_m=joint, probes=probes,
                numeric_pad_m=EPS, new_root=False, native_initializations=0, native=0, native_physics_steps=0,
                model_calls=0, optimizer_steps=0, sampling_calls=0, acceptance=0))


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
