"""Certify the relative geometry of a straight entrance between two short boxes."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_north_terminal_reserve_preparation as bounds
from memory_weighted_north_suffix_ray_transition import ANGLES, ray_row
from memory_weighted_parallel_stage_pause import pause_on_overlap
from memory_weighted_southwest_eastbound_terminal_space import lower, scalar_gap, vector_gaps

runner, core = bounds.runner, bounds.core
DOC = runner.DOC.with_name("parallel_short_box_entry_space")
RUN = runner.RUN.with_name(DOC.name)
BOXES = ("real_rect_obs_4", "real_rect_obs_5")
SPAN = 3.70
PROBES = (0., .15, .30, .45, 1.75, 2.05)
LAST_REQUIRED_ORIGIN = .48 + PROBES[2]
PAD = 2e-6


def upper_inner(value):
    return math.floor((value - PAD) * 1e6) / 1e6


def lower_inner(value):
    return math.ceil((value + PAD) * 1e6) / 1e6


def opening_side(side, geom_ids, body_lo, body_hi, face_cap, audit):
    lateral = body_hi[:, 1] if side == 1 else -body_lo[:, 1]
    limiter = int(lateral.argmax())
    # At any feasible downstream face, the limiting swept rectangle covers
    # that x and the path center. Moving its inner wall inward would intersect it.
    assert body_lo[limiter, 0] < LAST_REQUIRED_ORIGIN < face_cap < body_hi[limiter, 0] + SPAN
    assert body_lo[limiter, 1] <= 0. <= body_hi[limiter, 1]
    beams = [(i, side * float(a)) for i, a in enumerate(ANGLES) if 15. <= side * math.degrees(float(a)) <= 80.]
    if audit:
        projections = [(i, math.cos(a) / math.sin(a), 2.20 * math.sin(a)) for i, a in beams]
        i, slope, reach = min(projections, key=lambda row: row[1])
        assert reach == max(v[2] for v in projections)
    else:
        i, angle = max(beams, key=lambda row: row[1])
        slope, reach = 1. / math.tan(angle), 2.20 * math.sin(angle)
    slope_safe = math.ceil(slope * 1e9) / 1e9
    h_min = lower_inner(max(float(lateral[limiter]), .30))
    h_max = upper_inner(min(reach, (upper_inner(face_cap) - LAST_REQUIRED_ORIGIN - PAD) / slope_safe))
    return dict(limiting_geom=geom_ids[limiter], outermost_sector_beam=i,
                sector_beams=[i for i, _ in beams], lateral_extent_m=round(float(lateral[limiter]), 9),
                distance_cap_m=round(reach, 9), cot_upper=slope_safe, inner_h_m=[h_min, h_max])


def verify_point(shapes, ids, lo, hi, guard, audit):
    engine = None
    if not audit:
        import mujoco as engine
    xy = np.column_stack((PROBES, np.zeros(6)))
    frames = dict(poses=np.column_stack((xy, np.zeros(6))), states=np.zeros((6, 120)), actions=np.zeros((6, 2)))
    packets = []
    for i, advance in enumerate(PROBES):
        guard()
        rows = [ray_row(frames, i, j, shapes, audit, engine) for j in range(48)]
        first = {}
        for name, side in zip(BOXES, (1, -1), strict=True):
            hits = [(row["predicted_m"], row["ray"]) for row in rows if row["predicted_surface"] == name
                    and 15. <= side * row["relative_bearing_deg"] <= 80. and row["predicted_m"] <= 2.20]
            first[name] = min(hits) if hits else None
        packets.append(dict(progress_m=advance, first=first, origin_m=rows[0]["origin_m"],
                            rays=[[r["ray"], r["predicted_surface"], r["predicted_m"]] for r in rows]))
    clearances = {}
    for zone, (starts, ends) in dict(nominal=(lo, hi+[SPAN, 0.]),
                                      terminal=(lo+[SPAN-1.30, -.18], hi+[SPAN+1., .18])).items():
        clearances[zone] = {}
        for name, shape in shapes.items():
            gaps = ([scalar_gap(a, b, name, shape) for a, b in zip(starts, ends, strict=True)]
                    if audit else vector_gaps(starts, ends, shape))
            clearances[zone][name] = [[g, lower(v)] for g, v in zip(ids, gaps, strict=True)]
    ref = np.array([0., 0.])
    end = np.array([SPAN, 0.])
    geometric = {}
    for name, shape in shapes.items():
        geometric[name] = {}
        for label, a, b in (("reference", ref, end+[1., 0.]), ("goal", end, end)):
            dist = scalar_gap(a, b, name, shape) if audit else vector_gaps(a[None], b[None], shape)[0]
            geometric[name][label] = lower(dist)
    early = all(packets[0]["first"][name] and sum(p["first"][name] is not None for p in packets[:4]) >= 3
                for name in BOXES)
    late = all(p["first"][name] is None for name in BOXES for p in packets[4:])
    gap = min(v for zone in clearances.values() for geom in zone.values() for _, v in geom)
    passed = bool(early and late and gap > 0. and all(v["reference"] >= .30 and v["goal"] >= .50
                                                        for v in geometric.values()))
    return dict(packets=packets, clearances_m=clearances, min_clearance_m=gap, reference_m=geometric,
                early=bool(early), late=late, passed=passed)


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN / role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(status["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    old = core.read(core.ROOT / auth["relative_template"])
    assert old["start_yaw_rad"] == 0. and math.isclose(math.dist(old["start"], old["goal"]), SPAN)
    assert list(PROBES) == old["early_probes_m"] + old["release_probes_m"]
    assert [old[k] for k in ("terminal_approach_m", "beyond_goal_m", "terminal_lateral_halfwidth_m")] == [1.30, 1., .18]
    atlas = core.read(core.ROOT / auth["geometry"][role])["obstacles"]
    west_lo, west_hi = bounds.body_bounds(auth, role, audit)
    lo, hi = -west_hi, -west_lo
    ids = [r["id"] for r in core.read(core.ROOT / auth["envelope"][role])["rows"]]
    assert len(atlas) == 21 and len(ids) == 26 and len(ANGLES) == 48
    face_cap = SPAN - 1.30 + float(lo[:, 0].min())
    for name in BOXES:
        shape = atlas[name]
        assert shape["kind"] == "box" and shape["quaternion"] == [1., 0., 0., 0.]
        assert abs(shape["position"][2] - .36) < shape["size"][2]
        assert face_cap - 2*shape["size"][0] < .48 and face_cap < .48 + PROBES[4]
    guard()
    sides = {name: opening_side(side, ids, lo, hi, face_cap, audit) for name, side in zip(BOXES, (1,-1), strict=True)}
    min_h = max(s["inner_h_m"][0] for s in sides.values())
    max_h = min(s["inner_h_m"][1] for s in sides.values())
    witness = None
    if min_h < max_h:
        h = round((min_h + max_h) / 2, 3)
        face_min = lower_inner(max(LAST_REQUIRED_ORIGIN + h * s["cot_upper"] for s in sides.values()))
        face_max = upper_inner(face_cap)
        face = round((face_min + face_max) / 2, 3)
        if min_h <= h <= max_h and face_min <= face <= face_max:
            shapes = {}
            for name, side in zip(BOXES, (1,-1), strict=True):
                shape = atlas[name]
                cx = face - shape["size"][0]
                cy = side * (h + shape["size"][1])
                shapes[name] = dict(shape, position=[cx, cy, shape["position"][2]])
            witness = verify_point(shapes, ids, lo, hi, guard, audit)
            witness.update(h_m=h, clear_opening_m=2*h, face_m=face, face_inner_m=[face_min, face_max],
                           longitudinal_clearance_m=lower(face_cap-face), shapes=shapes)
    guard()
    return dict(state="STAGE_PARALLEL_SHORT_BOX_LOCAL_DOMAIN_AUDITED", sides=sides,
                downstream_face_upper_m=upper_inner(face_cap), third_origin_m=LAST_REQUIRED_ORIGIN,
                limiting_rear_geom=ids[int(lo[:, 0].argmin())], side_common_inner_h_m=[min_h, max_h],
                witness=witness, local_witness_pass=bool(witness and witness["passed"] and witness["longitudinal_clearance_m"] > 0),
                new_root=False, native_initializations=0, native=0, native_physics_steps=0,
                model_calls=0, optimizer_steps=0, sampling_calls=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN / f"{role}_result.json", solve(auth, role))
