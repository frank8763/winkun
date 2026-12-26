"""Explain the two archived side-return misses of the closed Stage cluster."""

from collections import Counter
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_midband_shifted_cluster as source
from memory_weighted_north_suffix_ray_transition import ray_box
from memory_weighted_parallel_stage_pause import pause_on_overlap


runner, core = source.runner, source.core
DOC = source.DOC.with_name("east_midband_box_miss_attribution")
RUN = source.RUN.with_name(DOC.name)
BOX = source.translation.parent.BOX


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN / role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(status["roles_deadline_epoch"]-4, audit=True)
    audit = role == "audit"
    if not audit:
        import mujoco

    root = core.read(core.ROOT / auth["root_file"])
    static = core.read(core.ROOT / auth["static"][role])
    assert static["root"] == root["id"] and not static["static_qualified"]
    assert [key for key, passed in static["gates"].items() if not passed] == ["early_box"]
    assert root["start_yaw_rad"] == 0. and root["early_probes_m"][2:] == auth["misses_m"]
    shape = core.read(core.ROOT / auth["geometry"][role])["obstacles"][BOX]
    center = np.array([*root["obstacles"][BOX]["xy"], shape["position"][2]])
    size = np.asarray(shape["size"])
    assert shape["kind"] == "box" and shape["quaternion"] == [1., 0., 0., 0.]
    epsilon = auth["distance_uncertainty_m"]
    rows = []
    for packet in static["observations"][2:4]:
        guard()
        advance = packet["progress_m"]
        origin = np.array([root["start"][0]+advance+.48, root["start"][1], .36])
        np.testing.assert_allclose(origin, packet["origin_m"], rtol=0., atol=1e-9)
        assert [row[0] for row in packet["beams"]] == list(range(len(source.ANGLES)))
        assert packet["side"][BOX] is None
        beams = []
        for beam, bearing, surface, first_range in packet["beams"]:
            angle = float(source.ANGLES[beam])
            assert bearing == round(math.degrees(angle), 8)
            direction = np.array([math.cos(angle), math.sin(angle), 0.])
            if audit:
                raw = ray_box(origin, direction, center, size)
            else:
                raw = mujoco.mju_rayGeom(center, np.eye(3).ravel(), size, origin, direction,
                                         mujoco.mjtGeom.mjGEOM_BOX)
            isolated = None if raw < 0. else round(float(raw), 8)
            eligible_angle = 15. <= bearing <= 80.
            gap = None if isolated is None else round(isolated-first_range, 8)
            if isolated is None:
                attribution = "no_box_intersection"
            elif not eligible_angle:
                attribution = "outside_side_sector"
            elif abs(isolated-2.20) <= epsilon:
                attribution = "range_edge_uncertain"
            elif isolated > 2.20:
                attribution = "outside_near_range"
            elif surface == BOX:
                assert abs(gap) <= epsilon
                attribution = "box_first"
            else:
                assert surface != "RANGE_LIMIT" and gap >= -epsilon
                attribution = "nearer_surface" if gap > epsilon else "first_order_uncertain"
            beams.append(dict(beam=beam, bearing_deg=bearing, box_intersection_m=isolated,
                              full_first_surface=surface, full_first_m=first_range,
                              box_behind_first_m=gap, attribution=attribution))
        counts = Counter(row["attribution"] for row in beams)
        assert not counts["box_first"]
        rows.append(dict(progress_m=advance, origin_m=packet["origin_m"], counts=dict(sorted(counts.items())),
                         eligible_occluders=dict(sorted(Counter(row["full_first_surface"] for row in beams
                                                    if row["attribution"] == "nearer_surface").items())),
                         beams=beams))
    assert [row["progress_m"] for row in rows] == auth["misses_m"]
    assert sum(len(row["beams"]) for row in rows) == auth["max_rays_per_role"] == 96
    first_two = [dict(progress_m=row["progress_m"], archived_box_first=row["side"][BOX])
                 for row in static["observations"][:2]]
    assert all(row["archived_box_first"] is not None for row in first_two)
    guard()
    return dict(state="STAGE_EAST_MIDBAND_BOX_MISS_ATTRIBUTION_AUDITED",
                root=root["id"], root_closed=True, first_two_archived=first_two,
                distance_uncertainty_m=epsilon, packets=rows, geometry_rays=96,
                native_initializations=0, native=0, native_physics_steps=0, model_calls=0,
                optimizer_steps=0, sampling_calls=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
