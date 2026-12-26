"""Check one training-only west-extension arc against full vehicle geometry."""

from copy import deepcopy
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_north_interior_left_arc as prior
import memory_weighted_south_interior_right_arc as right
from memory_weighted_chassis_oriented_circle_clearance import clearance as box_circle_gap

runner, core, occupied = prior.runner, prior.core, prior.occupied
DOC = runner.DOC.with_name("west_upper_northbound_arc2")
RUN = runner.RUN.with_name(DOC.name)


def north_arc(start, radius, offset, span, audit):
    west = right.arc(np.zeros(2), radius, offset, span, audit)
    return start + np.column_stack((west[:, 1], -west[:, 0]))


def field_boxes(lower, upper):
    # Each rectangle covers the corresponding exterior half-plane throughout
    # the reachable domain checked by this certificate.
    xlo, ylo = lower
    xhi, yhi = upper
    return {
        name: dict(kind="box", quaternion=[1., 0., 0., 0.],
                   position=[(a+c)/2, (b+d)/2, .25], size=[(c-a)/2, (d-b)/2, .25])
        for name, (a, b, c, d) in {
            "west_limit": (-30., -30., xlo, 30.),
            "east_limit": (xhi, -30., 30., 30.),
            "south_limit": (-30., -30., 30., ylo),
            "north_limit": (-30., yhi, 30., 30.),
        }.items()
    }


def certify(points, angles, radius, shapes, field, topology, envelope, heights, guard, audit):
    geometry = {row["id"]: row for row in topology["geometries"]}
    joints = {row["id"]: row for row in topology["joints"]}
    assert len(geometry) == len(envelope["rows"]) == 26
    assert max(abs(points.ravel())) < 10.
    chassis = geometry[23]
    assert chassis["type"] == 6 and not chassis["ancestor_joints"]
    assert chassis["center_body_m"] == [0., 0., 0.] and np.array_equal(chassis["axes_body"], np.eye(3))
    half = np.asarray(chassis["size_m"][:2])
    floors = {row["id"]: row["floor_m"] for row in heights["conditional_heights"]}
    pads = {i: right.tilt_pad(row, joints, heights["domain"]["tilt_deg_max"], audit)
            for i, row in geometry.items()}
    headings = (math.pi / 2 - angles)[::-1]
    circle_padding = .5 * float(angles[1] - angles[0]) * (radius + math.hypot(*half)) + .010001
    results = {}
    for name, shape in {**shapes, **field}.items():
        guard()
        full = prior.clearance_by_shape(points[::-1], headings, {name: shape}, envelope["rows"],
                                       geometry, joints, radius, guard, audit)
        if shape["kind"] == "cylinder":
            assert shape["quaternion"] == [1., 0., 0., 0.]
            center = np.array(shape["position"][:2])
            gap = min(box_circle_gap(point, yaw, half, center, shape["size"][0], audit)
                      for point, yaw in zip(points[::-1], headings, strict=True))
            full[23] = max(full[23], math.floor((gap - circle_padding)*1e8)/1e8)
        top = shape["position"][2] + shape["size"][2 if shape["kind"] == "box" else 1]
        keep = [i for i in full if name in field or floors.get(i, -math.inf) < top + .01]
        i = min(full, key=lambda i: (full[i], i))
        j = min(keep, key=lambda j: (full[j] - pads[j], j))
        results[name] = dict(full_m=full[i], full_id=i, conditional_id=j,
                             conditional_m=math.floor((full[j] - pads[j] - 1e-8)*1e8)/1e8)
    return results


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"

    def source(name):
        return core.read(core.ROOT / auth[name][role])

    atlas, topology, envelope, heights = (source(name) for name in (
        "geometry", "topology", "envelope", "height_domain"))
    assert atlas["identity"] == topology["identity"] == envelope["identity"] == heights["identity"]
    assert heights["camera_certified"] and heights["observed_domain_complete"]
    extension = source("extension")
    assert extension["extension"]["regions"][0]["count"] == 57
    turn = source("turn_shape")["shape"]
    assert turn["scene_sha256"] == atlas["identity"]["scene_sha256"]
    root = core.read(DOC / "ROOT.json")
    start, goal = (np.asarray(root[name]) for name in ("start", "goal"))
    assert root["split"] == "training_only" and root["start_yaw_rad"] == math.pi / 2
    offset = turn["rear_to_target_reference_m"]
    lateral, forward = goal - start
    radius = float((forward**2 + lateral**2 + 2*offset*forward) / (2*lateral))
    end = math.atan2(forward + offset, radius - lateral) - math.atan2(offset, radius)
    assert radius >= turn["commanded_rear_turn_radius_m"]
    assert 0. < root["critical_arc_angles_rad"][0] < root["critical_arc_angles_rad"][1] < end
    span = np.linspace(0., end, 65)
    points = north_arc(start, radius, offset, span, audit)
    np.testing.assert_allclose(points[[0, -1]], [start, goal], rtol=0., atol=1e-10)
    reference_radius = math.hypot(radius, offset)
    window = np.linspace(*root["critical_arc_angles_rad"], 65)
    critical = north_arc(start, radius, offset, window, audit)
    pad = reference_radius * float(window[1] - window[0]) / 2
    starts, goals, separations = list(auth["known_starts"]), list(auth["known_goals"]), []
    for row in auth["prior_paths"]:
        guard()
        track = prior.route(row, audit)
        starts.append(track[0])
        goals.append(row["identity"]["goal_xy"])
        gap = float(prior.distances(critical, track, guard, audit).min()) - pad
        separations.append(dict(root=row["root"], weight=row["weight"], lower_m=round(gap, 8)))
    start_gap, goal_gap = (min(math.dist(p, q) for q in records)
                            for p, records in ((start, starts), (goal, goals)))
    match = prior.match_role(root, {"integration_sha256": "pending"}, prior.eval_registry(auth), .65, audit)
    gates = dict(lineage=min(start_gap, goal_gap) >= .65,
                 route=min(item["lower_m"] for item in separations) >= .65,
                 role=not match["exact"] and not match["joint_near"])
    result = dict(state="STAGE_WEST_UPPER_NORTHBOUND_ARC2_STATIC_AUDITED", root=root["id"], gates=gates,
                  rear_radius_m=round(radius, 8), end_rotation_deg=round(math.degrees(end), 8),
                  route_separations=separations, start_gap_m=round(start_gap, 8), goal_gap_m=round(goal_gap, 8),
                  evaluation_metadata=match, geometry=None, native_initializations=0, native=0,
                  native_physics_steps=0, model_calls=0, sampling_calls=0, optimizer_steps=0, acceptance=0)
    if not all(gates.values()):
        return dict(result, static_qualified=False)

    layout = deepcopy(atlas["obstacles"])
    name = root["obstacle"]
    before = list(layout[name]["position"])
    assert len(layout) == 21 and layout[name]["kind"] == "cylinder"
    layout[name]["position"][:2] = root["obstacle_xy"]
    assert root["field_xy_m"] == {"lower": [-9., -7.], "upper": [7., 7.]}
    field = field_boxes(**root["field_xy_m"])
    clearances = certify(points, span, reference_radius, layout, field, topology, envelope, heights, guard, audit)
    solid = [{key: value} for key, value in {**layout, **field}.items()]
    gap = occupied.scalar_clearance if audit else occupied.clearance
    reference = min(gap(p, item) for p in points for item in solid) - reference_radius * end / 128
    target = min(gap(goal, item) for item in solid)
    first = right.target_return(start, math.pi/2, layout, name, False, audit)
    tail = [right.target_return(points[i], math.pi/2 - span[i], layout, name, True, audit)
            for i in (48, 52, 56, 60, 64)]
    gates.update(clearance=min(v["full_m"] for v in clearances.values()) > 0.,
                 reference=reference >= .30, target=target >= .50,
                 visibility=bool(first and 1.70 <= first["distance_m"] <= 2.70
                                 and any(hit and hit["distance_m"] <= 2.20 for hit in tail)))
    guard()
    return dict(result, static_qualified=all(gates.values()),
                geometry=dict(clearances=clearances, original_obstacle_xyz=before,
                              moved_obstacle_xyz=layout[name]["position"], first_return=first,
                              left_tail_returns=tail, reference_gap_m=round(reference, 8),
                              target_gap_m=round(target, 8)))


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role = sys.argv[1]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
