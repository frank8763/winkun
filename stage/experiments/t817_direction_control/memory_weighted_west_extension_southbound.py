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
import memory_weighted_west_extension_northbound as north

runner, core, occupied = prior.runner, prior.core, prior.occupied
DOC = runner.DOC.with_name("west_extension_southbound")
RUN = runner.RUN.with_name(DOC.name)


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
    assert root["split"] == "training_only" and root["start_yaw_rad"] == -math.pi / 2
    offset = turn["rear_to_target_reference_m"]
    lateral, forward = start - goal
    radius = float((forward**2 + lateral**2 + 2*offset*forward) / (2*lateral))
    end = math.atan2(forward + offset, radius - lateral) - math.atan2(offset, radius)
    assert radius >= turn["commanded_rear_turn_radius_m"]
    assert 0. < root["critical_arc_angles_rad"][0] < root["critical_arc_angles_rad"][1] < end
    span = np.linspace(0., end, 65)
    points = -north.north_arc(-start, radius, offset, span, audit)
    np.testing.assert_allclose(points[[0, -1]], [start, goal], rtol=0., atol=1e-10)
    reference_radius = math.hypot(radius, offset)
    window = np.linspace(*root["critical_arc_angles_rad"], 65)
    critical = -north.north_arc(-start, radius, offset, window, audit)
    pad = reference_radius * float(window[1] - window[0]) / 2
    starts, goals, separations = list(auth["known_starts"]), list(auth["known_goals"]), []
    for row in auth["prior_paths"]:
        guard()
        track = prior.route(row, audit)
        starts.append(track[0])
        goals.append(row["identity"]["goal_xy"])
        gap = float(prior.distances(critical, track, guard, audit).min()) - pad
        separations.append(dict(root=row["root"], weight=row["weight"], lower_m=round(gap, 8)))
    closed = core.read(core.ROOT / auth["closed_root"])
    a, b = (np.asarray(closed[key]) for key in ("start", "goal"))
    x, y = b - a
    old_radius = float((y*y + x*x + 2*offset*y) / (2*x))
    old_end = math.atan2(y + offset, old_radius - x) - math.atan2(offset, old_radius)
    old_span = np.linspace(0., old_end, 65)
    old_arc = north.north_arc(a, old_radius, offset, old_span, audit)
    np.testing.assert_allclose(old_arc[[0, -1]], [a, b], rtol=0., atol=1e-10)
    old_pad = math.hypot(old_radius, offset) * old_end / 128
    closed_gap = float(prior.distances(critical, old_arc, guard, audit).min()) - pad - old_pad
    start_gap, goal_gap = (min(math.dist(p, q) for q in records)
                            for p, records in ((start, starts), (goal, goals)))
    match = prior.match_role(root, {"integration_sha256": "pending"}, prior.eval_registry(auth), .65, audit)
    gates = dict(lineage=min(start_gap, goal_gap) >= .65,
                 route=min(item["lower_m"] for item in separations) >= .65,
                 closed_arc=closed_gap >= .65,
                 role=not match["exact"] and not match["joint_near"])
    result = dict(state="STAGE_WEST_EXTENSION_SOUTHBOUND_STATIC_AUDITED", root=root["id"], gates=gates,
                  rear_radius_m=round(radius, 8), end_rotation_deg=round(math.degrees(end), 8),
                  route_separations=separations, closed_arc_gap_m=round(closed_gap, 8), start_gap_m=round(start_gap, 8), goal_gap_m=round(goal_gap, 8),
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
    field = north.field_boxes(**root["field_xy_m"])
    mirrored = {key: dict(shape, position=[-shape["position"][0], -shape["position"][1], shape["position"][2]])
                for key, shape in layout.items()}
    mirrored_field = north.field_boxes([-7., -7.], [9., 7.])
    reflected_clearances = north.certify(-points, span, reference_radius, mirrored, mirrored_field,
                                         topology, envelope, heights, guard, audit)
    boundary_names = dict(west_limit="east_limit", east_limit="west_limit",
                          south_limit="north_limit", north_limit="south_limit")
    clearances = {boundary_names.get(key, key): value for key, value in reflected_clearances.items()}
    solid = [{key: value} for key, value in {**layout, **field}.items()]
    gap = occupied.scalar_clearance if audit else occupied.clearance
    reference = min(gap(p, item) for p in points for item in solid) - reference_radius * end / 128
    target = min(gap(goal, item) for item in solid)
    first = right.target_return(start, -math.pi/2, layout, name, False, audit)
    tail = [right.target_return(points[i], -math.pi/2 - span[i], layout, name, True, audit)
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
