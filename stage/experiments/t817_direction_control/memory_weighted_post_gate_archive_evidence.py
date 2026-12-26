"""Assess frozen endpoint differences at matching progress in registered scenes."""

from bisect import bisect_right
from itertools import product
import math
import numpy as np

import memory_weighted_five_pair_approach_audit as previous
import memory_weighted_goal_reapproach_archive_screen as approach
import memory_weighted_north_terminal_reserve_preparation as vehicle
import memory_weighted_paired_early_box_clearance as clearance
from memory_weighted_drive_domain_stop_contract import domain_violations

driver = previous.driver
ROOT = previous.ROOT
SOURCES = (
    ("east_midband_post_then_wall_gate", "timeout"),
    ("central_east_perpendicular_boxes", "arrival"),
    ("south_west_wall_box_post", "arrival"),
)
POLICIES = ("T501", "T786")


def clearance_interval(samples, yaw, forward, shape, body, corners, audit):
    """Bound minimum clearance over linear substep pose reconstruction."""
    center = np.asarray(shape["position"])
    extent = np.asarray(shape["size"])
    perpendicular = np.array([-forward[1], forward[0]])
    normal = -shape["side"] * perpendicular
    half_width = extent[0] if shape["kind"] == "cylinder" else abs(normal) @ extent[:2]
    signed_side = (samples[:, 2:4] - center[:2]) @ normal - half_width
    lower, upper = body
    projected = signed_side + clearance.envelope_support(yaw, normal, lower, upper, audit)
    radius = float(np.linalg.norm(np.maximum(abs(lower), abs(upper)), axis=1).max())
    turn = abs(np.arctan2(np.sin(np.diff(yaw)), np.cos(np.diff(yaw))))
    padding = .5 * (abs(np.diff(signed_side)) + radius * turn)
    low = float((np.minimum(projected[1:], projected[:-1]) - padding).min())
    if shape["kind"] == "box":
        high = clearance.chassis_upper(samples, corners, center, extent, audit)
    elif audit:
        distances = []
        for row in samples:
            w, x, y, z = row[5:9]
            axis = np.asarray([x, y, z])
            for corner in corners:
                cross = 2 * np.cross(axis, corner)
                point = corner + w * cross + np.cross(axis, cross) + row[2:5] - center
                distances.append(math.hypot(max(math.hypot(*point[:2]) - extent[0], 0.),
                                            max(abs(point[2]) - extent[1], 0.)))
        high = min(distances)
    else:
        w, x, y, z = samples[:, 5:9].T
        rotation = np.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                             2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                             2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), axis=1).reshape(-1, 3, 3)
        points = samples[:, None, 2:5] + corners @ rotation.transpose(0, 2, 1) - center
        radial = np.maximum(np.hypot(points[..., 0], points[..., 1]) - extent[0], 0.)
        vertical = np.maximum(abs(points[..., 2]) - extent[1], 0.)
        high = float(np.hypot(radial, vertical).min())
    assert low <= high + 1e-9
    return [math.floor((round(low, 9) - 2e-6) * 1e6) / 1e6,
            math.ceil((round(high, 9) + 2e-6) * 1e6) / 1e6]


def measure(folder, arm, root, obstacles, body, corners, height, audit, engine, guard):
    rows, packets, _, starts, reset = previous.load_arm(folder, arm, root, guard)
    positions = np.vstack((root["start"], rows[:, 2:4]))
    offsets = np.asarray(root["goal"]) - positions
    forward = offsets[0] / math.hypot(*offsets[0])
    progress = (positions - positions[0]) @ forward
    distance = np.array([math.hypot(*delta) for delta in offsets]) if audit else np.hypot(*offsets.T)
    if audit:
        yaw = [math.atan2(2*(w*z+x*y), w*w+x*x-y*y-z*z) for w, x, y, z in rows[:, 5:9]]
    else:
        w, x, y, z = rows[:, 5:9].T
        yaw = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    yaw = np.r_[root["start_yaw_rad"], yaw]
    bearing = np.arctan2(offsets[:, 1], offsets[:, 0])
    nose = np.arctan2(np.sin(bearing - yaw), np.cos(bearing - yaw))
    first = previous.first
    round6 = previous.rounded

    def stamp(step, shape=None):
        if step is None:
            return None
        motion = positions[step] - positions[max(step - 100, 0)]
        course = (None if math.hypot(*motion) <= 1e-6 else
                  round6(math.degrees(math.remainder(bearing[step] - math.atan2(*motion[::-1]), math.tau))))
        item = dict(step=step, progress_m=round6(progress[step]), distance_m=round6(distance[step]),
                    nose_deg=round6(math.degrees(nose[step])), motion_deg=course)
        if shape is not None:
            packet = bisect_right(starts, step) - 1
            sample = starts[packet]
            item.update(ray_step=sample, ray=previous.scan([*positions[sample], yaw[sample]],
                        packets[packet], obstacles, shape, audit, engine))
        return item

    checked_steps = set()
    home, domain = np.asarray(height["reference_joint_positions"]), height["domain"]
    passages = {}
    for name, change in root["obstacles"].items():
        shape = dict(obstacles[name], side=change["side"])
        center = np.asarray(shape["position"][:2])
        along = (center - positions[0]) @ forward
        half_length = float(abs(forward) @ shape["size"][:2]) if shape["kind"] == "box" else shape["size"][0]
        enter = first(progress >= along - half_length)
        exit_ = None if enter is None else first(progress >= along + half_length, enter)
        record = dict(plane_m=[round6(along - half_length), round6(along + half_length)],
                      entered=stamp(enter, name), exited=stamp(exit_, name),
                      clearance_interval_m=None, clearance_missing_reason=None)
        if enter is None or exit_ is None:
            record["clearance_missing_reason"] = "missing_passage_boundary"
        elif not 0 < enter < exit_ or progress[0] >= along - half_length:
            record["clearance_missing_reason"] = "incomplete_upstream_segment"
        else:
            # Include the complete bracketing samples for both plane crossings.
            lower_step = max(1, enter - 1)
            for step in range(lower_step, exit_ + 1):
                if step % 128 == 0:
                    guard()
                if step not in checked_steps:
                    assert not domain_violations(rows[step-1, 2:16], list(range(7, 14)), home, domain, audit)
                    checked_steps.add(step)
            record["clearance_interval_m"] = clearance_interval(
                rows[lower_step-1:exit_], yaw[lower_step:exit_+1], forward, shape, body, corners, audit)
        passages[name] = record

    events = (approach.scalar_events if audit else approach.vector_events)(distance, .15)
    near = events["near"]
    near_events = {"departure": None, "return_to_minimum": None}
    sustained = impaired = None
    behind = None
    min_gain = None
    if near is not None:
        section = distance[near:]
        minimum = np.minimum.accumulate(section)
        departure = first(section - minimum >= .15)
        if departure is not None:
            near_events["departure"] = near + departure
            recovered = first(section <= minimum[departure], departure + 1)
            near_events["return_to_minimum"] = None if recovered is None else near + recovered
        behind = first(abs(nose) >= math.pi / 2, near)
        gains = section[:-500] - section[500:]
        min_gain = round6(gains.min()) if len(gains) else None
        complete_short = arm["outcome"] == "arrival" and len(section) <= 500
        sustained = bool(behind is None and departure is None
                         and (np.all(gains > 0.) if len(gains) else complete_short))
        impaired = bool((behind is not None and behind + 500 < len(distance)
                         and distance[behind + 500] >= distance[behind])
                        or (departure is not None and near_events["return_to_minimum"] is None))
    metre = first(distance <= 1.)
    gain = None if metre is None or metre + 500 >= len(distance) else round6(distance[metre] - distance[metre + 500])
    stamps = {key: stamp(step) for key, step in dict(events, entry_2m=first(distance <= 2.),
                            closest=int(distance.argmin()), end=len(rows), target_side_or_behind=behind).items()}
    return dict(outcome=arm["outcome"], steps=len(rows), packets=len(packets), passages=passages,
                events=stamps, near_events={key: stamp(step) for key, step in near_events.items()},
                min_near_1s_net_progress_m=min_gain, sustained_approach=sustained, impaired_approach=impaired,
                one_metre_1s_gain_m=gain), reset


def audit_pairs(auth, role, guard):
    audit = role == "audit"
    engine = None
    if not audit:
        import mujoco as engine
    lo, hi = vehicle.body_bounds(auth, role, audit)
    body = -hi, -lo
    height = driver.read(ROOT / auth["height_domain"][role])
    topology = driver.read(ROOT / auth["topology"][role])
    chassis, = [row for row in topology["geometries"] if row["name"] == "chassis_collision"]
    assert chassis["center_body_m"] == [0., 0., 0.] and chassis["ancestor_joints"] == []
    assert chassis["type"] == 6 and np.array_equal(chassis["axes_body"], np.eye(3))
    corners = np.asarray(list(product((-1, 1), repeat=3))) * chassis["size_m"]
    atlas = driver.read(ROOT / auth["geometry"][role])["obstacles"]
    results, total_steps, total_packets = [], 0, 0
    for source, expected in SOURCES:
        root = driver.read(ROOT / driver.DOC / (source + "_static") / "ROOT.json")
        assert root["split"] == "training_only"
        path = ROOT / driver.RUN / (source + "_endpoints")
        summary = driver.read(path / f"{role}_result.json")
        assert summary["root"] == root["id"] and [arm["outcome"] for arm in summary["arms"]] == [expected] * 2
        obstacles = {name: dict(shape) for name, shape in atlas.items()}
        for name, change in root["obstacles"].items():
            shape = obstacles[name]
            assert shape["kind"] == change["kind"]
            shape["position"] = [*change["xy"], shape["position"][2]]
        measurements, identities = [], []
        for weight, (folder, arm) in enumerate(zip(("main", "audit"), summary["arms"], strict=True)):
            assert arm["weight"] == weight
            measured, reset = measure(path / folder, arm, root, obstacles, body, corners, height, audit, engine, guard)
            measurements.append(measured)
            identities.append(reset)
            total_steps += measured["steps"]
            total_packets += measured["packets"]
        assert identities[0] == identities[1]
        a, b = measurements
        directional = []
        for name in root["obstacles"]:
            pa, pb = (arm["passages"][name] for arm in measurements)
            ia, ib = pa["clearance_interval_m"], pb["clearance_interval_m"]
            differences = None
            sign = None
            if ia is not None and ib is not None:
                differences = [previous.rounded(ib[0] - ia[1]), previous.rounded(ib[1] - ia[0])]
                sign = "T786" if differences[0] > 0. else "T501" if differences[1] < 0. else None
            elif pa["entered"] and pb["entered"] and expected == "timeout" and bool(pa["exited"]) != bool(pb["exited"]):
                sign = "T501" if pa["exited"] else "T786"
            directional.append(dict(obstacle=name, direction=sign, clearance_difference_interval_m=differences))
        terminal = next((label for label, better, worse in (("T501", a, b), ("T786", b, a))
                        if better["sustained_approach"] and worse["impaired_approach"]), None)
        closest = previous.rounded(a["events"]["closest"]["distance_m"] - b["events"]["closest"]["distance_m"])
        gains = [x["one_metre_1s_gain_m"] for x in measurements]
        gain = None if None in gains else previous.rounded(gains[1] - gains[0])
        results.append(dict(root=root["id"], policies=list(POLICIES), arms=measurements, obstacles=directional,
                            terminal_direction=terminal, t786_closest_advantage_m=closest, t786_one_second_advantage_m=gain,
                            dual_5cm_ranking_hint=gain is not None and min(gain, closest) >= .05))
    assert total_steps == 125546 and total_packets <= 1260
    return dict(archived_steps=total_steps, archived_packets=total_packets, pairs=results,
                directional_pair_count=sum(bool(pair["terminal_direction"] or any(
                    row["direction"] for row in pair["obstacles"])) for pair in results))
