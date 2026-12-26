"""Check one proposed shallow oblique corridor without opening a simulator."""

import math
from pathlib import Path

import numpy as np

import memory_weighted_north_rank11_offline_coverage as coverage
from memory_weighted_north_suffix_ray_transition import ray_row


cycle, reference = coverage.cycle, coverage.reference
GOAL = np.array([2.15, 6.775])
YAW = math.radians(174.5)
FORWARD = np.array([math.cos(YAW), math.sin(YAW)])
LEFT = np.array([-FORWARD[1], FORWARD[0]])
START = GOAL - 2.9 * FORWARD
FIELD = np.array([[-9., -7.], [7., 9.]])
POSTS = {"real_circle_obs_4": (1.12, 1.74),
         "real_circle_obs_5": (3.00, -1.75),
         "real_circle_obs_6": (3.40, 1.75)}


def sections(begin, end):
    count = math.ceil((end - begin) / .01)
    points = START + np.linspace(begin, end, count + 1)[:, None] * FORWARD
    return np.minimum(points[:-1], points[1:]), np.maximum(points[:-1], points[1:])


def summarize(role):
    audit = role == "audit"
    index, boxes = cycle.load_coverage(coverage.RUN, role, coverage.guard)
    assert index["source_routes"] == 94 and len(boxes) == 20816
    _, _, roots = coverage.local_coverage(role)
    canonical = coverage.grid.canonical_distance
    route = {}
    for name, interval in (("early", (.15, 1.60)), ("late", (1.60, 2.25))):
        lo, hi = sections(*interval)
        result = min((canonical(a - .125, b + .125, boxes, audit) for a, b in zip(lo, hi, strict=True)),
                     key=lambda row: (row["margin_m"], row["box_index"]))
        position = int(np.searchsorted(index["coverage"]["group_offsets"], result["box_index"], side="right")) - 1
        result["source"] = index["route_index"][position]["path"]
        route[name] = result
    for key, point in (("start", START), ("goal", GOAL)):
        route[key] = canonical(point - .125, point + .125, np.asarray(index[key + "_identity_boxes"]), audit)
    assert all(row["margin_m"] >= .65 for row in route.values())
    assert all(max(math.dist(START, root["start"]), math.dist(GOAL, root["goal"])) > .65 for root in roots)
    reverse = []
    for root in roots:
        vals = []
        for p, k in ((START, "goal"), (GOAL, "start")):
            point = root[k]
            vals.append(canonical(p - .125, p + .125, np.asarray([[point, point]]), audit)["margin_m"])
        if max(vals) < .65:
            reverse.append(root["id"])
    assert not reverse
    auth = cycle.read(coverage.qualification.BASE / "AUTHORIZATION.json")
    evaluation = cycle.ROOT / auth["evaluation_ids"]
    assert cycle.file_sha(evaluation) == auth["inputs_sha256"][auth["evaluation_ids"]]
    jobs = cycle.read(evaluation)["jobs"]
    match = reference.geometry.cluster.roles.match_role(
        dict(id="candidate_north_oblique_three_staggered_posts", start=START, goal=GOAL),
        {"integration_sha256": "pending"}, jobs, .65, audit)
    assert not match["exact"] and not match["joint_near"]

    obstacles, ids, lower, upper = coverage.geometry_sources(role)
    assert len(obstacles) == 21 and len(ids) == 26
    moves = {}
    for name, (progress, lateral) in POSTS.items():
        shape = obstacles[name]
        xy = START + progress * FORWARD + lateral * LEFT
        assert shape["kind"] == "cylinder" and shape["size"][0] < .23
        obstacles[name] = dict(shape, position=[*xy.tolist(), shape["position"][2]])
        moves[name] = xy.tolist()
    obstacle_gaps = {}
    for name in POSTS:
        shape = obstacles[name]
        xy = np.asarray(shape["position"][:2])
        solid = min(reference.geometry.cluster.solid_gap(shape, other, audit)
                    for other_name, other in obstacles.items() if other_name != name)
        wall = min((xy - FIELD[0]).min(), (FIELD[1] - xy).min()) - shape["size"][0]
        obstacle_gaps[name] = [coverage.grid.lower(solid), coverage.grid.lower(wall)]
    assert min(min(gaps) for gaps in obstacle_gaps.values()) > 0.

    rotation = np.stack((FORWARD, LEFT))
    center, extent = (lower + upper) / 2 @ rotation, (upper - lower) / 2 @ abs(rotation)
    body_lo, body_hi = center - extent, center + extent
    geometry = reference.geometry.vehicle.straight.geometry
    sweeps = {}
    for name, interval, lateral in (("nominal", (0., 2.9), 0.), ("terminal", (1.60, 4.40), .18)):
        lo, hi = sections(*interval)
        pad = .125 + lateral * abs(LEFT)
        low = (lo[:, None, :] + body_lo - pad).reshape(-1, 2)
        high = (hi[:, None, :] + body_hi + pad).reshape(-1, 2)
        if audit:
            nearest = min((geometry.scalar_gap(a, b, key, shape), key) for key, shape in obstacles.items()
                          for a, b in zip(low, high, strict=True))
        else:
            nearest = min((float(geometry.vector_gaps(low, high, shape).min()), key)
                          for key, shape in obstacles.items())
        sweeps[name] = dict(body_gap_m=coverage.grid.lower(nearest[0]), witness=nearest[1],
                            field_m=coverage.grid.lower(min((low - FIELD[0]).min(), (FIELD[1] - high).min())))
    assert all(row["body_gap_m"] > 0. and row["field_m"] >= .30 for row in sweeps.values())

    lo, hi = sections(0., 4.40)
    obstacle_dist = reference.geometry.vehicle.straight.gap
    reference_gap = obstacle_dist(lo, hi, obstacles, audit)
    target_gap = obstacle_dist(GOAL[None], GOAL[None], obstacles, audit)
    assert reference_gap >= .30 and target_gap >= .50
    probes = np.array([0., .15, .30, .45, 1.50, 1.65])
    frames = dict(poses=np.column_stack((START + probes[:, None] * FORWARD, np.full(len(probes), YAW))),
                  states=np.zeros((len(probes), 120)), actions=np.zeros((len(probes), 2)))
    returns = []
    for i, progress in enumerate(probes):
        rays = [ray_row(frames, i, ray, obstacles, True, None) for ray in range(48)]
        returns.append(dict(progress_m=float(progress), hits={
            name: min(((row["predicted_m"], row["ray"]) for row in rays
                       if row["predicted_surface"] == name and row["predicted_m"] <= 2.20 and
                       15. <= math.copysign(1., lateral) * row["relative_bearing_deg"] <= 80.), default=None)
            for name, (_, lateral) in POSTS.items()}))
    early, *late = POSTS
    assert returns[0]["hits"][early] and sum(bool(row["hits"][early]) for row in returns[:4]) >= 3
    assert all(not returns[0]["hits"][name] and all(row["hits"][name] for row in returns[4:]) for name in late)
    return dict(state="READ_ONLY_NOMINATION", candidate_id="candidate_north_oblique_three_staggered_posts",
                start=START.tolist(), goal=GOAL.tolist(), yaw_deg=174.5, field=FIELD.tolist(),
                moved_cylinders_xy_m=moves, move_geometry_gaps_m=obstacle_gaps, route=route, sweeps=sweeps,
                reference_m=reference_gap, target_m=target_gap, reverse_matches=reverse, evaluation=match,
                early_late_lidar=returns, source_index_sha256=index["coverage"]["sha256"],
                geometry_pairs_per_sweep=26 * 21, native_initializations=0, native_physics_steps=0,
                actor_calls=0, registered=False)


if __name__ == "__main__":
    cycle.quiet()
    main, audit = (summarize(role) for role in ("main", "audit"))
    assert main == audit
    path = coverage.DOC / "CANDIDATE_PROPOSAL.json"
    assert not path.exists()
    cycle.write(path, main)
    print(main["route"], main["sweeps"], main["reference_m"], main["target_m"])
