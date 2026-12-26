"""Qualify the one locked offset-grid source before any native initialization."""

import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_after_southeast_offset_timeouts as screen
import memory_weighted_offset_region_grid as grid
import memory_weighted_east_inner_staggered_posts_static as geometry_source
import memory_weighted_next_root_round as cycle
from memory_weighted_north_suffix_ray_transition import ANGLES, ray_row
from memory_weighted_south_interior_right_arc import tilt_pad


NAME = "south_inner_terminal_wall"
ENTRY = Path(__file__).resolve()
DOC, RUN = cycle.DOC / (NAME + "_static"), cycle.RUN / (NAME + "_static")
ROOT_FILE = DOC / "ROOT.json"
geometry = geometry_source.geometry


def layout(root, atlas):
    obstacles = atlas["obstacles"]
    assert len(obstacles) == 21
    for name, spec in root["obstacles"].items():
        old = obstacles[name]
        assert old["kind"] == spec["kind"] and old["quaternion"] == [1., 0., 0., 0.]
        obstacles[name] = dict(old, position=[*spec["xy"], old["position"][2]])
    return obstacles


def observations(root, obstacles, guard, audit):
    engine = None
    if not audit:
        import mujoco as engine
    probes = root["early_probes_m"] + root["late_probes_m"]
    yaw = root["start_yaw_rad"]
    direction = np.asarray(grid.DIRECTIONS[root["direction"]])
    points = np.asarray(root["start"]) + np.asarray(probes)[:, None] * direction
    rays_input = dict(poses=np.column_stack((points, np.full(len(probes), yaw))),
                      states=np.zeros((len(probes), 120)), actions=np.zeros((len(probes), 2)))
    assert len(ANGLES) == 48
    packets = []
    for i, progress in enumerate(probes):
        guard()
        rays = [ray_row(rays_input, i, number, obstacles, audit, engine) for number in range(48)]
        first = {}
        for name in root["early_surfaces"] + root["late_surfaces"]:
            side = root["obstacles"][name]["side"]
            first[name] = min(((r["predicted_m"], r["ray"]) for r in rays
                               if r["predicted_surface"] == name and r["predicted_m"] <= 2.20
                               and 15. <= side*r["relative_bearing_deg"] <= 80.), default=None)
        packets.append(dict(progress_m=progress, origin_m=rays[0]["origin_m"], first=first,
                            beams=[[r["ray"], r["relative_bearing_deg"], r["predicted_surface"],
                                    r["predicted_m"]] for r in rays]))
    return packets


def solve(auth, role):
    guard = cycle.worker_guard(RUN, auth, role)
    audit = role == "audit"
    (RUN / role).mkdir()
    root = cycle.read(ROOT_FILE)
    assert root["split"] == "training_only"
    direction_index = root["direction"]
    direction = np.asarray(grid.DIRECTIONS[direction_index])
    assert root["start_yaw_rad"] == (0., math.pi / 2, math.pi, -math.pi / 2)[direction_index]
    start, goal = (np.asarray(root[k]) for k in ("start", "goal"))
    index, boxes = cycle.load_coverage(screen.RUN, role, guard)
    ranked = cycle.read(screen.RUN / f"{role}_result.json")["admitted"]
    cell = ranked[root["region_rank"] - 1]
    assert cell["direction"] == direction_index
    assert (cell["start_center"], cell["goal_center"]) == (root["start"], root["goal"])
    np.testing.assert_allclose(goal-start, cell["span_m"]*direction, rtol=0., atol=1e-12)
    fields = cycle.read(grid.FIELD)["existing_field_boxes"]
    assert fields[cell["field_index"]] == [root["field_xy_m"]["lower"], root["field_xy_m"]["upper"]]
    atlas, topology, envelope, height = (cycle.read(cycle.ROOT / auth[k][role])
        for k in ("geometry", "topology", "envelope", "height_domain"))
    assert atlas["identity"] == topology["identity"] == envelope["identity"] == height["identity"]
    assert height["observed_domain_complete"]
    obstacles = layout(root, atlas)
    shape_map = {shape["id"]: shape for shape in topology["geometries"]}
    joints = {joint["id"]: joint for joint in topology["joints"]}
    ids = [row["id"] for row in envelope["rows"]]
    assert len(ids) == len(shape_map) == 26 and set(ids) == set(shape_map)
    pads = np.asarray([tilt_pad(shape_map[i], joints, height["domain"]["tilt_deg_max"], audit)
                       for i in ids])[:, None]
    local_lo = np.asarray([row["lower_m"] for row in envelope["rows"]]) - pads
    local_hi = np.asarray([row["upper_m"] for row in envelope["rows"]]) + pads
    body_lo, body_hi = grid.rotate_bounds(local_lo, local_hi, direction_index)
    terminal = goal - root["terminal_approach_m"] * direction
    beyond = goal + root["beyond_goal_m"] * direction
    lateral = np.abs(direction[::-1]) * root["terminal_lateral_halfwidth_m"]
    sweeps = dict(nominal=(body_lo+np.minimum(start, goal), body_hi+np.maximum(start, goal)),
                  terminal=(body_lo+np.minimum(terminal, beyond)-lateral,
                            body_hi+np.maximum(terminal, beyond)+lateral))
    gaps = {k: geometry.vehicle.geometry_gaps(*limits, obstacles, ids, guard, audit)
            for k, limits in sweeps.items()}
    minima = {k: min((distance, name, geom) for name, row in values.items() for geom, distance in row.items())
              for k, values in gaps.items()}
    lower, upper = (np.asarray(root["field_xy_m"][k]) for k in ("lower", "upper"))
    field = geometry.lower(min(min((lo-lower).min(), (upper-hi).min()) for lo,hi in sweeps.values()))
    gap = geometry.vehicle.straight.gap
    margins = dict(field=field, reference=gap(np.minimum(start, beyond)[None],
                   np.maximum(start, beyond)[None], obstacles, audit),
                   target=gap(goal[None], goal[None], obstacles, audit))
    distance = grid.canonical_distance
    for k, point in (("start", start), ("goal", goal)):
        margins[k] = distance(point, point, np.asarray(index[k+"_identity_boxes"]), audit)["margin_m"]
    segments = dict(early=(start + .15*direction, terminal),
                    late=(terminal, goal - .65*direction), full=(start, goal))
    witnesses = {}
    for name, (lo, hi) in segments.items():
        witness = distance(np.minimum(lo, hi), np.maximum(lo, hi), boxes, audit)
        box = witness["box_index"]
        track = int(np.searchsorted(index["coverage"]["group_offsets"], box, side="right")) - 1
        witnesses[name] = dict(witness, route=index["route_index"][track], coverage_m=boxes[box].tolist())
    sep = {}
    for name in root["obstacles"]:
        guard()
        shape = obstacles[name]
        center = np.asarray(shape["position"][:2])
        extent = np.asarray(shape["size"][:2] if shape["kind"] == "box" else [shape["size"][0]]*2)
        sep[name] = dict(field_m=geometry.lower(min((center-extent-lower).min(), (upper-center-extent).min())),
            other_m=geometry.lower(min(geometry.cluster.solid_gap(shape, other, audit)
                                  for key, other in obstacles.items() if name != key)))
    closed = screen.closed_roots()
    identifiers = ("id", "family", "parent_reset", "goal_lineage", "seed")
    neighbors = [other["id"] for other in closed if any(root[k] == other.get(k) for k in identifiers)
                 or max(math.dist(start, other["start"]), math.dist(goal, other["goal"])) <= .65
                 or max(math.dist(start, other["goal"]), math.dist(goal, other["start"])) <= .65]
    jobs = cycle.read(cycle.ROOT / auth["evaluation_ids"])["jobs"]
    match = geometry.cluster.roles.match_role(root, {"integration_sha256": "pending_zero_step"}, jobs, .65, audit)
    packets = observations(root, obstacles, guard, audit)
    echoes = [packet["first"] for packet in packets]
    gates = dict(route=min(witnesses[k]["margin_m"] for k in ("early", "late")) >= .65,
        endpoint_separation=min(margins["start"], margins["goal"]) >= .65,
        training_identity=not neighbors, evaluation_identity=not match["exact"] and not match["joint_near"],
        full_body=min(value[0] for value in minima.values()) > 0., field=field >= .30,
        reference=margins["reference"] >= .30, target=margins["target"] >= .50,
        obstacle_separation=all(min(value.values()) > 0. for value in sep.values()),
        early_obstacle_visibility=all(echoes[0][n] is not None and sum(e[n] is not None for e in echoes[:4]) >= 3
                               for n in root["early_surfaces"]),
        late_obstacle_visibility=all(echoes[0][n] is None and all(e[n] is not None for e in echoes[4:])
                              for n in root["late_surfaces"]))
    guard()
    return dict(state="STAGE_SOUTH_INNER_TERMINAL_WALL_STATIC_AUDITED", root=root["id"], gates=gates,
                static_qualified=all(gates.values()), margins_m=margins, minimum_body_m=minima,
                per_geometry_m=gaps, route_witnesses=witnesses, obstacle_separation=sep,
                closed_matches=neighbors, evaluation_match=match, packets=packets, selected_region=cell,
                route_count=index["source_routes"], coverage_boxes=len(boxes), native_initializations=0,
                native=0, native_physics_steps=0, model_calls=0, optimizer_steps=0, sampling_calls=0, acceptance=0)


def register():
    cycle.verified_close(screen.DOC)
    resume = screen.DOC / "TRANSPORT_RESUME_LAUNCH.json"
    if resume.exists():
        assert cycle.exited(cycle.read(resume))["Result"] == "success"
        cycle.verified_index(screen.DOC, [resume])
    geometry_auth = screen.static.DOC / "AUTHORIZATION.json"
    source = cycle.read(geometry_auth)
    keys = ("geometry", "topology", "envelope", "height_domain", "evaluation_ids")
    config = {key: source[key] for key in keys}
    results = [screen.RUN / f"{role}_result.json" for role in ("main", "audit")]
    inputs = cycle.coverage_inputs(screen.DOC, screen.RUN)
    if resume.exists():
        inputs.add(resume)
    inputs.update({ROOT_FILE, geometry_auth, grid.FIELD, screen.DOC / "LITERATURE.md",
                   screen.DOC / "AUTHORIZATION.json", *cycle.verified_index(screen.DOC, results)})
    geometry_paths = {config["evaluation_ids"]}
    for key in keys[:-1]:
        geometry_paths.update(config[key].values())
    for path in geometry_paths:
        assert cycle.file_sha(cycle.ROOT / path) == source["inputs_sha256"][path]
        inputs.add(cycle.ROOT / path)
    coverage_source = cycle.read(screen.DOC / "AUTHORIZATION.json")
    for path, digest in coverage_source["inputs_sha256"].items():
        if path.endswith(("/ROOT.json", "CLOSED_ROOTS.json", "CLOSED_ROOT.json")):
            assert cycle.file_sha(cycle.ROOT / path) == digest
            inputs.add(cycle.ROOT / path)
    cycle.register(DOC, RUN, ENTRY, "stage-memory-weighted-south-inner-terminal-wall-static", config, inputs)


def findings(result, status):
    title = "# 南内带单侧末段墙的静态资格\n\n"
    if result is None:
        return title + "科学块未完成，保留原始记录。 [执行](EXECUTION.json)\n"
    status["qualification_state"] = "STATIC_PASS_PENDING_ZERO_STEP" if result["static_qualified"] else "CLOSED_STATIC_FAILURE"
    if not result["static_qualified"]:
        cycle.write(DOC / "CLOSED_ROOT.json", dict(root=cycle.read(ROOT_FILE),
                    state="CLOSED_STATIC_FAILURE", failed=[k for k,v in result["gates"].items() if not v]))
    m, b, w = (result[k] for k in ("margins_m", "minimum_body_m", "route_witnesses"))
    table = ["| 静态门 | 结果 |", "| --- | --- |"]
    table += [f"| {k} | {'通过' if v else '失败'} |" for k,v in result["gates"].items()]
    return (title + f"通过 {sum(result['gates'].values())}/{len(result['gates'])} 门。"
            f"早晚段与既有覆盖距离 {w['early']['margin_m']:.6f}／{w['late']['margin_m']:.6f} 米，"
            f"起终点分离 {m['start']:.6f}／{m['goal']:.6f} 米。"
            f"名义与末段全车净空下界 {b['nominal'][0]:.9f}／{b['terminal'][0]:.9f} 米，"
            f"场界 {m['field']:.6f} 米，参考段 {m['reference']:.6f} 米，目标 {m['target']:.6f} 米。"
            "独立冷审结果逐字节一致。零原生、物理、前向或学习。 [执行](EXECUTION.json)\n\n"
            + "\n".join(table) + "\n")


if __name__ == "__main__":
    role, = sys.argv[1:]
    with patch.object(cycle, "READBACK", screen.screen.volume.ENTRY):
        if role == "register":
            register()
        elif role == "close":
            cycle.close(DOC, RUN, ENTRY, findings)
        elif role == "recover_backup":
            cycle.archive(DOC, RUN, ENTRY, recovery=True)
        else:
            cycle.run_worker(DOC, RUN, ENTRY, role, solve)
