"""Qualify the one locked west-inner source before any native initialization."""

import math
from pathlib import Path
import sys

import numpy as np

import memory_weighted_after_staggered_timeouts as coverage
import memory_weighted_east_inner_staggered_posts_static as geometry_source
import memory_weighted_next_root_round as cycle
from memory_weighted_north_suffix_ray_transition import ANGLES, ray_row
from memory_weighted_south_interior_right_arc import tilt_pad


NAME = "west_inner_westbound_terminal_post_gate"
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
    x, y = root["start"]
    rays_input = dict(poses=np.column_stack((x-np.asarray(probes), np.full(len(probes), y),
                                            np.full(len(probes), root["start_yaw_rad"]))),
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
    assert root["split"] == "training_only" and root["start_yaw_rad"] == math.pi
    start, goal = (np.asarray(root[k]) for k in ("start", "goal"))
    index, boxes = cycle.load_coverage(coverage.RUN, role, guard)
    cell = index["admitted"][0]
    assert cell["direction"] == 2 and (cell["start_center"], cell["goal_center"]) == (root["start"], root["goal"])
    assert start[1] == goal[1] and math.isclose(start[0]-goal[0], cell["span_m"])
    fields = cycle.read(cycle.ROOT / auth["field_contract"])["existing_field_boxes"]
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
    body_lo = -np.asarray([row["upper_m"] for row in envelope["rows"]]) - pads
    body_hi = -np.asarray([row["lower_m"] for row in envelope["rows"]]) + pads
    terminal = goal + [root["terminal_approach_m"], 0.]
    beyond = goal - [root["beyond_goal_m"], 0.]
    lateral = np.array([0., root["terminal_lateral_halfwidth_m"]])
    sweeps = dict(nominal=(body_lo+goal, body_hi+start),
                  terminal=(body_lo+beyond-lateral, body_hi+terminal+lateral))
    gaps = {k: geometry.vehicle.geometry_gaps(*limits, obstacles, ids, guard, audit)
            for k, limits in sweeps.items()}
    minima = {k: min((distance, name, geom) for name, row in values.items() for geom, distance in row.items())
              for k, values in gaps.items()}
    lower, upper = (np.asarray(root["field_xy_m"][k]) for k in ("lower", "upper"))
    field = geometry.lower(min(min((lo-lower).min(), (upper-hi).min()) for lo,hi in sweeps.values()))
    gap = geometry.vehicle.straight.gap
    assert np.all(beyond <= start)
    margins = dict(field=field, reference=gap(beyond[None], start[None], obstacles, audit),
                   target=gap(goal[None], goal[None], obstacles, audit))
    distance = coverage.previous.canonical_distance
    for k, point in (("start", start), ("goal", goal)):
        margins[k] = distance(point, point, np.asarray(index[k+"_identity_boxes"]), audit)["margin_m"]
    segments = dict(early=(terminal, start-[.15, 0.]), late=(goal+[.65, 0.], terminal), full=(goal, start))
    witnesses = {}
    for name, (lo, hi) in segments.items():
        witness = distance(lo, hi, boxes, audit)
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
    closed, _ = coverage.closed_roots()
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
        early_box_and_wall=all(echoes[0][n] is not None and sum(e[n] is not None for e in echoes[:4]) >= 3
                               for n in root["early_surfaces"]),
        late_opposed_posts=all(echoes[0][n] is None and all(e[n] is not None for e in echoes[4:])
                              for n in root["late_surfaces"]))
    guard()
    return dict(state="STAGE_WEST_INNER_POST_GATE_STATIC_AUDITED", root=root["id"], gates=gates,
                static_qualified=all(gates.values()), margins_m=margins, minimum_body_m=minima,
                per_geometry_m=gaps, route_witnesses=witnesses, obstacle_separation=sep,
                closed_matches=neighbors, evaluation_match=match, packets=packets, selected_region=cell,
                route_count=index["source_routes"], coverage_boxes=len(boxes), native_initializations=0,
                native=0, native_physics_steps=0, model_calls=0, optimizer_steps=0, sampling_calls=0, acceptance=0)


def register():
    cycle.verified_close(coverage.DOC)
    config_source = cycle.read(geometry_source.DOC / "AUTHORIZATION.json")
    config = {key: config_source[key] for key in ("geometry", "topology", "envelope", "height_domain", "evaluation_ids")}
    field = cycle.DOC / "independent_region_screen_20261209/AUTHORIZATION.json"
    config["field_contract"] = str(field.relative_to(cycle.ROOT))
    config["root_file"] = str(ROOT_FILE.relative_to(cycle.ROOT))
    inputs = cycle.coverage_inputs(coverage.DOC, coverage.RUN)
    inputs |= {ROOT_FILE, field, coverage.DOC / "LITERATURE.md", cycle.ROOT / config["evaluation_ids"]}
    inherited = cycle.read(coverage.DOC / "AUTHORIZATION.json")["inputs_sha256"]
    for path in (coverage.ROOT_FILE, coverage.CLOSED, coverage.previous.STATIC_DOC / "ROOT.json",
                 coverage.previous.STATIC_DOC / "CLOSED_ROOTS.json", coverage.previous.PAIR_DOC / "CLOSED_ROOT.json"):
        assert cycle.file_sha(path) == inherited[str(path.relative_to(cycle.ROOT))]
        inputs.add(path)
    for key in ("geometry", "topology", "envelope", "height_domain", "evaluation_ids"):
        paths = config[key].values() if isinstance(config[key], dict) else [config[key]]
        for path in paths:
            assert cycle.file_sha(cycle.ROOT / path) == config_source["inputs_sha256"][path]
            inputs.add(cycle.ROOT / path)
    cycle.register(DOC, RUN, ENTRY, "stage-memory-weighted-west-inner-post-gate-static", config, inputs)


def findings(result, status):
    title = "# 西侧内带末段双柱门的静态资格\n\n"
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
    if role == "register":
        register()
    elif role == "close":
        cycle.close(DOC, RUN, ENTRY, findings)
    elif role == "recover_backup":
        cycle.archive(DOC, RUN, ENTRY, recovery=True)
    else:
        cycle.run_worker(DOC, RUN, ENTRY, role, solve)
