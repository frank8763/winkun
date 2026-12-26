"""Static qualification of one eastbound Stage source with staggered posts."""

import math
from pathlib import Path
import sys

import numpy as np

import memory_weighted_after_east_inner_arrivals as cover
import memory_weighted_east_outer_northbound_opposed_box_then_post as geometry
import memory_weighted_next_root_round as cycle
from memory_weighted_north_suffix_ray_transition import ANGLES, ray_row
from memory_weighted_south_interior_right_arc import tilt_pad


NAME = "east_inner_staggered_posts_terminal_box"
ENTRY = Path(__file__).resolve()
DOC, RUN = cycle.DOC / (NAME + "_static"), cycle.RUN / (NAME + "_static")
ROOT_FILE = DOC / "ROOT.json"
SOURCE = cycle.DOC / "east_inner_westbound_gate_then_box_post_static"
core = cycle.runner.core


def probe_packets(root, obstacles, guard, audit):
    engine = None
    if not audit:
        import mujoco as engine
    probes = root["early_probes_m"] + root["late_probes_m"]
    frames = dict(poses=np.column_stack((root["start"][0] + np.asarray(probes),
                                        np.full(len(probes), root["start"][1]), np.zeros(len(probes)))),
                  states=np.zeros((len(probes), 120)), actions=np.zeros((len(probes), 2)))
    assert len(ANGLES) == 48
    packets = []
    for i, progress in enumerate(probes):
        guard()
        rays = [ray_row(frames, i, beam, obstacles, audit, engine) for beam in range(len(ANGLES))]
        first = {}
        for name, spec in root["obstacles"].items():
            first[name] = min(((ray["predicted_m"], ray["ray"]) for ray in rays
                               if ray["predicted_surface"] == name and ray["predicted_m"] <= 2.20
                               and 15. <= spec["side"] * ray["relative_bearing_deg"] <= 80.), default=None)
        beams = [[r["ray"], r["relative_bearing_deg"], r["predicted_surface"], r["predicted_m"]] for r in rays]
        packets.append(dict(progress_m=progress, origin_m=rays[0]["origin_m"], first=first, beams=beams))
    return packets


def solve(auth, role):
    guard = cycle.worker_guard(RUN, auth, role)
    (RUN / role).mkdir()
    audit = role == "audit"
    root = cycle.read(ROOT_FILE)
    assert root["split"] == "training_only" and root["start_yaw_rad"] == 0.
    start, goal = (np.asarray(root[k]) for k in ("start", "goal"))
    index, boxes = cycle.load_coverage(cover.RUN, role, guard)
    candidate = index["admitted"][0]
    assert (candidate["start_center"], candidate["goal_center"]) == (root["start"], root["goal"])
    assert start[1] == goal[1] and math.isclose(goal[0]-start[0], candidate["span_m"])
    atlas, topology, envelope, height = (cycle.read(cycle.ROOT / auth[k][role])
                                        for k in ("geometry", "topology", "envelope", "height_domain"))
    assert atlas["identity"] == topology["identity"] == envelope["identity"] == height["identity"]
    assert height["observed_domain_complete"]
    geoms = {row["id"]: row for row in topology["geometries"]}
    joints = {row["id"]: row for row in topology["joints"]}
    ids = [row["id"] for row in envelope["rows"]]
    assert len(ids) == len(geoms) == 26 and set(ids) == set(geoms)
    pads = np.asarray([tilt_pad(geoms[i], joints, height["domain"]["tilt_deg_max"], audit)
                       for i in ids])[:, None]
    body_lo = np.asarray([r["lower_m"] for r in envelope["rows"]]) - pads
    body_hi = np.asarray([r["upper_m"] for r in envelope["rows"]]) + pads
    obstacles = atlas["obstacles"]
    assert len(obstacles) == 21
    for name, spec in root["obstacles"].items():
        shape = obstacles[name]
        assert shape["kind"] == spec["kind"] and shape["quaternion"] == [1., 0., 0., 0.]
        shape["position"][:2] = spec["xy"]
    terminal = goal - [root["terminal_approach_m"], 0.]
    beyond = goal + [root["beyond_goal_m"], 0.]
    lateral = np.array([0., root["terminal_lateral_halfwidth_m"]])
    sweeps = dict(nominal=(body_lo + start, body_hi + goal),
                  terminal=(body_lo + terminal - lateral, body_hi + beyond + lateral))
    gaps = {k: geometry.vehicle.geometry_gaps(*bounds, obstacles, ids, guard, audit)
            for k, bounds in sweeps.items()}
    minima = {k: min((v, shape, geom) for shape, row in values.items() for geom, v in row.items())
              for k, values in gaps.items()}
    lower, upper = (np.asarray(root["field_xy_m"][k]) for k in ("lower", "upper"))
    field = geometry.lower(min(min((lo-lower).min(), (upper-hi).min()) for lo, hi in sweeps.values()))
    gap = geometry.vehicle.straight.gap
    margins = dict(field=field, reference=gap(np.minimum(start, beyond)[None], np.maximum(start, beyond)[None],
                                             obstacles, audit),
                   target=gap(goal[None], goal[None], obstacles, audit))
    for k, point, key in (("start", start, "start_identity_boxes"), ("goal", goal, "goal_identity_boxes")):
        margins[k] = cover.canonical_distance(point, point, np.asarray(index[key]), audit)["margin_m"]
    segments = dict(early=(start+[.15, 0.], terminal), late=(terminal, goal-[.65, 0.]), full=(start, goal))
    routes = {}
    for k, (a, b) in segments.items():
        distance = cover.canonical_distance(np.minimum(a,b), np.maximum(a,b), boxes, audit)
        hit = distance["box_index"]
        route = int(np.searchsorted(index["coverage"]["group_offsets"], hit, side="right")) - 1
        routes[k] = dict(distance, route=index["route_index"][route], coverage_m=boxes[hit].tolist())
    separation = {}
    for name in root["obstacles"]:
        shape = obstacles[name]
        center = np.asarray(shape["position"][:2])
        extent = np.asarray(shape["size"][:2] if shape["kind"] == "box" else [shape["size"][0]]*2)
        separation[name] = dict(field_m=geometry.lower(min((center-extent-lower).min(), (upper-center-extent).min())),
            other_m=geometry.lower(min(geometry.cluster.solid_gap(shape, other, audit)
                                      for key, other in obstacles.items() if name != key)))
    closed, _ = cover.closed_roots()
    fields = ("id", "family", "parent_reset", "goal_lineage", "seed")
    matches = [prior["id"] for prior in closed if any(root[k] == prior.get(k) for k in fields)
               or max(math.dist(start, prior["start"]), math.dist(goal, prior["goal"])) <= .65
               or max(math.dist(start, prior["goal"]), math.dist(goal, prior["start"])) <= .65]
    jobs = cycle.read(cycle.ROOT / auth["evaluation_ids"])["jobs"]
    match = geometry.cluster.roles.match_role(root, {"integration_sha256": "pending_zero_step"}, jobs, .65, audit)
    packets = probe_packets(root, obstacles, guard, audit)
    echoes = [p["first"] for p in packets]
    gates = dict(route=min(routes[k]["margin_m"] for k in ("early", "late")) >= .65,
        endpoint_separation=min(margins["start"], margins["goal"]) >= .65,
        training_identity=not matches, evaluation_identity=not match["exact"] and not match["joint_near"],
        full_body=min(v[0] for v in minima.values()) > 0., field=field >= .30,
        reference=margins["reference"] >= .30, target=margins["target"] >= .50,
        obstacle_separation=all(min(row.values()) > 0. for row in separation.values()),
        two_early_posts=all(echoes[0][n] is not None and sum(r[n] is not None for r in echoes[:4]) >= 3
                            for n in root["early_surfaces"]),
        terminal_left_pair=all(echoes[0][n] is None and all(r[n] is not None for r in echoes[4:])
                               for n in root["terminal_left_pair"]),
        terminal_right_box=(echoes[0][root["terminal_box"]] is None
                            and all(r[root["terminal_box"]] is not None for r in echoes[4:])))
    guard()
    return dict(state="STAGE_EAST_INNER_STAGGERED_POSTS_STATIC_AUDITED", root=root["id"],
                gates=gates, static_qualified=all(gates.values()), margins_m=margins,
                minimum_body_m=minima, per_geometry_m=gaps, obstacle_separation=separation,
                route_witnesses=routes, route_count=len(index["route_index"]), coverage_boxes=len(boxes),
                closed_matches=matches, evaluation_match=match, selected_region=candidate, packets=packets,
                native_initializations=0, native=0, native_physics_steps=0, model_calls=0, sampling_calls=0,
                optimizer_steps=0, acceptance=0)


def register():
    cycle.verified_close(cover.DOC)
    source = cycle.read(SOURCE / "AUTHORIZATION.json")
    config = {k: source[k] for k in ("geometry", "topology", "envelope", "height_domain", "evaluation_ids")}
    inputs = cycle.coverage_inputs(cover.DOC, cover.RUN)
    inputs |= {ROOT_FILE, SOURCE / "CLOSED_ROOTS.json", SOURCE / "ROOT.json", cover.PAIR_DOC / "CLOSED_ROOT.json",
               cycle.ROOT / config["evaluation_ids"], cover.DOC / "LITERATURE.md"}
    for key in ("geometry", "topology", "envelope", "height_domain"):
        inputs.update(cycle.ROOT / p for p in config[key].values())
    # The closed and geometric records retain their existing archived hashes.
    inputs.update(cycle.verified_index(SOURCE, [SOURCE/"CLOSED_ROOTS.json", SOURCE/"ROOT.json"]))
    inputs.update(cycle.verified_index(cover.PAIR_DOC, [cover.PAIR_DOC/"CLOSED_ROOT.json"]))
    for key in ("geometry", "topology", "envelope", "height_domain", "evaluation_ids"):
        paths = config[key].values() if isinstance(config[key], dict) else [config[key]]
        assert all(cycle.file_sha(cycle.ROOT / p) == source["inputs_sha256"][p] for p in paths)
    config["root_file"] = str(ROOT_FILE.relative_to(cycle.ROOT))
    cycle.register(DOC, RUN, ENTRY, "stage-memory-weighted-east-inner-staggered-static", config, inputs)


def findings(result, status):
    title = "# 东侧内带错列圆柱和末段箱体静态资格\n\n"
    if result is None:
        return title + "工程执行未完成，保留原始记录。 [执行](EXECUTION.json)\n"
    status["qualification_state"] = "STATIC_PASS_PENDING_ZERO_STEP" if result["static_qualified"] else "CLOSED_STATIC_FAILURE"
    m, gaps, routes = (result[k] for k in ("margins_m", "minimum_body_m", "route_witnesses"))
    passed = sum(result["gates"].values())
    table = ["| 静态门 | 结果 |", "| --- | --- |"]
    table += [f"| {k} | {'通过' if v else '失败'} |" for k, v in result["gates"].items()]
    if not result["static_qualified"]:
        cycle.write(DOC / "CLOSED_ROOT.json", dict(root=cycle.read(ROOT_FILE), state="CLOSED_STATIC_FAILURE",
                    failed=[k for k, v in result["gates"].items() if not v]))
    return (title + f"通过 {passed}/{len(result['gates'])} 门。早／晚段与旧覆盖分离"
            f" {routes['early']['margin_m']:.6f}／{routes['late']['margin_m']:.6f} 米，"
            f"起／终点分离 {m['start']:.6f}／{m['goal']:.6f} 米。全车名义／末段下界"
            f" {gaps['nominal'][0]:.9f}／{gaps['terminal'][0]:.9f} 米。场界 {m['field']:.6f} 米，"
            f"参考段 {m['reference']:.6f} 米，目标净空 {m['target']:.6f} 米。"
            "主冷逐字节一致，零原生初始化、物理步、前向和学习。 [执行](EXECUTION.json)\n\n"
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
