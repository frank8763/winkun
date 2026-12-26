"""Lock and check one short westbound layout without initializing a simulator."""

import json
import math
from pathlib import Path
import resource
import shutil
import subprocess
import time

import numpy as np

import memory_weighted_new_spans_region_screen as source
from memory_weighted_north_suffix_ray_transition import ray_row


cycle = source.cycle
coverage = source.previous
previous = coverage.previous
reference = previous.reference
DOC = cycle.DOC / "short_westbound_wall_release"
RUN = cycle.RUN / DOC.name
ENTRY = Path(__file__).resolve()
GOAL = np.array([1.185, -.425])
YAW = math.radians(179.4)
FORWARD = np.array([math.cos(YAW), math.sin(YAW)])
LEFT = np.array([-FORWARD[1], FORWARD[0]])
START = GOAL - 2.4 * FORWARD
FIELD = np.array([[-7., -10.], [9., 7.]])
MOVES = {"real_rect_obs_3": (4.15, 1.10), "real_rect_obs_9": (.90, -2.52),
         "real_circle_obs_10": (.45, -1.965)}
ROOT_ID = "train_short_westbound_right_wall_left_box_post"
FAMILY = "short_westbound_right_longitudinal_wall_release_to_left_box_and_post"
SEED = 202612101235
EARLY, LATE = (0., .15, .30, .45), (1.5, 1.65)


def sections(begin, end, maximum=.01):
    points = START + np.linspace(begin, end, math.ceil(round(end-begin, 10)/maximum)+1)[:, None] * FORWARD
    return np.minimum(points[:-1], points[1:]), np.maximum(points[:-1], points[1:])


def sweep(layout, ids, lo, hi, begin, end, lateral, audit, guard):
    frame = np.vstack((FORWARD, LEFT))
    center, half = ((lo + hi)/2) @ frame, ((hi - lo)/2) @ abs(frame)
    a, b = sections(begin, end)
    pad = .125 + lateral * abs(LEFT)
    low = a[:, None] + center - half - pad
    high = b[:, None] + center + half + pad
    geometry = reference.geometry.vehicle.straight.geometry
    pairs = {}
    for name, shape in sorted(layout.items()):
        guard()
        if audit:
            gaps = np.array([[geometry.scalar_gap(x, y, name, shape) for x, y in zip(lo_row, hi_row, strict=True)]
                             for lo_row, hi_row in zip(low, high, strict=True)])
        else:
            gaps = geometry.vector_gaps(low.reshape(-1, 2), high.reshape(-1, 2), shape).reshape(len(a), len(ids))
        pairs[name] = {str(i): coverage.grid.lower(v) for i, v in zip(ids, gaps.min(axis=0), strict=True)}
    val, obstacle, vehicle = min((distance, name, i) for name, d in pairs.items() for i, distance in d.items())
    field = coverage.grid.lower(min((low-FIELD[0]).min(), (FIELD[1]-high).min()))
    return dict(body_gap_m=val, field_m=field, limiting_obstacle=obstacle, limiting_geometry=vehicle, pairs_m=pairs)


def ray_packets(layout, audit, guard):
    import mujoco

    assert mujoco.__version__ == "3.9.0"
    distances = [*EARLY, *LATE]
    poses = np.column_stack((START + np.array(distances)[:, None] * FORWARD, np.full(len(distances), YAW)))
    observations = dict(poses=poses, states=np.zeros((len(distances), 120)), actions=np.zeros((len(distances), 2)))
    packets = []
    sides = dict(zip(MOVES, (-1, 1, 1), strict=True))
    for i, along in enumerate(distances):
        guard()
        rays = [ray_row(observations, i, j, layout, audit, mujoco) for j in range(48)]
        returns = [dict(beam=r["ray"], bearing=r["relative_bearing_deg"], meters=r["predicted_m"],
                        obstacle=r["predicted_surface"]) for r in rays]
        hits = {name: sum(r["obstacle"] == name and 15. <= sign*r["bearing"] <= 80. and r["meters"] <= 2.20
                          for r in returns) for name, sign in sides.items()}
        packets.append(dict(progress_m=along, sensor_xyz_m=rays[0]["origin_m"], hits=hits, first_returns=returns))
    first, *late = MOVES
    gate = bool(packets[0]["hits"][first] and sum(p["hits"][first] > 0 for p in packets[:4]) >= 3 and
                all(not packets[0]["hits"][name] and all(p["hits"][name] for p in packets[4:]) for name in late))
    return packets, gate


def solve(root, role, guard):
    audit = role == "audit"
    index, boxes = cycle.load_coverage(coverage.RUN, role, guard)
    rebuilt, same, closed = coverage.combine(role, guard)
    assert np.array_equal(boxes, same) and rebuilt["route_index"] == index["route_index"]
    assert index["coverage"]["sha256"] == source.BASELINE_SHA and len(closed) == 72
    assert len(index["route_index"]) == 96 and len(boxes) == 20991
    distance = coverage.grid.canonical_distance
    margins = {}
    for name, limits in (("early", (.15, 1.10)), ("late", (1.10, 1.75))):
        lo, hi = sections(*limits)
        witness = min((distance(a-.125, b+.125, boxes, audit) for a,b in zip(lo,hi,strict=True)),
                      key=lambda w: (w["margin_m"], w["box_index"]))
        item = int(np.searchsorted(index["coverage"]["group_offsets"], witness["box_index"], side="right"))-1
        margins[name] = dict(witness, source=index["route_index"][item]["path"])
    for key, p in (("start", START), ("goal", GOAL)):
        margins[key] = distance(p-.125, p+.125, np.array(index[key+"_identity_boxes"]), audit)
    for root_key, other_key in (("id","id"), ("family","family"), ("parent_reset","parent_reset"),
                                ("goal_lineage","goal_lineage"), ("seed","seed")):
        assert all(root[root_key] != prior.get(other_key) for prior in closed)
    reverse = []
    for prior in closed:
        bounds = [distance(p-.125, p+.125, np.array([[prior[key], prior[key]]]), audit)["margin_m"]
                  for p,key in ((START,"goal"),(GOAL,"start"))]
        reverse.append(max(bounds))
    eval_path = cycle.ROOT / root["role_manifest"]
    assert cycle.file_sha(eval_path) == root["inputs_sha256"][root["role_manifest"]]
    role_match = reference.geometry.cluster.roles.match_role(
        root, {"integration_sha256": "pending"}, cycle.read(eval_path)["jobs"], .65, audit)
    archived, ids, lo, hi = previous.geometry_sources(role)
    assert len(ids) == 26 and len(archived) == 21
    layout = dict(archived)
    for name, new in root["obstacles"].items():
        old = archived[name]
        assert old["position"] == new["old_center_xyz_m"]
        layout[name] = dict(old, position=new["center_xyz_m"])
    assert cycle.runner.core.sha(json.dumps(layout, sort_keys=True, separators=(",", ":")).encode()) == root["layout_sha256"]
    separations = {}
    for name in MOVES:
        shape = layout[name]
        gaps = [(reference.geometry.cluster.solid_gap(shape, other, audit), other_name)
                for other_name, other in layout.items() if other_name != name]
        gap, closest = min(gaps)
        size = np.array(shape["size"])
        radius = np.repeat(size[0], 2) if shape["kind"] == "cylinder" else size[:2]
        xy = np.array(shape["position"][:2])
        wall = min((xy - radius - FIELD[0]).min(), (FIELD[1] - xy - radius).min())
        separations[name] = dict(m=coverage.grid.lower(gap), obstacle=closest, field_m=coverage.grid.lower(wall))
    topology = {}
    for name in MOVES:
        shape = layout[name]
        point = np.array(shape["position"][:2])
        size = np.array(shape["size"][:2])
        extent = size[0] if shape["kind"] == "cylinder" else abs(FORWARD) @ size
        progress = float((point-START) @ FORWARD)
        topology[name] = dict(kind=shape["kind"], progress_m=round(progress, 9),
                              lateral_m=round(float((point-START) @ LEFT), 9),
                              longitudinal_extent_m=round(float(extent), 9))
    wall, box, post = topology.values()
    topology_ok = (wall["kind"] == box["kind"] == "box" and post["kind"] == "cylinder" and
                   wall["lateral_m"] < 0. < min(box["lateral_m"], post["lateral_m"]) and
                   wall["progress_m"] + wall["longitudinal_extent_m"] < 2.4 and
                   wall["progress_m"] + wall["longitudinal_extent_m"] > .45 and
                   box["progress_m"] < post["progress_m"])
    sweeps = dict(nominal=sweep(layout, ids, lo, hi, 0., 2.4, 0., audit, guard),
                  terminal=sweep(layout, ids, lo, hi, 1.1, 3.9, .18, audit, guard))
    geom = reference.geometry.vehicle.straight
    a,b = sections(0.,3.9)
    reference_gap = geom.gap(a,b,layout,audit)
    target_gap = geom.gap(GOAL[None], GOAL[None], layout, audit)
    packets, ray_ok = ray_packets(layout, audit, guard)
    gates = dict(route=all(v["margin_m"] >= .65 for v in margins.values()),
                 identity=not role_match["exact"] and not role_match["joint_near"] and min(reverse) >= .65,
                 topology=bool(topology_ok), surface_separation=all(min(v["m"],v["field_m"]) > 0
                                                                   for v in separations.values()),
                 geometry=all(v["body_gap_m"] > 0. for v in sweeps.values()),
                 field=all(v["field_m"] >= .30 for v in sweeps.values()),
                 reference=reference_gap >= .30, target=target_gap >= .50, rays=ray_ok)
    return dict(root=root["id"], gates=gates, margins=margins, reverse_m=min(reverse), role_match=role_match,
                topology=topology, sweeps=sweeps, separations=separations, packets=packets,
                reference_m=reference_gap, target_m=target_gap, native_initializations=0, native_physics_steps=0,
                model_calls=0, optimizer_steps=0)


def write_lock():
    cycle.verified_close(source.DOC)
    cycle.verified_close(coverage.endpoints.DOC)
    paths = source.inputs() | {ENTRY, DOC / "PROTOCOL.md", coverage.grid.FIELD}
    template_path = coverage.endpoints.zero.ROOT_FILE
    template = cycle.read(template_path)
    paths.add(template_path)
    auth = cycle.read(previous.qualification.BASE / "AUTHORIZATION.json")
    for key in ("geometry", "topology", "envelope", "height_domain"):
        for path in auth[key].values():
            assert cycle.file_sha(cycle.ROOT / path) == auth["inputs_sha256"][path]
            paths.add(cycle.ROOT / path)
    role_manifest = auth["evaluation_ids"]
    assert cycle.file_sha(cycle.ROOT / role_manifest) == auth["inputs_sha256"][role_manifest]
    paths.add(cycle.ROOT / role_manifest)
    for row in template["frozen_model_provenance"].values():
        path = cycle.ROOT / row["path"]
        assert cycle.file_sha(path) == row["file_sha256"]
        paths.add(path)
    archived, _, _, _ = previous.geometry_sources("main")
    layout = dict(archived)
    changes = {}
    for name, xy in MOVES.items():
        old = archived[name]
        center = [*xy, old["position"][2]]
        changes[name] = dict(old_center_xyz_m=old["position"], center_xyz_m=center, kind=old["kind"],
                             size=old["size"], quaternion_wxyz=old["quaternion"])
        layout[name] = dict(old, position=center)
    archive_hash = cycle.runner.core.sha(json.dumps(layout, sort_keys=True, separators=(",", ":")).encode())
    root = dict(state="LOCKED_OFFLINE_CANDIDATE", id=ROOT_ID, split="training_only", family=FAMILY,
                parent_reset="short_westbound_right_wall_left_box_post_reset_20261210",
                goal_lineage="short_westbound_right_wall_left_box_post_goal_20261210", seed=SEED,
                start=START.tolist(), goal=GOAL.tolist(), start_yaw_deg=179.4, start_yaw_rad=YAW,
                field_xy_m=dict(lower=FIELD[0].tolist(), upper=FIELD[1].tolist()), span_m=2.4,
                reset=dict(template["reset"], pose_xy_yaw=[*START.tolist(), YAW], seed=SEED),
                obstacles=changes, obstacles_retained=18, layout_sha256=archive_hash, role_manifest=role_manifest,
                early_probes_m=list(EARLY), late_probes_m=list(LATE), runtime_scene_and_integration="pending_native_zero_step")
    for key in ("goal_radius_m", "physics_step_s", "hold_physics_steps", "cap", "fork_decision", "lidar",
                "archive_geometry_paths", "frozen_model_provenance", "baseline_scene_sha256"):
        root[key] = template[key]
    names = sorted(str(p.relative_to(cycle.ROOT)) for p in paths)
    assert not any(token in name for name in names for token in cycle.FORBIDDEN)
    root["inputs_sha256"] = {name: cycle.file_sha(cycle.ROOT / name) for name in names}
    lock = DOC / "ROOT.json"
    assert not lock.exists()
    cycle.write(lock, root)
    return root


if __name__ == "__main__":
    cycle.quiet()
    assert not RUN.exists()
    used = int(subprocess.check_output(["du", "-sb", str(cycle.ROOT / "stage/runs")]).split()[0])
    assert used + 130 * 2**20 < int(9.95 * 2**30) and shutil.disk_usage(cycle.ROOT).free > 40 * 2**30
    resource.setrlimit(resource.RLIMIT_FSIZE, (192 * 1024, 192 * 1024))
    supervisor = cycle.runner.supervisor
    isolation = supervisor.wait_for_clear_cores(time.time() + 120)
    deadline = time.time() + 90
    next_check = 0.

    def guard():
        global next_check
        now = time.time()
        if now >= deadline:
            raise TimeoutError("Fixed offline deadline")
        if now >= next_check:
            if any(supervisor.overlapping_pids().values()):
                supervisor.wait_for_clear_cores(deadline)
            next_check = time.time() + .25

    root = write_lock()
    RUN.mkdir()
    reports = []
    for role in ("main", "audit"):
        report = solve(root, role, guard)
        cycle.write(RUN / f"{role}_result.json", report)
        reports.append(report)
    assert reports[0] == reports[1]
    guard()
    for path, sha in root["inputs_sha256"].items():
        assert cycle.file_sha(cycle.ROOT / path) == sha, path
    results = {str(p.relative_to(cycle.ROOT)): cycle.file_sha(p) for p in sorted(RUN.glob("*_result.json"))}
    cycle.write(DOC / "OFFLINE_REVIEW.json", dict(state="INDEPENDENT_OFFLINE_REVIEW_COMPLETE",
                lock_sha256=cycle.file_sha(DOC / "ROOT.json"), outputs_sha256=results, gates=report["gates"],
                isolation_s=isolation, native_physics_steps=0))
    print(json.dumps(dict(gates=report["gates"], matches=report["role_match"], geometry=report["separations"],
                          sweeps={k: [v["body_gap_m"],v["field_m"]] for k,v in report["sweeps"].items()},
                          hits=[p["hits"] for p in report["packets"]], reference=report["reference_m"],
                          target=report["target_m"], margins=report["margins"]), ensure_ascii=False))
