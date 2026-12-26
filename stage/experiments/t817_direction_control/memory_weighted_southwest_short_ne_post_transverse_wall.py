"""Lock and audit the southwest short northeastbound post–wall layout."""

import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_short_pair_fresh_region_screen as screen
import memory_weighted_short_eastbound_tandem_post_box as serialization
from memory_weighted_north_suffix_ray_transition import ray_row


cycle = screen.cycle
coverage = screen.coverage
geometry = serialization.west
DOC = cycle.DOC / "southwest_short_ne_post_transverse_wall"
RUN = cycle.RUN / DOC.name
ENTRY = Path(__file__).resolve()
ROOT_FILE = DOC / "ROOT.json"
SPAN = 2.15
GOAL = np.array([-5.5, -2.75])
YAW = math.radians(67.5)
FORWARD = np.array([math.cos(YAW), math.sin(YAW)])
LEFT = np.array([-FORWARD[1], FORWARD[0]])
START = GOAL - SPAN * FORWARD
FIELD = np.array([[-9., -10.], [7., 7.]])
POST, WALL = "real_circle_obs_8", "real_rect_obs_2"
MOVES = {POST: (START + 1.32 * FORWARD + 1.65 * LEFT).tolist(), WALL: [-2.32, -1.80]}
ROOT_ID = "train_southwest_short_ne_left_post_right_transverse_wall_tip"
FAMILY = "southwest_short_ne_left_post_terminal_oblique_right_wall_tip"
SEED = 202612101401
NOMINAL, TERMINAL = (0., SPAN, 0.), (.85, 3.65, .18)
EARLY, LATE = (0., .15, .30, .45), (1.50, 1.65)


def register():
    cycle.quiet()
    qualified = cycle.verified_close(screen.DOC)
    assert qualified["screen_state"] == "REGION_SCREEN_COMPLETE" and qualified["main_and_cold_byte_identical"]
    assert qualified["admitted_count"] == 2
    assert cycle.verified_close(coverage.DOC)["coverage_state"] == "UPDATE_COMPLETE"
    archive = screen.RUN / "main_result.json"
    raw = cycle.read(archive)
    admitted = raw["admitted"][0]
    assert admitted["cell"] == [12, 27] and admitted["blocking_obstacles"] == [POST, WALL]
    assert admitted["start_center"] == START.tolist() and admitted["goal_center"] == GOAL.tolist()
    assert admitted["yaw_deg"] == 67.5 and admitted["span_m"] == SPAN and admitted["field_index"] == 0
    assert raw["coverage_sha256"] == screen.BASELINE
    archive_asset = screen.DOC / "AUTHORIZATION.json"
    pinned = [archive, archive_asset, screen.DOC / "EXECUTION.json"]
    sources = set(pinned) | set(cycle.verified_index(screen.DOC, pinned))
    hashes = cycle.read(archive_asset)["inputs_sha256"]
    for name, hash_ in hashes.items():
        assert not any(token in name for token in cycle.FORBIDDEN)
        path = cycle.ROOT / name
        assert cycle.file_sha(path) == hash_, name
        sources.add(path)
    template_path = coverage.EAST_ROOT
    template = cycle.read(template_path)
    sources.add(template_path)
    obstacles, _, _, _ = screen.region.previous.geometry_sources("main")
    layout = dict(obstacles)
    moves = {}
    for name, xy in MOVES.items():
        old = obstacles[name]
        center = [*xy, old["position"][2]]
        moves[name] = dict(kind=old["kind"], xy=xy, center_xyz_m=center, old_center_xyz_m=old["position"],
                           size=old["size"], quaternion_wxyz=old["quaternion"])
        layout[name] = dict(old, position=center)
    digest = cycle.runner.core.sha(json.dumps(layout, sort_keys=True, separators=(",", ":")).encode())
    root = dict(template, id=ROOT_ID, family=FAMILY, seed=SEED, start=START.tolist(), goal=GOAL.tolist(),
                span_m=SPAN, start_yaw_deg=67.5, start_yaw_rad=YAW,
                parent_reset="southwest_short_ne_post_wall_reset_20261210",
                goal_lineage="southwest_short_ne_post_wall_goal_20261210",
                field_xy_m=dict(lower=FIELD[0].tolist(), upper=FIELD[1].tolist()),
                reset=dict(template["reset"], pose_xy_yaw=[*START.tolist(), YAW], seed=SEED),
                early_probes_m=list(EARLY), late_probes_m=list(LATE), obstacles=moves, obstacles_retained=19,
                layout_sha256=digest)
    for name, expected in root["inputs_sha256"].items():
        path = cycle.ROOT / name
        assert not any(token in name for token in cycle.FORBIDDEN) and cycle.file_sha(path) == expected
        sources.add(path)
    if not ROOT_FILE.exists():
        cycle.write(ROOT_FILE, root)
    assert cycle.read(ROOT_FILE) == root
    cycle.register(DOC, RUN, ENTRY, "stage-southwest-short-ne-post-transverse-wall",
                   dict(root_sha256=cycle.file_sha(ROOT_FILE)), sources | {ROOT_FILE})


def separation(index, boxes, closed, audit, guard):
    canonical = screen.region.grid.canonical_distance
    margins = {key: canonical(p-.125, p+.125, np.array(index[key+"_identity_boxes"]), audit)
               for key, p in (("start", START), ("goal", GOAL))}
    for name, interval in (("early", (.15, .85)), ("late", (.85, 1.50))):
        lo, hi = geometry.sections(*interval)
        witnesses = []
        for a, b in zip(lo, hi, strict=True):
            guard()
            witnesses.append(canonical(a-.125, b+.125, boxes, audit))
        row = min(witnesses, key=lambda x: (x["margin_m"], x["box_index"]))
        group = np.searchsorted(index["coverage"]["group_offsets"], row["box_index"], side="right") - 1
        margins[name] = dict(row, source=index["route_index"][group]["path"])
    reverse = [max(canonical(p-.125, p+.125, np.array([[r[k], r[k]]]), audit)["margin_m"]
                   for p, k in ((START, "goal"), (GOAL, "start"))) for r in closed]
    return margins, min(reverse)


def geometry_checks(root, role, guard):
    audit = role == "audit"
    obstacles, ids, lo, hi = screen.region.previous.geometry_sources(role)
    assert len(obstacles) == 21 and len(ids) == 26
    layout = dict(obstacles)
    for name, change in root["obstacles"].items():
        original = obstacles[name]
        assert (original["kind"], original["position"], original["size"], original["quaternion"]) == (
            change["kind"], change["old_center_xyz_m"], change["size"], change["quaternion_wxyz"])
        layout[name] = dict(original, position=change["center_xyz_m"])
    assert cycle.runner.core.sha(json.dumps(layout, sort_keys=True, separators=(",", ":")).encode()) == root["layout_sha256"]
    terms = {"nominal": NOMINAL, "terminal": TERMINAL}
    background = {}
    sweeps = {}
    for name, segment in terms.items():
        original = geometry.sweep(obstacles, ids, lo, hi, *segment, audit, guard)
        background[name] = {key: min(original["pairs_m"][key].values()) for key in MOVES}
        sweeps[name] = geometry.sweep(layout, ids, lo, hi, *segment, audit, guard)

    solid_gap = geometry.reference.geometry.cluster.solid_gap
    floor = screen.region.grid.lower
    separations = {}
    for name in MOVES:
        shape = layout[name]
        closest = min((solid_gap(shape, other, audit), other_name)
                      for other_name, other in layout.items() if other_name != name)
        size = np.array(shape["size"][:2])
        radius = np.repeat(size[0], 2) if shape["kind"] == "cylinder" else size
        xy = np.array(shape["position"][:2])
        field = min((xy - radius - FIELD[0]).min(), (FIELD[1] - xy - radius).min())
        separations[name] = dict(m=floor(closest[0]), obstacle=closest[1], field_m=floor(field))
    geom = geometry.reference.geometry.vehicle.straight
    a, b = geometry.sections(0., TERMINAL[1])
    return layout, background, sweeps, separations, geom.gap(a, b, layout, audit), geom.gap(GOAL[None], GOAL[None], layout, audit)


def rays(layout, audit, guard):
    import mujoco

    assert mujoco.__version__ == "3.9.0"
    positions = START + np.array([*EARLY, *LATE])[:, None] * FORWARD
    frames = dict(poses=np.column_stack((positions, np.full(len(positions), YAW))),
                  states=np.zeros((len(positions), 120)), actions=np.zeros((len(positions), 2)))
    packets = []
    for i, progress in enumerate((*EARLY, *LATE)):
        guard()
        rows = [ray_row(frames, i, j, layout, audit, mujoco) for j in range(48)]
        beams = [dict(index=r["ray"], bearing_deg=r["relative_bearing_deg"], first_surface=r["predicted_surface"],
                      distance_m=r["predicted_m"]) for r in rows]
        hits = {name: sum(int(beam["first_surface"] == name and 15. <= sign * beam["bearing_deg"] <= 80.
                              and beam["distance_m"] <= 2.20) for beam in beams)
                for name, sign in ((POST, 1), (WALL, -1))}
        packets.append(dict(progress_m=progress, origin_xyz_m=rows[0]["origin_m"], first_returns=beams, hits=hits))
    gate = bool(packets[0]["hits"][POST] and sum(p["hits"][POST] > 0 for p in packets[:4]) >= 3 and
                not packets[0]["hits"][WALL] and all(p["hits"][WALL] for p in packets[4:]))
    return packets, gate


def measure(root, role, guard):
    audit = role == "audit"
    index, boxes = cycle.load_coverage(coverage.RUN, role, guard)
    _, rebuilt, closed = coverage.combine(role, guard)
    assert np.array_equal(boxes, rebuilt) and len(boxes) == 21565 and len(closed) == 74
    assert index["coverage"]["sha256"] == screen.BASELINE and index["source_routes"] == 98
    assert all(root[key] != other.get(key) for other in closed
               for key in ("id", "family", "parent_reset", "goal_lineage", "seed"))
    eval_path = cycle.ROOT / root["role_manifest"]
    assert cycle.file_sha(eval_path) == root["inputs_sha256"][root["role_manifest"]]
    role_match = geometry.reference.geometry.cluster.roles.match_role(
        root, {"integration_sha256": "pending"}, cycle.read(eval_path)["jobs"], .65, audit)
    with patch.multiple(geometry, START=START, FORWARD=FORWARD, LEFT=LEFT, FIELD=FIELD):
        margins, reverse = separation(index, boxes, closed, audit, guard)
        layout, background, sweeps, solid, reference, target = geometry_checks(root, role, guard)
    packets, early = rays(layout, audit, guard)
    wall_xy = np.asarray(layout[WALL]["position"][:2])
    wall_near = wall_xy - [layout[WALL]["size"][0], 0.]
    offset = wall_near - START
    topology = dict(post_progress_m=1.32, post_lateral_m=1.65, wall_long_axis_offset_deg=67.5,
                    wall_tip_progress_m=float(offset @ FORWARD), wall_tip_lateral_m=float(offset @ LEFT))
    gates = dict(route=all(v["margin_m"] >= .65 for v in margins.values()),
                 identity=not role_match["exact"] and not role_match["joint_near"] and reverse >= .65,
                 topology=layout[POST]["kind"] == "cylinder" and layout[WALL]["kind"] == "box"
                 and background["terminal"][POST] <= 0. and background["terminal"][WALL] <= 0.
                 and topology["wall_tip_progress_m"] > SPAN and topology["wall_tip_lateral_m"] < 0.,
                 geometry=all(v["body_gap_m"] > 0. for v in sweeps.values()),
                 field=all(v["field_m"] >= .30 for v in sweeps.values()),
                 surface_separation=all(min(row["m"], row["field_m"]) > 0. for row in solid.values()),
                 reference=reference >= .30, target=target >= .50, rays=early)
    return json.loads(json.dumps(dict(state="STAGE_SOUTHWEST_SHORT_NOMINATION_AUDITED", root=root["id"],
                      gates=gates, background=background, obstacle_layout=layout, topology=topology, sweeps=sweeps,
                      margins=margins, reverse_m=reverse, evaluation=role_match, separations=solid,
                      reference_m=reference, target_m=target, packets=packets, native_initializations=0,
                      native_physics_steps=0, model_calls=0, optimizer_steps=0),
                      allow_nan=False, default=serialization.json_scalar))


def solve(auth, role):
    guard = cycle.worker_guard(RUN, auth, role)
    assert cycle.file_sha(ROOT_FILE) == auth["root_sha256"]
    return measure(cycle.read(ROOT_FILE), role, guard)


def findings(result, status):
    title = "# 西南侧 2.15 米短东北向提名\n\n"
    if result is None:
        status["nomination_state"] = "NOMINATION_INCOMPLETE"
        return title + "提名缺测，保存已登记执行和日志。 [执行](EXECUTION.json)\n"
    failed = [name for name, passed in result["gates"].items() if not passed]
    status["nomination_state"] = "CLOSED_NOMINATION_FAILURE" if failed else "NOMINATION_PASS_PENDING_STATIC"
    if failed:
        cycle.write(DOC / "CLOSED_ROOT.json", dict(root=cycle.read(ROOT_FILE), failed_gates=failed))
    background = result["background"]["terminal"]
    return (title + f"通过 {9-len(failed)}/9 门，失败门 {failed}。背景末段中 8 号柱与 2 号墙的"
            f"净空下界 {background[POST]:.6f}／{background[WALL]:.6f} 米。固定迁移后的名义／末段净空 "
            f"{result['sweeps']['nominal']['body_gap_m']:.6f}／{result['sweeps']['terminal']['body_gap_m']:.6f} 米。"
            "独审逐字节一致，零初始化、原生物理步、策略和学习。 [执行](EXECUTION.json)\n")


if __name__ == "__main__":
    mode, = sys.argv[1:]
    with patch.object(cycle, "READBACK", coverage.east.zero.static.VOLUME):
        if mode == "register":
            register()
        elif mode == "close":
            cycle.close(DOC, RUN, ENTRY, findings)
        elif mode == "recover_backup":
            cycle.archive(DOC, RUN, ENTRY, recovery=True)
        else:
            cycle.run_worker(DOC, RUN, ENTRY, mode, solve)
