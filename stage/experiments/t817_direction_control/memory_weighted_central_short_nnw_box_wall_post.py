"""Audit the fixed second short corridor with the expanded closed-root list."""

import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_southwest_short_ne_post_transverse_wall as previous


cycle, screen, coverage = previous.cycle, previous.screen, previous.coverage
geometry = previous.geometry
DOC = cycle.DOC / "central_short_nnw_box_wall_post"
RUN = cycle.RUN / DOC.name
ENTRY = Path(__file__).resolve()
ROOT_FILE = DOC / "ROOT.json"
YAW = math.radians(112.5)
SPAN, GOAL = 2.15, np.array([-.50, -1.50])
FORWARD = np.array([math.cos(YAW), math.sin(YAW)])
LEFT = np.array([-FORWARD[1], FORWARD[0]])
START = GOAL - SPAN * FORWARD
FIELD = previous.FIELD
EARLY_BOX, LATE_WALL, LATE_POST = "real_rect_obs_9", "real_rect_obs_2", "real_circle_obs_9"
MOVES = {EARLY_BOX: (2.52, -1.50), LATE_WALL: (-4.03, -1.87), LATE_POST: (1.54, -.34),
         "real_rect_obs_1": (5.85, -4.50), "real_rect_obs_8": (-5.60, -3.80)}
RETAINED_WALL = "real_rect_obs_3"
SW_CLOSED = previous.DOC / "CLOSED_ROOT.json"
ROOT_ID = "train_central_short_nnw_right_box_left_transverse_wall_right_post"
FAMILY = "central_short_nnw_right_box_to_bilateral_staggered_wall_post"
SEED = 202612101420


def register():
    cycle.quiet()
    assert not RUN.exists() and not (DOC / "AUTHORIZATION.json").exists()
    for block, field, expected in (
        (screen, "screen_state", "REGION_SCREEN_COMPLETE"), (coverage, "coverage_state", "UPDATE_COMPLETE"),
        (previous, "nomination_state", "CLOSED_NOMINATION_FAILURE"),
    ):
        status = cycle.verified_close(block.DOC)
        assert status[field] == expected and status["main_and_cold_byte_identical"]
    archive = screen.RUN / "main_result.json"
    item = cycle.read(archive)["admitted"][1]
    assert item["cell"] == [32, 32] and item["direction"] == 5 and item["span_m"] == SPAN
    assert item["start_center"] == START.tolist() and item["goal_center"] == GOAL.tolist()
    assert item["field_index"] == 0 and set(item["blocking_obstacles"]) == {*MOVES, RETAINED_WALL}
    root = dict(cycle.read(previous.ROOT_FILE), id=ROOT_ID, family=FAMILY, seed=SEED,
                parent_reset="central_short_nnw_box_wall_post_reset_20261210",
                goal_lineage="central_short_nnw_box_wall_post_goal_20261210",
                start=START.tolist(), goal=GOAL.tolist(), start_yaw_deg=112.5, start_yaw_rad=YAW)
    root["reset"] = dict(root["reset"], seed=SEED, pose_xy_yaw=[*START.tolist(), YAW])
    original, _, _, _ = screen.region.previous.geometry_sources("main")
    layout = dict(original)
    root["obstacles"] = {}
    for name, xy in MOVES.items():
        shape = original[name]
        center = [*xy, shape["position"][2]]
        root["obstacles"][name] = dict(kind=shape["kind"], xy=list(xy), center_xyz_m=center,
            old_center_xyz_m=shape["position"], size=shape["size"], quaternion_wxyz=shape["quaternion"])
        layout[name] = dict(shape, position=center)
    root["obstacles_retained"] = 16
    root["layout_sha256"] = cycle.runner.core.sha(json.dumps(layout, sort_keys=True, separators=(",", ":")).encode())
    nomination_auth = previous.DOC / "AUTHORIZATION.json"
    sources = set(cycle.verified_index(previous.DOC, [SW_CLOSED, previous.ROOT_FILE, nomination_auth]))
    sources.update((archive, SW_CLOSED, previous.ROOT_FILE, nomination_auth, *cycle.verified_index(screen.DOC, [archive])))
    for name, digest in cycle.read(nomination_auth)["inputs_sha256"].items():
        path = cycle.ROOT / name
        assert not any(token in name for token in cycle.FORBIDDEN) and cycle.file_sha(path) == digest
        sources.add(path)
    if not ROOT_FILE.exists():
        cycle.write(ROOT_FILE, root)
    assert cycle.read(ROOT_FILE) == root
    cycle.register(DOC, RUN, ENTRY, "stage-central-short-nnw-box-wall-post",
                   dict(root_sha256=cycle.file_sha(ROOT_FILE)), sources | {ROOT_FILE})


def lidar(layout, audit, guard):
    import mujoco

    assert mujoco.__version__ == "3.9.0"
    steps = (*previous.EARLY, *previous.LATE)
    poses = np.column_stack((START + np.asarray(steps)[:, None] * FORWARD, np.full(len(steps), YAW)))
    frames = dict(poses=poses, states=np.zeros((len(steps), 120)), actions=np.zeros((len(steps), 2)))
    packets = []
    for i, step in enumerate(steps):
        guard()
        rows = [previous.ray_row(frames, i, j, layout, audit, mujoco) for j in range(48)]
        beams = [dict(index=r["ray"], bearing_deg=r["relative_bearing_deg"], first_surface=r["predicted_surface"],
                      distance_m=r["predicted_m"]) for r in rows]
        hits = {n: sum(int(b["first_surface"] == n and 15 <= sign * b["bearing_deg"] <= 80
                           and b["distance_m"] <= 2.20) for b in beams)
                for n, sign in ((EARLY_BOX, -1), (LATE_WALL, 1), (LATE_POST, -1))}
        packets.append(dict(progress_m=step, origin_xyz_m=rows[0]["origin_m"], first_returns=beams, hits=hits))
    first = packets[0]["hits"]
    valid = first[EARLY_BOX] and sum(p["hits"][EARLY_BOX] > 0 for p in packets[:4]) >= 3
    valid = valid and all(not first[n] and all(p["hits"][n] for p in packets[4:]) for n in (LATE_WALL, LATE_POST))
    return packets, bool(valid)


def measure(root, role, guard):
    audit = role == "audit"
    index, boxes = cycle.load_coverage(coverage.RUN, role, guard)
    _, rest, closed = coverage.combine(role, guard)
    assert np.array_equal(boxes, rest) and len(boxes) == 21565 and len(closed) == 74
    closure = cycle.read(SW_CLOSED)
    assert closure["root"] == cycle.read(previous.ROOT_FILE) and closure["failed_gates"] == ["geometry"]
    closed.append(closure["root"])
    for key in ("start", "goal"):
        index[key + "_identity_boxes"].append([closure["root"][key], closure["root"][key]])
    assert all(root[k] != old.get(k) for old in closed for k in ("id", "family", "parent_reset", "goal_lineage", "seed"))
    role_path = root["role_manifest"]
    assert cycle.file_sha(cycle.ROOT / role_path) == root["inputs_sha256"][role_path]
    roles = geometry.reference.geometry.cluster.roles
    match = roles.match_role(root, {"integration_sha256": "pending"}, cycle.read(cycle.ROOT / role_path)["jobs"], .65, audit)
    with patch.multiple(previous, START=START, GOAL=GOAL, FORWARD=FORWARD, LEFT=LEFT, MOVES=MOVES):
        with patch.multiple(geometry, START=START, FORWARD=FORWARD, LEFT=LEFT, FIELD=FIELD):
            margins, reverse = previous.separation(index, boxes, closed, audit, guard)
            layout, background, sweeps, solid, reference, target = previous.geometry_checks(root, role, guard)
            original, ids, lo, hi = screen.region.previous.geometry_sources(role)
            for label, segment in (("nominal", previous.NOMINAL), ("terminal", previous.TERMINAL)):
                measured = geometry.sweep({RETAINED_WALL: original[RETAINED_WALL]}, ids, lo, hi, *segment, audit, guard)
                background[label][RETAINED_WALL] = measured["body_gap_m"]
    packets, visible = lidar(layout, audit, guard)
    box, wall, post = (layout[k] for k in (EARLY_BOX, LATE_WALL, LATE_POST))
    xyz = [np.array(shape["position"][:2]) for shape in (box, wall, post)]
    xyz[1][0] += wall["size"][0]
    positions = [p - START for p in xyz]
    progress = [round(float(p @ FORWARD), 9) for p in positions]
    lateral = [round(float(p @ LEFT), 9) for p in positions]
    topology = dict(progress_m=progress, lateral_m=lateral, order=[EARLY_BOX, LATE_WALL, LATE_POST])
    gates = dict(route=all(r["margin_m"] >= .65 for r in margins.values()),
        identity=not match["exact"] and not match["joint_near"] and reverse >= .65,
        topology=0. < progress[0] < SPAN < min(progress[1:]) and lateral[0] < 0. < lateral[1] and lateral[2] < 0.,
        geometry=all(s["body_gap_m"] > 0. for s in sweeps.values()),
        field=all(s["field_m"] >= .30 for s in sweeps.values()),
        surface_separation=all(min(d["m"], d["field_m"]) > 0. for d in solid.values()),
        reference=reference >= .30, target=target >= .50, rays=visible)
    return json.loads(json.dumps(dict(state="STAGE_CENTRAL_SHORT_NOMINATION_AUDITED", root=root["id"],
        gates=gates, obstacle_layout=layout, background=background, topology=topology, sweeps=sweeps, margins=margins,
        reverse_m=reverse, identity=match, separations=solid, reference_m=reference, target_m=target, packets=packets,
        closed_identities=len(closed), native_initializations=0, native_physics_steps=0, model_calls=0,
        optimizer_steps=0), allow_nan=False, default=previous.serialization.json_scalar))


def solve(auth, role):
    guard = cycle.worker_guard(RUN, auth, role)
    assert cycle.file_sha(ROOT_FILE) == auth["root_sha256"]
    return measure(cycle.read(ROOT_FILE), role, guard)


def findings(result, status):
    title = "# 中部短西北向备选提名\n\n"
    if result is None:
        status["nomination_state"] = "NOMINATION_INCOMPLETE"
        return title + "提名缺测，保留原执行记录和日志。 [执行](EXECUTION.json)\n"
    failed = [gate for gate, passed in result["gates"].items() if not passed]
    status["nomination_state"] = "CLOSED_NOMINATION_FAILURE" if failed else "NOMINATION_PASS_PENDING_STATIC"
    if failed:
        cycle.write(DOC / "CLOSED_ROOT.json", dict(root=cycle.read(ROOT_FILE), failed_gates=failed))
    nominal, terminal = (result["sweeps"][k]["body_gap_m"] for k in ("nominal", "terminal"))
    early, late = (result["margins"][k]["margin_m"] for k in ("early", "late"))
    return (title + f"通过 {9-len(failed)}/9 门，失败门 {failed}。早晚段分离 {early:.6f}／{late:.6f} 米。"
            f"名义段及末段全车净空 {nominal:.6f}／{terminal:.6f} 米。"
            "主冷逐字节一致，新增初始化、物理步、策略调用和学习为零。 [执行](EXECUTION.json)\n")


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
