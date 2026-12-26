"""Check one short eastbound layout with the established offline geometry gates."""

import json
import math
import os
from pathlib import Path
import resource
import shutil
import subprocess
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_short_westbound_wall_release as west


cycle = west.cycle
DOC = cycle.DOC / "short_eastbound_tandem_post_box"
RUN = cycle.RUN / DOC.name
ENTRY = Path(__file__).resolve()
GOAL = np.array([4.735, 4.27])
YAW = math.radians(.7)
FORWARD = np.array([math.cos(YAW), math.sin(YAW)])
LEFT = np.array([-FORWARD[1], FORWARD[0]])
START = GOAL - 2.4 * FORWARD
FIELD = np.array([[-7., -7.], [9., 9.]])
MOVES = {"real_circle_obs_4": (3.70, 2.68), "real_circle_obs_5": (4.22, 2.66),
         "real_rect_obs_7": (5.55, 6.99)}
ROOT_ID = "train_short_eastbound_right_tandem_posts_left_transverse_box"
FAMILY = "short_eastbound_right_tandem_posts_terminal_left_transverse_box"
SEED = 202612101255
previous_packets = west.ray_packets


def json_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def write(path, value):
    body = json.dumps(value, indent=2, allow_nan=False, default=json_scalar) + "\n"
    with path.open("x") as stream:
        stream.write(body)


def rays(layout, audit, guard):
    packets, _ = previous_packets(layout, audit, guard)
    sides = dict(zip(MOVES, (-1, -1, 1), strict=True))
    for packet in packets:
        packet["hits"] = {name: sum(int(hit["obstacle"] == name and 15. <= side * hit["bearing"] <= 80.
                                        and hit["meters"] <= 2.20) for hit in packet["first_returns"])
                          for name, side in sides.items()}
    *posts, box = MOVES
    early = all(packets[0]["hits"][name] and sum(p["hits"][name] > 0 for p in packets[:4]) >= 3
                for name in posts)
    return packets, bool(early and not packets[0]["hits"][box] and all(p["hits"][box] for p in packets[4:]))


def locked_root():
    cycle.verified_close(west.source.DOC)
    cycle.verified_close(west.coverage.endpoints.DOC)
    previous_root = west.DOC / "ROOT.json"
    closed_file = west.DOC / "CLOSED_ROOT.json"
    closed = cycle.read(closed_file)
    assert closed["root_sha256"] == cycle.file_sha(previous_root)
    assert closed["state"] == "CLOSED_OFFLINE_GEOMETRY_GATE_FAILED"
    prior = cycle.read(previous_root)
    root = dict(prior, id=ROOT_ID, family=FAMILY, seed=SEED,
                parent_reset="short_eastbound_tandem_post_box_reset_20261210",
                goal_lineage="short_eastbound_tandem_post_box_goal_20261210",
                start=START.tolist(), goal=GOAL.tolist(), start_yaw_deg=.7, start_yaw_rad=YAW,
                field_xy_m=dict(lower=FIELD[0].tolist(), upper=FIELD[1].tolist()),
                reset=dict(prior["reset"], pose_xy_yaw=[*START.tolist(), YAW], seed=SEED), obstacles={})
    archived, _, _, _ = west.previous.geometry_sources("main")
    layout = dict(archived)
    for name, xy in MOVES.items():
        old = archived[name]
        center = [*xy, old["position"][2]]
        root["obstacles"][name] = dict(old_center_xyz_m=old["position"], center_xyz_m=center,
                                       kind=old["kind"], size=old["size"], quaternion_wxyz=old["quaternion"])
        layout[name] = dict(old, position=center)
    root["layout_sha256"] = cycle.runner.core.sha(json.dumps(layout, sort_keys=True, separators=(",", ":")).encode())
    pins = dict(prior["inputs_sha256"])
    for name, expected in pins.items():
        assert not any(token in name for token in cycle.FORBIDDEN)
        assert cycle.file_sha(cycle.ROOT / name) == expected, name
    for path in (ENTRY, DOC / "PROTOCOL.md", previous_root, closed_file):
        pins[str(path.relative_to(cycle.ROOT))] = cycle.file_sha(path)
    root["inputs_sha256"] = dict(sorted(pins.items()))
    return root, prior


def solve(root, prior, role, guard):
    with patch.multiple(west, START=START, GOAL=GOAL, YAW=YAW, FORWARD=FORWARD, LEFT=LEFT,
                        FIELD=FIELD, MOVES=MOVES, ray_packets=rays):
        result = west.solve(root, role, guard)
    front, trailing, box = result["topology"].values()
    distinct = all(root[key] != prior[key] for key in ("id", "family", "parent_reset", "goal_lineage", "seed"))
    so, old = np.asarray(prior["start"]), np.asarray(prior["goal"])
    def margin(x, y):
        return west.coverage.grid.canonical_distance(x-.125, x+.125, np.array([[y,y]]), role=="audit")["margin_m"]
    old_reset = dict(start_m=margin(START,so), goal_m=margin(GOAL,old),
                     reverse_m=max(margin(START,old),margin(GOAL,so)))
    result["gates"]["identity"] &= distinct and min(old_reset.values()) >= .65
    result["west_closed_identity"] = old_reset
    result["gates"]["topology"] = (front["kind"] == trailing["kind"] == "cylinder" and box["kind"] == "box"
                                  and max(front["lateral_m"], trailing["lateral_m"]) < 0. < box["lateral_m"]
                                  and 0. < front["progress_m"] < trailing["progress_m"] < 2.4 < box["progress_m"]
                                  and box["longitudinal_extent_m"] < .40)
    return result


def main():
    cycle.quiet()
    assert not RUN.exists() and not (DOC / "ROOT.json").exists()
    used = int(subprocess.check_output(["du", "-sb", str(cycle.ROOT / "stage/runs")]).split()[0])
    assert used + 130 * 2**20 < int(9.95 * 2**30) and shutil.disk_usage(cycle.ROOT).free > 40 * 2**30
    resource.setrlimit(resource.RLIMIT_FSIZE, (192 * 1024, 192 * 1024))
    supervisor = cycle.runner.supervisor
    isolation = supervisor.wait_for_clear_cores(time.time() + 120)
    deadline = time.time() + 90
    next_check = 0.

    def guard():
        nonlocal next_check
        now = time.time()
        if now >= deadline:
            raise TimeoutError("Fixed offline deadline")
        if now >= next_check:
            if any(supervisor.overlapping_pids().values()):
                supervisor.wait_for_clear_cores(deadline)
            next_check = time.time() + .25

    root, prior = locked_root()
    write(DOC / "ROOT.json", root)
    RUN.mkdir()
    write(RUN / "PROCESS.json", dict(pid=os.getpid(), startticks=cycle.service.startticks(os.getpid()),
                                    isolation_s=isolation))
    results = [RUN / f"{role}_result.json" for role in ("main", "audit")]
    for role, path in zip(("main", "audit"), results, strict=True):
        result = solve(root, prior, role, guard)
        write(path, result)
    assert results[0].read_bytes() == results[1].read_bytes()
    guard()
    assert sum(p.stat().st_size for p in RUN.iterdir()) < 2 * 2**20
    for path, sha in root["inputs_sha256"].items():
        assert cycle.file_sha(cycle.ROOT / path) == sha, path
    hashes = {str(path.relative_to(cycle.ROOT)): cycle.file_sha(path) for path in [*results, RUN / "PROCESS.json"]}
    write(DOC / "OFFLINE_REVIEW.json", dict(state="INDEPENDENT_OFFLINE_REVIEW_COMPLETE",
          lock_sha256=cycle.file_sha(DOC / "ROOT.json"), outputs_sha256=hashes, gates=result["gates"],
          isolation_s=isolation, native_physics_steps=0))
    print(json.dumps(dict(gates=result["gates"], margins=result["margins"],
                          sweep={k: [v["body_gap_m"], v["limiting_obstacle"]] for k,v in result["sweeps"].items()},
                          hits=[p["hits"] for p in result["packets"]]), ensure_ascii=False, default=json_scalar))


if __name__ == "__main__":
    main()
