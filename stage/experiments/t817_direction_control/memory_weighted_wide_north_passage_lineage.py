"""Check the fixed wide northbound training root against archived routes."""

import argparse
import math
from pathlib import Path
import time

import numpy as np

from memory_weighted_center_gap_identity import clearance
import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard
from memory_weighted_northwest_lineage_screen import lower_bound
from memory_weighted_northwest_lineage_screen_recovery import scalar_clearance
from memory_weighted_south_rect_rear_lineage import route
from memory_weighted_west_flank_path_separation import distances


DOC = core.DOC / "wide_north_passage_lineage"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor


def wide_archive(item):
    path = core.ROOT / item["path"]
    identity = item["identity"]
    assert core.sha(path.read_bytes()) == item["sha256"]
    with np.load(path, allow_pickle=False) as saved:
        assert saved["task"].item() == item["root"]
        assert saved["scene"].item() == identity["scene_sha256"]
        assert core.sha(saved["initial"].tobytes()) == identity["integration_sha256"]
        assert core.sha(saved["states"][0].tobytes()) == identity["initial120_sha256"]
        assert saved["goal"].tolist() == identity["goal_xy"]
        assert int(saved["native_counts"].sum()) == item["physics"]
        assert saved["end_flags"][-1].tolist() == [0, 0, 1] and not saved["end_flags"][:-1].any()
        poses, next_poses = saved["poses"], saved["next_poses"]
        assert core.same(poses[1:], next_poses[:-1])
        return np.vstack((poses[0, :2], next_poses[:, :2]))


def segment_gap(start, goal, obstacle, audit):
    center_y = obstacle["position"][1]
    if audit:
        closest_y = max(start[1], min(center_y, goal[1]))
        return scalar_clearance((start[0], closest_y), {"shape": obstacle})
    closest_y = float(np.clip(center_y, start[1], goal[1]))
    return clearance((start[0], closest_y), {"shape": obstacle})


def verify(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    role = "audit" if audit else "main"
    deadline = min(auth["stop_epoch"], time.time()+auth[f"{role}_limit_s"])
    guard = make_guard(deadline-5, audit=True)
    root = core.read(DOC / "ROOT.json")
    start, goal = root["start"], root["goal"]
    y0, y1 = root["critical_y"]
    assert root["split"] == "training_only" and root["start_yaw_rad"] == math.pi/2
    assert start[0] == goal[0] and start[1] < y0 < y1 < goal[1]
    base = core.read(core.ROOT / auth["geometry"][role])
    assert base["identity"]["scene_sha256"] == auth["narrow_scene_sha256"]
    wide = dict(base["obstacles"])
    wall, cylinder = wide[root["wall"]], wide[root["cylinder"]]
    assert len(wide) == 21 and wall["kind"] == "box" and cylinder["kind"] == "cylinder"
    wall_face = wall["position"][0]+wall["size"][0]
    cylinder_face = cylinder["position"][0]-cylinder["size"][0]
    shift = auth["explicit_shift_m"]
    assert shift == .6
    wide[root["cylinder"]] = dict(cylinder, position=[cylinder["position"][0]+shift, *cylinder["position"][1:]])
    narrow_gap = round(segment_gap(start, goal, cylinder, audit), 8)
    obstacle_gaps = {key: round(segment_gap(start, goal, item, audit), 8) for key, item in wide.items()}
    nearest = min(obstacle_gaps, key=obstacle_gaps.get)
    gap = scalar_clearance if audit else clearance
    goal_gap = round(min(gap(goal, {key: item}) for key, item in wide.items()), 8)

    samples = np.column_stack((np.full(65, start[0]), np.linspace(y0, y1, 65)))
    starts, goals = list(auth["excluded_starts"]), list(auth["excluded_goals"])
    separations = []
    for item in auth["prior_paths"]:
        guard()
        same_layout = item.get("format") == "wide_archive"
        scene = auth["wide_scene_sha256"] if same_layout else auth["archive_scene_overrides"].get(
            item["root"], auth["narrow_scene_sha256"])
        assert scene == item["identity"]["scene_sha256"]
        previous = wide_archive(item) if same_layout else route(item, audit)
        assert len(previous) > 1 and np.isfinite(previous).all()
        starts.append(previous[0])
        goals.append(item["identity"]["goal_xy"])
        separations.append(dict(root=item["root"], arm=item["weight"], scene_sha256=scene,
                                lower_m=lower_bound(distances(samples, previous, guard, audit), samples)))
    same_kind = dict(start=round(min(math.dist(start, point) for point in starts), 8),
                     goal=round(min(math.dist(goal, point) for point in goals), 8))
    gates = dict(lineage=min(same_kind.values()) >= .65,
                 route=min(item["lower_m"] for item in separations) >= .65,
                 reference=obstacle_gaps[nearest] >= .55,
                 goal=goal_gap >= .50,
                 narrow_blocked=narrow_gap <= 0.)
    guard()
    return dict(state="WIDE_NORTH_PASSAGE_LINEAGE_MEASURED", root=root["id"],
                narrow_width_m=round(cylinder_face-wall_face, 8),
                wide_width_m=round(cylinder_face+shift-wall_face, 8), narrow_cylinder_gap_m=narrow_gap,
                wide_reference_gap_m=obstacle_gaps[nearest], nearest_obstacle=nearest, wide_goal_gap_m=goal_gap,
                same_kind_lineage_min_m=same_kind, separation=separations, gates=gates,
                static_qualified=all(gates.values()), native_initializations=0, native=0, native_physics_steps=0,
                model_calls=0, sampling_calls=0, optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC / "AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN / f"{role}_result.json", verify(auth, args.audit))
