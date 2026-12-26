"""Compare four archived Stage endpoint paths at a fixed physical progress grid."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_box_post_echo_command_timing as echo
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core = echo.runner, echo.core
DOC = runner.DOC.with_name("paired_same_side_progress_geometry")
RUN = runner.RUN.with_name(DOC.name)
MARKERS = (25, 50, 75, 90)
PERCENT = tuple(range(91))


def progress(poses, root, audit):
    start, goal = map(np.asarray, (root["start"], root["goal"]))
    assert root["start_yaw_rad"] == 0. and start[1] == goal[1] and start[0] < goal[0]
    longitudinal, lateral = (poses[:, :2] - start).T
    thresholds = [(goal[0] - start[0]) * i / 100 for i in PERCENT]
    if audit:
        steps = [next((i for i, value in enumerate(longitudinal) if value >= target), None)
                 for target in thresholds]
    else:
        indices = np.searchsorted(np.maximum.accumulate(longitudinal), thresholds)
        steps = [int(i) if i < len(poses) else None for i in indices]
    assert steps[0] == 0 and all(i is not None for i in steps)
    coordinates = [dict(percent=0, step_bracket=[0, 0], time_s=0., lateral_m=0.)]
    for percent, target, upper in zip(PERCENT[1:], thresholds[1:], steps[1:], strict=True):
        lower = upper - 1
        assert longitudinal[lower] < target <= longitudinal[upper]
        ratio = (target - longitudinal[lower]) / (longitudinal[upper] - longitudinal[lower])
        y = lateral[lower] + ratio * (lateral[upper] - lateral[lower])
        coordinates.append(dict(percent=percent, step_bracket=[lower, upper], time_s=round((lower + ratio) * .002, 6),
                                lateral_m=round(float(y), 8)))
    return coordinates


def record(source, atlas, engine, audit, guard):
    root = core.read(core.ROOT / source["root"])
    shapes = set(root["obstacles"])
    scanned = []
    readback = echo.ray_readback

    def capture(*args):
        result = readback(*args)
        confirmed = {row["predicted_surface"] for row in result if row["verified"]}
        missing = sum(not row["verified"] for row in result)
        scanned.append({name: "seen" if name in confirmed else "unknown" if missing else "absent"
                        for name in sorted(shapes)})
        return result

    with patch.object(echo, "ray_readback", capture):
        summary, poses, commands, states = echo.archive(source, atlas, engine, audit, guard)
    assert len(scanned) == len(commands) == summary["packets"]
    positions = progress(poses, root, audit)
    fixed = []
    for marker in MARKERS:
        row = positions[marker]
        step = row["step_bracket"][1]
        packet = step // 100
        x, y, yaw = poses[step]
        target = math.remainder(math.atan2(root["goal"][1] - y, root["goal"][0] - x) - yaw, math.tau)
        fixed.append(dict(**row, target_heading_deg=round(math.degrees(target), 5), packet_step=packet*100,
                          actual_command=commands[packet].tolist(), echo=scanned[packet]))
    return dict(summary, matched_grid=positions, named_events=fixed), poses, commands, states


def contrast(first, second, audit):
    a, b = first[0], second[0]
    summary = echo.pair(first, second, audit)
    aligned = []
    for left, right in zip(a["matched_grid"], b["matched_grid"], strict=True):
        assert left["percent"] == right["percent"]
        aligned.append(dict(percent=left["percent"], time_delta_s=round(right["time_s"]-left["time_s"], 6),
                            lateral_delta_m=round(right["lateral_m"]-left["lateral_m"], 8)))
    bands = {name: round((b["bands"][name]["step"] - table["step"]) * .002, 6)
             for name, table in a["bands"].items()}
    max_shift = max(aligned, key=lambda row: abs(row["lateral_delta_m"]))
    return dict(root=summary["root"], arrivals=[a["physics"],b["physics"]],
                terminal_delta_s=round((b["physics"]-a["physics"])*.002, 6),
                band_time_deltas_s=bands, max_lateral_alignment=max_shift,
                selected=[aligned[i] for i in MARKERS], common_clock=summary)


def solve(auth, role):
    status = core.read(RUN/"PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN/role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(status["roles_deadline_epoch"]-4, audit=True)
    audit = role == "audit"
    engine = None
    if not audit:
        import mujoco as engine
    assert auth["progress_grid_percent"] == list(PERCENT) and auth["markers_percent"] == list(MARKERS)
    atlas = core.read(core.ROOT / auth["geometry"][role])["obstacles"]
    results = [record(src, atlas, engine, audit, guard) for src in auth["sources"]]
    summaries = [item[0] for item in results]
    assert [item["outcome"] for item in summaries] == ["arrival"]*4
    assert sum(item["physics"] for item in summaries) == 38374
    assert sum(item["packets"] for item in summaries) == 386
    pairs = [contrast(*results[i:i+2], audit) for i in (0, 2)]
    guard()
    return dict(state="STAGE_PAIRED_SAME_SIDE_PROGRESS_GEOMETRY_AUDITED", archive_steps=38374,
                packets=386, rays=18528, outcomes=summaries, pairs=pairs, native_initializations=0,
                native=0,native_physics_steps=0,model_calls=0,optimizer_steps=0,sampling_calls=0,acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            core.write(RUN/f"{role}_result.json", solve(auth, role))
