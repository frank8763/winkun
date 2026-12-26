"""Compare timing and geometry in three archived Stage training endpoint pairs."""

import bisect
from copy import deepcopy
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_north_band_terminal_approach as terminal
import memory_weighted_north_suffix_ray_transition as rays

runner, core = terminal.runner, terminal.core
DOC = runner.DOC.with_name("southeast_box_post_progress_readback")
RUN = runner.RUN.with_name(DOC.name)


def first(mask, audit):
    if audit:
        return next((i for i, value in enumerate(mask) if value), None)
    indices = np.flatnonzero(mask)
    return int(indices[0]) if len(indices) else None


def matched_progress(poses, steps, start, goal, audit):
    dx, dy = goal - start
    span = math.hypot(dx, dy)
    forward = np.array([dx, dy]) / span
    offset = poses[:, :2] - start
    if audit:
        projected = np.array([(math.fsum((x*forward[0], y*forward[1])),
                               math.fsum((-x*forward[1], y*forward[0]))) for x, y in offset])
    else:
        projected = offset @ np.array([forward, [-forward[1], forward[0]]]).T
    fractions = (.25, .50, .75)
    events = []
    for f in fractions:
        threshold = f * span
        end = first(projected[:, 0] >= threshold, audit)
        if end is None:
            events.append(None)
            continue
        assert end > 0 and steps[end] > steps[end-1]
        before, after = projected[end-1:end+1]
        portion = (threshold - before[0]) / (after[0] - before[0])
        lateral = (1 - portion) * before[1] + portion * after[1]
        crossing_step = (1 - portion) * steps[end-1] + portion * steps[end]
        events.append(dict(fraction=f, bracket=steps[end-1:end+1].tolist(),
                           time_s=round(float(crossing_step)*.002, 6), lateral_m=round(float(lateral), 6)))
    return events


def decision_bands(poses, steps, actions, goal, audit):
    if audit:
        ranges = np.asarray([math.hypot(goal[0]-x, goal[1]-y) for x, y in poses[:, :2]])
    else:
        ranges = np.linalg.norm(poses[:, :2] - goal, axis=1)
    events = {}
    command_steps = steps[:-1].tolist()
    for band in terminal.DISTANCE_BANDS:
        i = first(ranges <= band, audit)
        if i is None:
            events[str(band)] = None
            continue
        x, y, yaw = poses[i, :3]
        dx, dy = goal - [x, y]
        error = math.remainder(math.atan2(dy, dx) - yaw, math.tau)
        step = int(steps[i])
        hold = max(0, bisect.bisect_left(command_steps, step)-1)
        events[str(band)] = dict(step=step, distance_m=round(float(ranges[i]), 6),
                                heading_deg=round(math.degrees(error), 6),
                                prior_hold=command_steps[hold], action=actions[hold].tolist())
    return events


def near_echoes(episode, obstacles, names, guard, audit):
    engine = None
    if not audit:
        import mujoco as engine

    found = {name: [] for name in names}
    unverified = 0
    beams = [i for i, angle in enumerate(rays.ANGLES) if 15. <= math.degrees(angle) <= 80.]
    for i, pose in enumerate(episode["poses"]):
        guard()
        for beam in beams:
            row = rays.ray_row(episode, i, beam, obstacles, audit, engine)
            surface = row["verified_surface"]
            if surface is None:
                unverified += 1
            if surface in found and row["measured_m"] <= 2.20:
                found[surface].append(dict(decision=i, step=100*i, beam=beam,
                                            distance_m=round(row["measured_m"],6),
                                            forward_m=round(float(pose[0]-episode["poses"][0,0]),6),
                                            lateral_m=round(float(pose[1]-episode["poses"][0,1]),6)))
    summary = {key: dict(first=rows[0] if rows else None, last=rows[-1] if rows else None,
                        packets=len({r["decision"] for r in rows})) for key, rows in found.items()}
    return dict(near=summary, unverified_beams=unverified)


def inspect(source, root, atlas, guard, audit):
    guard()
    keys = ("poses","next_poses","goal","actions","states","weights","native_counts","end_flags",
            "scene","initial_native_integration")
    with np.load(core.ROOT/source["episode"],allow_pickle=False) as saved:
        episode = {key:saved[key] for key in keys}
    actions, counts, flags = (episode[key] for key in ("actions","native_counts","end_flags"))
    steps = np.r_[0,np.cumsum(counts,dtype=np.int64)]
    assert int(steps[-1]) == source["physics"] and np.all(counts[:-1]==100)
    assert len(actions) == len(episode["poses"]) == len(counts) and 1 <= counts[-1] <= 100
    assert np.all(episode["weights"]==source["weight"]) and not flags[:-1].any()
    assert flags[-1].tolist() == source["flags"]
    assert episode["scene"].item() == source["scene_sha256"]
    assert core.sha(episode["initial_native_integration"].tobytes()) == source["integration_sha256"]
    assert core.sha(episode["states"][0].tobytes()) == source["first_packet_sha256"]
    assert episode["goal"].tolist() == root["goal"]
    track = np.vstack((episode["poses"],episode["next_poses"][-1:]))
    start, goal = np.asarray(root["start"]), np.asarray(root["goal"])
    np.testing.assert_allclose(track[0,:2],start,atol=1e-10,rtol=0.)
    match = matched_progress(track,steps,start,goal,audit)
    data = dict(label=source["label"],weight=source["weight"],physics=source["physics"],outcome=source["outcome"],
                decision_bands=decision_bands(track,steps,actions,goal,audit),matched_progress=match)
    if "telemetry" in source:
        full = terminal.inspect(dict(source,id=root["id"],branch=source["weight"]),guard,audit)
        data["physical_bands"] = full["bands"]
        data["physical_min_m"] = full["nearest_m"]
        data["physical_final_m"] = full["final_m"]
    if source["label"] == "southeast":
        obstacles = deepcopy(atlas["obstacles"])
        for name, change in root["obstacles"].items():
            obstacles[name]["position"][:2] = change["xy"]
        data["echoes"] = near_echoes(episode,obstacles,root["obstacles"],guard,audit)
    return data


def contrast(left, right):
    assert left["weight"]==0 and right["weight"]==1 and left["label"]==right["label"]
    matched = [None if a is None or b is None else dict(fraction=a["fraction"],
                     lateral_m=round(b["lateral_m"]-a["lateral_m"],6),
                     time_s=round(b["time_s"]-a["time_s"],6))
               for a,b in zip(left["matched_progress"],right["matched_progress"],strict=True)]
    return dict(label=left["label"],outcomes=[left["outcome"],right["outcome"]],matched_progress=matched,
                terminal_time_s=round((right["physics"]-left["physics"])*.002,6))


def solve(auth, role):
    status = core.read(RUN/"PROGRESS.json")
    assert os.getppid()==status["supervisor_pid"] and os.sched_getaffinity(0)=={auth["role_cpus"][role]}
    work = RUN/role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(status["roles_deadline_epoch"]-4,audit=True)
    audit = role=="audit"
    records = auth["sources"]
    assert len(records)==6 and [r["label"] for r in records]==["southeast"]*2+["north_wall"]*2+["southwest"]*2
    roots = {name:core.read(core.ROOT/path) for name,path in auth["roots"].items()}
    north = roots["north_wall"]
    roots["north_wall"], = (row for row in north["roots"] if row["id"]=="train_endpoint_north_turn")
    atlas = core.read(core.ROOT/auth["geometry"][role])
    summary = [inspect(dict(source,root=auth["roots"][source["label"]]),roots[source["label"]],atlas,guard,audit)
               for source in records]
    contrasts = [contrast(summary[i],summary[i+1]) for i in (0,2,4)]
    guard()
    return dict(state="STAGE_SOUTHEAST_BOX_POST_PROGRESS_READBACK_AUDITED",
                observations=summary,contrasts=contrasts,native_initializations=0,native=0,
                native_physics_steps=0,model_calls=0,sampling_calls=0,optimizer_steps=0,acceptance=0)


if __name__=="__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role=="supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN/f"{role}_result.json",solve(auth,role))
