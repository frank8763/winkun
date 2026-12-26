"""Compare end-plane clearance and archived first returns for two Stage box layouts."""

import hashlib
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_box_post_echo_command_timing as echoes
import memory_weighted_north_terminal_reserve_preparation as bounds
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core = bounds.runner, bounds.core
DOC = runner.DOC.with_name("box_end_exit_pose_readback")
RUN = runner.RUN.with_name(DOC.name)


def rear_projection(heading, direction, body_lo, body_hi, guard, audit):
    # For a rectangle, each signed coordinate contributes its smaller term.
    minimum = []
    for start in range(0, len(heading), 512):
        guard()
        chunk = heading[start:start+512]
        if audit:
            for angle in chunk:
                x, y = direction*math.cos(angle), -direction*math.sin(angle)
                values = (min(x*a, x*c)+min(y*b, y*d)
                          for (a, b), (c, d) in zip(body_lo, body_hi, strict=True))
                minimum.append(min(values))
        else:
            x, y = direction*np.cos(chunk[:, None]), -direction*np.sin(chunk[:, None])
            xb = np.minimum(x*body_lo[:, 0], x*body_hi[:, 0])
            yb = np.minimum(y*body_lo[:, 1], y*body_hi[:, 1])
            minimum.extend((xb+yb).min(axis=1))
    return np.asarray(minimum)


def first_positive(values, audit):
    if audit:
        return next((i for i, value in enumerate(values) if value > 0.), None)
    hits = np.flatnonzero(values > 0.)
    return int(hits[0]) if hits.size else None


def inspect(source, shapes, body, engine, guard, audit):
    summary = echoes.terminal.inspect(source, guard, audit)
    root = core.read(core.ROOT/source["root"])
    attempt = core.read((core.ROOT/source["account"]).with_name("ATTEMPT.json"))
    reset = attempt["reset"]
    assert reset == source["reset"] and reset["native_steps"] == 0 and reset["goal_xy"] == root["goal"]
    rows = np.fromfile(core.ROOT/source["telemetry"], dtype="<f8").reshape(-1, 20)
    with np.load(core.ROOT/source["commands"], allow_pickle=False) as data:
        packets, commands, starts = (data[k] for k in ("packets", "commands", "start_steps"))
    assert packets.shape == (len(starts), 120) and np.isfinite(packets).all()
    assert hashlib.sha256(packets[0].tobytes()).hexdigest() == reset["initial120_sha256"]
    np.testing.assert_array_equal(packets[1:, 117:119], commands[:-1])
    poses = np.vstack((reset["actual_execution_pose"], np.column_stack((rows[:, 2:4], echoes.yaw(rows, audit)))))
    field = root["field_xy_m"]
    assert np.all(poses[:, :2] >= field["lower"]) and np.all(poses[:, :2] <= field["upper"])
    obstacle = root["obstacle"]
    box = shapes[obstacle]
    assert box["kind"] == "box" and box["quaternion"] == [1., 0., 0., 0.]
    obstacles = dict(shapes, **{obstacle: dict(box, position=[*root["obstacle_xy"], box["position"][2]])})
    direction = {0.: 1, math.pi: -1}[root["start_yaw_rad"]]
    plane = float(root["obstacle_xy"][0]+direction*box["size"][0])
    reference = direction*(poses[:, 0]-plane)
    clearance = reference + rear_projection(poses[:, 2], direction, *body, guard, audit)
    assert np.all(clearance <= reference)
    goal = np.asarray(root["goal"])
    delta = goal - poses[:, :2]
    distance = np.array([math.hypot(x, y) for x, y in delta]) if audit else np.hypot(*delta.T)
    states, bad_rays = [], 0
    for pose, packet in zip(poses[starts], packets, strict=True):
        guard()
        rays = echoes.ray_readback(packet, pose, obstacles, engine, audit)
        assert len(rays) == 48
        missing = sum(not row["verified"] for row in rays)
        bad_rays += missing
        seen = any(row["verified"] and row["predicted_surface"] == obstacle for row in rays)
        states.append("seen" if seen else "unknown" if missing else "absent")

    def stamp(step):
        if step is None:
            return None
        packet = min(step // 100, len(starts)-1)
        target = math.atan2(*delta[step, ::-1])
        error = math.remainder(target - poses[step, 2], math.tau)
        return dict(step=step, bearing_deg=round(math.degrees(error), 5), distance_m=round(float(distance[step]), 6),
                    reference_endplane_m=round(float(reference[step]), 7),
                    body_endplane_lower_m=round(float(clearance[step]), 7),
                    recent_packet_step=int(starts[packet]), echo=states[packet], command=commands[packet].tolist(),
                    past_second_approach_m=None if step < 500 else round(float(distance[step-500]-distance[step]), 6),
                    next_second_approach_m=None if step+500 >= len(distance) else round(float(distance[step]-distance[step+500]), 6))

    transition = echoes.transition(states, audit)
    absent = transition["first_absent"]
    events = dict(point_cross=first_positive(reference, audit), whole_body_clear=first_positive(clearance, audit),
                  absent_start=None if absent is None else absent["start_step"],
                  absent_confirm=None if absent is None else absent["confirmed_step"],
                  band_130=summary["bands"]["1.3"]["first_step"], band_065=summary["bands"]["0.65"]["first_step"],
                  nearest=summary["nearest_step"], terminal=len(rows))
    guard()
    return dict(layout=root["id"], branch=source["branch"], outcome=source["outcome"], physics=len(rows),
                packets=len(starts), unknown_beams=bad_rays, object=obstacle, downstream_x_m=round(plane, 8),
                visibility=transition, events={name: stamp(step) for name, step in events.items()})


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
    west_lo, west_hi = bounds.body_bounds(auth, role, audit)
    assert len(west_lo) == len(west_hi) == 26
    shapes = core.read(core.ROOT/auth["geometry"][role])["obstacles"]
    assert len(shapes) == 21 and len(auth["sources"]) == 4
    arms = [inspect(source, shapes, (-west_hi, -west_lo), engine, guard, audit) for source in auth["sources"]]
    assert [arm["outcome"] for arm in arms] == ["arrival", "arrival", "timeout", "timeout"]
    assert sum(arm["physics"] for arm in arms) == 93037
    assert sum(arm["packets"] for arm in arms) == 931
    return dict(state="STAGE_BOX_END_EXIT_POSE_READBACK_AUDITED", arms=arms, history_steps=93037,
                packets=931, rays=44688, native_initializations=0, native=0, native_physics_steps=0,
                model_calls=0, optimizer_steps=0, sampling_calls=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            core.write(RUN/f"{role}_result.json", solve(auth, role))
