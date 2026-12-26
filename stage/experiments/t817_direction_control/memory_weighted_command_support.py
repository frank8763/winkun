"""Measure command coverage of two frozen branches on a locked sampled history pair."""

import argparse
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core


DOC = core.DOC / "command_support"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
TASK = "t502_field_sector7_offset2"
SEED = 202612068512
TOLERANCE = 1e-6


def records(auth):
    for item in auth["sources"]:
        doc = core.DOC.parent / item["experiment"]
        assert core.read(doc / "EXECUTION.json")["audit_pass"]
        assert core.read(doc / "REMOTE_HEAD.json")["backup"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
        path = core.ROOT / item["path"]
        catalog = core.read(path.with_name("main_result.json"))[item["report_group"]]
        row = next(row for row in catalog if row["task"] == TASK and row["seed"] == SEED)
        assert row["safe"] and row["raw_sha256"] == core.sha(path.read_bytes())
        with np.load(path, allow_pickle=False) as data:
            assert data["task"].item() == TASK and data["seed"].tolist() == [SEED, -1]
            assert data["policy"].item() == auth["policies"][1] and data["step_cap"].item() == 64112
            assert data["end_flags"][-1].tolist() == [0, 1, 0] and not data["end_flags"][:-1].any()
            assert data["states"].shape == (381, 120)
            assert core.same(data["states"][1:, 117:119], data["actions"][:-1])
            assert core.same(np.clip(data["raw_actions"], -1., 1.).astype(np.float32), data["actions"])
            yield item["layout"], {key:data[key] for key in ("states", "actions", "locations", "innovations",
                                                             "initial_native_integration", "task_goal_xy", "scene")}


def endpoint_commands(models, logic, record, audit, guard):
    keep, adapt = models
    torch = logic.L.torch
    if not audit:
        mix = core.Mixture(torch, keep, adapt)
        rows = []
        for packet in record["states"]:
            guard()
            rows.append(mix.commands(packet))
        result = np.asarray(rows)
    else:
        commands = []
        for actor in models:
            actor.reset_noise()
            actor.sample = False
            hidden = None
            points = []
            with torch.no_grad():
                for packet in record["states"]:
                    guard()
                    action, _, hidden, _ = actor.step(torch.from_numpy(packet[None]), hidden)
                    points.append(action[0].numpy().copy())
            commands.append(np.asarray(points))
        result = np.stack(commands, axis=1)
    assert core.same(result[:, 1], np.clip(record["locations"], -1., 1.).astype(np.float32))
    return result


def support(record, endpoints, audit):
    commands = record["actions"].astype(np.float64)
    left, right = endpoints.transpose(1, 0, 2).astype(np.float64)
    direction, target = right - left, commands - left
    length_squared = np.sum(direction * direction, axis=1)
    dot = np.sum(direction * target, axis=1)
    if audit:
        nearest = np.minimum(np.linalg.norm(target, axis=1), np.linalg.norm(commands - right, axis=1))
        inside = (dot > 0.) & (dot < length_squared)
        cross = direction[inside, 0] * target[inside, 1] - direction[inside, 1] * target[inside, 0]
        nearest[inside] = np.abs(cross) / np.sqrt(length_squared[inside])
    else:
        parameter = np.divide(dot, length_squared, out=np.zeros_like(dot), where=length_squared > 0.)
        nearest = np.linalg.norm(target - np.clip(parameter, 0., 1.)[:, None] * direction, axis=1)
    inside_axes = (commands >= np.minimum(left, right) - TOLERANCE) & (commands <= np.maximum(left, right) + TOLERANCE)
    missed = np.flatnonzero(nearest > TOLERANCE)
    return dict(rows=len(commands), covered=int(len(commands)-len(missed)), independent_axis_covered=inside_axes.sum(0).tolist(),
                first_uncovered=int(missed[0]) if len(missed) else None,
                min_error=round(float(nearest.min()), 10), median_error=round(float(np.median(nearest)), 10),
                max_error=round(float(nearest.max()), 10), endpoints_sha256=core.sha(endpoints.tobytes()))


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time() + auth["audit_limit_s" if audit else "main_limit_s"])
    next_check = 0.

    def guard():
        nonlocal next_check
        if time.time() >= deadline - 5:
            raise TimeoutError("Frozen command support cutoff")
        now = time.monotonic()
        if now >= next_check:
            SUPERVISOR.check_resources()
            next_check = now + .5

    from g_seed0_pressure import modules

    _, logic, _, _ = modules()
    logic.Native.start = logic.Native.collect = core.forbid
    keep, adapt, backbone = core.load_models(logic, auth)
    (layout_1, first), (layout_2, second) = records(auth)
    for key in ("initial_native_integration", "task_goal_xy", "innovations"):
        assert core.same(first[key], second[key])
    assert first["scene"].item() != second["scene"].item()
    results = {}
    for layout, record in ((layout_1, first), (layout_2, second)):
        guard()
        endpoints = endpoint_commands((keep, adapt), logic, record, audit, guard)
        results[layout] = support(record, endpoints, audit)
    return dict(state="TWO_FROZEN_BRANCH_COMMAND_SUPPORT", task=TASK, results=results, tolerance=TOLERANCE,
                backbone_sha256=backbone, native=0, native_physics_steps=0, optimizer_steps=0,
                causal_rows=762, elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC / "AUTHORIZATION.json")
    if args.supervise:
        SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN / f"{role}_result.json", solve(auth, args.audit))
