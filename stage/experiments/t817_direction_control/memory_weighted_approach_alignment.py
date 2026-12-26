"""Compare approach geometry and applied controls on three locked native archives."""

import argparse
import math
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core


DOC = core.DOC / "approach_alignment"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
TASK = "t502_field_sector7_offset2"
BANDS = (1.30, .65)
HISTORY = 8
SIGN_EPS = 1e-6


def sources(auth):
    for item in auth["sources"]:
        folder = core.DOC.parent / item["experiment"]
        assert core.read(folder / "EXECUTION.json")["audit_pass"]
        assert core.read(folder / "REMOTE_HEAD.json")["backup"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
        path = core.ROOT / item["path"]
        assert core.sha(path.read_bytes()) == item["sha256"]
        summary = core.read(path.with_name("main_result.json"))[item["catalog"]]
        result = summary[item["index"]]
        assert result["task"] == TASK and result["raw_sha256"] == item["sha256"]
        with np.load(path, allow_pickle=False) as record:
            assert record["task"].item() == TASK and record["policy"].item() == auth["policy"]
            assert record["scene"].item() == auth["scene"] and record["step_cap"].item() == 64112
            assert record["seed"].tolist() == [item["seed"], -1] and not record["ownership"].any()
            assert bool(record["stochastic"].all()) == (item["seed"] >= 0)
            assert not record["end_flags"][:-1].any() and record["end_flags"][-1].sum() == 1
            assert record["native_counts"].sum() == result["physics"]
            assert bool(record["end_flags"][-1, 1]) == item["arrived"] == result["safe"]
            assert not result["collision"] and not result["boundary"]
            assert core.same(record["states"][1:, 117:119], record["actions"][:-1])
            assert core.sha(record["initial_native_integration"].tobytes()) == auth["initial"]
            assert core.sha(record["states"][0].tobytes()) == auth["initial120"]
            assert record["task_goal_xy"].tolist() == auth["goal"]
            yield item, {key:record[key] for key in ("poses", "next_poses", "task_goal_xy", "actions",
                "raw_actions", "locations", "innovations", "sigma", "native_counts")}, result


def geometry(poses, goal, audit):
    if not audit:
        relative = goal - poses[:, :2]
        distance = np.linalg.norm(relative, axis=1)
        angle = (np.degrees(np.arctan2(relative[:, 1], relative[:, 0]) - poses[:, 2]) + 180.) % 360. - 180.
        return distance, angle
    distance, angle = [], []
    for x, y, heading in poses:
        dx, dy = goal[0]-x, goal[1]-y
        cosine, sine = math.cos(heading), math.sin(heading)
        distance.append(math.hypot(dx, dy))
        angle.append(math.degrees(math.atan2(-sine*dx+cosine*dy, cosine*dx+sine*dy)))
    return np.asarray(distance), np.asarray(angle)


def controls(data, audit):
    location, innovations, sigma = data["locations"], data["innovations"], data["sigma"]
    if audit:
        raw = np.asarray([[float(mu) + float(scale) * float(delta)
                           for mu, scale, delta in zip(row, sigma, innovation, strict=True)]
                          for row, innovation in zip(location, innovations, strict=True)])
        executed = np.asarray([[max(-1., min(1., command)) for command in row] for row in raw], dtype=np.float32)
        baseline = np.asarray([[max(-1., min(1., command)) for command in row] for row in location], dtype=np.float32)
    else:
        raw = location + sigma * innovations
        executed = raw.clip(-1., 1.).astype(np.float32)
        baseline = location.clip(-1., 1.).astype(np.float32)
    assert core.same(raw, data["raw_actions"]) and core.same(executed, data["actions"])
    return executed.astype(np.float64), baseline.astype(np.float64)


def numeric(values):
    return np.asarray(values).round(8).tolist()


def summarize(item, data, original, audit):
    dist, angle = geometry(data["poses"], data["task_goal_xy"], audit)
    actions, baseline = controls(data, audit)
    delta = actions - baseline
    clock = np.r_[0, np.cumsum(data["native_counts"])]
    hits = [int(next(i for i,x in enumerate(dist) if x <= band)) for band in BANDS]
    far, near = hits
    assert HISTORY <= far < near < len(dist)
    exit_near = next((i for i in range(near+1, len(dist)) if dist[i] > BANDS[1]), len(dist))
    nearest = int(np.argmin(dist))

    def at(index):
        return dict(decision=index, physics=int(clock[index]), distance_m=numeric(dist[index]),
                    heading_error_deg=numeric(angle[index]), commands=numeric(actions[index]),
                    difference_from_clipped_mean=numeric(delta[index]))

    def window(start, stop):
        return dict(start=start, stop_exclusive=stop, rows=stop-start,
                    mean_commands=numeric(actions[start:stop].mean(axis=0)),
                    mean_difference_from_clipped_mean=numeric(delta[start:stop].mean(axis=0)),
                    mean_heading_error_deg=numeric(angle[start:stop].mean()))

    windows = {
        "eight_before_outer": window(far-HISTORY, far),
        "eight_before_inner": window(near-HISTORY, near),
        "outer_to_inner": window(far, near),
        "inner_until_exit_or_terminal": window(near, exit_near),
    }
    terminal_distance, _ = geometry(data["next_poses"][-1:], data["task_goal_xy"], audit)
    return dict(role=item["role"], sha256=item["sha256"], arrived=item["arrived"], timeout=original["timeout"],
                physics=int(clock[-1]), outer=at(far), inner=at(near), nearest=at(nearest), windows=windows,
                terminal_distance_m=numeric(terminal_distance[0]))


def solve(auth, audit):
    isolation = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    deadline = min(auth["stop_epoch"], time.time()+limit)
    summaries = []
    for item, data, report in sources(auth):
        if time.time() >= deadline-5:
            raise TimeoutError("Fixed approach alignment cutoff")
        SUPERVISOR.check_resources()
        summaries.append(summarize(item, data, report, audit))
    nominal, first, second = summaries
    assert [row["arrived"] for row in summaries] == [False, True, True]
    concordance = {}
    for window in first["windows"]:
        a, b = (r["windows"][window]["mean_difference_from_clipped_mean"] for r in (first, second))
        concordance[window] = [
            "positive" if min(x,y) > SIGN_EPS else "negative" if max(x,y) < -SIGN_EPS else "none"
            for x,y in zip(a,b,strict=True)]
    return dict(state="FIXED_APPROACH_ARCHIVES_ALIGNED", summaries=summaries, same_direction=concordance,
                family_count=1, native=0, native_physics_steps=0, optimizer_steps=0, model_calls=0,
                archived_steps=sum(x["physics"] for x in (nominal, first, second)),
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolation)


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
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN / f"{role}_result.json", solve(auth, args.audit))
