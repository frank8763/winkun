"""Compare the eight archived T786 evaluation histories across two layouts."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from three_arm_backup import RECEIPT_STATE, sync
import t860_wide_t786_baseline as wide


ROOT = wide.ROOT
DOC = wide.DOC.with_name("t862_layout_trace_comparison")
RUN = wide.RUN.with_name("t862_layout_trace_comparison")
supervisor = wide.supervisor
TASKS = wide.TASKS


def record(path, wide_schema):
    with np.load(path, allow_pickle=False) as source:
        fields = ("task", "policy", "initial", "goal", "scene", "states", "actions", "poses")
        data = {field: source[field] for field in fields}
        if wide_schema:
            assert not source["stochastic"].any() and not source["ownership"].any()
            data.update(durations=source["native_counts"], flags=source["end_flags"],
                        terminal_pose=source["next_poses"][-1])
        else:
            assert int(source["seed"]) == -1
            data.update(durations=source["counts"], flags=source["flags"], terminal_pose=source["last_pose"])
    durations = data["durations"].astype(np.int64)
    assert len(data["states"]) == len(data["poses"]) == len(data["actions"]) == len(durations)
    assert data["states"].dtype == data["actions"].dtype == np.float32
    assert (durations > 0).all() and (durations <= 100).all()
    assert not data["flags"][:-1].any() and data["flags"][-1].sum() == 1
    data["times"] = np.r_[np.int64(0), durations.cumsum()]
    return data


def distances(data):
    xy = np.concatenate((data["poses"][:, :2], np.asarray(data["terminal_pose"])[None, :2]))
    values = np.linalg.norm(xy-data["goal"], axis=1)
    best = int(values.argmin())
    return dict(terminal_distance_m=float(values[-1]), minimum_sampled_distance_m=float(values[best]),
                minimum_sampled_distance_step=int(data["times"][best]))


def first_step(mask, times):
    indexes = np.flatnonzero(mask)
    return int(times[indexes[0]]) if indexes.size else None


def compare(task, narrow_row, wide_row, wide_path, auth):
    narrow_path = ROOT/narrow_row["path"]
    assert sync.file_sha(narrow_path) == narrow_row["sha256"]
    assert sync.file_sha(wide_path) == wide_row["raw_sha256"]
    a, b = record(narrow_path, False), record(wide_path, True)
    assert a["task"].item() == b["task"].item() == task
    assert a["policy"].item() == b["policy"].item() == auth["policy_sha256"]
    assert (a["scene"].item(), b["scene"].item()) == (auth["narrow_scene_sha256"], auth["wide_scene_sha256"])
    for key in ("initial", "goal"):
        assert a[key].tobytes() == b[key].tobytes()
    for data, outcome in ((a, narrow_row), (b, wide_row)):
        assert int(data["times"][-1]) == outcome["physics"]
        collision, goal, timeout = map(bool, data["flags"][-1])
        assert (collision, timeout) == (outcome["collision"], outcome["timeout"])
        assert (goal and not outcome["boundary"]) == outcome["safe"]
    n = min(len(a["actions"]), len(b["actions"]))
    times = a["times"][:n]
    assert np.array_equal(times, b["times"][:n])
    command = (a["actions"][:n].view(np.uint32) != b["actions"][:n].view(np.uint32)).any(axis=1)
    packet = (a["states"][:n].view(np.uint32) != b["states"][:n].view(np.uint32)).any(axis=1)
    separation = np.linalg.norm(a["poses"][:n, :2]-b["poses"][:n, :2], axis=1)
    return dict(task=task, common_decisions=n, first_packet_difference_step=first_step(packet, times),
                first_command_difference_step=first_step(command, times),
                first_position_difference_step=first_step(separation > 0, times),
                max_aligned_position_difference_m=float(separation.max()),
                narrow=dict(safe=narrow_row["safe"], physics=narrow_row["physics"], **distances(a)),
                wide=dict(safe=wide_row["safe"], physics=wide_row["physics"], **distances(b)))


def solve(auth):
    isolated = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    for folder in (wide.DOC, wide.BASELINE):
        assert sync.read(folder/"EXECUTION.json")["audit_pass"]
        assert sync.read(folder/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    before = sync.read(wide.BASELINE_RUN/"main_result.json")
    after = sync.read(wide.RUN/"main_result.json")
    assert not after["missing"] and not after["qualified"]
    narrow_rows = [row["after"] for row in before["paired"]]
    wide_rows = after["rows"]
    assert tuple(row["task"] for row in narrow_rows) == TASKS
    assert tuple(row["task"] for row in wide_rows) == TASKS
    rows = []
    for i, (task, narrow_row, wide_row) in enumerate(zip(TASKS, narrow_rows, wide_rows, strict=True)):
        assert time.time() < auth["stop_epoch"]
        supervisor.check_resources()
        rows.append(compare(task, narrow_row, wide_row, wide.RUN/f"episode_{i:02d}.npz", auth))
    archived_physics = sum(row[scene]["physics"] for row in rows for scene in ("narrow", "wide"))
    return dict(state="SAME_POLICY_LAYOUT_EVALUATION_TRACES_COMPARED", rows=rows,
                native_physics_steps=0, optimizer_steps=0, model_calls=0,
                duration_contract=dict(native=0, physics=0, commands=0, archived_records=8,
                                       archived_physics=archived_physics),
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = sync.read(DOC/"AUTHORIZATION.json")
    if args.supervise:
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = DOC, RUN, Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        result = solve(auth)
        role = "audit" if args.audit else "main"
        with (RUN/f"{role}_result.json").open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
