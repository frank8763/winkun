"""Compare archived deterministic training goals on the identical native reset."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

import supervise_model_validation as supervisor
import t835_prefix_conditioning_pair as pairing
from three_arm_backup import RECEIPT_STATE, sync


ROOT = supervisor.ROOT
DOC = ROOT / "stage/docs/day_20261206/t844_training_goal_trace"
RUN = ROOT / "stage/runs/t817_direction_control/t844_training_goal_trace"
SPECS = (
    ("U", "short", "t838_common_u_short_goal/entry_recovery", "t838_common_u_entry_recovery", None),
    ("T786", "short", "t837_deterministic_donor_goal", "t837_deterministic_donor_goal", None),
    ("U", "midpoint", "t842_training_goal_bridge", "t842_training_goal_bridge", 0),
    ("T786", "midpoint", "t842_training_goal_bridge", "t842_training_goal_bridge", 1),
    ("T786", "full", "t831_training_donor_qualification", "t831_training_donor_qualification", None),
)
FIELDS = ("initial", "scene", "goal", "policy", "states", "actions", "poses", "next_poses", "native_counts",
          "max_abs_xy", "step_cap", "stochastic", "ownership")


def load(spec):
    arm, goal, doc_name, run_name, slot = spec
    folder = DOC.parent / doc_name
    run = RUN.parent / run_name
    assert sync.read(folder / "EXECUTION.json")["audit_pass"]
    assert sync.read(folder / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    saved = sync.read(run / "main_result.json")
    row = saved["row"] if slot is None else saved["rows"][slot]
    path = run / f"episode_{slot or 0:02d}.npz"
    sha = sync.file_sha(path)
    assert sha == row["raw_sha256"]
    with np.load(path, allow_pickle=False) as archive:
        data = {field: archive[field] for field in FIELDS}
    assert not data["stochastic"].any() and not data["ownership"].any()
    assert int(data["step_cap"]) == 34697 and int(data["native_counts"].sum()) == row["physics"]
    assert len(data["states"]) == len(data["actions"]) == row["decisions"]
    assert data["actions"].dtype == np.float32
    starts = np.r_[np.int64(0), data["native_counts"].cumsum()]
    xy = np.concatenate([data["poses"][:1, :2], data["next_poses"][:, :2]], axis=0)
    distances = np.linalg.norm(xy - data["goal"], axis=1)
    nearest = int(np.argmin(distances))
    boundary = np.flatnonzero(data["max_abs_xy"] > 7)
    assert bool(boundary.size) == row["boundary"]
    first_boundary = None
    if boundary.size:
        i = int(boundary[0])
        before = int(np.argmin(distances[:i + 1]))
        first_boundary = dict(interval=starts[i:i + 2].tolist(), command=data["actions"][i].tolist(),
                              start_xy=xy[i].tolist(), end_xy=xy[i + 1].tolist(),
                              nearest_before_boundary_m=float(distances[before]),
                              nearest_before_boundary_step=int(starts[before]),
                              mean_previous_five_commands=data["actions"][max(0, i - 5):i].astype(np.float64).mean(axis=0).tolist()
                              if i else None)
    summary = dict(arm=arm, goal=goal, original=row, path=str(path.relative_to(ROOT)), sha256=sha,
                   goal_xy=data["goal"].tolist(), first_command=data["actions"][0].tolist(),
                   nearest_sample_m=float(distances[nearest]), nearest_sample_step=int(starts[nearest]),
                   first_boundary=first_boundary)
    return summary, data, starts


def compare(reference, target):
    a, a_times = reference[1:]
    b, b_times = target[1:]
    assert a["policy"].item() == b["policy"].item()
    n = min(len(a["actions"]), len(b["actions"]))
    assert np.array_equal(a_times[:n], b_times[:n])
    start_diff = np.flatnonzero(a["states"][0] != b["states"][0])
    assert start_diff.size and np.all(np.isin(start_diff, pairing.GOALS))
    changed = np.flatnonzero(np.any(a["actions"][:n].view(np.uint32) != b["actions"][:n].view(np.uint32), axis=1))
    position = np.linalg.norm(a["poses"][:n, :2] - b["poses"][:n, :2], axis=1)
    split = np.flatnonzero(position > 0)
    return dict(arm=reference[0]["arm"], reference_goal=reference[0]["goal"], target_goal=target[0]["goal"],
                goal_fields_changed_at_reset=start_diff.tolist(), aligned_decisions=n,
                first_command_change_step=int(a_times[changed[0]]) if changed.size else None,
                first_command_difference=(b["actions"][0].astype(np.float64) - a["actions"][0]).tolist(),
                first_sampled_position_change_step=int(a_times[split[0]]) if split.size else None,
                max_aligned_position_difference_m=float(position.max()))


def solve(auth):
    isolated = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    records = {}
    for spec in SPECS:
        assert time.time() < auth["stop_epoch"]
        supervisor.check_resources()
        records[spec[:2]] = load(spec)
    first = records["U", "short"][1]
    for _, record, _ in records.values():
        assert record["initial"].tobytes() == first["initial"].tobytes()
        assert record["scene"].item() == first["scene"].item()
    comparisons = [compare(records[arm, "short"], records[arm, goal])
                   for arm, goal in (("U", "midpoint"), ("T786", "midpoint"), ("T786", "full"))]
    rows = [record[0] for record in records.values()]
    archived_physics = sum(row["original"]["physics"] for row in rows)
    assert archived_physics == auth["archived_physics"]
    return dict(state="FIXED_TRAINING_GOAL_TRACE_COMPLETE", rows=rows, comparisons=comparisons,
                native_physics_steps=0, optimizer_steps=0, model_calls=0,
                duration_contract=dict(native=0, physics=0, commands=0, archived_rows=len(rows), archived_physics=archived_physics),
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = sync.read(DOC / "AUTHORIZATION.json")
    if args.supervise:
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = DOC, RUN, Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        result = solve(auth)
        role = "audit" if args.audit else "main"
        with (RUN / f"{role}_result.json").open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
