"""Pin an archived state, observed control and fixed alternate command before a probe."""

import argparse
import math
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "right_response_state_preflight"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
DECISION = 19


def baseline(before, after, goal, audit):
    if audit:
        travel = math.hypot(float(after[0] - before[0]), float(after[1] - before[1]))
        remaining = [math.dist(point[:2], goal) for point in (before, after)]
        angle = math.degrees(math.remainder(float(after[2] - before[2]), 2 * math.pi))
    else:
        travel = float(np.linalg.norm(after[:2] - before[:2]))
        remaining = np.linalg.norm(np.stack([before[:2], after[:2]]) - goal, axis=1)
        angle = np.rad2deg((after[2] - before[2] + np.pi) % (2 * np.pi) - np.pi)
    return dict(displacement_m=round(travel, 8), yaw_deg=round(float(angle), 8),
                goal_distance_change_m=round(float(remaining[1] - remaining[0]), 8))


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    guard = make_guard(min(auth["stop_epoch"], time.time() + limit), audit=True)
    root = core.read(core.ROOT / auth["root_path"])
    assert root["id"] == "train_right_side_central_approach" and root["fork_decision"] == 0
    prior = core.read(core.ROOT / auth["carry_reports"]["audit" if audit else "main"])
    assert prior["decision"] == DECISION
    history, = (row for row in prior["histories"] if row["history"] == "T786")
    commands, = (row for row in history["commands"] if row["policy"] == "T786")
    alternate = np.asarray(commands["no_carry"], dtype=np.float32)
    assert np.isfinite(alternate).all() and np.abs(alternate).max() <= 1
    path = core.ROOT / auth["trace"]
    assert core.sha(path.read_bytes()) == auth["trace_sha256"]
    with np.load(path, allow_pickle=False) as disk:
        arrays = {key: disk[key] for key in (
            "scene", "goal", "states", "actions", "weights", "blend", "history_times",
            "hold_hash", "native_counts", "end_flags", "poses", "next_poses",
            "initial_native_integration", "fork_integration", "final_native_integration")}
    ident = auth["identity"]
    assert arrays["scene"].item() == ident["scene_sha256"] and arrays["goal"].tolist() == ident["goal_xy"]
    assert core.sha(arrays["states"][0].tobytes()) == ident["initial120_sha256"]
    assert core.sha(arrays["initial_native_integration"].tobytes()) == ident["integration_sha256"]
    assert core.same(arrays["fork_integration"], arrays["initial_native_integration"])
    assert not core.same(arrays["final_native_integration"], arrays["fork_integration"])
    assert np.all(arrays["weights"] == 1.) and core.same(arrays["actions"], arrays["blend"][:, 1])
    assert not arrays["end_flags"][:-1].any() and arrays["end_flags"][-1].tolist() == [1, 0, 0]
    assert int(arrays["native_counts"].sum()) == auth["original_physics"]
    prefix = slice(None, DECISION)
    counts = arrays["native_counts"]
    digests = arrays["hold_hash"]
    assert digests.dtype == np.uint8 and digests.shape == (len(counts), 32)
    assert len(set(map(bytes, digests[prefix]))) == DECISION
    assert np.all(counts[:DECISION+1] == 100)
    assert core.same(arrays["states"][1:DECISION+2, 117:119], arrays["actions"][:DECISION+1])
    assert core.same(arrays["next_poses"][:DECISION+1], arrays["poses"][1:DECISION+2])
    command = arrays["actions"][DECISION]
    assert core.same(command, np.asarray(commands["carried"], dtype=np.float32)) and not core.same(command, alternate)
    history_times = arrays["history_times"][DECISION]
    assert np.isfinite(history_times).all() and np.all(np.diff(history_times) >= -1e-9)
    guard()
    return dict(state="RIGHT_RESPONSE_STATE_PREFLIGHT_COMPLETE", decision=DECISION,
                direct_integration_at_decision=False, saved_integration_decisions=[0, len(counts)],
                prefix_physics=int(counts[prefix].sum()), measured_hold_physics=int(counts[DECISION]),
                decision_history_time_range_s=[round(float(history_times.min()), 8),
                                               round(float(history_times.max()), 8)],
                prefix_actions_sha256=core.sha(arrays["actions"][prefix].tobytes()),
                prefix_packets_sha256=core.sha(arrays["states"][:DECISION+1].tobytes()),
                prefix_hold_digests_sha256=core.sha(digests[prefix].tobytes()),
                last_prefix_hold_digest=digests[DECISION-1].tobytes().hex(),
                decision_packet_sha256=core.sha(arrays["states"][DECISION].tobytes()),
                reference_and_alternate_commands=[command.tolist(), alternate.tolist()],
                observed_original_response=baseline(arrays["poses"][DECISION], arrays["next_poses"][DECISION],
                                                    arrays["goal"], audit),
                native=0, native_physics_steps=0, model_calls=0, optimizer_steps=0,
                elapsed_seconds=time.monotonic() - started, isolation_sampled_seconds=isolated)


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
        core.write(RUN / f"{role}_result.json", solve(auth, args.audit))
