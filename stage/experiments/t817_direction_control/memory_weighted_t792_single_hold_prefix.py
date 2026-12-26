"""Audit an archived single-hold recovery and the causal history it exposes."""

import argparse
import json
from pathlib import Path
import struct
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "t792_single_hold_prefix"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
ROW_FIELDS = ("actions", "native_counts", "poses", "next_poses", "next_states", "hold_sha256",
              "innovations", "raw_actions", "locations", "ownership")
DECISION_FIELDS = ("states", "poses", "history_poses", "history_goals", "history_times", "hidden_before")


def record(path):
    with np.load(core.ROOT / path, allow_pickle=False) as stored:
        return dict(stored)


def terminal(arm, cap, audit):
    counts, flags = arm["native_counts"], arm["end_flags"]
    assert counts.shape == (len(arm["states"]),) and (counts[:-1] == 100).all() and 0 < counts[-1] <= 100
    assert flags.shape == (len(counts), 3) and not flags[:-1].any() and flags[-1].sum() == 1
    steps = sum(map(int, counts)) if audit else int(counts.sum())
    saved = json.loads(arm["terminal_json"].tobytes())
    assert saved["complete"] is True and saved["administrative_censor"] is False
    assert 0 < steps == int(arm["steps_charged"]) == saved["physics_steps"] <= cap
    collision, goal, timeout = map(bool, flags[-1])
    assert [collision, goal, timeout] == [saved["collision"], saved["success"], saved["timeout"]]
    assert not timeout or steps == cap
    assert np.isfinite(arm["max_abs_xy"]).all()
    boundary = bool((arm["max_abs_xy"] > 7.).any())
    return dict(physics=steps, collision=collision, reached=goal, timeout=timeout, boundary=boundary, censored=False)


def query(arm, fork, audit):
    observations, actions = arm["states"], arm["actions"]
    assert observations.dtype == actions.dtype == np.dtype("<f4")
    first = fork - 8
    assert first >= 0 and observations.shape[1] == 120 and actions.shape[1] == 2
    assert np.isfinite(observations[first:fork+1]).all() and np.isfinite(actions[first:fork]).all()
    if audit:
        frames = (struct.pack("<122f", *observations[i], *actions[i]) for i in range(first, fork))
        return b"".join(frames) + struct.pack("<120f", *observations[fork])
    return np.column_stack((observations[first:fork], actions[first:fork])).tobytes() + observations[fork].tobytes()


def verify(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    role = "audit" if audit else "main"
    guard = make_guard(min(auth["stop_epoch"], time.time() + auth[f"{role}_limit_s"]) - 5, audit=True)
    pinned = core.read(core.ROOT / auth["source_pin"])
    assert pinned["allowed_roles"] == [source["role"] for source in pinned["records"]]
    _, branch_source, repeat_source = pinned["records"]
    assert branch_source["sha256"] == repeat_source["sha256"]
    records = []
    cap, fork = auth["clock"], pinned["fork_decision"]
    for source in pinned["records"]:
        guard()
        path = core.ROOT / source["path"]
        assert path.stat().st_size == source["bytes"] and auth["inputs_sha256"][source["path"]] == source["sha256"]
        assert core.sha(path.read_bytes()) == source["sha256"]
        arm = record(source["path"])
        assert arm["record_origin"].item() == "LIVE_NATIVE"
        assert arm["task"].item() == pinned["task"] and arm["seed"].tolist() == pinned["seed"]
        assert arm["policy"].item() == auth["policy"] and int(arm["step_cap"]) == cap
        assert core.same(arm["sigma"], np.array([.05, .05]))
        assert core.same(arm["states"][1:, 117:119], arm["actions"][:-1])
        assert core.same(arm["states"][1:], arm["next_states"][:-1])
        assert not arm["hidden_before"][0].any()
        records.append(arm)
    baseline, intervention, _ = records
    common = min(len(baseline["actions"]), len(intervention["actions"]))
    assert fork < common
    for field in ("scene_sha256", "task_goal_xy", "initial_native_integration"):
        assert core.same(baseline[field], intervention[field])
    identity = auth["identity"]
    assert bytes(baseline["scene_sha256"]).hex() == identity["scene_sha256"]
    assert baseline["task_goal_xy"].tolist() == identity["goal_xy"]
    assert core.sha(baseline["initial_native_integration"].tobytes()) == identity["integration_sha256"]
    assert core.sha(baseline["states"][0].tobytes()) == identity["initial120_sha256"]
    for field in ROW_FIELDS:
        assert core.same(baseline[field][:fork], intervention[field][:fork]), field
    for field in DECISION_FIELDS:
        assert core.same(baseline[field][:fork+1], intervention[field][:fork+1]), field
    assert core.same(baseline["innovations"][:common], intervention["innovations"][:common])
    prefix = sum(map(int, baseline["native_counts"][:fork]))
    held = pinned["intervention_hold_physics"]
    assert prefix == pinned["shared_prefix_physics"] == fork * held
    assert not baseline["ownership"].any() and np.flatnonzero(intervention["ownership"]).tolist() == [fork]
    assert int(intervention["intervention_index"]) == fork
    assert int(intervention["native_counts"][fork]) == int(intervention["intervention_physics"]) == held
    assert int(baseline["native_counts"][fork]) == held
    before, after = baseline["actions"][fork], intervention["actions"][fork]
    assert not core.same(before, after)
    assert core.same(intervention["candidate_command"], before)
    for actual in (intervention["reference_command"], intervention["simulator_command"],
                   intervention["next_states"][fork, 117:119]):
        assert core.same(after, actual)
    assert core.same(intervention["candidate_hidden_before"], baseline["hidden_before"][fork])
    assert core.same(intervention["innovation"], baseline["innovations"][fork])
    reference_carry_exact = core.same(intervention["reference_hidden_before"], baseline["hidden_before"][fork])
    archived_fork = core.read(core.ROOT / auth["fork_notes"][0])
    assert archived_fork == core.read(core.ROOT / auth["fork_notes"][1])
    assert archived_fork["prefix_bitwise"] and archived_fork["physics"] == prefix and archived_fork["index"] == fork
    snapshot = intervention["fork_integration"]
    fork_sha = core.sha(snapshot.tobytes())
    assert fork_sha == archived_fork["integration_sha256"] and snapshot.shape == (203,)
    assert core.same(snapshot[1:3], baseline["poses"][fork, :2])
    assert abs(float(snapshot[0] - baseline["initial_native_integration"][0]) - prefix * .002) < 1e-9
    assert archived_fork["t786"] == before.tolist() and archived_fork["t501"] == after.tolist()
    queries = [query(arm, fork, audit) for arm in records]
    assert queries[0] == queries[1] == queries[2] and len(queries[0]) == 4384
    outcomes = [terminal(arm, cap, audit) for arm in records]
    assert outcomes[0] == dict(physics=15755, collision=True, reached=False, timeout=False,
                               boundary=False, censored=False)
    assert outcomes[1] == outcomes[2] == dict(physics=18489, collision=False, reached=True, timeout=False,
                                             boundary=False, censored=False)
    guard()
    return dict(state="ARCHIVED_FIXED_NOISE_SINGLE_HOLD_PREFIX_VALIDATED", prefix_decisions=fork,
                prefix_physics=prefix, outcomes=outcomes, action={"baseline": before.tolist(),
                "intervention": after.tolist()}, first_distinct_decision=fork, intervention_physics=held,
                query_bytes=len(queries[0]), query_sha256=core.sha(queries[0]),
                prefix_digest_rows_sha256=core.sha(baseline["hold_sha256"][:fork].tobytes()),
                last_common_hold_sha256=baseline["hold_sha256"][fork-1].tobytes().hex(),
                fork_integration_sha256=fork_sha, baseline_standalone_fork_integration="fork_integration" in baseline,
                common_noise_rows=common, reference_carry_exact=reference_carry_exact,
                conditional_pairs=1, phase_one_pairs_eligible=0, native=0,
                native_physics_steps=0, model_calls=0, sampling_calls=0, optimizer_steps=0,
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
