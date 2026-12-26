"""Qualify the available evidence from a fixed historical training contrast."""

import argparse
import math
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "t792_archive_qualification"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor


def load(relative):
    return core.read(core.ROOT / relative)


def terminal(record, audit):
    counts = record["native_counts"]
    flags = record["end_flags"]
    assert flags.shape == (len(counts), 3)
    assert (counts[:-1] == 100).all() and 0 < counts[-1] <= 100
    assert not flags[:-1].any() and flags[-1].sum() == 1
    physics = sum(map(int, counts)) if audit else int(counts.sum())
    assert 0 < physics <= 23_334
    collision, goal, timeout = map(bool, flags[-1])
    assert not timeout or physics == 23_334
    boundary = bool("max_abs_xy" in record and (record["max_abs_xy"] > 7.).any())
    return dict(physics=physics, collision=collision, goal=goal, timeout=timeout, boundary=boundary,
                safe=goal and not collision and not timeout and not boundary)


def identity(record):
    return dict(scene_sha256=bytes(record["scene_sha256"]).hex(),
                integration_sha256=core.sha(record["initial_native_integration"].tobytes()),
                initial120_sha256=core.sha(record["states"][0].tobytes()),
                goal_xy=record["task_goal_xy"].tolist())


def first_command(location, innovation, sigma, audit):
    assert location.shape == innovation.shape == (2,)
    if audit:
        raw = [float(mean) + sigma * float(noise) for mean, noise in zip(location, innovation, strict=True)]
        return np.array([max(-1., min(1., value)) for value in raw], dtype=np.float32)
    return (location + sigma * innovation).clip(-1., 1.).astype(np.float32)


def nominal(auth, manifest, guard, audit):
    initial = manifest["initial_contract"]
    rows, starts = [], []
    for path in auth["nominal"]:
        guard()
        with np.load(core.ROOT / path, allow_pickle=False) as episode:
            assert identity(episode) == initial
            assert not episode["states"][0, 117:119].any()
            assert not episode["stochastic"].any()
            rows.append(terminal(episode, audit))
            starts.append((episode["locations"][0], episode["poses"][0, :2].tolist(), episode["actions"][0]))
    assert all(row["safe"] for row in rows)
    assert starts[0][1] == starts[1][1]
    return rows, starts


def verify(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    start = time.monotonic()
    role = "audit" if audit else "main"
    guard = make_guard(min(auth["stop_epoch"], time.time() + auth[f"{role}_limit_s"]) - 5, audit=True)
    sources = auth["sources"]
    manifest, t666, t669 = (load(sources[key]) for key in ("manifest", "t666", "t669"))
    original_audit, remote, old, panel = (load(sources[key]) for key in
                                         ("seed_zero_audit", "seed_zero_remote", "old_ledger", "panel"))
    assert manifest["id"] == original_audit["task"] == panel["result"]["task"] == "dev_task6_20"
    assert manifest["job"]["case"]["step_cap"] == 23_334 and manifest["sigma"] == .05
    manifest_policies = load(sources["north_auth"])["policies"]
    t501_reference = next(row for row in t666["eight_model_loaders_checked"]
                          if row["id"] == manifest["id"] and row["which"] == "reference")
    assert t501_reference["hash"] == manifest_policies[0]
    assert t669["sigma05_variant_weights_exact_T501"]
    assert t669["variant_policy_hash"] == manifest["t501_behavior_policy_hash"]
    assert original_audit["state"] == "PASS" and original_audit["policy_hash"] == manifest_policies[1]
    assert original_audit["candidate_sha256"] == manifest["candidate"]["sha256"]
    assert remote["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    assert panel["independent_audit"] and not panel["result"]["heldout_used"]
    assert old["initial_contract"] == manifest["initial_contract"]
    prior = load(sources["north_roots"])
    north = next(root for root in prior["roots"] if root["id"] == "train_endpoint_north_turn")
    with np.load(core.ROOT / auth["north_record"], allow_pickle=False) as north_episode:
        north_identity = dict(scene_sha256=north_episode["scene"].item(),
                              integration_sha256=core.sha(north_episode["initial_native_integration"].tobytes()),
                              initial120_sha256=core.sha(north_episode["states"][0].tobytes()),
                              goal_xy=north_episode["goal"].tolist())
    initial = manifest["initial_contract"]
    assert north_identity["integration_sha256"] != initial["integration_sha256"]
    assert north_identity["initial120_sha256"] != initial["initial120_sha256"]
    assert north_identity["goal_xy"] == north["goal"] and north["cap"] != manifest["job"]["case"]["step_cap"]
    nominal_rows, nominal_start = nominal(auth, manifest, guard, audit)
    assert nominal_rows[1]["physics"] == 18_667
    first, tails = [], []
    for expected, old_row, manifest_row, path in zip(panel["result"]["paired"], old["archived"],
                                                     manifest["seeds"], auth["noisy_t786"], strict=True):
        guard()
        seed = manifest_row["seed"]
        assert expected["seed"] == seed and expected["old_safe"] == old_row["safe"]
        assert expected["old_terminal"] == manifest_row["old_terminal"]
        assert old_row["physics"] == manifest_row["physics"]
        assert expected["sha256"] == auth["inputs_sha256"][path]
        with np.load(core.ROOT / path, allow_pickle=False) as episode:
            assert identity(episode) == initial
            assert episode["seed"].tolist() == seed and episode["task"].item() == manifest["id"]
            assert episode["policy"].item() == manifest_policies[1] and episode["step_cap"].item() == 23_334
            assert episode["record_origin"].item() == "LIVE_NATIVE"
            assert core.same(episode["sigma"], np.asarray([.05, .05]))
            row = terminal(episode, audit)
            assert all(row[key] == expected["current"][key] for key in row)
            xs = episode["locations"][0], episode["innovations"][0], episode["actions"][0]
            assert core.same(xs[0], nominal_start[1][0])
            assert core.same(first_command(xs[0], xs[1], manifest["sigma"], audit), xs[2])
            if seed == original_audit["seed"]:
                assert original_audit["t501"] == old_row and all(row[k] == original_audit["t786"][k] for k in row)
                estimate = first_command(nominal_start[0][0], xs[1], manifest["sigma"], audit)
                first = dict(t501_derived=estimate.tolist(), t786_archived=xs[2].tolist(),
                             predicted_distinct=not core.same(estimate, xs[2]),
                             actual_t501_first_command=None, verified_common_hold_count=None)
        tails.append(dict(seed=seed, t501={key: old_row[key] for key in row}, t786=row))

    counts = dict(both_safe=0, neither_safe=0, t501_only=0, t786_only=0)
    for pair in tails:
        outcomes = tuple(pair[branch]["safe"] for branch in ("t501", "t786"))
        counts[{(True, True): "both_safe", (False, False): "neither_safe",
                (True, False): "t501_only", (False, True): "t786_only"}[outcomes]] += 1
    guard()
    return dict(state="T792_ARCHIVE_CONTRAST_CHECKED", nominal=nominal_rows, matched_noise_pairs=tails,
                matched_noise_counts=counts, decision_zero=first, families=1,
                north_reset_separated=True, shared_scene=north_identity["scene_sha256"] == initial["scene_sha256"],
                start_separation_m=round(math.dist(nominal_start[0][1], north["start"]), 7),
                goal_separation_m=round(math.dist(initial["goal_xy"], north["goal"]), 7),
                deterministic_new_families=0, same_prefix_terminal_pairs=0,
                native=0, native_physics_steps=0, model_calls=0, sampling_calls=0, optimizer_steps=0,
                elapsed_seconds=time.monotonic()-start, isolation_sampled_seconds=isolated)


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
