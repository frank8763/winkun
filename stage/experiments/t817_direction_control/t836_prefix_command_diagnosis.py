"""Separate command fit on recorded histories from deployment-history divergence."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

import supervise_model_validation as supervisor
import t835_prefix_conditioning_pair as prior
from t822_new_command_identity import commands
from three_arm_backup import RECEIPT_STATE, sync


ROOT = prior.ROOT
DOC = prior.DOC.with_name("t836_prefix_command_diagnosis")
RUN = prior.RUN.with_name("t836_prefix_command_diagnosis")
ACTORS = ("parent", *prior.ARMS)


def metrics(actual, expected):
    assert actual.dtype == expected.dtype == np.float32 and actual.shape == expected.shape
    difference = actual.astype(np.float64) - expected
    changed = np.flatnonzero(np.any(actual.view(np.uint32) != expected.view(np.uint32), axis=1))
    return dict(rows=len(actual), different_rows=len(changed),
                first_different_decision=int(changed[0]) if changed.size else None,
                first_command_difference=difference[0].tolist(),
                mean_signed_difference_by_axis=difference.mean(axis=0).tolist(),
                rmse_by_axis=np.sqrt(np.mean(difference ** 2, axis=0)).tolist(),
                max_abs_by_axis=np.abs(difference).max(axis=0).tolist())


def closed_summary(record, source):
    counts = record["native_counts"]
    edges = np.r_[0, counts.cumsum()]
    crossed = np.flatnonzero(record["max_abs_xy"] > 7)
    first_bin = edges[crossed[0]:crossed[0] + 2].tolist() if crossed.size else None
    n = min(len(counts), len(source["states"]))
    assert np.array_equal(record["poses"][0], source["poses"][0])
    assert np.array_equal(counts[:n - 1], source["native_counts"][:n - 1])
    distance = np.linalg.norm(record["poses"][:n, :2] - source["poses"][:n, :2], axis=1)
    first = np.flatnonzero(distance > 0)
    pose_divergence = int(edges[first[0]]) if first.size else None
    return dict(first_sampled_pose_divergence_step=pose_divergence,
                max_sampled_position_difference_m=float(distance.max()),
                first_boundary_interval=first_bin, terminal_step=int(edges[-1]))


def read_record(path, fields):
    with np.load(path, allow_pickle=False) as record:
        return {field: record[field] for field in fields}


def solve(auth):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    assert sync.read(prior.DOC / "EXECUTION.json")["audit_pass"]
    assert sync.read(prior.DOC / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    prior_result = sync.read(prior.RUN / "main_result.json")
    parent = sync.read(prior.PARENT / "main_result.json")["checkpoints"]["U"]
    checkpoints = {"parent": parent, **prior_result["checkpoints"]}
    _, logic, _, _ = prior.prefix.donor.study.modules()
    learner = logic.L
    torch = learner.torch

    def forbid(*_args, **_kwargs):
        raise RuntimeError("Offline command diagnosis cannot step native physics or update a model")

    logic.Native.start = logic.Native.collect = forbid
    torch.autograd.grad = torch.Tensor.backward = torch.optim.Adam.step = forbid
    actors = {}
    for name in ACTORS:
        saved = checkpoints[name]
        path = prior.PARENT / "U.pt" if name == "parent" else prior.RUN / f"{name}.pt"
        assert sync.file_sha(path) == saved["file_sha256"]
        state = torch.load(path, map_location="cpu", weights_only=True)
        assert learner.M.digest(state) == saved["state_sha256"]
        actor = learner.make_actor()
        learner.set_adapters(actor, state["adapters"])
        assert actor.phash() == saved["policy_sha256"]
        actors[name] = actor.requires_grad_(False)

    decisions = 0

    def predict(actor, states):
        nonlocal decisions
        assert time.time() < auth["stop_epoch"]
        supervisor.check_resources()
        decisions += len(states)
        assert decisions <= auth["max_forward_decisions"]
        return commands(actor, torch, states)

    main = sync.read(prior.prefix.RUN / "main_result.json")
    expected = (143, 142, 142)
    recorded = []
    for index, ((source_file, _), row, count) in enumerate(zip(prior.prefix.SOURCES, main["rows"], expected, strict=True)):
        source = read_record(source_file, ("states", "poses", "actions", "locations", "native_counts", "policy"))
        replay = read_record(prior.prefix.RUN / f"prefix_{index:02d}.npz", ("states", "actions"))
        original = source["states"][:count]
        achieved = original.copy()
        achieved[:, prior.GOALS] = replay["states"][:, prior.GOALS]
        assert len(replay["states"]) == count and row["safe"]
        label = replay["actions"]
        assert np.array_equal(source["actions"][:count], label)
        mode = source["locations"][:count].clip(-1, 1).astype(np.float32)
        fixed_predictions = {}
        out = dict(task=row["task"], source_policy=source["policy"].item(),
                   source_mode_vs_executed_label=metrics(mode, label), histories={})
        for goal, states in zip(prior.ARMS, (original, achieved), strict=True):
            fixed_predictions[goal] = {name: predict(actor, states) for name, actor in actors.items()}
            out["histories"][goal] = {name: metrics(predicted, label)
                                      for name, predicted in fixed_predictions[goal].items()}
        same_source = [name for name, saved in checkpoints.items() if saved["policy_sha256"] == out["source_policy"]]
        assert all(mode.tobytes() == fixed_predictions["original_goal"][name].tobytes() for name in same_source)
        out["same_source_goal_effect"] = {name: metrics(fixed_predictions["achieved_goal"][name], mode)
                                          for name in same_source}
        recorded.append(out)
        if index == 0:
            first_source, first_achieved, first_label = source, achieved, label
            first_fixed = fixed_predictions["achieved_goal"]

    induced = []
    for i, name in enumerate(ACTORS):
        row = prior_result["rows"][i]
        path = prior.RUN / f"episode_{i:02d}.npz"
        assert row["arm"] == name and row["task"] == prior.SHORT
        assert sync.file_sha(path) == row["raw_sha256"]
        record = read_record(path, ("states", "poses", "actions", "native_counts", "max_abs_xy"))
        assert len(record["states"]) == row["decisions"] and int(record["native_counts"].sum()) == row["physics"]
        assert np.array_equal(record["states"][0], first_achieved[0])
        common = min(len(first_label), len(record["states"]))
        observation_diff = np.flatnonzero(np.any(record["states"][:common] != first_achieved[:common], axis=1))
        out = dict(arm=name, **closed_summary(record, first_source), cross_actor={}, history_effect={},
                   first_different_observation=int(observation_diff[0]) if observation_diff.size else None)
        for other, actor in actors.items():
            predicted = predict(actor, record["states"])
            if name == other:
                assert predicted.tobytes() == record["actions"].tobytes()
            out["cross_actor"][other] = metrics(predicted[:common], first_label[:common])
            out["history_effect"][other] = metrics(predicted[:common], first_fixed[other][:common])
        induced.append(out)

    return dict(state="PREFIX_COMMAND_DIAGNOSIS_COMPLETE", recorded=recorded, induced=induced,
                forward_decisions=decisions, native_physics_steps=0, optimizer_steps=0,
                duration_contract=dict(native=0, physics=0, commands=0),
                elapsed_seconds=time.monotonic() - started, isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = sync.read(DOC / "AUTHORIZATION.json")
    if args.supervise:
        supervisor.DOC, supervisor.RUN = DOC, RUN
        supervisor.ENTRY = Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        result = solve(auth)
        role = "audit" if args.audit else "main"
        with (RUN / f"{role}_result.json").open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
