"""Lock training-only command pairs and separate sampled from no-noise diagnostics."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import t868_wide_sampled_response_pairs as paired
from three_arm_backup import RECEIPT_STATE, sync


DOC = paired.DOC.with_name("t869_sampled_response_label_contract")
RUN = paired.RUN.with_name("t869_sampled_response_label_contract")
supervisor = paired.supervisor
ROOT = supervisor.ROOT


def digest(values):
    return hashlib.sha256(values.tobytes()).hexdigest()


def summarize(auth, family, index, np):
    cut = family["cut_decision"]
    task = family["task"]
    assert family["qualified"] and task == auth["training_root_order"][index]
    traces, entries = [], {}
    for side in paired.SIDES:
        row = family["rows"][side]
        path = paired.RUN/f"episode_{index:02d}_{side}.npz"
        assert row["safe"] and not (row["collision"] or row["boundary"] or row["timeout"])
        assert sync.file_sha(path) == row["raw_sha256"]
        with np.load(path, allow_pickle=False) as archive:
            raw = {key: archive[key] for key in ("policy", "task", "seed", "ownership", "stochastic",
                                                "actions", "states", "native_counts", "raw_actions",
                                                "locations", "innovations", "end_flags")}
        assert raw["policy"].item() == auth["policy_sha256"] and raw["task"].item() == task
        assert raw["seed"].tolist() == [auth["seeds"][index], -1] and raw["stochastic"].all()
        assert np.flatnonzero(raw["ownership"]).tolist() == [cut]
        assert raw["end_flags"][-1].tolist() == [False, True, False]
        assert int(raw["native_counts"].sum()) == row["physics"]
        assert raw["actions"].dtype == np.float32
        assert np.array_equal(raw["states"][1:,117:119], raw["actions"][:-1])
        traces.append(raw)
        entries[side] = dict(path=str(path.relative_to(ROOT)), sha256=row["raw_sha256"])

    start = cut+1
    stop = min(len(raw["actions"]) for raw in traces)
    pairs = stop-start
    assert pairs == auth["expected_pair_rows"][index] == family["paired_autonomous_rows"]
    times = [np.r_[0, raw["native_counts"].astype(np.int64).cumsum()[:-1]][start:stop] for raw in traces]
    assert np.array_equal(times[0], times[1])
    negative, positive = traces
    z = negative["innovations"][start:stop]
    assert z.tobytes() == positive["innovations"][start:stop].tobytes()
    actual = np.stack([raw["actions"][start:stop] for raw in traces])
    means = np.stack([raw["locations"][start:stop] for raw in traces])
    samples = np.stack([raw["raw_actions"][start:stop] for raw in traces])
    assert (means+.05*z).tobytes() == samples.tobytes()
    assert samples.clip(-1,1).astype(np.float32).tobytes() == actual.tobytes()
    actual_delta = actual[1].astype(np.float64)-actual[0]
    raw_delta, mean_delta = samples[1]-samples[0], means[1]-means[0]
    residual = np.abs(raw_delta-mean_delta).max(axis=0)
    assert (residual <= 4*np.finfo(np.float64).eps).all()
    center = means.clip(-1,1).astype(np.float32)
    center_delta = center[1].astype(np.float64)-center[0]
    different = actual[1].view(np.uint32) != actual[0].view(np.uint32)
    assert int(different.any(axis=1).sum()) == family["different_autonomous_rows"]
    for i, (side, raw) in enumerate(zip(paired.SIDES,traces,strict=True)):
        entries[side].update(executed_command_sha256=digest(actual[i]), full_causal_states_sha256=digest(raw["states"][:stop]),
                             unpaired_tail=len(raw["actions"])-stop)
    return dict(task=task, rows=[start,stop], pairs=pairs, pair_start_steps=times[0].tolist(),
                per_pair_weight_denominator=2*pairs, full_family_weight=.5, sources=entries,
                actual_different_per_axis=different.sum(axis=0).tolist(),
                mean_clip_different_per_axis=(center[1].view(np.uint32)!=center[0].view(np.uint32)).sum(axis=0).tolist(),
                actual_vs_mean_clip_response_change=(actual_delta!=center_delta).sum(axis=0).tolist(),
                actual_response_max_abs=np.abs(actual_delta).max(axis=0).tolist(),
                response_difference_max_abs=np.abs(actual_delta-center_delta).max(axis=0).tolist(),
                raw_sample_saturated=(np.abs(samples)>1).sum(axis=(0,1)).tolist(),
                raw_minus_mean_response_residual=residual.tolist())


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    deadline = min(auth["stop_epoch"], time.time()+limit)
    assert sync.read(paired.DOC/"EXECUTION.json")["audit_pass"]
    assert sync.read(paired.DOC/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    parent = sync.read(paired.RUN/"main_result.json")
    assert parent["both_families_qualified"] and parent["policy_sha256"] == auth["policy_sha256"]
    assert len(parent["families"]) == len(auth["expected_pair_rows"]) == 2

    import numpy as np

    rows = []
    for index, family in enumerate(parent["families"]):
        paired.wide.prior.guarded(deadline)
        rows.append(summarize(auth, family, index, np))
    encoded = json.dumps(rows, sort_keys=True, separators=(",",":"), allow_nan=False).encode()
    count = sum(row["pairs"] for row in rows)
    assert count == sum(auth["expected_pair_rows"])
    return dict(state="WIDE_SAMPLED_RESPONSE_LABELS_LOCKED", families=rows,
                executed_labels=True, counterfactual_mean_is_diagnostic=True,
                response_weights=[.5,.75], source_manifest_sha256=hashlib.sha256(encoded).hexdigest(),
                native_physics_steps=0, optimizer_steps=0, model_calls=0,
                duration_contract=dict(native=0, physics=0, commands=0, archived_pairs=count),
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolation)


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
        result = solve(auth, args.audit)
        role = "audit" if args.audit else "main"
        with (RUN/f"{role}_result.json").open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
