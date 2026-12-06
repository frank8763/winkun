"""Freeze identical time-aligned training labels for two response objectives."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import supervise_model_validation as supervisor
import t841_second_training_response as second
from three_arm_backup import RECEIPT_STATE, sync


DOC = second.DOC.with_name("t843_matched_response_manifest")
RUN = second.RUN.with_name("t843_matched_response_manifest")
ROOT = supervisor.ROOT
FAMILIES = (
    ("t819_old_training", second.first.DOC, second.first.RUN, second.first.original.PRIOR_RUN / "episode_00.npz", 95, 94),
    ("t829_retained_training", second.DOC, second.RUN, second.source.RUN / "episode_00.npz", 66, 65),
)
BRANCHES = ("negative", "positive")


def load(path):
    keys = ("states", "actions", "native_counts", "ownership", "hold_sha256", "initial", "goal", "policy", "end_flags")
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in keys}


def starts(record):
    duration = record["native_counts"].astype(np.int64)
    assert duration.ndim == 1 and len(duration) == len(record["actions"])
    assert np.all(duration > 0) and np.all(duration <= 100)
    return np.r_[np.int64(0), duration.cumsum()[:-1]]


def index_row(path, record, start, stop):
    labels = record["actions"][start:stop]
    return dict(path=str(path.relative_to(ROOT)), sha256=sync.file_sha(path),
                start_row=start, stop_row_exclusive=stop, complete_history_start_row=0,
                executable_f32_label_sha256=hashlib.sha256(labels.tobytes()).hexdigest(),
                last_hold_physics_steps=int(record["native_counts"][stop - 1]))


def measure_family(spec, auth):
    name, doc, run, nominal_path, cut, expect = spec
    assert sync.read(doc / "EXECUTION.json")["audit_pass"]
    assert sync.read(doc / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    result = sync.read(run / "main_result.json")
    assert result["family_qualified"] and result["cut_decision"] == cut
    nominal = load(nominal_path)
    assert nominal["policy"].item() == auth["policy_sha256"]
    assert not nominal["ownership"].any()
    all_records, all_paths = [], []
    for side in BRANCHES:
        path = run / f"{side}.npz"
        row = result["rows"][side]
        assert row["safe"] and sync.file_sha(path) == row["raw_sha256"]
        record = load(path)
        assert [int(i) for i in np.flatnonzero(record["ownership"])] == [cut]
        assert record["policy"].item() == nominal["policy"].item()
        for field in ("initial", "goal"):
            assert record[field].tobytes() == nominal[field].tobytes()
        assert record["states"][:cut + 1].tobytes() == nominal["states"][:cut + 1].tobytes()
        assert record["actions"][:cut].tobytes() == nominal["actions"][:cut].tobytes()
        assert record["hold_sha256"][:cut].tobytes() == nominal["hold_sha256"][:cut].tobytes()
        assert record["actions"][cut].tolist() == result["commands"][side]
        assert record["actions"].dtype == np.float32 and np.isfinite(record["actions"]).all()
        assert not record["end_flags"][:-1].any() and record["end_flags"][-1].tolist() == [False, True, False]
        assert int(record["native_counts"].sum()) == row["physics"]
        all_records.append(record)
        all_paths.append(path)

    start = cut + 1
    stop = min(len(record["actions"]) for record in all_records)
    assert stop - start == expect == result["paired_autonomous_rows"]
    pair_steps = starts(all_records[0])[start:stop]
    assert np.array_equal(pair_steps, starts(all_records[1])[start:stop])
    assert np.array_equal(pair_steps, starts(nominal)[start:stop])
    negative, positive = (record["actions"][start:stop] for record in all_records)
    unequal = positive.view(np.uint32) != negative.view(np.uint32)
    assert int(unequal.any(axis=1).sum()) == result["different_autonomous_rows"] == expect
    prediction = nominal["actions"][start:stop].astype(np.float64)
    e_negative, e_positive = prediction - negative, prediction - positive
    common_error = float(np.mean(np.square((e_negative + e_positive) * .5)))
    response_error = float(np.mean(np.square((e_positive - e_negative) * .5)))
    direct = (float(np.mean(np.square(e_negative))) + float(np.mean(np.square(e_positive)))) * .5
    assert np.isclose(direct, common_error + response_error, rtol=1e-13, atol=0)
    return dict(family=name, actor=auth["policy_sha256"], family_weight=.5, weight_per_pair=.5 / expect,
                forced_row=cut, paired_rows=expect,
                native_start_steps=pair_steps.tolist(),
                branch_records={side: index_row(path, record, start, stop)
                                for side, path, record in zip(BRANCHES, all_paths, all_records, strict=True)},
                archived_nominal_reference=index_row(nominal_path, nominal, start, stop),
                unpaired_tail_rows={side: len(record["actions"]) - stop for side, record in zip(BRANCHES, all_records, strict=True)},
                different_commands_by_axis=unequal.sum(axis=0).tolist(),
                max_response_by_axis=np.abs(positive.astype(np.float64) - negative).max(axis=0).tolist(),
                nominal_diagnostic=dict(common_mse=common_error, response_mse=response_error,
                                        ordinary=direct, response_weighted=.5 * common_error + 1.5 * response_error))


def solve(auth):
    isolated = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    families = []
    for family in FAMILIES:
        assert time.time() < auth["stop_epoch"]
        supervisor.check_resources()
        families.append(measure_family(family, auth))
    assert sum(family["paired_rows"] for family in families) == auth["expected_paired_rows"] == 159
    diagnostic = {key: sum(family["family_weight"] * family["nominal_diagnostic"][key] for family in families)
                  for key in ("common_mse", "response_mse", "ordinary", "response_weighted")}
    return dict(state="MATCHED_RESPONSE_DATA_MANIFEST_COMPLETE", families=families, objective_response_weights=[.5, .75],
                nominal_diagnostic_equal_family=diagnostic,
                native_physics_steps=0, optimizer_steps=0, model_calls=0,
                duration_contract=dict(native=0, physics=0, commands=0, archived_pairs=159),
                elapsed_seconds=time.monotonic() - started, isolation_sampled_seconds=isolated)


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
