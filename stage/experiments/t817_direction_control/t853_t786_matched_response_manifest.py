"""Lock the same archived T786 pairs for both finite-step replay objectives."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import supervise_model_validation as supervisor
from t843_matched_response_manifest import BRANCHES, index_row, load, starts
from three_arm_backup import RECEIPT_STATE, sync


ROOT = supervisor.ROOT
DOC = ROOT / "stage/docs/day_20261206/t853_t786_matched_response_manifest"
RUN = ROOT / "stage/runs/t817_direction_control/t853_t786_matched_response_manifest"
SOURCE_DOC = DOC.with_name("t850_t786_two_response_families")
SOURCE_RUN = RUN.with_name("t850_t786_two_response_families")
PRESSURE = DOC.with_name("t852_independent_seed_pressure")
NOMINAL = {
    "old": RUN.with_name("t847_t786_old_training_nominal") / "episode_00.npz",
    "short": RUN.with_name("t837_deterministic_donor_goal") / "episode_00.npz",
}


def family_manifest(family, policy):
    name, cut = family["name"], family["cut_decision"]
    expected = {"old": (93, 94), "short": (65, 66)}[name]
    assert (cut, family["paired_autonomous_rows"]) == expected
    assert family["qualified"] and family["matched_command"]
    nominal_path = NOMINAL[name]
    nominal = load(nominal_path)
    assert nominal["policy"].item() == policy and not nominal["ownership"].any()
    paths = [SOURCE_RUN / f"{name}_{side}.npz" for side in BRANCHES]
    records = []
    for side, path in zip(BRANCHES, paths, strict=True):
        record = load(path)
        row = family["rows"][side]
        assert sync.file_sha(path) == row["raw_sha256"] and row["safe"]
        assert not (row["boundary"] or row["collision"] or row["timeout"])
        assert record["policy"].item() == policy
        assert np.flatnonzero(record["ownership"]).tolist() == [cut]
        for field in ("initial", "goal"):
            assert record[field].tobytes() == nominal[field].tobytes()
        assert record["states"][:cut + 1].tobytes() == nominal["states"][:cut + 1].tobytes()
        for field in ("actions", "hold_sha256", "native_counts"):
            assert record[field][:cut].tobytes() == nominal[field][:cut].tobytes()
        assert record["actions"][cut].tolist() == family["commands"][side]
        assert record["actions"].dtype == np.float32 and np.isfinite(record["actions"]).all()
        assert not record["end_flags"][:-1].any()
        assert record["end_flags"][-1].tolist() == [False, True, False]
        assert int(record["native_counts"].sum()) == row["physics"]
        records.append(record)
    start = cut + 1
    stop = min(len(record["actions"]) for record in records)
    steps = starts(records[0])[start:stop]
    assert not any(record["ownership"][start:stop].any() for record in records)
    assert np.array_equal(steps, starts(records[1])[start:stop])
    negative, positive = (record["actions"][start:stop] for record in records)
    distinct = positive.view(np.uint32) != negative.view(np.uint32)
    assert int(distinct.any(axis=1).sum()) == stop - start == expected[1] == family["different_autonomous_rows"]
    return dict(family=name, task=family["task"], policy_sha256=policy, family_weight=.5,
                pair_weight_denominator=2 * (stop - start), pairs=stop - start, forced_row=cut,
                pair_start_steps=steps.tolist(), different_by_axis=distinct.sum(axis=0).tolist(),
                nominal_path=str(nominal_path.relative_to(ROOT)), nominal_sha256=sync.file_sha(nominal_path),
                branch_label_index={side: index_row(path, record, start, stop)
                                    for side, path, record in zip(BRANCHES, paths, records, strict=True)},
                unpaired_tail={side: len(record["actions"]) - stop
                               for side, record in zip(BRANCHES, records, strict=True)})


def solve(auth):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    for folder in (SOURCE_DOC, PRESSURE):
        assert sync.read(folder / "EXECUTION.json")["audit_pass"]
        assert sync.read(folder / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    source = sync.read(SOURCE_RUN / "main_result.json")
    assert source["both_families_qualified"] and source["policy_sha256"] == auth["policy_sha256"]
    families = []
    for family in source["families"]:
        supervisor.check_resources()
        assert time.time() < auth["stop_epoch"]
        families.append(family_manifest(family, source["policy_sha256"]))
    assert [row["family"] for row in families] == ["old", "short"]
    assert sum(row["pairs"] for row in families) == auth["expected_paired_rows"] == 160
    encoded = json.dumps(families, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return dict(state="T786_MATCHED_RESPONSE_MANIFEST_COMPLETE", train_only=True, families=families,
                manifest_sha256=hashlib.sha256(encoded).hexdigest(), objective_response_weights=[.5, .75],
                native_physics_steps=0, optimizer_steps=0, model_calls=0,
                duration_contract=dict(native=0, physics=0, commands=0, archived_pairs=160),
                elapsed_seconds=time.monotonic() - started, isolation_sampled_seconds=isolation)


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
