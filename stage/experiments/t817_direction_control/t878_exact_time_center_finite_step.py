"""Qualify one exact-time center replay arm under the locked T872 contract."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import t871_narrow_coverage_ablation_inputs as inputs
import t872_narrow_coverage_finite_comparison as finite
from three_arm_backup import RECEIPT_STATE, sync


DOC = finite.DOC.with_name("t878_exact_time_center_finite_step")
RUN = finite.RUN.with_name(DOC.name)
supervisor = finite.supervisor


def center_rows(family):
    nominal_blocks = list(zip(family["nominal"]["rows"][::2],
                              family["nominal"]["rows"][1::2], strict=True))
    rows = [first for first, _ in nominal_blocks]
    assert len(rows) == 8 and all(b == a + 1 for a, b in nominal_blocks)
    assert [row * 100 for row in rows] == family["paired_start_steps"]
    assert all(entry["rows"] == rows for entry in family["perturbed"].values())
    return rows


def solve(auth, audit):
    selected = []

    def load_center(learner, actor, manifest, policy, guard):
        torch = learner.torch
        replay = []
        assert [family["family"] for family in manifest["families"]] == auth["families"]
        for family in manifest["families"]:
            guard()
            name = family["family"]
            assert family["qualified"] and family["labels_per_arm"] == 16
            rows = np.asarray(center_rows(family), dtype=np.int64)
            assert rows.tolist() == auth["center_rows"][name]
            entry = family["nominal"]
            record = inputs.load(entry["path"], entry["sha256"], policy, [], np)
            historical_rows = np.asarray(entry["rows"], dtype=np.int64)
            assert inputs.index(entry["path"], entry["sha256"], record, historical_rows) == entry
            stop = int(rows[-1]) + 1
            assert (record["native_counts"][:stop] == 100).all()
            states = record["states"][:stop]
            labels = record["actions"][rows]
            features = {key: value[rows] for key, value in finite.prior.recurrent_features(
                torch, actor, states
            ).items()}
            replay.append((states, rows, features, torch.from_numpy(labels).double()))
            selected.append(dict(family=name, block_weight=1/16, family_weight=1/2,
                                 **inputs.index(entry["path"], entry["sha256"], record, rows)))
        assert len(replay) == 2
        return replay, []

    assert sync.read(finite.DOC/"EXECUTION.json")["audit_pass"]
    assert sync.read(finite.DOC/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    historical = sync.read(finite.RUN/"main_result.json")
    assert historical["all_arms_qualified"]
    with patch.multiple(finite, ARMS=("nominal",), RUN=RUN, load_replay=load_center):
        result = finite.solve(auth, audit)
    for key in ("baseline_policy_sha256", "baseline_ppo", "ranks", "reconstruction_errors",
                "uncertainty", "advantages_sha256", "manifest_sha256"):
        assert result[key] == historical[key]
    assert result["duration_contract"]["proposals"] <= 1
    assert result["duration_contract"]["residual_corrections"] <= 2
    return dict(result, state="EXACT_TIME_CENTER_FINITE_STEP_MEASURED", center_inputs=selected,
                unique_center_labels=sum(len(family["rows"]) for family in selected))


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
