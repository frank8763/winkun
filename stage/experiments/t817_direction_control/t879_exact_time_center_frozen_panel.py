"""Evaluate one qualified center correction and reuse the audited perturbation arms."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import t873_narrow_coverage_frozen_panel as panel
import t878_exact_time_center_finite_step as finite
from three_arm_backup import RECEIPT_STATE, sync


DOC = finite.DOC.with_name("t879_exact_time_center_frozen_panel")
RUN = finite.RUN.with_name(DOC.name)
supervisor = finite.supervisor
REQUESTS = tuple((task, "nominal") for task in panel.TASKS)


def prior_panel():
    for folder in (panel.DOC, panel.reference.DOC, panel.prior.PROVENANCE):
        assert sync.read(folder / "EXECUTION.json")["audit_pass"]
        assert sync.read(folder / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    sparse = sync.read(panel.RUN / "main_result.json")
    full = sync.read(panel.reference.RUN / "main_result.json")
    provenance = sync.read(panel.prior.PROOF)
    assert sparse["decision"]["state"] == "COMPLETE_PANEL"
    assert [(row["task"], row["arm"]) for row in sparse["rows"]] == list(panel.REQUESTS)
    assert [(row["task"], row["arm"]) for row in full["rows"]] == list(panel.reference.REQUESTS)
    assert [row["task"] for row in sparse["baseline_archive"]] == list(panel.TASKS)
    seen = {row["policy_sha256"] for result in (sparse, full) for row in result["candidates"].values()}
    seen.update(row["policy_sha256"] for rows in provenance["panels"].values() for row in rows)
    return sparse, sorted(seen)


def solve(auth, audit):
    archived, evaluated = prior_panel()
    assert evaluated == auth["existing_evaluated_policy_hashes"]
    assert auth["candidates"]["nominal"] not in evaluated
    assert not archived["missing"]
    reused = [row for row in archived["rows"] if row["arm"] != "nominal"]
    previous_center = [row for row in archived["rows"] if row["arm"] == "nominal"]

    with patch.multiple(panel.finite, DOC=finite.DOC, RUN=finite.RUN):
        with patch.multiple(panel, RUN=RUN, ARMS=("nominal",), REQUESTS=REQUESTS,
                            assess=lambda *_: None):
            result = panel.solve(auth, audit)
    baseline = {row["task"]: row for row in result["baseline_archive"]}
    assert list(baseline.values()) == archived["baseline_archive"]
    combined = result["rows"] + reused
    decision = panel.assess(combined, baseline)
    return dict(result, state="EXACT_TIME_CENTER_FROZEN_PANEL_MEASURED", decision=decision,
                reused_perturbation_rows=reused, earlier_center_rows=previous_center,
                earlier_decision=archived["decision"])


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
