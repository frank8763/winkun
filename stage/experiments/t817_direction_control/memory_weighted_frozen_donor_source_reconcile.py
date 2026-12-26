"""Reconcile pinned T786 donor metadata with existing T501 controls."""

import argparse
from pathlib import Path
import time

import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "frozen_donor_source_reconcile"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
VERIFIED = "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"


def read_source(item, role):
    doc = core.DOC.parent / item["block"]
    run = core.BASE_RUN.parent / item["block"]
    assert core.read(doc / "EXECUTION.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    receipt = core.read(doc / "BACKUP_READBACK_RECEIPT.json")
    index_path = doc / "RESTORE_INDEX.json"
    assert receipt["state"] == VERIFIED and receipt["restore_index"]["sha256"] == core.sha(index_path.read_bytes())
    members = {entry["path"]: entry["sha256"] for entry in core.read(index_path)["members"]}
    paths = (run / "INPUT_CONTRACT.json", run / f"{role}_result.json")
    for path in paths:
        assert members[str(path.relative_to(core.ROOT))] == core.sha(path.read_bytes())
    jobs, report = (core.read(path) for path in paths)
    if "tasks" in jobs:
        jobs = {name: record["job"] for name, record in jobs["tasks"].items()}
    else:
        jobs = {jobs["id"]: jobs}
    assert set(jobs) == set(item["tasks"])
    rows = report.get("rows")
    if rows is None:
        rows = [report["row"]] if "row" in report else [dict(report["outcome"], task=report["task"],
                                                            raw_sha256=report["record_sha256"])]
    assert set(jobs) == {row["task"] for row in rows} and report.get("missing", []) == []
    return jobs, rows, report, members, run


def verify(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    role = "audit" if audit else "main"
    deadline = min(auth["stop_epoch"], time.time()+auth[f"{role}_limit_s"])
    guard = make_guard(deadline-5, audit=True)
    counterpart = {key: core.read(core.ROOT / paths[role]) for key, paths in auth["counterpart"].items()}
    records = []
    for item in auth["sources"]:
        guard()
        jobs, rows, report, members, run = read_source(item, role)
        policy = report.get("policy_sha256")
        if policy is None:
            assert item["block"] == "t837_deterministic_donor_goal"
            policy = core.read(core.DOC.parent / item["block"] / "AUTHORIZATION.json")["source_policy_sha256"]
        assert policy == auth["t786_sha256"] and report["optimizer_steps"] == 0
        archive_rows = {value: key for key, value in members.items()
                        if key.startswith(str(run.relative_to(core.ROOT))+"/") and key.endswith(".npz")}
        for row in rows:
            task = row["task"]
            job = jobs[task]
            initial = job["initial_contract"]
            mode = item["mode"]
            if mode == "deterministic":
                assert "seed" not in row and "seed" not in report
                if item["block"] == "t847_t786_old_training_nominal":
                    assert job.get("mode") is None and report["same_actor_training_control_qualified"]
                else:
                    assert job["mode"] == "deterministic"
            else:
                # T866 runs the archived innovation stream over a deterministic reset job.
                assert "seed" in row or "seed" in report
            cap = job["case"]["step_cap"]
            assert 0 < row["physics"] <= cap and (not row["timeout"] or row["physics"] == cap)
            assert report.get("scene_sha256", initial["scene_sha256"]) == initial["scene_sha256"]
            safe = row["goal"] and not (row["collision"] or row["timeout"] or row["boundary"])
            assert safe == row["safe"] and row["raw_sha256"] in archive_rows
            control = item["matches"].get(task) if safe and mode == "deterministic" else None
            if control in ("narrow_short", "off_axis_short"):
                match = counterpart[control]
                assert match["archived_t786"]["raw_sha256"] == row["raw_sha256"]
                t501 = match["t501"] if control == "narrow_short" else match["rows"][0]
                assert t501["safe"]
            if control == "old_nominal":
                match = counterpart[control]
                assert match["nominal"][0]["safe"] and match["nominal"][1]["safe"]
                assert match["nominal"][1]["physics"] == row["physics"]
                assert initial == auth["old_nominal_identity"] and row["raw_sha256"] == auth["old_nominal_sha256"]
            records.append(dict(source=item["block"], task=task, parent=job.get("source_reset_id", task),
                                mode=mode, identity=initial, clock=cap, physics=row["physics"], safe=safe,
                                reached=row["goal"], collision=row["collision"], timeout=row["timeout"],
                                boundary=row["boundary"], missing=False, raw_sha256=row["raw_sha256"],
                                raw_archive_member=archive_rows[row["raw_sha256"]], t501_control=control))
    deterministic = [row for row in records if row["mode"] == "deterministic"]
    sampled = [row for row in records if row["mode"] == "sampled"]
    deterministic_safe = [row for row in deterministic if row["safe"]]
    same_goal = [row for row in deterministic if row["source"] == "t864_wide_training_root_qualification"]
    assert len(same_goal) == 2
    guard()
    return dict(state="FROZEN_DONOR_SOURCE_RECONCILED", rows=records,
                deterministic_rows=len(deterministic), sampled_rows=len(sampled),
                deterministic_safe=len(deterministic_safe), sampled_safe=sum(row["safe"] for row in sampled),
                missing_t501_safe_controls=[row["source"] for row in deterministic_safe if row["t501_control"] is None],
                wide_two_resets_share_goal=same_goal[0]["identity"]["goal_xy"] == same_goal[1]["identity"]["goal_xy"],
                native_initializations=0, native=0, native_physics_steps=0, model_calls=0, sampling_calls=0,
                optimizer_steps=0, elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolated)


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
