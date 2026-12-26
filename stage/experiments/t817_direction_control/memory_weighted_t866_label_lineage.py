"""Trace the two archived T866 label sources without reading episodes or models."""

import argparse
import os
from pathlib import Path
import time
from unittest.mock import patch

from memory_weighted_hold_guard import make_guard
from memory_weighted_north_suffix_path_alignment_resource_recovery import supervise_role
from memory_weighted_t786_original_training_lineage import verified_index
import supervise_model_validation as supervisor
from three_arm_backup import ROOT, sync


DOC = ROOT / "stage/docs/day_20261206/memory_weighted_fork/t866_label_lineage"
RUN = ROOT / "stage/runs/t817_direction_control/memory_weighted_fork" / DOC.name
CLOCK_FIELDS = {"isolation_sampled_seconds", "elapsed_seconds"}


def read_record(spec, role):
    members = verified_index(ROOT / spec["index"], ROOT / spec["receipt"])
    paths = [spec[key] for key in (role, "auth") if key in spec]
    for path in paths:
        assert members[path] == sync.file_sha(ROOT / path), path
    contract = sync.read(ROOT / spec["auth"]) if "auth" in spec else None
    summary = sync.read(ROOT / spec[role]) if role in spec else None
    if summary is not None:
        summary = {key: value for key, value in summary.items() if key not in CLOCK_FIELDS}
    return members, contract, summary


def verify_reference(members, path, digest, consumer):
    assert members[path] == digest == consumer["inputs_sha256"][path], path
    return {"path": path, "sha256": digest}


def classify(auth, role, isolated):
    started = time.monotonic()
    guard = make_guard(min(auth["stop_epoch"], time.time() + auth[f"{role}_limit_s"]) - 5, audit=True)
    docs = {}
    for label, spec in auth["records"].items():
        guard()
        docs[label] = read_record(spec, role)

    _, _, prior = docs["lineage"]
    assert prior["eligible_training_roots"] == prior["eligible_missing_arms"] == 0
    tasks = [root["task"] for root in prior["roots"]]
    assert len(tasks) == 2 and all(root["earliest_role"] == "FROZEN_FULLFIELD24" for root in prior["roots"])
    wide_index, _, wide = docs["T866"]
    _, source_auth, source = docs["source"]
    assert source["next_qualification"]["shared_training_goal"] == prior["roots"][0]["fullfield_goal_xy"]
    assert prior["roots"][0]["fullfield_goal_xy"] == prior["roots"][1]["fullfield_goal_xy"]
    sources = []
    for task in tasks:
        pair, = (pair for pair in source_auth["pairs"] if pair[0]["task"] == task)
        row, = (row for row in source["rows"] if row["task"] == task)
        wide_row, = (item for item in wide["rows"] if item["task"] == task)
        sampled = pair[1]
        assert sampled["task"] == task and sampled["safe"] and sampled["seed"] == wide_row["seed"]
        assert sampled["physics"] == wide_row["physics"] and wide_row["safe"]
        assert sampled["path"] == row["sampled"]["source"] and sampled["sha256"] == row["sampled"]["sha256"]
        reference = verify_reference(wide_index, sampled["path"], wide_row["raw_sha256"], source_auth)
        sources.append(dict(reference, task=task, labels=row["sampled"]["rows"]))
    assert sum(row["labels"] for row in sources) == source["training_rows"] == 583

    fit_index, fit_auth, fit = docs["fit"]
    native_index, native_auth, native = docs["native"]
    _, transfer_auth, transfer = docs["transfer"]
    for parent, child in (("source", "fit"), ("fit", "native"), ("native", "transfer"), ("source", "transfer")):
        registered_main = auth["records"][parent]["main"]
        verify_reference(docs[parent][0], registered_main, docs[parent][0][registered_main], docs[child][1])
    for item in sources:
        verify_reference(wide_index, item["path"], item["sha256"], fit_auth)
    assert fit_auth["source_policy"] == prior["frozen_policy_sha256"]
    assert fit["qualification"] == native_auth["qualification"] == source["next_qualification"]
    assert native["reset"]["root"] == fit["qualification"]["task"]
    assert native["missing"] == 0 and len(native["row"]["endpoints"]) == len(fit["arms"]) == 2
    arms = []
    for i, arm in enumerate(fit["arms"]):
        guard()
        label = arm["arm"]
        assert len(arm["updates"]) == 4 and sorted(row["task"] for row in arm["diagnostics"]) == sorted(tasks)
        candidate = str(Path(auth["records"]["fit"]["main"]).with_name(label + ".pt"))
        verify_reference(fit_index, candidate, arm["checkpoint_sha256"], native_auth)
        if role == "main":
            endpoint = native["row"]["endpoints"][i]
            assert native["policies"][i] == arm["policy_sha256"]
        else:
            j = native["policies"].index(arm["policy_sha256"])
            endpoint = native["row"]["endpoints"][j]
        record, = (r for r in transfer_auth["records"] if r["role"] == label)
        observed, = (r for r in transfer["rows"] if r["role"] == label)
        assert observed["physics"] == endpoint["physics"] and observed["terminal"] == "timeout"
        assert endpoint["timeout"] and not endpoint["safe"] and not endpoint["contact"] and not endpoint["boundary"]
        assert endpoint["file_sha256"] == record["sha256"]
        executed = verify_reference(native_index, record["path"], record["sha256"], transfer_auth)
        arms.append(dict(arm=label, policy_sha256=arm["policy_sha256"], checkpoint_sha256=arm["checkpoint_sha256"],
                         optimization_steps=len(arm["updates"]), evaluation=executed, physics=endpoint["physics"],
                         arrival=False, collision=False, timeout=True, boundary=False, missing=False))
    assert native["native_physics_steps"] == sum(arm["physics"] for arm in arms)
    for item in sources:
        record, = (r for r in transfer_auth["records"] if r["role"] == item["task"])
        assert record["path"] == item["path"] and record["sha256"] == item["sha256"]
        verify_reference(wide_index, item["path"], item["sha256"], transfer_auth)

    reverse_index, _, _ = docs["reverse"]
    control, = (record for record in transfer_auth["records"] if record["role"] == "T786")
    verify_reference(reverse_index, control["path"], control["sha256"], transfer_auth)
    _, command_auth, command = docs["command"]
    t852_index, _, _ = docs["T852"]
    assert command["task"] == command_auth["source_task"] == sources[1]["task"]
    diagnostics = {}
    for item in command_auth["sources"]:
        layout = item["layout"]
        stats = command["results"][layout]
        assert stats["rows"] == sources[1]["labels"]
        expected = wide_index if layout == "wide" else t852_index
        if layout == "wide":
            assert item["path"] == sources[1]["path"] and item["sha256"] == sources[1]["sha256"]
        reference = verify_reference(expected, item["path"], item["sha256"], command_auth)
        diagnostics[layout] = dict(reference, decisions=stats["rows"], covered=stats["covered"])
    assert set(diagnostics) == {"narrow", "wide"}
    assert transfer["optimizer_steps"] == command["optimizer_steps"] == 0
    guard()
    return dict(state="T866_LABEL_LINEAGE_AUDITED", label_sources=sources, fitted_arms=arms,
                qualification_task=native["reset"]["root"], original_t786_control=control["sha256"],
                diagnostic_command_coverage=diagnostics, diagnostic_transfer_records=len(transfer["rows"]),
                eligible_training_roots=0, native=0, native_initializations=0, native_physics_steps=0,
                model_calls=0, sampling_calls=0, optimizer_steps=0, acceptance=0,
                elapsed_seconds=time.monotonic() - started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = sync.read(DOC / "AUTHORIZATION.json")
    supervisor.DOC, supervisor.RUN, supervisor.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        with patch.object(supervisor, "run_once", supervise_role):
            supervisor.main()
    else:
        role = "audit" if args.audit else "main"
        progress = sync.read(RUN / "PROGRESS.json")
        gate = progress["role_isolation"][role]
        assert progress["supervisor_pid"] == os.getppid() and os.sched_getaffinity(0) == {14}
        assert gate["sampled_seconds"] >= 30 and auth["start_epoch"] <= gate["end_epoch"] < auth["stop_epoch"]
        isolated = gate["sampled_seconds"]
        if any(supervisor.overlapping_pids().values()):
            isolated = supervisor.wait_for_clear_cores(auth["stop_epoch"])
        sync.save(RUN / f"{role}_result.json", classify(auth, role, isolated))
