"""Reconcile the frozen endpoint qualification records without loading trajectories."""

import argparse
from collections import Counter
from pathlib import Path
import time

import supervise_model_validation as supervisor
from memory_weighted_fork import BASE_RUN, DOC as STUDY, ROOT, read, sha, write
from memory_weighted_hold_guard import make_guard


DOC = STUDY / "endpoint_family_census"
RUN = BASE_RUN / DOC.name
COMPLETE = {"arrival", "collision", "timeout", "boundary"}


def block(name, audit, complete=True):
    doc = STUDY / name
    receipt = read(doc / "BACKUP_READBACK_RECEIPT.json")
    index = doc / "RESTORE_INDEX.json"
    assert receipt["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    assert receipt["restore_index"]["sha256"] == sha(index.read_bytes())
    hashes = {item["sha256"] for item in read(index)["members"]}
    execution = read(doc / "EXECUTION.json")
    if complete:
        assert execution["state"] == "INDEPENDENT_AUDIT_PASS"
        path = BASE_RUN / name / ("audit_result.json" if audit else "main_result.json")
        assert sha(path.read_bytes()) in hashes
        return read(path), hashes
    assert execution["state"] == "INCOMPLETE" and "audit" not in execution["roles"]
    return None, hashes


def endpoint(row, hashes):
    digest = row.get("file_sha256") or row["raw_sha256"]
    assert digest in hashes and row["physics"] > 0
    flags = {"arrival": row.get("reached", row.get("goal")),
             "collision": row.get("contact", row.get("collision")),
             "timeout": row["timeout"], "boundary": row["boundary"]}
    assert all(isinstance(v, bool) for v in flags.values())
    names = [k for k, v in flags.items() if v]
    assert len(names) == 1 and row["safe"] == (names[0] == "arrival")
    return dict(terminal=names[0], physics=row["physics"], sha256=digest)


def donor_hashes(folder, policy):
    doc = STUDY.parent / folder
    assert read(doc / "EXECUTION.json")["audit_pass"]
    assert read(doc / "REMOTE_HEAD.json")["backup"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    auth = read(doc / "AUTHORIZATION.json")
    recorded = auth["source_policy_sha256"] if "source_policy_sha256" in auth else auth["t786"]["policy_sha256"]
    assert recorded == policy
    return {row["sha256"] for row in read(doc / "RESTORE_INDEX.json")["members"]}


def evidence_row(name, root, family, t501, t786):
    return dict(block=name, root=root, family=family, training_only=True, t501=t501, t786=t786)


def solve(auth, audit):
    isolated = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    guard = make_guard(min(auth["stop_epoch"], time.time()+limit), audit=True)
    policies = auth["policies"]
    rows = []
    for name in ("endpoint_qualification", "reverse_qualification", "center_gap_endpoint",
                 "diagonal_cross_endpoint", "right_side_approach_endpoint"):
        guard()
        data, hashes = block(name, audit)
        assert data["policies"] == policies
        if name == "right_side_approach_endpoint":
            assert data["same_prefix_terminal_pairs"] == 0
        records = data["rows"] if "rows" in data else [data["row"]]
        for record in records:
            a, b = record["endpoints"]
            assert (a["weight"], b["weight"]) == (0., 1.)
            rows.append(evidence_row(name, record["root"], record["family"], endpoint(a, hashes), endpoint(b, hashes)))

    forks, fork_hashes = block("forks", audit)
    assert forks["policies"] == policies
    originals = {root["root"]: root for root in forks["roots"]}
    donors = {}
    for name, root in originals.items():
        one, = (r for r in root["rows"] if r["weight"] == 1.)
        assert root["prefix_exact"]
        donors[name] = endpoint(one, fork_hashes)
    assert not forks["joint_qualification"] and not any(r["safe_vs_nonarrival"] for r in originals.values())

    name = "west_northbound_endpoint_control"
    west, west_hashes = block(name, audit)
    assert read(STUDY/name/"AUTHORIZATION.json")["policies"] == policies
    assert west["task"] == "train_weight_old_west"
    b = endpoint(west["archived_t786"], fork_hashes)
    assert b == donors[west["task"]]
    rows.append(evidence_row(name, west["task"], "west_flank_northbound", endpoint(west["t501"], west_hashes), b))

    for name, donor_folder in (("short_goal_control", "t837_deterministic_donor_goal"),
                               ("off_axis_short_goal_endpoint", "t884_off_axis_t786_training_nominal")):
        guard()
        data, hashes = block(name, audit)
        registration = read(STUDY/name/"AUTHORIZATION.json")
        if name == "short_goal_control":
            assert registration["policies"] == policies
            a = data["t501"]
        else:
            assert [registration["parent"]["policy_sha256"], registration["t786"]["policy_sha256"]] == policies
            assert data["policy_sha256"] == policies[0]
            a, = data["rows"]
        b = data["archived_t786"]
        assert b["task"] == "t834_training_prefix_3"
        rows.append(evidence_row(name, b["task"], "t834_short_goal_lineage", endpoint(a, hashes),
                                 endpoint(b, donor_hashes(donor_folder, policies[1]))))

    name = "south_endpoint_control"
    _, south_hashes = block(name, audit, complete=False)
    attempt = BASE_RUN / name / "ATTEMPT.json"
    partial = BASE_RUN / name / "partial.json"
    assert all(sha(p.read_bytes()) in south_hashes for p in (attempt, partial))
    attempted, observed = read(attempt), read(partial)
    name_south = "train_weight_new_south"
    assert attempted["task"] == name_south and attempted["branch"] == "T501"
    rows.append(evidence_row(name, name_south, "south_field_phase1", dict(terminal="censored",
                             physics=observed["steps"], completed_decisions=observed["finished_decisions"]),
                             donors[name_south]))

    complete = [row for row in rows if all(row[arm]["terminal"] in COMPLETE for arm in ("t501", "t786"))]
    comparison = Counter((row["t501"]["terminal"] == "arrival", row["t786"]["terminal"] == "arrival") for row in complete)
    t501_only = sorted({row["family"] for row in complete if row["t501"]["terminal"] == "arrival" and row["t786"]["terminal"] != "arrival"})
    t786_only = sorted({row["family"] for row in complete if row["t786"]["terminal"] == "arrival" and row["t501"]["terminal"] != "arrival"})
    terminal_counts = Counter(row[arm]["terminal"] for row in rows for arm in ("t501", "t786"))
    guard()
    return dict(state="FROZEN_ENDPOINT_FAMILY_CENSUS_MEASURED", rows=rows, complete_pairs=len(complete),
                complete_lineages=len({row["family"] for row in complete}),
                both_arrive=comparison[(True, True)], neither_arrives=comparison[(False, False)],
                t501_only=t501_only, t786_only=t786_only, terminal_counts=dict(terminal_counts),
                phase1_only_donors={k: donors[k] for k in
                ("train_weight_old_east", "train_weight_new_northwest")}, qualified_prefix_pairs=0,
                native=0, native_physics_steps=0, model_calls=0, optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = read(DOC / "AUTHORIZATION.json")
    supervisor.DOC, supervisor.RUN, supervisor.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        role = "audit" if args.audit else "main"
        write(RUN / f"{role}_result.json", solve(auth, args.audit))
