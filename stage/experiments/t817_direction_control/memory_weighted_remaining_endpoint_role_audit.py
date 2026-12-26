"""Check complete Stage endpoint pairs against earlier evaluation identities."""

import argparse
from collections import Counter
import math
from pathlib import Path
import time

import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "remaining_endpoint_role_audit"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
VERIFIED = "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"


def eval_registry(auth):
    archived = core.read(core.ROOT / auth["t502_contract"])
    assert archived["id"] == "T502_FROZEN_FULLFIELD_SECTOR_TRANSFER_PROBE"
    t827 = core.read(core.ROOT / auth["t827_contract"])
    assert t827["state"] == "RESET_IDENTITY_INDEPENDENTLY_VERIFIED"
    assert len(archived["field_jobs"]) == 24 and len(t827["tasks"]) == 2
    jobs = [*archived["field_jobs"], *(row["job"] for row in t827["tasks"].values())]
    assert len({job["id"] for job in jobs}) == 26
    return jobs


def source_records(item, role):
    block = item["block"]
    doc, run = core.DOC / block, core.BASE_RUN / block
    assert core.read(doc / "EXECUTION.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    receipt = core.read(doc / "BACKUP_READBACK_RECEIPT.json")
    index = doc / "RESTORE_INDEX.json"
    assert receipt["state"] == VERIFIED and receipt["restore_index"]["sha256"] == core.sha(index.read_bytes())
    members = {entry["path"]: entry["sha256"] for entry in core.read(index)["members"]}
    report_file, reset_file = run / f"{role}_result.json", run / item["resets"]
    for path in (report_file, reset_file):
        assert members[str(path.relative_to(core.ROOT))] == core.sha(path.read_bytes())
    report, reset = core.read(report_file), core.read(reset_file)
    definitions = core.read(core.ROOT / item["roots"])
    if "roots" in definitions:
        assert "TRAINING" in definitions["state"]
        roots = {row["id"]: row for row in definitions["roots"]}
    else:
        assert definitions["split"] == "training_only"
        roots = {definitions["id"]: definitions}
    assert report.get("missing", []) == []
    if "task" in report:
        # The T786 arm was admitted from the original Stage 1 archive.
        rows = [dict(root=report["task"], family=item["family"], endpoints=[report["t501"], report["archived_t786"]])]
        resets = {report["task"]: reset}
    else:
        rows = report["rows"] if "rows" in report else [report["row"]]
        resets = {row["root"]: row for row in reset["resets"]}
        if "reset" in report:
            assert report["reset"] == resets[report["row"]["root"]]
    for row in rows:
        name = row["root"]
        yield row, roots[name], resets[name]


def match_role(root, reset, jobs, threshold, audit):
    exact, close, start_gaps, goal_gaps = [], [], [], []
    identity_fields = (root.get("parent_reset"), root.get("parent_root"), root.get("goal_lineage"), root["id"])
    for job in jobs:
        start, goal = job["fullfield_start_pose"][:2], job["fullfield_goal_xy"]
        if audit:
            start_gap = math.hypot(root["start"][0]-start[0], root["start"][1]-start[1])
            goal_gap = math.hypot(root["goal"][0]-goal[0], root["goal"][1]-goal[1])
        else:
            start_gap = math.dist(root["start"], start)
            goal_gap = math.dist(root["goal"], goal)
        start_gaps.append(start_gap)
        goal_gaps.append(goal_gap)
        ids = {job["id"], job["source_reset_id"]}
        same_integral = job.get("initial_contract", {}).get("integration_sha256") == reset["integration_sha256"]
        if ids.intersection(identity_fields) or same_integral or (start_gap <= 1e-10 and goal_gap <= 1e-10):
            exact.append(job["id"])
        elif max(start_gap, goal_gap) <= threshold:
            close.append(dict(task=job["id"], start_m=round(start_gap, 8), goal_m=round(goal_gap, 8)))
    return dict(exact=exact, joint_near=close, min_start_m=round(min(start_gaps), 8),
                min_goal_m=round(min(goal_gaps), 8))


def verify(auth, audit):
    isolation = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    role = "audit" if audit else "main"
    guard = make_guard(min(auth["stop_epoch"], time.time()+auth[f"{role}_limit_s"])-5, audit=True)
    registry = eval_registry(auth)
    checked = []
    for item in auth["sources"]:
        for row, root, reset in source_records(item, role):
            guard()
            name = row["root"]
            assert root["id"] == name and reset["native_steps"] == 0
            assert math.dist(root["start"], reset["actual_execution_pose"][:2]) <= 1e-10 and root["goal"] == reset["goal_xy"]
            assert len(row["endpoints"]) == 2
            terminal = [{"physics": arm["physics"], "safe": arm["safe"], "timeout": arm["timeout"],
                         "goal": arm["reached"] if "reached" in arm else arm["goal"],
                         "collision": arm["contact"] if "contact" in arm else arm["collision"],
                         "boundary": arm["boundary"], "missing": False} for arm in row["endpoints"]]
            assert all(0 < arm["physics"] <= root["cap"] for arm in terminal)
            assert all(arm["safe"] == (arm["goal"] and not any(arm[k] for k in ("collision","timeout","boundary")))
                       for arm in terminal)
            overlaps = match_role(root, reset, registry, auth["near_m"], audit)
            status = "evaluation_lineage" if overlaps["exact"] else ("joint_near_pending" if overlaps["joint_near"] else "clear_in_fixed_scope")
            checked.append(dict(root=name, family=row["family"], role=status,
                                scene_sha256=reset["scene_sha256"], integration_sha256=reset["integration_sha256"],
                                parent_root=root.get("parent_root", root.get("parent_reset", name)),
                                clock=root["cap"], terminal=terminal, **overlaps))

    assert len(checked) == len({row["root"] for row in checked}) == 16
    clear = [row for row in checked if row["role"] == "clear_in_fixed_scope"]
    nearby = [row["root"] for row in checked if row["role"] == "joint_near_pending"]
    exact = [row["root"] for row in checked if row["role"] == "evaluation_lineage"]
    groups = Counter(tuple(arm["safe"] for arm in row["terminal"]) for row in clear)
    guard()
    return dict(state="REMAINING_ENDPOINT_ROLES_AUDITED", checked=checked, exact_conflicts=exact,
                pending_joint_near=nearby, clear_pairs=len(clear), clear_families=len({row["family"] for row in clear}),
                both_safe=groups[True,True], both_failed=groups[False,False], t501_only=groups[True,False],
                t786_only=groups[False,True], native_initializations=0, native=0, native_physics_steps=0,
                model_calls=0, optimizer_steps=0, elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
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
