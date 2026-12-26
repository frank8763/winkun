"""Complete the missing T501 endpoint on one fixed off-axis training root."""

import argparse
from pathlib import Path
from unittest.mock import patch

import memory_weighted_fork as core
import t882_off_axis_parent_old_baseline as parent
import t884_off_axis_t786_training_nominal as archived
from three_arm_backup import RECEIPT_STATE, sync


DOC = core.DOC / "off_axis_short_goal_endpoint"
RUN = core.BASE_RUN / DOC.name
TASK = "t834_training_prefix_3"
SUPERVISOR = core.supervisor


def archived_pair(auth):
    assert sync.read(archived.DOC / "EXECUTION.json")["audit_pass"]
    assert sync.read(archived.DOC / "BACKUP_READBACK_RECEIPT.json")["state"] == RECEIPT_STATE
    report = sync.read(archived.RUN / "main_result.json")
    assert not report["missing"] and report["scene_sha256"] == auth["scene_sha256"]
    assert report["policy_sha256"] == auth["t786"]["policy_sha256"]
    source, = (row for row in report["rows"] if row["task"] == TASK)
    assert source["safe"] and source["goal"] and source["physics"] == 13155
    assert not any(source[key] for key in ("collision", "timeout", "boundary"))
    record = archived.RUN / "episode_01.npz"
    member, = (row for row in sync.read(archived.DOC / "RESTORE_INDEX.json")["members"]
               if row["path"] == str(record.relative_to(core.ROOT)))
    assert member["sha256"] == source["raw_sha256"] == sync.file_sha(record)

    job = sync.read(archived.RUN / "INPUT_CONTRACT.json")["tasks"][TASK]["job"]
    assert job["id"] == job["source_reset_id"] == TASK and job["mode"] == "deterministic"
    assert job["case"]["step_cap"] == auth["max_physics"]
    role_doc = core.DOC.parent / "t882_off_axis_parent_old_baseline_recovery" / "NEXT_ROLE_METADATA.json"
    roles = sync.read(role_doc)
    assert not roles["replay_goals_shared_with_evaluation"][TASK]
    narrow_identity = roles["replay_sources"][TASK]["narrow_identity"]
    identity = job["initial_contract"]
    for key in ("goal_xy", "integration_sha256", "initial120_sha256"):
        assert identity[key] == narrow_identity[key]
    assert identity["scene_sha256"] == roles["scene_sha256"] == auth["scene_sha256"]
    north_doc = core.DOC / "endpoint_qualification" / "ROOTS.json"
    north, = (row for row in sync.read(north_doc)["roots"] if row["id"] == "train_endpoint_north_turn")
    assert identity["goal_xy"] != north["goal"] and job["fullfield_start_pose"][:2] != north["start"]
    return source, {"tasks": {TASK: {"job": job}}}, {TASK: narrow_identity}


def solve(auth, audit):
    t786, contract, narrow = archived_pair(auth)
    with patch.multiple(parent, RUN=RUN, TASKS=(TASK,), get_contract=lambda _: (contract, narrow)):
        report = parent.solve(auth, audit)
    qualifies = bool(report["rows"] and not report["rows"][0]["goal"])
    return dict(report, state="OFF_AXIS_SHORT_GOAL_ENDPOINT_MEASURED", archived_t786=t786,
                reverse_qualification=qualifies, qualifying_families_total=1 + int(qualifies),
                same_prefix_terminal_pairs=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = sync.read(DOC / "AUTHORIZATION.json")
    if args.supervise:
        SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN / f"{role}_result.json", solve(auth, args.audit))
