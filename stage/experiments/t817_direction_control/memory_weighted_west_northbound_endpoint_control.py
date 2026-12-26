"""Fill the whole-episode T501 arm of the originally locked west northbound route."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import memory_weighted_short_goal_control as prior
from memory_weighted_hold_guard import make_guard


core = prior.core
DOC = prior.DOC.with_name("west_northbound_endpoint_control")
RUN = prior.RUN.with_name(DOC.name)
TASK = "train_weight_old_west"
CAP = 40000
SUPERVISOR = prior.SUPERVISOR
ORIGINAL_COLLECT = prior.collect


def source():
    source_doc = core.DOC / "forks"
    source_run = core.BASE_RUN / "forks"
    assert core.read(source_doc / "EXECUTION.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    assert core.read(source_doc / "BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    identity = core.read(core.BASE_RUN / "qualification/main_result.json")["resets"][0]
    root = core.read(core.DOC / "ROOTS.json")["roots"][0]
    assert root["id"] == TASK and root["cap"] == CAP
    job, = core.jobs(dict(roots=[root]))
    assert root["goal"] == identity["goal_xy"] and root["start"] == identity["actual_execution_pose"][:2]
    job["initial_contract"] = identity
    donor = core.read(source_run / "main_result.json")["roots"][0]
    assert donor["root"] == TASK and donor["rows"][2]["weight"] == 1.
    summary = donor["rows"][2]
    assert summary["safe"] and summary["physics"] == 18947
    path = source_run / "episode_02.npz"
    assert core.sha(path.read_bytes()) == summary["raw_sha256"]
    with np.load(path, allow_pickle=False) as data:
        assert np.all(data["weights"] == 1.) and data["scene"].item() == identity["scene_sha256"]
        assert data["end_flags"][-1].tolist() == [0, 1, 0] and not data["end_flags"][:-1].any()
        assert core.sha(data["states"][0].tobytes()) == identity["initial120_sha256"]
        assert core.sha(data["initial_native_integration"].tobytes()) == identity["integration_sha256"]
        assert data["goal"].tolist() == identity["goal_xy"]
        record = {key:data[key] for key in ("states", "actions", "initial_native_integration")}
    return job, summary, record


def collect(logic, factory, job, mix, row, _earlier_guard, deadline):
    ORIGINAL_COLLECT(logic, factory, job, mix, row, make_guard(deadline-5), deadline)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC / "AUTHORIZATION.json")
    if args.supervise:
        SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        with patch.multiple(prior, RUN=RUN, DOC=DOC, TASK=TASK, CAP=CAP, source=source, collect=collect):
            result = prior.solve(auth, args.audit)
        result["state"] = "WEST_NORTHBOUND_TRAINING_ROOT_WHOLE_EPISODE_ENDPOINT"
        core.write(RUN / f"{role}_result.json", result)
