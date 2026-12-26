"""Fill the whole-episode T501 arm of the locked southern training route."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import memory_weighted_short_goal_control as prior


core = prior.core
DOC = prior.DOC.with_name("south_endpoint_control")
RUN = prior.RUN.with_name(DOC.name)
TASK = "train_weight_new_south"
SUPERVISOR = prior.SUPERVISOR


def source():
    source_doc = core.DOC / "forks"
    source_run = core.BASE_RUN / "forks"
    assert core.read(source_doc / "EXECUTION.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    assert core.read(source_doc / "BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    qualification = core.read(core.BASE_RUN / "qualification/main_result.json")
    identity = qualification["resets"][3]
    root = core.read(core.DOC / "ROOTS.json")["roots"][3]
    assert root["id"] == TASK and root["cap"] == prior.CAP
    job, = core.jobs(dict(roots=[root]))
    assert identity["goal_xy"] == root["goal"] and identity["actual_execution_pose"][:2] == root["start"]
    job["initial_contract"] = identity
    donor = core.read(source_run / "main_result.json")["roots"][3]
    assert donor["root"] == TASK and donor["rows"][2]["weight"] == 1.
    summary = donor["rows"][2]
    assert summary["safe"] and summary["physics"] == 17663
    path = source_run / "episode_11.npz"
    assert core.sha(path.read_bytes()) == summary["raw_sha256"]
    with np.load(path, allow_pickle=False) as data:
        assert np.all(data["weights"] == 1.) and data["scene"].item() == identity["scene_sha256"]
        assert data["end_flags"][-1].tolist() == [0, 1, 0] and not data["end_flags"][:-1].any()
        assert core.sha(data["states"][0].tobytes()) == identity["initial120_sha256"]
        assert core.sha(data["initial_native_integration"].tobytes()) == identity["integration_sha256"]
        assert data["goal"].tolist() == identity["goal_xy"]
        record = {key:data[key] for key in ("states", "actions", "initial_native_integration")}
    return job, summary, record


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
        with patch.multiple(prior, RUN=RUN, DOC=DOC, TASK=TASK, source=source):
            result = prior.solve(auth, args.audit)
        result["state"] = "SOUTH_TRAINING_ROOT_WHOLE_EPISODE_ENDPOINT"
        core.write(RUN / f"{role}_result.json", result)
