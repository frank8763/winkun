"""Fill the missing whole-episode T501 arm of the fixed northwest training root."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import memory_weighted_west_northbound_endpoint_control as west


prior = west.prior
core = prior.core
DOC = core.DOC / "northwest_endpoint_control"
RUN = core.BASE_RUN / DOC.name
TASK = "train_weight_new_northwest"
CAP = 34697
SUPERVISOR = prior.SUPERVISOR


def source(auth):
    doc = core.DOC / "northwest_lineage_screen_recovery"
    run = core.BASE_RUN / doc.name
    assert core.read(doc / "EXECUTION.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    assert core.read(doc / "BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    assert all(core.read(run / f"{role}_result.json")["cleared"] for role in ("main", "audit"))
    root, identity = auth["root"], auth["identity"]
    assert root["id"] == TASK and root["cap"] == CAP
    assert root["goal"] == identity["goal_xy"] and root["start"] == identity["actual_execution_pose"][:2]
    job, = core.jobs(dict(roots=[root]))
    job["initial_contract"] = identity
    archived = auth["donor_summary"]
    path = core.ROOT / auth["donor_path"]
    assert core.sha(path.read_bytes()) == archived["raw_sha256"]
    assert archived["safe"] and archived["physics"] == 15112 and archived["weight"] == 1.
    with np.load(path, allow_pickle=False) as data:
        assert np.all(data["weights"] == 1.) and data["scene"].item() == identity["scene_sha256"]
        assert core.same(data["actions"], data["blend"][:, 1])
        assert data["end_flags"][-1].tolist() == [0, 1, 0] and not data["end_flags"][:-1].any()
        assert core.sha(data["states"][0].tobytes()) == identity["initial120_sha256"]
        assert core.sha(data["initial_native_integration"].tobytes()) == identity["integration_sha256"]
        assert data["goal"].tolist() == identity["goal_xy"]
        record = {key: data[key] for key in ("states", "actions", "initial_native_integration")}
    return job, archived, record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC / "AUTHORIZATION.json")
    if args.supervise:
        SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        with patch.multiple(prior, RUN=RUN, DOC=DOC, TASK=TASK, CAP=CAP,
                            source=lambda: source(auth), collect=west.collect):
            result = prior.solve(auth, args.audit)
        assert result["native"] <= auth["max_native"] and result["native_commands"] <= auth["max_commands"]
        result["state"] = "NORTHWEST_TRAINING_ROOT_WHOLE_EPISODE_ENDPOINT"
        core.write(RUN / f"{role}_result.json", result)
