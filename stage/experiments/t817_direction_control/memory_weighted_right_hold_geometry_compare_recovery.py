"""Read local-hold identity from its archived contract and shared prefix."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import memory_weighted_right_hold_geometry_compare as prior


core = prior.core
DOC = core.DOC / "right_hold_geometry_compare_recovery"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor


def compare(name, decision, original, vehicle, audit):
    source = core.DOC / name
    run = core.BASE_RUN / name
    assert core.read(source / "EXECUTION.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    receipt = core.read(source / "BACKUP_READBACK_RECEIPT.json")
    assert receipt["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    assert core.sha((source / "RESTORE_INDEX.json").read_bytes()) == receipt["restore_index"]["sha256"]
    auth = core.read(source / "AUTHORIZATION.json")
    identity = auth["identity"]
    goal = original["goal"]
    assert goal.tolist() == identity["goal_xy"] and original["scene"].item() == identity["scene_sha256"]
    result = core.read(run / ("audit_result.json" if audit else "main_result.json"))
    assert result["decision"] == decision and result["alternate_hold_physics"] == 100
    assert not any(result[key] for key in ("arrival", "collision", "timeout", "boundary", "full_episodes"))
    path = run / "local_response.npz"
    assert core.sha(path.read_bytes()) == result["file_sha256"]
    with np.load(path, allow_pickle=False) as alternate:
        assert core.same(original["initial_native_integration"], alternate["initial_native_integration"])
        assert core.sha(alternate["initial_native_integration"].tobytes()) == identity["integration_sha256"]
        for key in ("actions", "hold_hash", "native_counts"):
            assert core.same(original[key][:decision], alternate[key][:decision])
        for key in ("states", "poses"):
            assert core.same(original[key][:decision + 1], alternate[key][:decision + 1])
        for record in (original, alternate):
            assert int(record["native_counts"][decision]) == 100
            assert not record["end_flags"][decision].any()
        start = original["poses"][decision]
        return dict(decision=decision, initial_geometry=prior.geometry(start, goal, vehicle, audit),
                    reference=prior.response(start, original["next_poses"][decision], goal, vehicle, audit),
                    alternate=prior.response(start, alternate["next_poses"][decision], goal, vehicle, audit))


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
        with patch.object(prior, "compare", compare):
            result = prior.solve(auth, args.audit)
        core.write(RUN / f"{role}_result.json", result)
