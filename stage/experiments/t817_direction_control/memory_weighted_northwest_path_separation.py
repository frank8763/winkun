"""Apply the registered path separation screen to the northwest training pair."""

import argparse
from pathlib import Path

import memory_weighted_south_wall_path_separation as screen


core = screen.core
DOC = core.DOC / "northwest_path_separation"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor


def validate_sources(auth):
    for name in ("northwest_endpoint_control", "forks", "training_geometry_inventory",
                 "northwest_lineage_screen_recovery"):
        source = core.DOC / name
        assert core.read(source / "EXECUTION.json")["state"] == "INDEPENDENT_AUDIT_PASS"
        receipt = core.read(source / "BACKUP_READBACK_RECEIPT.json")
        assert receipt["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
        index = source / "RESTORE_INDEX.json"
        assert core.sha(index.read_bytes()) == receipt["restore_index"]["sha256"]
        for item in auth["records"]:
            if item["source"] == name:
                members = {row["path"]: row["sha256"] for row in core.read(index)["members"]}
                assert members[item["path"]] == item["sha256"]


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
        validate_sources(auth)
        result = screen.solve(auth, args.audit)
        result["state"] = "NORTHWEST_TRAINING_PATH_SEPARATION_MEASURED"
        core.write(RUN / f"{role}_result.json", result)
