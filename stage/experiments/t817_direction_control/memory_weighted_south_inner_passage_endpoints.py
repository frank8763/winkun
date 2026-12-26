"""Compare frozen T501 and T786 from the measured corridor reset."""

import argparse
from pathlib import Path
from unittest.mock import patch

import memory_weighted_diagonal_cross_endpoint as prior


core = prior.core
DOC = core.DOC / "south_inner_passage_endpoints"
RUN = core.BASE_RUN / DOC.name
QUALIFICATION = core.DOC / "south_inner_passage_footprint"
SUPERVISOR = core.supervisor


def solve(auth, audit):
    assert core.read(QUALIFICATION / "EXECUTION.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    receipt = core.read(QUALIFICATION / "BACKUP_READBACK_RECEIPT.json")
    assert receipt["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    assert core.sha((QUALIFICATION / "RESTORE_INDEX.json").read_bytes()) == receipt["restore_index"]["sha256"]
    role = "audit" if audit else "main"
    qualification = core.read(core.BASE_RUN / QUALIFICATION.name / f"{role}_result.json")
    assert qualification["static_support"] and qualification["reset"] == auth["identity"]
    root = core.read(DOC / "ROOT.json")
    assert core.read(core.DOC / "south_inner_passage_identity" / "ROOT.json") == root
    initial_session = prior.OPEN_SESSION

    def checked_session(session_type, worker, job, check, charge):
        session = initial_session(session_type, worker, job, check, charge)
        try:
            assert core.inspect_reset(session) == auth["identity"]
            return session
        except BaseException:
            session.close()
            raise

    with patch.multiple(prior, DOC=DOC, RUN=RUN, OPEN_SESSION=checked_session):
        result = prior.solve(auth, audit)
    assert result["reset"] == dict(auth["identity"], root=root["id"])
    assert result["native"] <= auth["max_native"] and result["native_commands"] <= auth["max_commands"]
    result.update(state="FROZEN_SOUTH_INNER_PASSAGE_ENDPOINTS_COMPLETE", same_prefix_terminal_pairs=0)
    return result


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
        core.write(RUN / f"{role}_result.json", solve(auth, args.audit))
