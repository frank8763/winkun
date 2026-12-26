"""Compare frozen endpoints on the single qualified northeast target."""

import argparse
from pathlib import Path
from unittest.mock import patch

import memory_weighted_diagonal_cross_endpoint as prior


core = prior.core
DOC = core.DOC / "northeast_alt_goal_endpoints"
RUN = core.BASE_RUN / DOC.name
IDENTITY = "northeast_target_identity"
SUPERVISOR = core.supervisor


def solve(auth, audit):
    role = "audit" if audit else "main"
    qualification = core.read(core.BASE_RUN / IDENTITY / f"{role}_result.json")
    assert qualification["qualified"] and qualification["resets"][1] == auth["identity"]
    root = core.read(DOC / "ROOT.json")
    registry = core.read(core.DOC / "reverse_qualification" / "ROOTS.json")
    parent, = [item for item in registry["roots"] if item["id"] == root["parent_root"]]
    for key in ("family", "start", "seed", "fork_decision", "cap"):
        assert root[key] == parent[key]
    assert root["goal"] == qualification["target"] != parent["goal"]
    original_jobs = core.jobs
    open_session = prior.OPEN_SESSION

    def locked_jobs(config):
        declared, = config["roots"]
        assert declared == root
        job, = original_jobs(dict(roots=[parent]))
        job["fullfield_goal_xy"] = root["goal"]
        yield job

    def checked_session(session_type, worker, job, guard, charge):
        session = open_session(session_type, worker, job, guard, charge)
        try:
            assert core.inspect_reset(session) == auth["identity"]
            return session
        except BaseException:
            session.close()
            raise

    with patch.object(core, "jobs", locked_jobs), patch.multiple(prior, DOC=DOC, RUN=RUN, OPEN_SESSION=checked_session):
        result = prior.solve(auth, audit)
    assert result["reset"] == dict(auth["identity"], root=root["id"])
    assert result["native"] == 2 and result["native_commands"] <= auth["max_commands"]
    result.update(state="FROZEN_NORTHEAST_ALT_GOAL_ENDPOINTS_COMPLETE", same_prefix_terminal_pairs=0)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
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
