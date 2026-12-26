"""Compare full episodes on four new route families using the audited endpoint runner."""

import argparse
from pathlib import Path
from unittest.mock import patch

import memory_weighted_endpoint_qualification as endpoints


DOC = endpoints.DOC.with_name("reverse_qualification")
RUN = endpoints.RUN.with_name(DOC.name)
PRIOR_DOC, PRIOR_RUN = endpoints.DOC, endpoints.RUN
runtime, supervisor = endpoints.prior, endpoints.supervisor


def solve(auth, audit):
    assert runtime.read(PRIOR_DOC/"EXECUTION.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    receipt = runtime.read(PRIOR_DOC/"BACKUP_READBACK_RECEIPT.json")
    assert receipt["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    original = runtime.read(PRIOR_RUN/"main_result.json")
    assert original["qualifying_families"] == ["north_wall_top_pass_westbound"]
    with patch.multiple(endpoints, DOC=DOC, RUN=RUN):
        fresh = endpoints.solve(auth, audit)
    prior_families = {row["family"] for row in original["rows"]}
    assert not prior_families.intersection(row["family"] for row in fresh["rows"])
    reverse = [row["family"] for row in fresh["rows"]
               if not row["endpoints"][0]["reached"] and row["endpoints"][1]["safe"]]
    cumulative = original["qualifying_families"] + fresh["qualifying_families"]
    return dict(fresh, state="FROZEN_REVERSE_QUALIFICATION_COMPLETE", reverse_families=reverse,
                cumulative_qualifying_families=cumulative,
                cumulative_endpoint_gate=len(cumulative) >= 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = runtime.read(DOC/"AUTHORIZATION.json")
    if args.supervise:
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = DOC, RUN, Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.main()
    else:
        role = "audit" if args.audit else "main"
        runtime.write(RUN/f"{role}_result.json", solve(auth, args.audit))
