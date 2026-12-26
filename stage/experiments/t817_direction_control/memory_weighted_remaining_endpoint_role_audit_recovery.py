"""Normalize six verified endpoint summaries that store a missing count."""

import argparse
from pathlib import Path
from unittest.mock import patch

import memory_weighted_remaining_endpoint_role_audit as original


core = original.core
DOC = original.DOC.with_name(original.DOC.name + "_recovery")
RUN = original.RUN.with_name(DOC.name)
supervisor = original.SUPERVISOR
read = core.read


def normalized_read(path):
    result = read(path)
    if path in count_encoded:
        assert type(result["missing"]) is int and result["missing"] == 0
        result = dict(result, missing=[])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = read(DOC / "AUTHORIZATION.json")
    count_encoded = {core.ROOT / path for path in auth["count_encoded_summaries"]}
    assert len(count_encoded) == 12
    supervisor.DOC, supervisor.RUN, supervisor.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        role = "audit" if args.audit else "main"
        with patch.object(core, "read", normalized_read):
            core.write(RUN / f"{role}_result.json", original.verify(auth, args.audit))
