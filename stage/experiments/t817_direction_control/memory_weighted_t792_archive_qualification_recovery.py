"""Recover the fixed T792 archive check after its sigma metadata assertion."""

import argparse
from pathlib import Path
from unittest.mock import patch

import memory_weighted_t792_archive_qualification as original


DOC = original.core.DOC / "t792_archive_qualification_recovery"
RUN = original.core.BASE_RUN / DOC.name
SUPERVISOR = original.SUPERVISOR
READ_SOURCE = original.load


def verify(auth, audit):
    def read_source(path):
        source = READ_SOURCE(path)
        if path != auth["sources"]["manifest"]:
            return source
        assert source["sigma"] == [.05, .05]
        return dict(source, sigma=source["sigma"][0])

    with patch.object(original, "load", read_source):
        return original.verify(auth, audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = original.core.read(DOC / "AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        original.core.write(RUN / f"{role}_result.json", verify(auth, args.audit))
