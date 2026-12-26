"""Bind the shared geometry audit to the locked model and topology."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_east_extension_12100_eight_hold_reconciliation as ledger_recovery


recovery = ledger_recovery.recovery
entry, cycle, require = recovery.entry, recovery.cycle, recovery.require
CODE = Path(__file__).resolve()
DOC = entry.DOC
PREVIOUS_ATTEMPT = "AUDIT_RECONCILIATION_LAUNCH.json"
PREVIOUS_LOG = entry.RUN / "audit_reconciliation" / "main.stderr"


def launch():
    cycle.quiet()
    identity = cycle.read(DOC / PREVIOUS_ATTEMPT)
    final = cycle.exited(identity)
    require(final["Result"] == "exit-code" and "has no attribute 'MODEL'" in PREVIOUS_LOG.read_text(),
            "geometry_binding_failure_identity")
    cycle.write(DOC / "AUDIT_RECONCILIATION_FAILURE.json", dict(unit=identity["unit"], pid=identity["pid"],
        startticks=identity["startticks"], final=final, failure_sha256=cycle.file_sha(PREVIOUS_LOG), **recovery.ZERO))
    recovery.launch()


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    with patch.multiple(recovery, CODE=CODE, UNIT="stage-east-extension-12100-eight-hold-archive-audit.service",
                        AUTH=DOC / "ARCHIVE_AUDIT_AUTHORIZATION.json", LAUNCH=DOC / "ARCHIVE_AUDIT_LAUNCH.json",
                        WORK=entry.RUN / "archive_audit", LOCKED_CODE=DOC / "LOCKED_EVIDENCE" / CODE.name):
        if mode == "launch":
            launch()
        else:
            with patch.multiple(entry, MODEL=entry.short.MODEL, TOPOLOGY=entry.short.TOPOLOGY, create=True):
                ledger_recovery.main(mode, args)
