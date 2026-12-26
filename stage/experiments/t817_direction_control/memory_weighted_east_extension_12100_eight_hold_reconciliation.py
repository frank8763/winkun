"""Pass the archived charge count through both layers of the offline audit."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_east_extension_12100_eight_hold_recovery as recovery


entry, cycle, require = recovery.entry, recovery.cycle, recovery.require
prior, cold = recovery.prior, recovery.cold
CODE = Path(__file__).resolve()
FIRST_FAILURE = recovery.WORK / "main.stderr"
FIRST_LAUNCH = recovery.LAUNCH
FIRST_RESULT = entry.DOC / "AUDIT_RECOVERY_FAILURE.json"


def audit_pair(auth, root, contexts, role, logic, guard):
    reordered_arm = prior.audit_arm

    def arm(contract, role, root, context, actor, torch, guard):
        ledger = prior.audit_ledger

        def check_ledger(account, trace, fork, resume, charged):
            require(account["physics"] == charged, "archived_charge_count")
            return ledger(account, trace, fork, resume)

        with patch.object(prior, "audit_ledger", check_ledger):
            return reordered_arm(contract, role, root, context, actor, torch, guard)

    with patch.object(prior, "audit_arm", arm):
        return original_pair(auth, root, contexts, role, logic, guard)


original_pair = cold.audit_pair


def main(mode, args):
    if mode == "launch":
        cycle.quiet()
        identity = cycle.read(FIRST_LAUNCH)
        final = cycle.exited(identity)
        require(final["Result"] == "exit-code" and "checked_ledger() takes 4 positional arguments but 5 were given"
                in FIRST_FAILURE.read_text() and not FIRST_RESULT.exists(), "first_offline_failure_identity")
        cycle.write(FIRST_RESULT, dict(unit=identity["unit"], pid=identity["pid"], startticks=identity["startticks"],
                    final=final, failure_sha256=cycle.file_sha(FIRST_FAILURE), **recovery.ZERO))
        recovery.launch()
    elif mode in ("supervise", "close"):
        {"supervise": recovery.supervise, "close": recovery.close}[mode]()
    else:
        with patch.object(cold, "audit_pair", audit_pair):
            recovery.calculate(mode, float(args[0]))


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    with patch.multiple(recovery, CODE=CODE, UNIT="stage-east-extension-12100-eight-hold-reconciliation.service",
                        AUTH=entry.DOC / "AUDIT_RECONCILIATION_AUTHORIZATION.json",
                        LAUNCH=entry.DOC / "AUDIT_RECONCILIATION_LAUNCH.json",
                        WORK=entry.RUN / "audit_reconciliation",
                        LOCKED_CODE=entry.DOC / "LOCKED_EVIDENCE" / CODE.name):
        main(mode, args)
