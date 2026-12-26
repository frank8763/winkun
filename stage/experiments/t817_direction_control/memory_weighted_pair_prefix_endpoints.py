"""Run the registered endpoints phase of the paired-prefix qualification."""
from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_north_south_prefix_native as native


if __name__ == "__main__":
    mode, = sys.argv[1:]
    zero = "endpoints" == "zero_step"
    c = native.cycle
    doc, run = (native.ZERO_DOC, native.ZERO_RUN) if zero else (native.END_DOC, native.END_RUN)
    register = native.zero_register if zero else native.endpoint_register
    solve = native.zero_solve if zero else native.endpoint_solve
    findings = native.zero_findings if zero else native.endpoint_findings
    entry = Path(__file__).resolve()
    engine = native.south.endpoints.pair
    with patch.object(c, "READBACK", native.pair.volume.ENTRY), patch.multiple(engine, DOC=doc, RUN=run):
        if mode == "register":
            register(entry)
        elif mode == "close":
            c.close(doc, run, entry, findings)
        elif mode == "recover_backup":
            c.archive(doc, run, entry, recovery=True)
        else:
            c.run_worker(doc, run, entry, mode, solve, supervise=c.runner.supervise if zero else engine.supervise)
