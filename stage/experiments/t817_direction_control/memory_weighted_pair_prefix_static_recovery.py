"""Run the same read-only source check from the established Stage run parent."""
from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_north_south_prefix as pair

cycle = pair.cycle
ENTRY = Path(__file__).resolve()
DOC = pair.DOC / "static_recovery"
RUN = cycle.RUN / (pair.DOC.name + "_static_recovery")


def register():
    original = pair.DOC / "static"
    cycle.verified_close(original)
    inputs = pair.static_inputs()
    entry_evidence = [original / name for name in ("AUTHORIZATION.json", "LAUNCH.json", "EXECUTION.json",
                                                    "ENTRY_FAILURE.txt", "FINDINGS.md")]
    inputs.update(entry_evidence)
    inputs.update(cycle.verified_index(original, entry_evidence))
    auth = cycle.read(original/"AUTHORIZATION.json")
    for source, sha in auth["inputs_sha256"].items():
        assert cycle.file_sha(cycle.ROOT / source) == sha
    cfg = {name: auth[name] for name in ("sources", "geometry", "fork_decision")}
    cycle.register(DOC, RUN, ENTRY, "stage-memory-weighted-pair-prefix-static-recovery", cfg, inputs)


def solve(auth, role):
    worker_guard = cycle.worker_guard

    def guard(path, config, name):
        assert path == pair.RUN / "static"
        return worker_guard(RUN, config, name)

    with patch.object(cycle, "worker_guard", guard):
        return pair.static_solve(auth, role)


if __name__ == "__main__":
    mode, = sys.argv[1:]
    with patch.object(cycle, "READBACK", pair.volume.ENTRY):
        if mode == "register":
            register()
        elif mode == "close":
            cycle.close(DOC, RUN, ENTRY, pair.static_findings)
        elif mode == "recover_backup":
            cycle.archive(DOC, RUN, ENTRY, recovery=True)
        else:
            cycle.run_worker(DOC, RUN, ENTRY, mode, solve)
