"""Resume the unchanged T887 panel after its first zero-step geometry import failure."""
from pathlib import Path
import sys

import t887_dynamic_recovery as continuation

base = continuation.base
entry = Path(__file__).resolve()
design_path = continuation.DESIGN.with_name("T887_CLEARANCE_REWARD_DYNAMIC_GEOMETRY.json")
first = base.DYNAMIC[0]
replacement = first + "_geometry"


def prepare():
    run = base.folder(first)
    progress = base.read(run / "PROGRESS.json")
    assert progress["state"] == "INCOMPLETE"
    assert progress["steps_recorded"] == progress["native_attempts"] == 0
    assert not (run / "GO.json").exists()
    receipt = run / "LOCAL_READBACK.json"
    base.window.small.checked_members(receipt)
    design = base.read(continuation.DESIGN)
    geometry = base.ref.GEOMETRY
    assert base.fixed.sha(geometry) == design["inputs"][base.pin(geometry)]
    design["blocks"][replacement] = design["blocks"].pop(first)
    for path in (entry, continuation.DESIGN, receipt):
        design["inputs"][base.pin(path)] = base.fixed.sha(path)
    base.leases.verify_inputs(design)
    base.dump(design_path, design)


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    else:
        sys.path.insert(0, str(base.ref.GEOMETRY.parent))
        continuation.SOURCE, continuation.DESIGN = entry, design_path
        base.DYNAMIC = [replacement, *base.DYNAMIC[1:]]
        continuation.main()
