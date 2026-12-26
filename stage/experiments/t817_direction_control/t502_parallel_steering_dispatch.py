"""Dispatch the new batch names through the shared evaluation runner."""
from pathlib import Path
import sys
import t502_parallel_steering as trial

entry = Path(__file__).resolve()
original = trial.DESIGN
recovery = original.with_name("T502_PARALLEL_STEERING_DISPATCH.json")


def register_dispatch():
    assert not any(trial.run_folder(b).exists() or trial.fixed.authorization(b).exists() for b in trial.BLOCKS)
    design = trial.read(original)
    design["inputs"].update({trial.old.pin(p):trial.fixed.sha(p) for p in (original,entry)})
    design["dispatch_note"] = "Original command stopped before registration, native setup or physics. Route these names as evaluation batches."
    trial.old.dump(recovery, design)


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare-dispatch"]:
        register_dispatch()
    else:
        trial.DESIGN = recovery
        trial.ENTRY = entry
        trial.old.EVAL = trial.BLOCKS
        trial.main()
