"""Expose the pinned legacy geometry module during zero-step and moving-field checks."""
import sys
from pathlib import Path
import t502_parallel_steering_dispatch as dispatch

trial = dispatch.trial
first = trial.BLOCKS[0]
initial = trial.run_folder(first)
recovery = dispatch.recovery.with_name("T502_PARALLEL_STEERING_GEOMETRY.json")
entry = Path(__file__).resolve()
replacement = first + "_geometry"


def recover():
    progress = trial.read(initial / "PROGRESS.json")
    assert progress["state"] == "INCOMPLETE" and progress["steps_recorded"] == progress["native_attempts"] == 0
    assert not (initial / "GO.json").exists()
    receipt = initial / "LOCAL_READBACK.json"
    trial.window.small.checked_members(receipt)
    design = trial.read(dispatch.recovery)
    design["blocks"][replacement] = design["blocks"].pop(first)
    design["inputs"].update({trial.old.pin(p):trial.fixed.sha(p) for p in (dispatch.recovery,receipt,entry)})
    design["preflight_note"] = "Pinned t761_geometry import path added. Six roles had no GO, native attempt or physics."
    trial.old.dump(recovery,design)


if __name__ == "__main__":
    if sys.argv[1:] == ["register-recovery"]:
        recover()
    else:
        sys.path.insert(0,str(trial.old.ref.GEOMETRY.parent))
        trial.DESIGN,trial.ENTRY = recovery,entry
        trial.BLOCKS = [replacement,*trial.BLOCKS[1:]]
        trial.old.EVAL = trial.BLOCKS
        trial.main()
