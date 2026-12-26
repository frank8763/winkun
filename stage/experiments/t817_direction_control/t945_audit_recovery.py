"""Deterministic T945 audit recovery after the offline-fit hook collision.

The original T945 physical records remain untouched.  The audit needs a live
native wrapper only to inspect geometry, and that wrapper installs the native
worker's no-optimizer hook in the importing process.  This recovery restores
the two PyTorch methods immediately after the wrapper is initialized so the
already-recorded training rows can be fit and replayed offline.
"""
from pathlib import Path
from unittest.mock import patch
import sys

ROOT = Path(__file__).resolve().parents[3]
ENTRY_DIR = ROOT / "stage/experiments/t817_direction_control"
BASELINE_DIR = ROOT / "stage/experiments/t786_ppo_retention_baseline"
sys.path.insert(0, str(ENTRY_DIR))

import t945_clear as trial

sys.path.insert(0, str(BASELINE_DIR))
import t786_learner as learner
import t786_native as native


def main():
    failed = trial.OUT / "audit/FAILED.json"
    recovered = trial.OUT / "audit_recovery"
    assert failed.is_file() and not (trial.OUT / "audit/END.json").exists()
    assert not recovered.exists()

    original_start = native.start

    def start_without_persistent_fit_hook(index, deadline, preflight=False):
        backward = learner.torch.Tensor.backward
        adam_step = learner.torch.optim.Adam.step
        try:
            return original_start(index, deadline, preflight)
        finally:
            learner.torch.Tensor.backward = backward
            learner.torch.optim.Adam.step = adam_step

    def execute():
        design = trial.read(trial.AUTH)
        return trial.inspect(recovered, design, "audit")

    with patch.object(native, "start", start_without_persistent_fit_hook):
        result = trial.l.record(recovered, execute)

    assert result["state"] == "AUDIT_PASS"
    assert result["missing"] == 0
    assert result["physics"] == sum(row["steps"] for row in trial.end("train")) + sum(
        row["steps"] for row in trial.end("test")
    )
    print({"state": result["state"], "eligible": result["eligible"], "counts": result["counts"]})


if __name__ == "__main__":
    main()
