"""Preserve the exact resource snapshot that rejects a future Stage action.

The completed C/F/S runner and its source lock remain unchanged. A new runner
must explicitly pass its own evidence directory when adopting this guard.
"""
import json
import os
from pathlib import Path
import time

import resource_isolation


class PhysicalCoreOverlap(RuntimeError):
    def __init__(self, event, evidence_path=None, evidence_error=None):
        self.event = event
        self.evidence_path = evidence_path
        self.evidence_error = evidence_error
        super().__init__(
            "Other research line overlaps Stage physical cores; "
            f"evidence={evidence_path}, evidence_error={evidence_error}"
        )


def require_available(evidence_dir, *, context=None, snapshot_fn=None):
    """Fail closed, retaining the triggering scan rather than a later rescan."""
    scan = snapshot_fn or resource_isolation.snapshot
    observed_ns = time.time_ns()
    value = scan()
    if not value['overlap']:
        return value
    event = dict(
        state='PHYSICAL_CORE_OVERLAP',
        scan_started_epoch_ns=observed_ns,
        scan_completed_epoch_ns=time.time_ns(),
        observer_pid=os.getpid(),
        context=context,
        snapshot=value,
        other_processes_modified=False,
    )
    path = Path(evidence_dir) / f'overlap_{observed_ns}_{os.getpid()}.json'
    error = None
    try:
        payload = json.dumps(event, ensure_ascii=False, allow_nan=False, indent=2) + '\n'
        # The directory belongs to the prospective action and must exist before
        # admission. Exclusive creation cannot overwrite a previous observation.
        with path.open('x', encoding='utf-8') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except OSError as failure:
        error = f'{type(failure).__name__}: {failure}'
        # Retain the original snapshot on the exception too. The new runner must
        # persist it with its failure report if the dedicated write failed.
    raise PhysicalCoreOverlap(event, path if error is None else None, error)
