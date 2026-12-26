"""Read back the central static result and both interrupted attempts in one budget."""

import fcntl
import os
from pathlib import Path
import time
from unittest.mock import patch

import memory_weighted_central_east_13700_remaining_positive as positive
import three_arm_backup as backup


def main():
    original, previous = positive.original, positive.previous
    cycle, resources = positive.cycle, positive.resources
    assert os.sched_getaffinity(0) == {14}
    with (positive.RUN.parent / "dinner_model.lock").open("r+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        resources.check_resources()
        deadline = time.time() + 150
        config, *_ = positive.locked_contract()
        for path in (original.DOC / "LAUNCH.json", original.DOC / "TRANSPORT_LAUNCH.json",
                     previous.DOC / "LAUNCH.json", positive.DOC / "LAUNCH.json",
                     positive.DOC / "TRANSPORT_LAUNCH.json"):
            cycle.exited(cycle.read(path))
        receipt_dir = positive.DOC / "static_closeout"
        receipt_dir.mkdir()
        code = Path(__file__).resolve().parent
        originals = {
            Path(__file__).resolve(), positive.ENTRY, previous.ENTRY, original.ENTRY,
            original.DRAFT, previous.PROTOCOL, positive.PROTOCOL,
            code / "memory_weighted_central_east_13700_signed_steer_audit.py",
            code / "memory_weighted_central_east_13700_signed_steer_check.py",
            code / "three_arm_backup.py",
        }
        for directory in (original.DOC, original.RUN, original.PREP, previous.DOC,
                          previous.RUN, positive.DOC, positive.RUN):
            originals.update(p for p in directory.rglob("*") if p.is_file()
                             and not p.is_relative_to(receipt_dir))
        request = backup.sync.request

        def check_request(*args, **kwargs):
            resources.check_resources()
            return request(*args, **kwargs)

        with patch.object(backup, "TAG", "stage-t817-direction-control-2026-12-05-vol2"),              patch.object(backup.sync, "request", check_request):
            receipt = backup.archive("central-three-boxes-13700-static-closeout", receipt_dir,
                                     originals, config["run_bytes_max"], deadline)
        assert receipt["state"] == backup.RECEIPT_STATE
        assert backup.inventory(originals, config["run_bytes_max"]) == cycle.read(
            receipt_dir / "RESTORE_INDEX.json")["members"]
        print(receipt["state"], receipt["members"], receipt["original_bytes"], flush=True)


if __name__ == "__main__":
    main()
