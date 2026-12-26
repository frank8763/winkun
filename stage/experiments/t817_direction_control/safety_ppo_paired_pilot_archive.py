"""Bounded remote readback for the exited Stage paired experiment."""

import fcntl
import os
from pathlib import Path
import resource
import time
from unittest.mock import patch

import safety_ppo_paired_pilot as pilot
import supervise_model_validation as supervisor
import three_arm_backup as backup


def main():
    assert os.sched_getaffinity(0) == {14}
    start = time.time()
    with (pilot.RUN_BASE / "dinner_model.lock").open("r+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        auth = pilot.contract()
        result = pilot.read(pilot.RUN / "RESULT.json")
        assert pilot.service.properties(auth["unit"], ("MainPID", "ActiveState")) in (
            {"MainPID": "0", "ActiveState": "inactive"}, {"MainPID": "0", "ActiveState": "failed"})
        for row in [result["supervisor"], *result.get("worker_identities", {}).values()]:
            assert pilot.service.startticks(row["pid"]) != row["startticks"]
        isolated = supervisor.wait_for_clear_cores(start + auth["transport_admission_limit_s"])
        deadline = time.time() + auth["transport_limit_s"]
        assert isolated >= 30
        resource.setrlimit(resource.RLIMIT_FSIZE, (pilot.FILE_LIMIT, pilot.FILE_LIMIT))
        paths = [Path(__file__).resolve(), pilot.ENTRY, pilot.DRAFT,
                 pilot.ENTRY.with_name("safety_ppo_paired_pilot_audit.py"),
                 pilot.ENTRY.with_name("safety_ppo_zero_physics_preflight.py"),
                 pilot.DOC / "AUTHORIZATION.json", pilot.FIRST_DOC / "AUTHORIZATION.json",
                 pilot.AFFINITY_DOC / "AUTHORIZATION.json"]
        for root in (pilot.RUN, pilot.PREP, pilot.FIRST_RUN, pilot.FIRST_PREP, pilot.AFFINITY_RUN,
                     pilot.AFFINITY_PREP, pilot.FIRST_PREP.with_name(pilot.FIRST_PREP.name + "_initial"),
                     pilot.PREP.with_name(pilot.PREP.name + "_overlap")):
            paths.extend(file for file in root.rglob("*") if file.is_file())
        # Parent backup uses RAM for one volume at a time. Gate every remote operation,
        # including recovery lookups, on the reserved physical cores.
        request = backup.sync.request

        def guarded_request(*args, **kwargs):
            supervisor.check_resources()
            return request(*args, **kwargs)

        with patch.object(backup.sync, "request", guarded_request):
            receipt = backup.archive(pilot.UNIT.removeprefix("stage-"), pilot.DOC, paths,
                                     auth["run_bytes_max"], deadline)
        assert receipt["state"] == backup.RECEIPT_STATE and backup.inventory(
            paths, auth["run_bytes_max"]) == pilot.read(pilot.DOC / "RESTORE_INDEX.json")["members"]
        print(receipt["state"], receipt["members"], receipt["original_bytes"], flush=True)


if __name__ == "__main__":
    main()
