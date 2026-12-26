"""Finish the fixed northwest static qualification in a clear Stage window."""

from pathlib import Path
import sys
import time
from unittest.mock import patch

import memory_weighted_southwest_apron_driver as driver

KEY = "northwest_apron_inner_box_static_gate"
DOC = driver.DOC / KEY
RUN = driver.RUN / KEY
ENTRY = Path(__file__).resolve()
ORIGINAL = driver.DOC / "northwest_apron_inner_box_release"
RECOVERY = ORIGINAL.with_name(ORIGINAL.name + "_recovery")


def schedule():
    import supervise_model_validation as supervisor

    auth = driver.read(RECOVERY / "AUTHORIZATION.json")
    receipt = driver.read(RECOVERY / "BACKUP_READBACK_RECEIPT.json")
    assert receipt["state"] == driver.VERIFIED
    dependencies = {Path(path): sha for path, sha in auth["inputs_sha256"].items()}
    archive_rows = {Path(row["path"]): row["sha256"]
                    for row in driver.read(RECOVERY / "RESTORE_INDEX.json")["members"]}
    role_sources = (ORIGINAL / "ROOT.json", RECOVERY / "EXECUTION.json")
    for path in role_sources:
        assert archive_rows[path] == driver.file_sha(path)
    assert all(not any(term in str(path) for term in ("dev_task6_00", "dev_task6_23")) for path in dependencies)
    assert all(driver.file_sha(path) == sha for path, sha in dependencies.items())
    inputs = set(dependencies) | {DOC / "PROTOCOL.md", ENTRY.relative_to(driver.ROOT),
                                  RECOVERY / "BACKUP_READBACK_RECEIPT.json", RECOVERY / "RESTORE_INDEX.json",
                                  RECOVERY / "EXECUTION.json"}
    unit = "stage-memory-weighted-" + KEY.replace("_", "-")
    start = time.monotonic()
    had_overlap = False
    while True:
        elapsed = time.monotonic() - start
        if elapsed >= 120:
            driver.write(DOC / "SCHEDULING.json", dict(state="NO_CLEAR_TRANSITION", wait_seconds=elapsed))
            return
        overlap = any(supervisor.overlapping_pids().values())
        if not overlap and (had_overlap or elapsed >= 35):
            break
        had_overlap |= overlap
        time.sleep(.2)
    driver.write(DOC / "SCHEDULING.json", dict(state="CLEAR_FOR_SERVICE_ADMISSION",
                                              wait_seconds=elapsed, observed_overlap=had_overlap))
    inputs.add(DOC / "SCHEDULING.json")
    now = time.time()
    auth.update(state="REGISTERED_STAGE_" + KEY.upper(), unit=unit + ".service",
                start_epoch=now, stop_epoch=now+240, scout_wait_stop_epoch=now+120,
                inputs_sha256={str(path): driver.file_sha(path) for path in sorted(inputs)})
    driver.write(DOC / "AUTHORIZATION.json", auth)
    driver.launch(unit, "14-15", 245, (ENTRY, "supervise"), DOC / "LAUNCH.json")


def run(role):
    import memory_weighted_northwest_apron_inner_box_release_recovery as recovery
    from memory_weighted_parallel_stage_pause import pause_on_overlap

    runner, core, screen = recovery.runner, recovery.core, recovery.screen
    auth = driver.read(driver.ROOT / DOC / "AUTHORIZATION.json")
    output = driver.ROOT / RUN
    with patch.multiple(runner, DOC=driver.ROOT / DOC, RUN=output, ENTRY=ENTRY):
        if role == "supervise":
            with pause_on_overlap(runner, output):
                runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            with patch.object(screen, "RUN", output), patch.object(
                    screen.apron.diagonal.grid, "telemetry_boxes", recovery.telemetry_boxes):
                result = screen.solve(auth, role)
            result["state"] = "STAGE_NORTHWEST_APRON_INNER_BOX_STATIC_GATE_AUDITED"
            core.write(output / f"{role}_result.json", result)


if __name__ == "__main__":
    role, = sys.argv[1:]
    if role == "schedule":
        schedule()
    else:
        run(role)
