"""Register the repaired Stage adapter and its conditional endpoint pair."""

from pathlib import Path
import sys
import time
from unittest.mock import patch

import memory_weighted_southwest_apron_driver as driver

SOURCE = driver.SOURCE
FIRST = SOURCE + "_zero_step"
REPAIR = FIRST + "_recovery"
PAIR = SOURCE + "_endpoints"


def register(key, parent, template, zero):
    doc = driver.DOC / key
    entry = driver.CODE / ("memory_weighted_" + key + ".py")
    parent_doc, parent_run = driver.DOC / parent, driver.RUN / parent
    assert driver.read(parent_doc / "BACKUP_READBACK_RECEIPT.json")["state"] == driver.VERIFIED
    assert (parent_run / "main_result.json").read_bytes() == (parent_run / "audit_result.json").read_bytes()
    auth = driver.read(template)
    role_paths = {role: str(parent_run / f"{role}_result.json") for role in ("main", "audit")}
    inputs = {Path(path) for path in auth["inputs_sha256"]}
    inputs |= {doc / "PROTOCOL.md", entry, Path(__file__).relative_to(driver.ROOT),
               parent_doc / "BACKUP_READBACK_RECEIPT.json", parent_doc / "RESTORE_INDEX.json",
               parent_doc / "EXECUTION.json", *map(Path, role_paths.values())}
    full, role = (240, 85) if zero else (520, 370)
    if zero:
        failure = driver.DOC / FIRST
        assert driver.read(failure / "BACKUP_READBACK_RECEIPT.json")["state"] == driver.VERIFIED
        inputs |= {failure / name for name in ("BACKUP_READBACK_RECEIPT.json", "EXECUTION.json", "RESTORE_INDEX.json")}
        assert driver.read(parent_run / "main_result.json")["static_qualified"]
        auth["static"] = role_paths
    else:
        assert driver.read(parent_run / "main_result.json")["qualified"]
        auth["zero_step"] = role_paths
        auth["role_cpus"] = {"main": 14, "audit": 15}
        auth["root_file"] = str(driver.DOC / SOURCE / "ROOT.json")
        inputs.add(Path(auth["root_file"]))
        inputs |= {driver.CODE / ("memory_weighted_" + name + ".py") for name in (FIRST, REPAIR)}
        auth["transport_admission_limit_s"] = 40
    unit = "stage-memory-weighted-" + key.replace("_", "-")
    assert all(not any(forbidden in str(path) for forbidden in ("dev_task6_00", "dev_task6_23")) for path in inputs)
    auth.update(state="REGISTERED_STAGE_" + key.upper(), unit=unit + ".service",
                inputs_sha256={str(path): driver.file_sha(path) for path in sorted(inputs)})
    now = time.time()
    auth.update(start_epoch=now, stop_epoch=now+full, scout_wait_stop_epoch=now+120, role_limit_s=role)
    driver.write(doc / "AUTHORIZATION.json", auth)
    driver.launch(unit, "14-15", full+5, (driver.ROOT / entry, "supervise"), doc / "LAUNCH.json")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "register-recovery":
        register(REPAIR, SOURCE, driver.DOC / FIRST / "AUTHORIZATION.json", True)
    elif mode == "close-recovery":
        with patch.object(driver, "SOURCE", FIRST):
            driver.close("recovery")
    elif mode == "register-pair":
        template = driver.DOC / "southeast_same_side_box_post_eastbound_endpoints" / "AUTHORIZATION.json"
        register(PAIR, REPAIR, template, False)
    else:
        raise ValueError(mode)
