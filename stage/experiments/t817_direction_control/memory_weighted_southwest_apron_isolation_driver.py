"""Continue at the same Stage gate following an isolation interruption."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_southwest_apron_finish_recovery as finish
import memory_weighted_southwest_apron_recovery_driver as previous

driver = previous.driver
FIRST = previous.REPAIR
KEY = FIRST.replace("_recovery", "_isolation")


def register(key, parent, template, zero):
    read = driver.read
    dependencies = {str(driver.CODE / "memory_weighted_parallel_stage_pause.py"),
                    str(Path(__file__).relative_to(driver.ROOT))}
    if not zero:
        dependencies.add(str(driver.CODE / ("memory_weighted_" + KEY + ".py")))

    def read_with_dependencies(path):
        result = read(path)
        if path == template:
            result["inputs_sha256"].update(dict.fromkeys(dependencies, "pin-on-registration"))
        return result

    with patch.object(driver, "read", read_with_dependencies):
        previous.register(key, parent, template, zero)



if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "register":
        assert driver.read(driver.DOC / FIRST / "BACKUP_READBACK_RECEIPT.json")["state"] == driver.VERIFIED
        template = driver.DOC / FIRST / "AUTHORIZATION.json"
        with patch.object(previous, "FIRST", FIRST):
            register(KEY, driver.SOURCE, template, True)
    elif mode == "close":
        with patch.object(finish, "REPAIR", KEY):
            finish.close()
    elif mode == "endpoints":
        template = driver.DOC / "southeast_same_side_box_post_eastbound_endpoints" / "AUTHORIZATION.json"
        register(previous.PAIR, KEY, template, False)
    else:
        raise ValueError(mode)
