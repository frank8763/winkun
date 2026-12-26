"""Run and independently audit the two fixed east-apron Stage endpoints."""

from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import memory_weighted_east_apron_southbound_inside_post_release_zero_step as reset
from memory_weighted_parallel_stage_pause import pause_on_overlap
import memory_weighted_south_extension_rect8_eastbound_endpoints as endpoints
import memory_weighted_southwest_apron_single_post_release_endpoints as metrics

runner, core = endpoints.runner, endpoints.core
DOC = runner.DOC.with_name("east_apron_southbound_inside_post_release_endpoints")
RUN = runner.RUN.with_name(DOC.name)


def open_qualified_session(*args):
    session, before, original, moved = reset.open_training_session(*args)
    return session, before, original, moved, None


def register():
    import memory_weighted_southwest_apron_driver as driver

    read = driver.read
    source = DOC.name.removesuffix("_endpoints")
    template = driver.DOC / "southeast_same_side_box_post_eastbound_endpoints" / "AUTHORIZATION.json"
    inputs = {
        driver.CODE / "memory_weighted_parallel_stage_pause.py",
        driver.CODE / "memory_weighted_southwest_apron_single_post_release_endpoints.py",
        driver.CODE / "memory_weighted_east_apron_southbound_inside_post_release_zero_step.py",
        driver.CODE / "memory_weighted_southwest_apron_single_post_release_zero_step.py",
        driver.DOC / source / "ROOT.json",
    }
    for key in (source, source+"_zero_step"):
        folder = driver.DOC / key
        receipt, index = (folder / name for name in ("BACKUP_READBACK_RECEIPT.json", "RESTORE_INDEX.json"))
        proof = read(receipt)
        assert proof["state"] == driver.VERIFIED and driver.file_sha(index) == proof["restore_index"]["sha256"]
        for row in read(index)["members"]:
            path = Path(row["path"])
            assert path.stat().st_size == row["bytes"] and driver.file_sha(path) == row["sha256"]
        inputs.update((receipt, index))

    def read_with_inputs(path):
        data = read(path)
        if path == template:
            data["inputs_sha256"].update({str(item): driver.file_sha(item) for item in inputs})
        return data

    cutoff = time.monotonic() + 60
    while any(runner.supervisor.overlapping_pids().values()):
        if time.monotonic() >= cutoff:
            driver.write(DOC/"WAIT.json", {"state": "NO_CLEAR_SAMPLE", "limit_s": 60})
            return
        time.sleep(.25)
    with patch.multiple(driver, SOURCE=source, read=read_with_inputs):
        driver.register("endpoints")


if __name__ == "__main__":
    role, = sys.argv[1:]
    if role == "register":
        register()
    else:
        auth = core.read(DOC / "AUTHORIZATION.json")
        with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()), patch.multiple(
                endpoints, DOC=DOC, RUN=RUN, zero=SimpleNamespace(open_training_session=open_qualified_session),
        ), patch.multiple(endpoints.pair, DOC=DOC, RUN=RUN):
            if role == "supervise":
                with pause_on_overlap(runner, RUN):
                    endpoints.pair.supervise(auth)
            else:
                assert role in endpoints.ROLE_WEIGHT
                result = endpoints.solve(auth, role)
                result["state"] = "STAGE_EAST_APRON_SOUTHBOUND_INSIDE_POST_RELEASE_ENDPOINTS_AUDITED"
                with patch.object(metrics, "RUN", RUN):
                    result["progress_readback"] = metrics.describe_progress(auth)
                core.write(RUN / f"{role}_result.json", result)
