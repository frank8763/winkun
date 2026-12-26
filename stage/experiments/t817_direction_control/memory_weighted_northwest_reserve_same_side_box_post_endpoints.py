"""Run the two fixed Stage endpoints and verify both from their raw records."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import memory_weighted_northwest_reserve_same_side_box_post_zero_step as reset
from memory_weighted_parallel_stage_pause import pause_on_overlap
import memory_weighted_south_extension_rect8_eastbound_endpoints as endpoints
import memory_weighted_southwest_apron_single_post_release_endpoints as prior

runner, core = endpoints.runner, endpoints.core
DOC = runner.DOC.with_name("northwest_reserve_same_side_box_post_endpoints")
RUN = runner.RUN.with_name(DOC.name)


def open_qualified_session(*args):
    session, before, original, moved = reset.open_training_session(*args)
    return session, before, original, moved, None


def register():
    import memory_weighted_southwest_apron_driver as driver

    initial_read = driver.read
    source = DOC.name.removesuffix("_endpoints")
    template = driver.DOC / "southeast_same_side_box_post_eastbound_endpoints" / "AUTHORIZATION.json"
    dependencies = [driver.CODE / name for name in (
        "memory_weighted_parallel_stage_pause.py", "memory_weighted_southwest_apron_single_post_release_endpoints.py",
        "memory_weighted_northwest_reserve_same_side_box_post_zero_step.py",
    )]
    dependencies.extend(driver.DOC / source / name for name in ("BACKUP_READBACK_RECEIPT.json", "RESTORE_INDEX.json"))
    assert initial_read(dependencies[-2])["state"] == driver.VERIFIED

    def read_with_dependencies(path):
        value = initial_read(path)
        if path == template:
            for item in dependencies:
                value["inputs_sha256"][str(item)] = driver.file_sha(item)
        return value

    with patch.multiple(driver, SOURCE=source, read=read_with_dependencies):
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
                result["state"] = "STAGE_NORTHWEST_RESERVE_SAME_SIDE_BOX_POST_ENDPOINTS_AUDITED"
                with patch.object(prior, "RUN", RUN):
                    result["progress_readback"] = prior.describe_progress(auth)
                core.write(RUN / f"{role}_result.json", result)
