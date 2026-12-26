"""Retry the locked northwest reserve endpoints after prior admission-only failures."""

import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import memory_weighted_northwest_reserve_same_side_box_post_endpoints as original
import memory_weighted_south_extension_rect8_eastbound_endpoints as endpoints
import memory_weighted_southwest_apron_single_post_release_endpoints as prior
import memory_weighted_southwest_apron_driver as driver
from memory_weighted_parallel_stage_pause import pause_on_overlap

KEY = "northwest_reserve_same_side_box_post_endpoints_recovery3"
DOC = (driver.DOC / KEY).resolve()
RUN = (driver.RUN / KEY).resolve()
ENTRY = Path(__file__).resolve()


def register():
    source_doc = driver.DOC / "northwest_reserve_same_side_box_post_endpoints"
    source = driver.read(source_doc / "AUTHORIZATION.json")
    base = dict(source)
    base.update(
        state="REGISTERED_STAGE_NORTHWEST_RESERVE_SAME_SIDE_BOX_POST_ENDPOINTS_RECOVERY3",
        unit="stage-memory-weighted-northwest-reserve-same-side-box-post-endpoints-recovery3.service",
        start_epoch=time.time(),
        scout_wait_stop_epoch=time.time() + 120,
        stop_epoch=time.time() + 520,
        recovery_of=[
            "northwest_reserve_same_side_box_post_endpoints",
            "northwest_reserve_same_side_box_post_endpoints_recovery",
            "northwest_reserve_same_side_box_post_endpoints_recovery2",
        ],
    )
    DOC.mkdir(parents=True, exist_ok=True)
    protocol = source_doc / "PROTOCOL.md"
    (DOC / "PROTOCOL.md").write_text(
        protocol.read_text()
        + "\nRecovery3 retries the same locked root after two admission-only failures. "
          "It adds no seed, geometry, endpoint, or physics budget.\n"
    )
    inputs = {Path(path): sha for path, sha in source["inputs_sha256"].items()}
    inputs.update(
        {
            DOC / "PROTOCOL.md": driver.file_sha(DOC / "PROTOCOL.md"),
            ENTRY: driver.file_sha(ENTRY),
            driver.CODE / "memory_weighted_parallel_stage_pause.py":
                driver.file_sha(driver.CODE / "memory_weighted_parallel_stage_pause.py"),
        }
    )
    base["inputs_sha256"] = {str(path): sha for path, sha in sorted(inputs.items())}
    (DOC / "AUTHORIZATION.json").write_text(json.dumps(base, indent=2) + "\n")
    driver.launch(
        base["unit"].removesuffix(".service"),
        "14-15",
        525,
        (driver.ROOT / ENTRY, "supervise"),
        DOC / "LAUNCH.json",
    )


def supervise_or_role(role):
    auth = driver.read(DOC / "AUTHORIZATION.json")
    with patch.multiple(
        original,
        DOC=DOC,
        RUN=RUN,
        runner=SimpleNamespace(**vars(original.runner)),
    ):
        pass
    with patch.multiple(original, DOC=DOC, RUN=RUN),          patch.multiple(endpoints, DOC=DOC, RUN=RUN),          patch.multiple(endpoints.pair, DOC=DOC, RUN=RUN),          patch.multiple(endpoints.pair.runner, DOC=DOC, RUN=RUN, ENTRY=ENTRY),          patch.multiple(prior, DOC=DOC, RUN=RUN),          patch.object(endpoints, "zero", SimpleNamespace(
             open_training_session=original.open_qualified_session
         )):
        if role == "supervise":
            with pause_on_overlap(endpoints.runner, RUN):
                endpoints.pair.supervise(auth)
        else:
            assert role in endpoints.ROLE_WEIGHT
            result = endpoints.solve(auth, role)
            result["state"] = "STAGE_NORTHWEST_RESERVE_SAME_SIDE_BOX_POST_ENDPOINTS_RECOVERY3_AUDITED"
            result["progress_readback"] = prior.describe_progress(auth)
            endpoints.core.write(RUN / f"{role}_result.json", result)


if __name__ == "__main__":
    mode = __import__("sys").argv[1]
    if mode == "register":
        register()
    else:
        supervise_or_role(mode)
