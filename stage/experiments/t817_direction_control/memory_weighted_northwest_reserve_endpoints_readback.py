"""Archive the exited northwest endpoint admission and recovery together."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_southwest_apron_driver as driver
import memory_weighted_timed_readback as transport

KEY = "northwest_reserve_same_side_box_post_endpoints_recovery"
ENTRY = Path(__file__).resolve()


def pack(doc, run, entry, deadline):
    from three_arm_backup import archive

    first = KEY.removesuffix("_recovery")
    files = [entry, ENTRY, Path(transport.__file__).resolve(),
             driver.ROOT / driver.CODE / f"memory_weighted_{first}.py"]
    ignored = {"RESTORE_INDEX.json", "BACKUP_READBACK_RECEIPT.json", "TRANSPORT_RETRIES.jsonl"}
    for folder in (doc, run, doc.with_name(first), run.with_name(first)):
        files.extend(path for path in folder.rglob("*") if path.is_file()
                     and path.name not in ignored and not path.name.endswith(".verified.json")
                     and "timed_readback" not in path.relative_to(folder).parts)
    base = (doc / "AUTHORIZATION.json") if (doc / "AUTHORIZATION.json").exists() else doc.with_name(first) / "AUTHORIZATION.json"
    archive("memory-weighted-northwest-reserve-box-post-endpoint-attempts", doc, files,
            driver.read(base)["run_bytes_max"], deadline)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "archive":
        pack(*map(Path, sys.argv[2:5]), float(sys.argv[5]))
    else:
        with patch.object(transport, "__file__", str(ENTRY)):
            if mode == "schedule":
                transport.schedule(KEY)
            else:
                assert mode == "transfer"
                doc, run, entry = map(Path, sys.argv[2:5])
                transport.transfer(doc if (doc / "AUTHORIZATION.json").exists() else doc.with_name(KEY.removesuffix("_recovery")),
                                   run, entry)
