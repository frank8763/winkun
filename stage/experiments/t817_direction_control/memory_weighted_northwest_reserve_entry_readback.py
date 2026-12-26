"""Read back the fixed Stage endpoint entry records after the science cutoff."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_southwest_apron_driver as driver
import memory_weighted_timed_readback as transport


def pack(doc, run, entry, deadline):
    from three_arm_backup import archive

    auth = driver.read(doc / "AUTHORIZATION.json")
    inputs = auth["inputs_sha256"]
    paths = [driver.ROOT / name for name in inputs]
    assert all(path.stat().st_size <= auth["max_file_bytes"] for path in paths)
    for path, digest in zip(paths, inputs.values(), strict=True):
        assert driver.file_sha(path) == digest
    archives = [*paths, doc / "AUTHORIZATION.json", doc / "TRANSPORT_LAUNCH.json"]
    archive("memory-weighted-northwest-reserve-endpoint-entry", doc, archives, auth["run_bytes_max"], deadline)


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    doc, run, entry = map(Path, args[:3])
    if mode == "archive":
        pack(doc, run, entry, float(args[3]))
    else:
        assert mode == "transfer"
        with patch.object(transport, "__file__", __file__):
            transport.transfer(doc, run, entry)
