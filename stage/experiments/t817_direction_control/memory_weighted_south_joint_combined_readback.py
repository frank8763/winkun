"""Read back the South preparation's first write attempt and bounded recovery together."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_block_readback as transport
import memory_weighted_southwest_apron_driver as driver


ENTRY = Path(__file__).resolve()
ORIGINAL = "south_inner_eastbound_joint_preparation"


def collect(doc, run, entry, mode, deadline):
    if mode != "transfer":
        with patch.object(transport, "__file__", str(ENTRY)):
            return transport.main(doc, run, entry, mode, deadline)

    import three_arm_backup

    original = three_arm_backup.archive

    def archive(label, proof_dir, members, allowance, stop):
        first_files = (*((driver.ROOT / driver.DOC / ORIGINAL).rglob("*")),
                       *((driver.ROOT / driver.RUN / ORIGINAL).rglob("*")))
        combined = members + [p for p in first_files if p.is_file()]
        combined += [ENTRY, Path(transport.__file__).resolve(),
                     driver.ROOT / driver.CODE / ("memory_weighted_"+ORIGINAL+".py")]
        return original(label, proof_dir, combined, driver.read(doc/"AUTHORIZATION.json")["archive_combined_limit"], stop)

    with patch.object(three_arm_backup, "archive", archive):
        return transport.main(doc, run, entry, mode, deadline)


if __name__=="__main__":
    doc, run, entry = (Path(p).resolve() for p in sys.argv[1:4])
    mode = sys.argv[4]
    receipt = collect(doc, run, entry, mode, float(sys.argv[5]) if mode=="transfer" else None)
    if receipt:
        print(receipt["state"], receipt["members"], receipt["original_bytes"], flush=True)
