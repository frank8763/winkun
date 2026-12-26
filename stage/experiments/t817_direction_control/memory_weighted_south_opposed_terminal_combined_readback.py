"""Archive the exited Stage terminal diagnostic and its bounded recovery."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_south_joint_combined_readback as combined

ENTRY = Path(__file__).resolve()
ORIGINAL = "south_opposed_box_post_terminal_progress_diagnostic"


if __name__ == "__main__":
    doc, run, entry = (Path(value).resolve() for value in sys.argv[1:4])
    mode = sys.argv[4]
    deadline = float(sys.argv[5]) if mode == "transfer" else None
    with patch.multiple(combined, ENTRY=ENTRY, ORIGINAL=ORIGINAL):
        receipt = combined.collect(doc, run, entry, mode, deadline)
    if receipt:
        print(receipt["state"], receipt["members"], receipt["original_bytes"], flush=True)
