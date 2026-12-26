"""Use the original bounded readback service with the continuation Release."""
from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_block_readback as block
import three_arm_backup as backup

TAG = "stage-t817-direction-control-2026-12-05-vol2"
ENTRY = Path(__file__).resolve()
ORIGINAL = Path(block.__file__).resolve()


def run():
    doc, run_dir, science = map(lambda arg: Path(arg).resolve(), sys.argv[1:4])
    mode = sys.argv[4]
    if mode == "transfer":
        archive = backup.archive

        def include_original(label, directory, files, allowance, deadline):
            return archive(label, directory, [*files, ORIGINAL], allowance, deadline)

        with patch.object(backup, "TAG", TAG), patch.object(backup, "archive", include_original), patch.object(block, "__file__", str(ENTRY)):
            block.main(doc, run_dir, science, mode, float(sys.argv[5]))
    else:
        with patch.object(block, "__file__", str(ENTRY)):
            block.main(doc, run_dir, science, mode)


if __name__ == "__main__":
    run()
