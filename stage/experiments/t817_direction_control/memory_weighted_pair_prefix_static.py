"""Run the registered static phase of the paired-prefix qualification."""
from pathlib import Path
import sys

from memory_weighted_north_south_prefix import dispatch


if __name__ == "__main__":
    mode, = sys.argv[1:]
    dispatch("static", Path(__file__).resolve(), mode)
