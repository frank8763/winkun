"""Run the registered rank 11 zero step block."""

from pathlib import Path

from memory_weighted_north_rank11_wall_closure import main


if __name__ == "__main__":
    main("zero_step", Path(__file__).resolve())
