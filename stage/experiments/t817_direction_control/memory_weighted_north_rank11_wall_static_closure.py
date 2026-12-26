"""Run the registered rank 11 static block."""

from pathlib import Path

from memory_weighted_north_rank11_wall_closure import main


if __name__ == "__main__":
    main("static", Path(__file__).resolve())
