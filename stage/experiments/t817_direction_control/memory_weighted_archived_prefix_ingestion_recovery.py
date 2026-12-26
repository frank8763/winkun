"""Read the immutable archived prefix with its native SHA-256 row format."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import memory_weighted_archived_prefix_ingestion as original


SUPERVISOR = original.supervisor
LABEL = "archived_prefix_ingestion_recovery"
DOC = original.DOC.with_name(LABEL)
RUN = original.RUN.with_name(LABEL)


def load_record(source, cap):
    path = SUPERVISOR.ROOT / source["path"]
    assert original.sha(path.read_bytes()) == source["sha256"]
    keys = ("states", "actions", "native_counts", "end_flags", "max_xy", "hold_hash", "weights",
            "initial_native_integration", "fork_integration", "scene", "goal")
    with np.load(path, allow_pickle=False) as stored:
        record = {key: stored[key] for key in keys}
    states, commands, counts = (record[key] for key in ("states", "actions", "native_counts"))
    length = len(counts)
    assert original.FORK < length and states.shape == (length, 120) and commands.shape == (length, 2)
    assert states.dtype == commands.dtype == np.dtype("<f4")
    assert np.isfinite(states).all() and np.isfinite(commands).all()
    assert (counts[:-1] == 100).all() and 0 < counts[-1] <= 100
    assert record["hold_hash"].dtype == np.uint8 and record["hold_hash"].shape == (length, 32)
    assert record["max_xy"].shape == (length,)
    assert original.exact(states[1:, 117:119], commands[:-1])
    assert (record["weights"][:original.FORK] == 1).all()
    assert (record["weights"][original.FORK:] == source["weight"]).all()
    steps = int(counts.sum())
    assert steps == source["archived_steps"] and steps < cap
    flags = record["end_flags"]
    assert flags.shape == (length, 3) and not flags[:-1].any() and flags[-1].tolist() == [1, 0, 0]
    assert np.isfinite(record["max_xy"]).all() and record["max_xy"].max() <= 7.
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = json.loads((DOC / "AUTHORIZATION.json").read_text())
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        with patch.object(original, "load_record", load_record):
            SUPERVISOR.save(f"{role}_result.json", original.solve(auth, args.audit))
