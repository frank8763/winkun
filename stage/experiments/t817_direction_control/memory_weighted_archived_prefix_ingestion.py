"""Validate causal queries on the three existing north-wall training records."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import time

import numpy as np

import supervise_model_validation as supervisor


LABEL = "archived_prefix_ingestion"
DOC = supervisor.ROOT / "stage/docs/day_20261206/memory_weighted_fork" / LABEL
RUN = supervisor.RUNS / "t817_direction_control/memory_weighted_fork" / LABEL
FORK = 55
HISTORY = 8


def sha(data):
    return hashlib.sha256(data).hexdigest()


def exact(first, second):
    return first.shape == second.shape and first.dtype == second.dtype and first.tobytes() == second.tobytes()


def load_record(source, cap):
    path = supervisor.ROOT / source["path"]
    assert sha(path.read_bytes()) == source["sha256"]
    keys = ("states", "actions", "native_counts", "end_flags", "max_xy", "hold_hash", "weights",
            "initial_native_integration", "fork_integration", "scene", "goal")
    with np.load(path, allow_pickle=False) as stored:
        record = {key: stored[key] for key in keys}
    states, actions, counts = (record[key] for key in ("states", "actions", "native_counts"))
    length = len(counts)
    assert FORK < length and states.shape == (length, 120) and actions.shape == (length, 2)
    assert states.dtype == actions.dtype == np.dtype("<f4")
    assert np.isfinite(states).all() and np.isfinite(actions).all()
    assert (counts[:-1] == 100).all() and 0 < counts[-1] <= 100
    assert record["hold_hash"].shape == record["max_xy"].shape == (length,)
    assert exact(states[1:, 117:119], actions[:-1])
    assert (record["weights"][:FORK] == 1).all()
    assert (record["weights"][FORK:] == source["weight"]).all()
    steps = int(counts.sum())
    assert steps == source["archived_steps"] and steps < cap
    flags = record["end_flags"]
    assert flags.shape == (length, 3) and not flags[:-1].any() and flags[-1].tolist() == [1, 0, 0]
    assert np.isfinite(record["max_xy"]).all() and record["max_xy"].max() <= 7.
    return record


def query_bytes(record, audit):
    states, actions = record["states"], record["actions"]
    if audit:
        packed = bytearray()
        for index in range(FORK - HISTORY, FORK):
            packed.extend(struct.pack("<122f", *states[index], *actions[index]))
        packed.extend(struct.pack("<120f", *states[FORK]))
        return bytes(packed)
    history = np.concatenate((states[FORK - HISTORY:FORK], actions[FORK - HISTORY:FORK]), axis=1)
    return history.tobytes() + states[FORK].tobytes()


def solve(auth, audit):
    isolated = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    assert auth["decision"] == FORK and auth["clock"] == 34697
    reference, left, right = [load_record(source, auth["clock"]) for source in auth["sources"]]
    identity = auth["reset_identity"]
    assert reference["scene"].item() == identity["scene_sha256"]
    assert reference["goal"].tolist() == identity["goal_xy"]
    assert sha(reference["initial_native_integration"].tobytes()) == identity["integration_sha256"]
    assert sha(reference["states"][0].tobytes()) == identity["initial120_sha256"]
    assert exact(reference["fork_integration"], reference["initial_native_integration"])
    assert exact(left["fork_integration"], right["fork_integration"])
    assert sha(left["fork_integration"].tobytes()) == auth["fork_integration_sha256"]
    for record in (left, right):
        for key in ("scene", "goal", "initial_native_integration"):
            assert exact(record[key], reference[key])
        for key in ("hold_hash", "native_counts", "actions"):
            assert exact(record[key][:FORK], reference[key][:FORK])
        assert exact(record["states"][:FORK + 1], reference["states"][:FORK + 1])
    supervisor.check_resources()
    records = (reference, left, right)
    queries = [query_bytes(record, audit) for record in records]
    assert all(query == queries[0] for query in queries)
    assert len(queries[0]) == 4384
    commands = [record["actions"][FORK] for record in records]
    assert len({command.tobytes() for command in commands}) == 3
    rows = [dict(weight=source["weight"], fork_command=command.tolist(),
                 physical_steps=source["archived_steps"], collision=True, reached=False,
                 timeout=False, boundary=False, censored=False)
            for source, command in zip(auth["sources"], commands, strict=True)]
    return dict(state="ARCHIVED_PREFIX_QUERY_VALIDATED_NO_SAFE_CONTRAST", rows=rows,
                common_decisions=FORK, query_bytes=len(queries[0]), query_sha256=sha(queries[0]),
                eligible_pairs=0, real_records=3, native=0, native_physics_steps=0, model_calls=0, optimizer_steps=0,
                elapsed_seconds=time.monotonic() - started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = json.loads((DOC / "AUTHORIZATION.json").read_text())
    supervisor.DOC, supervisor.RUN, supervisor.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        role = "audit" if args.audit else "main"
        supervisor.save(f"{role}_result.json", solve(auth, args.audit))
