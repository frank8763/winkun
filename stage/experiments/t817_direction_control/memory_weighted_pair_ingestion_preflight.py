"""Exercise the Stage pair ingestion boundary on fixed synthetic records."""

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import struct
import time

import supervise_model_validation as supervisor


LABEL = "pair_ingestion_preflight"
DOC = supervisor.ROOT / "stage/docs/day_20261206/memory_weighted_fork" / LABEL
RUN = supervisor.RUNS / "t817_direction_control/memory_weighted_fork" / LABEL
FORK = 10
HISTORY = 8
PREFIX_ACTION = (0.25, 0.0)
SOURCE = dict(family="training_family", parent="training_reset", goal="training_goal", split="train")
DEVELOPMENT = dict(family="development_family", parent="development_reset", goal="development_goal", split="development")
IDENTITY_FIELDS = ("scene", "reset", "target", "clock", "continuation", "fork_integration", "fork_hidden")
TERMINAL_FIELDS = {"reached", "collision", "timeout", "boundary", "censored"}


class Ineligible(ValueError):
    pass


def floats(values, size, reason):
    if len(values) != size or not all(math.isfinite(value) for value in values):
        raise Ineligible(reason)
    return struct.pack(f"<{size}f", *values)


def read_arm(arm):
    frames = arm["frames"]
    if len(frames) <= FORK:
        raise Ineligible("fork_unobserved")
    observation, commands, counts = [], [], []
    previous = floats((0., 0.), 2, "command")
    for index, frame in enumerate(frames):
        if frame["index"] != index or type(frame["steps"]) is not int or not 0 < frame["steps"] <= 100:
            raise Ineligible("frame_clock")
        if index < len(frames) - 1 and frame["steps"] != 100:
            raise Ineligible("frame_clock")
        command = floats(frame.get("executed", ()), 2, "command")
        packet = floats(frame["observation"], 120, "observation")
        if packet[117 * 4:119 * 4] != previous:
            raise Ineligible("previous_command")
        observation.append(packet)
        commands.append(command)
        counts.append(frame["steps"])
        previous = command
    return observation, commands, counts


def terminal(arm, counts):
    end = arm["end"]
    if end.keys() != TERMINAL_FIELDS or any(type(flag) is not bool for flag in end.values()):
        raise Ineligible("terminal_flags")
    if end["censored"]:
        raise Ineligible("censored")
    elapsed = sum(counts)
    if sum(end[name] for name in ("reached", "collision", "timeout")) != 1 or elapsed > arm["clock"]:
        raise Ineligible("terminal_flags")
    if end["timeout"] and elapsed != arm["clock"]:
        raise Ineligible("terminal_clock")
    return end["reached"] and not end["boundary"]


def ingest(pair, registry):
    if pair.keys() != {"source", "arms"}:
        raise Ineligible("query_fields")
    source = pair["source"]
    if source not in registry or source["split"] != "train":
        raise Ineligible("source_role")
    for item in registry:
        if item["split"] != "train" and any(item[key] == source[key] for key in ("family", "parent", "goal")):
            raise Ineligible("split_overlap")
    first, second = pair["arms"]
    if (first["branch"], second["branch"]) != ("keep", "adapt"):
        raise Ineligible("branch_identity")
    if any(first[key] != second[key] for key in IDENTITY_FIELDS):
        raise Ineligible("fork_identity")
    observations, commands, counts = read_arm(first)
    other_obs, other_cmd, other_counts = read_arm(second)
    if (observations[:FORK + 1] != other_obs[:FORK + 1] or commands[:FORK] != other_cmd[:FORK]
            or counts[:FORK] != other_counts[:FORK]):
        raise Ineligible("common_prefix")
    if commands[FORK] == other_cmd[FORK]:
        raise Ineligible("fork_command")
    if terminal(first, counts) == terminal(second, other_counts):
        raise Ineligible("no_safe_contrast")
    history = zip(observations[FORK - HISTORY:FORK], commands[FORK - HISTORY:FORK], strict=True)
    return b"".join(packet + action for packet, action in history) + observations[FORK]


def packet(index, previous):
    observation = [0.] * 120
    observation[0] = index / 32
    observation[117:119] = previous
    return observation


def fixture():
    arms = []
    for branch, steer in (("keep", 0.125), ("adapt", -0.125)):
        frames = []
        previous = (0., 0.)
        for index in range(FORK + 2):
            command = list(PREFIX_ACTION if index < FORK else (0.25, steer))
            frames.append(dict(index=index, steps=100, observation=packet(index, previous), executed=command))
            previous = command
        end = dict.fromkeys(TERMINAL_FIELDS, False)
        end["reached" if branch == "keep" else "collision"] = True
        arms.append(dict(branch=branch, scene="synthetic_scene", reset="synthetic_reset",
                         target="synthetic_target", clock=1200, continuation="fixed_synthetic_suffix",
                         fork_integration="synthetic_integration", fork_hidden="synthetic_hidden",
                         end=end, frames=frames))
    return dict(source=SOURCE.copy(), arms=arms), [SOURCE.copy(), DEVELOPMENT.copy()]


def exercise(name):
    pair, registry = fixture()
    first, second = pair["arms"]
    end = second["end"]
    match name:
        case "collision":
            pass
        case "timeout":
            end.update(collision=False, timeout=True)
            second["frames"][FORK + 1]["observation"][0] = 0.75
        case "boundary":
            end.update(collision=False, reached=True, boundary=True)
            second["frames"][FORK + 1]["observation"][0] = 0.5
        case "cross_split_parent":
            registry[1]["parent"] = SOURCE["parent"]
        case "cross_split_goal":
            registry[1]["goal"] = SOURCE["goal"]
        case "development_source":
            pair["source"] = registry[1]
        case "false_prefix":
            second["frames"][0]["observation"][0] = 0.25
        case "different_hidden":
            second["fork_hidden"] = "different_synthetic_hidden"
        case "missing_command":
            del second["frames"][FORK]["executed"]
        case "wrong_previous":
            second["frames"][FORK]["observation"][117] = 0.0
        case "censored":
            end.update(collision=False, censored=True)
        case "future_query":
            pair["query_extra"] = deepcopy(first["frames"][FORK + 1]["observation"])
        case "same_terminal":
            end.update(collision=False, reached=True)
        case _:
            raise ValueError(name)
    try:
        return "eligible", ingest(pair, registry)
    except Ineligible as error:
        return str(error), None


def solve(auth, audit):
    isolated = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    cases, queries = {}, []
    for name, expected in auth["expected"].items():
        supervisor.check_resources()
        actual, query = exercise(name)
        assert actual == expected, (name, actual, expected)
        cases[name] = actual
        if query is not None:
            queries.append(query)
    assert len(queries) == 3 and all(query == queries[0] for query in queries)
    if audit:
        expected_values = []
        for decision in range(2, 11):
            # Derive expected fields from the registered fixture independently of packet() and ingest().
            expected_values.extend([decision / 32, *([0.] * 116), .25, 0., 0.])
            if decision < 10:
                expected_values.extend([.25, 0.])
        assert struct.pack(f"<{len(expected_values)}f", *expected_values) == queries[0]
    return dict(state="SYNTHETIC_PAIR_INGESTION_QUALIFIED", cases=cases, accepted=3, rejected=10,
                query_bytes=len(queries[0]), query_sha256=hashlib.sha256(queries[0]).hexdigest(),
                real_records=0, native=0, native_physics_steps=0, model_calls=0, optimizer_steps=0,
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
