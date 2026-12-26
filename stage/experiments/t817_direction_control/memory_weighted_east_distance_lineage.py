"""Audit the original east-distance source and its missing pure T501 arm."""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard
from memory_weighted_northwest_lineage_screen import lower_bound, read_route
from memory_weighted_west_flank_path_separation import distances


DOC = core.DOC / "east_distance_lineage"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
ROOT_ID = "train_weight_old_east"


def rows_for(block, role, root):
    report = core.read(core.BASE_RUN / block / f"{role}_result.json")
    rows = report["roots"] if block == "forks" else report["rows"]
    row, = [item for item in rows if item["root"] == root]
    return report, row


def check_attempts(root, auth):
    ledger = core.BASE_RUN / "forks" / "ATTEMPTS.jsonl"
    hits = []
    tokens = (ROOT_ID, str(root["seed"]), "[5.65, 2.75]", "[5.65,2.75]")
    for filename in auth["evidence_registry"]:
        path = core.ROOT / filename
        content = path.read_text()
        if any(token in content for token in tokens):
            hits.append(filename)
    roots_path = core.DOC / "ROOTS.json"
    assert sorted(hits) == sorted(str(path.relative_to(core.ROOT)) for path in (roots_path, ledger))
    lines = [json.loads(line) for line in ledger.read_text().splitlines()]
    matching = [line for line in lines if line["root"] == ROOT_ID]
    assert [(line["index"], line["weight"]) for line in matching] == [(3, 0.), (4, .5), (5, 1.)]
    assert root["fork_decision"] > 0 and core.WINDOW == 10
    return dict(scoped_files=len(auth["evidence_registry"]), scheduled_window_arms=len(matching),
                pure_t501_attempt_found=False, weight_one_arm_index=5, shared_prefix_decisions=root["fork_decision"])


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    role = "audit" if audit else "main"
    guard = make_guard(min(auth["stop_epoch"], time.time() + auth[f"{role}_limit_s"]), audit=True)
    guard()
    registry = core.read(core.DOC / "ROOTS.json")
    assert registry["state"] == "NEW_TRAINING_ONLY_ROOTS_LOCKED_BEFORE_EXECUTION"
    root, = [item for item in registry["roots"] if item["id"] == ROOT_ID]
    evidence = check_attempts(root, auth)
    report, east_row = rows_for("forks", role, ROOT_ID)
    assert east_row["role"] == root["role"] and east_row["prefix_exact"] and report["policies"] == auth["policies"]
    east_arm, = [item for item in east_row["rows"] if item["weight"] == 1.]
    assert east_arm["raw_sha256"] == auth["east"]["sha256"] and east_arm["timeout"] and east_arm["physics"] == 40000
    reset_report = core.read(core.BASE_RUN / "qualification" / f"{role}_result.json")
    known = reset_report["resets"][registry["roots"].index(root)]
    assert known == auth["east"]["identity"] and known["goal_xy"] == root["goal"]
    assert known["actual_execution_pose"][:2] == root["start"]
    reference = auth["north"] + auth["northeast"]
    assert all(item["identity"]["scene_sha256"] == known["scene_sha256"] for item in reference)
    assert all(item["identity"]["integration_sha256"] != known["integration_sha256"] and
               item["identity"]["goal_xy"] != known["goal_xy"] and item["seed"] != root["seed"] for item in reference)
    for block, items in (("endpoint_qualification", auth["north"]), ("reverse_qualification", auth["northeast"])):
        report, row = rows_for(block, role, items[0]["root"])
        assert report["policies"] == auth["policies"]
        assert [arm["file_sha256"] for arm in row["endpoints"]] == [item["sha256"] for item in items]
    east = read_route(auth["east"])
    selected = next((i for i, point in enumerate(east) if math.dist(point, east[0]) >= 1.30), None)
    bounds = []
    if selected is not None:
        segment = east[:selected+1]
        paths = [read_route(item) for item in reference]
        north_stop = len(paths[1])
        assert 60 < north_stop <= len(paths[0])
        for i, path in enumerate(paths):
            ref = path[60:north_stop] if i < 2 else path
            samples = distances(segment, ref, guard, audit)
            bounds.append(dict(root=reference[i]["root"], weight=reference[i]["weight"],
                               sampled_min_m=round(float(samples.min()), 8),
                               distance_lower_bound_m=lower_bound(samples, segment)))
    guard()
    cleared = len(bounds) == 4 and min(row["distance_lower_bound_m"] for row in bounds) >= .65
    return dict(state="EAST_DISTANCE_LINEAGE_MEASURED", root=ROOT_ID, evidence=evidence, original_t786=east_arm,
                compared_paths=bounds, first_entry_decision=selected, qualified=cleared,
                native=0, native_physics_steps=0, model_calls=0, sampling_calls=0, optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC / "AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN / f"{role}_result.json", solve(auth, args.audit))
