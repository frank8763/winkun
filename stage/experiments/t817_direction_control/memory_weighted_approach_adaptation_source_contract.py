"""Qualify archived successful approach traces and lock a distinct target root."""

import argparse
from fractions import Fraction
import math
from pathlib import Path
import time

import numpy as np

import memory_weighted_approach_alignment as alignment
import memory_weighted_fork as core
import memory_weighted_wide_training_obstacle_sources as previous
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "approach_adaptation_source_contract"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
TRAIN = ("t502_field_sector0_offset1", "t502_field_sector7_offset2")
TRANSFER = "train_reverse_east"
HISTORY = 8
BANDS = (1.30, .65)


def qualification_root(auth, sources):
    base = core.BASE_RUN.parent / "t859_explicit_scene_geometry"
    metadata = core.read(base / "main_result.json")["rows"]
    point = metadata[TRAIN[0]]["goal_xy"]
    start_hashes = {metadata[task]["integration_sha256"] for task in TRAIN}
    assert len(start_hashes) == len(TRAIN) and all(metadata[task]["goal_xy"] == point for task in TRAIN)
    assert all(metadata[task]["scene_sha256"] == auth["scene"] for task in TRAIN)
    for row in sources:
        identity = metadata[row["task"]]
        assert row["reset_sha256"] == identity["integration_sha256"]
        assert row["initial120_sha256"] == identity["initial120_sha256"] and row["goal_xy"] == point

    reverse_doc = core.DOC / "reverse_qualification"
    reverse_run = core.BASE_RUN / reverse_doc.name
    root, = (entry for entry in core.read(reverse_doc / "ROOTS.json")["roots"] if entry["id"] == TRANSFER)
    observed, = (entry for entry in core.read(reverse_run / "RESET_CHECKS.json")["resets"] if entry["root"] == TRANSFER)
    terminal, = (entry for entry in core.read(reverse_run / "main_result.json")["rows"] if entry["root"] == TRANSFER)
    assert observed["scene_sha256"] != auth["scene"] and observed["integration_sha256"] not in start_hashes
    assert observed["goal_xy"] == root["goal"] and point != root["goal"] and root["family"] == terminal["family"]
    assert all(ep["timeout"] and not ep["safe"] and not ep["contact"] and not ep["boundary"]
               and ep["physics"] == root["cap"] for ep in terminal["endpoints"])
    shared = sorted(task for task, row in metadata.items() if task not in TRAIN and row["goal_xy"] == point)
    return dict(task=TRANSFER, family=root["family"], goal_xy=root["goal"], physics_cap=root["cap"],
                scene_sha256=observed["scene_sha256"], reset_sha256=observed["integration_sha256"],
                initial120_sha256=observed["initial120_sha256"], controls=["timeout", "timeout"],
                shared_training_goal=point, metadata_only_other_roles_with_same_goal=shared)


def read_episode(item, auth, audit):
    data = previous.load(item, auth)
    fields = ("poses", "next_poses", "next_states_tail", "raw_actions", "locations",
              "innovations", "sigma", "atom", "logp", "ownership", "task_goal_xy")
    with np.load(core.ROOT / item["path"], allow_pickle=False) as record:
        data.update({key: record[key] for key in fields})
    assert core.same(data["goal"], data["task_goal_xy"])
    assert data["next_states_tail"].shape == (1, data["states"].shape[1])
    assert core.same(data["next_states_tail"][0, 117:119], data["actions"][-1])
    assert not data["ownership"].any() and np.isfinite(data["logp"]).all()
    assert data["logp"].shape == (len(data["states"]),)
    action, mean = alignment.controls(data, audit)
    check_density(data, item["safe"])
    distance, angle = alignment.geometry(data["poses"], data["goal"], audit)
    stop, _ = alignment.geometry(data["next_poses"][-1:], data["goal"], audit)
    bands = []
    for band in BANDS:
        hits = np.flatnonzero(distance <= band)
        index = int(hits[0]) if len(hits) else None
        bands.append(None if index is None else dict(row=index, distance_m=round(float(distance[index]), 8),
                     heading_deg=round(float(angle[index]), 8), causal_history=index >= HISTORY))
    return data, dict(source=item["path"], sha256=item["sha256"], rows=len(distance), reached=item["safe"],
                      timeout=not item["safe"], collision=False, boundary=False, missing=False,
                      bands=bands, final_distance_m=round(float(stop[0]), 8),
                      saturated_axes=((np.abs(action) == 1.).sum(axis=0)).tolist(),
                      signed_mean_residual=(action-mean).mean(axis=0).round(8).tolist(),
                      density_sha256=core.sha(data["logp"].tobytes()),
                      actions_sha256=core.sha(data["actions"].tobytes()),
                      states_sha256=core.sha(data["states"].tobytes()))


def check_density(data, sampled):
    if not sampled:
        assert not data["logp"].any() and not data["innovations"].any()
        return
    edge = (1. + float(np.nextafter(np.float32(1), np.float32(0)))) / 2
    assert np.array_equal(data["atom"], (data["actions"] == 1.).astype(np.int8) - (data["actions"] == -1.))
    rows = []
    for location, raw, atom in zip(data["locations"], data["raw_actions"], data["atom"], strict=True):
        terms = []
        for mu, value, side, scale in zip(location, raw, atom, data["sigma"], strict=True):
            if side:
                terms.append(math.log(.5 * math.erfc((edge-side*mu)/(scale*math.sqrt(2.)))))
            else:
                terms.append(-.5*((value-mu)/scale)**2 - math.log(scale*math.sqrt(2.*math.pi)))
        rows.append(sum(terms))
    np.testing.assert_allclose(rows, data["logp"], atol=2e-12, rtol=0.)


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time() + auth["audit_limit_s" if audit else "main_limit_s"])
    guard = make_guard(deadline, audit=True)
    assert tuple(pair[0]["task"] for pair in auth["pairs"]) == TRAIN
    rows = []
    for control, sampled in auth["pairs"]:
        guard()
        baseline, baseline_row = read_episode(control, auth, audit)
        arriving, arriving_row = read_episode(sampled, auth, audit)
        for key in ("initial_native_integration", "goal", "step_cap"):
            assert core.same(baseline[key], arriving[key])
        assert core.same(baseline["states"][0], arriving["states"][0])
        assert arriving_row["reached"] and baseline_row["timeout"]
        outer = arriving_row["bands"][0]
        split = outer["row"] if outer is not None else None
        eligible = split is not None and min(split, arriving_row["rows"]-split) >= HISTORY
        weights = None
        if eligible:
            n = arriving_row["rows"]
            ordinary, early, late = Fraction(1, 2*n), Fraction(1, 4*split), Fraction(1, 4*(n-split))
            assert n*ordinary == split*early + (n-split)*late == Fraction(1, 2)
            weights = dict(uniform_per_row=str(ordinary), pre_entry_per_row=str(early),
                           approach_per_row=str(late), split_row=split)
        rows.append(dict(task=sampled["task"], reset_sha256=core.sha(arriving["initial_native_integration"].tobytes()),
                         initial120_sha256=core.sha(arriving["states"][0].tobytes()), goal_xy=arriving["goal"].tolist(),
                         uniform_and_segment_weights=weights, sampled=arriving_row, deterministic=baseline_row))
    guard()
    training_rows = sum(row["sampled"]["rows"] for row in rows)
    assert training_rows == 583
    return dict(state="APPROACH_ADAPTATION_SOURCE_CONTRACT_MEASURED", rows=rows, training_rows=training_rows,
                reset_families=2, target_families=1, next_qualification=qualification_root(auth, rows),
                eligible_for_optimizer_preflight=all(row["uniform_and_segment_weights"] is not None for row in rows),
                native=0, native_physics_steps=0, model_calls=0, optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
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
