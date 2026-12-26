"""Verify one later fork on the two archived South Inner success histories."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_south_inner_3600 as paired


cycle, replay, pair, core = paired.cycle, paired.replay, paired.pair, paired.core
FAILED_DOC, FAILED_RUN = paired.DOC, paired.RUN
DOC = cycle.DOC / "south_inner_7800_two_arm"
RUN = cycle.RUN / DOC.name
ENTRY = Path(__file__).resolve()
UNIT = "stage-south-inner-7800-two-arm"
FORK = 78
FORK_STEP = FORK * paired.HOLD
LOCKS = (
    ("0600e8346172a5f1e12de32cd1f48332af5b158c3ff9b1b5cb896f96e919cd69",
     "10789bdc7afdf881e68d373d55414695ff793466a2dd6ef320a8c1de8dec0426"),
    ("663f89afc623c7acea1b5a4175e7581c051f6174bf2a11aacf83beffb06264fa",
     "30874b8451c7596f8f7ebfbf32d5c0d38221e2062b19c3a4cd3d4e6f025d47ed"),
)


@contextmanager
def bindings():
    with patch.multiple(paired, DOC=DOC, RUN=RUN, ENTRY=ENTRY, UNIT=UNIT,
                        FORK=FORK, FORK_STEP=FORK_STEP, preflight=preflight):
        yield


def goal_metrics(pose, target):
    dx, dy = (np.asarray(target) - pose[:, :2]).T
    w, x, y, z = pose[:, 3:7].T
    sin_yaw = 2 * (w*z + x*y)
    cos_yaw = 1 - 2 * (y*y + z*z)
    bearing = np.abs(np.rad2deg(np.arctan2(cos_yaw*dy-sin_yaw*dx, cos_yaw*dx+sin_yaw*dy)))
    return np.hypot(dx, dy), bearing


def at_first_crossing(distance, angle, grid):
    after = np.searchsorted(-np.minimum.accumulate(distance), -grid)
    assert (after > 0).all() and (after < len(distance)).all()
    before = after - 1
    part = (distance[before] - grid) / (distance[before] - distance[after])
    assert ((part >= 0) & (part <= 1)).all()
    return after + part, angle[before] + part * (angle[after] - angle[before])


def preflight():
    assert os.sched_getaffinity(0) == {14}
    cycle.quiet()
    assert not RUN.exists() and not (DOC/"AUTHORIZATION.json").exists()
    assert cycle.verified_close(FAILED_DOC)["qualification_state"] == "SOUTH_3600_0_OF_2_ARRIVALS"
    auth, pins, _ = paired.input_contract()
    failed_paths = [FAILED_DOC/"EXECUTION.json", FAILED_RUN/"main_result.json",
                    Path(paired.__file__).resolve()]
    for job in paired.jobs():
        failed_paths.extend(FAILED_RUN/job["id"]/name for name in ("physics.npz", "commands.npz", "episode.npz"))
    for path in (*failed_paths, *cycle.verified_index(FAILED_DOC, failed_paths)):
        pins[str(path.relative_to(cycle.ROOT))] = cycle.file_sha(path)
    root = cycle.read(cycle.ROOT/auth["sources"]["south"]["root_file"])
    assert (root["cap"], root["hold_physics_steps"], root["physics_step_s"]) == (paired.CAP, paired.HOLD, .002)
    assert root["seed"] == 202612099918 and root["goal"] == [-3.75, -3.25]
    grid = np.arange(19720, 7598, -1, dtype=float) / 10000
    starts, deltas, onset_steps = [], [], []
    with paired.bindings():
        torch, (actor, _) = replay.load_offline(auth, 14)
        replay.check_final_hold()
        for job, locks in zip(paired.jobs(), LOCKS, strict=True):
            index = job["source_index"]
            source, episode, trace = replay.source_archive(index)
            parent = paired.PARENT_RUN/job["id"]
            reference = pair.load_npz(parent/"commands.npz")
            good = pair.load_npz(parent/"physics.npz")
            bad = pair.load_npz(FAILED_RUN/job["id"]/"physics.npz")
            assert good["flags"][-1].tolist() == [0, 1, 0, 0]
            assert bad["flags"][-1].tolist() == [1, 0, 0, 1]
            assert not good["flags"][:FORK_STEP].any()
            assert core.same(good["poses"][:, :3600], bad["poses"][:, :3600])
            for field, end in (("packets", FORK+1), ("actions", FORK), ("digests", FORK)):
                assert core.same(trace[field][:end], reference[field][:end])
            assert trace["starts"][FORK] == FORK_STEP
            assert episode["native_counts"][:FORK].tolist() == [paired.HOLD] * FORK
            assert not episode["end_flags"][:FORK].any()
            assert core.same(trace["packets"][FORK], episode["next_states"][FORK-1])
            assert core.same(trace["packets"][FORK, 117:119], trace["actions"][FORK-1])
            first = pair.load_npz(source/"fork.npz")
            assert paired.native.archive_hold_digest(episode, 7, first["integration"]) == trace["digests"][7].tobytes().hex()
            hold_hash = trace["digests"][FORK-1].tobytes().hex()
            packet_hash = core.sha(trace["packets"][FORK].tobytes())
            assert (hold_hash, packet_hash) == locks
            command, hidden, location = replay.first_command(actor, torch, trace["packets"])
            assert core.same(command, location.clip(-1, 1).astype(np.float32))
            good_range, good_angle = goal_metrics(good["poses"].T[:8200], root["goal"])
            bad_range, bad_angle = goal_metrics(bad["poses"].T[:8200], root["goal"])
            steps, good_bearing = at_first_crossing(good_range, good_angle, grid)
            _, bad_bearing = at_first_crossing(bad_range, bad_angle, grid)
            deltas.append(bad_bearing - good_bearing)
            onset_steps.append(steps)
            starts.append(dict(source=index+1, policy=actor.phash(), frozen_command=command.tolist(),
                               fork_step=FORK_STEP, previous_hold_sha256=hold_hash, packet_sha256=packet_hash,
                               hidden_sha256=core.sha(hidden.tobytes()), distance_m=float(good_range[FORK_STEP-1])))
    common = (np.asarray(deltas) > 0).all(axis=0)
    assert common[-1]
    onset = np.flatnonzero(~common)[-1] + 1
    assert .8195 <= grid[onset] <= .8205
    assert all(FORK_STEP-paired.HOLD < s[onset] < FORK_STEP for s in onset_steps)
    assert paired.MAX_PHYSICS == 69394 and divmod(paired.CAP-FORK_STEP, paired.HOLD) == (268, 97)
    return dict(state="ZERO_PHYSICS_PREFLIGHT_PASS", starts=starts, arms=list(paired.jobs()),
                source_count=len(pins), zero_native_initializations=0, native_physics_steps=0, optimizer_updates=0,
                max_physics=paired.MAX_PHYSICS, tail_hold_steps=97,
                common_bearing_onset_m=float(grid[onset]),
                source_manifest_sha256=core.sha(json.dumps(pins, sort_keys=True).encode())), auth, pins


def findings(result, status):
    text = paired.findings(result, status)
    status["qualification_state"] = status["qualification_state"].replace("SOUTH_3600", "SOUTH_7800")
    return text.replace("3,600 步", "7,800 步")


def solve(auth, role):
    result = paired.solve(auth, role)
    result["state"] = "SOUTH_7800_TWO_ARM_AUDITED"
    return result


if __name__ == "__main__":
    mode, = sys.argv[1:]
    with bindings(), patch.object(cycle, "READBACK", pair.volume.ENTRY):
        if mode == "preflight":
            print(json.dumps(preflight()[0], indent=2, ensure_ascii=False))
        elif mode == "register":
            paired.register()
        elif mode == "launch":
            with paired.bindings():
                replay.check_registered()
            cycle.service.launch(UNIT, "14-15", 525, (ENTRY, "supervise"), DOC/"LAUNCH.json")
        elif mode == "close":
            cycle.close(DOC, RUN, ENTRY, findings)
        elif mode == "recover_backup":
            cycle.archive(DOC, RUN, ENTRY, recovery=True)
        else:
            cycle.run_worker(DOC, RUN, ENTRY, mode, solve)
