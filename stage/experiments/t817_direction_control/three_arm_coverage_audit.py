"""Compare three C checkpoints on one frozen successful development history."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

import supervise_model_validation as supervisor
from three_arm_driver import ENV, NIGHT, activity, call, closeout, git_publish, sync
from three_arm_overnight import DOC, PRIOR, ROOT, isolated, means, modules, paths, unchanged_parent


LABEL = "coverage-audit"
PEAK_LABEL = "peak-gate-isolation-recovery"
ENTRY = Path(__file__).resolve()
BLOCKS = ("s1-b1", "s1-b2", "s1-b3")
EPISODES = ("episode_06.npz", "episode_14.npz", "episode_14.npz")
TASK = "dev_task6_21"
PERSISTENCE = 3
CAP = 0.0002


def guard(stop):
    assert time.time() < stop
    try:
        isolated()
    except RuntimeError as exc:
        if str(exc) != "Other research line overlaps Stage physical cores":
            raise
        supervisor.wait_for_clear_cores(stop)
        isolated()


def solve():
    doc, _ = paths(LABEL)
    auth = sync.read(doc/"AUTHORIZATION.json")
    assert auth["max_native"] == auth["max_physics"] == auth["max_optimizer_steps"] == 0
    assert auth["persist_decisions"] == PERSISTENCE and auth["diagnostic_peak"] == CAP
    assert os.sched_getaffinity(0) == {14}
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    panel, logic, _, _ = modules()
    import outcome_margin as original

    p, learner = panel.P, logic.L
    torch = learner.torch

    def forbid(*_args, **_kwargs):
        raise RuntimeError("Coverage audit permits only saved-input policy inference")

    logic.Native.start = logic.Native.collect = torch.optim.Adam.step = forbid
    torch.autograd.grad = torch.Tensor.backward = forbid
    contract = p.read(DOC/"DRAFT_CONTRACT.json")
    actor, _, _, _ = unchanged_parent(learner, p, logic, original, contract)

    def commanded(locations):
        return locations.clip(-1, 1).astype(np.float32).astype(np.float64)

    traces, checkpoints = {}, {}
    for label, episode, safe in zip(BLOCKS, EPISODES, (True, False, True), strict=True):
        guard(auth["stop_epoch"])
        _, prior = paths(label)
        result = p.read(prior/"main_result.json")
        row = result["rows"][int(episode.removeprefix("episode_").removesuffix(".npz"))]
        assert row["task"] == TASK and row["arm"] == "C" and row["seed"] is None and row["safe"] == safe
        file = p.checked(dict(path=str(prior/episode), sha256=row["raw_sha256"]))
        traces[label] = panel.restore_record(logic, logic.load(file))
        checkpoint = result["checkpoints"]["C"]
        assert checkpoint["policy_sha256"] == row["policy_sha256"]
        checkpoints[label] = checkpoint
    reference = traces[BLOCKS[0]]
    failure = traces[BLOCKS[1]]
    for trace in traces.values():
        for field in ("initial_native_integration", "task_goal_xy", "scene_sha256", "step_cap"):
            assert np.array_equal(reference[field], trace[field]), field
    history = p.checked(dict(path=str(PRIOR/"episode_03.npz"), sha256=contract["inputs"]["anchor_record_sha256"]))
    anchor = panel.restore_record(logic, logic.load(history))
    ref_command = commanded(means(learner, actor, anchor["states"]))
    assert np.array_equal(ref_command, anchor["actions"])
    policies = {}
    for label in BLOCKS:
        guard(auth["stop_epoch"])
        _, prior = paths(label)
        expected = checkpoints[label]
        file = p.checked(dict(path=str(prior/"C.pt"), sha256=expected["file_sha256"]))
        saved = torch.load(file, map_location="cpu", weights_only=True)
        assert learner.M.digest(saved) == expected["state_sha256"]
        learner.set_adapters(actor, saved["adapters"])
        assert actor.phash() == expected["policy_sha256"]
        anchor_actions = commanded(means(learner, actor, anchor["states"]))
        assert float(np.abs(anchor_actions-ref_command).max()) <= CAP
        own = commanded(means(learner, actor, traces[label]["states"]))
        assert np.array_equal(own, traces[label]["actions"])
        policies[label] = (anchor_actions, commanded(means(learner, actor, reference["states"])))

    success_commands = reference["actions"].astype(np.float64)
    assert np.array_equal(policies[BLOCKS[0]][1], success_commands)
    starts = np.r_[0, np.cumsum(reference["native_counts"], dtype=np.int64)[:-1]]
    assert np.array_equal(reference["native_counts"][:len(failure["native_counts"])-1], failure["native_counts"][:-1])

    def first_state_difference(key):
        overlap = min(len(reference[key]), len(failure[key]))
        changed = np.flatnonzero((reference[key][:overlap] != failure[key][:overlap]).any(axis=1))
        if len(changed):
            row = int(changed[0])
            return dict(row=row, physics_step=int(starts[row]))
        return None

    def command_delta(label, array):
        delta = np.abs(array)
        roll = {}
        for i, coordinate in enumerate(("drive", "steer")):
            mask = delta[:,i] > CAP
            windows = np.flatnonzero(np.convolve(mask, np.ones(PERSISTENCE,dtype=int), mode="valid")==PERSISTENCE)
            row = int(delta[:,i].argmax())
            roll[coordinate] = dict(peak=float(delta[row,i]), peak_row=row, rows_over=int(mask.sum()),
                first_persistent_row=int(windows[0]) if len(windows) else None,
                first_persistent_physics=int(starts[windows[0]]) if len(windows) else None)
        return dict(label=label, commands_by_coordinate=roll, signed_deltas=array.tolist())

    report = []
    for label,(anchor_actions, commands) in policies.items():
        row = command_delta(label, commands-success_commands)
        row["protected_anchor_peak_to_fixed_reference"] = float(np.abs(anchor_actions-ref_command).max())
        row["protected_anchor_peak_to_successful_c"] = float(np.abs(anchor_actions-policies[BLOCKS[0]][0]).max())
        report.append(row)
    guard(auth["stop_epoch"])
    return dict(state="SAME_HISTORY_COVERAGE_AUDITED", rows=report,
                first_live_pose_difference=first_state_difference("poses"),
                first_live_observation_difference=first_state_difference("states"),
                common_saved_observations=len(reference["states"]), persist_decisions=PERSISTENCE,
                duration_contract=dict(native=0, physics=0, commands=0), native_physics_steps=0,
                optimizer_steps=0, elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolation)


def register_and_launch():
    doc, run = paths(LABEL)
    root = sync.read(NIGHT/"NIGHT_AUTHORIZATION.json")
    with (run.parent/"night_driver.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        peak_doc, peak_run = paths(PEAK_LABEL)
        assert sync.read(peak_doc/"EXECUTION.json")["audit_pass"]
        assert sync.read(peak_doc/"BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
        assert not sync.read(peak_run/"main_result.json")["either_changes_gate"]
        now = time.time()
        assert now+950 < root["science_stop"]
        own = 2*2**20
        used = int(call(["du","-sb",str(run.parent)],root["all_stop"]).split()[0])
        assert used+own <= root["max_reserved_bytes"]
        inputs = dict(root["fixed_inputs_sha256"])
        for path in (ENTRY, NIGHT/"COVERAGE_AUDIT_PROTOCOL.md", peak_doc/"BACKUP_READBACK_RECEIPT.json",
                     peak_run/"main_result.json"):
            inputs[str(path.relative_to(ROOT))] = sync.file_sha(path)
        for label,episode in zip(BLOCKS,EPISODES,strict=True):
            bdoc,brun = paths(label)
            assert sync.read(bdoc/"EXECUTION.json")["audit_pass"]
            assert sync.read(bdoc/"BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
            backups = {item["path"]:item["sha256"] for item in sync.read(bdoc/"RESTORE_INDEX.json")["members"]}
            for path in (brun/"C.pt", brun/episode, brun/"main_result.json"):
                rel = str(path.relative_to(ROOT))
                inputs[rel] = sync.file_sha(path)
                assert inputs[rel] == backups[rel]
        unit = f"stage-t817-three-arm-{LABEL}.service"
        auth = dict(state="REGISTERED_FROZEN_COVERAGE_AUDIT", unit=unit, preflight=False, seeds=[],
            persist_decisions=PERSISTENCE, diagnostic_peak=CAP, max_native=0, max_physics=0,
            max_commands=0, max_optimizer_steps=0, run_bytes_max=own, max_file_bytes=768*1024,
            main_limit_s=45, audit_limit_s=45, transport_limit_s=180,
            result_files=dict(main="main_result.json", audit="audit_result.json"), start_epoch=now,
            scout_wait_stop_epoch=now+480, stop_epoch=now+680, outer_stop=now+895, inputs_sha256=inputs)
        doc.mkdir(exist_ok=True)
        auth_file = doc/"AUTHORIZATION.json"
        if auth_file.exists():
            auth = sync.read(auth_file)
        else:
            with auth_file.open("x") as stream:
                json.dump(auth, stream, indent=2, allow_nan=False)
                stream.write("\n")
        intent = doc/"LAUNCH_INTENT.json"
        if not intent.exists() and not run.exists():
            git_publish([auth_file], "Lock the frozen old-development coverage comparison", auth["scout_wait_stop_epoch"])
            assert activity(unit, auth["outer_stop"])["MainPID"] == "0"
            remaining = int(auth["stop_epoch"]-time.time())
            assert remaining > 210
            with intent.open("x") as stream:
                json.dump(dict(unit=unit, epoch=time.time()), stream)
            call(["systemd-run", "--user", f"--unit={unit}", "-p", f"WorkingDirectory={ROOT}",
                  "-p", "MemoryMax=8G", "-p", "MemorySwapMax=0", "-p", "CPUQuota=100%",
                  "-p", "AllowedCPUs=14", "-p", "Nice=19", "-p", f"RuntimeMaxSec={remaining}",
                  "/usr/bin/env", *ENV, "taskset", "-c", "14", sys.executable, str(ENTRY), "--supervise"],
                 auth["outer_stop"], limit=15)
        assert closeout(LABEL, root, auth), "Coverage audit did not pass"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    doc, run = paths(LABEL)
    if args.launch:
        register_and_launch()
    elif args.supervise:
        auth = sync.read(doc/"AUTHORIZATION.json")
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = doc, run, ENTRY
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        result = solve()
        with (run/("audit_result.json" if args.audit else "main_result.json")).open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
