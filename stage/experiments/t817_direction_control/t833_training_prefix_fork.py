"""Compare the two fixed steering changes on the archived T831 prefix."""

import argparse
import json
import os
from pathlib import Path
import time

import supervise_model_validation as supervisor
import t831_training_donor as donor
from three_arm_backup import RECEIPT_STATE, sync
from three_arm_kl_repair import guarded
from t829_training_coverage_resets import ADDED


ROOT = donor.ROOT
DOC = donor.DOC.with_name("t833_training_prefix_fork")
RUN = donor.RUN.with_name("t833_training_prefix_fork")
CUT = 140
DELTA = .05


def collect(logic, panel, actor, job, original, command, target, deadline):
    import numpy as np

    w = logic.Native.worker
    w["module"].ACTIVE = dict(w["original"], circle_shift_x_m=job["circle_shift_x_m"])
    actor.reset_noise()
    actor.sample, actor.rng = False, None
    session = None
    maximum = 0.
    peaks = []
    next_probe = 0.

    def guard(physical=False):
        nonlocal next_probe
        assert time.time() < deadline
        now = time.monotonic()
        if now >= next_probe:
            guarded(deadline)
            next_probe = now + .5

    def charge():
        nonlocal maximum
        maximum = max(maximum, float(np.abs(session.env.data.qpos[:2]).max()))

    def save(path, error=None):
        record = logic.recording.capture(session, task=ADDED, seed=[-1, -1], policy=actor.phash(),
                                         max_abs_xy=peaks, error=error)
        record.update(candidate_command=original["actions"][CUT], reference_command=command)
        logic.recording.persist(path, panel.store_record(logic, record), limit=donor.study.SLOT)

    try:
        session = w["owner"].Session(job, w["native"], w["create"], w["wrapper"], guard, charge, actor)
        while not session.done():
            i = len(session.rows)
            maximum = float(np.abs(session.env.data.qpos[:2]).max())
            if i <= CUT:
                assert session.steps == i * 100
                assert np.array_equal(session.packet(), original["states"][i])
            if i == CUT:
                assert np.array_equal(session.hidden[0, 0].numpy(), original["hidden_before"][i])
                session.step(forced=command, owner=1)
            else:
                row, digest = session.step()
                if i < CUT:
                    assert np.array_equal(row[1], original["actions"][i])
                    assert np.array_equal(digest, original["hold_sha256"][i])
            peaks.append(maximum)
        save(target)
    except BaseException as error:
        if session is not None and not target.exists():
            save(target.with_name("partial_" + target.name), error)
        raise
    finally:
        if session is not None:
            session.close()


def verify(logic, panel, actor, job, original, command, path):
    np = logic.np
    a = panel.restore_record(logic, logic.load(path))
    terminal = logic.record_audit.read_json(a["terminal_json"])
    assert terminal["complete"] and not terminal["administrative_censor"]
    assert a["record_origin"].item() == "LIVE_NATIVE" and a["task"].item() == ADDED
    assert not a["stochastic"].any() and a["seed"].tolist() == [-1, -1]
    assert list(np.flatnonzero(a["ownership"])) == [CUT]
    assert np.array_equal(a["states"][:CUT+1], original["states"][:CUT+1])
    for key in ("initial", "goal"):
        assert np.array_equal(a[key], original[key])
    assert a["scene"].item() == job["initial_contract"]["scene_sha256"]
    for key in ("actions", "hold_sha256", "poses"):
        assert np.array_equal(a[key][:CUT], original[key][:CUT])
    assert np.array_equal(a["states"][1:], a["next_states"][:-1])
    assert np.array_equal(a["states"][1:, 117:119], a["actions"][:-1])
    assert np.array_equal(a["actions"][CUT], command)
    assert np.array_equal(a["reference_command"], command)
    assert np.array_equal(a["candidate_command"], original["actions"][CUT])
    assert not a["end_flags"][:-1].any() and a["end_flags"][-1].sum() == 1
    collision, goal, timeout = map(bool, a["end_flags"][-1])
    assert [collision, goal, timeout] == [terminal["collision"], terminal["success"], terminal["timeout"]]
    assert np.all(a["native_counts"][:-1] == 100)
    physics = int(a["native_counts"].sum())
    assert physics == int(a["steps_charged"]) == int(terminal["physics_steps"])
    assert 0 < int(a["native_counts"][-1]) <= 100
    assert physics <= job["case"]["step_cap"] and (not timeout or physics == job["case"]["step_cap"])
    endpoints = np.maximum(np.abs(a["poses"][:, :2]).max(1), np.abs(a["next_poses"][:, :2]).max(1))
    assert np.all(a["max_abs_xy"] >= endpoints)
    boundary = bool(a["max_abs_xy"].max() > 7)
    logic.record_audit.causal(a, actor, logic.L.torch, intervention=CUT, autonomous=True)
    return dict(physics=physics, collision=collision, goal=goal, timeout=timeout, boundary=boundary,
                safe=goal and not (collision or timeout or boundary), remaining_m=terminal["remaining_m"],
                raw_sha256=panel.P.sha(path.read_bytes()))


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time() + auth["audit_limit_s" if audit else "main_limit_s"])
    assert sync.read(donor.DOC / "EXECUTION.json")["audit_pass"]
    assert sync.read(donor.DOC / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    panel, logic, _, factory = donor.study.modules()
    p, learner, torch = panel.P, logic.L, logic.L.torch
    contract = sync.read(donor.RUN / "INPUT_CONTRACT.json")
    job = contract["tasks"][ADDED]["job"]
    saved = torch.load(p.checked(dict(path=str(donor.DONOR), sha256=auth["donor_checkpoint_sha256"])),
                       map_location="cpu", weights_only=True)
    assert learner.M.digest(saved) == auth["donor_full_state_sha256"]
    actor = donor.study.clone_state(learner, saved)[0].requires_grad_(False)
    ref = sync.read(donor.RUN / "main_result.json")
    path = p.checked(dict(path=str(donor.RUN / "episode_00.npz"), sha256=ref["row"]["raw_sha256"]))
    original = panel.restore_record(logic, logic.load(path))
    assert ref["policy_sha256"] == actor.phash()
    assert int(original["native_counts"][:CUT].sum()) == 14_000
    old = original["actions"][CUT]
    commands = {name: (old.astype("f8") + [0., sign * DELTA]).clip(-1, 1).astype("f4")
                for name, sign in (("negative", -1.), ("positive", 1.))}
    qualifies = all(abs(abs(float(cmd[1]) - float(old[1])) - DELTA) < 1e-6 and cmd[0] == old[0]
                    for cmd in commands.values())
    rows = {}
    if qualifies:
        panel.OUT = logic.C.OUT = logic.C.DOC = RUN
        runtime = factory.install(logic)
        if audit:
            assert sync.read(RUN / "INPUT_CONTRACT.json") == contract
            assert sync.read(RUN / "RUNTIME_CONTRACT.json") == runtime
        else:
            p.save(RUN / "INPUT_CONTRACT.json", contract)
            p.save(RUN / "RUNTIME_CONTRACT.json", runtime)
            logic.Native.start(donor.study.CPU-8, deadline)
        try:
            if not audit:
                assert panel.collect(logic, actor, ADDED, job, 0, deadline, cancel=True,
                                     record_slot=donor.study.SLOT) == "ZERO_STEP_PASS"
            for name, command in commands.items():
                guarded(deadline)
                out = RUN / f"{name}.npz"
                if not audit:
                    collect(logic, panel, actor, job, original, command, out, deadline)
                rows[name] = verify(logic, panel, actor, job, original, command, out)
                if not audit:
                    p.save(RUN / f"completed_{name}.json", rows[name])
        finally:
            if not audit:
                assert logic.Native.close() == os.getpid()
    physics = sum(row["physics"] for row in rows.values())
    return dict(state="FIXED_BRANCH_PAIR_COMPLETE" if qualifies else "COMMANDS_NOT_MATCHED",
                original_command=old.tolist(), commands={name: command.tolist() for name, command in commands.items()},
                rows=rows, native_physics_steps=physics, optimizer_steps=0,
                duration_contract=dict(native=len(rows), physics=physics, commands=len(rows)+3 if qualifies else 0),
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repair-entry", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.repair_entry:
        DOC = DOC / "guard_entry_recovery"
        RUN = RUN.with_name("t833_training_prefix_guard_entry_recovery")
    auth = sync.read(DOC / "AUTHORIZATION.json")
    if args.supervise:
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = DOC, RUN, Path(__file__).resolve()
        supervisor.ENTRY_ARGS = ("--repair-entry",) if args.repair_entry else ()
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        result = solve(auth, args.audit)
        role = "audit" if args.audit else "main"
        with (RUN / f"{role}_result.json").open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
