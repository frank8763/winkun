"""Qualify three achieved training goals by native first-hit playback."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import supervise_model_validation as supervisor
import t831_training_donor as donor
from three_arm_backup import RECEIPT_STATE, sync
from three_arm_kl_repair import guarded
from t829_training_coverage_resets import ADDED


ROOT = donor.ROOT
DOC = donor.DOC.with_name("t834_safe_prefix_qualification")
RUN = donor.RUN.with_name("t834_safe_prefix_qualification")
HORIZON = 150
CAP = 15_000
TRAINING = donor.RUN.with_name("t830_training_coverage_pair")
SOURCES = (
    (TRAINING / "episode_04.npz", TRAINING / "training_04.json"),
    (TRAINING / "episode_05.npz", TRAINING / "training_05.json"),
    (donor.RUN / "episode_00.npz", donor.RUN / "main_result.json"),
)


def build(panel, logic):
    verified = sync.read(donor.TRAINING)
    training = verified["tasks"][ADDED]["job"]
    inputs = {}
    originals = {}
    for i, (file, summary) in enumerate(SOURCES):
        result = sync.read(summary)
        row = result.get("row", result)
        assert row["task"] == ADDED and row["boundary"] and not row["safe"]
        stored = logic.load(panel.P.checked(dict(path=str(file), sha256=row["raw_sha256"])))
        a = panel.restore_record(logic, stored)
        assert int(a["native_counts"][:HORIZON].sum()) == CAP
        assert not a["end_flags"][:HORIZON].any() and a["max_abs_xy"][:HORIZON].max() <= 7
        assert not a["ownership"].any()
        target = a["next_poses"][HORIZON-1, :2].tolist()
        name = f"t834_training_prefix_{i + 1}"
        job = {key: value for key, value in training.items() if key != "initial_contract"}
        job.update(id=name, source_reset_id=name, fullfield_goal_xy=target,
                   case=dict(training["case"], step_cap=CAP))
        inputs[name] = dict(job=job, source_sha256=row["raw_sha256"])
        originals[name] = a
    assert len({tuple(item["job"]["fullfield_goal_xy"]) for item in inputs.values()}) == len(inputs)
    return dict(tasks=inputs), originals


def replay(logic, name, job, original, output, deadline):
    w = logic.Native.worker
    w["module"].ACTIVE = dict(w["original"], circle_shift_x_m=job["circle_shift_x_m"])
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

    def persist(path, terminal):
        arrays = session.arrays(actor_fields=False)
        arrays.update(max_abs_xy=np.asarray(peaks), task_goal_xy=session.goal, scene=np.array(session.scene),
                      terminal_summary=np.frombuffer(json.dumps(terminal, allow_nan=False).encode(), dtype=np.uint8))
        logic.recording.persist(path, arrays, donor.study.SLOT)

    try:
        session = w["owner"].Session(job, w["native"], w["create"], w["wrapper"], guard, charge)
        assert np.array_equal(session.initial, original["initial"])
        assert session.scene == original["scene"].item()
        while not session.done():
            i = len(session.rows)
            assert i < HORIZON
            maximum = float(np.abs(session.env.data.qpos[:2]).max())
            row, _ = session.step(forced=original["actions"][i], owner=1, actor_active=False)
            peaks.append(maximum)
            assert np.array_equal(row[4], original["poses"][i])
            if row[2] == 100:
                assert np.array_equal(row[5], original["next_poses"][i])
        persist(output, dict(task=name, physics=session.steps, complete=True))
    except BaseException:
        if session is not None and session.rows and not output.exists():
            persist(output.with_name("partial_" + output.name),
                    dict(task=name, physics=session.steps, complete=False))
        raise
    finally:
        if session is not None:
            session.close()


def verify(logic, path, name, job, original):
    a = logic.load(path)
    summary = json.loads(a["terminal_summary"].tobytes())
    assert summary["task"] == name and summary["complete"]
    n = len(a["actions"])
    counts = a["native_counts"]
    physics = int(counts.sum())
    assert physics == summary["physics"] and 0 < physics <= CAP
    assert np.all(counts[:-1] == 100) and 0 < int(counts[-1]) <= 100
    assert np.array_equal(a["initial_native_integration"], original["initial"])
    assert a["scene"].item() == original["scene"].item()
    assert np.array_equal(a["actions"], original["actions"][:n])
    assert np.array_equal(a["poses"], original["poses"][:n])
    complete = counts == 100
    assert np.array_equal(a["next_poses"][complete], original["next_poses"][:n][complete])
    assert np.array_equal(a["states"][1:], a["next_states"][:-1])
    assert np.array_equal(a["states"][1:, 117:119], a["actions"][:-1])
    assert np.array_equal(a["task_goal_xy"], job["fullfield_goal_xy"])
    assert np.all(a["history_goals"] == a["task_goal_xy"])
    assert abs(a["final_native_integration"][0] - a["initial_native_integration"][0] - physics*.002) < 1e-9
    assert not a["end_flags"][:-1].any() and a["end_flags"][-1].sum() == 1
    collision, goal, timeout = map(bool, a["end_flags"][-1])
    assert not timeout or physics == CAP
    boundary = bool(a["max_abs_xy"].max() > 7)
    remaining = float(np.linalg.norm(a["next_poses"][-1, :2] - a["task_goal_xy"]))
    assert not goal or remaining <= .2 + 1e-12
    return dict(task=name, physics=physics, goal=goal, collision=collision, timeout=timeout, boundary=boundary,
                safe=goal and not (collision or timeout or boundary), remaining_m=remaining,
                cached_endpoint_step=CAP, first_hit_inside_hold=goal and int(counts[-1]) < 100)


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time() + auth["audit_limit_s" if audit else "main_limit_s"])
    panel, logic, _, factory = donor.study.modules()
    torch = logic.L.torch

    def forbid(*_args, **_kwargs):
        raise RuntimeError("T834 permits archived command playback only")

    torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = forbid
    contract, originals = build(panel, logic)
    panel.OUT = logic.C.OUT = logic.C.DOC = RUN
    runtime = factory.install(logic)
    if audit:
        assert sync.read(RUN / "INPUT_CONTRACT.json") == contract
        assert sync.read(RUN / "RUNTIME_CONTRACT.json") == runtime
        logic.Native.start = logic.Native.collect = forbid
    else:
        panel.P.save(RUN / "INPUT_CONTRACT.json", contract)
        panel.P.save(RUN / "RUNTIME_CONTRACT.json", runtime)
        logic.Native.start(donor.study.CPU - 8, deadline)
    rows = []
    try:
        for name, spec in contract["tasks"].items():
            guarded(deadline)
            path = RUN / f"prefix_{len(rows):02d}.npz"
            if not audit:
                replay(logic, name, spec["job"], originals[name], path, deadline)
            rows.append(verify(logic, path, name, spec["job"], originals[name]))
            if not audit:
                panel.P.save(RUN / f"completed_{len(rows)-1:02d}.json", rows[-1])
    finally:
        if not audit:
            assert logic.Native.close() == os.getpid()
    physics = sum(row["physics"] for row in rows)
    assert len(rows) == auth["max_native"] and physics <= auth["max_physics"]
    return dict(state="TRAINING_PREFIX_QUALIFICATION_COMPLETE", rows=rows,
                qualified=[row["task"] for row in rows if row["safe"]],
                native_physics_steps=physics, optimizer_steps=0,
                duration_contract=dict(native=len(rows), physics=physics, commands=len(rows)+2),
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--supervise", action="store_true")
    group.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = sync.read(DOC / "AUTHORIZATION.json")
    if args.supervise:
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = DOC, RUN, Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        result = solve(auth, args.audit)
        role = "audit" if args.audit else "main"
        with (RUN / f"{role}_result.json").open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
