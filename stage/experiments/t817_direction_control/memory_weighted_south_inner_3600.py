"""Two registered continuations with the audited South Inner replay implementation."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_south_inner_8200 as replay


cycle, native, pair, core = replay.cycle, replay.native, replay.pair, replay.core
PARENT_DOC, PARENT_RUN = replay.DOC, replay.RUN
DOC = cycle.DOC / "south_inner_3600_two_arm"
RUN = cycle.RUN / DOC.name
ENTRY = Path(__file__).resolve()
UNIT = "stage-south-inner-3600-two-arm"
FORK, HOLD, CAP = 36, replay.HOLD, replay.CAP
FORK_STEP = FORK * HOLD
MAX_PHYSICS = 2 * CAP
PARENT_ENTRY = Path(replay.__file__).resolve()


def jobs():
    for i in range(2):
        yield dict(id=f"source_{i+1}_frozen", key="south", seed=None, prefix=FORK,
                   source_index=i, continuation="frozen")


def frozen_models(logic, auth):
    _, frozen, _ = core.load_models(logic, auth)
    logic.L.torch.optim.Optimizer.__init__ = core.forbid
    return frozen, ()


@contextmanager
def bindings():
    with patch.multiple(replay, DOC=DOC, RUN=RUN, ENTRY=ENTRY, UNIT=UNIT,
                        FORK=FORK, FORK_STEP=FORK_STEP, jobs=jobs, models=frozen_models):
        yield


def input_contract():
    assert cycle.verified_close(PARENT_DOC)["qualification_state"] == "SOUTH_8200_DIAGNOSTIC_COMPLETE"
    cycle.verified_close(native.END_DOC)
    old = cycle.read(PARENT_DOC / "AUTHORIZATION.json")
    pins = dict(old["inputs_sha256"])
    for name, digest in pins.items():
        assert not any(word in name for word in cycle.FORBIDDEN), name
        assert cycle.file_sha(cycle.ROOT / name) == digest, name
    parent_paths = [PARENT_ENTRY, PARENT_DOC/"EXECUTION.json", PARENT_RUN/"main_result.json"]
    for job in jobs():
        folder = PARENT_RUN/job["id"]
        parent_paths.extend(folder/name for name in ("commands.npz", "physics.npz", "episode.npz"))
    original = native.END_RUN/"audit"
    baseline_paths = [original/name for name in ("commands.npz", "physics.f64", "FORK_STATE.npz", "complete_episode.npz")]
    selected = [ENTRY, DOC/"PROTOCOL.md", DOC/"LITERATURE.md",
                *parent_paths, *cycle.verified_index(PARENT_DOC, parent_paths),
                *baseline_paths, *cycle.verified_index(native.END_DOC, baseline_paths)]
    for path in selected:
        name = str(path.relative_to(cycle.ROOT))
        assert not any(word in name for word in cycle.FORBIDDEN), name
        pins[name] = cycle.file_sha(path)
    auth = {key: old[key] for key in ("policies", "sources", "height_domain")}
    return auth, dict(sorted(pins.items())), original


def preflight():
    assert os.sched_getaffinity(0) == {14}
    cycle.quiet()
    assert not RUN.exists() and not (DOC/"AUTHORIZATION.json").exists()
    auth, pins, original = input_contract()
    source = pair.load_npz(original/"commands.npz")
    base = np.fromfile(original/"physics.f64", dtype="<f8").reshape(-1, 20)
    assert len(base) == 21087 and base[-1, 16:].tolist() == [1, 0, 0, 1]
    assert len(source["packets"]) > FORK
    with bindings():
        torch, (actor, _) = replay.load_offline(auth, 14)
        replay.check_final_hold()
        starts, gaps = [], []
        for job in jobs():
            index = job["source_index"]
            origin, episode, trace = replay.source_archive(index)
            parent = PARENT_RUN/job["id"]
            longer = pair.load_npz(parent/"commands.npz")
            physics = pair.load_npz(parent/"physics.npz")
            pose = physics["poses"].T
            assert trace["starts"][FORK] == FORK_STEP
            assert episode["native_counts"][:FORK].tolist() == [HOLD] * FORK
            assert not episode["end_flags"][:FORK].any() and episode["end_flags"][-1].tolist() == [0, 1, 0]
            for key, size in (("packets", FORK+1), ("actions", FORK), ("digests", FORK)):
                assert core.same(longer[key][:size], trace[key][:size])
            assert core.same(trace["packets"][:9], source["packets"][:9])
            assert core.same(trace["actions"][:8], source["commands"][:8])
            assert core.same(trace["digests"][:8], source["completed_hold_hashes"][:8])
            assert core.same(pose[:800], base[:800, 2:16])
            assert physics["flags"][-1].tolist() == [0, 1, 0, 0]
            first_fork = pair.load_npz(origin/"fork.npz")
            assert native.archive_hold_digest(episode, 7, first_fork["integration"]) == trace["digests"][7].tobytes().hex()
            action, hidden, location = replay.first_command(actor, torch, trace["packets"])
            assert core.same(action, location.clip(-1, 1).astype(np.float32))
            gaps.append(np.linalg.norm(pose[:3700, :2] - base[:3700, 2:4], axis=1))
            starts.append(dict(source=index+1, policy=actor.phash(), frozen_command=action.tolist(),
                               fork_step=FORK_STEP, previous_hold_sha256=trace["digests"][FORK-1].tobytes().hex(),
                               packet_sha256=core.sha(trace["packets"][FORK].tobytes()),
                               hidden_sha256=core.sha(hidden.tobytes()),
                               xy_gap_m=float(gaps[-1][FORK_STEP-1])))
    sustained = np.convolve((np.asarray(gaps) >= .01).all(axis=0).astype(int), np.ones(100, dtype=int), "valid")
    assert np.flatnonzero(sustained == 100)[0] + 1 == FORK_STEP
    assert MAX_PHYSICS == 69394 and divmod(CAP-FORK_STEP, HOLD) == (310, 97)
    summary = dict(state="ZERO_PHYSICS_PREFLIGHT_PASS", starts=starts, arms=list(jobs()),
                   native_initializations=0, native_physics_steps=0, optimizer_updates=0,
                   max_native_physics_steps=MAX_PHYSICS, tail_hold_steps=97, source_count=len(pins),
                   source_manifest_sha256=core.sha(json.dumps(pins, sort_keys=True).encode()))
    return summary, auth, pins


def register():
    notes, auth, pins = preflight()
    receipt = DOC/"PREFLIGHT.json"
    cycle.write(receipt, notes)
    pins[str(receipt.relative_to(cycle.ROOT))] = cycle.file_sha(receipt)
    now = time.time()
    auth.update(state="REGISTERED", unit=UNIT+".service", inputs_sha256=pins, preflight_starts=notes["starts"],
                role_cpus={"main": 14, "audit": 15}, role_limit_s=370, scout_wait_stop_epoch=now+120,
                start_epoch=now, stop_epoch=now+520, run_bytes_max=18*2**20, max_file_bytes=8*2**20,
                max_native=2, max_physics=MAX_PHYSICS, max_optimizer_steps=0, transport_admission_limit_s=40,
                transport_limit_s=150)
    cycle.write(DOC/"AUTHORIZATION.json", auth)


def solve(auth, role):
    progress = cycle.read(RUN/"PROGRESS.json")
    cpu = auth["role_cpus"][role]
    guard_offline = cycle.worker_guard(RUN, auth, role)
    root = cycle.read(cycle.ROOT/auth["sources"]["south"]["root_file"])
    ready = RUN/"NATIVE_DONE.json"
    with bindings():
        if role == "main":
            work = RUN/"native"
            work.mkdir()
            deadline = progress["roles_deadline_epoch"] - 184
            guard = cycle.runner.front.make_guard(deadline)
            logic, _, session_type, worker = native.setup(work, deadline)
            os.sched_setaffinity(0, {cpu})
            torch = logic.L.torch
            try:
                policies = frozen_models(logic, auth)
                replay.execute(auth, guard, deadline, logic, (session_type, worker), policies, root)
            finally:
                assert logic.Native.close() == os.getpid()
            pending = RUN/"NATIVE_DONE.pending.json"
            cycle.write(pending, dict(epoch=time.time()))
            pending.rename(ready)
        else:
            torch, policies = replay.load_offline(auth, cpu)
            while not ready.exists():
                guard_offline()
                time.sleep(.2)
        audit_deadline = min(progress["roles_deadline_epoch"]-4, cycle.read(ready)["epoch"]+180)
        guard = cycle.runner.front.make_guard(audit_deadline, audit=True)
        actor, _ = policies
        rows = []
        for job in jobs():
            guard()
            folder = RUN/job["id"]
            attempted = (folder/"ATTEMPT.json").exists()
            open_failure = folder/"OPEN_FAILURE.json"
            if not attempted or open_failure.exists():
                row = dict(job, outcome="missing", physics=0)
                if attempted:
                    row["failure"] = cycle.read(open_failure)
            else:
                with patch.object(replay.prior.extended, "check_row", replay.replication.repair.adapted_row):
                    row = replay.audit_arm(auth, role, job, torch, actor, root, folder, guard)
                if not row.get("failure"):
                    snapshot = pair.load_npz(folder/"fork.npz")
                    expect = auth["preflight_starts"][job["source_index"]]
                    assert core.sha(snapshot["packet"].tobytes()) == expect["packet_sha256"]
                    assert core.sha(snapshot["hidden"].tobytes()) == expect["hidden_sha256"]
            rows.append(dict(row, attempted=attempted))
    physics = sum(row["physics"] for row in rows)
    assert physics <= auth["max_physics"] and sum(row["attempted"] for row in rows) <= auth["max_native"]
    return dict(state="SOUTH_3600_TWO_ARM_AUDITED", arms=rows, native_physics_steps=physics,
                optimizer_steps=0, complete=all(row["outcome"] != "missing" for row in rows))


def findings(result, status):
    title = "# 南内带 3,600 步冻结 T786 双臂续行\n\n"
    accounted = sum(path.stat().st_size for path in RUN.glob("source_*/PHYSICS_COUNT.u8"))
    status["native_physics_steps"] = status["recorded_physics_steps"] = accounted
    status["native_initializations"] = sum(1 for _ in RUN.glob("source_*/ATTEMPT.json"))
    if result is None:
        status["qualification_state"] = "SOUTH_3600_INCOMPLETE"
        return title + f"主算或独审未完成。保留缺测与逐步账本记录的 {accounted:,} 步。\n"
    assert accounted == result["native_physics_steps"]
    arrivals = sum(a["outcome"] == "arrival" for a in result["arms"])
    status["qualification_state"] = ("SOUTH_3600_INCOMPLETE" if not result["complete"] else
                                     f"SOUTH_3600_{arrivals}_OF_2_ARRIVALS")
    lines = [title.rstrip(), "", "| 起态 | 终局 | 物理步 | 最近目标距离（米） | 首次 90° 的步数和距离 |",
             "|---|---|---:|---:|---|"]
    names = {i: name for i, (_, _, name, _) in enumerate(replay.SOURCES)}
    for arm in result["arms"]:
        hit = arm.get("first_abeam")
        crossing = f"{hit['step']:,}／{hit['distance_m']:.8f}" if hit else "未出现"
        closest = f"{arm['closest_m']:.8f}" if "closest_m" in arm else "缺测"
        if "first_abeam" not in arm:
            crossing = "缺测"
        lines.append(f"| {names[arm['source_index']]} | {arm['outcome']} | {arm['physics']:,} | {closest} | {crossing} |")
    lines.extend(("", f"安全到达 {arrivals}/2，合计 {accounted:,} 步，零优化器更新。"))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    mode, = sys.argv[1:]
    with patch.object(cycle, "READBACK", pair.volume.ENTRY):
        if mode == "preflight":
            print(json.dumps(preflight()[0], indent=2, ensure_ascii=False))
        elif mode == "register":
            register()
        elif mode == "launch":
            with bindings():
                replay.check_registered()
            cycle.service.launch(UNIT, "14-15", 525, (ENTRY, "supervise"), DOC/"LAUNCH.json")
        elif mode == "close":
            cycle.close(DOC, RUN, ENTRY, findings)
        elif mode == "recover_backup":
            cycle.archive(DOC, RUN, ENTRY, recovery=True)
        else:
            cycle.run_worker(DOC, RUN, ENTRY, mode, solve)
