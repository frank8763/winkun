"""Bounded online PPO comparison of two fixed South Inner training start conditions."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_south_inner_3600 as diagnostic
import memory_weighted_south_inner_7800 as late_diagnostic
from memory_weighted_early_handoff_020 import describe


replay = diagnostic.replay
replication = replay.replication
prior, cycle, pair, core, native = replay.prior, replay.cycle, replay.pair, replay.core, replay.native
DOC = cycle.DOC / "south_inner_3600_curriculum_ppo"
RUN = cycle.RUN / DOC.name
ENTRY = Path(__file__).resolve()
UNIT = "stage-south-inner-3600-curriculum-ppo"
SEED = 2026121160
MAX_NATIVE = 28
MAX_PHYSICS = MAX_NATIVE * prior.CAP
OUTCOMES = {"arrival", "collision", "timeout"}
ROLES = {"main": "south_3600", "audit": "south_800"}
ENGINE = native.south.endpoints.pair
original_schedule = prior.schedule


def schedule():
    train, evaluation = original_schedule()
    train = [[dict(job, seed=SEED + i*4+j+1) for j, job in enumerate(batch)]
             for i, batch in enumerate(train)]
    return train, [job for job in evaluation if "_noise_" not in job["id"]]


def arm_jobs(auth, owner):
    batches = []
    for batch in auth["train"]:
        jobs = []
        for job in batch:
            entry = dict(job, prefix=prior.FORK)
            if owner == "main" and job["key"] == "south":
                entry.update(prefix=diagnostic.FORK, source_index=int(job["id"].rsplit("_", 1)[1])-1)
            jobs.append(entry)
        batches.append(jobs)
    return batches


def records(auth, role):
    roots = {key: prior.source(auth, key, role=="audit") for key in (*prior.SLOTS, *prior.HELD)}
    south = []
    for i in range(2):
        folder, original, trace = replay.source_archive(i)
        proof = pair.load_npz(diagnostic.RUN/f"source_{i+1}_frozen"/"fork.npz")
        root, reset, _, _, _ = roots["south"]
        assert cycle.read(folder/"ATTEMPT.json")["reset"] == reset
        assert trace["starts"][diagnostic.FORK] == diagnostic.FORK_STEP
        assert core.same(proof["packet"], trace["packets"][diagnostic.FORK])
        assert native.archive_hold_digest(original, diagnostic.FORK-1, proof["integration"]) == trace["digests"][diagnostic.FORK-1].tobytes().hex()
        south.append((root, reset, original, proof, None))
    return roots, south


def process_arm(auth, role, owner, logic, obj, fixed, guard, runtime=None):
    learner = logic.L
    torch = learner.torch
    actor = obj[0]
    base = RUN/owner
    roots, south = records(auth, role)

    def episode(job):
        guard()
        key = job["key"]
        record = south[job["source_index"]] if "source_index" in job else roots[key]
        root, reset = record[:2]
        folder = base/job["id"]
        if runtime is not None:
            session_type, worker = runtime
            folder.mkdir()
            cycle.write(folder/"ATTEMPT.json", dict(job, policy=actor.phash(), reset=reset))
            session = prior.open_session(key, root, session_type, worker, guard, role=="audit", folder)
            try:
                assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
                assert session.cap == session.env.max_steps == prior.CAP and session.env.success_radius == .2
                with (folder/"PHYSICS_COUNT.u8").open("xb", buffering=0) as ledger:
                    session.physics = lambda: ledger.write(b"\x01")
                    prior.collect(auth, role, job, actor, torch, session, worker, folder, record, guard)
            finally:
                session.close()
        row, group = prior.verify(auth, role, job, actor, torch, folder, guard, record)
        assert (folder/"PHYSICS_COUNT.u8").stat().st_size == row["physics"]
        row["prefix_steps"] = job["prefix"] * prior.HOLD
        row["autonomous_steps"] = row["physics"] - row["prefix_steps"]
        if key == "south" and job["seed"] is None:
            pose = pair.load_npz(folder/"physics.npz")["poses"].T
            steps = np.arange(1, len(pose)+1)
            row["terminal_progress"] = describe(np.column_stack((steps, .002*steps, pose)), root["goal"], "south")
        return row, group

    telemetry, batches = [], []
    for index, jobs in enumerate(arm_jobs(auth, owner), 1):
        results, groups = map(list, zip(*(episode(job) for job in jobs), strict=True))
        telemetry.extend(results)
        outcomes = [row["outcome"] for row in results]
        if set(outcomes) - OUTCOMES:
            batches.append(dict(state="ADMINISTRATIVE_BATCH_STOP", outcomes=outcomes))
            break
        target = base/f"batch_{index}.pt"
        update_log = base/f"batch_{index}_updates.log" if runtime is not None else None
        meta = prior.update(obj, learner, groups, outcomes, fixed, guard, update_log)
        if runtime is not None:
            with target.open("xb") as stream:
                torch.save(prior.snapshot(obj), stream)
        else:
            saved = torch.load(target, map_location="cpu", weights_only=True)
            assert learner.M.digest(saved) == meta["state_sha256"]
        meta["model_file_sha256"] = cycle.file_sha(target)
        if runtime is not None:
            cycle.write(target.with_suffix(".json"), meta)
        else:
            assert meta == cycle.read(target.with_suffix(".json"))
        batches.append(meta)
    evaluation = [episode(job)[0] for job in auth["evaluate"]] if len(batches)==2 and all(
        "actor_updates" in batch for batch in batches) else []
    return dict(arm=ROLES[owner], train=telemetry, batches=batches, evaluation=evaluation, final_policy=actor.phash())


def run_arm(auth, role, logic, worker, session_type, obj, fixed, guard):
    return process_arm(auth, role, role, logic, obj, fixed, guard, (session_type, worker))


def audit_arm(auth, role, owner, logic, guard):
    obj, fixed = prior.make(logic.L, logic, auth)
    return process_arm(auth, role, owner, logic, obj, fixed, guard)


def judgment(arms):
    treatment, control = ({row["id"]: row["outcome"] for row in arm["evaluation"]} for arm in arms)
    complete = all(len(arm["train"])==8 and len(arm["evaluation"])==6 and len(arm["batches"])==2
                   and all("actor_updates" in batch for batch in arm["batches"]) for arm in arms)
    complete = complete and all(outcome in OUTCOMES for table in (treatment, control) for outcome in table.values())
    main = "eval_south_prefix"
    protected = set(treatment) | set(control)
    protected.discard(main)
    losses = sorted(key for key in protected if control.get(key)=="arrival" and treatment.get(key)!="arrival")
    new_collisions = sorted(key for key in protected if treatment.get(key)=="collision" and control.get(key)!="collision")
    retained = all(treatment.get(f"eval_{key}_held")=="arrival" for key in prior.HELD)
    gain = complete and treatment[main]=="arrival" and control[main]!="arrival"
    return dict(full_panel=complete, unique_south_prefix_gain=gain, retention_pass=retained,
                protected_arrival_losses=losses, protected_new_collisions=new_collisions,
                pilot_pass=gain and retained and not losses and not new_collisions)


@contextmanager
def bindings():
    with patch.multiple(prior, DOC=DOC, RUN=RUN, ENTRY=ENTRY, UNIT=UNIT, SEED=SEED,
                        schedule=schedule, run_arm=run_arm, audit_arm=audit_arm, judgment=judgment,
                        open_session=replication.repair.open_session), \
         patch.object(prior.extended, "check_row", replication.repair.adapted_row), \
         patch.object(cycle, "READBACK", pair.volume.ENTRY), \
         patch.multiple(ENGINE, DOC=DOC, RUN=RUN):
        yield


def source_contract():
    old = cycle.read(replication.DOC/"AUTHORIZATION.json")
    pins = dict(old["inputs_sha256"])
    for name, digest in pins.items():
        assert not any(word in name for word in cycle.FORBIDDEN), name
        assert cycle.file_sha(cycle.ROOT/name) == digest, name
    paths = [ENTRY, DOC/"PROTOCOL.md", DOC/"LITERATURE.md", DOC/"PREFLIGHT_NOTE.md", Path(diagnostic.__file__).resolve(),
             Path(replay.__file__).resolve()]
    assert cycle.verified_close(replication.DOC)["qualification_state"] == "REPLICATION_GATE_NOT_MET"
    for block, mark in ((diagnostic, "SOUTH_3600_0_OF_2_ARRIVALS"),
                        (late_diagnostic, "SOUTH_7800_2_OF_2_ARRIVALS")):
        assert cycle.verified_close(block.DOC)["qualification_state"] == mark
        members = [block.DOC/"EXECUTION.json", block.RUN/"main_result.json"]
        if block is diagnostic:
            members.extend(block.RUN/f"source_{i+1}_frozen"/"fork.npz" for i in range(2))
        paths.extend((*members, *cycle.verified_index(block.DOC, members)))
    for doc, base, name, _ in replay.SOURCES:
        selected = [base/name/member for member in ("ATTEMPT.json", "commands.npz", "episode.npz")]
        paths.extend((*selected, *cycle.verified_index(doc, selected)))
    for path in paths:
        name = str(path.relative_to(cycle.ROOT))
        assert not any(word in name for word in cycle.FORBIDDEN), name
        pins[name] = cycle.file_sha(path)
    auth = {key: old[key] for key in ("policies", "sources", "height_domain")}
    train, evaluation = schedule()
    assert set(job["seed"] for b in train for job in b).isdisjoint(
        job["seed"] for job in old["evaluate"] + [x for b in old["train"] for x in b])
    assert MAX_PHYSICS == 971516
    auth.update(train=train, evaluate=evaluation)
    return auth, dict(sorted(pins.items()))


def preflight():
    from g_seed0_pressure import modules
    import mujoco

    assert os.sched_getaffinity(0) == {14}
    cycle.quiet()
    assert not RUN.exists() and not (DOC/"AUTHORIZATION.json").exists()
    auth, pins = source_contract()
    assert len(auth["train"])==2 and all(len(b)==4 for b in auth["train"]) and len(auth["evaluate"])==6
    _, logic, _, _ = modules()
    os.sched_setaffinity(0, {14})
    torch = logic.L.torch
    mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = core.forbid
    logic.Native.start = core.forbid
    torch.optim.Adam.step = core.forbid
    torch.Tensor.backward = torch.autograd.grad = core.forbid
    assert torch.get_num_threads()==1 and not torch.cuda.is_initialized()
    a, fixed = prior.make(logic.L, logic, auth)
    b, other = prior.make(logic.L, logic, auth)
    digest = logic.L.M.digest(prior.snapshot(a))
    assert fixed == other and digest == logic.L.M.digest(prior.snapshot(b))
    _, south = records(auth, "main")
    records(auth, "audit")
    hashes = []
    with patch.multiple(replay, FORK=diagnostic.FORK, FORK_STEP=diagnostic.FORK_STEP):
        for _, _, source, proof, _ in south:
            _, hidden, _ = replay.first_command(a[0], torch, source["states"])
            assert core.same(hidden, proof["hidden"])
            hashes.append({key: core.sha(value.tobytes()) for key, value in proof.items()})
    left, right = (arm_jobs(auth, role) for role in ROLES)
    for x, y in zip((j for b in left for j in b), (j for b in right for j in b), strict=True):
        assert {k: v for k, v in x.items() if k not in ("prefix", "source_index")} == {
            k: v for k, v in y.items() if k!="prefix"}
        assert y["prefix"] == 8 and x["prefix"] == (36 if x["key"]=="south" else 8)
    notes = dict(state="ZERO_PHYSICS_PREFLIGHT_PASS", initial_state_sha256=digest, backbone=fixed,
                 starts=hashes, source_count=len(pins), source_manifest_sha256=core.sha(json.dumps(pins).encode()),
                 jobs={"train": [left, right], "evaluation": auth["evaluate"]},
                 native_initializations=0, native_physics_steps=0, optimizer_steps=0,
                 max_native=MAX_NATIVE, max_physics=MAX_PHYSICS)
    return notes, auth, pins


def register():
    notes, auth, pins = preflight()
    p = DOC/"PREFLIGHT.json"
    cycle.write(p, notes)
    pins[str(p.relative_to(cycle.ROOT))] = cycle.file_sha(p)
    now = time.time()
    auth.update(state="REGISTERED", unit=UNIT+".service", inputs_sha256=pins, role_cpus={"main":14, "audit":15},
                role_limit_s=620, scout_wait_stop_epoch=now+120, start_epoch=now, stop_epoch=now+770,
                run_bytes_max=192*2**20, max_file_bytes=8*2**20, max_native=MAX_NATIVE, max_physics=MAX_PHYSICS,
                max_actor_updates=16, max_value_updates=64, transport_admission_limit_s=40, transport_limit_s=150)
    cycle.write(DOC/"AUTHORIZATION.json", auth)


def solve(auth, role):
    result = prior.solve(auth, role)
    result["state"] = "SOUTH_CURRICULUM_PPO_AUDITED"
    return result


def findings(result, status):
    title = "# 南内带训练起态 PPO 配对小试\n\n"
    ledgers = sum(p.stat().st_size for p in RUN.glob("*/*/PHYSICS_COUNT.u8"))
    if result is None or not result["full_panel"]:
        counts = {name: sum(line.startswith(name+" ") and line.rstrip().endswith(" after")
                            for p in RUN.glob("*/*_updates.log") for line in p.read_text().splitlines())
                  for name in ("actor", "value")}
        status.update(qualification_state="CURRICULUM_PPO_INCOMPLETE", native_physics_steps=ledgers,
                      recorded_updates=counts, native_attempts=len(list(RUN.glob("*/*/ATTEMPT.json"))))
        return title + f"完整配对门缺测。逐步账本 {ledgers:,} 步，保留全部原件。\n"
    assert ledgers == result["native_physics_steps"] and result["native_attempts"] == MAX_NATIVE
    status.update(qualification_state="CURRICULUM_PPO_PASS" if result["pilot_pass"] else "CURRICULUM_PPO_GATE_NOT_MET",
                  native_attempts=result["native_attempts"], native_physics_steps=ledgers,
                  optimizer_steps=result["actor_updates"]+result["value_updates"])
    lines = ["| 验收 | 3,600 步训练起态 | 800 步训练起态 |", "|---|---|---|"]
    a, b = result["arms"]
    for x, y in zip(a["evaluation"], b["evaluation"], strict=True):
        assert x["id"] == y["id"]
        lines.append(f"| {x['id']} | {x['outcome']} | {y['outcome']} |")
    lines.extend(("", f"合计 {ledgers:,} 步，{result['actor_updates']} 次 Actor 和 {result['value_updates']} 次 Value 更新。",
                  f"配对门{'通过' if result['pilot_pass'] else '未通过'}。"))
    return title+"\n".join(lines)+"\n"


if __name__ == "__main__":
    mode, = sys.argv[1:]
    with bindings():
        if mode=="preflight":
            print(json.dumps(preflight()[0], indent=2))
        elif mode=="register":
            register()
        elif mode=="launch":
            with patch.multiple(replay, DOC=DOC, RUN=RUN, UNIT=UNIT):
                replay.check_registered()
            cycle.service.launch(UNIT,"14-15",775,(ENTRY,"supervise"),DOC/"LAUNCH.json")
        elif mode=="close":
            cycle.close(DOC,RUN,ENTRY,findings)
        elif mode=="recover_backup":
            cycle.archive(DOC,RUN,ENTRY,recovery=True)
        else:
            cycle.run_worker(DOC,RUN,ENTRY,mode,solve,supervise=ENGINE.supervise)
