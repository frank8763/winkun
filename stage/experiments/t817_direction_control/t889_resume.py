"""Audit the finished continuous batch from readback and follow the live CPU lease on imports."""
import os
from pathlib import Path
import time
from contextlib import ExitStack
import numpy as np
import sys
from unittest.mock import patch

import t889_horizon as trial

base, fixed, leases = trial.base, trial.fixed, trial.leases
SOURCE = trial.TRAIN[1]
COLD = SOURCE + "_cold"
ENTRY = Path(__file__).resolve()
DESIGN = trial.DESIGN.with_name("T889_HORIZON_RESUME.json")
ORIGINAL = trial.folder(SOURCE)
COLD_RUN = base.BASE / COLD
REMAINING = [COLD, *trial.ALL[2:]]


def prepare():
    progress = trial.read(ORIGINAL / "PROGRESS.json")
    assert progress["state"] == "INCOMPLETE" and progress["completed"] == 4
    assert progress["steps_recorded"] == 207532 and (ORIGINAL / "trained.pt").is_file()
    assert not (ORIGINAL / "AUDIT.json").exists()
    assert not COLD_RUN.exists() and not fixed.authorization(COLD).exists()
    design = trial.read(trial.DESIGN)
    pins = design["inputs"]
    for run in (ORIGINAL, trial.folder(trial.TRAIN[0])):
        receipt = run / "LOCAL_READBACK.json"
        base.window.small.checked_members(receipt)
        pins[base.pin(receipt)] = fixed.sha(receipt)
        for member in trial.read(receipt)["members"]:
            pins[member["path"]] = member["sha256"]
    for path in (ENTRY, trial.DESIGN):
        pins[base.pin(path)] = fixed.sha(path)
    design["blocks"][COLD] = []
    design["recovery"] = dict(source=SOURCE, original_complete_slots=4, new_physics=0,
                              reason="Cold process migrated from CPU 15 to 8 during historical imports",
                              rule="Keep the original worker affinity lock and validate current supervisor lease")
    leases.verify_inputs(design)
    base.dump(DESIGN, design)


def folder(name):
    return COLD_RUN if name == COLD else trial.folder(name)


def live_bind(stack, initial_cpu):
    mode, name, role = sys.argv[1:4]
    key = "audit" if mode == "audit" else role
    run = folder(name)
    lease = leases.Lease(run / f"LEASE_{key}.u8")
    stack.callback(lease.close)
    lease.check(run)
    cpu = lease.page[0]
    assert cpu in leases.STAGE_CPUS
    affinity = fixed.base.affinity
    with patch.object(affinity.pilot, "POSITIONS", leases.STAGE_CPUS):
        lock = affinity.lock_affinity(cpu)

    def keep_lease(pid, requested):
        if pid not in (0, os.getpid()) or not set(requested) <= set(leases.STAGE_CPUS):
            raise RuntimeError("Legacy affinity request out of bounds")
        lease.check(run)

    stack.enter_context(patch.object(os, "sched_setaffinity", keep_lease))
    sys.path.insert(0, str(ENTRY.parent.parent / "t786_ppo_retention_baseline"))
    import t786_contract as contract
    import t786_learner as learner
    import t786_native as native
    import t665_native
    stack.enter_context(patch.object(t665_native.G, "_real_affinity", keep_lease))
    learner.torch.set_num_threads(1)
    lease.check(run)
    # N.start accepts a physical CPU index. It must follow any migration
    # during the import of the historical simulator and policy.
    original_start = native.start
    def start(index, end):
        assert index == initial_cpu - 8
        lease.check(run)
        return original_start(lease.page[0] - 8, end)
    stack.enter_context(patch.object(native, "start", start))
    return contract, learner, native, lock


def cold():
    design = trial.read(DESIGN)
    rows = []
    with ExitStack() as stack:
        lease = leases.Lease(COLD_RUN / "LEASE_audit.u8")
        stack.callback(lease.close)
        def guard():
            lease.check(COLD_RUN)
        guard()
        _, learner, _, _ = live_bind(stack, int(sys.argv[3]))
        # Keep the historical training classification for the original batch.
        stack.enter_context(patch.object(base, "TRAIN", trial.TRAIN))
        for i, job in enumerate(design["blocks"][SOURCE]):
            guard()
            actor, = base.model(learner, base.source_model(SOURCE, job))
            ready = trial.read(ORIGINAL / f"READY_{8+i}.json")
            identity = ready["resets"][str(i)]
            assert all(identity[k] == v for k, v in design["roots"][job["task"]]["reset"].items())
            done = trial.read(ORIGINAL / f"DONE_{i:02d}.json")
            total = offset = 0
            rng = np.random.default_rng(job["seed"])
            assert 1 <= len(done["episodes"]) <= 16
            for idx, account in enumerate(done["episodes"]):
                ep = ORIGINAL / f"roll_{i}/ep_{idx:02d}"
                limit = min(job["episode_cap"], job["limit"] - total)
                with trial.decision_stream(job["seed"], offset):
                    row = trial.original_review(learner, actor, job, ep, account, identity,
                                                SOURCE, design, job["seed"], guard)
                assert 0 < row["steps"] <= limit
                assert row["outcome"] != "truncated" or row["steps"] == limit
                with np.load(ep / "trace.npz") as z:
                    assert int(z["noise_offset"]) == offset
                    base.equal(z["raw"], z["location"] + .05 * rng.normal(size=z["raw"].shape))
                    offset += len(z["raw"])
                total += row["steps"]
                rows.append(dict(row, slot=i, episode=idx, slot_steps=total, slot_decisions=offset))
            assert total == job["limit"] == done["steps"]
            assert (ORIGINAL / f"STEPS_{i:02d}.u8").read_bytes() == bytes([1]) * total
            trial.verify_first_batch(i, ORIGINAL)
        update = base.optimize(SOURCE, learner, design, ORIGINAL, guard, True)
        assert sum(r["steps"] for r in rows) == 207532
    base.write(COLD_RUN / "AUDIT.json", dict(state="AUDIT_PASS", source=SOURCE, rows=rows,
               archived_steps=207532, physics=0, audit_physics=0, matched_first_batch=True,
               update=update))


def configure():
    trial.configure()
    base.ENTRY = leases.ENTRY = ENTRY
    base.DESIGN = DESIGN
    base.TRAIN = [COLD, *trial.TRAIN[2:]]
    base.folder = fixed.folder = folder
    leases.bind = live_bind


def main():
    mode, *args = sys.argv[1:]
    if mode == "prepare":
        prepare()
        return
    configure()
    if mode == "execute":
        assert not args
        for name in REMAINING:
            if not folder(name).exists():
                slots = len(trial.read(DESIGN)["blocks"][name])
                deadline = time.monotonic() + 120
                while len(leases.resource_sample()[0]) < max(2, slots + 1):
                    assert time.monotonic() < deadline, "Stage physical core admission"
                    time.sleep(1)
            base.execute(name)
            base.window.small.checked_members(folder(name) / "LOCAL_READBACK.json")
            record = trial.read(folder(name) / "AUDIT.json")
            assert record["state"] == "AUDIT_PASS"
            print(name, record["physics"], "checked", flush=True)
    elif mode == "supervise":
        sys.exit(leases.supervise(args[0]))
    elif mode == "worker":
        trial.worker(args[0], int(args[1]), int(args[2]), float(args[3]))
    elif mode == "audit":
        name, cpu = args
        if name == COLD:
            cold()
        elif name in trial.TRAIN:
            trial.training_audit(name, int(cpu))
        else:
            with patch.object(base, "review_episode", trial.evaluation_review):
                base.audit(name, int(cpu))
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main()
