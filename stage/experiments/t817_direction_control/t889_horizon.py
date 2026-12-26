"""Paired 40-second resets and continuous T786 rollouts with identical slot budgets."""
from contextlib import ExitStack
import os
from pathlib import Path
import signal
import sys
import time
from unittest.mock import patch

import numpy as np

import t887_clearance_reward_recovery as base
import t888_dwell_cost as previous

ENTRY = Path(__file__).resolve()
PROTOCOL = base.DOC / "T889_HORIZON_PROTOCOL.md"
DESIGN = base.DOC / "T889_HORIZON_DESIGN.json"
ARMS = ("reset", "continuous")
PREFIX = "t889_"
BUDGETS = dict(long_left=83766, long_right=83766, north=20000, south=20000)
TRAIN = [f"{PREFIX}{arm}_b{batch}" for batch in (1, 2) for arm in ARMS]
TEST = [f"{PREFIX}{arm}_panel_{i:02d}" for i in range(8) for arm in ARMS]
ALL = TRAIN + TEST
read, fixed, leases = base.read, base.fixed, base.leases
original_collect = base.collect
original_stream = base.set_stream
original_review = base.review_episode


def folder(name):
    assert name in ALL
    return base.BASE / name


def prepare():
    assert not any(folder(n).exists() or fixed.authorization(n).exists() for n in ALL)
    prior = read(previous.DESIGN)
    roots = {key: prior["roots"][key] for key in BUDGETS}
    horizon = base.DOC / "LONG_HORIZON_DEVELOPMENT_DESIGN.json"
    roots.update(read(horizon)["roots"])
    for key, root in roots.items():
        assert root["reset"]["native_steps"] == 0
        assert root["root"]["cap"] >= BUDGETS[key]
    dependencies = [ENTRY, PROTOCOL, previous.DESIGN, horizon, base.START, base.window.RESULTS,
                    base.DOC / "LONG_HORIZON_DEVELOPMENT_RESULTS.md", Path(base.__file__),
                    base.ref.GEOMETRY, base.ref.ROSTER, base.window.PANEL, Path(leases.__file__)]
    for name in ("long_horizon_development", "long_horizon_development_cold"):
        receipt = base.BASE / name / "LOCAL_READBACK.json"
        base.window.small.checked_members(receipt)
        dependencies.append(receipt)
    cards = prior["cards"]
    dynamic = {row["id"]: row["new"] for row in read(base.window.RESULTS)["rows"]}
    assert len(cards) == 24 and set(dynamic) == set(cards)
    for task, card in cards.items():
        assert card["dynamic"] == dynamic[task]["outcome"]
    tasks = sorted(cards, key=lambda t: (max(cards[t]["baseline"]["steps"], dynamic[t]["steps"]), t))
    blocks = {}
    for arm in ARMS:
        for batch in (1, 2):
            name = f"{PREFIX}{arm}_b{batch}"
            blocks[name] = [
                dict(task=key, arm=arm, batch=batch, seed=20261213000 + 10*batch + slot,
                     limit=limit, episode_cap=20000 if arm == "reset" else limit)
                for slot, (key, limit) in enumerate(BUDGETS.items())]
        for i in range(8):
            name = f"{PREFIX}{arm}_panel_{i:02d}"
            blocks[name] = [dict(arm=arm, batch=2, task=t, seed=None, environment=env,
                                 limit=cards[t]["job"]["case"]["step_cap"])
                            for t in tasks[3*i:3*i+3] for env in ("static", "dynamic")]
    assert sum(j["limit"] for n in TRAIN for j in blocks[n]) == 830128
    assert sum(j["limit"] for n in TEST for j in blocks[n]) == 5842400
    pins = dict(prior["inputs"])
    pins.update({base.pin(p): fixed.sha(p) for p in dependencies})
    leases.verify_inputs(dict(inputs=pins))
    base.dump(DESIGN, dict(inputs=pins, cards=cards, roots=roots, blocks=blocks,
                           initial=read(base.window.PANEL)["model"], order=ALL))
    print("locked", len(pins), "inputs", len(blocks), "blocks", sorted(leases.resource_sample()[0]))


def decision_stream(seed, offset):
    def set_stream(actor, recorded_seed):
        assert recorded_seed == seed
        original_stream(actor, seed)
        actor.rng.normal(size=(offset, 2))
    return patch.object(base, "set_stream", set_stream)


def worker(name, slot, cpu, end):
    job = read(DESIGN)["blocks"][name][slot-8]
    if name in TEST:
        with patch.object(base, "DYNAMIC", [name] if job["environment"] == "dynamic" else []):
            base.worker(name, slot, cpu, end)
        return
    offset = 0

    def collect(session, actor, learner, seed, budget, *args):
        nonlocal offset
        with decision_stream(job["seed"], offset):
            result = original_collect(session, actor, learner, job["seed"],
                                      min(job["episode_cap"], budget), *args)
        result["noise_offset"] = np.int64(offset)
        offset += len(result["actions"])
        return result

    with patch.object(base, "collect", collect):
        base.worker(name, slot, cpu, end)


def verify_first_batch(index, run):
    control = folder(TRAIN[0]) / f"roll_{index}"
    candidate = run / f"roll_{index}"
    for episode in sorted(control.glob("ep_*")):
        if index < 2 and episode.name != "ep_00":
            break
        other = candidate / episode.name
        with np.load(episode / "trace.npz") as ref, np.load(other / "trace.npz") as z:
            n = len(ref["actions"])
            for key in ("states", "poses", "counts", "raw", "location", "actions"):
                base.equal(ref[key], z[key][:n])
            if index < 2 and not ref["flags"].any():
                assert ref["counts"].sum() == 20000 and len(z["states"]) > n
                base.equal(ref["next_packet"], z["states"][n])
                base.equal(ref["last_pose"], z["poses"][n])
        data = (episode / "physics.f64").read_bytes()
        assert (other / "physics.f64").read_bytes()[:len(data)] == data


def training_audit(name, cpu):
    run = folder(name)
    design = read(DESIGN)
    rows = []
    with ExitStack() as stack:
        lease = leases.Lease(run / "LEASE_audit.u8")
        stack.callback(lease.close)

        def guard():
            lease.check(run)

        guard()
        _, learner, _, _ = leases.bind(stack, cpu)
        for i, job in enumerate(design["blocks"][name]):
            actor, = base.model(learner, base.source_model(name, job))
            done = read(run / f"DONE_{i:02d}.json")
            identity = read(run / f"READY_{8+i}.json")["resets"][str(i)]
            total = offset = 0
            rng = np.random.default_rng(job["seed"])
            assert 1 <= len(done["episodes"]) <= 16
            for idx, account in enumerate(done["episodes"]):
                ep = run / f"roll_{i}/ep_{idx:02d}"
                limit = min(job["episode_cap"], job["limit"] - total)
                with decision_stream(job["seed"], offset):
                    row = original_review(learner, actor, job, ep, account, identity, name,
                                          design, job["seed"], guard)
                assert 0 < row["steps"] <= limit
                if row["outcome"] == "truncated":
                    assert row["steps"] == limit
                with np.load(ep / "trace.npz") as z:
                    assert int(z["noise_offset"]) == offset
                    base.equal(z["raw"], z["location"] + .05 * rng.normal(size=z["raw"].shape))
                    offset += len(z["raw"])
                total += row["steps"]
                rows.append(dict(row, slot=i, episode=idx, slot_steps=total, slot_decisions=offset))
            assert total == job["limit"] == done["steps"]
            assert (run / f"STEPS_{i:02d}.u8").read_bytes() == b"\1" * total
            if name == TRAIN[1]:
                verify_first_batch(i, run)
        update = base.optimize(name, learner, design, run, guard, True)
    base.write(run / "AUDIT.json", dict(state="AUDIT_PASS", rows=rows, update=update,
               physics=sum(r["steps"] for r in rows), audit_physics=0,
               matched_first_batch=name == TRAIN[1]))


def evaluation_review(*args):
    job, name = args[2], args[6]
    with patch.object(base, "DYNAMIC", [name] if job["environment"] == "dynamic" else []):
        row = original_review(*args)
    return dict(row, environment=job["environment"])


def configure():
    sys.path.insert(0, str(base.ref.GEOMETRY.parent))
    base.ENTRY, base.DESIGN, base.PREFIX = ENTRY, DESIGN, PREFIX
    base.TRAIN, base.EVAL, base.DYNAMIC = TRAIN, TEST, []
    base.folder = fixed.folder = folder
    fixed.load_plan = base.plan
    fixed.FILE_BYTES = 8 * 2**20
    leases.ENTRY = ENTRY
    fixed.consumed_attempts = lambda: {read(p)["id"] for n in ALL for p in folder(n).glob("ATTEMPT_*.json")}
    signal.signal(signal.SIGTERM, fixed.stop)


def execute():
    for name in ALL:
        run = folder(name)
        if not run.exists():
            slots = len(read(DESIGN)["blocks"][name])
            deadline = time.monotonic() + 120
            while len(leases.resource_sample()[0]) < slots + 1:
                assert time.monotonic() < deadline, "Stage physical core admission"
                time.sleep(1)
        base.execute(name)
        base.window.small.checked_members(run / "LOCAL_READBACK.json")
        audit = read(run / "AUDIT.json")
        assert audit["state"] == "AUDIT_PASS"
        print(name, audit["physics"], "checked", flush=True)


def main():
    mode, *args = sys.argv[1:]
    configure()
    if mode == "prepare":
        prepare()
    elif mode == "execute":
        execute()
    elif mode == "supervise":
        sys.exit(leases.supervise(args[0]))
    elif mode == "worker":
        worker(args[0], int(args[1]), int(args[2]), float(args[3]))
    elif mode == "audit":
        name, cpu = args
        if name in TRAIN:
            training_audit(name, int(cpu))
        else:
            with patch.object(base, "review_episode", evaluation_review):
                base.audit(name, int(cpu))
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main()
