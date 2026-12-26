"""Measure how much terminal feedback a 20,000-step cut hides on two development roots."""
from pathlib import Path
import signal
import sys
from unittest.mock import patch

import t888_dwell_cost as trial

base = trial.base
ENTRY = Path(__file__).resolve()
NAME = "long_horizon_development"
DESIGN = base.DOC / "LONG_HORIZON_DEVELOPMENT_DESIGN.json"
PROTOCOL = base.DOC / "LONG_HORIZON_DEVELOPMENT_PROTOCOL.md"
SEEDS = (2026121318, 2026121319)


def prepare():
    assert not base.fixed.authorization(NAME).exists() and not (base.BASE / NAME).exists()
    result = base.fixed.RUNS / "t888_dwell_report/CHECKED_RESULTS.json"
    groups = base.read(result)["groups"]
    assert any(groups[s]["T888"]["groups"]["3"][0] == 0 for s in ("static", "dynamic"))
    original = base.read(trial.DESIGN)
    deps = [ENTRY, PROTOCOL, result, trial.DESIGN, trial.PARENT]
    for n in trial.PANELS:
        receipt = trial.folder(n) / "LOCAL_READBACK.json"
        base.window.small.checked_members(receipt)
        deps.append(receipt)
    jobs, roots = [], {}
    prior = base.read(trial.PREVIOUS)
    used_seeds = set()
    for name, block in prior["blocks"].items():
        if name.startswith("t887_recovery_clearance_b"):
            for idx, job in enumerate(block):
                for ep in (base.BASE / name / f"roll_{idx}").glob("ep_*/trace.npz"):
                    import numpy as np
                    with np.load(ep) as z:
                        used_seeds.add(int(z["seed"]))
    assert used_seeds.isdisjoint(SEEDS)
    for idx, (key, seed) in enumerate(zip(("long_left", "long_right"), SEEDS, strict=True)):
        root = dict(original["roots"][key])
        ready = trial.ORIGINAL_RUN / f"READY_{8+idx}.json"
        root["reset"] = base.read(ready)["resets"][str(idx)]
        deps.append(ready)
        roots[key] = root
        jobs.append(dict(task=key, seed=seed, arm="original_batch2_sampler", limit=root["root"]["cap"]))
    pins = dict(original["inputs"])
    pins.update({base.pin(p):base.fixed.sha(p) for p in deps})
    base.leases.verify_inputs(dict(inputs=pins))
    base.dump(DESIGN, dict(inputs=pins, roots=roots, cards={k:{"windows":[]} for k in roots}, blocks={NAME:jobs}))


def main():
    mode, *args = sys.argv[1:]
    if mode == "prepare":
        prepare()
        return
    base.DESIGN, base.ENTRY = DESIGN, ENTRY
    base.TRAIN, base.EVAL, base.DYNAMIC = [], [NAME], []
    base.fixed.folder, base.fixed.load_plan = base.folder, base.plan
    base.fixed.FILE_BYTES, base.leases.ENTRY = 8 * 2**20, ENTRY
    base.source_model = lambda name, job: trial.PARENT
    base.fixed.consumed_attempts = lambda: {base.read(p)["id"] for p in base.folder(NAME).glob("ATTEMPT_*.json")}
    signal.signal(signal.SIGTERM, base.fixed.stop)
    if mode == "execute":
        base.execute(NAME)
        base.window.small.checked_members(base.folder(NAME) / "LOCAL_READBACK.json")
    elif mode == "supervise":
        assert args == [NAME]
        sys.exit(base.leases.supervise(NAME))
    elif mode == "worker":
        name, slot, cpu, end = args
        assert name == NAME
        job = base.read(DESIGN)["blocks"][name][int(slot)-8]
        collect = base.collect
        def sample(session, actor, learner, seed, *rest):
            assert seed is None
            return collect(session, actor, learner, job["seed"], *rest)
        with patch.object(base, "collect", sample):
            base.worker(name, int(slot), int(cpu), float(end))
    elif mode == "audit":
        review = base.review_episode
        def check(learner, actor, job, ep, account, identity, name, design, seed, guard):
            assert seed is None
            return review(learner, actor, job, ep, account, identity, name, design, job["seed"], guard)
        with patch.object(base, "review_episode", check):
            base.audit(NAME, int(args[1]))
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main()
