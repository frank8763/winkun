"""Matched T887 last-batch PPO update and paired static/dynamic returns."""
from contextlib import ExitStack
from pathlib import Path
import shutil
import signal
import sys
from unittest.mock import patch

import numpy as np
import t887_clearance_reward_recovery as base

ENTRY = Path(__file__).resolve()
DESIGN = base.DOC / "T888_DWELL_DESIGN.json"
PROTOCOL = base.DOC / "T888_DWELL_PROTOCOL.md"
PREVIOUS = base.DOC / "T887_CLEARANCE_REWARD_DYNAMIC_GEOMETRY.json"
FIT, VERIFY = "t888_dwell_fit", "t888_dwell_verify"
PANELS = [f"t888_dwell_sector_{sector}" for sector in range(8)]
NAMES = [FIT, VERIFY, *PANELS]
ORIGINAL_RUN = base.BASE / "t887_recovery_clearance_b2"
PARENT = base.BASE / "t887_recovery_clearance_b1" / "trained.pt"
original_targets = base.reward_targets
original_review = base.review_episode


def folder(name):
    assert name in NAMES
    return base.BASE / name


def prepare():
    assert not any(folder(n).exists() or base.fixed.authorization(n).exists() for n in NAMES)
    design = base.read(PREVIOUS)
    fit_jobs = design["blocks"][ORIGINAL_RUN.name]
    cards = design["cards"]
    blocks = {FIT: [], VERIFY: []}
    for sector, name in enumerate(PANELS):
        jobs = []
        for offset in range(1, 4):
            task = f"t502_field_sector{sector}_offset{offset}"
            for scene in ("static", "dynamic"):
                jobs.append(dict(task=task, arm="dwell", seed=None, batch=2, environment=scene,
                                 limit=cards[task]["job"]["case"]["step_cap"]))
        blocks[name] = jobs
    assert sum(j["limit"] for jobs in blocks.values() for j in jobs) == 2 * base.window.CAP
    dependencies = [PROTOCOL, ENTRY, PREVIOUS, PARENT, ORIGINAL_RUN / "trained.pt",
                    base.DOC / "T887_CLEARANCE_REWARD_DYNAMIC_RESULTS.json"]
    traces = []
    for i, job in enumerate(fit_jobs):
        done = ORIGINAL_RUN / f"DONE_{i:02d}.json"
        dependencies.append(done)
        episodes = base.read(done)["episodes"]
        assert sum(e["steps"] for e in episodes) == job["limit"] == 20000
        for index, episode in enumerate(episodes):
            path = ORIGINAL_RUN / f"roll_{i}/ep_{index:02d}/trace.npz"
            assert base.fixed.sha(path) == episode["trace"]
            dependencies.append(path)
            traces.append(str(path.relative_to(ORIGINAL_RUN)))
    for run in [ORIGINAL_RUN, PARENT.parent, *(base.BASE / n for n in design["blocks"] if "dynamic_" in n)]:
        receipt = run / "LOCAL_READBACK.json"
        base.window.small.checked_members(receipt)
        dependencies.extend((receipt, run / "AUDIT.json"))
    pins = dict(design["inputs"])
    pins.update({base.pin(path): base.fixed.sha(path) for path in dependencies})
    base.leases.verify_inputs(dict(inputs=pins))
    base.dump(DESIGN, dict(roots=design["roots"], cards=cards, blocks=blocks, inputs=pins,
                           fit_jobs=fit_jobs, traces=traces))


def targets(L, obj, z, features, flags, arm):
    advantage, target = original_targets(L, obj, z, features, flags, "clearance")
    clearance = 6 * z["states"][:, :48].min(axis=1).astype(float)
    durations = z["counts"] / 100
    cost = -0.02 * durations * np.maximum(0, 1 - clearance / 0.60) ** 2
    carry = (.995 * .95) ** durations
    extra = np.empty_like(cost)
    following = 0.0
    for t in reversed(range(len(cost))):
        following = extra[t] = cost[t] + carry[t] * following
    # Holding the critic and the truncation bootstrap fixed makes GAE linear in reward.
    change = L.torch.as_tensor(extra, dtype=advantage.dtype)
    return advantage + change, target + change


def source_model(name, job):
    return PARENT if name in (FIT, VERIFY, ORIGINAL_RUN.name) else folder(FIT) / "trained.pt"


def fit_or_verify(name, cpu):
    run = folder(name)
    design = base.read(DESIGN)
    fit_run = folder(FIT)
    jobs = design["fit_jobs"]
    with ExitStack() as stack:
        lease = base.leases.Lease(run / "LEASE_audit.u8")
        stack.callback(lease.close)
        def guard():
            lease.check(run)
        guard()
        _, learner, _, _ = base.leases.bind(stack, cpu)
        if name == FIT:
            for rel in design["traces"]:
                source, target = ORIGINAL_RUN / rel, fit_run / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                assert base.fixed.sha(target) == design["inputs"][base.pin(source)]
        else:
            for rel in design["traces"]:
                assert base.fixed.sha(fit_run / rel) == design["inputs"][base.pin(ORIGINAL_RUN / rel)]
        expected = base.read(ORIGINAL_RUN / "AUDIT.json")["update"]
        reference = None
        if name == FIT:
            reference = base.optimize(ORIGINAL_RUN.name, learner, {"blocks": {ORIGINAL_RUN.name: jobs}},
                                      ORIGINAL_RUN, guard, True)
            assert reference == expected
        with patch.object(base, "reward_targets", targets):
            update = base.optimize(name, learner, {"blocks": {name: jobs}}, fit_run, guard, name == VERIFY)
        assert update["initial"] == expected["initial"] and update["final"] != expected["final"]
        if name == VERIFY:
            assert update == base.read(fit_run / "AUDIT.json")["update"]
        base.write(run / "AUDIT.json", dict(state="AUDIT_PASS", physics=0, audit_physics=0,
                   reference_rebuild=reference, update=update, rows=[]))


def review(*args):
    job, name = args[2], args[6]
    dynamic = [name] if job["environment"] == "dynamic" else []
    with patch.object(base, "DYNAMIC", dynamic):
        row = original_review(*args)
    return dict(row, environment=job["environment"])


def main():
    mode, *args = sys.argv[1:]
    if mode == "prepare":
        prepare()
        return
    sys.path.insert(0, str(base.ref.GEOMETRY.parent))
    base.DESIGN, base.ENTRY = DESIGN, ENTRY
    base.TRAIN, base.EVAL, base.DYNAMIC = [], NAMES, []
    base.folder = base.fixed.folder = folder
    base.fixed.load_plan, base.fixed.FILE_BYTES = base.plan, 8 * 2**20
    base.leases.ENTRY = ENTRY
    base.source_model, base.review_episode = source_model, review
    base.fixed.consumed_attempts = lambda: {base.read(p)["id"] for n in NAMES
                                           for p in folder(n).glob("ATTEMPT_*.json")}
    signal.signal(signal.SIGTERM, base.fixed.stop)
    if mode == "execute":
        for name in NAMES:
            base.execute(name)
            base.window.small.checked_members(folder(name) / "LOCAL_READBACK.json")
    elif mode == "supervise":
        sys.exit(base.leases.supervise(args[0]))
    elif mode == "audit":
        name, cpu = args
        if name in (FIT, VERIFY):
            fit_or_verify(name, int(cpu))
        else:
            base.audit(name, int(cpu))
    elif mode == "worker":
        name, slot, cpu, end = args
        job = base.read(DESIGN)["blocks"][name][int(slot) - 8]
        with patch.object(base, "DYNAMIC", [name] if job["environment"] == "dynamic" else []):
            base.worker(name, int(slot), int(cpu), float(end))
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main()
