"""A single frozen steering substitution on paired static and moving T502 courses."""
from contextlib import ExitStack
import os
from pathlib import Path
import signal
import sys
from unittest.mock import patch

import numpy as np
import static_sampling_t786 as old

fixed, leases, window = old.fixed, old.leases, old.window
ENTRY = Path(__file__).resolve()
BASE = old.BASE
DOC = old.DOC
PROTOCOL = DOC / "T502_PARALLEL_STEERING_PROTOCOL.md"
DESIGN = DOC / "T502_PARALLEL_STEERING_DESIGN.json"
OUT = fixed.RUNS / "t502_parallel_steering_report"
BLOCKS = [f"t502_parallel_steering_{i:02d}" for i in range(12)]
FROZEN = old.folder(old.TRAIN[-1]) / "trained.pt"
RESTORED = OUT / "restored_steering.pt"
DYNAMIC_ROLE = "dynamic"
read = old.read


def run_folder(name):
    assert name in BLOCKS
    return BASE / name


def weights(L):
    base = L.torch.load(old.START, map_location="cpu", weights_only=True)
    focused = L.torch.load(FROZEN, map_location="cpu", weights_only=True)
    q = L.make_actor()
    for data in (base, focused):
        L.set_adapters(q, data["adapters"])
        assert q.phash() == data["policy_hash"]
    assert base["base"] == focused["base"]
    merged = {k: (base if k.startswith("steer_adapter.") else focused)["adapters"][k]
              for k in focused["adapters"]}
    assert set(merged) == set(base["adapters"]) and len(merged) == 8
    L.set_adapters(q, merged)
    assert q.phash() not in (base["policy_hash"], focused["policy_hash"])
    return dict(base=base["base"], adapters=merged, policy_hash=q.phash())


def prepare():
    assert not DESIGN.exists() and not any(run_folder(b).exists() for b in BLOCKS)
    assert not any(old.folder(b).exists() for b in old.DYNAMIC)
    previous = read(old.DESIGN)
    pins = dict(previous["inputs"])
    files = [PROTOCOL, ENTRY, old.DESIGN, old.RESULT, old.START, FROZEN, old.window.RESULTS]
    for name in old.TRAIN + old.EVAL:
        folder = old.folder(name)
        assert read(folder / "AUDIT.json")["state"] == "AUDIT_PASS"
        receipt = folder / "LOCAL_READBACK.json"
        window.small.checked_members(receipt)
        files += [receipt, folder / "AUDIT.json"]
    for name in window.BLOCKS:
        folder = window.folder(name)
        receipt = folder / "LOCAL_READBACK.json"
        window.small.checked_members(receipt)
        files += [receipt]
    files.extend([old.DOC / "STATIC_SAMPLING_T786_PROTOCOL.md", window.PANEL, Path(old.__file__)])
    pins.update({old.pin(f):fixed.sha(f) for f in files})
    leases.verify_inputs(dict(inputs=pins))
    cpu, = os.sched_getaffinity(0)
    assert cpu in leases.resource_sample()[0]
    OUT.mkdir(exist_ok=True)
    with ExitStack() as stack:
        _, L, _, _ = leases.bind(stack, cpu)
        model = weights(L)
        with RESTORED.open("xb") as stream:
            L.torch.save(model, stream)
        loaded, = old.model(L, RESTORED)
        assert loaded.phash() == model["policy_hash"]
    pins[old.pin(RESTORED)] = fixed.sha(RESTORED)
    cards = previous["cards"]
    ids = [*window.FOCUS, *(k for k in sorted(cards) if k not in window.FOCUS)]
    assert len(ids) == len(set(ids)) == 24
    blocks = {}
    for index, name in enumerate(BLOCKS):
        jobs = []
        for task in ids[2*index:2*index+2]:
            for arm, scene in (("restored","static"), ("restored","dynamic"), ("focused","dynamic")):
                jobs.append(dict(arm=arm, scene=scene, task=task, seed=None, batch=2,
                                 limit=cards[task]["job"]["case"]["step_cap"]))
        blocks[name] = jobs
    assert sum(j["limit"] for jobs in blocks.values() for j in jobs) == 4381800
    old.dump(DESIGN, dict(inputs=pins, cards=cards, roots={}, blocks=blocks, restored=model["policy_hash"],
                          focused=read(FROZEN.parent/"AUDIT.json")["update"]["final"]))


def checkpoint(name, job):
    return RESTORED if job["arm"] == "restored" else FROZEN


def register(name):
    cfg = read(DESIGN)
    jobs = cfg["blocks"][name]
    pins = dict(cfg["inputs"])
    pins[old.pin(DESIGN)] = fixed.sha(DESIGN)
    prev_index = BLOCKS.index(name) - 1
    if prev_index >= 0:
        prev = run_folder(BLOCKS[prev_index])
        window.small.checked_members(prev / "LOCAL_READBACK.json")
        assert read(prev / "PROGRESS.json")["state"] == "COMPLETE"
        for f in [prev / "AUDIT.json", prev / "LOCAL_READBACK.json"]:
            pins[old.pin(f)] = fixed.sha(f)
    rows = [f"{name}_{i}_{j['task']}" for i,j in enumerate(jobs)]
    contract = dict(name=name,unit=window.unit(name),assignment={8+i:[i] for i in range(len(rows))},
                    row_ids=rows, max_native=len(rows), max_physics=sum(j["limit"] for j in jobs),
                    max_reset_checks=len(rows), wall_seconds=660, max_cpu_pause_seconds=120,
                    own_bytes=90*2**20,inputs=pins)
    leases.verify_inputs(contract)
    old.dump(fixed.authorization(name),contract)


def audit(name, cpu):
    run = run_folder(name)
    design = read(DESIGN)
    rows = []
    with ExitStack() as stack:
        lease = leases.Lease(run / "LEASE_audit.u8")
        stack.callback(lease.close)
        _, L, _, _ = leases.bind(stack, cpu)
        assert weights(L)["policy_hash"] == design["restored"]
        jobs = design["blocks"][name]
        for i, job in enumerate(jobs):
            actor, = old.model(L, checkpoint(name,job))
            assert actor.phash() == design[job["arm"]]
            done = read(run/f"DONE_{i:02d}.json")
            expected, = done["episodes"]
            ready = read(run/f"READY_{i+8}.json")["resets"][str(i)]
            with patch.object(old,"DYNAMIC",[name] if job["scene"] == DYNAMIC_ROLE else []):
                result = old.review_episode(L,actor,job,run/f"roll_{i}/ep_00",expected,ready,name,design,None,
                                            lambda:lease.check(run))
            assert result["outcome"] in ("arrival","collision","boundary","timeout")
            assert result["steps"] == done["steps"] <= job["limit"]
            assert (run/f"STEPS_{i:02d}.u8").read_bytes() == b"\1"*done["steps"]
            if job["scene"] == "static":
                with np.load(run/f"roll_{i}/ep_00/trace.npz") as z:
                    assert not z["hits"].size
            rows.append(dict(result, scene=job["scene"], slot=i))
    fixed.base.write(run/"AUDIT.json", dict(state="AUDIT_PASS",rows=rows,physics=sum(r["steps"] for r in rows),
                                           audit_physics=0,optimizer_updates=0))


def main():
    mode,*args = sys.argv[1:]
    if mode == "prepare":
        prepare()
        return
    old.DESIGN,old.ENTRY,old.folder,old.source_model,old.register = DESIGN,ENTRY,run_folder,checkpoint,register
    fixed.folder,fixed.load_plan,fixed.FILE_BYTES,leases.ENTRY = run_folder,old.plan,8*2**20,ENTRY
    fixed.consumed_attempts = lambda: {read(p)["id"] for n in BLOCKS for p in run_folder(n).glob("ATTEMPT_*.json")}
    signal.signal(signal.SIGTERM,fixed.stop)
    if mode == "execute":
        for name in BLOCKS:
            old.execute(name)
    elif mode == "supervise":
        sys.exit(leases.supervise(args[0]))
    elif mode == "audit":
        audit(args[0],int(args[1]))
    elif mode == "worker":
        name, slot, cpu, end = args
        job = read(DESIGN)["blocks"][name][int(slot)-8]
        with patch.object(old,"DYNAMIC",[name] if job["scene"] == DYNAMIC_ROLE else []):
            old.worker(name,int(slot),int(cpu),float(end))
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main()
