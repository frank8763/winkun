"""Cold-only recovery for the two completed development episodes."""
from contextlib import ExitStack
from pathlib import Path
import signal
import sys

import numpy as np
import long_horizon_development as original

b = original.base
name = original.NAME + "_cold"
entry = Path(__file__).resolve()
design_path = b.DOC / "LONG_HORIZON_COLD_DESIGN.json"
source = b.BASE / original.NAME


def prepare():
    p = b.read(source / "PROGRESS.json")
    assert p["state"] == "INCOMPLETE" and p["completed"] == p["native_attempts"] == 2
    assert not (source / "AUDIT.json").exists()
    receipt = source / "LOCAL_READBACK.json"
    b.window.small.checked_members(receipt)
    design = b.read(original.DESIGN)
    design["blocks"][name] = []
    for path in (entry, original.DESIGN, receipt):
        design["inputs"][b.pin(path)] = b.fixed.sha(path)
    for row in b.read(receipt)["members"]:
        design["inputs"][row["path"]] = row["sha256"]
    b.leases.verify_inputs(design)
    b.dump(design_path, design)


def audit(cpu):
    design = b.read(design_path)
    run = b.folder(name)
    rows = []
    with ExitStack() as stack:
        lease = b.leases.Lease(run / "LEASE_audit.u8")
        stack.callback(lease.close)
        def guard():
            lease.check(run)
        guard()
        _, L, _, _ = b.leases.bind(stack, cpu)
        for i, job in enumerate(design["blocks"][original.NAME]):
            ep = source / f"roll_{i}/ep_00"
            account, = b.read(source / f"DONE_{i:02d}.json")["episodes"]
            identity = b.read(source / f"READY_{8+i}.json")["resets"][str(i)]
            assert identity == design["roots"][job["task"]]["reset"]
            actor, = b.model(L, original.trial.PARENT)
            r = b.review_episode(L, actor, job, ep, account, identity, original.NAME, design, job["seed"], guard)
            assert (source / f"STEPS_{i:02d}.u8").read_bytes() == b"\x01" * r["steps"]
            assert r["steps"] == b.read(source / f"DONE_{i:02d}.json")["steps"]
            with np.load(ep / "trace.npz") as z:
                trace = np.fromfile(ep / "physics.f64", dtype="<f8").reshape(-1,9)
                r["at_20000_m"] = float(np.linalg.norm(trace[19999,:2] - z["goal"])) if len(trace)>=20000 else None
                r["first_20000_terminal"] = bool(trace[:20000,3:7].any())
                r["elapsed_s"] = r["steps"] * .002
                r["trace"] = b.pin(ep / "trace.npz")
            rows.append(r)
    b.write(run / "AUDIT.json", dict(state="AUDIT_PASS", rows=rows, physics=0,
                                     archived_steps=sum(r["steps"] for r in rows), audit_physics=0))


if __name__ == "__main__":
    mode,*args = sys.argv[1:]
    if mode == "prepare":
        prepare()
    else:
        b.ENTRY, b.DESIGN, b.leases.ENTRY = entry, design_path, entry
        b.TRAIN,b.EVAL,b.DYNAMIC = [],[name],[]
        b.fixed.folder,b.fixed.load_plan,b.fixed.FILE_BYTES = b.folder,b.plan,8*2**20
        b.fixed.consumed_attempts = lambda: set()
        signal.signal(signal.SIGTERM,b.fixed.stop)
        if mode == "execute":
            b.execute(name)
            b.window.small.checked_members(b.folder(name) / "LOCAL_READBACK.json")
        elif mode == "supervise":
            sys.exit(b.leases.supervise(name))
        elif mode == "audit":
            assert args[0] == name
            audit(int(args[1]))
        else:
            raise ValueError(mode)
