"""Continue T887 dynamic evaluation after the completed static gate."""
from pathlib import Path
import signal
import sys
import t887_clearance_reward_recovery as base

ROOT = base.fixed.ROOT
SOURCE = Path(__file__).resolve()
DESIGN = base.DESIGN.with_name("T887_CLEARANCE_REWARD_DYNAMIC_DESIGN.json")
RESULT = base.RESULT.with_name("T887_CLEARANCE_REWARD_DYNAMIC_RESULTS.json")


def clearance_gate():
    cards = base.read(base.DESIGN)["cards"]
    rows = {}
    for name in base.EVAL:
        audit = base.read(base.folder(name) / "AUDIT.json")
        assert audit["state"] == "AUDIT_PASS"
        for row in audit["rows"]:
            task = row["task"]
            assert row["arm"] == "clearance" and task not in rows
            rows[task] = row
    gained = [task for task, row in rows.items()
              if row["outcome"] == "arrival" and cards[task]["baseline"]["outcome"] != "arrival"]
    return dict(complete=set(rows) == set(cards), gained=gained, arms={"clearance": rows})


def prepare():
    gate = base.static_gate()
    assert gate["complete"] and gate["gained"]
    d = base.read(base.DESIGN)
    assert not any(base.folder(n).exists() or base.fixed.authorization(n).exists() for n in base.DYNAMIC)
    dependencies = [SOURCE, base.DESIGN]
    for name in base.TRAIN + base.EVAL:
        run = base.folder(name)
        assert base.read(run / "PROGRESS.json")["state"] == "COMPLETE"
        base.window.small.checked_members(run / "LOCAL_READBACK.json")
        dependencies.extend((run / "AUDIT.json", run / "LOCAL_READBACK.json"))
    d["inputs"].update({base.pin(path): base.fixed.sha(path) for path in dependencies})
    base.leases.verify_inputs(d)
    d["dynamic_continuation"] = True
    base.dump(DESIGN, d)


def main():
    mode, *args = sys.argv[1:]
    base.static_gate = clearance_gate
    if mode == "prepare":
        prepare()
        return
    base.DESIGN = DESIGN
    base.RESULT = RESULT
    base.ENTRY = SOURCE
    base.fixed.folder = base.folder
    base.fixed.load_plan = base.plan
    base.fixed.FILE_BYTES = 8*2**20
    base.leases.ENTRY = SOURCE
    base.fixed.consumed_attempts = lambda: {
        base.read(p)["id"] for n in base.TRAIN + base.EVAL + base.DYNAMIC
        for p in base.folder(n).glob("ATTEMPT_*.json")
    }
    signal.signal(signal.SIGTERM, base.fixed.stop)
    if mode == "execute":
        for name in base.DYNAMIC:
            base.execute(name)
            base.window.small.checked_members(base.folder(name) / "LOCAL_READBACK.json")
        base.dump(RESULT, dict(static=base.static_gate(),
                               dynamic=[r for n in base.DYNAMIC
                                        for r in base.read(base.folder(n)/"AUDIT.json")["rows"]]))
    elif mode == "supervise":
        sys.exit(base.leases.supervise(args[0]))
    elif mode == "worker":
        base.worker(args[0], int(args[1]), int(args[2]), float(args[3]))
    elif mode == "audit":
        base.audit(args[0], int(args[1]))
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main()
