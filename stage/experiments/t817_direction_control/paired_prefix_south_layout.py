"""Use the south training factory's canonical evidence directory for its two blocks."""
from pathlib import Path
import signal
import sys

import paired_prefix_screen as screen

fixed, leases = screen.fixed, screen.leases
ENTRY = Path(__file__).resolve()
original_folder, original_auth, original_unit = fixed.folder, fixed.authorization, fixed.unit
FIRST = screen.NAMES[2]
STOP = original_folder(FIRST)
ORIGINAL = screen.ENTRY


def folder(name):
    if name in screen.NAMES[2:]:
        return screen.history.cycle.RUN / (name + "_layout")
    return original_folder(name)


def authorization(name):
    return original_auth(name + "_layout") if name in screen.NAMES[2:] else original_auth(name)


def main():
    mode, name, *args = sys.argv[1:]
    assert name in screen.NAMES[2:]
    failed = screen.read(STOP / "PROGRESS.json")
    assert failed["state"] == "INCOMPLETE" and failed["native_attempts"] == failed["steps_recorded"] == 0
    assert screen.read(STOP / "LOCAL_READBACK.json")["state"] == "LOCAL_SHA256_READBACK_PASS"
    assert not list(STOP.glob("ATTEMPT*"))
    fixed.folder, fixed.authorization = folder, authorization
    fixed.unit = lambda n: original_unit(n+"_layout")
    fixed.FILE_BYTES = screen.FILE_BYTES
    fixed.load_plan = screen.plan
    leases.ENTRY = ENTRY
    fixed.consumed_attempts = lambda: {
        row_id for i,row_id in enumerate(screen.read(authorization(name))["row_ids"])
        if (folder(name)/f"ATTEMPT_{i:02d}.json").exists()
    }
    signal.signal(signal.SIGTERM,fixed.stop)
    if mode == "register":
        # Lock the adapter and original zero-step stop in the initial write.
        verify = leases.verify_inputs
        def include_layout(config):
            for p in (ENTRY, ORIGINAL, original_auth(FIRST), STOP/"PROGRESS.json", STOP/"LOCAL_READBACK.json"):
                config["inputs"][str(p.relative_to(fixed.ROOT))] = fixed.sha(p)
            verify(config)
        leases.verify_inputs = include_layout
        screen.register(name)
    elif mode == "supervise":
        sys.exit(leases.supervise(name))
    elif mode == "worker":
        screen.worker(name,int(args[0]),int(args[1]),float(args[2]))
    elif mode == "audit":
        screen.audit(name,int(args[0]))
    elif mode == "closeout":
        screen.report.closeout(name)
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main()
