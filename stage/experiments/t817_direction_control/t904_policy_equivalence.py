"""Zero-native regression check against archived T893/T895/T903 commands.

No simulator or optimizer is invoked. The rejected T904 runner is retained
unchanged; recovery reuses each original model constructor and identity.
"""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import fcntl
import hashlib
import json
import os
import sys
import time

import numpy as np
import t903_loader as loader

t, side, core = loader.t, loader.s, loader.core
base, fixed, leases = loader.base, loader.fixed, loader.leases
OUT = fixed.RUNS / "t904_policy_equivalence"
SOURCE = fixed.RUNS / "t903_side_report/CHECKED_RESULTS.json"
ARMS = ("parent", "initial", "live", "left", "right")


def restored_model(learner, arm):
    """Reuse the full archived constructor; never rebuild readout formulas."""
    if arm in ("parent", "initial"):
        module = side.parent if arm == "parent" else side
        with patch.object(core, "ENTRY", module.ENTRY), patch.object(core, "DESIGN", module.DESIGN):
            return module.model(learner, core.PARENT)[0]
    with patch.object(t, "DESIGN", loader.DESIGN):
        return loader.model(learner, (core.PARENT, arm))[0]


def main():
    mode = sys.argv[1]
    assert mode in ("bad_main", "bad_repeat", "main", "audit")
    cpu = 15 if mode == "audit" else 14
    assert os.sched_getaffinity(0) == {cpu} and cpu in leases.resource_sample()[0]
    OUT.mkdir(exist_ok=True)
    target = OUT / (mode + ".json")
    assert not target.exists()
    started = time.monotonic()
    def guard():
        assert time.monotonic()-started < 180
        assert os.sched_getaffinity(0) == {cpu} and cpu in leases.resource_sample()[0]
    with ExitStack() as stack:
        lock = stack.enter_context((fixed.RUNS / ".stage_writer.lock").open("a+b"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        leases.verify_inputs(base.read(loader.DESIGN))
        base.window.small.checked_members(SOURCE.parent / "LOCAL_READBACK.json")
        source = base.read(SOURCE)
        expected = dict(parent=base.read(side.parent.DESIGN)["policy"],
                        initial=base.read(side.DESIGN)["policy"],
                        **base.read(loader.DESIGN)["policies"])
        sys.path.insert(0, str(base.ref.GEOMETRY.parent))
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "t786_ppo_retention_baseline"))
        import t786_learner as learner
        guard()
        stack.enter_context(patch.object(learner.torch.optim.Adam, "step", base.core.forbid))
        stack.enter_context(patch.object(learner.torch.Tensor, "backward", base.core.forbid))
        stack.enter_context(patch.object(sys, "argv", [__file__, "audit"]))
        rows = []
        if mode.startswith("bad"):
            import t904_reverse_panel as rejected
        with learner.torch.no_grad():
            for env in ("static", "dynamic"):
                for sector in range(8):
                    for arm in ARMS:
                        guard()
                        if mode.startswith("bad") and (env != "static" or sector != 0 or arm != "parent"):
                            continue
                        actor = (rejected.model(learner, (core.PARENT, "t893"))[0]
                                 if mode.startswith("bad") else restored_model(learner, arm))
                        path = fixed.ROOT / source["table"][env][sector][arm]["trace"]
                        # Validate the trace against its per-episode signed hash.
                        account = base.read(path.parents[2] / f"DONE_{int(path.parent.parent.name[5:]):02d}.json")["episodes"][0]
                        assert fixed.sha(path) == account["trace"]
                        base.set_stream(actor, None)
                        hidden = None
                        mismatch = None
                        action_hash = hashlib.sha256()
                        with np.load(path) as z:
                            count = 1 if mode.startswith("bad") else len(z["states"])
                            for i, packet in enumerate(z["states"][:count]):
                                if i % 16 == 0:
                                    guard()
                                action, _, hidden, _ = actor.step(learner.torch.from_numpy(packet[None]), hidden)
                                value = action[0].numpy()
                                action_hash.update(value.tobytes())
                                equal = value.dtype == z["actions"].dtype and value.tobytes() == z["actions"][i].tobytes()
                                if not equal and mismatch is None:
                                    mismatch = dict(row=i, actual=value.tolist(), expected=z["actions"][i].tolist())
                                if not mode.startswith("bad"):
                                    base.equal(actor.tape[-1]["locations"], z["location"][i])
                                    base.equal(actor.tape[-1]["raw_actions"], z["raw"][i])
                            rows.append(dict(arm=arm, environment=env, sector=sector, decisions=count,
                                             trace=base.pin(path), trace_sha256=fixed.sha(path),
                                             policy=actor.phash(), expected_policy=expected[arm],
                                             first_mismatch=mismatch, action_sha256=action_hash.hexdigest()))
        valid = all(r["policy"] == r["expected_policy"] and r["first_mismatch"] is None for r in rows)
        result = dict(state="PASS" if valid else "POLICY_IDENTITY_OR_COMMAND_MISMATCH", rows=rows,
                      traces=len(rows), decisions=sum(r["decisions"] for r in rows), physics=0,
                      optimizer_updates=0, source_sha256=fixed.sha(SOURCE), script_sha256=fixed.sha(Path(__file__)),
                      rejected_script_sha256=fixed.sha(Path(__file__).with_name("t904_reverse_panel.py")))
        if mode == "audit":
            assert result == base.read(OUT / "main.json")
        with target.open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
        print(json.dumps({k:result[k] for k in ("state", "traces", "decisions", "physics")}), flush=True)
        if not valid:
            print(json.dumps(rows[0]), flush=True)
        assert valid, "Archived policy identity / exact command regression failed"
        assert len(rows) == 80


if __name__ == "__main__":
    main()
