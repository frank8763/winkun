"""Cold-audit finished records from an interrupted short-distance Stage block."""

from collections import Counter
from contextlib import ExitStack
import os
import sys

import global_static_completion as blocks


def audit(name):
    cfg, rows, slots = blocks.load_plan(name)
    run = blocks.folder(name)
    entry = run / "CENSORED_AUDIT.json"
    assert not entry.exists()
    assert os.sched_getaffinity(0) == {15}
    blocks.check_resources((15,))
    progress = blocks.read(run / "PROGRESS.json")
    assert progress["state"] == "INCOMPLETE" and (run / "STOP").is_file()
    assert blocks.base.service.startticks(progress["supervisor"]) != progress["startticks"]
    assert all(blocks.base.service.startticks(w["pid"]) != w["startticks"] for w in progress["workers"].values())
    for path, digest in cfg["inputs"].items():
        assert blocks.sha(blocks.ROOT / path) == digest, path

    selected = sorted(run.glob("DONE_*.json"))
    assert 0 < len(selected) == progress["completed"]
    reviewed = []
    with ExitStack() as stack:
        C, L, _, _ = blocks.base.bind_library(stack, 15)
        actor = L.make_actor()
        L.set_adapters(actor, blocks.load_frozen(C, L, cfg["model"]))
        assert actor.phash() == cfg["model"]
        for marker in selected:
            blocks.check_resources((15,))
            key = marker.stem.split("_")[1]
            i = int(key)
            row = rows[i]
            assert row["step_cap"] <= 64200
            cpu = next(cpu for cpu, assigned in slots.items() if i in assigned)
            done = blocks.read(marker)
            attempt = blocks.read(run / f"ATTEMPT_{key}.json")
            ready = blocks.read(run / f"READY_{cpu}.json")
            path = run / f"episode_{key}.npz"
            assert row["id"] == done["id"] == attempt["id"] and blocks.sha(path) == done["sha256"]
            assert attempt["cpu"] == cpu and ready["steps"] == 0
            reset = ready["resets"][str(i)]
            assert attempt["reset"] == reset
            expected = blocks.reset_contract(row)
            assert expected is None or reset == expected
            job = dict(row["job"], initial_contract=reset)
            with C.np.load(path, allow_pickle=False) as raw:
                result = L.verify(actor, raw, row["id"], None, {"tasks": {row["id"]: {"job": job}}})
                steps = result["physics"]
                assert steps == done["steps"] <= row["step_cap"]
                assert (run / f"STEPS_{key}.u8").read_bytes() == b"\x01" * steps
                distance = float(C.np.linalg.norm(raw["last_pose"][:2] - raw["goal"]))
                terminal = ("collision", "arrival", "timeout")[int(C.np.flatnonzero(raw["flags"][-1])[0])]
                if terminal == "arrival":
                    assert distance <= .2
                if terminal == "timeout":
                    assert steps == row["step_cap"]
                event = "boundary" if result["boundary"] else terminal
                reviewed.append(dict(id=row["id"], outcome=event, native_terminal=terminal,
                                     steps=steps, remaining_m=distance, reset=reset,
                                     archived_reset_matched=expected is not None,
                                     source=str(path.relative_to(blocks.ROOT)), sha256=done["sha256"]))
    assert sum(r["steps"] for r in reviewed) <= progress["steps_recorded"]
    blocks.check_resources((15,))
    blocks.base.write(entry, dict(state="AUDIT_PASS", scope="finished records in interrupted producer",
                                  audited_steps=sum(r["steps"] for r in reviewed), new_native_steps=0,
                                  outcomes=dict(Counter(r["outcome"] for r in reviewed)), rows=reviewed))


if __name__ == "__main__":
    audit(sys.argv[1])
