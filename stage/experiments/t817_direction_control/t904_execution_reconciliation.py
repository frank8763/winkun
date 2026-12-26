"""Preserve failed T904 launches and reconcile consumed physics without rerunning."""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import subprocess
import sys

import t895_open_side as side

base, fixed, leases = side.base, side.fixed, side.leases
OUT = fixed.RUNS / "t904_execution_reconciliation"
DOC = base.DOC
SCRIPT = Path(__file__).with_name("t904_reverse_panel.py")


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")


def restore_sources():
    """Recover earlier source bytes only when they match the registered hash."""
    now = SCRIPT.read_text()
    versions = {10: now}
    v = now.replace('DESIGN_V10.json', 'DESIGN_V8.json').replace(
        'f"t904_reverse_v10_s{s:02d}_{g}" for s in range(8) for g in ("a_static", "b_dynamic", "c_static", "d_dynamic")',
        'f"t904_reverse_v8_s{s:02d}_{g}" for s in range(8) for g in ("a", "b")')
    v = v.replace('        i = index // 4\n        group = index % 4\n        arms = ARMS[:3] if group < 2 else ARMS[3:]\n        env = "dynamic" if group in (1,3) else "static"',
                  '        i = index // 2\n        arms = ARMS[:3] if index % 2 == 0 else ARMS[3:]')
    v = v.replace('for a in arms for e in (env,)', 'for a in arms for e in SCENES').replace(
        'job = read(DESIGN)["blocks"][name][0]', 'job = read(DESIGN)["blocks"][name][cpu-8]')
    versions[8] = v
    v = v.replace('DESIGN_V8.json', 'DESIGN_V7.json').replace('t904_reverse_v8_', 't904_reverse_v7_')
    v = v.replace('sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t761_shared_native_transfer"))\n', '')
    v = v.replace('fixed.RUNS/"t904_reverse_native_zero/LOCAL_READBACK.json",\n              Path(__file__).resolve().parents[1]/"t761_shared_native_transfer/t761_geometry.py"):',
                  'fixed.RUNS/"t904_reverse_native_zero/LOCAL_READBACK.json"):')
    versions[7] = v
    v = v.replace('DESIGN_V7.json', 'DESIGN_V6.json').replace('t904_reverse_v7_', 't904_reverse_v6_').replace('identity=base.core.inspect_reset(s)', 'identity=core.inspect_reset(s)')
    versions[6] = v
    v = v.replace('DESIGN_V6.json', 'DESIGN_V5.json').replace('t904_reverse_v6_', 't904_reverse_v5_').replace('guard,base.core.forbid,None)', 'guard,core.forbid,None)')
    versions[5] = v
    results = []
    for number, text in versions.items():
        design = DOC / f"T904_REVERSE_CHORD_DESIGN_V{number}.json"
        expected = base.read(design)["inputs"][base.pin(SCRIPT)]
        got = hashlib.sha256(text.encode()).hexdigest()
        assert got == expected, (number, expected, got)
        path = OUT / f"registered_v{number}.py.txt"
        with path.open("x") as f:
            f.write(text)
        results.append(dict(version=number, path=base.pin(path), sha256=got,
                            matched_registered_hash=True))
    return results


def main():
    assert os.sched_getaffinity(0) == {14} and 14 in leases.resource_sample()[0]
    with (fixed.RUNS / ".stage_writer.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not OUT.exists()
        OUT.mkdir()
        assert not subprocess.check_output(["systemctl", "--user", "list-units", "--no-legend",
                  "--state=active,activating,deactivating", "stage-global-static-t904-*"], text=True).strip()
        recovered = restore_sources()
        files = [Path(__file__).resolve(), SCRIPT, *sorted(DOC.glob("T904*"))]
        runs = []
        for run in sorted(base.BASE.glob("t904_reverse*")):
            files += sorted(p for p in run.rglob("*") if p.is_file())
            p = base.read(run / "PROGRESS.json") if (run / "PROGRESS.json").exists() else None
            if p:
                roles = [(p["supervisor"], p["startticks"])] + [(r["pid"], r["startticks"]) for r in p["workers"].values()]
                assert all(fixed.base.service.startticks(pid) != tick for pid, tick in roles)
            ledgers = list(run.glob("STEPS_*.u8"))
            count = sum(x.stat().st_size for x in ledgers)
            attempts = sorted(run.glob("ATTEMPT_*.json"))
            episodes = []
            for attempt in attempts:
                slot = int(attempt.stem.split("_")[1])
                spec = base.read(attempt)
                done = base.read(run / f"DONE_{slot:02d}.json")
                account, = done["episodes"]
                trace = run / f"roll_{slot}/ep_00/trace.npz"
                physics = trace.with_name("physics.f64")
                assert fixed.sha(trace) == account["trace"] and fixed.sha(physics) == account["physics"]
                assert physics.stat().st_size == done["steps"] * 9 * 8
                assert (run / f"STEPS_{slot:02d}.u8").read_bytes() == b"\1" * done["steps"]
                episodes.append(dict(spec=spec, physics=done["steps"], trace=base.pin(trace),
                                     science_eligible=False, reason="Archived policy construction not preserved"))
            assert sum(e["physics"] for e in episodes) == count
            if p:
                assert p["steps_recorded"] == count and p["native_attempts"] == len(attempts)
            unit = fixed.unit(run.name)
            journal = subprocess.check_output(["journalctl", "--user", "-u", unit, "--no-pager", "-o", "short-iso"], text=True)
            (OUT / (run.name + ".journal.txt")).write_text(journal)
            runs.append(dict(name=run.name, state=p["state"] if p else "PRE_PROGRESS_FAILURE",
                             attempts=len(attempts), physics=count, episodes=episodes, exited=True))
        # The first admission error happened before its run directory existed.
        journal = subprocess.check_output(["journalctl", "--user", "-u", "stage-global-static-t904-reverse-s00-a.service",
                                           "--no-pager", "-o", "short-iso"], text=True)
        (OUT / "first_admission.journal.txt").write_text(journal)
        physics = sum(r["physics"] for r in runs)
        assert physics == 753894 and sum(r["attempts"] for r in runs) == 9
        result = dict(state="EXECUTION_STOPPED_POLICY_MISMATCH", runs=runs, new_physics=physics,
                      attempted_episodes=9, valid_scientific_episodes=0, duplicate_static_episodes=3,
                      approved_physics_ceiling=6701280, remaining_physics_ceiling=6701280-physics,
                      rerun_allowed=False, zero_admission_remains_valid=True, sources_recovered=recovered,
                      unrecovered_early_source_versions=[1,2,3,4],
                      limitations=["Earlier registered scripts were edited in place; recovered versions are SHA verified.",
                                   "A partial initial JSON and an unlaunched draft were replaced before the first service; original bytes unavailable.",
                                   "V10 audit recomputed the wrong policy and does not qualify T893/T895 science.",
                                   "V8 and V10 were both charged; directory renaming does not reset physics budget."],
                      remote_readback=False)
        write(OUT / "ACCOUNTING.json", result)
        files += sorted(p for p in OUT.rglob("*") if p.is_file())
        members = [dict(path=base.pin(p), bytes=p.stat().st_size, sha256=fixed.sha(p)) for p in sorted(set(files))]
        for row in members:
            assert fixed.sha(fixed.ROOT / row["path"]) == row["sha256"]
        write(OUT / "LOCAL_READBACK.json",dict(state="LOCAL_SHA256_READBACK_PASS", members=members,
                                               bytes=sum(m["bytes"] for m in members), remote_readback=False))
        print(json.dumps(dict(physics=physics, episodes=9, eligible=0, members=len(members))), flush=True)


def audit():
    assert os.sched_getaffinity(0) == {15} and 15 in leases.resource_sample()[0]
    import numpy as np
    with (fixed.RUNS / ".stage_writer.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = base.read(OUT / "ACCOUNTING.json")
        receipt = base.read(OUT / "LOCAL_READBACK.json")
        for member in receipt["members"]:
            p = fixed.ROOT / member["path"]
            assert p.stat().st_size == member["bytes"] and fixed.sha(p) == member["sha256"]
        zero = base.read(fixed.RUNS / "t904_reverse_native_zero/main/RESULT.json")
        rows = []
        for run in result["runs"]:
            for ep in run["episodes"]:
                assert 15 in leases.resource_sample()[0]
                path = fixed.ROOT / ep["trace"]
                data = np.fromfile(path.with_name("physics.f64"), dtype="<f8").reshape(-1,9)
                with np.load(path) as z:
                    identity = zero["checks"]["t904_reverse_" + ep["spec"]["spec"]["task"]]["identity"]
                    assert fixed.reset_values(z["states"][0], z["initial"], z["scene"].item(), z["goal"]) == {
                        k:identity[k] for k in ("scene_sha256","integration_sha256","initial120_sha256","goal_xy")}
                    assert len(data) == z["counts"].sum() == ep["physics"] == 83766
                    assert np.isfinite(data).all() and not data[:-1,3:7].any()
                    assert np.array_equal(data[-1,3:7], z["flags"])
                    assert np.array_equal(z["flags"], [False,False,True,False])
                    assert not z["contacts"].size and np.linalg.norm(z["last_pose"][:2]-z["goal"]) > .2
                    assert ep["spec"]["policy"] == base.read(side.parent.DESIGN)["identity"]["parent"]
                    rows.append(dict(trace=ep["trace"], steps=len(data), recorded_outcome="timeout",
                                     intended_policy_valid=False))
        assert len(rows) == 9 and sum(r["steps"] for r in rows) == 753894
        write(OUT / "AUDIT.json", dict(state="ACCOUNTING_AUDIT_PASS", rows=rows, valid_scientific_episodes=0,
                                       new_physics=0, archived_physics=753894, remote_readback=False))
        files = sorted(p for p in OUT.rglob("*") if p.is_file())
        members = [dict(path=base.pin(p), bytes=p.stat().st_size, sha256=fixed.sha(p)) for p in files]
        write(OUT / "CLOSEOUT_INDEX.json", dict(members=members, state="LOCAL_SHA256_READBACK_PASS",remote_readback=False))
        for m in members:
            assert fixed.sha(fixed.ROOT / m["path"]) == m["sha256"]
        print("ACCOUNTING_AUDIT_PASS 9 excluded episodes / 753894 recorded steps",flush=True)


if __name__ == "__main__":
    audit() if sys.argv[1:] == ["audit"] else main()
