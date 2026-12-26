"""Complete untouched cases in the original fixed Stage static panel."""
from collections import Counter
from contextlib import ExitStack
import fcntl
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

import global_static_t502_frozen_recovery as base
from global_static_fixed_panel import outcome, reset_values

ROOT, DOC = base.ROOT, base.DOC
ENTRY = Path(__file__).resolve()
RUNS = base.RUN.parent
ROSTER = base.MANIFEST
CPUS = (8, 9, 10, 11, 12, 13)
WALL_SECONDS = 900
FILE_BYTES = base.FILE_CAP


def folder(name):
    return RUNS / f"global_static_{name}"


def unit(name):
    return f"stage-global-static-{name.replace('_', '-')}"


def authorization(name):
    return DOC / f"{name.upper()}_AUTHORIZATION.json"


def read(path):
    return base.service.read(path)


def sha(path):
    return base.service.file_sha(path)


def check_resources(cpus):
    resources = base.resources.resource_isolation
    state = resources.snapshot()
    cores = {resources.Phase.physical_core(cpu) for cpu in cpus}
    conflicts = [
        {"pid": row["pid"], "overlapping_cpus": overlap}
        for row, allowed in [
            *((p, p["allowed_cpus"]) for p in state["phase_snapshot"]["phase_process_metadata_only"]),
            *((p, p["physical_overlap_cpus"]) for p in state["other_compute_metadata"]),
        ]
        if (overlap := [cpu for cpu in allowed if resources.Phase.physical_core(cpu) in cores])
    ]
    if conflicts:
        raise RuntimeError(f"PHYSICAL_CORE_OVERLAP {conflicts}")


def consumed_attempts():
    observed = {}
    for run in sorted(RUNS.glob("global_static_*")):
        if not run.is_dir():
            continue
        for path in sorted(run.glob("ATTEMPT_*.json")):
            row = read(path)
            assert row["id"] not in observed, row["id"]
            observed[row["id"]] = path
    return observed


def register(name, cohort, first, count, cpu_list):
    panel = read(ROSTER)
    run = folder(name)
    assert not run.exists() and not authorization(name).exists()
    cpus = tuple(int(cpu) for cpu in cpu_list.split(","))
    assert cpus and len(set(cpus)) == len(cpus) and set(cpus) <= set(CPUS)
    check_resources((*cpus, 14, 15))
    attempts = consumed_attempts()
    candidates = [
        row for row in panel["tasks"]
        if (row["cohort"].startswith("fullfield_") if cohort == "t502" else row["cohort"] == cohort)
        and not row["T786"] and row["id"] not in attempts
    ]
    rows = candidates[first:first + count]
    assert len(rows) == count and 0 < count <= 54
    inputs = dict(read(base.AUTH)["input_sha256"])
    inputs.update({str(p.relative_to(ROOT)): sha(p) for p in
                   (ENTRY, base.ENTRY, base.AUTH, ROSTER, DOC / "CONTINUATION.md")})
    steps = dict.fromkeys(cpus, 0)
    assignments = {cpu: [] for cpu in cpus}
    for index, row in sorted(enumerate(rows), key=lambda p: (-p[1]["step_cap"], p[0])):
        snapshot = Path(row["job"]["exact_snapshot"])
        inputs[str(snapshot.relative_to(ROOT))] = sha(snapshot)
        cpu = min(cpus, key=steps.get)
        steps[cpu] += row["step_cap"]
        assignments[cpu].append(index)
    cfg = dict(name=name, cohort=cohort, unit=unit(name), assignment=assignments,
               row_ids=[r["id"] for r in rows], model=panel["policy"], max_native=count,
               max_reset_checks=count, max_physics=sum(steps.values()), wall_seconds=WALL_SECONDS,
               own_bytes=count * (FILE_BYTES + max(r["step_cap"] for r in rows)) + 8 * 2**20,
               inputs=inputs, optimizer_updates=0)
    if cohort == "t502":
        charged = sum(p.stat().st_size for p in base.RUN.glob("STEPS_*.u8"))
        assert count == 15 and cfg["max_physics"] + charged <= 1_228_285
        cfg["earlier_charged_physics"] = charged
    base.write(authorization(name), cfg)


def load_plan(name):
    cfg = read(authorization(name))
    by_id = {row["id"]: row for row in read(ROSTER)["tasks"]}
    rows = [by_id[name] for name in cfg["row_ids"]]
    bins = {int(cpu): values for cpu, values in cfg["assignment"].items()}
    return cfg, rows, bins


def load_frozen(C, L, expected_hash):
    saved = L.torch.load(C.RUNS / "t786_ppo_retention_baseline/after_batch_4.pt",
                         map_location="cpu", weights_only=True)
    assert saved["policy_hash"] == expected_hash
    return saved["adapters"]


def reset_contract(row):
    original = row["original_global_reset"]
    return original["reset"] if original else row["job"].get("initial_contract")


def worker(name, cpu, end):
    cfg, rows, bins = load_plan(name)
    run = folder(name)
    assigned = bins[cpu]
    with ExitStack() as stack:
        extra_lock = base.affinity.lock_affinity(cpu) if cpu in (12, 13) else None
        C, L, N, lock = base.bind_library(stack, cpu)
        C.DOC = C.OUT = run
        C.SLOT = FILE_BYTES
        C.requests = lambda: [(row["id"], None) for row in rows]
        weights = load_frozen(C, L, cfg["model"])
        native_config = base.frozen_native_setup.install(None)
        N.start(cpu - 8, end)
        session_type = N.worker["owner"].Session
        observed_resets = {}
        ledger = None
        current = None

        def open_session(job, native, create, witness, guard, charge, actor):
            def check(physical=False):
                if (run / "STOP").exists() or os.sched_getaffinity(0) != {cpu}:
                    raise InterruptedError("Stage stop or affinity failure")
                guard(physical=physical)

            def charge_step():
                if ledger is not None:
                    ledger.write(b"\x01")
                charge()

            session = session_type(job, native, create, witness, check, charge_step, actor)
            try:
                actual = reset_values(session.packet(), session.initial, session.scene, session.goal)
                expected = reset_contract(rows[current])
                if expected is not None:
                    assert actual == expected
                assert actual == observed_resets.setdefault(current, actual)
                assert actor.phash() == cfg["model"]
            except BaseException:
                session.close()
                raise
            return session

        try:
            with patch.object(N.worker["owner"], "Session", open_session):
                for current in assigned:
                    assert N.collect(current, weights, cancel=True) == "ZERO_STEP_PASS"
                base.write(run / f"READY_{cpu}.json", dict(
                    pid=os.getpid(), startticks=base.service.startticks(os.getpid()), cpu=cpu,
                    resets=observed_resets, steps=0, affinity_filter=lock or extra_lock,
                    native_config=native_config))
                while not (run / "GO.json").exists():
                    if (run / "STOP").exists() or time.time() >= end:
                        raise InterruptedError("Admission ended")
                    time.sleep(.1)
                for current in assigned:
                    check_resources((*bins, 14, 15))
                    base.write(run / f"ATTEMPT_{current:02d}.json", dict(
                        id=rows[current]["id"], cpu=cpu, reset=observed_resets[current], policy=cfg["model"]))
                    ledger_path = run / f"STEPS_{current:02d}.u8"
                    with ledger_path.open("xb", buffering=0) as ledger:
                        steps = N.collect(current, weights)
                    ledger = None
                    assert ledger_path.stat().st_size == steps
                    raw = run / f"episode_{current:02d}.npz"
                    base.write(run / f"DONE_{current:02d}.json", dict(
                        id=rows[current]["id"], steps=steps, sha256=sha(raw)))
        finally:
            N.close()


def audit(name):
    import numpy as np
    cfg, rows, bins = load_plan(name)
    run = folder(name)
    resets = {}
    for cpu, assigned in bins.items():
        ready = read(run / f"READY_{cpu}.json")
        assert ready["cpu"] == cpu and ready["steps"] == 0
        assert set(map(int, ready["resets"])) == set(assigned)
        resets.update({int(i): row for i, row in ready["resets"].items()})
    reviewed = []
    with ExitStack() as stack:
        C, L, _, _ = base.bind_library(stack, 15)
        actor = L.make_actor()
        L.set_adapters(actor, load_frozen(C, L, cfg["model"]))
        assert actor.phash() == cfg["model"]
        for i, row in enumerate(rows):
            check_resources((*bins, 14, 15))
            path = run / f"episode_{i:02d}.npz"
            done = read(run / f"DONE_{i:02d}.json")
            attempt = read(run / f"ATTEMPT_{i:02d}.json")
            assert done["id"] == attempt["id"] == row["id"] and sha(path) == done["sha256"]
            with np.load(path, allow_pickle=False) as raw:
                assert raw["task"].item() == row["id"] and raw["policy"].item() == cfg["model"]
                assert raw["seed"].item() == -1
                packets, commands, counts = raw["states"], raw["actions"], raw["counts"]
                assert packets.shape == (len(counts), 120) and packets.dtype == np.float32
                assert np.array_equal(packets[1:, 117:119], commands[:-1]) and not packets[0, 117:119].any()
                assert 0 < len(counts) <= math.ceil(row["step_cap"] / 100)
                assert counts.min() > 0 and counts.max() <= 100
                steps = int(counts.sum())
                ledger = (run / f"STEPS_{i:02d}.u8").read_bytes()
                assert steps <= row["step_cap"] and ledger == b"\x01" * steps and steps == done["steps"]
                reset = reset_values(packets[0], raw["initial"], raw["scene"].item(), raw["goal"])
                assert reset == attempt["reset"] == resets[i]
                expected = reset_contract(row)
                assert expected is None or reset == expected
                assert np.array_equal(commands, raw["raw"].clip(-1, 1).astype(np.float32))
                assert np.array_equal(raw["raw"], raw["location"])
                assert raw["hold_sha256"].shape == (len(counts), 32)
                assert raw["initial"].shape == raw["final"].shape == (203,)
                assert np.isfinite(raw["max_abs_xy"]).all()
                with L.torch.no_grad():
                    hidden = None
                    for packet, want in zip(L.torch.from_numpy(packets), raw["location"], strict=True):
                        normalized = actor.normalized(packet[None])
                        encoded, hidden = actor.core(actor.encoder(normalized)[None], hidden)
                        assert np.array_equal(actor.location(encoded[0], normalized)[0].numpy(), want)
                terminal = outcome(raw["flags"], np.vstack((raw["poses"], raw["last_pose"])), False)
                event = "boundary" if float(raw["max_abs_xy"].max()) > 7. else terminal
                distance = float(np.linalg.norm(raw["last_pose"][:2] - raw["goal"]))
                if terminal == "arrival":
                    assert distance <= .2
                if terminal == "timeout":
                    assert steps == row["step_cap"]
                reviewed.append(dict(id=row["id"], outcome=event, native_terminal=terminal,
                                     steps=steps, remaining_m=distance, reset=reset,
                                     archived_reset_matched=expected is not None,
                                     source=str(path.relative_to(ROOT)), sha256=done["sha256"]))
    assert len(reviewed) == cfg["max_native"]
    total_steps = sum(r["steps"] for r in reviewed)
    assert total_steps <= cfg["max_physics"]
    base.write(run / "AUDIT.json", dict(state="AUDIT_PASS", new_physics=total_steps,
               outcomes=dict(Counter(r["outcome"] for r in reviewed)), rows=reviewed, optimizer_updates=0))


def supervise(name):
    cfg, rows, bins = load_plan(name)
    run = folder(name)
    with (RUNS / ".stage_writer.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert os.sched_getaffinity(0) == {14}
        for path, digest in cfg["inputs"].items():
            assert sha(ROOT / path) == digest, path
        assert set(cfg["row_ids"]).isdisjoint(consumed_attempts())
        assert shutil.disk_usage(ROOT).free > 40 * 2**30
        used = int(subprocess.check_output(["du", "-sb", str(RUNS.parent)]).split()[0])
        assert used + cfg["own_bytes"] + 128 * 2**20 < int(9.95 * 2**30)
        check_resources((*bins, 14, 15))
        run.mkdir()
        resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_BYTES, FILE_BYTES))
        deadline = time.monotonic() + WALL_SECONDS
        native_stop = time.time() + WALL_SECONDS - 120
        inputs = {}
        for row in rows:
            job = dict(row["job"])
            if (reset := reset_contract(row)) is not None:
                job["initial_contract"] = reset
            inputs[row["id"]] = {"job": job}
        base.write(run / "INPUT_CONTRACT.json", {"tasks": inputs})
        children = {}
        status = dict(state="ZERO_PHYSICS_RESET_CHECKS", workers={}, supervisor=os.getpid(),
                      startticks=base.service.startticks(os.getpid()), max_native=len(rows),
                      max_physics=cfg["max_physics"])

        def save():
            status["native_attempts"] = len(list(run.glob("ATTEMPT_*.json")))
            status["steps_recorded"] = sum(p.stat().st_size for p in run.glob("STEPS_*.u8"))
            status["completed"] = len(list(run.glob("DONE_*.json")))
            base.write(run / "PROGRESS.json", status)

        def check():
            check_resources((*bins, 14, 15))
            assert time.monotonic() < deadline
            assert sum(p.stat().st_size for p in run.rglob("*") if p.is_file()) <= cfg["own_bytes"]
            for cpu, child in children.items():
                state = child.poll()
                if state is None:
                    try:
                        identity = base.affinity.identity(child.pid, cpu, cfg["unit"])
                    except (FileNotFoundError, ProcessLookupError):
                        if child.poll() is not None:
                            continue
                        raise
                    assert identity["startticks"] == status["workers"][str(cpu)]["startticks"]
                elif state:
                    raise RuntimeError(f"CPU {cpu} exited with {state}")

        def start(cpu, mode, *extra):
            with (run / f"cpu_{cpu}.log").open("xb") as log:
                args = ["taskset", "-c", str(cpu), sys.executable, "-B", str(ENTRY), mode, name, *extra]
                child = subprocess.Popen(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            children[cpu] = child
            status["workers"][str(cpu)] = dict(pid=child.pid, startticks=base.service.startticks(child.pid))

        try:
            for cpu in bins:
                start(cpu, "worker", str(cpu), str(native_stop))
            save()
            while not all((run / f"READY_{cpu}.json").exists() for cpu in bins):
                check()
                time.sleep(.25)
            for cpu, assigned in bins.items():
                ready = read(run / f"READY_{cpu}.json")
                assert set(map(int, ready["resets"])) == set(assigned) and ready["steps"] == 0
                assert ready["pid"] == children[cpu].pid
                assert ready["startticks"] == status["workers"][str(cpu)]["startticks"]
            check()
            base.write(run / "GO.json", dict(epoch=time.time(), tasks=cfg["row_ids"]))
            status["state"] = "NATIVE_RUNNING"
            while any(child.poll() is None for child in children.values()):
                check()
                save()
                time.sleep(.25)
            check()
            assert len(list(run.glob("DONE_*.json"))) == len(rows)
            status["state"] = "INDEPENDENT_AUDIT"
            start(15, "audit")
            save()
            while children[15].poll() is None:
                check()
                time.sleep(.25)
            check()
            assert read(run / "AUDIT.json")["state"] == "AUDIT_PASS"
            status["state"] = "COMPLETE"
        except BaseException:
            (run / "STOP").touch()
            status.update(state="INCOMPLETE", error=traceback.format_exc())
        finally:
            for child in children.values():
                if child.poll() is None:
                    child.terminate()
            for child in children.values():
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            save()
        return int(status["state"] != "COMPLETE")


def stop(_signum, _frame):
    raise InterruptedError("Stage stop signal")


if __name__ == "__main__":
    mode, name, *args = sys.argv[1:]
    signal.signal(signal.SIGTERM, stop)
    if mode == "register":
        cohort, first, count, cores = args
        register(name, cohort, int(first), int(count), cores)
    elif mode == "worker":
        worker(name, int(args[0]), float(args[1]))
    elif mode == "audit":
        audit(name)
    else:
        assert mode == "supervise"
        sys.exit(supervise(name))
