"""Fill the 19 exact T502 evaluation gaps with frozen T786."""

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

import memory_weighted_southwest_apron_driver as service
import safety_ppo_pinned_worker_recovery as affinity
import supervise_model_validation as resources

import frozen_native_setup


ROOT = service.ROOT
ENTRY = Path(__file__).resolve()
DOC = ROOT / "stage/docs/day_20261206/global_static_fixed_panel"
PRIOR_RUN = ROOT / "stage/runs/t817_direction_control/global_static_t502_frozen"
RUN = PRIOR_RUN.with_name(PRIOR_RUN.name + "_recovery")
MANIFEST = DOC / "FIXED_PANEL.json"
AUTH = DOC / "T502_RECOVERY_AUTHORIZATION.json"
PRIOR_AUTH = DOC / "T502_AUTHORIZATION.json"
RUNTIME_LOCK = ROOT / "stage/docs/closeout_20261202/cfs_closed_loop/DEPENDENCY_DIAGNOSIS.json"
UNIT = "stage-global-static-t502-frozen-recovery.service"
CPUS = (8, 9, 10, 11)
FILE_CAP, TOTAL_BYTES = 768 * 1024, 24 * 2**20


def write(path, data):
    temp = path.with_suffix(".new")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def configuration():
    panel = service.read(MANIFEST)
    rows = [r for r in panel["tasks"] if r["original_global_reset"] and not r["T786"]]
    assert len(rows) == 19 and sum(r["step_cap"] for r in rows) == 1_228_285
    # Place the longest cases first, then choose the smallest allocated worker.
    bins = {cpu: [] for cpu in CPUS}
    charges = dict.fromkeys(CPUS, 0)
    for n, row in sorted(enumerate(rows), key=lambda item: (-item[1]["step_cap"], item[0])):
        cpu = min(CPUS, key=charges.get)
        bins[cpu].append(n)
        charges[cpu] += row["step_cap"]
    return panel, rows, bins, charges


def contract():
    panel, rows, bins, charges = configuration()
    prior = service.read(PRIOR_RUN / "PROGRESS.json")
    assert (prior["state"], prior["native_attempts"], prior["steps_recorded"], prior["completed"]) == (
        "INCOMPLETE", 0, 0, 0)
    assert not any(PRIOR_RUN.glob("ATTEMPT_*.json")) and not (PRIOR_RUN / "GO.json").exists()
    assert service.startticks(prior["supervisor"]) != prior["startticks"]
    assert all(service.startticks(w["pid"]) != w["startticks"] for w in prior["workers"].values())
    prior_entry = ENTRY.with_name("global_static_t502_frozen.py")
    assert service.file_sha(prior_entry) == service.read(PRIOR_AUTH)["entry_sha256"]
    inputs = dict(panel["inputs_sha256"], **service.read(RUNTIME_LOCK)["runtime_hashes"])
    dependencies = [prior_entry, PRIOR_AUTH, RUNTIME_LOCK, Path(frozen_native_setup.__file__),
                    Path(affinity.__file__), Path(resources.__file__), Path(resources.resource_isolation.__file__),
                    DOC / "PROTOCOL.md"]
    dependencies.extend(path for path in PRIOR_RUN.rglob("*") if path.is_file())
    for directory in ("t786_ppo_retention_baseline", "t665_remaining_verification",
                      "t651_canonical_outcome_pg", "t650_reset_contract_repair", "t477_wide8_recovery"):
        dependencies.extend((ROOT / "stage/experiments" / directory).glob("*.py"))
    for row in rows:
        for key in ("exact_snapshot", "scene_source"):
            if row["job"].get(key):
                dependencies.append(Path(row["job"][key]))
    inputs.update({str(path.relative_to(ROOT)): service.file_sha(path) for path in dependencies})
    return dict(unit=UNIT, model=panel["policy"], panel_sha256=service.file_sha(MANIFEST),
                entry_sha256=service.file_sha(ENTRY), input_sha256=inputs,
                cpu_slots=bins, planned_max_steps_by_cpu=charges, max_native=19, max_reset_checks=19,
                max_physics=1_228_285, output_limit=TOTAL_BYTES, per_record=FILE_CAP,
                max_wall_seconds=900, zero_model_updates=True,
                scope="T502 first, missing original static tasks only")


def verify_contract():
    expected = contract()
    assert service.read(AUTH) == json.loads(json.dumps(expected))
    for name, digest in expected["input_sha256"].items():
        path = ROOT / name
        assert path.resolve().is_relative_to(ROOT) and service.file_sha(path) == digest, name
    return expected


def bind_library(stack, cpu):
    lock = affinity.lock_affinity(cpu) if cpu in (8, 9, 10, 11, 15) else None

    def keep_cpu(pid, requested):
        if pid not in (0, os.getpid()) or not set(requested) <= set(range(8,16)):
            raise RuntimeError("Legacy Stage affinity request out of scope")
        assert os.sched_getaffinity(0) == {cpu}

    stack.enter_context(patch.object(os, "sched_setaffinity", keep_cpu))
    sys.path.insert(0, str(ENTRY.parent.parent / "t786_ppo_retention_baseline"))
    import t786_contract as C
    import t786_learner as L
    import t786_native as N
    import t665_native
    stack.enter_context(patch.object(t665_native.G, "_real_affinity", keep_cpu))
    L.torch.set_num_threads(1)
    return C, L, N, lock


def worker(cpu, end):
    _, rows, bins, _ = configuration()
    assigned = bins[cpu]
    with ExitStack() as stack:
        C,L,N,lock = bind_library(stack, cpu)
        C.DOC = C.OUT = RUN
        C.SLOT = FILE_CAP
        C.requests = lambda: [(r["id"], None) for r in rows]
        saved = L.torch.load(C.RUNS / "t786_ppo_retention_baseline/after_batch_4.pt",
                            map_location="cpu", weights_only=True)
        assert saved["policy_hash"] == service.read(AUTH)["model"]
        weights = saved["adapters"]
        def stop(_signum, _frame):
            raise InterruptedError("Stage stop signal")
        signal.signal(signal.SIGTERM, stop)
        native_config = frozen_native_setup.install(None)
        N.start(cpu - 8, end)
        owner = N.worker["owner"]
        session = owner.Session
        ledger = None

        def open_session(job, native, create, witness, guard, charge, q):
            def check(physical=False):
                if (RUN / "STOP").exists() or os.sched_getaffinity(0) != {cpu}:
                    raise InterruptedError("Stage stop or affinity failure")
                guard(physical=physical)

            def charge_step():
                if ledger is not None:
                    ledger.write(b"\x01")
                charge()

            return session(job, native, create, witness, check, charge_step, q)

        try:
            with patch.object(owner, "Session", open_session):
                for i in assigned:
                    assert N.collect(i, weights, cancel=True) == "ZERO_STEP_PASS"
                write(RUN / f"READY_{cpu}.json", dict(pid=os.getpid(), cpu=cpu,
                      startticks=service.startticks(os.getpid()), tasks=assigned, affinity_filter=lock,
                      reset_checks=len(assigned), native_steps=0, native_config=native_config))
                while not (RUN / "GO.json").is_file():
                    if (RUN / "STOP").exists() or time.time() >= end:
                        raise InterruptedError("Admission ended")
                    time.sleep(.1)
                for i in assigned:
                    resources.check_resources()
                    write(RUN / f"ATTEMPT_{i:02d}.json", dict(id=rows[i]["id"], cpu=cpu,
                          policy=saved["policy_hash"], reset=rows[i]["original_global_reset"]["reset"]))
                    with (RUN / f"STEPS_{i:02d}.u8").open("xb", buffering=0) as ledger:
                        steps = N.collect(i, weights)
                    assert (RUN / f"STEPS_{i:02d}.u8").stat().st_size == steps
        finally:
            N.close()


def audit():
    import numpy as np
    from global_static_fixed_panel import outcome, reset_values

    panel, rows, _, _ = configuration()
    with ExitStack() as stack:
        C,L,_,_ = bind_library(stack, 15)
        actor = L.make_actor()
        saved = L.torch.load(C.RUNS / "t786_ppo_retention_baseline/after_batch_4.pt",
                            map_location="cpu", weights_only=True)
        L.set_adapters(actor, saved["adapters"])
        torch = L.torch
        assert actor.phash() == panel["policy"]
        results = {}
        for i, row in enumerate(rows):
            resources.check_resources()
            path = RUN / f"episode_{i:02d}.npz"
            with np.load(path, allow_pickle=False) as raw:
                assert raw["task"].item() == row["id"] and raw["policy"].item() == panel["policy"]
                assert raw["seed"].item() == -1
                packets, commands, counts = raw["states"], raw["actions"], raw["counts"]
                assert packets.shape == (len(counts), 120) and packets.dtype == np.float32
                assert np.array_equal(packets[1:,117:119], commands[:-1])
                assert not packets[0,117:119].any()
                assert 0 < len(counts) <= math.ceil(row["step_cap"] / 100)
                assert counts.min() > 0 and counts.max() <= 100
                steps = int(counts.sum())
                assert steps <= row["step_cap"] and (RUN / f"STEPS_{i:02d}.u8").read_bytes() == b"\x01"*steps
                reset = reset_values(packets[0], raw["initial"], raw["scene"].item(), raw["goal"])
                assert reset == row["original_global_reset"]["reset"]
                assert np.array_equal(commands, raw["raw"].clip(-1,1).astype(np.float32))
                assert np.array_equal(raw["raw"], raw["location"])
                assert raw["hold_sha256"].shape == (len(counts),32)
                assert raw["initial"].shape == raw["final"].shape == (203,)
                with torch.no_grad():
                    hidden = None
                    for packet, want in zip(torch.from_numpy(packets), raw["location"], strict=True):
                        encoded_input = actor.normalized(packet[None])
                        encoded, hidden = actor.core(actor.encoder(encoded_input)[None],hidden)
                        assert np.array_equal(actor.location(encoded[0], encoded_input)[0].numpy(), want)
                event = outcome(raw["flags"], np.vstack((raw["poses"], raw["last_pose"])), True)
                distance = float(np.linalg.norm(raw["last_pose"][:2]-raw["goal"]))
                if event == "arrival":
                    assert distance <= .2
                if event == "timeout":
                    assert steps == row["step_cap"]
                results[row["id"]] = dict(outcome=event, steps=steps, distance_m=distance,
                                          terminal_flags=raw["flags"][-1].tolist(),
                                          path=str(path.relative_to(ROOT)), sha256=service.file_sha(path))
        assert len(results) == 19
    ordered = [dict(id=row["id"], cohort=row["cohort"], T501=row["T501"],
                    T786=row["T786"] or results[row["id"]])
               for row in panel["tasks"] if row["original_global_reset"]]
    assert len(ordered) == 24
    write(RUN / "AUDIT.json", dict(state="AUDIT_PASS", rows=ordered,
          new_native=19, new_physics=sum(row["steps"] for row in results.values()), optimizer_updates=0))


def supervise():
    with (RUN.parent / ".stage_writer.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert os.sched_getaffinity(0) == {14}
        cfg = verify_contract()
        resources.check_resources()
        stage_bytes = int(subprocess.check_output(["du", "-sb", str(RUN.parents[1])]).split()[0])
        assert stage_bytes + TOTAL_BYTES + 128 * 2**20 < int(9.95 * 2**30)
        assert shutil.disk_usage(ROOT).free > 40 * 2**30
        end = time.time() + 900
        RUN.mkdir()
        panel, rows, _, _ = configuration()
        resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_CAP, FILE_CAP))
        write(RUN / "INPUT_CONTRACT.json", {"tasks": {r["id"]: {
            "job": dict(r["job"], initial_contract=r["original_global_reset"]["reset"])} for r in rows}})
        active = {}
        status = dict(state="ZERO_PHYSICS_RESET_CHECKS", supervisor=os.getpid(),
                      startticks=service.startticks(os.getpid()), workers={}, forecast=cfg["planned_max_steps_by_cpu"])

        def check():
            assert time.time() < end, "Stage wall cap"
            resources.check_resources()
            assert sum(p.stat().st_size for p in RUN.rglob("*") if p.is_file()) <= TOTAL_BYTES
            for cpu, child in active.items():
                if child.poll() is None:
                    identity = affinity.identity(child.pid, cpu, UNIT.removesuffix(".service"))
                    assert identity["startticks"] == status["workers"][str(cpu)]["startticks"]
                elif child.returncode:
                    raise RuntimeError(f"CPU {cpu} exited with {child.returncode}")

        def start(cpu, *args):
            with (RUN / f"cpu_{cpu}.log").open("xb") as out:
                child = subprocess.Popen(["taskset", "-c", str(cpu), sys.executable, "-B", str(ENTRY), *args],
                                         cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
            active[cpu] = child
            status["workers"][str(cpu)] = dict(pid=child.pid, startticks=service.startticks(child.pid))
        try:
            for cpu in CPUS:
                start(cpu, "worker", str(cpu), str(end-100))
            write(RUN / "PROGRESS.json", status)
            while not all((RUN / f"READY_{cpu}.json").exists() for cpu in CPUS):
                check()
                time.sleep(.2)
            assert sum(service.read(RUN / f"READY_{cpu}.json")["reset_checks"] for cpu in CPUS) == 19
            check()
            status["state"] = "NATIVE_RUNNING"
            write(RUN / "GO.json", dict(epoch=time.time(), max_attempts=19))
            while any(p.poll() is None for p in active.values()):
                check()
                status["completed"] = len(list(RUN.glob("episode_*.npz")))
                status["steps_recorded"] = sum(p.stat().st_size for p in RUN.glob("STEPS_*.u8"))
                write(RUN / "PROGRESS.json", status)
                time.sleep(.75)
            check()
            assert len(list(RUN.glob("episode_*.npz"))) == len(rows)
            status["state"] = "INDEPENDENT_AUDIT"
            write(RUN / "PROGRESS.json", status)
            start(15,"audit")
            while active[15].poll() is None:
                check()
                time.sleep(.2)
            check()
            assert service.read(RUN / "AUDIT.json")["new_physics"] <= cfg["max_physics"]
            status["state"] = "COMPLETE"
        except BaseException:
            status.update(state="INCOMPLETE", error=traceback.format_exc())
            (RUN / "STOP").touch()
        finally:
            for child in active.values():
                if child.poll() is None:
                    child.terminate()
            for child in active.values():
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            status["native_attempts"] = len(list(RUN.glob("ATTEMPT_*.json")))
            status["steps_recorded"] = sum(p.stat().st_size for p in RUN.glob("STEPS_*.u8"))
            status["completed"] = len(list(RUN.glob("episode_*.npz")))
            write(RUN / "PROGRESS.json", status)
        return int(status["state"] != "COMPLETE")


def register():
    assert not RUN.exists() and not AUTH.exists()
    resources.check_resources()
    write(AUTH, contract())


if __name__ == "__main__":
    mode,*args = sys.argv[1:]
    if mode == "register":
        register()
    elif mode == "worker":
        worker(int(args[0]),float(args[1]))
    elif mode == "audit":
        audit()
    else:
        assert mode == "supervise"
        def stop(_signum, _frame):
            raise InterruptedError("Stage supervisor stop")
        signal.signal(signal.SIGTERM, stop)
        sys.exit(supervise())
