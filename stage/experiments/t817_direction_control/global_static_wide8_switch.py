"""Run a short batch of untouched wide-field 8 m tasks with movable Stage CPU leases."""

from contextlib import ExitStack
import fcntl
import mmap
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

import global_static_completion as fixed

ENTRY = Path(__file__).resolve()
PROTOCOL = fixed.DOC / "WIDE8_SWITCH_PROTOCOL.md"
STAGE_CPUS = tuple(range(8, 16))
PAUSED = 255
MAX_BATCH = 5
MAX_PAUSE_SECONDS = 120


def resource_sample():
    isolation = fixed.base.resources.resource_isolation
    snapshot = isolation.snapshot()
    detected = {}
    for group, key in ((snapshot["phase_snapshot"]["phase_process_metadata_only"], "stage_physical_overlap"),
                       (snapshot["other_compute_metadata"], "physical_overlap_cpus")):
        for row in group:
            if row[key]:
                detected[row["pid"]] = row[key]
    occupied = {isolation.Phase.physical_core(cpu) for mask in detected.values() for cpu in mask}
    free = {cpu for cpu in STAGE_CPUS if isolation.Phase.physical_core(cpu) not in occupied}
    return free, detected


def verify_inputs(cfg):
    for path, digest in cfg["inputs"].items():
        assert fixed.sha(fixed.ROOT / path) == digest, path


def register(name, count):
    assert name.startswith("panel_8m_switch_") and 0 < count <= MAX_BATCH
    path = fixed.authorization(name)
    assert not path.exists() and not fixed.folder(name).exists()
    free, _ = resource_sample()
    assert len(free) >= count + 1, "not enough isolated CPU roles"
    panel = fixed.read(fixed.ROSTER)
    observed = fixed.consumed_attempts()
    candidates = [r for r in panel["tasks"] if r["cohort"] == "8" and not r["T786"] and r["id"] not in observed]
    rows = candidates[:count]
    assert len(rows) == count
    inputs = dict(fixed.read(fixed.base.AUTH)["input_sha256"])
    deps = [ENTRY, fixed.ENTRY, fixed.ROSTER, fixed.base.ENTRY, fixed.base.AUTH, PROTOCOL,
            Path(fixed.base.resources.resource_isolation.Phase.__file__)]
    deps.extend(Path(row["job"]["exact_snapshot"]) for row in rows)
    inputs.update({str(p.relative_to(fixed.ROOT)): fixed.sha(p) for p in deps})
    limit = sum(r["step_cap"] for r in rows)
    data = dict(name=name, cohort="8", unit=fixed.unit(name),
                assignment={8 + i: [i] for i in range(count)},
                row_ids=[r["id"] for r in rows], model=panel["policy"], max_native=count,
                max_reset_checks=count, max_physics=limit, wall_seconds=900,
                max_cpu_pause_seconds=MAX_PAUSE_SECONDS, stage_cpus=STAGE_CPUS,
                own_bytes=count * fixed.FILE_BYTES + limit + 8 * 2**20,
                inputs=inputs, optimizer_updates=0)
    fixed.base.write(path, data)


class Lease:
    def __init__(self, path):
        self.file = path.open("rb")
        self.page = mmap.mmap(self.file.fileno(), 1, access=mmap.ACCESS_READ)

    def close(self):
        self.page.close()
        self.file.close()

    def check(self, run):
        while self.page[0] == PAUSED:
            if (run / "STOP").exists():
                raise InterruptedError("Stage stop")
            time.sleep(.02)
        if (run / "STOP").exists() or os.sched_getaffinity(0) != {self.page[0]}:
            raise InterruptedError("Stage CPU lease or stop failed")


def bind(stack, cpu):
    lock = None
    if cpu in (12, 13, 14):
        with patch.object(fixed.base.affinity.pilot, "POSITIONS", STAGE_CPUS):
            lock = fixed.base.affinity.lock_affinity(cpu)
    C, L, N, proof = fixed.base.bind_library(stack, cpu)
    return C, L, N, proof or lock


def worker(name, slot, first_cpu, end):
    cfg, rows, slots = fixed.load_plan(name)
    run = fixed.folder(name)
    i, = slots[slot]
    lease = Lease(run / f"LEASE_{slot}.u8")
    with ExitStack() as stack:
        stack.callback(lease.close)
        lease.check(run)
        C, L, N, proof = bind(stack, first_cpu)
        C.DOC = C.OUT = run
        C.SLOT = fixed.FILE_BYTES
        C.requests = lambda: [(row["id"], None) for row in rows]
        weights = fixed.load_frozen(C, L, cfg["model"])
        native_config = fixed.base.frozen_native_setup.install(None)
        N.start(first_cpu - 8, end)
        owner = N.worker["owner"]
        original_session = owner.Session
        expected = fixed.reset_contract(rows[i])
        observed = None
        ledger = None

        def session(job, native, create, witness, guard, charge, actor):
            def check(physical=False):
                lease.check(run)
                guard(physical=physical)

            def charge_step():
                if ledger is not None:
                    ledger.write(b"\x01")
                charge()

            nonlocal observed
            result = original_session(job, native, create, witness, check, charge_step, actor)
            try:
                actual = fixed.reset_values(result.packet(), result.initial, result.scene, result.goal)
                assert expected is None or actual == expected
                assert observed is None or actual == observed
                assert actor.phash() == cfg["model"]
                observed = actual
            except BaseException:
                result.close()
                raise
            return result

        try:
            with patch.object(owner, "Session", session):
                assert N.collect(i, weights, cancel=True) == "ZERO_STEP_PASS"
                fixed.base.write(run / f"READY_{slot}.json", dict(
                    cpu=slot, initial_physical_cpu=first_cpu, pid=os.getpid(),
                    startticks=fixed.base.service.startticks(os.getpid()), resets={i: observed},
                    steps=0, affinity_filter=proof, native_config=native_config))
                while not (run / "GO.json").exists():
                    lease.check(run)
                    if time.time() >= end:
                        raise TimeoutError("Stage native deadline")
                    time.sleep(.05)
                lease.check(run)
                fixed.base.write(run / f"ATTEMPT_{i:02d}.json", dict(
                    id=rows[i]["id"], cpu=slot, reset=observed, policy=cfg["model"]))
                ledger_path = run / f"STEPS_{i:02d}.u8"
                with ledger_path.open("xb", buffering=0) as ledger:
                    steps = N.collect(i, weights)
                assert ledger_path.stat().st_size == steps
                raw = run / f"episode_{i:02d}.npz"
                fixed.base.write(run / f"DONE_{i:02d}.json", dict(
                    id=rows[i]["id"], steps=steps, sha256=fixed.sha(raw)))
        finally:
            N.close()


def audit(name, first_cpu):
    run = fixed.folder(name)
    lease = Lease(run / "LEASE_audit.u8")
    lease.check(run)
    ordinary_bind = fixed.base.bind_library

    def audit_bind(stack, _):
        lock = None
        if first_cpu in (12, 13, 14):
            with patch.object(fixed.base.affinity.pilot, "POSITIONS", STAGE_CPUS):
                lock = fixed.base.affinity.lock_affinity(first_cpu)
        C, L, N, proof = ordinary_bind(stack, first_cpu)
        return C, L, N, proof or lock

    try:
        with patch.object(fixed.base, "bind_library", audit_bind), \
             patch.object(fixed, "check_resources", lambda _: lease.check(run)):
            fixed.audit(name)
    finally:
        lease.close()


def thread_ids(pid):
    return [int(p.name) for p in Path(f"/proc/{pid}/task").iterdir()]


def checked_mask(pid, cpu):
    return all(os.sched_getaffinity(tid) == {cpu} for tid in thread_ids(pid))


def pause(role):
    child = role["child"]
    if role["cpu"] is None or child.poll() is not None:
        return
    child.send_signal(signal.SIGSTOP)
    deadline = time.monotonic() + 1
    while child.poll() is None:
        event = os.waitid(os.P_PID, child.pid, os.WSTOPPED | os.WNOHANG)
        if event is not None:
            break
        if time.monotonic() >= deadline:
            raise TimeoutError("Stage worker did not stop")
        time.sleep(.002)
    if child.poll() is None:
        role["page"][0] = PAUSED
        role["last_cpu"], role["cpu"] = role["cpu"], None
        role["paused_at"] = time.monotonic()


def resume(role, cpu):
    child = role["child"]
    assert fixed.base.service.startticks(child.pid) == role["startticks"]
    for tid in thread_ids(child.pid):
        os.sched_setaffinity(tid, {cpu})
    assert checked_mask(child.pid, cpu)
    role["page"][0] = cpu
    child.send_signal(signal.SIGCONT)
    role["cpu"] = cpu


def verify_topology(snapshot_function=resource_sample):
    free, _ = snapshot_function()
    assert len(free) and set(free) <= set(STAGE_CPUS)
    return free


def supervise(name):
    cfg, rows, slots = fixed.load_plan(name)
    run = fixed.folder(name)
    with (fixed.RUNS / ".stage_writer.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_inputs(cfg)
        assert set(cfg["row_ids"]).isdisjoint(fixed.consumed_attempts())
        used = int(subprocess.check_output(["du", "-sb", str(fixed.RUNS.parent)]).split()[0])
        assert used + cfg["own_bytes"] + 128 * 2**20 < int(9.95 * 2**30)
        assert shutil.disk_usage(fixed.ROOT).free > 40 * 2**30
        free = verify_topology()
        assert len(free) >= len(rows) + 1, "resource admission"
        supervisor_cpu = 14 if 14 in free else max(free)
        os.sched_setaffinity(0, {supervisor_cpu})
        run.mkdir()
        resource.setrlimit(resource.RLIMIT_FSIZE, (fixed.FILE_BYTES, fixed.FILE_BYTES))
        deadline = time.monotonic() + cfg["wall_seconds"]
        native_stop = time.time() + cfg["wall_seconds"] - 120
        inputs = {}
        for row in rows:
            job = dict(row["job"])
            if (expected := fixed.reset_contract(row)) is not None:
                job["initial_contract"] = expected
            inputs[row["id"]] = {"job": job}
        fixed.base.write(run / "INPUT_CONTRACT.json", {"tasks": inputs})
        roles = {}
        status = dict(state="ZERO_PHYSICS_RESET_CHECKS", workers={}, supervisor=os.getpid(),
                      startticks=fixed.base.service.startticks(os.getpid()), max_native=len(rows),
                      max_physics=cfg["max_physics"], cpu_events=0)

        def log(action, **detail):
            with (run / "CPU_EVENTS.jsonl").open("a") as out:
                import json
                out.write(json.dumps(dict(action=action, epoch=time.time(), **detail)) + "\n")
            status["cpu_events"] += 1

        def save():
            status["native_attempts"] = len(list(run.glob("ATTEMPT_*.json")))
            status["steps_recorded"] = sum(p.stat().st_size for p in run.glob("STEPS_*.u8"))
            status["completed"] = len(list(run.glob("DONE_*.json")))
            status["supervisor_cpu"] = supervisor_cpu
            for key, role in roles.items():
                status["workers"][str(key)] = dict(pid=role["child"].pid, startticks=role["startticks"],
                                                   cpu=role["cpu"])
            fixed.base.write(run / "PROGRESS.json", status)

        def start(key, cpu):
            assert cpu in resource_sample()[0]
            with (run / f"LEASE_{key}.u8").open("x+b") as fd:
                fd.write(bytes([cpu]))
                fd.flush()
                page = mmap.mmap(fd.fileno(), 1)
            mode = ["audit", name, str(cpu)] if key == "audit" else [
                "worker", name, str(key), str(cpu), str(native_stop)]
            with (run / f"role_{key}.log").open("xb") as out:
                child = subprocess.Popen(["taskset", "-c", str(cpu), sys.executable, "-B", str(ENTRY), *mode],
                                         cwd=fixed.ROOT, stdout=out, stderr=subprocess.STDOUT)
            roles[key] = dict(child=child, page=page, cpu=cpu, startticks=fixed.base.service.startticks(child.pid))
            log("start", role=key, cpu=cpu, pid=child.pid)

        def step_resources():
            nonlocal supervisor_cpu
            available, conflicts = resource_sample()
            live = {}
            for key, role in roles.items():
                code = role["child"].poll()
                if code is None:
                    live[key] = role
                elif code:
                    raise RuntimeError(f"Stage role {key} exited {code}")
            for key, role in live.items():
                if role["cpu"] is not None and role["cpu"] not in available:
                    previous = role["cpu"]
                    pause(role)
                    log("pause", role=key, cpu=previous, conflicts=conflicts)
            if available and supervisor_cpu not in available:
                used_cpus = {r["cpu"] for r in live.values()}
                next_cpu = max(available - used_cpus, default=None)
                if next_cpu is None:
                    key, role = next((key, r) for key, r in live.items() if r["cpu"] in available)
                    next_cpu = role["cpu"]
                    pause(role)
                    log("pause", role=key, cpu=next_cpu, reason="supervisor relocation")
                os.sched_setaffinity(0, {next_cpu})
                log("move_supervisor", previous=supervisor_cpu, cpu=next_cpu, conflicts=conflicts)
                supervisor_cpu = next_cpu
            reserved = {supervisor_cpu, *(role["cpu"] for role in live.values())}
            candidates = iter(sorted(available - reserved))
            for key, role in live.items():
                if role["cpu"] is None and role["child"].poll() is None:
                    assert time.monotonic() - role["paused_at"] <= cfg["max_cpu_pause_seconds"], (
                        "no isolated Stage core within pause limit", conflicts)
                    cpu = next(candidates, None)
                    if cpu is not None and cpu in resource_sample()[0]:
                        resume(role, cpu)
                        log("resume", role=key, previous=role["last_cpu"], cpu=cpu, conflicts=conflicts)
            for role in live.values():
                if role["cpu"] is not None and role["child"].poll() is None:
                    try:
                        assert checked_mask(role["child"].pid, role["cpu"])
                    except (FileNotFoundError, ProcessLookupError):
                        if role["child"].poll() is None:
                            raise
            assert time.monotonic() < deadline, "Stage block deadline"
            return available - {supervisor_cpu}

        try:
            placement = sorted(free - {supervisor_cpu})
            for key, cpu in zip(slots, placement, strict=False):
                start(key, cpu)
            assert len(roles) == len(rows)
            while not all((run / f"READY_{key}.json").exists() for key in slots):
                step_resources()
                save()
                time.sleep(.08)
            for key, indices in slots.items():
                ready = fixed.read(run / f"READY_{key}.json")
                assert ready["steps"] == 0 and set(map(int, ready["resets"])) == set(indices)
                assert (ready["pid"], ready["startticks"]) == (roles[key]["child"].pid, roles[key]["startticks"])
            step_resources()
            fixed.base.write(run / "GO.json", dict(epoch=time.time(), tasks=cfg["row_ids"]))
            status["state"] = "NATIVE_RUNNING"
            while any(role["child"].poll() is None for role in roles.values()):
                step_resources()
                save()
                time.sleep(.08)
            step_resources()
            assert len(list(run.glob("DONE_*.json"))) == len(rows)
            status["state"] = "INDEPENDENT_AUDIT"
            while not (available := step_resources()):
                time.sleep(.08)
            start("audit", 15 if 15 in available else max(available))
            while roles["audit"]["child"].poll() is None:
                step_resources()
                save()
                time.sleep(.08)
            step_resources()
            assert fixed.read(run / "AUDIT.json")["state"] == "AUDIT_PASS"
            status["state"] = "COMPLETE"
        except BaseException:
            (run / "STOP").touch()
            status.update(state="INCOMPLETE", error=traceback.format_exc())
        finally:
            for role in roles.values():
                child = role["child"]
                if child.poll() is None:
                    if role["cpu"] is None:
                        child.kill()
                    else:
                        child.terminate()
            for role in roles.values():
                child = role["child"]
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                role["page"].close()
            save()
        return int(status["state"] != "COMPLETE")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, fixed.stop)
    mode, name, *args = sys.argv[1:]
    if mode == "register":
        register(name, int(args[0]))
    elif mode == "worker":
        worker(name, int(args[0]), int(args[1]), float(args[2]))
    elif mode == "audit":
        audit(name, int(args[0]))
    else:
        assert mode == "supervise"
        sys.exit(supervise(name))
