"""Run the same Stage PPO design with inherited, kernel-enforced worker affinity."""

from contextlib import contextmanager
import ctypes
import ctypes.util
import errno
import os
from pathlib import Path
import signal
import sys
import threading
import time
from unittest.mock import patch

import safety_ppo_paired_pilot as pilot


ENTRY = Path(__file__).resolve()
NAME = "safety_ppo_pinned_worker_recovery"
UNIT = "stage-safety-ppo-pinned-worker-recovery"
DOC = pilot.DOC_BASE / NAME
RUN = pilot.RUN_BASE / NAME
PREP = RUN.with_name(NAME + "_preflight")
REPAIR = pilot.DOC_BASE / "SAFETY_PPO_PINNED_WORKER_RECOVERY.md"
OLD_DOC, OLD_RUN, OLD_PREP, OLD_ENTRY = pilot.DOC, pilot.RUN, pilot.PREP, pilot.ENTRY
RESOURCE_STOP = PREP.with_name(PREP.name + "_resource_wait")
LEGACY_PREPARE = pilot.prepare_logic
LEGACY_PREFLIGHT = pilot.run_preflight
LEGACY_CONFIG = pilot.config
LEGACY_GUARD = pilot.command_guard


def cpu_masks(pid):
    threads = {}
    for path in (Path("/proc") / str(pid) / "task").iterdir():
        tid = int(path.name)
        try:
            threads[tid] = sorted(os.sched_getaffinity(tid))
        except ProcessLookupError:
            # Threads that exited during the sample cannot continue computing.
            continue
    return threads


def identity(pid, cpu, unit):
    threads = cpu_masks(pid)
    cgroup = (Path("/proc") / str(pid) / "cgroup").read_text().strip()
    pilot.require("/stageovernight.slice/" in cgroup and cgroup.endswith(f"/{unit}.service"), cgroup)
    pilot.require(pid in threads and all(mask == [cpu] for mask in threads.values()),
                  f"CPU affinity failed: pid={pid}, expected={cpu}, threads={threads}")
    ticks = pilot.service.startticks(pid)
    pilot.require(ticks is not None, f"missing startticks for {pid}")
    return dict(pid=pid, startticks=ticks, cpu=cpu, tids=sorted(threads),
                thread_masks=threads, cgroup=cgroup)


def lock_affinity(cpu):
    """Deny sched_setaffinity in this worker and its future threads."""
    pilot.require(cpu in pilot.POSITIONS and cpu_masks(os.getpid()) == {os.getpid(): [cpu]},
                  "worker must be pinned and single-threaded before the filter")
    library_path = ctypes.util.find_library("seccomp")
    pilot.require(library_path is not None, "libseccomp unavailable")
    lib = ctypes.CDLL(library_path, use_errno=True)
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.restype = None
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int,
                                          ctypes.c_uint, ctypes.c_void_p]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    allow, return_errno = 0x7fff0000, 0x00050000
    syscall = lib.seccomp_syscall_resolve_name(b"sched_setaffinity")
    pilot.require(syscall >= 0, "sched_setaffinity syscall resolution")
    program = lib.seccomp_init(allow)
    pilot.require(program, "seccomp context")
    try:
        code = lib.seccomp_rule_add_array(program, return_errno | errno.EPERM, syscall, 0, None)
        pilot.require(code == 0, f"seccomp affinity rule: {code}")
        code = lib.seccomp_load(program)
        pilot.require(code == 0, f"seccomp install: {code}")
    finally:
        lib.seccomp_release(program)

    libc = ctypes.CDLL(None, use_errno=True)
    libc.sched_setaffinity.argtypes = [ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p]
    # Probe a different Stage core. This also exercises the libc syscall path.
    target = 9 if cpu == 8 else 8
    mask = (ctypes.c_ulong * 16)()
    mask[0] = 1 << target

    def probe():
        ctypes.set_errno(0)
        result = libc.sched_setaffinity(0, ctypes.sizeof(mask), ctypes.byref(mask))
        return dict(tid=threading.get_native_id(), result=result, errno=ctypes.get_errno(),
                    affinity=sorted(os.sched_getaffinity(0)))

    probes = [probe()]
    child = threading.Thread(target=lambda: probes.append(probe()))
    child.start()
    child.join()
    pilot.require(len(probes) == 2 and all(row["result"] == -1 and row["errno"] == errno.EPERM
                                           and row["affinity"] == [cpu] for row in probes),
                  f"affinity filter probe failed: {probes}")
    return dict(cpu=cpu, attempted_cpu=target, probes=probes, syscall=syscall, library=library_path)


def worker(cpu, work, unit, preflight):
    def prepare(stack, assigned, mode):
        proof = lock_affinity(assigned)

        def confirm(pid, requested):
            pilot.require(pid in (0, os.getpid()) and set(requested) == {assigned}
                          and os.sched_getaffinity(0) == {assigned}, "legacy affinity confirmation")

        stack.enter_context(patch.object(os, "sched_setaffinity", confirm))
        pilot.write(work / f"AFFINITY_{assigned}.json", proof)
        return LEGACY_PREPARE(stack, assigned, mode)

    with patch.object(pilot, "prepare_logic", prepare):
        pilot.worker(cpu, work, unit, preflight)


def command_guard(work, cpu, startticks, deadline, allows_physics):
    original = LEGACY_GUARD(work, cpu, startticks, deadline, allows_physics)

    def guard(physical=False):
        original(physical=physical)
        if physical:
            actual = os.sched_getaffinity(0)
            pilot.require(actual == {cpu}, f"native worker {os.getpid()} expected {cpu}, got {sorted(actual)}")

    return guard


def config():
    old = pilot.read(OLD_DOC / "LOCAL_CLOSURE.json")
    pilot.require((old["native_attempts"], old["native_physics_steps"],
                   old["actor_updates"], old["value_updates"]) == (4, 179, 0, 0),
                  "previous work ledger")
    return dict(LEGACY_CONFIG(), scope="one fixed-seed affinity recovery",
                previous_attempts=4, previous_physics=179,
                cumulative_attempts_max=4 + pilot.MAX_ATTEMPTS,
                cumulative_physics_max=179 + pilot.MAX_STEPS)


def preflight(fleet, auth, stop):
    # The inherited checks also bind the immutable older recovery receipts.
    with patch.object(pilot, "PREP", OLD_PREP):
        result = LEGACY_PREFLIGHT(fleet, auth, stop)
    filters = {cpu: pilot.read(PREP / f"AFFINITY_{cpu}.json") for cpu in pilot.POSITIONS}
    pilot.require(all(row["cpu"] == cpu and len(row["probes"]) == 2 for cpu, row in filters.items()),
                  "all worker filter receipts")
    pinned = (OLD_ENTRY, OLD_DOC / "AUTHORIZATION.json", OLD_DOC / "LOCAL_CLOSURE.json",
              OLD_PREP / "RESULT.json", OLD_RUN / "RESULT.json", REPAIR)
    if RESOURCE_STOP.exists():
        result_file = RESOURCE_STOP / "RESULT.json"
        previous = pilot.read(result_file)
        pilot.require(previous["state"] == "FAILED" and "worker_identities" not in previous
                      and "No continuously isolated 30-second resource window" in previous["error"],
                      "previous resource stop occurred before worker launch")
        pinned += (result_file,)
    result["inputs_sha256"].update({str(path.relative_to(pilot.ROOT)): pilot.sha(path) for path in pinned})
    pilot.verify_pins(result["inputs_sha256"])
    return dict(result, affinity_filters=filters, previous_attempts=4, previous_physics=179)


def archive():
    import fcntl
    import supervise_model_validation as resources
    import three_arm_backup as backup

    assert os.sched_getaffinity(0) == {14}
    started = time.time()
    with (pilot.RUN_BASE / "dinner_model.lock").open("r+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        contract = pilot.contract()
        result = pilot.read(RUN / "RESULT.json")
        assert pilot.service.properties(contract["unit"], ("MainPID",))["MainPID"] == "0"
        for row in [result["supervisor"], *result.get("worker_identities", {}).values()]:
            assert pilot.service.startticks(row["pid"]) != row["startticks"]
        resources.wait_for_clear_cores(started + contract["transport_admission_limit_s"])
        deadline = time.time() + contract["transport_limit_s"]
        paths = [ENTRY, OLD_ENTRY, REPAIR, pilot.DRAFT, DOC / "AUTHORIZATION.json",
                 ENTRY.with_name("safety_ppo_paired_pilot_audit.py"),
                 ENTRY.with_name("safety_ppo_zero_physics_preflight.py")]
        for folder in (RUN, PREP, RESOURCE_STOP):
            paths.extend(path for path in folder.rglob("*") if path.is_file())
        request = backup.sync.request

        def guarded_request(*args, **kwargs):
            if any(resources.overlapping_pids().values()):
                resources.wait_for_clear_cores(deadline)
            return request(*args, **kwargs)

        with patch.object(backup.sync, "request", guarded_request):
            receipt = backup.archive(NAME.replace("_", "-"), DOC, paths, pilot.LIMIT, deadline)
        assert backup.inventory(paths, pilot.LIMIT) == pilot.read(DOC / "RESTORE_INDEX.json")["members"]
        print(receipt["state"], receipt["members"], receipt["original_bytes"], flush=True)


@contextmanager
def bindings():
    with patch.multiple(pilot, DOC=DOC, RUN=RUN, PREP=PREP, ENTRY=ENTRY, UNIT=UNIT, identity=identity,
                        command_guard=command_guard, config=config, run_preflight=preflight):
        yield


def interrupted(signum, frame):
    raise InterruptedError(f"Stage service received signal {signum}")


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    with bindings():
        if mode == "worker":
            cpu, work, unit, is_preflight = args
            worker(int(cpu), Path(work), unit, bool(int(is_preflight)))
        elif mode == "register":
            pilot.register()
        elif mode == "archive":
            archive()
        elif mode in ("preflight", "native"):
            signal.signal(signal.SIGTERM, interrupted)
            sys.exit(pilot.supervise(mode == "preflight"))
        else:
            raise SystemExit("Use preflight, register, native, or archive")
