"""Dispatch one Stage readback offer at a clean physical-core transition."""

import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import memory_weighted_block_readback as prior
import memory_weighted_southwest_apron_driver as driver
import supervise_model_validation as supervisor


def transfer(doc, run, entry):
    auth = driver.read(doc / "AUTHORIZATION.json")
    assert os.sched_getaffinity(0) == {14}
    with (run.parent / "dinner_model.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        used = int(subprocess.check_output(["du", "-sb", str(supervisor.RUNS)]).split()[0])
        assert used + auth["run_bytes_max"] + 128*2**20 < int(9.95*2**30)
        assert shutil.disk_usage(driver.ROOT).free > 40*2**30
        work = run / "timed_readback"
        work.mkdir()
        supervisor.wait_for_clear_cores(time.time() + auth["transport_admission_limit_s"])
        stop = time.time() + auth["transport_limit_s"]

        # The subprocess does the I/O so this process can pause it while observing affinity.
        args = [sys.executable, str(Path(__file__).resolve()), "archive", str(doc), str(run), str(entry), str(stop)]
        with (work / "child.stdout").open("xb") as out, (work / "child.stderr").open("xb") as err:
            child = subprocess.Popen(args, cwd=work, stdout=out, stderr=err)
            try:
                while child.poll() is None:
                    if any(supervisor.overlapping_pids().values()):
                        child.send_signal(signal.SIGSTOP)
                        supervisor.wait_for_clear_cores(stop)
                        if child.poll() is None:
                            child.send_signal(signal.SIGCONT)
                    if time.time() >= stop:
                        raise TimeoutError("Fixed transport deadline")
                    time.sleep(.2)
                assert child.returncode == 0
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()


def pack(doc, run, entry, stop):
    from three_arm_backup import archive

    auth = driver.read(doc / "AUTHORIZATION.json")
    skip = {"RESTORE_INDEX.json", "BACKUP_READBACK_RECEIPT.json", "TRANSPORT_RETRIES.jsonl",
            "transport.stdout", "transport.stderr", "transport_recovery.stdout", "transport_recovery.stderr"}
    files = [entry, Path(__file__).resolve(), Path(prior.__file__).resolve()]
    for folder in (doc, run):
        files.extend(path for path in folder.rglob("*") if path.is_file() and path.name not in skip
                     and not path.name.endswith(".verified.json") and path.parent.name != "timed_readback")
    archive("memory-weighted-" + doc.name.replace("_", "-"), doc, files, auth["run_bytes_max"], stop)


def schedule(key):
    deadline = time.monotonic() + 120
    saw_overlap = False
    while time.monotonic() < deadline:
        overlapping = any(supervisor.overlapping_pids().values())
        if saw_overlap and not overlapping:
            break
        if not overlapping and deadline - time.monotonic() <= 75:
            break
        saw_overlap |= overlapping
        time.sleep(.2)
    else:
        raise TimeoutError("No Stage physical-core transition in 120 seconds")
    doc, run = driver.DOC / key, driver.RUN / key
    unit = "stage-memory-weighted-" + key.replace("_", "-") + "-backup-timed"
    entry = driver.ROOT / driver.CODE / ("memory_weighted_" + key + ".py")
    driver.launch(unit, "14", 195, (Path(__file__).resolve(), "transfer", driver.ROOT / doc, driver.ROOT / run, entry),
                  doc / "TRANSPORT_TIMED_LAUNCH.json")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "schedule":
        schedule(sys.argv[2])
    else:
        doc, run, entry = map(Path, sys.argv[2:5])
        if mode == "archive":
            pack(doc, run, entry, float(sys.argv[5]))
        else:
            assert mode == "transfer"
            transfer(doc, run, entry)
