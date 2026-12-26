"""Read back every original of one exited memory-weighted Stage block."""

import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import supervise_model_validation as supervisor


def main(doc, run, entry, mode, deadline=None):
    contract = json.loads((doc / "AUTHORIZATION.json").read_text())
    allowance = contract["run_bytes_max"]
    if mode == "transfer":
        from three_arm_backup import archive

        metadata = {"RESTORE_INDEX.json", "BACKUP_READBACK_RECEIPT.json", "TRANSPORT_RETRIES.jsonl",
                    "TRANSPORT_PROGRESS.json", "transport.stdout", "transport.stderr",
                    "transport_recovery.stdout", "transport_recovery.stderr"}
        files = [entry, Path(__file__).resolve(),
                 *(path for directory in (doc, run) for path in directory.rglob("*")
                   if path.is_file() and path.name not in metadata and not path.name.endswith(".verified.json"))]
        return archive("memory-weighted-" + doc.name.replace("_", "-"), doc, files, allowance, deadline)

    with (run.parent / "dinner_model.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert os.sched_getaffinity(0) == {14}
        used = int(subprocess.check_output(["du", "-sb", str(supervisor.RUNS)]).split()[0])
        assert used + allowance + 128 * 2**20 < int(9.95 * 2**30)
        assert shutil.disk_usage(supervisor.ROOT).free > 40 * 2**30
        attempt = "transport" if mode == "supervise" else "transport_recovery"
        work = run / attempt
        work.mkdir()
        # Hold until the service identity has been recorded in the archive input.
        supervisor.wait_for_clear_cores(time.time() + contract["transport_admission_limit_s"])
        launch = "TRANSPORT_LAUNCH.json" if mode == "supervise" else "TRANSPORT_RECOVERY_LAUNCH.json"
        assert (doc / launch).is_file()
        stop = time.time() + contract["transport_limit_s"]
        with (run / f"{attempt}.stdout").open("xb") as out, (run / f"{attempt}.stderr").open("xb") as err:
            child = subprocess.Popen(
                [sys.executable, __file__, str(doc), str(run), str(entry), "transfer", str(stop)],
                cwd=work, stdout=out, stderr=err,
            )
            try:
                while child.poll() is None:
                    if any(supervisor.overlapping_pids().values()):
                        child.send_signal(signal.SIGSTOP)
                        supervisor.wait_for_clear_cores(stop)
                        if child.poll() is None:
                            child.send_signal(signal.SIGCONT)
                    if time.time() >= stop:
                        raise TimeoutError("Fixed readback deadline")
                    time.sleep(.25)
                if child.returncode:
                    raise RuntimeError(f"Readback exited {child.returncode}")
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()


if __name__ == "__main__":
    doc, run, entry = map(lambda value: Path(value).resolve(), sys.argv[1:4])
    mode = sys.argv[4]
    result = main(doc, run, entry, mode, float(sys.argv[5]) if mode == "transfer" else None)
    if result is not None:
        print(json.dumps({field: result[field] for field in ("state", "members", "original_bytes")}))
