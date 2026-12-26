"""Read back the frozen West Stage originals under a separate transport contract."""

import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import memory_weighted_southwest_apron_driver as driver
import supervise_model_validation as supervisor

ENTRY = Path(__file__).resolve()
KEY = "west_inner_northbound_release_preparation_archive_readback"
DOC = driver.ROOT / driver.DOC / KEY
RUN = driver.ROOT / driver.RUN / KEY


def verify_originals(auth):
    manifest = driver.ROOT / auth["manifest"]
    assert driver.file_sha(manifest) == auth["manifest_sha256"]
    members = driver.read(manifest)["members"]
    assert len(members) == 23
    for member in members:
        path = driver.ROOT / member["path"]
        assert path.stat().st_size == member["bytes"] and driver.file_sha(path) == member["sha256"]
    return manifest, members


def archive(stop, auth):
    from three_arm_backup import archive as readback

    manifest, members = verify_originals(auth)
    files = [ENTRY, manifest, DOC/"PROTOCOL.md", DOC/"AUTHORIZATION.json", DOC/"LAUNCH.json"]
    files.extend(driver.ROOT / item["path"] for item in members)
    proof = readback("memory-weighted-west-inner-northbound-frozen-originals",
                     DOC, files, auth["archive_bytes_max"], stop)
    verify_originals(auth)
    print(proof["state"], proof["members"], proof["original_bytes"], flush=True)


def supervise(auth):
    assert os.sched_getaffinity(0) == {14}
    for path, expected in auth["inputs_sha256"].items():
        assert driver.file_sha(driver.ROOT / path) == expected
    with (RUN.parent/"dinner_model.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        used = int(subprocess.check_output(["du","-sb",str(supervisor.RUNS)]).split()[0])
        assert used+auth["archive_bytes_max"]+128*2**20 < int(9.95*2**30)
        assert shutil.disk_usage(driver.ROOT).free > 40*2**30
        RUN.mkdir()
        supervisor.wait_for_clear_cores(time.time()+auth["admission_s"])
        assert (DOC/"LAUNCH.json").is_file()
        stop = time.time()+auth["transport_s"]
        with (RUN/"archive.stdout").open("xb") as out, (RUN/"archive.stderr").open("xb") as err:
            child = subprocess.Popen([sys.executable,str(ENTRY),"archive",str(stop)],cwd=RUN,
                                     stdout=out,stderr=err)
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
                assert child.returncode == 0
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()


def offer(auth):
    started = time.monotonic()
    clear_since = None
    saw_overlap = False
    while time.monotonic()-started < auth["window_wait_s"]:
        conflict = any(supervisor.overlapping_pids().values())
        now = time.monotonic()
        if conflict:
            saw_overlap = True
            clear_since = None
        elif saw_overlap:
            break
        else:
            clear_since = now if clear_since is None else clear_since
            if now-clear_since >= 45:
                break
        time.sleep(.25)
    else:
        driver.write(DOC/"WINDOW_CLOSED.json",dict(state="NO_CLEAR_TRANSITION",saw_overlap=saw_overlap))
        return
    driver.launch(auth["unit"],"14",auth["service_s"],(ENTRY,"supervise"),DOC/"LAUNCH.json")


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    auth = driver.read(DOC/"AUTHORIZATION.json")
    if mode == "archive":
        archive(float(args[0]), auth)
    else:
        {"offer":offer,"supervise":supervise}[mode](auth)
