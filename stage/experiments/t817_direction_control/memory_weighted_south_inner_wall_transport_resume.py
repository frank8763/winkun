"""Backup-only admission recovery for the completed south-inner wall qualification blocks."""
import fcntl
from pathlib import Path
import os
import shutil
import signal
import subprocess
import sys
import time

import memory_weighted_south_inner_terminal_wall_static as static
import memory_weighted_south_inner_terminal_wall_zero as zero
import memory_weighted_south_inner_terminal_wall_endpoints as endpoints
import memory_weighted_block_readback as backup
import supervise_model_validation as supervisor
import three_arm_backup as volume_backup

cycle, volume = static.cycle, static.screen.screen.volume
MODES = {"static": static, "zero": zero, "endpoints": endpoints}
ENTRY = Path(__file__).resolve()
def register():
    cycle.quiet()
    cycle.verified_close(DOC, backup=False)
    failed = cycle.read(DOC / "TRANSPORT_LAUNCH.json")
    assert cycle.exited(failed)["Result"] != "success"
    assert not LAUNCH.exists() and not (DOC / "BACKUP_READBACK_RECEIPT.json").exists()
    assert not (RUN / "transport_resume").exists()
    failure = subprocess.check_output(["journalctl", "--user", "-u", failed["unit"], "-n", "18",
                                       "--no-pager"], text=True)
    assert "No continuously isolated 30-second resource window" in failure
    with (DOC / "TRANSPORT_FIRST_FAILURE.txt").open("x") as stream:
        stream.write(failure)
    with (DOC / "TRANSPORT_RESUME_PROTOCOL.md").open("x") as stream:
        stream.write("# 原件备份接续\n\n首次备份隔离准入超时。单次接续的准入上限 120 秒，仍须连续隔离 30 秒。"
                     "原 CPU14 单线程、8 GiB 零 Swap、磁盘、归档范围及传输 150 秒不变。"
                     "只暂停重叠时的本 Stage 传输。原生及学习均为零。\n")
    paths = [coverage.ENTRY, ENTRY, DOC / "AUTHORIZATION.json", DOC / "EXECUTION.json",
             DOC / "TRANSPORT_RESUME_PROTOCOL.md", Path(backup.__file__).resolve(),
             volume.ENTRY, Path(volume_backup.__file__).resolve()]
    cycle.write(REGISTER, dict(admission_limit_s=120, transport_limit_s=150, native=0,
                               inputs_sha256={str(p.relative_to(cycle.ROOT)): cycle.file_sha(p) for p in paths}))
    cycle.service.launch(UNIT, "14", 275, (ENTRY, key, "supervise"), LAUNCH)


def supervise():
    auth = cycle.read(REGISTER)
    base = cycle.read(DOC / "AUTHORIZATION.json")
    for path, digest in auth["inputs_sha256"].items():
        assert cycle.file_sha(cycle.ROOT / path) == digest
    assert os.sched_getaffinity(0) == {14}
    with (RUN.parent / "dinner_model.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        used = int(subprocess.check_output(["du", "-sb", str(supervisor.RUNS)]).split()[0])
        assert used + base["run_bytes_max"] + 128 * 2**20 < int(9.95 * 2**30)
        assert shutil.disk_usage(cycle.ROOT).free > 40 * 2**30
        work = RUN / "transport_resume"
        work.mkdir()
        isolation = supervisor.wait_for_clear_cores(time.time() + auth["admission_limit_s"])
        cycle.write(DOC / "TRANSPORT_RESUME_WINDOW.json", dict(isolated_s=isolation, cpu=14))
        assert LAUNCH.is_file()
        deadline = time.time() + auth["transport_limit_s"]
        with (work / "transfer.stdout").open("xb") as out, (work / "transfer.stderr").open("xb") as err:
            child = subprocess.Popen([sys.executable, str(ENTRY), key, "transfer", str(deadline)],
                                     cwd=work, stdout=out, stderr=err)
            try:
                while child.poll() is None:
                    if any(supervisor.overlapping_pids().values()):
                        child.send_signal(signal.SIGSTOP)
                        supervisor.wait_for_clear_cores(deadline)
                        if child.poll() is None:
                            child.send_signal(signal.SIGCONT)
                    if time.time() >= deadline:
                        raise TimeoutError("Fixed readback deadline")
                    time.sleep(.25)
                assert child.returncode == 0
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()


def archive(deadline):
    from unittest.mock import patch

    # Exclude the currently open logs. They are recorded separately from the fixed originals.
    metadata = {"RESTORE_INDEX.json", "BACKUP_READBACK_RECEIPT.json", "TRANSPORT_RETRIES.jsonl",
                "TRANSPORT_PROGRESS.json", "transport.stdout", "transport.stderr",
                "transport_recovery.stdout", "transport_recovery.stderr", "transfer.stdout", "transfer.stderr"}
    files = [coverage.ENTRY, ENTRY, volume.ENTRY, Path(backup.__file__).resolve(),
             *(p for d in (DOC, RUN) for p in d.rglob("*")
               if p.is_file() and p.name not in metadata and not p.name.endswith(".verified.json"))]
    with patch.object(volume_backup, "TAG", volume.TAG):
        result = volume_backup.archive("memory-weighted-" + DOC.name.replace("_", "-"), DOC, files,
                                       cycle.read(DOC/"AUTHORIZATION.json")["run_bytes_max"], deadline)
    print(result["state"], result["members"], result["original_bytes"])


if __name__ == "__main__":
    key, mode = sys.argv[1:3]
    coverage = MODES[key]
    DOC, RUN = coverage.DOC, coverage.RUN
    REGISTER = DOC / "TRANSPORT_RESUME_REGISTRATION.json"
    LAUNCH = DOC / "TRANSPORT_RESUME_LAUNCH.json"
    UNIT = cycle.read(DOC / "AUTHORIZATION.json")["unit"].removesuffix(".service") + "-backup-resume"
    if mode == "register":
        register()
    elif mode == "supervise":
        supervise()
    else:
        assert mode == "transfer"
        archive(float(sys.argv[3]))
