"""One bounded F/S completion action; no timers, retries, or successor launch."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/closeout_20261202/cfs_completion"
ENTRY = Path(__file__).with_name("cfs_completion_20261202.py")
LIMITS = {"revalidate": 6, "isolation": 35, "main": 149, "audit": 15, "sync": 120}
PROPERTIES = ("Id", "MainPID", "ActiveState", "SubState", "Result", "InvocationID",
              "ExecMainStatus", "ExecMainCode", "ExecMainStartTimestampMonotonic",
              "ExecMainExitTimestampMonotonic", "ControlGroup", "CPUUsageNSec",
              "MemoryPeak", "AllowedCPUs", "CPUAffinity", "MemoryMax", "MemorySwapMax",
              "CPUQuotaPerSecUSec", "Nice", "RuntimeMaxUSec")


def save(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def show(unit):
    output = subprocess.check_output(["systemctl", "--user", "show", unit,
        *["--property="+p for p in PROPERTIES]], text=True)
    return dict(line.split("=", 1) for line in output.splitlines() if "=" in line)


def action(mode):
    tag = "preflight" if mode == "revalidate" else mode
    unit = f"stage-cfs-completion-{tag}.service"
    old = show(unit)
    assert old["MainPID"] == "0" and old["ActiveState"] in ("inactive", "failed"), old
    if old["ActiveState"] == "failed":
        subprocess.run(["systemctl", "--user", "reset-failed", unit], check=True)
    stamp = time.time_ns()
    launch_path = DOC / f"SERVICE_{mode.upper()}_LAUNCH_{stamp}.json"
    seconds = LIMITS[mode]
    stop = time.time()+seconds
    if mode == "sync":
        command = ["/usr/bin/python3", "-B", str(ENTRY.with_name("backup_cfs_completion.py"))]
    else:
        command = [str(ROOT / "run_stage.sh"), str(ENTRY), mode]
    env = {"STAGE_ACTION_STOP": str(stop), "CUDA_VISIBLE_DEVICES": "",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "NUMEXPR_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    begun = time.monotonic()
    subprocess.run(["systemd-run", "--user", "--quiet", "--unit="+unit,
        "--property=Type=exec", "--property=RemainAfterExit=yes",
        "--property=Slice=stageovernight.slice", "--property=CPUAffinity="+("15" if mode == "sync" else "14"),
        "--property=AllowedCPUs=8-15", "--property=CPUQuota=100%", "--property=Nice=19",
        "--property=MemoryMax="+("512M" if mode == "sync" else "2G"), "--property=MemorySwapMax=0",
        "--property=KillMode=control-group", "--property=TimeoutStopSec=2",
        f"--property=RuntimeMaxSec={seconds}", "--property=WorkingDirectory="+str(ROOT),
        "--property=StandardOutput=append:"+str(DOC/f"service_{mode}.log"),
        "--property=StandardError=inherit", *[f"--setenv={k}={v}" for k,v in env.items()],
        *command], check=True)
    launch = show(unit)
    pid = int(launch["MainPID"])
    process = None
    if pid:
        proc = Path("/proc")/str(pid)
        process = dict(pid=pid, startticks=(proc/"stat").read_text().rsplit(")",1)[1].split()[19],
                       cgroup=(proc/"cgroup").read_text().strip())
        assert unit in process["cgroup"].split("/")
    save(launch_path, dict(mode=mode, stop_epoch=stop, observed_epoch=time.time(),
                           process=process, systemd=launch))
    print(json.dumps(dict(mode=mode, state="STARTED", pid=pid, unit=unit)), flush=True)
    while True:
        state = show(unit)
        assert state["InvocationID"] == launch["InvocationID"]
        if state["MainPID"] == "0" and state["SubState"] in ("exited", "dead", "failed"):
            break
        if time.time() > stop+3:
            subprocess.run(["systemctl", "--user", "stop", unit], check=True)
            state = show(unit)
            break
        time.sleep(.25)
    start_us = int(state.get("ExecMainStartTimestampMonotonic", "0"))
    exit_us = int(state.get("ExecMainExitTimestampMonotonic", "0"))
    elapsed = (exit_us-start_us)/1e6 if exit_us >= start_us > 0 else None
    ok = state["Result"] == "success" and state["ExecMainStatus"] == "0" and state["MainPID"] == "0"
    record = dict(mode=mode, state="PASS" if ok else "FAILED", systemd=state,
                  full_process_elapsed_s=elapsed, observed_upper_bound_s=time.monotonic()-begun,
                  observed_epoch=time.time(), original_stop_epoch=stop)
    save(DOC/f"SERVICE_{mode.upper()}_EXIT_{stamp}.json", record)
    if state["ActiveState"] == "active":
        subprocess.run(["systemctl", "--user", "stop", unit], check=True)
    after = show(unit)
    assert after["MainPID"] == "0"
    save(DOC/f"SERVICE_{mode.upper()}_STOPPED_{stamp}.json", after)
    print(json.dumps(dict(mode=mode, state=record["state"], elapsed_s=elapsed)), flush=True)
    return ok


def main():
    assert os.sched_getaffinity(0) == {15}
    mode = sys.argv[1]
    if mode == "science":
        assert action("revalidate")
        assert action("isolation")
        main_ok = action("main")
        audit_ok = action("audit")
        assert main_ok and audit_ok, "Action closed with preserved incomplete or failed evidence"
    elif mode == "sync":
        assert action("sync")
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        save(DOC/f"control_failure_{time.time_ns()}.json", dict(traceback=traceback.format_exc()))
        raise
