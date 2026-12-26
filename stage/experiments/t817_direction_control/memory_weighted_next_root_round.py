"""Register, close and archive each bounded block of one Stage source round."""

import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_southwest_apron_driver as service
import memory_weighted_vehicle_envelope as runner
from memory_weighted_parallel_stage_pause import pause_on_overlap


ROOT = service.ROOT
DOC = ROOT / service.DOC
RUN = ROOT / service.RUN
CODE = ROOT / service.CODE
READBACK = CODE / "memory_weighted_block_readback.py"
STATES = "active,activating,deactivating"
FORBIDDEN = ("dev_task6_00", "dev_task6_23", "dev_task6_21")
read, write, file_sha = service.read, service.write, service.file_sha


def quiet():
    active = subprocess.check_output(["systemctl", "--user", "list-units", "stage-*.service",
                                      "--state=" + STATES, "--no-legend", "--plain"], text=True)
    assert not active.strip(), active


def verified_index(doc, paths):
    """Tie selected originals to the exact index already read back from Release."""
    index, receipt = doc / "RESTORE_INDEX.json", doc / "BACKUP_READBACK_RECEIPT.json"
    transport = read(receipt)
    assert transport["state"] == service.VERIFIED
    assert index.stat().st_size == transport["restore_index"]["bytes"]
    assert file_sha(index) == transport["restore_index"]["sha256"]
    records = {row["path"]: row for row in read(index)["members"]}
    assert len(records) == transport["members"]
    for path in paths:
        relative = str(path.relative_to(ROOT))
        assert not any(name in relative for name in FORBIDDEN), relative
        record = records[relative]
        assert path.stat().st_size == record["bytes"] and file_sha(path) == record["sha256"], relative
    return index, receipt


def load_coverage(section, role, guard):
    path = section / f"{role}_result.json"
    index = read(path)
    parts = []
    for record in index["coverage"]["chunks"]:
        guard()
        part = section / role / record["file"]
        assert file_sha(part) == record["sha256"]
        values = np.fromfile(part, dtype="<f8").reshape(-1, 2, 2)
        assert len(values) == record["boxes"]
        parts.append(values)
    boxes = np.concatenate(parts)
    assert len(boxes) == index["route_boxes"]
    assert runner.core.sha(boxes.tobytes()) == index["coverage"]["sha256"]
    assert np.isfinite(boxes).all() and (boxes[:, 0] <= boxes[:, 1]).all()
    offsets = index["coverage"]["group_offsets"]
    assert len(offsets) == index["source_routes"] + 1 and offsets[0] == 0 and offsets[-1] == len(boxes)
    assert all(a < b for a, b in zip(offsets, offsets[1:]))
    return index, boxes


def coverage_inputs(doc, run):
    paths = []
    for role in ("main", "audit"):
        result = run / f"{role}_result.json"
        paths.append(result)
        paths.extend(run / role / row["file"] for row in read(result)["coverage"]["chunks"])
    return set(paths) | set(verified_index(doc, paths))


def register(doc, run, entry, unit, config, inputs, *, endpoints=False, zero=False):
    quiet()
    assert os.sched_getaffinity(0) == {14}
    assert not run.exists() and not (doc / "AUTHORIZATION.json").exists()
    sources = set(inputs) | {entry, Path(__file__).resolve(), READBACK, doc / "PROTOCOL.md",
                             CODE / "memory_weighted_southwest_apron_driver.py"}
    for module in list(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if path and str(path).endswith(".py"):
            source = Path(path).resolve()
            if source.is_relative_to(ROOT):
                sources.add(source)
    relative = sorted(str(path.relative_to(ROOT)) for path in sources)
    assert not any(name in path for path in relative for name in FORBIDDEN)
    hashes = {path: file_sha(ROOT / path) for path in relative}
    duration, roles = (520, 370) if endpoints else (240, 85)
    now = time.time()
    auth = dict(config, state="REGISTERED", unit=unit + ".service",
                role_cpus={"main": 14, "audit": 15}, role_limit_s=roles,
                start_epoch=now, stop_epoch=now + duration, scout_wait_stop_epoch=now + 120,
                run_bytes_max=(18 if endpoints else 2) * 2**20,
                max_file_bytes=8 * 2**20 if endpoints else 192 * 1024,
                max_initializations_per_role=int(zero or endpoints), max_native=2 if endpoints else 0,
                max_physics=69394 if endpoints else 0, max_optimizer_steps=0,
                max_sampling_calls=0, max_acceptance=0, transport_admission_limit_s=40,
                transport_limit_s=150, inputs_sha256=hashes)
    if not endpoints:
        auth["max_model_calls"] = 0
    write(doc / "AUTHORIZATION.json", auth)
    service.launch(unit, "14-15", duration + 5, (entry, "supervise"), doc / "LAUNCH.json")


def run_worker(doc, run, entry, role, solve, *, supervise=runner.supervise):
    auth = read(doc / "AUTHORIZATION.json")
    with patch.multiple(runner, DOC=doc, RUN=run, ENTRY=entry):
        if role == "supervise":
            with pause_on_overlap(runner, run):
                supervise(auth)
        else:
            assert role in auth["role_cpus"]
            write(run / f"{role}_result.json", solve(auth, role))


def worker_guard(run, auth, role):
    progress = read(run / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    return runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)


def exited(launch):
    props = service.properties(launch["unit"], ("MainPID", "Result", "ActiveState"))
    assert props["MainPID"] == "0" and props["ActiveState"] in ("inactive", "failed"), props
    assert service.startticks(launch["pid"]) != str(launch["startticks"])
    return props


def archive(doc, run, entry, recovery=False):
    quiet()
    auth = read(doc / "AUTHORIZATION.json")
    launch = "TRANSPORT_RECOVERY_LAUNCH.json" if recovery else "TRANSPORT_LAUNCH.json"
    unit = auth["unit"].removesuffix(".service") + "-backup"
    if recovery:
        former = read(doc / "TRANSPORT_LAUNCH.json")
        final = exited(former)
        assert final["Result"] != "success" and not (doc / "BACKUP_READBACK_RECEIPT.json").exists()
        assert not (doc / launch).exists() and not (run / "transport_recovery").exists()
        journal = subprocess.check_output(["journalctl", "--user", "-u", former["unit"], "-n", "30",
                                           "--no-pager"], text=True)
        with (doc / "TRANSPORT_FAILURE.txt").open("x") as stream:
            stream.write(journal)
        write(doc / "TRANSPORT_RECOVERY_REGISTRATION.json", dict(
            previous=final, native_physics_steps=0, admission_s=auth["transport_admission_limit_s"],
            readback_s=auth["transport_limit_s"], reason="Single backup recovery within prior limits"))
        unit += "-recovery"
    assert (doc / "EXECUTION.json").is_file() and (doc / "FINDINGS.md").is_file()
    assert not (doc / launch).exists()
    service.launch(unit, "14", 195, (READBACK, doc, run, entry, "recovery" if recovery else "supervise"),
                   doc / launch)


def close(doc, run, entry, describe):
    quiet()
    launch = read(doc / "LAUNCH.json")
    final = exited(launch)
    status = read(run / "PROGRESS.json")
    assert (status["supervisor_pid"], status["supervisor_startticks"]) == (launch["pid"], launch["startticks"])
    assert all(service.startticks(row["pid"]) != row["startticks"] for row in status["roles"].values())
    status.update(systemd_final=final, identities_exited_verified=True)
    result = None
    if status["state"] == "INDEPENDENT_AUDIT_PASS":
        main, audit = (run / f"{role}_result.json" for role in ("main", "audit"))
        assert final["Result"] == "success" and main.read_bytes() == audit.read_bytes()
        status.update(result_sha256=file_sha(main), main_and_cold_byte_identical=True)
        result = read(main)
    findings = describe(result, status)
    write(doc / "EXECUTION.json", status)
    with (doc / "FINDINGS.md").open("x") as stream:
        stream.write(findings)
    archive(doc, run, entry)


def verified_close(doc, *, backup=True):
    if backup:
        paths = [ROOT / item["path"] for item in read(doc / "RESTORE_INDEX.json")["members"]]
        verified_index(doc, paths)
    for name in ("LAUNCH.json", "TRANSPORT_LAUNCH.json", "TRANSPORT_RECOVERY_LAUNCH.json"):
        if (doc / name).exists():
            exited(read(doc / name))
    status = read(doc / "EXECUTION.json")
    assert status["identities_exited_verified"]
    assert all(service.startticks(row["pid"]) != row["startticks"] for row in status["roles"].values())
    return status
