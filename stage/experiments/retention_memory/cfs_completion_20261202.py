"""Complete the frozen F/S comparison that remained from the C/F/S panel."""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import signal
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
T792 = ROOT / "stage/experiments/t792_paired_noise"
DOC = ROOT / "stage/docs/closeout_20261202/cfs_completion"
OUT_ROOT = ROOT / "stage/runs/t792_cfs_completion"
OUT = OUT_ROOT / "execution"
PRIOR = ROOT / "stage/runs/t792_cfs_saved_history_qualification"
LOCK = ROOT / "stage/docs/day_20261201/t792/CONSTRAINED_PPO_NEXT_LOCK.json"
TASKS = (
    "dev_task6_21",
    "hold_task6_06",
    "t502_field_sector2_offset1",
    "t502_field_sector5_offset1",
)
JOBS = (
    ("F", "t502_field_sector5_offset1"),
    ("S", "dev_task6_21"),
    ("S", "hold_task6_06"),
    ("S", "t502_field_sector2_offset1"),
    ("S", "t502_field_sector5_offset1"),
)
SLOTS = {23334: 448 * 1024, 34697: 576 * 1024}
EXPECTED_POLICIES = {
    "F": "37921f059b729d38a6ee1b6e81930805fddcf6729e821cb964b4a80dc67da749",
    "S": "a320f815ed0de7868ac7064e4f3d2708313394dcd04dabf03344a6e206497429",
}
UNITS = {
    "preflight": "stage-cfs-completion-preflight.service",
    "isolation": "stage-cfs-completion-isolation.service",
    "main": "stage-cfs-completion-main.service",
    "audit": "stage-cfs-completion-audit.service",
    "sync": "stage-cfs-completion-sync.service",
}
OWN_BYTES = 3 * 2**20
ADMISSION_BYTES = 10721479884
HARD_BYTES = 10737418240

sys.path.insert(0, str(T792))
import constrained_ppo_preflight as Q
import resource_isolation as Resources
import resource_isolation_evidence as IsolationEvidence

ENGINE = Q.engine


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def source_files():
    return [
        Path(__file__),
        T792 / "constrained_ppo_preflight.py",
        T792 / "final_head_joint_constraints.py",
        T792 / "final_head_constraint.py",
        T792 / "autonomous_margin_panel.py",
        T792 / "outcome_margin.py",
        T792 / "recording.py",
        T792 / "record_audit.py",
        T792 / "contract.py",
        ROOT / "stage/experiments/retention_memory/resource_isolation.py",
        ROOT / "stage/experiments/retention_memory/resource_isolation_evidence.py",
        ROOT / "stage/experiments/retention_memory/frozen_native_setup.py",
        ROOT / "run_stage.sh",
        LOCK,
        PRIOR / "F.pt",
        PRIOR / "S.pt",
        PRIOR / "frozen.json",
    ]


def source_lock():
    return {str(path.relative_to(ROOT)): digest(path) for path in source_files()}


def check_source_lock():
    locked = read(DOC / "SOURCE_LOCK.json")
    assert locked == source_lock()


def storage():
    def used(path):
        path = Path(path)
        if not path.exists():
            return 0
        return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())

    total = used(ROOT / "stage/runs")
    own = used(OUT_ROOT)
    projected = total - own + OWN_BYTES
    stat = os.statvfs(ROOT)
    free = stat.f_bavail * stat.f_frsize
    assert own <= OWN_BYTES
    assert projected + 128 * 2**20 < ADMISSION_BYTES
    assert projected < HARD_BYTES
    assert free > 40 * 2**30
    return dict(runs_bytes=total, own_bytes=own, projected_bytes=projected,
                admission_bytes=ADMISSION_BYTES, hard_bytes=HARD_BYTES,
                filesystem_free=free, reserved_bytes=OWN_BYTES)


def identity():
    fields = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()
    return dict(pid=os.getpid(), startticks=fields[19],
                cgroup=Path("/proc/self/cgroup").read_text().strip(),
                cpus=sorted(os.sched_getaffinity(0)))


def configure_runtime():
    ENGINE.affinity(14)
    original_check = ENGINE.runner.confirm_threads

    def check(narrow=False):
        Resources.require_available()
        return original_check(narrow=narrow)

    ENGINE.runner.confirm_threads = check
    return check


def jobs_and_actors(logic):
    jobs = ENGINE.panel.contract()
    assert tuple(jobs["tasks"]) == TASKS
    locked = read(LOCK)
    for task in TASKS:
        entry = locked["task_inputs"][task]
        item = jobs["tasks"][task]
        assert item["job"]["initial_contract"] == entry["initial"]
        assert item["job"]["case"]["step_cap"] == entry["step_cap"]
    candidates = read(PRIOR / "frozen.json")["core"]["candidates"]
    actors = {}
    for arm in ("F", "S"):
        path = PRIOR / f"{arm}.pt"
        assert digest(path) == candidates[arm]["file_sha256"]
        state = logic.L.torch.load(path, map_location="cpu", weights_only=False)
        actor = logic.L.make_actor().requires_grad_(False)
        logic.L.set_adapters(actor, state["adapters"])
        assert actor.phash() == EXPECTED_POLICIES[arm] == candidates[arm]["policy_sha256"]
        actors[arm] = actor
    assert logic.L.M.L.fixed_hash(actors["F"]) == logic.L.M.L.fixed_hash(actors["S"])
    return jobs, actors, candidates


def fresh_logic():
    logic = ENGINE.original.R.load_logic()
    configure_runtime()
    logic.C.OUT = OUT
    logic.C.DOC = DOC
    ENGINE.panel.OUT = OUT
    ENGINE.panel.DOC = DOC
    return logic


def revalidate():
    """Recheck the frozen contract without touching the native simulator."""
    start = time.monotonic()
    check_source_lock()
    logic = fresh_logic()
    check = ENGINE.runner.confirm_threads
    check()
    jobs, actors, candidates = jobs_and_actors(logic)
    import tempfile
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="cfs-completion-preflight-") as folder:
        path = Path(folder) / "write_probe.npz"
        fixture = {"fixture": logic.np.asarray([0], dtype="i8"),
                   "record_origin": logic.np.asarray("ZERO_PHYSICS_REVALIDATION")}
        receipt = logic.recording.persist(path, fixture, limit=4096)
        size = path.stat().st_size
        assert logic.same(logic.load(path)["fixture"], fixture["fixture"])
        try:
            logic.recording.persist(path, fixture, limit=4096)
        except FileExistsError:
            pass
        else:
            raise AssertionError("exclusive write guard failed")
    evidence = dict(state="PASS", native=0, physics=0, optimizer=0,
        candidates=candidates, tasks=list(jobs["tasks"]), source_lock_current=True,
        write_probe=receipt, write_probe_bytes=size, identity=identity(),
        storage=storage(), elapsed_s=time.monotonic() - start)
    save(DOC / f"PREFLIGHT_REVALIDATION_{time.time_ns()}.json", evidence)


def check_deadline(stop):
    if time.time() >= stop:
        raise TimeoutError("fixed completion action deadline")


def preflight():
    start = time.monotonic()
    logic = fresh_logic()
    check = ENGINE.runner.confirm_threads
    check()
    jobs, actors, candidates = jobs_and_actors(logic)
    OUT.mkdir(parents=True, exist_ok=True)
    probe = OUT / "write_probe.npz"
    fixture = {"fixture": logic.np.asarray([0], dtype="i8"),
               "record_origin": logic.np.asarray("ZERO_PHYSICS_WRITE_PROBE")}
    logic.recording.persist(probe, fixture, limit=4096)
    assert logic.same(logic.load(probe)["fixture"], fixture["fixture"])
    try:
        logic.recording.persist(probe, fixture, limit=4096)
    except FileExistsError:
        pass
    else:
        raise AssertionError("exclusive write guard failed")
    capacity = ENGINE.original.capacity(logic)
    save(DOC / "INPUT_CONTRACT.json", jobs)
    save(DOC / "PREFLIGHT.json", dict(state="PASS", candidates=candidates,
        capacity=capacity, storage=storage(), identity=identity(), native=0,
        optimizer=0, elapsed_s=time.monotonic() - start))


def isolation():
    start = time.monotonic()
    checks = []
    while time.monotonic() - start < 30:
        value = IsolationEvidence.require_available(DOC, context="completion admission")
        checks.append(value)
        time.sleep(1)
    save(DOC / f"ISOLATION_{time.time_ns()}.json", dict(state="PASS", required_seconds=30,
        elapsed_s=time.monotonic() - start, completed_epoch=time.time(), checks=checks))


def main_action(stop):
    start = time.monotonic()
    assert read(DOC / "PREFLIGHT.json")["state"] == "PASS"
    check_source_lock()
    isolation_files = sorted(DOC.glob("ISOLATION_*.json"))
    assert isolation_files
    isolation_state = read(isolation_files[-1])
    assert isolation_state["state"] == "PASS"
    assert time.time() - isolation_state["completed_epoch"] < 60
    logic = fresh_logic()
    check = ENGINE.runner.confirm_threads
    check()
    jobs, actors, candidates = jobs_and_actors(logic)
    assert not list(OUT.glob("episode_*.npz"))
    writer = (ROOT / "stage/runs/.stage_writer.lock").open("a+b")
    fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
    started = False
    calls = 0
    resets = []
    rows = []
    try:
        import frozen_native_setup
        native_configuration = frozen_native_setup.install(logic)
        save(OUT / "NATIVE_CONFIGURATION.json", native_configuration)
        logic.Native.start(0, stop)
        started = True
        check(narrow=True)
        save(OUT / "worker_identity.json", dict(identity(), actual_pid=os.getpid()))
        save(OUT / "POLICY_IDENTITIES.json", dict(stage_cpus=sorted(os.sched_getaffinity(0)),
            policy_hashes={arm: actors[arm].phash() for arm in actors}))
        save(OUT / "command_01.json", dict(command="Native.start", epoch=time.time()))
        calls += 1
        for task in TASKS:
            check_deadline(stop)
            check()
            result = ENGINE.panel.collect(logic, actors["S"], task,
                                         jobs["tasks"][task]["job"], 0, stop,
                                         cancel=True, check_resources=check,
                                         record_slot=SLOTS[jobs["tasks"][task]["job"]["case"]["step_cap"]])
            assert result == "ZERO_STEP_PASS"
            resets.append(dict(task=task, state=result))
            calls += 1
        save(OUT / "RESET_PREFLIGHT.json", resets)
        for index, (arm, task) in enumerate(JOBS):
            check_deadline(stop)
            check()
            slot = SLOTS[jobs["tasks"][task]["job"]["case"]["step_cap"]]
            save(OUT / f"command_{calls + 1:02d}.json",
                 dict(command="collect", arm=arm, task=task, index=index, epoch=time.time()))
            calls += 1
            ENGINE.panel.collect(logic, actors[arm], task, jobs["tasks"][task]["job"],
                                 index, stop, check_resources=check, record_slot=slot)
            row = ENGINE.panel.read_episode(logic, actors[arm], OUT / f"episode_{index:02d}.npz",
                                            task, jobs["tasks"][task]["job"], record_slot=slot)
            row = dict(row, arm=arm, policy_sha256=actors[arm].phash())
            rows.append(row)
            save(OUT / f"progress_{index + 1:02d}.json", dict(row=row, completed=index + 1,
                 epoch=time.time()))
    finally:
        if started:
            save(OUT / f"command_{calls + 1:02d}.json", dict(command="Native.close", epoch=time.time()))
            calls += 1
            logic.Native.close()
        writer.close()
    assert calls == 11 and len(rows) == 5
    result = dict(rows=rows, arms={
        "F": dict(old_losses=[], old_safe=0,
                   recent_safe=sum(row["safe"] for row in rows if row["arm"] == "F"),
                   recent_missing=sum(not row["safe"] for row in rows if row["arm"] == "F")),
        "S": dict(old_losses=[row["task"] for row in rows[1:3] if not row["safe"]],
                   old_safe=sum(row["safe"] for row in rows[1:3]),
                   recent_safe=sum(row["safe"] for row in rows[3:]),
                   recent_missing=sum(not row["safe"] for row in rows[3:])),
    }, native=5, physics=sum(row["physics"] for row in rows), commands=calls,
    optimizer=0, candidates={arm: candidates[arm] for arm in candidates},
    elapsed_s=time.monotonic() - start)
    assert result["physics"] <= 150759
    save(OUT / "main.json", dict(state="PASS", **result))


def audit_action(stop):
    start = time.monotonic()
    check_source_lock()
    main = read(OUT / "main.json")
    assert main["state"] == "PASS"
    logic = fresh_logic()
    check = ENGINE.runner.confirm_threads
    check()
    jobs, actors, candidates = jobs_and_actors(logic)
    rows = []
    for index, (arm, task) in enumerate(JOBS):
        check_deadline(stop)
        check()
        slot = SLOTS[jobs["tasks"][task]["job"]["case"]["step_cap"]]
        row = ENGINE.panel.read_episode(logic, actors[arm], OUT / f"episode_{index:02d}.npz",
                                        task, jobs["tasks"][task]["job"], record_slot=slot)
        rows.append(dict(row, arm=arm, policy_sha256=actors[arm].phash()))
    assert rows == main["rows"]
    save(OUT / "audit.json", dict(state="PASS", rows=rows, input_identity=identity(),
        elapsed_s=time.monotonic() - start, native=0, optimizer=0))


def register():
    assert not (DOC / "AUTHORIZATION.json").exists() and not OUT_ROOT.exists()
    DOC.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    auth = dict(id="CFS_COMPLETION_FROZEN_FS_20261202", state="REGISTERED_NOT_LAUNCHED",
        epoch=time.time(), native=5, physics=150759, commands=11, science_s=180,
        preflight_s=20, isolation_s=30, main_s=160, audit_s=15, backup_s=120,
        optimizer=0, actor_updates=0, value_updates=0, own_bytes=OWN_BYTES,
        admission_bytes=ADMISSION_BYTES, hard_bytes=HARD_BYTES,
        tasks=list(TASKS), jobs=[list(job) for job in JOBS],
        exclusions=["dev_task6_00 and derivatives", "dev_task6_23"],
        units=UNITS, source="Previously audited F and S candidates", storage=storage())
    save(DOC / "AUTHORIZATION.json", auth)
    save(DOC / "SOURCE_LOCK.json", source_lock())
    save(DOC / "REGISTERED_UNITS.json", dict(units=UNITS, actual_units_pending=True))


def run_mode(mode):
    stop = float(os.environ.get("STAGE_ACTION_STOP", time.time() + 180))
    DOC.mkdir(parents=True, exist_ok=True)
    save(DOC / f"ACTUAL_{mode.upper()}_LAUNCH_{time.time_ns()}.json",
         dict(unit=UNITS.get(mode), mode=mode, launch_epoch=time.time(),
              launch_monotonic=time.monotonic(), identity=identity()))
    if mode == "register":
        register()
    elif mode == "revalidate":
        revalidate()
    elif mode == "preflight":
        preflight()
    elif mode == "isolation":
        isolation()
    elif mode == "main":
        main_action(stop)
    elif mode == "audit":
        audit_action(stop)
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    mode = sys.argv[1]
    try:
        run_mode(mode)
    except BaseException:
        failure = DOC / f"{mode}_failure_{time.time_ns()}.json"
        failure.parent.mkdir(parents=True, exist_ok=True)
        failure.write_text(json.dumps(dict(state="FAILED", mode=mode,
            traceback=traceback.format_exc(), identity=identity()), indent=2) + "\n")
        raise
