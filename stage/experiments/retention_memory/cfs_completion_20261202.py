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
OUT_ROOT = ROOT / "stage/runs/t792_cfs_completion_retry"
OUT = OUT_ROOT / "execution"
FAILED_OUT_ROOT = ROOT / "stage/runs/t792_cfs_completion"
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
        ROOT / "stage/experiments/retention_memory/cfs_completion_control.py",
        ROOT / "stage/experiments/retention_memory/backup_cfs_completion.py",
        ROOT / "run_stage.sh",
        LOCK,
        PRIOR / "F.pt",
        PRIOR / "S.pt",
        PRIOR / "frozen.json",
    ]


def source_lock():
    # Retain the already checked transitive runtime, then bind this action's
    # entry point and candidates. The historical lock is never rewritten.
    previous = read(ROOT / "stage/docs/closeout_20261202/cfs_closed_loop/SOURCE_LOCK.json")
    current = {path: digest(ROOT / path) for path in previous}
    assert current == previous, "historical runtime/input changed"
    current.update({str(path.relative_to(ROOT)): digest(path) for path in source_files()})
    return current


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


def guard_files(event, args):
    if event != "open" or not isinstance(args[0], (str, bytes)):
        return
    path = Path(os.fsdecode(args[0])).absolute()
    if not path.is_relative_to(ROOT / "stage/runs"):
        return
    assert "dev_task6_00" not in str(path) and "dev_task6_23" not in str(path), "sealed task"
    if args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
        assert path.is_relative_to(OUT) or path == ROOT / "stage/runs/.stage_writer.lock", (
            "historical write", str(path))


def configure_runtime():
    ENGINE.affinity(14)
    original_check = ENGINE.runner.confirm_threads

    def check(narrow=False):
        IsolationEvidence.require_available(DOC, context="completion runtime")
        # Native initialization creates worker threads after the first check;
        # keep narrowing every later check so a newly created thread cannot
        # inherit the process-wide mask and overlap another line.
        return original_check(narrow=True)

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
        assert logic.L.M.digest(state) == candidates[arm]["state_sha256"]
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
    assert ENGINE.panel.collect.__globals__["OUT"] == logic.C.OUT == OUT
    def forbidden(*args, **kwargs):
        raise AssertionError("Frozen completion forbids training updates")
    logic.L.torch.Tensor.backward = logic.L.torch.optim.Adam.step = forbidden
    return logic


def revalidate():
    """Recheck the frozen contract without touching the native simulator."""
    start = time.monotonic()
    check_source_lock()
    logic = fresh_logic()
    check = ENGINE.runner.confirm_threads
    check()
    jobs, actors, candidates = jobs_and_actors(logic)
    assert jobs == read(DOC / "INPUT_CONTRACT.json")
    import frozen_native_setup
    native_configuration = frozen_native_setup.install(logic)
    def forbidden(*args, **kwargs):
        raise AssertionError("Zero-physics preflight forbids native start")
    logic.Native.start = forbidden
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
        native_configuration=native_configuration,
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
    assert jobs == read(DOC / "INPUT_CONTRACT.json")
    assert not list(OUT.glob("episode_*.npz"))
    assert not list(OUT.glob("partial_*.npz")) and not (OUT / "worker0").exists()
    storage()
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
        save(OUT / "command_01.json", dict(command="Native.start", epoch=time.time()))
        calls += 1
        logic.Native.start(0, stop)
        started = True
        check(narrow=True)
        save(OUT / "worker_identity.json", dict(identity(), actual_pid=os.getpid()))
        save(OUT / "POLICY_IDENTITIES.json", dict(stage_cpus=sorted(os.sched_getaffinity(0)),
            policy_hashes={arm: actors[arm].phash() for arm in actors}))
        for task in TASKS:
            check_deadline(stop)
            check()
            save(OUT / f"command_{calls + 1:02d}.json",
                 dict(command="zero_reset", task=task, epoch=time.time()))
            calls += 1
            result = ENGINE.panel.collect(logic, actors["S"], task,
                                         jobs["tasks"][task]["job"], 0, stop,
                                         cancel=True, check_resources=check,
                                         record_slot=SLOTS[jobs["tasks"][task]["job"]["case"]["step_cap"]])
            assert result == "ZERO_STEP_PASS"
            resets.append(dict(task=task, state=result))
        save(OUT / "RESET_PREFLIGHT.json", resets)
        for index, (arm, task) in enumerate(JOBS):
            check_deadline(stop)
            check()
            storage()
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
            print(json.dumps(dict(arm=arm, task=task, safe=row["safe"], physics=row["physics"])), flush=True)
    finally:
        if started:
            save(OUT / f"command_{calls + 1:02d}.json", dict(command="Native.close", epoch=time.time()))
            calls += 1
            logic.Native.close()
        writer.close()
    assert calls == 11 and len(rows) == 5
    result = dict(rows=rows, arms={
        "F": dict(scope="Only the previously interrupted recent item; combine with prior audited F rows",
                   old_measured=0, recent_measured=1,
                   recent_safe=sum(row["safe"] for row in rows if row["arm"] == "F"),
                   recent_failed=sum(not row["safe"] for row in rows if row["arm"] == "F")),
        "S": dict(old_losses=[row["task"] for row in rows[1:3] if not row["safe"]],
                   old_measured=2, recent_measured=2,
                   old_safe=sum(row["safe"] for row in rows[1:3]),
                   recent_safe=sum(row["safe"] for row in rows[3:]),
                   recent_failed=sum(not row["safe"] for row in rows[3:])),
    }, native=5, physics=sum(row["physics"] for row in rows), commands=calls,
    optimizer=0, candidates={arm: candidates[arm] for arm in candidates},
    storage=storage(), elapsed_s=time.monotonic() - start)
    assert result["physics"] <= 150759
    save(OUT / "main.json", dict(state="PASS", **result))


def audit_action(stop):
    start = time.monotonic()
    check_source_lock()
    main = read(OUT / "main.json") if (OUT / "main.json").exists() else None
    logic = fresh_logic()
    check = ENGINE.runner.confirm_threads
    check()
    jobs, actors, candidates = jobs_and_actors(logic)
    assert jobs == read(DOC / "INPUT_CONTRACT.json")
    def forbidden(*args, **kwargs):
        raise AssertionError("Independent audit forbids native start")
    logic.Native.start = forbidden
    rows = []
    partials = []
    for index, (arm, task) in enumerate(JOBS):
        check_deadline(stop)
        check()
        slot = SLOTS[jobs["tasks"][task]["job"]["case"]["step_cap"]]
        path = OUT / f"episode_{index:02d}.npz"
        if not path.exists():
            partial_path = OUT / f"partial_{index:02d}.npz"
            if partial_path.exists():
                partials.append(audit_partial(logic, actors[arm], partial_path, arm, task,
                                             jobs["tasks"][task]["job"], stop))
            continue
        row = ENGINE.panel.read_episode(logic, actors[arm], path,
                                        task, jobs["tasks"][task]["job"], record_slot=slot)
        row = dict(row, arm=arm, policy_sha256=actors[arm].phash())
        progress = OUT / f"progress_{index + 1:02d}.json"
        if progress.exists():
            assert row == read(progress)["row"]
        rows.append(row)
    if main:
        assert main["state"] == "PASS" and rows == main["rows"] and len(rows) == 5 and not partials
    save(OUT / "audit.json", dict(state="PASS", rows=rows, partials=partials,
        all_cases_complete=len(rows) == 5, missing_native=5-len(rows),
        evaluated_physics=sum(r["physics"] for r in rows)+sum(p["charged_steps"] for p in partials),
        attempted_worker_commands=len(list(OUT.glob("command_*.json"))),
        input_identity=identity(), elapsed_s=time.monotonic() - start, native=0, optimizer=0))


def audit_partial(logic, actor, path, arm, task, job, stop):
    record = ENGINE.panel.restore_record(logic, logic.load(path))
    result = logic.record_audit.structure(record, allow_partial=True, autonomous_task=task,
                                          step_cap=job["case"]["step_cap"])
    assert result["state"] == "PARTIAL_PRESERVED"
    assert record["policy"].item() == actor.phash()
    assert not record["ownership"].any() and not record["stochastic"].any()
    initial = job["initial_contract"]
    assert hashlib.sha256(record["initial"].tobytes()).hexdigest() == initial["integration_sha256"]
    assert record["scene"].item() == initial["scene_sha256"]
    assert logic.same(record["goal"], logic.np.array(initial["goal_xy"]))
    if len(record["states"]):
        assert hashlib.sha256(record["states"][0].tobytes()).hexdigest() == initial["initial120_sha256"]
    actor.reset_noise(); actor.sample = False; actor.rng = None
    hidden = None
    with logic.L.torch.no_grad():
        for index, state in enumerate(record["states"]):
            check_deadline(stop)
            before = logic.np.zeros(64) if hidden is None else hidden[0, 0].numpy()
            assert logic.same(before, record["hidden_before"][index])
            command, _, hidden, _ = actor.step(logic.L.torch.from_numpy(state[None]), hidden)
            assert logic.same(command[0].numpy(), record["actions"][index])
            for key in ("innovations", "raw_actions", "atom", "locations", "logp", "stochastic"):
                assert logic.same(logic.np.asarray(actor.tape[-1][key]), logic.np.asarray(record[key][index]))
    committed, charged = int(record["native_counts"].sum()), int(record["steps_charged"])
    elapsed = float(record["final_native_integration"][0]-record["initial_native_integration"][0])
    assert committed <= charged <= committed+100 and abs(elapsed-.002*charged) < 1e-9
    return dict(result, raw_sha256=digest(path), task=task, arm=arm, charged_steps=charged,
                committed_steps=committed, causal_committed_prefix="PASS",
                terminal_safety="MISSING_ADMINISTRATIVE_CENSOR")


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
    stop = float(os.environ["STAGE_ACTION_STOP"])
    def deadline(*args):
        raise TimeoutError("completion service deadline or interruption")
    signal.signal(signal.SIGTERM, deadline)
    signal.signal(signal.SIGINT, deadline)
    sys.addaudithook(guard_files)
    if mode != "register":
        unit = UNITS["preflight" if mode == "revalidate" else mode]
        assert unit in identity()["cgroup"].split("/"), "actual service cgroup required"
        assert set(identity()["cpus"]) <= set(range(8, 16))
    DOC.mkdir(parents=True, exist_ok=True)
    save(DOC / f"ACTUAL_{mode.upper()}_LAUNCH_{time.time_ns()}.json",
         dict(unit=UNITS.get("preflight" if mode == "revalidate" else mode), mode=mode, launch_epoch=time.time(),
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
