"""Bounded Stage safety PPO pilot, with zero-physics admission and paired commits."""

from contextlib import ExitStack, redirect_stdout
import fcntl
import json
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

import memory_weighted_southwest_apron_driver as service


ROOT = service.ROOT
ENTRY = Path(__file__).resolve()
DOC_BASE = ROOT / service.DOC
RUN_BASE = ROOT / service.RUN
NAME = "safety_ppo_paired_pilot"
FIRST_DOC, FIRST_RUN = DOC_BASE / NAME, RUN_BASE / NAME
FIRST_PREP = FIRST_RUN.with_name(NAME + "_preflight")
AFFINITY = NAME + "_affinity_recovery"
AFFINITY_DOC, AFFINITY_RUN = DOC_BASE / AFFINITY, RUN_BASE / AFFINITY
AFFINITY_PREP = AFFINITY_RUN.with_name(AFFINITY + "_preflight")
RECOVERY = NAME + "_launch_recovery"
DOC, RUN = DOC_BASE / RECOVERY, RUN_BASE / RECOVERY
PREP = RUN.with_name(RECOVERY + "_preflight")
DRAFT = DOC_BASE / "SAFETY_PPO_PAIRED_PILOT_PREREG_DRAFT.md"
HISTORICAL = DOC_BASE / "t786_prefix_ppo_replication_02" / "AUTHORIZATION.json"
RECEIPT = ROOT / "stage/runs/t817_direction_control/safety_ppo_zero_physics_preflight_recovery/RESULT.json"
HISTORICAL_SHA = "0a57cd58d26c36734ef23c3b577bbb52887d8de54e97c1391fde56f329dc0e8c"
MODEL_SHA = "2ce98eb607d9806ba9aa497e1d98b3b69ed869ccd7196051aad2d34d656fb45c"
UNIT = "stage-safety-ppo-paired-pilot-launch-recovery"
ARMS = {"ordinary": (8, 9, 12), "safety": (10, 11, 13)}
SEED, CAP, MAX_ATTEMPTS = 2026121240, 34_697, 36
MAX_STEPS, LIMIT, FILE_LIMIT = MAX_ATTEMPTS * CAP, 192 * 2**20, 8 * 2**20
EPISODE_LIMIT = 5_000_000
METADATA_ALLOWANCE = 20 * 2**20
POSITIONS = (8, 9, 10, 11, 12, 13, 15)
read, sha = service.read, service.file_sha


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def write(path, value):
    pending = path.with_suffix(".writing")
    with pending.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    pending.rename(path)


def tree_bytes(path):
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def config():
    require(sha(HISTORICAL) == HISTORICAL_SHA, "historical contract SHA")
    old = read(HISTORICAL)
    train = [[dict(id=f"train_{batch}_{key}_{sample}", key=key, prefix=0,
                   seed=SEED + 4 * (batch - 1) + 2 * index + sample)
              for index, key in enumerate(("north", "south")) for sample in (1, 2)]
             for batch in (1, 2)]
    jobs = [job for group in train for job in group] + old["evaluate"]
    require(len({job["id"] for job in jobs}) * len(ARMS) == MAX_ATTEMPTS, "attempt schedule")
    return dict(policies=old["policies"], height_domain=old["height_domain"],
                sources=old["sources"], train=train, evaluate=old["evaluate"],
                max_native=MAX_ATTEMPTS, max_physics=MAX_STEPS, run_bytes_max=LIMIT,
                max_file_bytes=FILE_LIMIT, transport_admission_limit_s=40,
                transport_limit_s=150, staging="RAM bundles")


def state_dir(work, arm, batch):
    return work / "commits" / f"batch_{batch}" / arm


def identity(pid, cpu, unit):
    proc = Path("/proc") / str(pid)
    cgroup = (proc / "cgroup").read_text().strip()
    tids = sorted(int(task.name) for task in (proc / "task").iterdir())
    require("/stageovernight.slice/" in cgroup and cgroup.endswith(f"/{unit}.service"), cgroup)
    require(tids and all(os.sched_getaffinity(tid) == {cpu} for tid in tids), f"CPU affinity {pid}/{cpu}")
    ticks = service.startticks(pid)
    require(ticks is not None, "missing startticks")
    return dict(pid=pid, startticks=ticks, cpu=cpu, tids=tids, cgroup=cgroup)


def prepare_logic(stack, cpu, mode):
    real = os.sched_setaffinity

    def pin(pid, requested):
        require(pid in (0, os.getpid()) and set(requested) <= set(range(8, 16)), "legacy affinity request")
        real(pid, {cpu})

    stack.enter_context(patch.object(os, "sched_setaffinity", pin))
    import mujoco
    import numpy as np
    import safety_ppo_zero_physics_preflight as kernel
    import memory_weighted_t786_prefix_ppo_recovery as historical
    from g_seed0_pressure import modules

    prior = historical.prior
    stack.enter_context(patch.object(prior, "SEED", SEED))
    stack.enter_context(patch.object(prior.extended, "check_row", historical.adapted_row))
    _, logic, _, _ = modules()
    learner, torch = logic.L, logic.L.torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    require(torch.are_deterministic_algorithms_enabled() and not torch.cuda.is_initialized(), "Torch runtime")
    if mode != "collector":
        for name in ("mj_step", "mj_step1", "mj_step2", "mj_forward", "mj_resetData", "MjModel", "MjData"):
            stack.enter_context(patch.object(mujoco, name, prior.core.forbid))

    if mode in ("collector", "probe"):
        import t665_native
        stack.enter_context(patch.object(t665_native.G, "_real_affinity", pin))
        historical_start = logic.Native.start

        def start_on_slot(historical_index, end):
            require(historical_index == 6, "unexpected native factory entry")
            return historical_start(cpu - 8, end)

        stack.enter_context(patch.object(logic.Native, "start", start_on_slot))
    else:
        stack.enter_context(patch.object(logic.Native, "start", prior.core.forbid))
    return prior, historical, kernel, logic, learner, torch, np


def make_state(env, auth, checkpoint=None):
    prior, _, kernel, logic, learner, torch, _ = env
    obj, fixed = prior.make(learner, logic, auth)
    if checkpoint is not None:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        learner.set_adapters(obj[0], saved["adapters"])
        obj[1].load_state_dict(saved["value"])
        obj[2].load_state_dict(saved["actor_opt"])
        obj[3].load_state_dict(saved["value_opt"])
        kernel.same_bits(torch, prior.snapshot(obj), saved)
    else:
        require(obj[0].phash() == auth["policies"][1] and not obj[2].state and not obj[3].state,
                "common T786 and empty Adam")
    return obj, fixed


def episode_inputs(env, auth, job, actor, folder, guard):
    prior, historical, kernel, _, _, torch, np = env
    record = prior.source(auth, job["key"], True)
    root = record[0]
    account = read(folder / "ACCOUNT.json")
    physics = prior.pair.load_npz(folder / "physics.npz")
    flags, poses = physics["flags"], physics["poses"]
    require(flags.dtype == np.uint8 and np.isin(flags, (0, 1)).all() and len(flags) == account["physics"],
            "raw flags")
    collision, arrival, timeout, contact = map(bool, flags[-1])
    distance = float(np.linalg.norm(poses[:2, -1] - root["goal"]))
    last = account["last_step"]
    cost = kernel.collision_cost(steps=len(flags), cap=CAP, complete=(folder / "episode.npz").is_file(),
                                collision=collision, arrival=arrival, timeout=timeout, contact=contact,
                                in_goal=distance <= .20, early_contact=bool(flags[:-1, [0, 3]].any()),
                                administrative=False, boundary=bool(last["boundary_sides"]),
                                posture=bool(last["domain"]))
    require(not (timeout and (collision or arrival)), "contradictory native terminal flags")
    with ExitStack() as stack:
        if collision and arrival and cost == 1:
            original = prior.pair.load_npz
            raw_episode = original(folder / "episode.npz")
            require(raw_episode["end_flags"][-1].tolist() == flags[-1, :3].tolist()
                    and last["raw_arrival"] and last["raw_collision"], "joint event evidence")

            def normalize(path):
                value = original(path)
                if path == folder / "physics.npz":
                    value["flags"][-1, 1] = 0
                if path == folder / "episode.npz":
                    value["end_flags"][-1, 1] = 0
                return value

            original_read = prior.cycle.read

            def normalize_account(path):
                record = original_read(path)
                if path == folder / "ACCOUNT.json":
                    record["last_step"]["raw_arrival"] = False
                return record

            stack.enter_context(patch.object(prior.pair, "load_npz", normalize))
            stack.enter_context(patch.object(prior.cycle, "read", normalize_account))
        row, group = prior.verify(auth, "audit", job, actor, torch, folder, guard, record)
    if cost is not None:
        require(cost == int(row["outcome"] == "collision")
                and row["outcome"] in ("arrival", "collision", "timeout"), "terminal classifier agreement")
    row.update(cost=cost, final_distance_m=distance, raw_terminal_flags=flags[-1].tolist())
    return row, group


def episode_folder(work, arm, job):
    path = work / arm / job["id"]
    path.mkdir()
    return path


def collect_episode(env, auth, work, setup, arm, job, batch, guard):
    prior, historical, _, logic, _, torch, _ = env
    folder = episode_folder(work, arm, job)
    record = prior.source(auth, job["key"], True)
    previous = state_dir(work, arm, batch) / "model.pt" if batch else None
    obj, _ = make_state(env, auth, previous)
    actor = obj[0]
    _, session_type, worker = setup
    guard()
    write(folder / "ATTEMPT.json", dict(job, policy=actor.phash(), reset=record[1]))
    session = historical.open_session(job["key"], record[0], session_type, worker, guard, True, folder)
    try:
        prior.collect(auth, "audit", job, actor, torch, session, worker, folder, record, guard)
    finally:
        session.close()
    require(tree_bytes(folder) <= EPISODE_LIMIT, "episode evidence size")
    return dict(physics=read(folder / "ACCOUNT.json")["physics"])


def prepare_batch(env, auth, work, arm, batch, guard):
    preceding = state_dir(work, arm, batch - 1) if batch > 1 else None
    obj, fixed = make_state(env, auth, preceding / "model.pt" if preceding else None)
    rows, groups = zip(*(episode_inputs(env, auth, job, obj[0], work / arm / job["id"], guard)
                         for job in auth["train"][batch - 1]), strict=True)
    before = read(preceding / "UPDATE.json")["lambda_after"] if preceding else 0.
    return obj, fixed, rows, groups, before


def compare_first_batch(work, auth):
    # The matching statement covers original bytes before the first policy update.
    for job in auth["train"][0]:
        folders = [work / arm / job["id"] for arm in ARMS]
        for name in ("ATTEMPT.json", "ACCOUNT.json", "commands.npz", "physics.npz", "episode.npz"):
            require(sha(folders[0] / name) == sha(folders[1] / name), f"initial pair differs: {job['id']}/{name}")


def validate_batch(rows):
    require(len(rows) == 4 and all(r["outcome"] in ("arrival", "collision", "timeout")
                                   and r["cost"] in (0, 1) for r in rows), "invalid paired batch")


def apply_batch(env, arm, prepared, guard):
    prior, _, kernel, _, learner, _, _ = env
    obj, fixed, rows, groups, before = prepared
    validate_batch(rows)
    costs = [row["cost"] for row in rows]
    outcomes = [row["outcome"] for row in rows]
    observed, projected = kernel.batch_multiplier(costs, before, .5)
    used = projected if arm == "safety" else 0.
    if arm == "ordinary":
        meta = prior.update(obj, learner, groups, outcomes, fixed, guard)
    else:
        meta = kernel.safety_update(obj, learner, groups, outcomes, costs, used, fixed, guard)
    saved = prior.snapshot(obj)
    meta.update(costs=costs, collision_fraction=observed, lambda_before=before, lambda_after=used,
                state_sha256=learner.M.digest(saved))
    return saved, meta


def acceptance(tables):
    ordered = list(tables["ordinary"])
    require(len(ordered) == 10 and ordered == list(tables["safety"]), "fixed matched panel")
    counts = {arm: {out: list(rows.values()).count(out) for out in ("arrival", "collision", "timeout")}
              for arm, rows in tables.items()}
    complete = all(sum(count.values()) == 10 for count in counts.values())
    ordinary, safety = (counts[key] for key in ARMS)
    retained = all(tables["safety"][key] == "arrival" for key in ("eval_central_held", "eval_three_posts_held"))
    loss = ordinary["collision"] - safety["collision"]
    return dict(complete=complete, counts=counts, collision_difference=loss,
                safe_arrival_difference=safety["arrival"] - ordinary["arrival"],
                retained_both=retained,
                pass_gate=complete and loss >= 2 and safety["arrival"] >= ordinary["arrival"] and retained)


def offline_fixtures(env, auth, arm, guard):
    prior, _, kernel, _, learner, torch, _ = env
    old = read(HISTORICAL)
    folder = RUN_BASE / "t786_prefix_ppo_replication_02" / "audit"
    jobs = [dict(job, prefix=0) for job in old["train"][0]]
    old_paths = [folder / job["id"] / name for job in jobs
                 for name in ("ATTEMPT.json", "ACCOUNT.json", "commands.npz", "physics.npz", "episode.npz")]
    fixture_index = prior.cycle.verified_index(HISTORICAL.parent, old_paths)
    obj, fixed = make_state(env, auth)
    initial = learner.M.digest(prior.snapshot(obj))
    rows, groups = zip(*(episode_inputs(env, old, job, obj[0], folder / job["id"], guard)
                         for job in jobs), strict=True)
    require([row["cost"] for row in rows] == [1, 1, 1, 0], "positive cost fixture")
    before, steps = 0., []
    for _ in range(2):
        with torch.no_grad():
            rebased = []
            for group in groups:
                loc = learner.M.location(obj[0], group)
                rebased.append(dict(group, loc=loc, raw=loc + (group["raw"] - group["loc"])))
        _, meta = apply_batch(env, arm, (obj, fixed, rows, rebased, before), guard)
        before = meta["lambda_after"]
        steps.append(meta)
    require([m["lambda_after"] for m in steps] == ([.25, .5] if arm == "safety" else [0., 0.]),
            "two-batch multiplier")
    return dict(initial=initial, batches=steps, synthetic=kernel.synthetic_checks(torch),
                fixture_paths=[str(path.relative_to(ROOT)) for path in [*old_paths, *fixture_index]])


def command_guard(work, cpu, startticks, deadline, allows_physics):
    def guard(physical=False):
        require(time.time() < deadline and not (work / "STOP").exists(), "deadline or stop")
        if physical:
            require(allows_physics, "physics denied in offline role")
            return
        require(service.startticks(os.getpid()) == startticks, "worker identity")
        require(os.sched_getaffinity(0) == {cpu}, "worker affinity")
    return guard


def worker(cpu, work, unit, preflight):
    resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_LIMIT, FILE_LIMIT))
    who = identity(os.getpid(), cpu, unit)
    auth = config()
    role = "offline" if cpu >= 12 else ("probe" if preflight else "collector")
    stack = ExitStack()
    setup = None
    with stack, redirect_stdout(sys.stderr):
        env = prepare_logic(stack, cpu, role)
        prior, _, _, logic, _, torch, _ = env
        working = work / f"cpu_{cpu}"
        working.mkdir()
        write(working / "READY.json", dict(identity(os.getpid(), cpu, unit),
              threads=[torch.get_num_threads(), torch.get_num_interop_threads()]))
        for line in sys.stdin:
            req = json.loads(line)
            if req["kind"] == "stop":
                break
            deadline = req["deadline"]

            guard = command_guard(work, cpu, who["startticks"], deadline, role == "collector")

            response = working / f"{req['serial']}.json"
            try:
                guard()
                kind = req["kind"]
                if kind == "probe":
                    try:
                        guard(physical=True)
                    except RuntimeError as exc:
                        require(str(exc) == "physics denied in offline role", str(exc))
                    else:
                        raise RuntimeError("offline role did not block physical guard")
                    # Exercise the native callback signature without making a simulator call.
                    command_guard(work, cpu, who["startticks"], deadline, True)(physical=True)
                    slot_binding = None
                    if role == "probe":
                        class BeforeFactory(Exception):
                            pass

                        def intercept(path):
                            raise BeforeFactory
                        with patch.object(logic.Native.C, "read", intercept):
                            try:
                                logic.Native.start(6, deadline)
                            except BeforeFactory:
                                slot_binding = cpu - 8
                            else:
                                raise RuntimeError("native factory guard was not exercised")
                    result = dict(identity=identity(os.getpid(), cpu, unit), native_initializations=0,
                                  physical_guard_signature_verified=True, offline_physics_blocked=True,
                                  legacy_slot_index=slot_binding)
                elif kind == "fixture":
                    require(preflight and cpu in (12, 13), "fixture role")
                    result = offline_fixtures(env, auth, req["arm"], guard)
                elif kind == "collect":
                    require(not preflight and cpu in ARMS[req["arm"]][:2], "collector role")
                    if setup is None:
                        with prior.no_backward_guard(torch):
                            _, *setup = prior.native.setup(working, deadline)
                        # The native setup returns runtime metadata, session class and worker.
                        guard()
                    result = collect_episode(env, auth, work, setup, req["arm"], req["job"],
                                             req["checkpoint_batch"], guard)
                elif kind == "prepare":
                    require(not preflight and cpu == ARMS[req["arm"]][2], "update role")
                    prepared = prepare_batch(env, auth, work, req["arm"], req["batch"], guard)
                    validate_batch(prepared[2])
                    result = dict(rows=prepared[2])
                elif kind == "update":
                    require(not preflight and cpu == ARMS[req["arm"]][2], "update role")
                    saved, meta = apply_batch(env, req["arm"], prepared, guard)
                    stage = work / "pending" / f"batch_{req['batch']}" / req["arm"]
                    stage.mkdir(parents=True)
                    with (stage / "model.pt").open("xb") as out:
                        torch.save(saved, out)
                    write(stage / "UPDATE.json", meta)
                    result = meta
                elif kind in ("audit", "audit_fixture"):
                    require(cpu == 15 and (kind == "audit_fixture") == preflight, "audit role")
                    import safety_ppo_paired_pilot_audit as audit
                    result = (audit.preflight(env, auth, work, guard) if preflight
                              else audit.audit(env, auth, work, guard))
                else:
                    raise ValueError(kind)
                guard()
                write(response, dict(state="PASS", result=result))
            except Exception:
                write(response, dict(state="FAILED", error=traceback.format_exc()))
                break
        if setup is not None:
            require(logic.Native.close() == os.getpid(), "native worker close")


class Fleet:
    def __init__(self, work, unit, preflight, resources):
        self.work = work
        self.unit = unit
        self.preflight = preflight
        self.resources = resources
        self.children = {}
        self.identities = {}
        self.serial = 0

    def __enter__(self):
        try:
            for cpu in POSITIONS:
                with (self.work / f"cpu_{cpu}.log").open("xb") as out:
                    self.children[cpu] = subprocess.Popen(
                        ["taskset", "-c", str(cpu), sys.executable, "-B", str(ENTRY),
                         "worker", str(cpu), str(self.work), self.unit, str(int(self.preflight))],
                        stdin=subprocess.PIPE, stdout=out, stderr=subprocess.STDOUT,
                        text=True, cwd=ROOT,
                    )
            return self
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    def check(self, deadline):
        require(time.time() < deadline, "wall-clock cap")
        conflicts = self.resources.overlapping_pids()
        if any(conflicts.values()):
            paused = [child for child in self.children.values() if child.poll() is None]
            for child in paused:
                child.send_signal(signal.SIGSTOP)
            with (self.work / "RESOURCE_PAUSES.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(event="pause", conflicts=conflicts, time=time.time())) + "\n")
            duration = self.resources.wait_for_clear_cores(deadline)
            for child in paused:
                if child.poll() is None:
                    child.send_signal(signal.SIGCONT)
            with (self.work / "RESOURCE_PAUSES.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(event="resume", isolated_seconds=duration,
                                             time=time.time())) + "\n")
        for cpu, child in self.children.items():
            if child.poll() is not None:
                response = self.work / f"cpu_{cpu}" / f"{self.serial}.json"
                detail = read(response).get("error") if response.is_file() else None
                raise RuntimeError(detail or f"CPU {cpu} worker exited {child.returncode}")
            if cpu in self.identities:
                now = identity(child.pid, cpu, self.unit)
                require(now["startticks"] == self.identities[cpu]["startticks"], "worker replaced")
        require(tree_bytes(self.work) <= MAX_ATTEMPTS * EPISODE_LIMIT + METADATA_ALLOWANCE,
                "bounded local evidence")

    def ready(self, deadline):
        paths = {cpu: self.work / f"cpu_{cpu}" / "READY.json" for cpu in self.children}
        while not all(path.is_file() for path in paths.values()):
            self.check(deadline)
            time.sleep(.15)
        for cpu, path in paths.items():
            info = read(path)
            require(info["pid"] == self.children[cpu].pid and info["cpu"] == cpu
                    and info["threads"] == [1, 1], "worker setup receipt")
            self.identities[cpu] = info
        self.check(deadline)
        return self.identities

    def call(self, requests, deadline, on_done=None):
        self.check(deadline)
        self.serial += 1
        paths = {}
        for cpu, request in requests.items():
            child = self.children[cpu]
            print(json.dumps(dict(request, serial=self.serial, deadline=deadline)),
                  file=child.stdin, flush=True)
            paths[cpu] = self.work / f"cpu_{cpu}" / f"{self.serial}.json"
        results = {}
        while len(results) < len(paths):
            require(time.time() < deadline, "wall-clock cap while waiting")
            for cpu, path in paths.items():
                if cpu in results or not path.is_file():
                    continue
                result = read(path)
                require(result["state"] == "PASS", result.get("error", "worker failure"))
                results[cpu] = result["result"]
                if on_done is not None:
                    on_done(cpu, results[cpu])
            self.check(deadline)
            if len(results) < len(paths):
                time.sleep(.15)
        return results

    def __exit__(self, kind, error, stack):
        if kind:
            (self.work / "STOP").touch()
        for child in self.children.values():
            try:
                print('{"kind":"stop"}', file=child.stdin, flush=True)
                child.stdin.close()
            except (BrokenPipeError, OSError):
                pass
        deadline = time.monotonic() + 2.
        for child in self.children.values():
            try:
                child.wait(timeout=max(0., deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        if not kind:
            require(all(child.returncode == 0 for child in self.children.values()), "worker shutdown failed")


class Ledger:
    """Reserve a full episode before dispatch and settle only against original accounting."""

    def __init__(self):
        self.started = set()
        self.pending = {}
        self.physics = 0

    def reserve(self, arm, job):
        key = (arm, job["id"])
        require(key not in self.started and len(self.started) < MAX_ATTEMPTS, "attempt cap or duplicate")
        require(self.physics + CAP * (len(self.pending) + 1) <= MAX_STEPS, "physical allocation cap")
        self.started.add(key)
        self.pending[key] = CAP

    def settle(self, arm, job, physics):
        key = (arm, job["id"])
        require(type(physics) is int and 0 < physics <= self.pending[key], "episode physics charge")
        del self.pending[key]
        self.physics += physics


def dispatch(fleet, ledger, jobs, checkpoint_batch, deadline):
    for offset in range(0, len(jobs), 2):
        wanted = {cpu: (arm, job)
                  for arm, slots in ARMS.items()
                  for cpu, job in zip(slots[:2], jobs[offset:offset + 2])}
        requests = {}
        for cpu, (arm, job) in wanted.items():
            ledger.reserve(arm, job)
            requests[cpu] = dict(kind="collect", arm=arm, job=job, checkpoint_batch=checkpoint_batch)

        def charge(cpu, result):
            ledger.settle(*wanted[cpu], result["physics"])

        fleet.call(requests, deadline, charge)


def run_preflight(fleet, auth, stop):
    require(MAX_STEPS == 1_249_092 and 18 * CAP * 2 == MAX_STEPS, "fixed budgets")
    require(MAX_ATTEMPTS * EPISODE_LIMIT + METADATA_ALLOWANCE < LIMIT, "worst local capacity")
    ledger = Ledger()
    for phase in [*auth["train"], auth["evaluate"]]:
        for arm in ARMS:
            for job in phase:
                ledger.reserve(arm, job)
                ledger.settle(arm, job, CAP)
    require(ledger.physics == MAX_STEPS and len(ledger.started) == MAX_ATTEMPTS, "ledger upper endpoint")
    for name, operation in (
        ("excess attempt", lambda: ledger.reserve("ordinary", {"id": "excess"})),
        ("missing cost", lambda: validate_batch([{"outcome": "missing", "cost": None}] * 4)),
    ):
        try:
            operation()
        except RuntimeError:
            continue
        raise RuntimeError(f"failed stop injection: {name}")
    for arm in ARMS:
        fixture_folder = episode_folder(fleet.work, arm, auth["train"][0][0])
        require(fixture_folder.parent == fleet.work / arm, "native attempt path")
    probes = fleet.call({c: {"kind": "probe"} for c in POSITIONS}, stop)
    fixtures = fleet.call({cpus[2]: dict(kind="fixture", arm=arm) for arm, cpus in ARMS.items()}, stop)
    original, safety = fixtures[12], fixtures[13]
    require(original["initial"] == safety["initial"], "different exact initial states")
    require(all(a["after"] != b["after"] for a, b in zip(original["batches"], safety["batches"], strict=True)),
            "unused collision constraint")
    write(fleet.work / "FIXTURES.json", fixtures)
    cold = fleet.call({15: {"kind": "audit_fixture"}}, stop)[15]
    require(cold["verified"], "independent preflight")
    pins = dict(read(HISTORICAL)["inputs_sha256"])
    originals = {ENTRY, ENTRY.with_name("safety_ppo_paired_pilot_audit.py"), DRAFT, HISTORICAL, RECEIPT,
                 ENTRY.with_name("safety_ppo_zero_physics_preflight.py"),
                 ENTRY.with_name("three_arm_backup.py"),
                 ROOT / "stage/experiments/completed_run_sync/sync.py"}
    originals.update(ROOT / p for p in original["fixture_paths"])
    first = FIRST_PREP.with_name(FIRST_PREP.name + "_initial")
    originals.update(first / name for name in ("RESULT.json", "entry_at_initial_preflight.py"))
    first_failure = read(FIRST_RUN / "RESULT.json")
    require(first_failure["state"] == "FAILED" and first_failure["native_attempts"] == 0
            and first_failure["native_physics_upper"] == 0, "initial attempt consumed scientific budget")
    require([probes[cpu]["legacy_slot_index"] for cpu in (8, 9, 10, 11)] == [0, 1, 2, 3],
            "four legacy native slots")
    originals.update((FIRST_PREP / "RESULT.json", FIRST_DOC / "AUTHORIZATION.json",
                      FIRST_RUN / "RESULT.json", FIRST_RUN / "entry_at_affinity_failure.py"))
    layout_failure = read(AFFINITY_RUN / "RESULT.json")
    require(layout_failure["state"] == "FAILED" and layout_failure["native_attempts"] == 0
            and layout_failure["native_physics_upper"] == 0, "layout failure consumed scientific budget")
    originals.update((AFFINITY_PREP / "RESULT.json", AFFINITY_DOC / "AUTHORIZATION.json",
                      AFFINITY_RUN / "RESULT.json", AFFINITY_RUN / "entry_at_layout_failure.py"))
    overlap = PREP.with_name(PREP.name + "_overlap")
    require(read(overlap / "RESULT.json")["state"] == "FAILED", "previous overlap receipt")
    originals.update(overlap / name for name in ("RESULT.json", "entry_at_resource_stop.py"))
    parent = read(RECEIPT)
    require(parent["source_sha256"] == sha(ENTRY.with_name("safety_ppo_zero_physics_preflight.py"))
            and parent["state"] == "PASS", "historical preflight provenance")
    for path in originals:
        pins[str(path.relative_to(ROOT))] = sha(path)
    verify_pins(pins)
    return dict(affinity=probes, independent=cold, inputs_sha256=pins, initial=original["initial"],
                native_initializations=0, native_physics_steps=0, persistent_updates=0,
                raw_and_ram_archive_ceiling=MAX_ATTEMPTS * EPISODE_LIMIT + METADATA_ALLOWANCE,
                optimizer_ram_steps_fixtures=dict(main_actor=16, main_value=64,
                                                  audit_actor=16, audit_value=64))


def run_science(fleet, auth, hard_stop):
    work = fleet.work
    science_stop = min(hard_stop - 150, time.time() + 500)
    ledger = Ledger()
    for batch, jobs in enumerate(auth["train"], 1):
        dispatch(fleet, ledger, jobs, batch - 1, science_stop)
        if batch == 1:
            compare_first_batch(work, auth)
        fleet.call({cpus[2]: dict(kind="prepare", arm=arm, batch=batch) for arm, cpus in ARMS.items()},
                   science_stop)
        result = fleet.call(
            {cpus[2]: dict(kind="update", arm=arm, batch=batch) for arm, cpus in ARMS.items()}, science_stop)
        require(all(row["actor_updates"] == 4 and row["value_updates"] == 16 for row in result.values()),
                "fixed optimizer count")
        committed = work / "commits" / f"batch_{batch}"
        committed.parent.mkdir(exist_ok=True)
        (work / "pending" / f"batch_{batch}").rename(committed)
        print(f"Paired batch {batch} committed, {ledger.physics} native steps", flush=True)
    dispatch(fleet, ledger, auth["evaluate"], 2, science_stop)
    require(not ledger.pending and len(ledger.started) == MAX_ATTEMPTS, "complete science ledger")
    write(work / "NATIVE_ACCOUNT.json", dict(physical_steps=ledger.physics, native_attempts=len(ledger.started)))
    audited = fleet.call({15: {"kind": "audit"}}, min(hard_stop - 5, time.time() + 145))[15]
    require(audited["physical_steps"] == ledger.physics and audited["native_attempts"] == len(ledger.started),
            "independent ledger mismatch")
    return audited


def verify_pins(pins):
    for name, digest in pins.items():
        path = ROOT / name
        require(path.is_relative_to(ROOT) and path.resolve().is_relative_to(ROOT)
                and path.is_file() and sha(path) == digest, f"locked input changed: {name}")


def contract():
    auth = read(DOC / "AUTHORIZATION.json")
    passed = read(PREP / "RESULT.json")
    require(auth["preflight_sha256"] == sha(PREP / "RESULT.json") and passed["state"] == "PASS",
            "official preflight")
    require(auth["inputs_sha256"] == passed["result"]["inputs_sha256"]
            and all(auth[key] == value for key, value in config().items()), "formal contract")
    verify_pins(auth["inputs_sha256"])
    return auth


def supervise(preflight):
    import supervise_model_validation as resources

    work, unit = (PREP, UNIT + "-preflight") if preflight else (RUN, UNIT)
    who = identity(os.getpid(), 14, unit)
    resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_LIMIT, FILE_LIMIT))
    started = time.time()
    hard_stop = started + (240 if preflight else 770)
    mode = "preflight" if preflight else "native"
    with (RUN_BASE / "dinner_model.lock").open("r+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        work.mkdir()
        for arm in ARMS:
            (work / arm).mkdir()
        status = dict(state="FAILED", mode=mode, supervisor=who)
        try:
            props = service.properties(unit + ".service", ("CPUAffinity", "MainPID", "MemorySwapMax",
                                                           "AllowedCPUs", "InvocationID"))
            require(props["MainPID"] == str(os.getpid()) and props["CPUAffinity"] == "8-15"
                    and props["AllowedCPUs"] == "8-15" and props["MemorySwapMax"] == "0", "Stage service properties")
            status["service"] = props
            active = subprocess.check_output(["systemctl", "--user", "list-units", "stage-*.service",
                                             "--state=active,activating,deactivating", "--no-legend", "--plain"], text=True)
            require([line.split()[0] for line in active.splitlines() if line.strip()] == [unit + ".service"],
                    "conflicting active Stage service")
            used = int(subprocess.check_output(["du", "-sb", str(resources.RUNS)]).split()[0])
            require(used + LIMIT + 128 * 2**20 < int(9.95 * 2**30)
                    and shutil.disk_usage(ROOT).free >= 40 * 2**30, "Stage disk reserve")
            auth = config() if preflight else contract()
            status["clear_seconds"] = resources.wait_for_clear_cores(started + 120)
            write(work / "START.json", dict(status, initial_native_attempts=0))
            with Fleet(work, unit, preflight, resources) as fleet:
                status["worker_identities"] = fleet.ready(min(hard_stop - 150, time.time() + 40))
                status["result"] = (run_preflight(fleet, auth, hard_stop - 5) if preflight
                                    else run_science(fleet, auth, hard_stop))
            status["state"] = "PASS"
        except BaseException:
            status["error"] = traceback.format_exc()
            print(status["error"], file=sys.stderr, flush=True)
        finally:
            if not preflight:
                attempts = sorted(work.glob("*/*/ATTEMPT.json"))
                known = []
                for path in attempts:
                    account = path.with_name("ACCOUNT.json")
                    known.append(read(account)["physics"] if account.exists() else None)
                status["native_attempts"] = len(attempts)
                status["native_physics_lower"] = sum(x for x in known if x is not None)
                status["native_physics_upper"] = sum(x if x is not None else CAP for x in known)
            write(work / "RESULT.json", status)
    return int(status["state"] != "PASS")


def register():
    require(os.sched_getaffinity(0) == {14}, "registration CPU")
    require(not DOC.exists() and not RUN.exists(), "already registered or attempted")
    passed = read(PREP / "RESULT.json")
    require(passed["state"] == "PASS" and passed["result"]["native_physics_steps"] == 0, "official preflight")
    rows = [passed["supervisor"], *passed["worker_identities"].values()]
    require(all(service.startticks(row["pid"]) != row["startticks"] for row in rows), "preflight still active")
    verify_pins(passed["result"]["inputs_sha256"])
    auth = config()
    auth.update(state="REGISTERED", unit=UNIT + ".service", preflight_sha256=sha(PREP / "RESULT.json"),
                inputs_sha256=passed["result"]["inputs_sha256"], start_authorized_by_current_chat=True,
                max_actor_updates=16, max_value_updates=64, single_launch=True,
                scientific_wall_seconds=770, cpu_domain=list(range(8, 16)))
    DOC.mkdir()
    write(DOC / "AUTHORIZATION.json", auth)
    print("Registered", sha(DOC / "AUTHORIZATION.json"), flush=True)


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "worker":
        cpu, work, unit, preflight = args
        worker(int(cpu), Path(work), unit, bool(int(preflight)))
    elif mode in ("preflight", "native"):
        def stop(signum, frame):
            raise InterruptedError(f"Stage service received signal {signum}")
        signal.signal(signal.SIGTERM, stop)
        sys.exit(supervise(mode == "preflight"))
    elif mode == "register":
        register()
    else:
        raise SystemExit("Use preflight, register, or native")
