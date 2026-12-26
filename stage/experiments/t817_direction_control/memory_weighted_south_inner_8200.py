"""Run four frozen continuations from two audited South Inner approach histories."""

import os
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import memory_weighted_t786_prefix_ppo_replication as replication
from memory_weighted_early_handoff_020 import describe

prior, cycle = replication.prior, replication.cycle
native, pair, core = prior.native, prior.pair, prior.core
DOC = cycle.DOC / "south_inner_8200_four_arm"
DRAFT = cycle.DOC / "SOUTH_INNER_8200_FOUR_ARM_PREREG_DRAFT.md"
RUN = cycle.RUN / DOC.name
ENTRY = Path(__file__).resolve()
UNIT = "stage-south-inner-8200-four-arm"
FORK, HOLD, CAP = 82, prior.HOLD, prior.CAP
FORK_STEP = FORK * HOLD
SOURCES = (
    (replication.repair.DOC, replication.repair.RUN / "main", "train_1_south_1", 2026121023),
    (replication.DOC, replication.RUN / "main", "train_1_south_2", 2026121034),
)
FILES = ("ATTEMPT.json", "commands.npz", "episode.npz", "physics.npz", "fork.npz", "ACCOUNT.json")


def jobs():
    for i in range(len(SOURCES)):
        for name in ("frozen", "final"):
            yield dict(id=f"source_{i+1}_{name}", key="south", seed=None, prefix=FORK,
                       source_index=i, continuation=name)


def source_archive(index):
    _, base, source, _ = SOURCES[index]
    folder = base / source
    episode = pair.load_npz(folder / "episode.npz")
    trace = pair.load_npz(folder / "commands.npz")
    return folder, dict(episode, hold_hash=trace["digests"]), trace


def source_pins():
    auth = cycle.read(replication.DOC / "AUTHORIZATION.json")
    root_file = cycle.ROOT / auth["sources"]["south"]["root_file"]
    root = cycle.read(root_file)
    assert root["goal"] == [-3.75, -3.25] and root["seed"] == 202612099918
    assert (root["cap"], root["hold_physics_steps"], root["physics_step_s"]) == (CAP, HOLD, .002)
    pins = dict(auth["inputs_sha256"])
    for name, digest in pins.items():
        assert not any(word in name for word in cycle.FORBIDDEN), name
        assert cycle.file_sha(cycle.ROOT / name) == digest, name
    observed = [cycle.file_sha(root_file), cycle.file_sha(core.ADAPTED)]
    selected = [ENTRY, DRAFT, DOC / "LITERATURE.md", root_file, core.ADAPTED, pair.volume.ENTRY,
                cycle.READBACK, replication.DOC / "LITERATURE.md"]
    for index, (doc, base, name, seed) in enumerate(SOURCES):
        cycle.verified_close(doc)
        batch = base / "batch_2.pt"
        meta = cycle.read(batch.with_suffix(".json"))
        assert cycle.file_sha(batch) == meta["model_file_sha256"]
        paths = [batch, batch.with_suffix(".json"),
                 *(base / case / file for case in (name, "eval_south_prefix") for file in FILES)]
        selected.extend((*paths, *cycle.verified_index(doc, paths), doc / "EXECUTION.json"))
        folder, episode, trace = source_archive(index)
        attempt = cycle.read(folder / "ATTEMPT.json")
        assert (attempt["seed"], attempt["prefix"], attempt["policy"]) == (seed, 8, auth["policies"][1])
        assert cycle.read(base / "eval_south_prefix" / "ATTEMPT.json")["policy"] == meta["after"]
        assert trace["starts"][FORK] == FORK_STEP
        assert episode["native_counts"][:FORK].tolist() == [HOLD] * FORK
        assert not episode["end_flags"][:FORK].any() and episode["end_flags"][-1].tolist() == [0, 1, 0]
        assert core.same(episode["next_states"][FORK-1], trace["packets"][FORK])
        assert float(trace["packets"][FORK, 48]) * 10 > .65
        observed.extend((cycle.file_sha(doc / "RESTORE_INDEX.json"), cycle.file_sha(batch),
                         trace["digests"][FORK-1].tobytes().hex(),
                         core.sha(trace["packets"][FORK].tobytes())))
    assert observed == re.findall(r"`([a-f0-9]{64})`", DRAFT.read_text())
    selected.extend(Path(m.__file__).resolve() for m in tuple(sys.modules.values())
                    if str(getattr(m, "__file__", "")).endswith(".py")
                    and Path(m.__file__).resolve().is_relative_to(cycle.ROOT))
    for path in selected:
        name = str(path.relative_to(cycle.ROOT))
        assert not any(word in name for word in cycle.FORBIDDEN), name
        pins[name] = cycle.file_sha(path)
    return {key: auth[key] for key in ("policies", "sources", "height_domain")}, dict(sorted(pins.items()))


def models(logic, auth):
    torch = logic.L.torch
    _, frozen, fixed = core.load_models(logic, auth)
    finals = []
    for _, base, _, _ in SOURCES:
        path = base / "batch_2.pt"
        meta = cycle.read(path.with_suffix(".json"))
        assert cycle.file_sha(path) == meta["model_file_sha256"]
        saved = torch.load(path, map_location="cpu", weights_only=True)
        assert logic.L.M.digest(saved) == meta["state_sha256"]
        actor = logic.L.make_actor().eval().requires_grad_(False)
        logic.L.set_adapters(actor, saved["adapters"])
        assert actor.phash() == saved["policy"] == meta["after"]
        assert logic.L.M.L.fixed_hash(actor) == fixed
        finals.append(actor)
    torch.optim.Optimizer.__init__ = core.forbid
    return frozen, finals


def step_actor(actor, torch, packet, hidden):
    action, _, next_hidden, _ = actor.step(torch.from_numpy(packet[None]), hidden)
    row = actor.tape[-1]
    assert not row["stochastic"]
    return action[0].numpy().copy(), next_hidden


def start_actor(actor):
    actor.reset_noise()
    actor.sample = False
    actor.rng = None


def first_command(actor, torch, packets):
    start_actor(actor)
    hidden = None
    with torch.no_grad():
        for packet in packets[:FORK+1]:
            action, hidden = step_actor(actor, torch, packet, hidden)
    return action, hidden.numpy().copy(), np.asarray(actor.tape[-1]["locations"]).copy()


def install_offline_guard(logic):
    import mujoco

    mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = core.forbid
    logic.Native.start = core.forbid
    logic.L.torch.Tensor.backward = logic.L.torch.autograd.grad = core.forbid


def load_offline(auth, cpu):
    from g_seed0_pressure import modules

    _, logic, _, _ = modules()
    os.sched_setaffinity(0, {cpu})
    install_offline_guard(logic)
    assert logic.L.torch.get_num_threads() == 1 and not logic.L.torch.cuda.is_initialized()
    return logic.L.torch, models(logic, auth)


def compare_stored_starts(auth, torch, policies):
    frozen, finals = policies
    output = []
    for index, final in enumerate(finals):
        folder, episode, trace = source_archive(index)
        shared = pair.load_npz(folder / "fork.npz")
        # At the old fork the complete integral is available, so validate the
        # digest format directly against the same command archive.
        assert native.archive_hold_digest(episode, 7, shared["integration"]) == trace["digests"][7].tobytes().hex()
        a, h, loc = first_command(frozen, torch, trace["packets"])
        b, g, other = first_command(final, torch, trace["packets"])
        assert core.same(h, g)
        for command, location in ((a, loc), (b, other)):
            assert core.same(command, location.clip(-1, 1).astype(np.float32))
        output.append(dict(source=index + 1, policy=[frozen.phash(), final.phash()],
                           frozen_command=a.tolist(), final_command=b.tolist(), fork_step=FORK_STEP))
    return output


def check_final_hold():
    """Exercise the actual Session.step loop with a synthetic clock and no physics."""
    from t665_native import Base

    step = Base.F.FieldSession.step
    env = SimpleNamespace(_pose=lambda: [0., 0., 0.], _goal_state=lambda: (None, 1., None))
    packet = np.zeros(120, dtype=np.float32)
    history = tuple(np.zeros(1) for _ in range(3))
    session = SimpleNamespace(env=env, steps=CAP-97, cap=CAP, term=False, trunc=False,
                              q=None, rows=[], hist=[], hb=[], ha=[], proposal=[], owner=[], digests=[],
                              w=SimpleNamespace(get=lambda _: history), packet=lambda: packet,
                              guard=lambda **_: None, physics=lambda: None)
    session.done = lambda: session.term or session.trunc
    native_calls, charged = [], []

    def step_clock(_env, _action):
        native_calls.append(session.steps + 1)
        return packet, 0., False, session.steps + 1 == CAP, {}

    session.native = SimpleNamespace(step_checked=step_clock)
    session.physics = lambda: charged.append(session.steps)
    k = SimpleNamespace(H=SimpleNamespace(rebuild=lambda *_: packet),
                        T=SimpleNamespace(L=SimpleNamespace(packet=lambda *_: packet)),
                        R=SimpleNamespace(GAMMA=.99, integration=lambda _: np.zeros(203)),
                        C=SimpleNamespace(model_hash=lambda _: "synthetic"))
    session.scene, session.goal, env.goal_xy = "synthetic", np.zeros(2), np.zeros(2)
    with patch.dict(step.__globals__, {"K": k}):
        row, _ = step(session, forced=np.zeros(2, dtype=np.float32))
    assert native_calls == charged == list(range(CAP-96, CAP+1))
    assert session.steps == CAP and row[2] == 97 and row[6] == [False, False, True]


def preflight():
    assert os.sched_getaffinity(0) == {14}
    cycle.quiet()
    assert not RUN.exists() and not (DOC / "AUTHORIZATION.json").exists()
    auth, pins = source_pins()
    torch, policies = load_offline(auth, 14)
    starts = compare_stored_starts(auth, torch, policies)
    assert (4 * CAP, CAP - FORK_STEP, divmod(CAP - FORK_STEP, HOLD)) == (138788, 26497, (264, 97))
    check_final_hold()
    for event, expected in (
        (dict(step=CAP, raw_timeout=True), "timeout"),
        (dict(step=CAP, raw_arrival=True), "arrival"),
        (dict(step=CAP, raw_arrival=True, raw_collision=True), "collision"),
        (dict(step=CAP-1), "missing"),
        (dict(step=CAP, raw_arrival=True, boundary_sides=["west"]), "boundary"),
        (dict(step=CAP, raw_arrival=True, domain=["joint_2"]), "posture_domain_exit"),
        (dict(step=CAP, raw_arrival=True, contact_disagrees=True), "missing"),
    ):
        defaults = dict(raw_timeout=False, raw_arrival=False, raw_collision=False,
                        boundary_sides=[], domain=[], contact_disagrees=False)
        assert outcome(defaults | event) == expected
    summary = dict(state="ZERO_PHYSICS_PREFLIGHT_PASS", source_count=len(pins), starts=starts,
                   arms=list(jobs()), complete_holds_after_fork=264, final_hold_steps=97,
                   native_session_final_hold_mock_pass=True,
                   max_native_physics_steps=4*CAP, native_initializations=0, native_physics_steps=0,
                   optimizer_updates=0, entry_sha256=cycle.file_sha(ENTRY), draft_sha256=cycle.file_sha(DRAFT),
                   source_manifest_sha256=core.sha(json.dumps(pins, sort_keys=True).encode()))
    return summary, auth, pins


def outcome(event):
    if event is None or event["contact_disagrees"] or event["domain"] == ["missing"]:
        return "missing"
    if event["boundary_sides"]:
        return "boundary"
    if event["domain"]:
        return "posture_domain_exit"
    if event["raw_collision"]:
        return "collision"
    if event["raw_arrival"]:
        return "arrival"
    return "timeout" if event["raw_timeout"] else "missing"


def write_snapshot(folder, session, worker, hidden, packet):
    integration = worker["owner"].E.N.K.R.integration(session.env).copy()
    assert integration.shape == (203,)
    snapshot = dict(integration=integration, packet=packet, hidden=hidden.numpy().copy(),
                    previous=session.previous.copy(), clock_s=np.asarray(session.env.data.time),
                    **dict(zip(prior.frozen.HISTORY, session.w.get(session.env), strict=True)))
    assert np.isfinite(snapshot["integration"]).all()
    with (folder / "fork.npz").open("xb") as stream:
        np.savez_compressed(stream, **snapshot)
    return snapshot


def collect(session, worker, actor, torch, job, auth, folder, episode, proof, guard):
    root = cycle.read(cycle.ROOT / auth["sources"]["south"]["root_file"])
    home, domain, field = prior.domain(auth, "main", root)
    env = session.env
    assert session.cap == env.max_steps == CAP and env.model.opt.timestep == .002 and env.frame_skip == 1
    assert env.success_radius == .2 and not env._collision()
    initial = core.inspect_reset(session)
    assert initial == cycle.read(folder / "ATTEMPT.json")["reset"]
    base_charge = session.physics
    packets, actions, starts, poses, flags = [], [], [], [], []
    last, hidden, failure = None, None, None
    ledger = (folder / "PHYSICS_COUNT.u8").open("xb", buffering=0)

    def charge():
        nonlocal last
        ledger.write(b"\x01")
        base_charge()
        step = session.steps
        assert 0 < step == env.step_count <= CAP
        assert abs(env.data.time - step * .002) < 1e-8
        pose = env.data.qpos[prior.extended.POSTURE]
        mark = (bool(session.info.get("collision")), bool(session.info.get("reach_goal")),
                bool(session.trunc), bool(env._collision()))
        poses.append(pose)
        flags.append(mark)
        row = np.asarray([step, step*.002, *pose, *mark])
        last = prior.extended.check_row(row, home, domain, field, False)
        if prior.extended.inadmissible(last):
            raise prior.extended.AdministrativeStop("First inadmissible physical step")

    session.physics = charge
    start_actor(actor)
    try:
        assert not prior.extended.domain_violations(env.data.qpos, prior.extended.POSTURE[7:], home, domain, False)
        with torch.no_grad():
            while not session.done() and session.steps < CAP:
                guard()
                k = len(starts)
                packet = session.packet().copy()
                if k <= FORK:
                    assert session.steps == k * HOLD and core.same(packet, episode["states"][k])
                proposal, hidden = step_actor(actor, torch, packet, hidden)
                action = episode["actions"][k] if k < FORK else proposal
                if k == FORK:
                    snap = write_snapshot(folder, session, worker, hidden, packet)
                    assert core.same(snap["previous"], episode["actions"][FORK-1])
                    assert all(core.same(snap[name], episode[name][FORK]) for name in prior.frozen.HISTORY)
                    assert native.archive_hold_digest(episode, FORK-1, snap["integration"]) == episode["hold_hash"][FORK-1].tobytes().hex()
                    if proof is not None:
                        assert all(core.same(snap[name], proof[name]) for name in snap)
                    expected = auth["preflight_starts"][job["source_index"]][job["continuation"] + "_command"]
                    assert core.same(proposal, np.asarray(expected, dtype=np.float32))
                packets.append(packet)
                actions.append(action.copy())
                starts.append(session.steps)
                session.step(forced=action)
                if k < FORK:
                    assert not session.done() and core.same(session.digests[-1], episode["hold_hash"][k])
        assert session.done() and outcome(last) in ("arrival", "collision", "timeout")
        logs = session.arrays(actor_fields=False)
        prior.frozen.save_arrays(folder / "episode.npz", dict(logs, scene=np.asarray(session.scene), goal=session.goal.copy()))
    except Exception as exc:
        failure = dict(kind=type(exc).__name__, detail=str(exc))
    finally:
        session.physics = base_charge
        ledger.close()
        tape = {name: np.asarray([row[name] for row in actor.tape]) for name in prior.TAPE}
        prior.frozen.save_arrays(folder / "commands.npz", dict(
            packets=np.asarray(packets), actions=np.asarray(actions), starts=np.asarray(starts),
            digests=np.asarray(session.digests), **tape))
        prior.frozen.save_arrays(folder / "physics.npz",
                                dict(poses=np.asarray(poses).reshape(-1, len(prior.extended.POSTURE)).T,
                                     flags=np.asarray(flags, dtype=np.uint8).reshape(-1, 4)))
        cycle.write(folder / "ACCOUNT.json", dict(physics=session.steps, last_step=last,
                                                  completed_holds=len(session.rows), failure=failure))
    return failure


def audit_arm(auth, role, job, torch, actor, root, folder, guard):
    account = cycle.read(folder / "ACCOUNT.json")
    _, episode, _ = source_archive(job["source_index"])
    flags = pair.load_npz(folder / "physics.npz")
    poses = flags["poses"].T
    assert len(poses) == len(flags["flags"]) == account["physics"] <= CAP
    assert (folder / "PHYSICS_COUNT.u8").stat().st_size == account["physics"]
    failure = account["failure"]
    if failure is not None:
        last = None
        if len(poses):
            home, domain, field = prior.domain(auth, role, root)
            last = prior.extended.check_row(np.asarray([
                len(poses), len(poses)*.002, *poses[-1], *flags["flags"][-1]]), home, domain, field, role == "audit")
        assert last == account["last_step"]
        classification = outcome(last) if failure["kind"] == "AdministrativeStop" else "missing"
        return dict(job, outcome=classification, physics=account["physics"], failure=failure)
    snapshot = pair.load_npz(folder / "fork.npz")
    record = (root, cycle.read(folder / "ATTEMPT.json")["reset"], episode, snapshot, None)
    result, _ = prior.verify(auth, role, job, actor, torch, folder, guard, record)
    assert result["outcome"] == outcome(account["last_step"])
    steps = np.arange(FORK_STEP+1, len(poses)+1)
    telemetry = np.column_stack((steps, steps * .002, poses[FORK_STEP:]))
    result["terminal_progress"] = describe(telemetry, root["goal"], "south")
    dx, dy = (np.asarray(root["goal"]) - telemetry[:, 2:4]).T
    w, x, y, z = telemetry[:, 5:9].T
    heading = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    offset = np.arctan2(dy, dx) - heading
    distance = np.hypot(dx, dy)
    entered = np.maximum.accumulate(distance <= .65)
    abeam = np.flatnonzero(entered & (np.cos(offset) <= 0))
    result["first_abeam"] = dict(step=int(steps[abeam[0]]), distance_m=float(distance[abeam[0]])) if len(abeam) else None
    result["final_pose"] = poses[-1].tolist()
    actions = pair.load_npz(folder / "commands.npz")["actions"][FORK:]
    result["saturated_steer_holds"] = int((np.abs(actions[:, 1]) == 1).sum())
    return result


def execute(auth, guard, deadline, logic, runtime, policies, root):
    session_type, worker = runtime
    torch = logic.L.torch
    frozen, finals = policies
    proof = None
    for job in jobs():
        if time.time() >= deadline:
            break
        try:
            guard()
        except TimeoutError:
            break
        folder = RUN / job["id"]
        folder.mkdir()
        i = job["source_index"]
        origin, episode, _ = source_archive(i)
        reset = cycle.read(origin / "ATTEMPT.json")["reset"]
        actor = frozen if job["continuation"] == "frozen" else finals[i]
        cycle.write(folder / "ATTEMPT.json", dict(job, policy=actor.phash(), reset=reset))
        try:
            session = prior.open_session("south", root, session_type, worker, guard, False, folder)
        except Exception as exc:
            cycle.write(folder / "OPEN_FAILURE.json", dict(kind=type(exc).__name__, detail=str(exc)))
            break
        try:
            failure = collect(session, worker, actor, torch, job, auth, folder, episode,
                              proof if job["continuation"] == "final" else None, guard)
        finally:
            session.close()
        if failure is not None or time.time() >= deadline:
            break
        proof = pair.load_npz(folder / "fork.npz")


def solve(auth, role):
    progress = cycle.read(RUN / "PROGRESS.json")
    cpu = auth["role_cpus"][role]
    guard_offline = cycle.worker_guard(RUN, auth, role)
    root = cycle.read(cycle.ROOT / auth["sources"]["south"]["root_file"])
    ready = RUN / "NATIVE_DONE.json"
    if role == "main":
        work = RUN / "native"
        work.mkdir()
        deadline = min(progress["isolation_finished_epoch"] + 540, progress["roles_deadline_epoch"] - 184)
        guard = cycle.runner.front.make_guard(deadline)
        logic, _, session_type, worker = native.setup(work, deadline)
        os.sched_setaffinity(0, {cpu})
        try:
            torch, policies = logic.L.torch, models(logic, auth)
            execute(auth, guard, deadline, logic, (session_type, worker), policies, root)
        finally:
            assert logic.Native.close() == os.getpid()
        pending = RUN / "NATIVE_DONE.pending.json"
        cycle.write(pending, dict(epoch=time.time()))
        pending.rename(ready)
    else:
        torch, policies = load_offline(auth, cpu)
        while not ready.exists():
            guard_offline()
            time.sleep(.2)
    guard = cycle.runner.front.make_guard(
        min(progress["roles_deadline_epoch"] - 4, cycle.read(ready)["epoch"] + 180), audit=True)
    frozen, finals = policies
    results = []
    for job in jobs():
        guard()
        folder = RUN / job["id"]
        if not (folder / "ATTEMPT.json").exists():
            results.append(dict(job, outcome="missing", physics=0, attempted=False))
            continue
        if (folder / "OPEN_FAILURE.json").exists():
            results.append(dict(job, outcome="missing", physics=0, attempted=True,
                                failure=cycle.read(folder / "OPEN_FAILURE.json")))
            continue
        actor = frozen if job["continuation"] == "frozen" else finals[job["source_index"]]
        with patch.object(prior.extended, "check_row", replication.repair.adapted_row):
            result = audit_arm(auth, role, job, torch, actor, root, folder, guard)
        results.append(dict(result, attempted=True))
    for first, second in zip(results[::2], results[1::2], strict=True):
        if first["outcome"] != "missing" and second["outcome"] != "missing" and not second.get("failure"):
            a, b = (pair.load_npz(RUN / row["id"] / "fork.npz") for row in (first, second))
            assert all(core.same(a[key], b[key]) for key in a)
    physics = sum(row["physics"] for row in results)
    assert physics <= auth["max_physics"] and sum(row["attempted"] for row in results) <= auth["max_native"]
    return dict(state="SOUTH_8200_FOUR_ARM_AUDITED", arms=results, native_physics_steps=physics,
                optimizer_steps=0, complete=all(row["outcome"] != "missing" for row in results))


def register():
    notes, auth, pins = preflight()
    assert notes == cycle.read(DOC / "PREFLIGHT.json")
    pins[str((DOC / "PREFLIGHT.json").relative_to(cycle.ROOT))] = cycle.file_sha(DOC / "PREFLIGHT.json")
    now = time.time()
    auth.update(state="REGISTERED", unit=UNIT + ".service", inputs_sha256=pins, preflight_starts=notes["starts"],
                role_cpus={"main": 14, "audit": 15}, role_limit_s=724, scout_wait_stop_epoch=now+120,
                start_epoch=now, stop_epoch=now+900, run_bytes_max=36*2**20, max_file_bytes=8*2**20,
                max_native=4, max_physics=4*CAP, max_optimizer_steps=0, transport_admission_limit_s=40,
                transport_limit_s=150)
    cycle.write(DOC / "AUTHORIZATION.json", auth)


def check_registered():
    cycle.quiet()
    assert not RUN.exists() and not (DOC / "LAUNCH.json").exists()
    auth = cycle.read(DOC / "AUTHORIZATION.json")
    assert auth["state"] == "REGISTERED" and auth["unit"] == UNIT + ".service"
    assert time.time() + 30 < auth["scout_wait_stop_epoch"]
    service = cycle.service.properties(auth["unit"], ("ActiveState", "MainPID"))
    assert service == {"MainPID": "0", "ActiveState": "inactive"}
    pins = auth["inputs_sha256"]
    for name, digest in pins.items():
        assert not any(word in name for word in cycle.FORBIDDEN), name
        assert cycle.file_sha(cycle.ROOT / name) == digest, name
    disks = shutil.disk_usage(cycle.ROOT)
    runs_bytes = int(subprocess.check_output(["du", "-sb", str(cycle.runner.supervisor.RUNS)]).split()[0])
    assert disks.free > 40 * 2**30
    assert runs_bytes + auth["run_bytes_max"] + 128 * 2**20 < int(9.95 * 2**30)
    siblings = {cpu: Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
                .read_text().strip() for cpu in (14, 15)}
    assert not set(siblings[14].split(",")).intersection(siblings[15].split(","))
    return dict(state="REGISTERED_READY", checked_files=len(pins), unit=auth["unit"],
                role_cpus=auth["role_cpus"], smt_siblings=siblings, free_bytes=disks.free,
                runs_bytes=runs_bytes, output_bytes_max=auth["run_bytes_max"],
                max_native=auth["max_native"], max_physics=auth["max_physics"],
                registration_epoch=auth["start_epoch"], admission_deadline=auth["scout_wait_stop_epoch"])


def launch():
    check_registered()
    cycle.service.launch(UNIT, "14-15", 905, (ENTRY, "supervise"), DOC / "LAUNCH.json")


def findings(result, status):
    title = "# 南内带 8,200 步四臂续行\n\n"
    accounted = sum(path.stat().st_size for path in RUN.glob("source_*/PHYSICS_COUNT.u8"))
    status["recorded_physics_steps"] = accounted
    if result is None:
        status["qualification_state"] = "SOUTH_8200_INCOMPLETE"
        return title + f"主算或独审未完成。逐步账本记录 {accounted:,} 步，保留原件与缺测。\n"
    assert accounted == result["native_physics_steps"]
    status["qualification_state"] = "SOUTH_8200_DIAGNOSTIC_COMPLETE" if result["complete"] else "SOUTH_8200_INCOMPLETE"
    lines = ["| 起态 | 续行 | 终局 | 步数 |", "|---|---|---|---:|"]
    lines += [f"| {a['source_index']+1} | {a['continuation']} | {a['outcome']} | {a['physics']} |"
              for a in result["arms"]]
    return title + "\n".join(lines) + f"\n\n合计 {result['native_physics_steps']:,} 步，零优化器更新。\n"


if __name__ == "__main__":
    mode, = sys.argv[1:]
    with patch.object(cycle, "READBACK", pair.volume.ENTRY):
        if mode == "preflight":
            print(json.dumps(preflight()[0], indent=2, ensure_ascii=False))
        elif mode == "register":
            register()
        elif mode == "check_registered":
            print(json.dumps(check_registered(), indent=2, ensure_ascii=False))
        elif mode == "launch":
            launch()
        elif mode == "close":
            cycle.close(DOC, RUN, ENTRY, findings)
        elif mode == "recover_backup":
            cycle.archive(DOC, RUN, ENTRY, recovery=True)
        else:
            cycle.run_worker(DOC, RUN, ENTRY, mode, solve)
