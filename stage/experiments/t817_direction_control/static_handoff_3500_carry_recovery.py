"""Two frozen-policy continuations, each with its own exact live prefix."""

import hashlib
import os
from pathlib import Path
import signal
import sys
import time
from unittest.mock import patch

import numpy as np

import global_static_finish_resume as guarded

fixed, switch = guarded.fixed, guarded.switch
ROOT, DOC = fixed.ROOT, fixed.DOC
ENTRY = Path(__file__).resolve()
NAME = "static_handoff_3500_carry_recovery"
RUN = fixed.RUNS / NAME
AUTH = DOC / "STATIC_HANDOFF_3500_CARRY_RECOVERY_AUTHORIZATION.json"
INPUT = fixed.RUNS / "static_handoff_3500_inputs" / "T501_REFERENCE.npz"
PIN = "b6bfc7e4b5533dcffc10243804312ae37057a4470784af9358d1c7d422e14bfe"
PANEL = ROOT / "stage/docs/day_20261130/t786/OLD_RETENTION_PANEL.json"
T788 = ROOT / "stage/docs/day_20261130/t788/RESULTS.json"
PROTOCOL = DOC / "STATIC_HANDOFF_3500_PROTOCOL.md"
OLD = ROOT / "stage/runs/t787_old_retention/episode_00.npz"
REPEAT = OLD.with_name("episode_08.npz")
TASK = "dev_task6_00"
CUT = 35
CAP = 23334
LABELS = ("T501_to_T786", "T786_to_T501")
POLICIES = ("T501", "T786")
TIME_CAP = 240

switch.ENTRY = ENTRY
fixed.RUNS = RUN.parent
fixed.folder = lambda _: RUN
fixed.authorization = lambda _: AUTH
fixed.consumed_attempts = lambda: {p.stem: p for p in RUN.glob("ATTEMPT_*.json")}


def bytes_equal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def record(path, archived=False):
    with np.load(path, allow_pickle=False) as data:
        if not archived:
            return dict(data)
        assert not data["ownership"].any() and not data["stochastic"].any()
        return dict(initial=data["initial_native_integration"], goal=data["task_goal_xy"],
                    scene=np.array(bytes(data["scene_sha256"]).hex()),
                    states=data["states"], poses=data["poses"], counts=data["native_counts"],
                    actions=data["actions"], flags=data["end_flags"], hold_sha256=data["hold_sha256"])


def reset_of(reference):
    return fixed.reset_values(reference["states"][0], reference["initial"],
                              reference["scene"].item(), reference["goal"])


def references():
    assert fixed.sha(INPUT) == PIN
    return (record(INPUT, True), record(OLD))


def register():
    assert not AUTH.exists() and not RUN.exists()
    aborted = fixed.RUNS / "static_handoff_3500"
    first_auth = DOC / "STATIC_HANDOFF_3500_AUTHORIZATION.json"
    prior = fixed.read(aborted / "PROGRESS.json")
    assert prior["state"] == "INCOMPLETE" and prior["steps_recorded"] == prior["native_attempts"] == 0
    assert not (aborted / "GO.json").exists()
    stopped = fixed.RUNS / "static_handoff_3500_recovery"
    prior_auth = DOC / "STATIC_HANDOFF_3500_RECOVERY_AUTHORIZATION.json"
    stop_progress = fixed.read(stopped / "PROGRESS.json")
    assert stop_progress["state"] == "INCOMPLETE" and stop_progress["steps_recorded"] == 200
    assert stop_progress["native_attempts"] == 2 and stop_progress["completed"] == 0
    ledgers = [stopped / f"STEPS_{i:02d}.u8" for i in range(2)]
    assert all(f.read_bytes() == b"\x01" * 100 for f in ledgers)
    proof = fixed.RUNS / "static_handoff_3500_zero_debug" / "ZERO_STEP_CARRY_PROBE.json"
    assert fixed.read(proof)["state"] == "ZERO_STEP_CAUSE_CONFIRMED"
    evidence = fixed.read(PANEL)
    row = evidence["rows"][0]
    assert row["id"] == TASK and row["job"]["case"]["step_cap"] == CAP
    assert row["reference"]["sha256"] == PIN
    refs = references()
    assert reset_of(refs[0]) == reset_of(refs[1]) == row["job"]["initial_contract"]
    assert both_prefix_ticks(refs)
    assert refs[0]["flags"][-1].tolist() == [0, 1, 0]
    assert refs[1]["flags"][-1].tolist() == [1, 0, 0]
    assert fixed.sha(OLD) == fixed.sha(REPEAT)
    job = dict(row["job"], exact_snapshot=str(ROOT / row["reset_snapshot"]["path"]))
    from_stage = fixed.read(fixed.base.AUTH)["input_sha256"]
    deps = [ENTRY, PROTOCOL, PANEL, T788, INPUT, OLD, REPEAT, Path(switch.__file__),
            first_auth, aborted / "PROGRESS.json", ENTRY.with_name("static_handoff_3500.py"),
            prior_auth, stopped / "PROGRESS.json", *ledgers, proof,
            ENTRY.with_name("static_handoff_3500_recovery.py"),
            Path(guarded.__file__), Path(guarded.finish.__file__), fixed.ENTRY,
            fixed.base.ENTRY, fixed.base.AUTH, Path(job["exact_snapshot"])]
    inputs = {**from_stage, **{str(x.relative_to(ROOT)): fixed.sha(x) for x in deps}}
    for key in ("candidate", "base_actor"):
        info = evidence[key]
        assert fixed.sha(ROOT / info["path"]) == info["sha256"]
        inputs[info["path"]] = info["sha256"]
    cfg = dict(name=NAME, unit="stage-static-handoff-3500-carry-recovery", row_ids=list(LABELS),
               assignment={8: [0], 9: [1]}, max_native=2, max_reset_checks=2,
               max_physics=2 * (CAP - 100), prior_physics=200, max_per_arm=CAP - 100, wall_seconds=TIME_CAP, max_cpu_pause_seconds=60,
               own_bytes=8 * 2**20, model=evidence["base_policy_hash"],
               frozen_candidate=evidence["candidate"], inputs=inputs,
               job=job, optimizer_updates=0, cut_step=3500)
    fixed.base.write(AUTH, cfg)
    print("Registered carry repair, 46468 additional physical steps within original cap", flush=True)


def both_prefix_ticks(refs):
    return all(len(r["states"]) > CUT and np.all(r["counts"][:CUT] == 100) for r in refs)


def load_plan(_):
    cfg = fixed.read(AUTH)
    rows = [dict(id=name, job=cfg["job"], step_cap=CAP, original_global_reset=None)
            for name in cfg["row_ids"]]
    slots = {int(k): v for k, v in cfg["assignment"].items()}
    return cfg, rows, slots


fixed.load_plan = load_plan


def actors(L, cfg):
    # Both originate from T501. Only the second receives the frozen T786 adapters.
    import t786_contract as C
    old_profile = C.read(C.BASE)
    old = L.M.L.frozen(old_profile, old_profile["initial"]["path"])
    now = L.make_actor()
    ckpt = L.torch.load(ROOT / cfg["frozen_candidate"]["path"], map_location="cpu", weights_only=True)
    L.set_adapters(now, ckpt["adapters"])
    assert old.phash() == cfg["model"] and now.phash() == ckpt["policy_hash"]
    for q in (old, now):
        q.sample = False
        q.rng = None
        q.reset_noise()
    return old, now, ckpt["adapters"]


def outcome(data):
    collision, goal, timeout = map(bool, data["flags"][-1])
    assert collision + goal + timeout == 1
    if goal:
        assert np.linalg.norm(data["last_pose"][:2] - data["goal"]) <= .2
    if timeout:
        assert int(data["counts"].sum()) == CAP
    return "collision" if collision else "arrival" if goal else "timeout"


def worker(number, slot, cpu, end):
    from contextlib import ExitStack

    cfg = fixed.read(AUTH)
    assert cfg["row_ids"][number] == LABELS[number]
    lease = switch.Lease(RUN / f"LEASE_{slot}.u8")
    with ExitStack() as stack:
        stack.callback(lease.close)
        lease.check(RUN)
        C, L, N, affinity = switch.bind(stack, cpu)
        C.DOC = C.OUT = RUN
        C.requests = lambda: [(name, None) for name in LABELS]
        ref = references()[number]
        old, now, weights = actors(L, cfg)
        q = (old, now)
        hidden = None
        with L.torch.no_grad():
            for i, x in enumerate(ref["states"][:CUT+1]):
                u, _, hidden, _ = q[number].step(L.torch.from_numpy(x[None]), hidden)
                assert bytes_equal(u[0].numpy(), ref["actions"][i]), (i, "recorded policy preflight")
        q[number].reset_noise()
        config = fixed.base.frozen_native_setup.install(None)
        N.start(cpu - 8, end)
        stack.callback(N.close)
        state = N.worker
        expected = cfg["job"]["initial_contract"]
        assert N.collect(number, weights, cancel=True) == "ZERO_STEP_PASS"
        fixed.base.write(RUN / f"READY_{slot}.json", dict(cpu=slot, initial_physical_cpu=cpu, pid=os.getpid(),
                         startticks=fixed.base.service.startticks(os.getpid()), resets={number: expected}, steps=0,
                         affinity_filter=affinity, native_config=config))
        while not (RUN / "GO.json").exists():
            lease.check(RUN)
            if time.time() >= end:
                raise TimeoutError("Stage handoff admission")
            time.sleep(.05)
        lease.check(RUN)
        fixed.base.write(RUN / f"ATTEMPT_{number:02d}.json", dict(id=LABELS[number], cpu=slot, reset=expected))
        charged = 0
        proposals, carry_trace, selected = [], [], []
        gate = None
        with (RUN / f"STEPS_{number:02d}.u8").open("xb", buffering=0) as ledger:
            def guard(physical=False):
                lease.check(RUN)
                if physical and charged >= cfg["max_per_arm"]:
                    raise InterruptedError("Remaining work budget exhausted before original simulator horizon")
                if time.time() >= end:
                    raise TimeoutError("Stage handoff native deadline")

            def charge():
                nonlocal charged
                ledger.write(b"\x01")
                charged += 1

            spec = state["contract"]["tasks"][LABELS[number]]["job"]
            state["module"].ACTIVE = dict(state["original"])
            state["module"].ACTIVE["circle_shift_x_m"] = spec.get(
                "circle_shift_x_m", state["original"]["circle_shift_x_m"])
            for actor in q:
                actor.reset_noise()
            session = state["owner"].Session(spec, state["native"], state["create"], state["wrapper"], guard, charge, q[number])
            stack.callback(session.close)
            assert tuple(session.hidden.shape) == (1, 1, 64) and not session.hidden.any()
            carries = [session.hidden.clone() for _ in q]
            reset = fixed.reset_values(session.packet(), session.initial, session.scene, session.goal)
            assert reset == expected
            while not session.done():
                guard()
                k = len(session.rows)
                packet = session.packet()
                if k <= CUT:
                    assert session.steps == 100 * k and bytes_equal(packet, ref["states"][k]), (k, "prefix state")
                    assert bytes_equal(np.asarray(session.env._pose()[:3]), ref["poses"][k]), (k, "prefix pose")
                active = number if k < CUT else 1 - number
                other = 1 - active
                tensor = L.torch.from_numpy(packet[None])
                with L.torch.no_grad():
                    other_u, _, carries[other], _ = q[other].step(tensor, carries[other])
                # The live actor is evaluated by Session.step so its own proposal
                # and hidden state retain the original hold digest semantics.
                step = q[active].step
                active_u = None

                def checked(x, hidden):
                    nonlocal active_u, gate
                    command, loc, carry, aux = step(x, hidden)
                    active_u = command[0].numpy().copy()
                    if k < CUT:
                        assert bytes_equal(active_u, ref["actions"][k]), (k, "prefix command")
                    if k == CUT:
                        gate = dict(step=session.steps, outgoing=POLICIES[number],
                                    incoming=POLICIES[active], previous_hold_sha=bytes(session.digests[-1]).hex(),
                                    packet=packet_sha(packet), old_command=other_u[0].tolist(),
                                    new_command=active_u.tolist(), changed=not bytes_equal(active_u, other_u[0].numpy()))
                        fixed.base.write(RUN / f"GATE_{number:02d}.json", gate)
                        assert gate["changed"], "First live takeover command was identical"
                    return command, loc, carry, aux

                session.q, session.hidden = q[active], carries[active]
                with patch.object(q[active], "step", checked):
                    _, digest = session.step(owner=0)
                carries[active] = session.hidden
                if k < CUT:
                    assert bytes_equal(digest, ref["hold_sha256"][k]), (k, "prefix hold digest")
                step_actions = [None, None]
                step_actions[active], step_actions[other] = active_u, other_u[0].numpy()
                proposals.append(np.stack(step_actions))
                carry_trace.append(np.stack([h[0, 0].numpy() for h in carries]))
                selected.append(active)
            raw = session.arrays()
            assert gate and session.steps <= CAP and int(raw["native_counts"].sum()) == session.steps
            path = RUN / f"episode_{number:02d}.npz"
            with path.open("xb") as f:
                np.savez(f, states=raw["states"], poses=raw["poses"], counts=raw["native_counts"],
                         actions=raw["actions"], flags=raw["end_flags"], last_pose=raw["next_poses"][-1],
                         initial=session.initial, goal=session.goal, scene=np.array(session.scene),
                         hold_sha256=np.asarray(session.digests), integration=raw["final_native_integration"],
                         proposals=np.asarray(proposals), carries=np.asarray(carry_trace), selected=np.array(selected))
        assert (RUN / f"STEPS_{number:02d}.u8").stat().st_size == session.steps
        fixed.base.write(RUN / f"DONE_{number:02d}.json", dict(id=LABELS[number], steps=session.steps,
                         outcome=outcome(record(path)), sha256=fixed.sha(path)))


def packet_sha(packet):
    return hashlib.sha256(packet.tobytes()).hexdigest()


def audit(cpu):
    from contextlib import ExitStack
    cfg = fixed.read(AUTH)
    lease = switch.Lease(RUN / "LEASE_audit.u8")
    with ExitStack() as stack:
        stack.callback(lease.close)
        lease.check(RUN)
        _, L, _, _ = switch.bind(stack, cpu)
        old, now, _ = actors(L, cfg)
        rows = []
        for n, ref in enumerate(references()):
            lease.check(RUN)
            done = fixed.read(RUN / f"DONE_{n:02d}.json")
            evidence = fixed.read(RUN / f"GATE_{n:02d}.json")
            path = RUN / f"episode_{n:02d}.npz"
            assert fixed.sha(path) == done["sha256"]
            data = record(path)
            assert reset_of(data) == cfg["job"]["initial_contract"]
            for key in ("states", "poses", "actions", "hold_sha256", "counts", "flags"):
                assert bytes_equal(data[key][:CUT], ref[key][:CUT]), key
            assert bytes_equal(data["states"][CUT], ref["states"][CUT])
            assert evidence["step"] == int(data["counts"][:CUT].sum()) == 3500
            assert evidence["packet"] == packet_sha(data["states"][CUT])
            assert evidence["previous_hold_sha"] == bytes(data["hold_sha256"][CUT-1]).hex()
            assert evidence["old_command"] == data["proposals"][CUT,n].tolist()
            assert evidence["new_command"] == data["proposals"][CUT,1-n].tolist()
            assert evidence["changed"] and not bytes_equal(data["proposals"][CUT,n],data["proposals"][CUT,1-n])
            assert not data["flags"][:-1].any()
            assert bytes_equal(data["states"][1:,117:119], data["actions"][:-1])
            assert 0 < data["counts"].min() <= data["counts"].max() <= 100
            steps = int(data["counts"].sum())
            assert (RUN / f"STEPS_{n:02d}.u8").read_bytes() == b"\x01"*steps
            assert steps == done["steps"] <= CAP and outcome(data) == done["outcome"]
            for q in (old, now):
                q.reset_noise()
            carries = [L.torch.zeros((1, 1, 64), dtype=L.torch.float64) for _ in (old, now)]
            with L.torch.no_grad():
                for k, packet in enumerate(data["states"]):
                    lease.check(RUN)
                    selected = n if k < CUT else 1 - n
                    assert data["selected"][k] == selected
                    for ix, q in enumerate((old, now)):
                        u, _, carries[ix], _ = q.step(L.torch.from_numpy(packet[None]), carries[ix])
                        assert bytes_equal(u[0].numpy(), data["proposals"][k, ix])
                        assert bytes_equal(carries[ix][0,0].numpy(), data["carries"][k, ix])
                    assert bytes_equal(data["actions"][k], data["proposals"][k, selected])
            rows.append(dict(**done, gate=evidence, remaining_m=float(np.linalg.norm(data["last_pose"][:2]-data["goal"]))))
        steps = sum(r["steps"] for r in rows)
        assert steps <= cfg["max_physics"]
        fixed.base.write(RUN / "AUDIT.json", dict(state="AUDIT_PASS", rows=rows, physics=steps,
                          zero_reset_checks=2, prior_physics=cfg["prior_physics"],
                          independent_audit_physics=0, optimizer_updates=0))


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, fixed.stop)
    mode, *args = sys.argv[1:]
    if mode == "register":
        register()
    elif mode == "supervise":
        sys.exit(switch.supervise(NAME))
    elif mode == "worker":
        _, slot, cpu, end = args
        number, = load_plan(NAME)[2][int(slot)]
        worker(number, int(slot), int(cpu), float(end))
    elif mode == "audit":
        audit(int(args[1]))
    else:
        raise ValueError(mode)
