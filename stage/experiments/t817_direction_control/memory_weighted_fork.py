"""Frozen shared-core policy mixture, zero-step qualification and bounded native forks."""

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import time

import numpy as np

import supervise_model_validation as supervisor


ROOT = supervisor.ROOT
DOC = ROOT / "stage/docs/day_20261206/memory_weighted_fork"
BASE_RUN = ROOT / "stage/runs/t817_direction_control/memory_weighted_fork"
ADAPTED = ROOT / "stage/runs/t786_ppo_retention_baseline/after_batch_4.pt"
SLOT = 900 * 1024
WEIGHTS = (0., .5, 1.)
WINDOW = 10


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def sha(value):
    return hashlib.sha256(value).hexdigest()


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def forbid(*_args, **_kwargs):
    raise RuntimeError("This frozen experiment forbids learning and audit physics")


def load_models(logic, auth):
    learner, torch = logic.L, logic.L.torch
    torch.autograd.grad = torch.Tensor.backward = torch.optim.Adam.step = forbid
    assert not torch.cuda.is_initialized()
    protocol = learner.C.read(learner.C.BASE)
    anchor = learner.M.L.frozen(protocol, protocol["initial"]["path"])
    saved = torch.load(ADAPTED, map_location="cpu", weights_only=True)
    adapted = learner.make_actor()
    learner.set_adapters(adapted, saved["adapters"])
    assert anchor.phash() == auth["policies"][0]
    assert adapted.phash() == saved["policy_hash"] == auth["policies"][1]
    backbone = learner.M.L.fixed_hash(anchor)
    assert learner.M.L.fixed_hash(adapted) == backbone
    return anchor.eval().requires_grad_(False), adapted.eval().requires_grad_(False), backbone


class Mixture:
    def __init__(self, torch, anchor, adapted):
        self.torch = torch
        self.anchor = anchor
        self.adapted_drive = adapted.drive_adapter
        self.adapted_steer = adapted.steer_adapter
        self.reset()

    def reset(self):
        self.hidden = None

    def commands(self, packet):
        t, a = self.torch, self.anchor
        with t.no_grad():
            normalized = a.normalized(t.from_numpy(packet[None]))
            encoded, self.hidden = a.core(a.encoder(normalized)[None], self.hidden)
            history = encoded[0]
            keep = a.location(history, normalized)
            logits = a.head(history).clone()
            features = t.cat([history, normalized], -1)
            logits[..., 0] += .3*t.tanh(self.adapted_drive(features)[..., 0])
            logits[..., 1] += .3*t.tanh(self.adapted_steer(features)[..., 0])
            change = 1.25*t.tanh(logits)
            return t.cat((keep, change)).clamp(-1, 1).float().numpy()


def command(blend, weight):
    if weight in (0., 1.):
        return blend[int(weight)].copy()
    return ((1.-weight)*blend[0].astype(np.float64) + weight*blend[1].astype(np.float64)).astype(np.float32)


def intended_weight(decision, fork, weight):
    return weight if fork <= decision < fork+WINDOW else 1.


def jobs(config):
    for row in config["roots"]:
        x, y = row["start"]
        gx, gy = row["goal"]
        yaw = math.atan2(gy-y, gx-x)
        # The neutral factory supplies the vehicle and initializes its actuators.
        # The declared full-field reset supplies the new start and goal.
        yield dict(id=row["id"], source_reset_id=row["id"],
                   case=dict(id=row["id"], seed=row["seed"], side="LEFT", group="training_only",
                             angle_deg=-17.3, distance_m=6., step_cap=row["cap"]),
                   fullfield_start_pose=[x, y, yaw], fullfield_goal_xy=[gx, gy],
                   circle_shift_x_m=0., wide_course=False,
                   delta_x_m=0., delta_y_m=0., delta_yaw_deg=0.)


def setup_native(logic, factory, output, deadline):
    from t665_native import Base

    dependencies = factory.install(logic)
    logic.C.OUT = logic.C.DOC = output
    write(output/"INPUT_CONTRACT.json", dict(tasks={}))
    logic.Native.start(6, deadline)
    return dependencies, Base.F.FieldSession, logic.Native.worker


def inspect_reset(session):
    return dict(scene_sha256=session.scene, integration_sha256=sha(session.initial.tobytes()),
                initial120_sha256=sha(session.packet().tobytes()), goal_xy=session.goal.tolist(),
                actual_execution_pose=list(session.env._pose()[:3]), native_steps=session.steps)


def open_session(session_type, worker, job, guard, charge):
    worker["module"].ACTIVE = dict(worker["original"], circle_shift_x_m=0.)
    return session_type(job, worker["native"], worker["create"], worker["wrapper"], guard, charge)


def endpoint_check(logic, mix, models, packets, audit):
    torch = logic.L.torch
    mix.reset()
    states = [None, None]
    actions = []
    for actor in models:
        actor.reset_noise()
        actor.sample = False
        actor.rng = None
    for packet in packets:
        evaluated = mix.commands(packet)
        for i, actor in enumerate(models):
            with torch.no_grad():
                if audit:
                    reference, _, states[i], _ = actor.step(torch.from_numpy(packet[None]), states[i])
                    reference = reference[0].numpy()
                else:
                    norm = actor.normalized(torch.from_numpy(packet[None]))
                    history, states[i] = actor.core(actor.encoder(norm)[None], states[i])
                    reference = actor.location(history[0], norm).clamp(-1, 1).float()[0].numpy()
            assert same(command(evaluated, float(i)), reference)
        actions.append(evaluated)
    mix.reset()
    assert same(mix.commands(packets[0]), actions[0])
    return sha(np.asarray(actions).tobytes())


def qualify(logic, factory, work, config, mix, models, audit, guard, deadline):
    resets, packets = [], []
    dependencies, session_type, worker = setup_native(logic, factory, work, deadline)
    try:
        for job in jobs(config):
            with_session = open_session(session_type, worker, job, guard, forbid)
            try:
                entry = inspect_reset(with_session)
                assert entry["native_steps"] == with_session.env.step_count == 0
                assert np.max(np.abs(np.array(entry["actual_execution_pose"])-job["fullfield_start_pose"])) < 1e-10
                assert entry["goal_xy"] == job["fullfield_goal_xy"]
                assert not with_session.env._collision()
                resets.append(entry)
                packets.append(with_session.packet().copy())
            finally:
                with_session.close()
    finally:
        assert logic.Native.close() == os.getpid()
    assert len({row["integration_sha256"] for row in resets}) == 4
    assert len({row["scene_sha256"] for row in resets}) == 1
    # A forward-only probe. No history is synthesized into any native rollout.
    replay = [packet for _ in range(8) for packet in packets]
    endpoint = endpoint_check(logic, mix, models, replay, audit)
    np.testing.assert_array_equal(command(np.array([[1., -1.], [-1., 1.]], dtype=np.float32), .5), [0., 0.])
    return dict(state="ZERO_PHYSICS_ENDPOINT_AND_RESET_QUALIFIED", resets=resets,
                runtime_dependencies=dependencies, endpoint_rows=len(replay), endpoint_sha256=endpoint,
                configured_weights=list(WEIGHTS), learned_weight_network_present=False,
                experience_lookup_active=False, reset_inputs="NEW_TRAINING_ONLY_ROOTS",
                native_physics_steps=0, optimizer_steps=0)


def episode(session, worker, mix, row, weight):
    integration = worker["owner"].E.N.K.R.integration
    mix.reset()
    states, blends, weights, maxima = [], [], [], []
    fork = np.empty(0, dtype=np.float64)
    peak = 0.
    original_charge = session.physics

    def charge():
        nonlocal peak
        original_charge()
        peak = max(peak, float(np.abs(session.env.data.qpos[:2]).max()))

    session.physics = charge
    while not session.done():
        k = len(states)
        if k == row["fork_decision"]:
            fork = integration(session.env).copy()
        packet = session.packet().copy()
        blend = mix.commands(packet)
        w = intended_weight(k, row["fork_decision"], weight)
        peak = float(np.abs(session.env.data.qpos[:2]).max())
        session.step(forced=command(blend, w))
        states.append(packet)
        blends.append(blend)
        weights.append(w)
        maxima.append(peak)
    arrays = session.arrays(actor_fields=False)
    assert same(arrays.pop("states"), np.asarray(states))
    assert same(arrays["next_states"][:-1], np.asarray(states)[1:])
    last = arrays.pop("next_states")[-1]
    return dict(arrays, states=np.asarray(states), last_state=last, blend=np.asarray(blends),
                weights=np.asarray(weights), max_xy=np.asarray(maxima),
                fork_integration=fork, hold_hash=np.asarray(session.digests),
                scene=np.asarray(session.scene), goal=session.goal.copy())


def score(record):
    flags = record["end_flags"]
    assert not flags[:-1].any() and flags[-1].sum() == 1
    contact, reached, timeout = map(bool, flags[-1])
    boundary = bool(record["max_xy"].max() > 7.)
    return dict(contact=contact, reached=reached, timeout=timeout, boundary=boundary,
                safe=reached and not boundary, physics=int(record["native_counts"].sum()),
                decisions=len(flags), fork_reached=bool(record["fork_integration"].size))


def verify_episode(record, mix, identity, row, weight):
    observations = record["states"]
    actual = record["actions"]
    counts = record["native_counts"]
    assert len(counts) and observations.shape == (len(counts), 120)
    assert counts.min() >= 1 and np.all(counts[:-1] == 100) and counts.max() <= 100
    assert counts.sum() <= row["cap"]
    assert record["scene"].item() == identity["scene_sha256"]
    assert sha(record["initial_native_integration"].tobytes()) == identity["integration_sha256"]
    assert sha(observations[0].tobytes()) == identity["initial120_sha256"]
    assert record["goal"].tolist() == identity["goal_xy"]
    assert same(observations[1:, 117:119], actual[:-1])
    mix.reset()
    for k, packet in enumerate(observations):
        blend = mix.commands(packet)
        w = intended_weight(k, row["fork_decision"], weight)
        assert w == record["weights"][k] and same(blend, record["blend"][k])
        assert same(command(blend, w), actual[k])
    return score(record)


def forks(logic, factory, work, config, mix, audit, guard, deadline):
    qualification = read(BASE_RUN/"qualification/main_result.json")
    assert read(BASE_RUN/"qualification/PROGRESS.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    assert read(DOC/"qualification/BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    pending = work/"ATTEMPTS.jsonl"
    if not audit:
        _, session_type, worker = setup_native(logic, factory, work, deadline)
        total = 0

        def charge():
            nonlocal total
            total += 1
            assert total <= 1_080_000

        try:
            for i, (row, job, identity) in enumerate(zip(config["roots"], jobs(config), qualification["resets"], strict=True)):
                for j, weight in enumerate(WEIGHTS):
                    guard()
                    path = work/f"episode_{3*i+j:02d}.npz"
                    with pending.open("a") as stream:
                        stream.write(json.dumps(dict(index=3*i+j, root=row["id"], weight=weight)) + "\n")
                    session = open_session(session_type, worker, job, guard, charge)
                    try:
                        assert inspect_reset(session) == identity
                        arrays = episode(session, worker, mix, row, weight)
                        buffer = io.BytesIO()
                        np.savez_compressed(buffer, **arrays)
                        assert buffer.tell() <= SLOT
                        with path.open("xb") as stream:
                            stream.write(buffer.getbuffer())
                    except BaseException:
                        write(work/f"partial_{3*i+j:02d}.json", dict(steps=session.steps,
                              integration=worker["owner"].E.N.K.R.integration(session.env).tolist(),
                              hold_hash=np.asarray(session.digests).tolist(),
                              observation=session.packet().tolist(), completed_decisions=len(session.rows)))
                        raise
                    finally:
                        session.close()
        finally:
            assert logic.Native.close() == os.getpid()
    else:
        logic.Native.start = logic.Native.collect = forbid
    results = []
    for i, (row, identity) in enumerate(zip(config["roots"], qualification["resets"], strict=True)):
        rows, prefixes = [], []
        for j, weight in enumerate(WEIGHTS):
            guard()
            path = work/f"episode_{3*i+j:02d}.npz"
            with np.load(path, allow_pickle=False) as archive:
                record = dict(archive)
            k = row["fork_decision"]
            prefixes.append((record["hold_hash"][:k], record["fork_integration"]))
            result = verify_episode(record, mix, identity, row, weight)
            rows.append(dict(weight=weight, raw_sha256=sha(path.read_bytes()), **result))
        assert all(all(same(a, b) for a, b in zip(prefixes[0], other, strict=True)) for other in prefixes[1:])
        assert len({r["fork_reached"] for r in rows}) == 1
        distinct = len({(r["safe"], r["reached"], r["contact"], r["timeout"], r["boundary"]) for r in rows}) > 1
        results.append(dict(root=row["id"], role=row["role"], rows=rows, distinct_terminal=distinct,
                            safe_vs_nonarrival=any(r["safe"] for r in rows) and any(not r["reached"] for r in rows),
                            prefix_exact=True, prefix_sha256=sha(prefixes[0][0].tobytes()),
                            fork_integration_sha256=sha(prefixes[0][1].tobytes())))
    assert len(pending.read_text().splitlines()) == 12
    physics = sum(arm["physics"] for item in results for arm in item["rows"])
    assert 0 < physics <= 1_080_000
    decision = sum(r["distinct_terminal"] for r in results) >= 2 and any(r["safe_vs_nonarrival"] for r in results)
    return dict(state="FROZEN_FOUR_ROOT_WEIGHT_FORK_COMPLETE", roots=results, native_physics_steps=physics,
                joint_qualification=decision, optimizer_steps=0, native=12, native_commands=14)


def solve(auth, phase, audit, work):
    isolated = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    start = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time()+auth["audit_limit_s" if audit else "main_limit_s"])
    next_check = 0.

    def guard(physical=False):
        nonlocal next_check
        if phase == "qualification" and physical:
            forbid()
        if time.time() >= deadline-5:
            raise TimeoutError("Frozen mixture work cutoff")
        now = time.monotonic()
        if now >= next_check:
            supervisor.check_resources()
            next_check = now+.5

    from g_seed0_pressure import modules

    _, logic, _, factory = modules()
    anchor, adapted, backbone = load_models(logic, auth)
    config = read(DOC/"ROOTS.json")
    mix = Mixture(logic.L.torch, anchor, adapted)
    if phase == "qualification":
        answer = qualify(logic, factory, work, config, mix, (anchor, adapted), audit, guard, deadline)
    else:
        answer = forks(logic, factory, work, config, mix, audit, guard, deadline)
    assert [anchor.phash(), adapted.phash()] == auth["policies"]
    return dict(answer, backbone_sha256=backbone, policies=auth["policies"],
                elapsed_seconds=time.monotonic()-start, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("qualification", "forks"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    doc, work = DOC/args.phase, BASE_RUN/args.phase
    auth = read(doc/"AUTHORIZATION.json")
    if args.supervise:
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = doc, work, Path(__file__).resolve()
        supervisor.ENTRY_ARGS = (args.phase,)
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.main()
    else:
        role = "audit" if args.audit else "main"
        native_work = work/("audit_setup" if args.audit and args.phase == "qualification" else "main_setup")
        if args.phase == "qualification":
            native_work.mkdir()
        write(work/f"{role}_result.json", solve(auth, args.phase, args.audit,
              native_work if args.phase == "qualification" else work))
