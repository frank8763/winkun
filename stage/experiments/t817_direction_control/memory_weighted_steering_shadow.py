"""One bounded offline fit of the T786 steering output layer on a training trajectory."""

import argparse
import io
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from three_arm_backup import sync


DOC = core.DOC / "steering_shadow"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
TRAIN_ROOT = "t502_field_sector7_offset2"
TRAIN_SEED = 202612068512
TERMINAL_START = 347
UPDATES = 4
TARGET_DISTANCE = 1.30
TRAINABLE = {"steer_adapter.2.weight", "steer_adapter.2.bias"}


def load_actor(learner, path, identity):
    saved = learner.torch.load(path, map_location="cpu", weights_only=True)
    actor = learner.make_actor().eval().requires_grad_(False)
    learner.set_adapters(actor, saved["adapters"] if "adapters" in saved else saved)
    assert actor.phash() == identity
    return actor


def train_record(auth):
    previous = core.DOC / "command_support_admission_recovery"
    assert core.read(previous / "EXECUTION.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    assert core.read(previous / "BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    source = core.DOC.parent / "t852_independent_seed_pressure"
    assert core.read(source / "EXECUTION.json")["audit_pass"]
    assert core.read(source / "REMOTE_HEAD.json")["backup"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    path = core.ROOT / auth["training"]["path"]
    report = core.read(path.with_name("main_result.json"))["training"][2]
    assert report["task"] == TRAIN_ROOT and report["seed"] == TRAIN_SEED and report["safe"]
    assert sync.file_sha(path) == report["raw_sha256"] == auth["training"]["sha256"]
    with np.load(path, allow_pickle=False) as data:
        assert data["task"].item() == TRAIN_ROOT and data["seed"].tolist() == [TRAIN_SEED, -1]
        assert data["policy"].item() == auth["source_policy"] and data["step_cap"].item() == 64112
        assert data["states"].shape == (381, 120) and data["actions"].shape == (381, 2)
        assert data["end_flags"][-1].tolist() == [0, 1, 0] and not data["end_flags"][:-1].any()
        assert core.same(data["states"][1:, 117:119], data["actions"][:-1])
        assert core.same(np.clip(data["raw_actions"], -1., 1.).astype(np.float32), data["actions"])
        distance = np.linalg.norm(data["poses"][:, :2] - data["task_goal_xy"], axis=1)
        assert int(np.flatnonzero(distance <= TARGET_DISTANCE)[0]) == TERMINAL_START
        return {key:data[key] for key in ("states", "actions", "locations")}


def guard_record(auth):
    phase = "endpoint_qualification"
    doc = core.DOC / phase
    assert core.read(doc / "EXECUTION.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    assert core.read(doc / "BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    path = core.ROOT / auth["guard"]["path"]
    report = core.read(path.with_name("main_result.json"))
    row = next(row for row in report["rows"] if row["root"] == auth["guard"]["root"])["endpoints"][1]
    assert row["safe"] and row["file_sha256"] == sync.file_sha(path)
    with np.load(path, allow_pickle=False) as data:
        return data["states"], data["actions"]


def executed(actor, torch, states, guard):
    actor.reset_noise()
    actor.sample = False
    hidden = None
    commands = []
    with torch.no_grad():
        for packet in states:
            guard()
            action, _, hidden, _ = actor.step(torch.from_numpy(packet[None]), hidden)
            commands.append(action[0].numpy().copy())
    return np.asarray(commands)


def readout(before, after, terminal, source, guard_frame=False):
    assert core.same(before[:, 0], after[:, 0])
    change = after[:, 1].astype(np.float64) - before[:, 1]
    summary = dict(rows=len(change), steering_changed=int(np.count_nonzero(change)),
                   peak_steering_delta=float(np.abs(change).max()), drive_bitwise=True)
    if not guard_frame:
        target = source["actions"][terminal:, 1].astype(np.float64)
        summary.update(terminal_changed=int(np.count_nonzero(change[terminal:])),
                       terminal_before_mse=float(np.square(before[terminal:, 1]-target).mean()),
                       terminal_after_mse=float(np.square(after[terminal:, 1]-target).mean()),
                       prefix_steering_mse=float(np.square(change[:terminal]).mean()))
    return summary


def solve(auth, audit):
    isolation = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time() + auth["audit_limit_s" if audit else "main_limit_s"])
    next_check = 0.

    def guard():
        nonlocal next_check
        if time.time() >= deadline - 5:
            raise TimeoutError("Steering shadow qualification cutoff")
        now = time.monotonic()
        if now >= next_check:
            SUPERVISOR.check_resources()
            next_check = now + .5

    from g_seed0_pressure import modules

    _, logic, _, _ = modules()
    learner, torch = logic.L, logic.L.torch
    logic.Native.start = logic.Native.collect = core.forbid
    assert torch.get_num_threads() == 1 and not torch.cuda.is_initialized()
    assert auth["optimizer"]["steps"] == UPDATES
    assert auth["training"]["terminal_start"] == TERMINAL_START
    guard()
    actor = load_actor(learner, core.ADAPTED, auth["source_policy"])
    assert learner.M.L.fixed_hash(actor) == auth["backbone"]
    original = {name:tensor.detach().clone() for name,tensor in actor.state_dict().items()}
    record = train_record(auth)
    before = executed(actor, torch, record["states"], guard)
    assert core.same(before, np.clip(record["locations"], -1., 1.).astype(np.float32))
    features = learner.M.features(actor, record, TRAIN_ROOT, auth["training"]["sha256"])
    layer = actor.steer_adapter[-1].requires_grad_(True)
    params = tuple(layer.parameters())
    assert {name for name, value in actor.named_parameters() if value.requires_grad} == TRAINABLE
    assert sum(p.numel() for p in params) == 33
    optim = torch.optim.Adam(params, lr=auth["optimizer"]["learning_rate"], foreach=False, fused=False)
    prefix = torch.from_numpy(before[:TERMINAL_START, 1].copy()).double()
    target = torch.from_numpy(record["actions"][TERMINAL_START:, 1].copy()).double()
    history = []

    for step in range(1, UPDATES + 1):
        guard()
        optim.zero_grad(set_to_none=True)
        steering = learner.M.location(actor, features)[:, 1].clamp(-1., 1.)
        prefix_loss = (steering[:TERMINAL_START] - prefix).square().mean()
        terminal_loss = (steering[TERMINAL_START:] - target).square().mean()
        loss = .5 * (prefix_loss + terminal_loss)
        if audit:
            loss.backward()
        else:
            for param, grad in zip(params, torch.autograd.grad(loss, params), strict=True):
                param.grad = grad
        norm = torch.nn.utils.clip_grad_norm_(params, auth["optimizer"]["gradient_clip"], error_if_nonfinite=True)
        optim.step()
        history.append(dict(step=step, loss=float(loss.detach()), gradient_norm=float(norm),
                            parameters_sha256=learner.M.digest(layer.state_dict())))

    final = actor.state_dict()
    assert {name for name in original if not torch.equal(original[name], final[name])} <= TRAINABLE
    assert all(int(optim.state[p]["step"]) == UPDATES for p in params)
    assert learner.M.L.fixed_hash(actor) == auth["backbone"]
    candidate = actor.phash()
    checkpoint = RUN / "shadow_adapters.pt"
    if not audit:
        payload = io.BytesIO()
        torch.save(learner.adapters(actor), payload)
        with checkpoint.open("xb") as stream:
            stream.write(payload.getvalue())
    assert candidate != auth["source_policy"]
    reloaded = load_actor(learner, checkpoint, candidate)
    assert all(torch.equal(value, reloaded.state_dict()[name]) for name,value in final.items())
    after = executed(reloaded, torch, record["states"], guard)
    training = readout(before, after, TERMINAL_START, record)

    # This entire family is opened only after the fourth parameter update.
    west_states, west_actions = guard_record(auth)
    base_actor = load_actor(learner, core.ADAPTED, auth["source_policy"])
    west_base = executed(base_actor, torch, west_states, guard)
    assert core.same(west_actions, west_base)
    west_shadow = executed(reloaded, torch, west_states, guard)
    separate = readout(west_base, west_shadow, 0, {}, guard_frame=True)
    passed = training["terminal_changed"] > 0 and training["terminal_after_mse"] < training["terminal_before_mse"]
    return dict(state="STEERING_SHADOW_OFFLINE_QUALIFIED" if passed else "STEERING_SHADOW_OFFLINE_REJECTED",
                passed=passed, shadow_policy_sha256=candidate, checkpoint_sha256=sync.file_sha(checkpoint),
                backbone_sha256=auth["backbone"], trainable_parameters=33, updates=history, training=training,
                west_flank_observation_only=separate, native_physics_steps=0, optimizer_steps=UPDATES,
                value_updates=0, elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC / "AUTHORIZATION.json")
    if args.supervise:
        SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN / f"{role}_result.json", solve(auth, args.audit))
