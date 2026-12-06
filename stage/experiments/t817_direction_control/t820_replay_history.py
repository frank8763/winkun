"""Compare equal-radius replay corrections on current and archived old histories."""

import argparse
import fcntl
import json
from pathlib import Path
import sys
import time

import numpy as np

import supervise_model_validation as supervisor
import three_arm_driver as driver
import three_arm_overnight as study
from three_arm_backup import RECEIPT_STATE, sync
from three_arm_kl_repair import guarded
from t818_recovery_memory import SOURCE, TASKS, load_source, source_panels
from t819_training_coverage import DOC as COVERAGE_DOC, RUN as COVERAGE_RUN, TASK


ROOT = study.ROOT
DOC = ROOT / "stage/docs/day_20261206/t820_replay_history"
RUN = ROOT / "stage/runs/t817_direction_control/t820_replay_history"
ENTRY = Path(__file__).resolve()
LABEL = "t820-history-qualification"
UNIT = "stage-t820-replay-history-qualification.service"
ARMS = ("archive", "current")


def paths(label):
    assert label == LABEL
    return DOC / label, RUN / label


def frozen_batch(panel, logic, parent, value, after, guard):
    learner, p, torch = logic.L, panel.P, logic.L.torch
    source = SOURCE / "block-3"
    job = p.read(source / "INPUT_CONTRACT.json")["tasks"][TASKS[2]]["job"]
    records, outcomes = [], []
    for i, row in enumerate(after["rows"][:4]):
        guard()
        assert row["task"] == TASKS[2] and row["arm"] == "U" and row["seed"] is not None
        path = p.checked(dict(path=str(source / f"episode_{i:02d}.npz"), sha256=row["raw_sha256"]))
        verified = panel.read_episode(logic, parent, path, row["task"], job,
                                      record_slot=study.SLOT, policy_seed=row["seed"])
        assert verified["safe"] and all(row[k] == v for k, v in verified.items())
        outcomes.append(verified)
        records.append(panel.restore_record(logic, logic.load(path)))

    groups = panel.E.common_batch(learner, parent, value, records, outcomes)
    advantage = torch.from_numpy(np.load(source / "U_advantages_01.npy", allow_pickle=False))
    lengths = [group[-1].numel() for group in groups]
    assert torch.allclose(torch.cat([group[-1] for group in groups]), advantage, atol=1e-12, rtol=1e-12)
    groups = [(*group[:-1], var) for group, var in zip(groups, advantage.split(lengths), strict=True)]
    assert learner.M.digest([group[-1] for group in groups]) == after["traces"]["U"]["advantages_sha256"]
    return groups


def recurrent_features(torch, actor, states):
    features, logits = [], []
    with torch.no_grad():
        hidden = None
        for state in torch.from_numpy(states):
            normalized = actor.normalized(state[None])
            encoded, hidden = actor.core(actor.encoder(normalized)[None], hidden)
            features.append(torch.cat((encoded[0], normalized), dim=-1))
            logits.append(actor.head(encoded[0]))
    return dict(f=torch.cat(features), logits=torch.cat(logits))


def solve(auth, run, audit):
    import outcome_margin as original

    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time() + auth["audit_limit_s" if audit else "main_limit_s"])

    def guard():
        guarded(deadline)

    panel, logic, _, _ = study.modules()
    p, learner, torch = panel.P, logic.L, logic.L.torch

    def forbid(*_args, **_kwargs):
        raise RuntimeError("This qualification permits no native physics or optimizer updates")

    logic.Native.start = logic.Native.collect = torch.Tensor.backward = torch.optim.Adam.step = forbid
    before, parent, value = load_source(learner, p, "block-2")
    after, actor, _ = load_source(learner, p, "block-3")
    source_panels(before, after)
    assert learner.M.L.fixed_hash(parent) == learner.M.L.fixed_hash(actor)
    groups = frozen_batch(panel, logic, parent, value, after, guard)
    params = tuple(learner.M.L.variables(actor))
    flat = torch.nn.utils.parameters_to_vector
    origin = flat(params).detach().clone()
    assert np.array_equal(origin.numpy(), np.load(SOURCE / "block-3/U_actor_accepted_04.npy", allow_pickle=False))
    floor = original.projection.ppo_objective(learner, actor, groups)
    assert floor == after["traces"]["U"]["actor"][-1]["final"]["ppo"]

    saved = sync.read(COVERAGE_DOC / "RESULTS.json")
    coverage_run = COVERAGE_RUN / "qualification"
    job = p.read(coverage_run / "INPUT_CONTRACT.json")["tasks"][TASK]["job"]
    current_path = coverage_run / "episode_00.npz"
    measured = panel.read_episode(logic, parent, current_path, TASK, job, record_slot=study.SLOT)
    assert measured["safe"] and all(saved["rows"][0][k] == v for k, v in measured.items())
    current = logic.load(current_path)
    old = logic.load(ROOT / auth["archive"])
    for key in ("initial_native_integration", "task_goal_xy", "scene_sha256"):
        assert np.array_equal(old[key], current[key]), key
    records = dict(zip(ARMS, (old, current), strict=True))
    states = {name: row["states"] for name, row in records.items()}
    dataset, targets, zero_noise = {}, {}, torch.zeros((191, 2), dtype=torch.float64)
    for name, record in records.items():
        guard()
        assert record["states"].shape == (191, 120)
        assert np.array_equal(record["states"][1:, 117:119], record["actions"][:-1])
        assert not record["ownership"].any() and not record["stochastic"].any()
        assert not record["end_flags"][:-1].any() and record["end_flags"][-1].tolist() == [0, 1, 0]
        dataset[name] = recurrent_features(torch, parent, states[name])
        targets[name] = original.projection.single_row_commands(logic, parent, states[name], zero_noise).double()
        if name == "current":
            assert np.array_equal(targets[name].numpy(), record["actions"])

    def loss(name):
        predicted = learner.M.location(actor, dataset[name]).clamp(-1, 1)
        return (predicted - targets[name]).square().mean()

    def verify(q):
        with torch.no_grad():
            commands = [original.projection.single_row_commands(logic, q, states[n], zero_noise) for n in ARMS]
            scores = {n: float((command.double()-targets[n]).square().mean())
                      for n, command in zip(ARMS, commands, strict=True)}
        return scores, learner.M.digest(commands)

    baseline, baseline_commands = verify(actor)
    ppo_grad = original.ppo_gradient(learner, actor, groups, params)
    assert ppo_grad.isfinite().all() and ppo_grad.norm() > 0
    unit_ppo = ppo_grad / ppo_grad.norm()
    dose = auth["dose"]
    gradients, directions = {}, {}
    for name in ARMS:
        grad = -flat(torch.autograd.grad(loss(name), params)).detach()
        assert grad.isfinite().all() and grad.norm() > 0
        gradients[name] = grad
        direction = grad / grad.norm()
        alignment = float(direction @ unit_ppo)
        tangent = direction - alignment * unit_ppo
        assert tangent.norm() > 1e-12
        directions[name] = (tangent / tangent.norm(), min(1., max(0., alignment)))

    pair, vectors = {}, {}
    for name, (tangent, low) in directions.items():
        def proposal(beta):
            guard()
            correction = dose * ((max(0., 1-beta*beta)**.5)*tangent + beta*unit_ppo)
            original.copy_vector(torch, params, origin + correction)
            return original.projection.ppo_objective(learner, actor, groups)

        beta, score = low, proposal(low)
        if score < floor:
            high = 1.
            score = proposal(high)
            if score >= floor:
                for _ in range(24):
                    beta = (low+high)/2
                    if proposal(beta) >= floor:
                        high = beta
                    else:
                        low = beta
            beta, score = high, proposal(high)
        mse, command_sha = verify(actor)
        vector = flat(params).detach().clone()
        norm = float((vector-origin).norm())
        pair[name] = dict(beta=beta, ppo=score, mse=mse, norm=norm,
                          command_sha256=command_sha, policy_sha256=actor.phash())
        vectors[name] = vector.numpy()

    gate = (
        all(row["ppo"] >= floor and row["mse"][name] < baseline[name]
            and abs(row["norm"]-dose) <= 1e-11 and row["command_sha256"] != baseline_commands
            for name, row in pair.items())
        and pair["archive"]["command_sha256"] != pair["current"]["command_sha256"]
        and pair["current"]["mse"]["current"] < pair["archive"]["mse"]["current"]
    )
    for name, vector in vectors.items():
        path = run / f"{name}.npy"
        if audit:
            assert np.array_equal(vector, np.load(path, allow_pickle=False))
        else:
            with path.open("xb") as f:
                np.save(f, vector, allow_pickle=False)
        pair[name]["vector_sha256"] = sync.file_sha(path)

    guard()
    cosine = torch.nn.functional.cosine_similarity(gradients["archive"], gradients["current"], dim=0)
    return dict(state="CANDIDATES_QUALIFIED" if gate else "MATCHED_GATE_FAILED",
                gate_pass=gate, candidate=pair, baseline_mse=baseline, ppo_floor=floor,
                parent_sha256=parent.phash(), gradients_cosine=float(cosine), rows_per_arm=191,
                duration_contract=dict(native=0, physics=0, commands=0),
                native_physics_steps=0, optimizer_steps=0, elapsed_seconds=time.monotonic()-started,
                isolation_sampled_seconds=isolation)


def drive():
    doc, run = paths(LABEL)
    driver.paths = paths
    root = sync.read(DOC / "AUTHORIZATION.json")
    auth = sync.read(doc / "AUTHORIZATION.json")
    assert sync.read(COVERAGE_DOC / "qualification/REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    assert sync.read(COVERAGE_DOC / "RESULTS.json")["current_success_history_qualified"]
    with (RUN / "driver.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not run.exists() and not (doc / "LAUNCH_INTENT.json").exists()
        remaining = int(auth["stop_epoch"]-time.time())
        assert remaining > auth["main_limit_s"] + auth["audit_limit_s"] + 130
        sync.save(doc / "LAUNCH_INTENT.json", dict(unit=UNIT, epoch=time.time()))
        driver.call(["systemd-run", "--user", f"--unit={UNIT}", "-p", f"WorkingDirectory={ROOT}",
                     "-p", "MemoryMax=8G", "-p", "MemorySwapMax=0", "-p", "CPUQuota=100%",
                     "-p", "AllowedCPUs=14", "-p", "Nice=19", "-p", f"RuntimeMaxSec={remaining}",
                     "/usr/bin/env", *driver.ENV, "taskset", "-c", "14", sys.executable, str(ENTRY), "--supervise"],
                    auth["outer_stop"], limit=15)
        ok = driver.closeout(LABEL, root, auth)
        result = sync.read(run / "main_result.json") if ok else dict(state="INCOMPLETE")
        sync.save(DOC / "RESULTS.json", result)
        driver.git_publish([DOC / "RESULTS.json"], "Publish the T820 matched history qualification", root["all_stop"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("drive", "supervise", "audit"):
        mode.add_argument(f"--{flag}", action="store_true")
    args = parser.parse_args()
    doc, run = paths(LABEL)
    auth = sync.read(doc / "AUTHORIZATION.json")
    if args.drive:
        drive()
    elif args.supervise:
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = doc, run, ENTRY
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        with (run / ("audit_result.json" if args.audit else "main_result.json")).open("x") as f:
            json.dump(solve(auth, run, args.audit), f, indent=2, allow_nan=False)
            f.write("\n")
