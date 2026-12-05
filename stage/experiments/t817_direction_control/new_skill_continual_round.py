"""A cold-audited sequential PPO round with independently collected arm batches."""

import argparse
import hashlib
import io
import json
import os
import time

import numpy as np

from g_seed0_pressure import CPU, PRIOR, SOURCE, check_resources as strict_resources, modules
from independent_stress_batch import checkpoint, evidence
from new_skill_continual_seed import DOC as BASE_DOC, RUN as SEED_RUN
from new_skill_pair_panel import ARMS, CAPS, NEW, OLD, SLOT, TASKS, RUN as PAIR_RUN, QUAL_DOC
from new_skill_update_preflight import measurement, primitive, protect_commands
from preflight import HOLD_TASK


SEEDS = {1: (2026120505, 2026120506, 2026120507, 2026120508),
         2: (2026120509, 2026120510, 2026120511, 2026120512)}
RESOURCE_READY = os.environ.get("STAGE_CONTINUAL_SCOUT_RECOVERY") == "1"


def paths(round_no):
    doc = BASE_DOC / f"round_{round_no}"
    run = SEED_RUN.with_name(f"new_skill_continual_round_{round_no}")
    if round_no == 2 and RESOURCE_READY:
        return doc / "resource_ready", run.with_name(run.name + "_resource_ready")
    return doc, run


def check_resources():
    try:
        strict_resources()
    except RuntimeError:
        if not RESOURCE_READY:
            raise
        from supervise_model_validation import wait_for_clear_cores

        doc, _ = paths(2)
        stop = json.loads((doc/"AUTHORIZATION.json").read_text())["stop_epoch"]
        wait_for_clear_cores(stop)
        strict_resources()


def backed(p, doc, run):
    assert p.read(run / "PROGRESS.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    assert p.read(doc / "BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    return p.read(run / "main_result.json")


def initial(p, learner, logic, original, round_no, recovered_predecessor=False):
    torch = learner.torch
    warm = checkpoint(logic, evidence(p), p) if round_no == 1 else None
    if round_no == 1:
        previous = backed(p, BASE_DOC, SEED_RUN)
        assert previous["state"] == "SAVED_PAIR_MATCHES_PRIOR_TRACE"
    else:
        doc, run = paths(round_no-1)
        if recovered_predecessor == "frozen_completion":
            previous = backed(p, doc / "frozen_completion", run.with_name(run.name + "_frozen_completion"))
        else:
            assert not recovered_predecessor
            previous = backed(p, doc, run)
        assert previous["state"] == "CONTINUAL_ROUND_COMPLETE"
    arms = {}
    for name in ARMS:
        actor, value, adam, v_adam = learner.make()
        params = tuple(learner.M.L.variables(actor))
        if round_no == 1:
            file = p.checked(dict(path=str(SEED_RUN/f"{name}.npy"), sha256=previous["parameter_files_sha256"][name]))
            original.copy_vector(torch, params, torch.from_numpy(np.load(file, allow_pickle=False)))
            moments = p.checked(dict(path=str(SEED_RUN/f"{name}.pt"), sha256=previous["adam_files_sha256"][name]))
            adam.load_state_dict(torch.load(moments, map_location="cpu", weights_only=True))
            value.load_state_dict(warm["value"])
            v_adam.load_state_dict(warm["value_opt"])
            assert actor.phash() == previous["final_policy_sha256"][name]
        else:
            row = previous["checkpoints"][name]
            file = p.checked(dict(path=str(run/f"{name}.pt"), sha256=row["file_sha256"]))
            saved = torch.load(file, map_location="cpu", weights_only=True)
            assert learner.M.digest(saved) == row["state_sha256"]
            learner.set_adapters(actor, saved["adapters"])
            value.load_state_dict(saved["value"])
            adam.load_state_dict(saved["actor_opt"])
            v_adam.load_state_dict(saved["value_opt"])
            assert actor.phash() == row["policy_sha256"]
        assert {int(item["step"]) for item in adam.state.values()} == {24+4*(round_no-1)}
        arms[name] = actor, value, adam, v_adam
    return arms


def learn(panel, logic, original, name, arm, records, rows, replay, anchor, recovery, radius, deadline,
          journal=None):
    learner = logic.L
    torch = learner.torch
    vector = torch.nn.utils.parameters_to_vector
    actor, value, adam, v_adam = arm
    params = tuple(learner.M.L.variables(actor))
    groups = panel.E.common_batch(learner, actor, value, records, rows)
    if journal is not None:
        lengths = [group[-1].numel() for group in groups]
        actual = journal.tensor("advantages", 0, torch.cat([group[-1] for group in groups]))
        groups = [(*group[:-1], values) for group, values in zip(groups, actual.split(lengths), strict=True)]
    advantage_hash = learner.M.digest([group[-1] for group in groups])
    before_actor = {int(item["step"]) for item in adam.state.values()}
    before_value = {int(item["step"]) for item in v_adam.state.values()}
    assert len(before_actor) == len(before_value) == 1
    frozen = learner.M.L.fixed_hash(actor)
    trace = dict(advantages_sha256=advantage_hash, actor=[], value=[], accepted=False)
    for step in range(4):
        check_resources()
        assert time.time() < deadline
        before = vector(params).detach().clone()
        baseline = measurement(logic, original, actor, groups, recovery, anchor[0], anchor[2])
        adam.zero_grad(set_to_none=True)
        loss = panel.E.actor_objective(learner, actor, groups, replay, (1, 1), initial_step=step == 0)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        if journal is not None:
            journal.gradients("actor_gradient", step, params)
        gradient = learner.M.digest([param.grad for param in params])
        adam.step()
        proposal = vector(params).detach().clone()
        if journal is not None:
            journal.tensor("actor_proposal", step, proposal, exact=True)
        raw = measurement(logic, original, actor, groups, recovery, anchor[0], anchor[2])
        floor = max(baseline["ppo"], raw["ppo"])
        accepted, detail = True, []
        if name == "command_only":
            accepted, detail = protect_commands(logic, original, actor, params, proposal, groups,
                                                  recovery, anchor, floor, radius)
        if journal is not None:
            actual = journal.tensor("actor_accepted", step, vector(params).detach())
            if journal.audit:
                original.copy_vector(torch, params, actual)
                if name == "command_only" and accepted:
                    verify = measurement(logic, original, actor, groups, recovery, anchor[0], anchor[2])
                    assert verify["hold_max"] <= 0.0002
                    assert verify["ppo"] >= floor-1e-12
                    assert float((actual-proposal).norm()) <= radius+1e-12
        step_norm = float((vector(params).detach()-before).norm())
        accepted = bool(accepted and step_norm > 0)
        trace["actor"].append(dict(accepted=accepted, loss=float(loss.detach()), clipped_grad_sha256=gradient,
            pre_clip_gradient_norm=float(norm), step_norm=step_norm, proposal=raw, policy_sha256=actor.phash(),
            adam_sha256=learner.M.digest(adam.state_dict()), iterations=detail))
        if not accepted:
            return trace if journal is None else journal.finish(trace)
    value_params = tuple(value.parameters())
    for value_step in range(16):
        check_resources()
        assert time.time() < deadline
        v_adam.zero_grad(set_to_none=True)
        loss = torch.stack([(value(features["f"])-target).square().mean()
                            for features, _, _, target, _ in groups]).mean()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(value_params, 1., error_if_nonfinite=True)
        if journal is not None:
            journal.gradients("value_gradient", value_step, value_params)
        v_adam.step()
        trace["value"].append(dict(loss=float(loss.detach()), pre_clip_gradient_norm=float(norm),
            value_sha256=learner.M.digest(value.state_dict()), adam_sha256=learner.M.digest(v_adam.state_dict())))
    assert {int(item["step"]) for item in adam.state.values()} == {next(iter(before_actor))+4}
    assert {int(item["step"]) for item in v_adam.state.values()} == {next(iter(before_value))+16}
    assert frozen == learner.M.L.fixed_hash(actor)
    assert all(torch.isfinite(param).all().item() for param in [*params, *value.parameters()])
    trace["accepted"] = True
    return trace if journal is None else journal.finish(trace)


def checkpoint_differences(torch, left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        return [value for key in left for value in checkpoint_differences(torch, left[key], right[key])]
    if isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        return [value for a, b in zip(left, right, strict=True) for value in checkpoint_differences(torch, a, b)]
    if isinstance(left, torch.Tensor):
        assert left.shape == right.shape and left.dtype == right.dtype
        if torch.equal(left, right):
            return []
        return [float((left.double()-right.double()).abs().max())]
    return [] if left == right else [None]


def save_checkpoint(learner, run, name, arm, audit, *, inspect_prefix=False, exact_tensor_audit=False):
    state = learner.checkpoint(arm)
    stream = io.BytesIO()
    learner.torch.save(state, stream)
    payload = stream.getvalue()
    main = run / f"{name}.pt"
    if audit:
        archived = main.read_bytes()
        if inspect_prefix:
            torch = learner.torch
            saved = torch.load(io.BytesIO(archived), map_location="cpu", weights_only=True)
            differences = {}
            for component in state:
                values = checkpoint_differences(torch, state[component], saved[component])
                differences[component] = dict(differing_leaves=len(values),
                    max_numeric_abs_diff=max((value for value in values if value is not None), default=0.0),
                    nonnumeric_differences=values.count(None))
            result = dict(policy_sha256=saved["policy_hash"], state_sha256=learner.M.digest(saved),
                          file_sha256=hashlib.sha256(archived).hexdigest(),
                          cold_policy_sha256=arm[0].phash(), serialized_byte_exact=(payload == archived),
                          component_differences=differences)
            learner.set_adapters(arm[0], saved["adapters"])
            assert arm[0].phash() == saved["policy_hash"]
            return result
        if exact_tensor_audit:
            saved = learner.torch.load(io.BytesIO(archived), map_location="cpu", weights_only=True)
            assert not checkpoint_differences(learner.torch, state, saved)
            assert learner.M.digest(state) == learner.M.digest(saved)
            payload = archived
        else:
            assert payload == archived
    else:
        with main.open("xb") as f:
            f.write(payload)
    return dict(policy_sha256=arm[0].phash(), state_sha256=learner.M.digest(state),
                file_sha256=hashlib.sha256(payload).hexdigest())


def solve(round_no, audit, *, prefix=False, inspect_prefix=False):
    assert not prefix or (round_no == 1 and audit)
    assert not inspect_prefix or prefix
    doc, run = paths(round_no)
    isolation = time.monotonic()
    while time.monotonic() - isolation < 30:
        check_resources()
        time.sleep(0.5)
    started = time.monotonic()
    panel, logic, _, factory = modules()
    import outcome_margin as original
    from seed2_qualified_label import load as load_recovery

    if RESOURCE_READY:
        import new_skill_update_preflight as projection

        projection.check_resources = check_resources
    p, learner = panel.P, logic.L
    torch = learner.torch
    auth = p.read(doc / "AUTHORIZATION.json")
    journal_enabled = auth.get("gradient_replay", False)
    seeds = SEEDS[round_no]
    assert list(seeds) == auth["seeds"] and round_no == auth["round"]
    arms = initial(p, learner, logic, original, round_no, auth.get("recovered_predecessor", False))
    pre_hashes = {name: arm[0].phash() for name, arm in arms.items()}
    assert pre_hashes == auth["initial_policy_sha256"]
    assert len(set(pre_hashes.values())) == 2
    jobs = p.read(PAIR_RUN / "INPUT_CONTRACT.json")
    assert tuple(jobs["tasks"]) == TASKS
    assert [jobs["tasks"][name]["job"]["case"]["step_cap"] for name in TASKS] == list(CAPS)
    for entry in jobs["tasks"].values():
        p.checked(dict(path=entry["job"]["exact_snapshot"], sha256=entry["reset_snapshot_sha256"]))
    new_size = p.read(QUAL_DOC/"CAPACITY.json")["sizing"][NEW]["padded_record_bytes"]
    max_bytes = max(new_size, panel.capacity(logic)["worst_record_bytes"])
    assert max_bytes < SLOT and SLOT*auth["max_native"] < auth["run_bytes_max"]
    _, replay_base, _, _, _ = original.experiment.load_start(logic)
    replay = panel.E.check.replay_features(logic, replay_base)
    recovery = load_recovery(logic, replay_base, original)
    parent = p.read(SOURCE / "main.json")
    radius = parent["maximum_added_parameter_norm"]
    prior = p.read(PRIOR / "main_result.json")["rows"][3]
    assert prior["task"] == HOLD_TASK and prior["safe"] and prior["policy_sha256"] == parent["rescue"]["policy_sha256"]
    old_path = p.checked(dict(path=str(PRIOR/"episode_03.npz"), sha256=prior["raw_sha256"]))
    old = panel.restore_record(logic, logic.load(old_path))
    history = (old["states"], learner.M.features(replay_base, old, HOLD_TASK, prior["raw_sha256"]),
               torch.from_numpy(old["actions"]).double())
    setup = dict(initial_policy_sha256=pre_hashes, seeds=list(seeds), slot_bytes=SLOT,
                 maximum_padded_record_bytes=max_bytes, factory=factory.install(logic))
    panel.OUT = logic.C.OUT = logic.C.DOC = run
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    deadline = min(auth["stop_epoch"], time.time() + max(0, limit-(time.monotonic()-started)))
    rows, reset_ids, traces, final, verdicts = [], [], {}, {}, {}

    def reset(task):
        if not audit:
            assert panel.collect(logic, arms[ARMS[0]][0], task, jobs["tasks"][task]["job"], 0, deadline,
                                 cancel=True, check_resources=check_resources, record_slot=SLOT) == "ZERO_STEP_PASS"
        reset_ids.append(task)

    def evaluate(name, task, seed=None):
        check_resources()
        actor = arms[name][0]
        job = jobs["tasks"][task]["job"]
        i = len(rows)
        if not audit:
            panel.collect(logic, actor, task, job, i, deadline, check_resources=check_resources,
                          record_slot=SLOT, policy_seed=seed)
        path = run/f"episode_{i:02d}.npz"
        row = panel.read_episode(logic, actor, path, task, job, record_slot=SLOT, policy_seed=seed)
        rows.append(dict(row, arm=name, policy_sha256=actor.phash(), seed=seed))
        if prefix:
            assert rows[-1] == p.read(run/f"completed_{i:02d}.json")
        if not audit:
            p.save(run/f"completed_{i:02d}.json", rows[-1])
        if seed is not None:
            return panel.restore_record(logic, logic.load(path))

    if audit:
        assert p.read(run/"PREFLIGHT.json") == setup
        assert p.read(run/"INPUT_CONTRACT.json") == jobs
    else:
        p.save(run/"PREFLIGHT.json", setup)
        p.save(run/"INPUT_CONTRACT.json", jobs)
        backward, step = torch.Tensor.backward, torch.optim.Adam.step
        logic.Native.start(CPU-8, deadline)
        torch.Tensor.backward, torch.optim.Adam.step = backward, step
    try:
        reset(NEW)
        for name in ARMS:
            records = [evaluate(name, NEW, seed) for seed in seeds]
            journal = None
            if journal_enabled:
                from new_skill_round_journal import Journal

                journal = Journal(run, name, audit, torch)
            traces[name] = learn(panel, logic, original, name, arms[name], records, rows[-4:],
                                 replay, history, recovery, radius, deadline, journal)
            if not traces[name]["accepted"]:
                break
            final[name] = save_checkpoint(learner, run, name, arms[name], audit,
                                          inspect_prefix=inspect_prefix, exact_tensor_audit=journal_enabled)
        if len(final) == len(ARMS):
            for task in OLD if prefix else TASKS:
                if task not in reset_ids:
                    reset(task)
                for name in ARMS:
                    evaluate(name, task)
            for name in ARMS:
                tested = [row for row in rows if row["arm"] == name and row["seed"] is None]
                lost = [row["task"] for row in tested if row["task"] in OLD and not row["safe"]]
                verdicts[name] = dict(old_retained=len(OLD)-len(lost), old_lost=lost,
                    new_acquired=next((row["safe"] for row in tested if row["task"] == NEW), None),
                    stochastic_safe=sum(row["safe"] for row in rows if row["arm"] == name and row["seed"] is not None))
    finally:
        if not audit:
            assert logic.Native.close() == os.getpid()
    if prefix:
        assert len(final) == 2 and len(rows) == 12
        part_path = run / "partial_12.npz"
        partial = panel.restore_record(logic, logic.load(part_path))
        structure = logic.record_audit.structure(partial, allow_partial=True,
                                                  autonomous_task=NEW, step_cap=CAPS[-1])
        assert structure["state"] == "PARTIAL_PRESERVED" and partial["policy"].item() == final["U"]["policy_sha256"]
        assert not partial["end_flags"].any()
        assert p.sha(partial["initial"].tobytes()) == jobs["tasks"][NEW]["job"]["initial_contract"]["integration_sha256"]
        assert partial["scene"].item() == jobs["tasks"][NEW]["job"]["initial_contract"]["scene_sha256"]
        committed = int(partial["counts"].sum())
        assert 0 <= structure["steps"]-committed < 100
    elif audit:
        assert p.read(run/"ZERO_STEP_RESETS.json") == reset_ids
    else:
        p.save(run/"ZERO_STEP_RESETS.json", reset_ids)
    physics = sum(row["physics"] for row in rows)
    commands = len(rows)+len(reset_ids)+2
    a_updates = sum(len(trace["actor"]) for trace in traces.values())
    v_updates = sum(len(trace["value"]) for trace in traces.values())
    if verdicts:
        assert len(rows) == (12 if prefix else 14) and a_updates == 8 and v_updates == 32
    assert len(rows) <= auth["max_native"] and physics <= auth["max_physics"] and commands <= auth["max_commands"]
    check_resources()
    if prefix:
        return dict(state="TRAINING_AND_OLD_PREFIX_COMPARED" if inspect_prefix else
                    "TRAINING_AND_OLD_PREFIX_COLD_AUDITED", round=round_no, rows=rows,
            verdicts=verdicts, traces=traces, checkpoints=final, native_physics_steps=physics,
            actor_optimizer_steps=a_updates, value_optimizer_steps=v_updates,
            partial=dict(structure, raw_sha256=p.sha(part_path.read_bytes()), committed_steps=committed))
    return dict(state="CONTINUAL_ROUND_COMPLETE" if verdicts else "PROTECTED_UPDATE_NOT_QUALIFIED",
        round=round_no, verdicts=verdicts, rows=rows, traces=traces, checkpoints=final,
        native_runs=len(rows), native_physics_steps=physics, accounting_commands=commands,
        actor_optimizer_steps=a_updates, value_optimizer_steps=v_updates, optimizer_steps=a_updates+v_updates,
        extra_audit_physics_steps=0, elapsed_seconds=time.monotonic()-started,
        isolation_sampled_seconds=started-isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, choices=SEEDS, required=True)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    result = solve(args.round, args.audit)
    with (paths(args.round)[1] / ("audit_result.json" if args.audit else "main_result.json")).open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False, default=primitive)
        f.write("\n")
