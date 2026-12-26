"""Cold reconstruction for the Stage paired safety-PPO pilot."""


import safety_ppo_paired_pilot as pilot


def reconstruct(env, obj, fixed, groups, rows, old_multiplier, arm, guard):
    prior, _, _, _, learner, torch, _ = env
    actor, value, actor_optimizer, value_optimizer = obj
    outcome = [row["outcome"] for row in rows]
    collision = [int(x == "collision") for x in outcome]
    assert all(x in ("collision", "timeout", "arrival") for x in outcome)
    assert [row["cost"] for row in rows] == collision
    for row in rows:
        flag, arrival, timeout, check = map(bool, row["raw_terminal_flags"])
        assert flag == check and not (timeout and (arrival or flag))
        if flag:
            assert row["outcome"] == "collision"
        elif arrival:
            assert row["outcome"] == "arrival" and row["final_distance_m"] <= .2
        else:
            assert timeout and row["outcome"] == "timeout" and row["physics"] == pilot.CAP
    fraction = collision.count(1) * .25
    multiplier = max(old_multiplier + (fraction - .25) / 2, 0.) if arm == "safety" else 0.
    metadata = dict(costs=collision, collision_fraction=fraction, lambda_before=old_multiplier,
                    lambda_after=multiplier)
    if arm == "ordinary":
        metadata.update(prior.update(obj, learner, groups, outcome, fixed, guard))
        return metadata

    before = actor.phash()
    variables = [param for param in actor.parameters() if param.requires_grad]
    rewards = {"collision": -1., "timeout": 0., "arrival": 1.}
    with torch.no_grad():
        targets = []
        for group, result in zip(groups, outcome, strict=True):
            old = learner.density(group["loc"], group["raw"])
            target = torch.full_like(old, rewards[result])
            targets.append((old, target, target - value(group["f"])))

    error, trace = 0., []
    for epoch in range(4):
        guard()
        actor_optimizer.zero_grad(set_to_none=True)
        clipped_rewards, clipped_costs = [], []
        for group, (old, _, advantage), terminal_cost in zip(groups, targets, collision, strict=True):
            location = learner.M.location(actor, group)
            ratio = (learner.density(location, group["raw"]) - old).exp()
            if epoch == 0:
                error = max(float((ratio.detach() - 1).abs().max()), error)
                assert error < 1e-10
            clipped = torch.clamp(ratio, .8, 1.2)
            clipped_rewards.append(torch.minimum(ratio * advantage, clipped * advantage).sum() / 512)
            if multiplier:
                clipped_costs.append(torch.maximum(ratio * terminal_cost, clipped * terminal_cost).mean())
        objective = -torch.stack(clipped_rewards).mean()
        if multiplier:
            objective = objective + multiplier * torch.stack(clipped_costs).mean()
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(variables, 1., error_if_nonfinite=True)
        actor_optimizer.step()
        trace.append([float(objective.detach()), float(norm)])
    for _ in range(16):
        guard()
        value_optimizer.zero_grad(set_to_none=True)
        squared_errors = [(value(group["f"]) - target).square().mean()
                          for group, (_, target, _) in zip(groups, targets, strict=True)]
        torch.stack(squared_errors).mean().backward()
        torch.nn.utils.clip_grad_norm_(value.parameters(), 1., error_if_nonfinite=True)
        value_optimizer.step()
    assert learner.M.L.fixed_hash(actor) == fixed
    metadata.update(before=before, after=actor.phash(), state_sha256=learner.M.digest(prior.snapshot(obj)),
                    initial_ratio_max_error=error, actor_losses_and_gradient_norms=trace,
                    actor_updates=4, value_updates=16)
    return metadata


def preflight(env, auth, work, guard):
    prior, _, kernel, _, learner, torch, _ = env
    read = pilot.read
    reported = read(work / "FIXTURES.json")
    old = read(pilot.HISTORICAL)
    source = pilot.RUN_BASE / "t786_prefix_ppo_replication_02" / "audit"
    jobs = [dict(job, prefix=0) for job in old["train"][0]]
    for arm, cpu in (("ordinary", 12), ("safety", 13)):
        obj, fixed = pilot.make_state(env, auth)
        assert learner.M.digest(prior.snapshot(obj)) == reported[str(cpu)]["initial"]
        rows, groups = zip(*(pilot.episode_inputs(env, old, job, obj[0], source / job["id"], guard)
                             for job in jobs), strict=True)
        multiplier = 0.
        for candidate in reported[str(cpu)]["batches"]:
            with torch.no_grad():
                rebased = []
                for group in groups:
                    center = learner.M.location(obj[0], group)
                    rebased.append(dict(group, loc=center, raw=center + (group["raw"] - group["loc"])))
            rebuilt = reconstruct(env, obj, fixed, rebased, rows, multiplier, arm, guard)
            kernel.same_bits(torch, rebuilt, candidate)
            multiplier = rebuilt["lambda_after"]

    jobs = [job["id"] for job in auth["evaluate"]]
    ordinary = dict.fromkeys(jobs, "arrival")
    for key in jobs[:4]:
        ordinary[key] = "collision"
    safety = dict(ordinary)
    safety[jobs[0]] = "arrival"
    safety[jobs[1]] = "arrival"
    assert pilot.acceptance(dict(ordinary=ordinary, safety=safety))["pass_gate"]
    for key, outcome in ((jobs[0], "missing"), (jobs[-1], "timeout")):
        altered = dict(safety)
        altered[key] = outcome
        assert not pilot.acceptance(dict(ordinary=ordinary, safety=altered))["pass_gate"]
    return dict(verified=True, bitwise_batches=4, positive_lambda_chain=[.25, .5],
                acceptance_cases=3, native_initializations=0, native_physics_steps=0)


def audit(env, auth, work, guard):
    prior, _, kernel, _, _, torch, _ = env
    results, tables = {}, {}
    pilot.compare_first_batch(work, auth)
    for arm in pilot.ARMS:
        obj, fixed = pilot.make_state(env, auth)
        batches, all_rows = [], []
        multiplier = 0.
        for index, jobs in enumerate(auth["train"], 1):
            rows, groups = zip(*(pilot.episode_inputs(env, auth, job, obj[0], work / arm / job["id"], guard)
                                 for job in jobs), strict=True)
            rebuilt = reconstruct(env, obj, fixed, groups, rows, multiplier, arm, guard)
            checkpoint = pilot.state_dir(work, arm, index)
            kernel.same_bits(torch, pilot.read(checkpoint / "UPDATE.json"), rebuilt)
            stored = torch.load(checkpoint / "model.pt", map_location="cpu", weights_only=True)
            kernel.same_bits(torch, prior.snapshot(obj), stored)
            multiplier = rebuilt["lambda_after"]
            batches.append(rebuilt)
            all_rows.extend(rows)
        eval_rows = [pilot.episode_inputs(env, auth, job, obj[0], work / arm / job["id"], guard)[0]
                     for job in auth["evaluate"]]
        tables[arm] = {row["id"]: row["outcome"] if row["cost"] is not None else "missing"
                       for row in eval_rows}
        results[arm] = dict(train=all_rows, batches=batches, evaluation=eval_rows, final_policy=obj[0].phash())
    complete = pilot.acceptance(tables)
    evidence_bytes = pilot.tree_bytes(work)
    paths = list(work.glob("*/*/ATTEMPT.json"))
    attempts = sum(len(row["train"]) + len(row["evaluation"]) for row in results.values())
    physical = sum(item["physics"] for row in results.values() for item in [*row["train"], *row["evaluation"]])
    assert attempts == len(paths) == pilot.MAX_ATTEMPTS and physical <= pilot.MAX_STEPS
    return dict(verified=True, results=results, gate=complete, native_attempts=attempts,
                physical_steps=physical, audit_native_initializations=0, audit_physics_steps=0,
                audit_actor_steps=16, audit_value_steps=64, evidence_bytes=evidence_bytes)
