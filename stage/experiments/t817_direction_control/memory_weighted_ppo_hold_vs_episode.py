"""Audit two weightings on fixed PPO batches with disposable tensor arithmetic."""

import math
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_ppo_readonly_review_recovery as review


prior, cycle = review.prior, review.cycle
DOC = review.DOC.with_name("ppo_hold_vs_episode_attribution")
RUN = review.RUN.with_name(DOC.name)
ENTRY = Path(__file__).resolve()
UNIT = "stage-ppo-hold-vs-episode"
COS_LIMIT, LOG_DENSITY_GAIN = 0.98, 0.001


def register():
    cycle.quiet()
    assert os.sched_getaffinity(0) == {14}
    assert not RUN.exists() and not (DOC / "AUTHORIZATION.json").exists()
    assert cycle.verified_close(review.DOC)["qualification_state"] == "READONLY_REVIEW_PASS"
    auth = cycle.read(review.DOC / "AUTHORIZATION.json")
    pins = auth["inputs_sha256"]
    review_entry = str(review.ENTRY.relative_to(cycle.ROOT))
    registered_review_sha = pins.pop(review_entry)
    for name, digest in pins.items():
        assert not any(word in name for word in cycle.FORBIDDEN), name
        assert cycle.file_sha(cycle.ROOT / name) == digest, name
    review_result = review.RUN / "main_result.json"
    sources = [ENTRY, DOC / "PROTOCOL.md", DOC / "LITERATURE.md", DOC / "PRECHECK.md",
               review.DOC / "EXECUTION.json", review_result, review.ENTRY,
               *cycle.verified_index(review.DOC, [review_result, review.ENTRY])]
    for source in sources:
        pins[str(source.relative_to(cycle.ROOT))] = cycle.file_sha(source)
    now = time.time()
    auth.update(unit=UNIT + ".service", start_epoch=now, stop_epoch=now + 330,
                scout_wait_stop_epoch=now + 120, max_gradients_per_role=64,
                parent_review_entry_hashes=dict(registration=registered_review_sha, archived=pins[review_entry]),
                primary_gate=dict(max_cosine_exclusive=COS_LIMIT, min_log_density_gain=LOG_DENSITY_GAIN))
    cycle.write(DOC / "AUTHORIZATION.json", auth)
    cycle.service.launch(UNIT, "14-15", 335, (ENTRY, "supervise"), DOC / "LAUNCH.json")


def batch_inputs(learner, actor, value, base, rows, guard):
    torch = learner.torch
    groups = []
    for row in rows:
        guard()
        folder = base / row["id"]
        attempt = cycle.read(folder / "ATTEMPT.json")
        prefix = attempt["prefix"]
        assert attempt["policy"] == actor.phash()
        trace = prior.pair.load_npz(folder / "commands.npz")
        episode = prior.pair.load_npz(folder / "episode.npz")
        flags = episode["end_flags"]
        assert not flags[:-1].any() and flags[-1].sum() == 1
        outcome = ("collision", "arrival", "timeout")[int(np.flatnonzero(flags[-1])[0])]
        assert row["outcome"] == outcome
        with torch.no_grad():
            features, logits, hidden = [], [], None
            for packet in trace["packets"]:
                obs = actor.normalized(torch.from_numpy(packet[None]))
                _, hidden = actor.core(actor.encoder(obs)[None], hidden)
                features.append(torch.cat((hidden[0], obs), dim=-1)[0])
                logits.append(actor.head(hidden[0])[0])
            group = dict(f=torch.stack(features)[prefix:], logits=torch.stack(logits)[prefix:])
            raw = torch.from_numpy(trace["raw_actions"][prefix:])
            loc = torch.from_numpy(trace["locations"][prefix:])
            old = learner.density(loc, raw)
            innovations = trace["innovations"][prefix:]
            np.testing.assert_array_equal(raw.numpy(), loc.numpy() + .05 * innovations)
            reference_density = (-.5 * innovations ** 2 - math.log(.05 * math.sqrt(2 * math.pi))).sum(axis=-1)
            assert len(raw) == row["holds"] > 0
            assert float((learner.M.location(actor, group) - loc).abs().max()) < 1e-10
            assert np.max(np.abs(old.numpy() - reference_density)) < 1e-10
            predicted = value(group["f"])
            if row["batch"] == 1:
                assert not predicted.any()
            advantage = float(outcome == "arrival") - float(outcome == "collision") - predicted
            assert math.isclose(float(advantage.abs().sum()), row["abs_advantage_sum"], abs_tol=1e-9)
        near = None
        if row["key"] == "south" and outcome == "arrival":
            poses = prior.pair.load_npz(folder / "physics.npz")["poses"].T
            indices = trace["starts"][prefix:].astype(int)
            near = np.linalg.norm(poses[indices, :2] - episode["goal"], axis=1) <= .65
            assert near.any()
        groups.append(dict(group=group, raw=raw, old=old, advantage=advantage,
                           near=near, id=row["id"], outcome=outcome, holds=len(raw)))
    assert len(groups) == 4
    return groups


def virtual_update(torch, learner, actor, groups, params, opt_state, weights, guard):
    """Reconstruct the four single-tensor Adam arithmetic steps on local copies."""
    class Locations(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.actor = actor

        def forward(self):
            return tuple(learner.M.location(self.actor, item["group"]) for item in groups)

    wrapper = Locations()
    names = ["actor." + name for name in params]
    current = [p.detach().clone().requires_grad_() for p in params.values()]
    if opt_state is None:
        moments = [(torch.zeros_like(p), torch.zeros_like(p)) for p in current]
        step_start, lr, eps, betas = 0, 3e-5, 1e-8, (.9, .999)
    else:
        config, = opt_state["param_groups"]
        assert len(config["params"]) == len(current) and not config["weight_decay"] and not config["amsgrad"]
        assert not config["foreach"] and not config["fused"] and not config["maximize"]
        states = [opt_state["state"][index] for index in config["params"]]
        step_start, = set(int(state["step"]) for state in states)
        lr, eps, betas = (config[key] for key in ("lr", "eps", "betas"))
        moments = [(s["exp_avg"].clone(), s["exp_avg_sq"].clone()) for s in states]
    beta1, beta2 = betas
    first_gradient = None
    recorded_losses = []
    for step in range(step_start + 1, step_start + 5):
        guard()
        locations = torch.func.functional_call(wrapper, dict(zip(names, current, strict=True)), ())
        terms = []
        for location, item, weight in zip(locations, groups, weights, strict=True):
            ratio = (learner.density(location, item["raw"]) - item["old"]).exp()
            adv = item["advantage"]
            terms.append(torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv).sum() / 512 * weight)
        loss = -torch.stack(terms).mean()
        gradient = torch.autograd.grad(loss, current)
        norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in gradient]))
        factor = (1. / (norm + 1e-6)).clamp(max=1.)
        recorded_losses.append([float(loss.detach()), float(norm)])
        if first_gradient is None:
            first_gradient = torch.cat([g.flatten() for g in gradient])
        with torch.no_grad():
            for param, grad, (avg, avg2) in zip(current, gradient, moments, strict=True):
                grad = grad * factor
                avg.lerp_(grad, 1 - beta1)
                avg2.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                denom = (avg2.sqrt() / math.sqrt(1 - beta2 ** step)).add_(eps)
                param.addcdiv_(avg, denom, value=-lr / (1 - beta1 ** step))
    with torch.no_grad():
        locations = torch.func.functional_call(wrapper, dict(zip(names, current, strict=True)), ())
        densities = [learner.density(loc, item["raw"]) - item["old"]
                     for loc, item in zip(locations, groups, strict=True)]
        delta = torch.cat([(new - old).flatten() for new, old in zip(current, params.values(), strict=True)])
    return current, moments, first_gradient, delta, densities, recorded_losses


def cosine(a, b):
    denominator = a.norm() * b.norm()
    assert float(denominator) > 0
    return float((a @ b / denominator).clamp(-1, 1))


def compare(torch, learner, actor, value, snapshots, rows, base, batch, guard):
    before, after = snapshots[batch - 1:batch + 1]
    learner.set_adapters(actor, before["adapters"])
    assert actor.phash() == before["policy"]
    value.load_state_dict(before["value"])
    params = {name: p for name, p in actor.named_parameters() if name in before["adapters"]}
    assert sum(p.numel() for p in params.values()) == 11906
    groups = batch_inputs(learner, actor, value, base, rows, guard)
    total = sum(item["holds"] for item in groups)
    equal_weights = [total / (4 * item["holds"]) for item in groups]
    original = virtual_update(torch, learner, actor, groups, params, before["actor_opt"], [1.] * 4, guard)
    equal = virtual_update(torch, learner, actor, groups, params, before["actor_opt"], equal_weights, guard)

    param_error = max(float((p.detach() - after["adapters"][name]).abs().max())
                      for name, p in zip(params, original[0], strict=True))
    archived_opt = after["actor_opt"]
    adam_keys, = [entry["params"] for entry in archived_opt["param_groups"]]
    moment_error = max(float((moment - archived_opt["state"][key][field]).abs().max())
                       for key, pair in zip(adam_keys, original[1], strict=True)
                       for field, moment in zip(("exp_avg", "exp_avg_sq"), pair, strict=True))
    meta = cycle.read(base / f"batch_{batch}.json")
    loss_error = float(np.max(np.abs(np.asarray(original[5]) - meta["actor_losses_and_gradient_norms"])))
    assert max(param_error, moment_error, loss_error) < 1e-10, (param_error, moment_error, loss_error)

    absolute_adv = [float(item["advantage"].abs().sum()) for item in groups]
    equal_adv = [a * w for a, w in zip(absolute_adv, equal_weights, strict=True)]
    trajectories = []
    for item, base_adv, episode_adv, before_density, after_density in zip(
            groups, absolute_adv, equal_adv, original[4], equal[4], strict=True):
        row = dict(id=item["id"], outcome=item["outcome"], holds=item["holds"],
                   original_weight_share=item["holds"] / total, equal_weight_share=.25,
                   original_abs_advantage_share=base_adv / sum(absolute_adv),
                   equal_abs_advantage_share=episode_adv / sum(equal_adv))
        if item["near"] is not None:
            difference = after_density - before_density
            row.update(south_success=True, near_holds=int(item["near"].sum()),
                       near_mean_log_density_gain=float(difference[item["near"]].mean()))
        trajectories.append(row)
    result = dict(batch=batch, holds=total, gradient_cosine=cosine(original[2], equal[2]),
                  displacement_cosine=cosine(original[3], equal[3]),
                  gradient_l2=[float(variant[2].norm()) for variant in (original, equal)],
                  displacement_l2=[float(variant[3].norm()) for variant in (original, equal)],
                  original_parameter_max_error=param_error, original_moment_max_error=moment_error,
                  original_loss_or_grad_norm_max_error=loss_error, trajectories=trajectories)
    return result, (original[3], equal[3])


def solve(auth, role):
    import torch
    from g_seed0_pressure import modules

    guard = cycle.worker_guard(RUN, auth, role)
    real_grad = torch.autograd.grad
    _, logic, _, _ = modules()
    cpu = auth["role_cpus"][role]
    os.sched_setaffinity(0, {cpu})
    learner = logic.L
    _, actor, fixed = prior.core.load_models(logic, auth)
    torch.autograd.grad = real_grad
    import mujoco

    mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = prior.core.forbid
    logic.Native.start = prior.core.forbid
    torch.optim.Optimizer.__init__ = prior.core.forbid
    assert torch.get_num_threads() == 1 and not torch.cuda.is_initialized()
    initial = learner.adapters(actor)
    policy = actor.phash()
    archived = cycle.read(review.RUN / "main_result.json")
    replication = review.old.replication
    outputs = []
    for arm in archived["arms"]:
        trial, name = arm["trial"], arm["arm"]
        root = (replication.repair.RUN if name == "prefix" else prior.RUN) if trial == 1 else replication.RUN
        base = root / ("main" if name == "prefix" else "audit")
        value = learner.M.Value({1: 2026121020, 2: 2026121030}[trial])
        snapshots = [dict(adapters=initial, value={k: v.detach().clone() for k, v in value.state_dict().items()},
                          actor_opt=None, policy=policy)]
        for b in (1, 2):
            path = base / f"batch_{b}.pt"
            meta = cycle.read(path.with_suffix(".json"))
            assert cycle.file_sha(path) == meta["model_file_sha256"]
            snapshot = torch.load(path, map_location="cpu", weights_only=True)
            assert learner.M.digest(snapshot) == meta["state_sha256"]
            snapshots.append(snapshot)
        batches = [compare(torch, learner, actor, value, snapshots,
                           [r for r in arm["rows"] if r["batch"] == batch], base, batch, guard)
                   for batch in (1, 2)]
        outputs.append(dict(trial=trial, arm=name, batches=[b for b, _ in batches],
                            batch_displacement_cosine=[cosine(a, b) for a, b in
                                                       zip(batches[0][1], batches[1][1], strict=True)]))
    assert learner.M.L.fixed_hash(actor) == fixed and os.sched_getaffinity(0) == {cpu}
    successful = [(a, b, r) for a in outputs for b in a["batches"] for r in b["trajectories"]
                  if r.get("south_success")]
    assert len(successful) == 6 and len([1 for a, _, _ in successful if a["arm"] == "prefix"]) == 2
    gate = [dict(trial=a["trial"], id=r["id"], cosine=b["displacement_cosine"],
                 near_log_density_gain=r["near_mean_log_density_gain"],
                 passed=b["displacement_cosine"] < COS_LIMIT and r["near_mean_log_density_gain"] >= LOG_DENSITY_GAIN)
            for a, b, r in successful if a["arm"] == "prefix"]
    assert [row["trial"] for row in gate] == [1, 2]
    return dict(state="PPO_WEIGHT_ATTRIBUTION_AUDITED", arms=outputs, gate=gate,
                gate_pass=all(row["passed"] for row in gate), gradients_per_role=64,
                south_training_arrivals=len(successful), native_initializations=0,
                native_physics_steps=0, optimizer_steps=0, persistent_weight_updates=0)


def findings(result, status):
    title = "# PPO 按持有与按回合等权更新归因\n\n"
    if result is None:
        status["qualification_state"] = "ATTRIBUTION_INCOMPLETE"
        return title + "执行未完成。保留执行和错误记录，本轮没有可判定的科学结果。\n"
    passed = result["gate_pass"]
    status["qualification_state"] = "ATTRIBUTION_GATE_PASS" if passed else "ATTRIBUTION_GATE_NOT_MET"
    errors = [batch["original_parameter_max_error"] for arm in result["arms"] for batch in arm["batches"]]
    lines = [title.rstrip(), "", f"八个历史批次均通过原权重重建。最大参数误差 {max(errors):.3g}。两角色逐字节一致。"
             "零初始化、零物理步、零优化器调用，无持久化权重更新。", "",
             "| 训练实例/臂 | 批次 | 南内带训练到达 | 原持有权重 | 等回合权重 | 位移余弦 | 末段对数密度差（nats） |",
             "|---|---:|---|---:|---:|---:|---:|"]
    for arm in result["arms"]:
        for batch in arm["batches"]:
            for row in batch["trajectories"]:
                if row.get("south_success"):
                    lines.append(f"| T{arm['trial']} {arm['arm']} | {batch['batch']} | "
                                 f"{row['id']} | {row['original_weight_share']:.4f} | "
                                 f"{row['equal_weight_share']:.4f} | {batch['displacement_cosine']:.5f} | "
                                 f"{row['near_mean_log_density_gain']:+.6f} |")
    lines.extend(("", "原只读复核的文字漏列 T2 普通重置臂两个南内带训练到达。"
                  "全量原件为六次训练到达，其中两次来自八持有前缀。"
                  "本表对数密度依据固定历史中的潜变量和距目标 0.65 米内的自主持有。",
                  "", "双实例晋级门通过，可按另外登记的配对协议进入普通 PPO。" if passed else
                  "双实例晋级门未通过，本夜结束于离线归因，原生 PPO 批次为零。"))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    mode, = sys.argv[1:]
    with patch.object(cycle, "READBACK", prior.pair.volume.ENTRY):
        if mode == "register":
            register()
        elif mode == "close":
            cycle.close(DOC, RUN, ENTRY, findings)
        elif mode == "recover_backup":
            cycle.archive(DOC, RUN, ENTRY, recovery=True)
        else:
            cycle.run_worker(DOC, RUN, ENTRY, mode, solve)
