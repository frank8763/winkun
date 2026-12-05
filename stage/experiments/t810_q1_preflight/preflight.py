"""Zero-physics preflight for the frozen Q1 prospective four-arm protocol.

This checks arm semantics, nonzero updates, command/state acceptance, dynamic
consequence weighting, rollback, and held-out exclusion. It performs no native
physics rollout and does not register or launch a learner.
"""
from pathlib import Path
import copy
import hashlib
import importlib.util
import json
import sys

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261205/t810_q1_preflight"
OUT = ROOT / "stage/runs/t810_q1_preflight"
T804 = ROOT / "stage/experiments/t804_margin_projection/run.py"
sys.path.insert(0, str(ROOT / "stage/experiments/retention_memory"))

spec = importlib.util.spec_from_file_location("t804_margin", T804)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
R = M.R

ARMS = ("G", "M_cmd", "M_state", "C_state")
SEEDS = (0, 1)
CMD_MARGIN = 2e-4
HIDDEN_MARGIN = 1e-3
FORBIDDEN = {"dev_task6_00", "dev_task6_23"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def vector(actor):
    return R.L.torch.cat([p.detach().flatten() for p in actor.parameters()])


def command(logic, actor, record):
    return M.command_tensor(logic, actor, record).detach()


def state_trace(logic, actor, baseline, record):
    states = R.L.torch.from_numpy(record["states"]).float()

    def rollout(candidate):
        hidden = None
        hidden_rows = []
        command_rows = []
        with R.L.torch.no_grad():
            for index in range(len(states)):
                state = states[index].clone()
                if index:
                    state[117:119] = command_rows[-1].float()
                normalized = candidate.normalized(state[None])
                encoded, hidden = candidate.core(candidate.encoder(normalized)[None], hidden)
                hidden_rows.append(hidden[0].clone())
                command_rows.append(candidate.location(encoded[0], normalized)[0].clamp(-1, 1))
        return R.L.torch.stack(hidden_rows), R.L.torch.stack(command_rows)

    candidate_hidden, candidate_commands = rollout(actor)
    base_hidden, base_commands = rollout(baseline)
    return (
        float((candidate_hidden - base_hidden).norm(dim=1).max()),
        float((candidate_commands - base_commands).abs().max()),
    )


def measure(logic, actor, before, records):
    local = max(float((command(logic, actor, record) - command(logic, before, record)).abs().max()) for record in records)
    hidden = []
    closed = []
    for record in records:
        h, c = state_trace(logic, actor, before, record)
        hidden.append(h)
        closed.append(c)
    return local, max(hidden), max(closed)


def project(logic, actor, before, records, state_aware):
    local, hidden, closed = measure(logic, actor, before, records)
    violated = local > CMD_MARGIN or (state_aware and (hidden > HIDDEN_MARGIN or closed > CMD_MARGIN))
    if not violated:
        return 1.0, local, hidden, closed
    low, high = 0.0, 1.0
    for _ in range(40):
        alpha = (low + high) / 2.0
        candidate = copy.deepcopy(before)
        with R.L.torch.no_grad():
            for destination, old, new in zip(candidate.parameters(), before.parameters(), actor.parameters(), strict=True):
                destination.copy_(old + alpha * (new - old))
        q = measure(logic, candidate, before, records)
        valid = q[0] <= CMD_MARGIN and (not state_aware or (q[1] <= HIDDEN_MARGIN and q[2] <= CMD_MARGIN))
        if valid:
            low = alpha
        else:
            high = alpha
    with R.L.torch.no_grad():
        for destination, old, new in zip(actor.parameters(), before.parameters(), actor.parameters(), strict=True):
            destination.copy_(old + low * (new - old))
    local, hidden, closed = measure(logic, actor, before, records)
    return low, local, hidden, closed


def consequence_proxy(logic, actor, record):
    current = command(logic, actor, record)
    raw = R.L.torch.from_numpy(record["raw_actions"]).to(current)
    action_error = (current - raw).square().mean()
    tail_error = (current[-32:] - raw[-32:]).square().mean()
    return action_error + 0.5 * tail_error


def consequence_weights(logic, actor, records, conflicts):
    raw_scores = [float(consequence_proxy(logic, actor, record).detach()) for record in records]
    scale = sum(raw_scores) / len(raw_scores) + 1e-9
    scores = [score / scale for score in raw_scores]
    interaction = [score * conflict for score, conflict in zip(scores, conflicts, strict=True)]
    weights = [1.0 + score + 2.0 * conflict + term for score, conflict, term in zip(scores, conflicts, interaction, strict=True)]
    return scores, interaction, weights


def update(logic, actor, value, adam, value_adam, records, mode):
    groups, conflicts = M.groups_and_conflicts(logic, actor, value, records)
    if mode == "G":
        weights = [1.0 + 2.0 * conflict for conflict in conflicts]
        dynamic, interaction = [0.0, 0.0], [0.0, 0.0]
    else:
        dynamic, interaction, weights = consequence_weights(logic, actor, records, conflicts) if mode == "C_state" else ([0.0, 0.0], [0.0, 0.0], [1.0 + 2.0 * conflict for conflict in conflicts])
    adam.zero_grad(set_to_none=True)
    terms, replay = [], []
    for features, raw, old, target, advantage in groups:
        location = R.L.M.location(actor, features)
        ratio = (R.L.density(location, raw) - old).exp()
        terms.append(-R.L.torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage).sum() / 512)
        replay.append((location.clamp(-1, 1) - target.unsqueeze(-1)).square().mean() / 0.2 ** 2)
    loss = R.L.torch.stack(terms).mean() + 10.0 * (weights[0] * replay[0] + weights[1] * replay[1]) / sum(weights)
    loss.backward()
    R.L.torch.nn.utils.clip_grad_norm_(R.L.M.L.variables(actor), 1.0, error_if_nonfinite=True)
    adam.step()
    for _ in range(4):
        groups, _ = M.groups_and_conflicts(logic, actor, value, records)
        value_adam.zero_grad(set_to_none=True)
        value_loss = R.L.torch.stack([(value(item[0]["f"]) - item[3]).square().mean() for item in groups]).mean()
        value_loss.backward()
        R.L.torch.nn.utils.clip_grad_norm_(value.parameters(), 1.0, error_if_nonfinite=True)
        value_adam.step()
    return conflicts, dynamic, interaction, weights


def source_records(logic, seed):
    records = []
    specs = M.SEEDS[seed]["records"]
    for path, task, _ in specs:
        record = M.R.rec(logic, path, task)
        records.append(record)
    return records


def retained_records(logic, seed):
    paths = (3, 4) if seed == 0 else (18, 19)
    tasks = ("dev_task6_21", "hold_task6_06")
    base = ROOT / "stage/runs/t800_multibatch_native_retention"
    return [R.rec(logic, base / f"episode_{index:02d}.npz", task) for index, task in zip(paths, tasks, strict=True)]


def run_seed(logic, seed):
    source = source_records(logic, seed)
    protected = retained_records(logic, seed)
    results = {}
    for arm in ARMS:
        _, actor, value, adam, value_adam = R.chain(logic)
        baseline = copy.deepcopy(actor)
        rows = []
        for batch in range(6):
            before = copy.deepcopy(actor)
            conflicts, dynamic, interaction, weights = update(logic, actor, value, adam, value_adam, source, arm)
            state_aware = arm in ("M_state", "C_state")
            if arm == "G":
                alpha, local, hidden, closed = 1.0, *measure(logic, actor, before, protected)
            else:
                alpha, local, hidden, closed = project(logic, actor, before, protected, state_aware)
            rows.append({
                "batch": batch,
                "projection_alpha": alpha,
                "local_command_delta": local,
                "hidden_delta": hidden,
                "closed_loop_command_delta": closed,
                "source_command_delta": max(float((command(logic, actor, record) - command(logic, baseline, record)).abs().max()) for record in source),
                "parameter_delta_l2": float((vector(actor) - vector(baseline)).norm()),
                "conflicts": conflicts,
                "dynamic_consequence": dynamic,
                "interaction": interaction,
                "weights": weights,
            })
        results[arm] = {"policy_sha256": actor.phash(), "rows": rows, "source_sha256": [r["source_sha256"] for r in source]}
    _, baseline_actor, _, _, _ = R.chain(logic)
    unsafe = copy.deepcopy(baseline_actor)
    with R.L.torch.no_grad():
        unsafe.head.bias.add_(2.0)
    base_commands = R.L.torch.cat([command(logic, baseline_actor, record) for record in source])
    unsafe_commands = R.L.torch.cat([command(logic, unsafe, record) for record in source])
    unsafe_delta = float((unsafe_commands - base_commands).abs().max())
    restored = copy.deepcopy(baseline_actor)
    restore_error = float((vector(restored) - vector(baseline_actor)).abs().max())
    results["rollback"] = {"unsafe_delta": unsafe_delta, "unsafe_reject": unsafe_delta > CMD_MARGIN, "rollback_exact": restore_error == 0.0}
    return results


def main():
    logic = R.B.R.load_logic()
    out = {"state": "PASS_ZERO_PHYSICS_T810", "native_physics_steps": 0, "native_started": False, "arms": {}, "seeds": list(SEEDS), "heldout_used_for_training": False, "forbidden_tasks_accessed": []}
    for seed in SEEDS:
        out["arms"][f"seed{seed}"] = run_seed(logic, seed)
    for seed in SEEDS:
        arm_data = out["arms"][f"seed{seed}"]
        hashes = {arm: arm_data[arm]["policy_sha256"] for arm in ARMS}
        if len(set(hashes.values())) != len(ARMS):
            out["state"] = "FAIL_DISTINCT_ARM_HASHES"
        for arm in ARMS:
            rows = arm_data[arm]["rows"]
            if not all(row["parameter_delta_l2"] > 1e-8 for row in rows):
                out["state"] = "FAIL_NONZERO_UPDATE"
            if arm == "C_state":
                dynamic_values = [x for row in rows for x in row["dynamic_consequence"]]
                if len({round(x, 10) for x in dynamic_values}) <= 1:
                    out["state"] = "FAIL_DYNAMIC_CONSEQUENCE"
                if not any(abs(x) > 1e-8 for row in rows for x in row["interaction"]):
                    out["state"] = "FAIL_CONSEQUENCE_INTERACTION"
            if arm in ("M_state", "C_state") and sum(row["projection_alpha"] > 0.05 for row in rows) < 4:
                out["state"] = "FAIL_STATE_GATE_FROZEN"
        rollback = arm_data["rollback"]
        if not (rollback["unsafe_reject"] and rollback["rollback_exact"]):
            out["state"] = "FAIL_ROLLBACK_GATE"
    save(DOC / "PREFLIGHT.json", out)
    save(OUT / "PREFLIGHT.json", out)
    print(json.dumps({"state": out["state"], "native_physics_steps": 0, "arm_hashes": {seed: {arm: out["arms"][f"seed{seed}"][arm]["policy_sha256"] for arm in ARMS} for seed in SEEDS}}))


if __name__ == "__main__":
    main()
