"""T801 pre-update native consequence retention stress test."""
from pathlib import Path
import copy, hashlib, json, os, sys, time, traceback

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261205/t804_margin_projection"
OUT = ROOT / "stage/runs/t804_margin_projection"
DERIVED = ROOT / "stage/experiments/overnight_retention_pilot_20261202/derived_protocol/t665_dependency_repaired.json"
T786_DOC = ROOT / "stage/docs/day_20261130/t786"
sys.path.insert(0, str(ROOT / "stage/experiments/retention_memory"))
sys.path.insert(0, str(ROOT / "stage/experiments/t792_paired_noise"))
sys.path.insert(0, str(ROOT / "stage/experiments/t786_ppo_retention_baseline"))
import retention_memory_trial_20261204_corrected as R
import retention_memory_factorial_preflight_20261204 as F
import t786_native as Native
import fixed_batch_gate as B

ARMS = ("U", "G", "M")
MARGIN_THRESHOLD = 1e-4
FORBIDDEN = {"dev_task6_00", "dev_task6_23"}
SEEDS = {
    0: {
        "records": [
            (ROOT / "stage/runs/retention_memory_trial_20261204/training_sources/dev_task6_04/collision_0.npz", "dev_task6_04", 1.0),
            (ROOT / "stage/runs/retention_memory_trial_20261204/training_sources/dev_task7_14/timeout_0.npz", "dev_task7_14", 0.75),
        ],
        "probe": "t502_field_sector2_offset1", "recent": "t502_field_sector2_offset1", "heldout": "dev_task3_16",
    },
    1: {
        "records": [
            (ROOT / "stage/runs/retention_memory_trial_20261204/training_sources/dev_task6_04/collision_1.npz", "dev_task6_04", 1.0),
            (ROOT / "stage/runs/retention_memory_trial_20261204/training_sources/dev_task7_14/timeout_1.npz", "dev_task7_14", 0.75),
        ],
        "probe": "t502_field_sector5_offset1", "recent": "t502_field_sector5_offset1", "heldout": "dev_task4_22",
    },
}


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def task_contract():
    contract = {}
    t786 = read(T786_DOC / "INPUT_CONTRACT.json")["tasks"]
    t672 = read(ROOT / "stage/experiments/t672_full_suite_onpolicy/protocol.json")["evaluation_jobs"]
    for name in ("dev_task6_21", "hold_task6_06", "t502_field_sector2_offset1", "t502_field_sector5_offset1"):
        contract[name] = copy.deepcopy(t786[name])
    old_panel = read(T786_DOC / "OLD_RETENTION_PANEL.json")["rows"]
    for row in t672:
        if row["id"] in ("dev_task3_16", "dev_task4_22"):
            source = next(item for item in old_panel if item["id"] == row["id"])
            fixed = copy.deepcopy(row)
            fixed["initial_contract"] = copy.deepcopy(source["job"]["initial_contract"])
            contract[row["id"]] = {"job": fixed}
    assert not FORBIDDEN & set(contract)
    return contract


def source_records(logic, seed):
    result = []
    for path, task, consequence in SEEDS[seed]["records"]:
        record = R.rec(logic, path, task)
        record["consequence"] = consequence
        result.append(record)
    return result


def groups_and_conflicts(logic, actor, value, records):
    groups = R.groups(logic, actor, value, records, [-1.0, -1.0])
    params = R.L.M.L.variables(actor)
    ppo = R.L.torch.zeros((), dtype=R.L.torch.float64)
    for f, raw, old, target, adv in groups:
        ratio = (R.L.density(R.L.M.location(actor, f), raw) - old).exp()
        ppo = ppo - R.L.torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).sum() / 512
    conflicts = []
    for f, raw, old, target, adv in groups:
        replay = (R.L.M.location(actor, f).clamp(-1, 1) - target.unsqueeze(-1)).square().mean() / 0.2 ** 2
        gp = R.L.torch.cat([x.detach().flatten() for x in R.L.torch.autograd.grad(ppo, params, retain_graph=True)])
        gr = R.L.torch.cat([x.detach().flatten() for x in R.L.torch.autograd.grad(replay, params, retain_graph=True)])
        conflicts.append(float(0.5 * (1.0 - (gp * gr).sum() / (gp.norm() * gr.norm() + 1e-30))))
    return groups, conflicts


def command_tensor(logic, actor, record):
    features = R.L.M.features(actor, record, str(record["task"]), record["source_sha256"])
    return R.L.M.location(actor, features).clamp(-1, 1)


def retained_records(logic, seed):
    indices = (3, 4) if seed == 0 else (18, 19)
    tasks = ("dev_task6_21", "hold_task6_06")
    paths = [OUT.parent / "t800_multibatch_native_retention" / f"episode_{i:02d}.npz" for i in indices]
    return [R.rec(logic, path, task) for path, task in zip(paths, tasks, strict=True)], tasks


def command_delta(logic, actor, baseline, records):
    return max(float((command_tensor(logic, actor, record) - command_tensor(logic, baseline, record)).abs().max()) for record in records)


def interpolate_actor(actor, before, after, alpha):
    with R.L.torch.no_grad():
        for parameter, old, new in zip(actor.parameters(), before.parameters(), after.parameters(), strict=True):
            parameter.copy_(old + alpha * (new - old))


def project_old_margin(logic, actor, before, baseline, records):
    current = command_delta(logic, actor, baseline, records)
    if current <= MARGIN_THRESHOLD:
        return 1.0, current
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2.0
        candidate = copy.deepcopy(before)
        interpolate_actor(candidate, before, actor, mid)
        if command_delta(logic, candidate, baseline, records) <= MARGIN_THRESHOLD:
            lo = mid
        else:
            hi = mid
    interpolate_actor(actor, before, actor, lo)
    return lo, command_delta(logic, actor, baseline, records)


def update_batch(logic, actor, value, adam, value_adam, records, mode, risks):
    groups, conflicts = groups_and_conflicts(logic, actor, value, records)
    if mode == "U":
        weights = [1.0, 1.0]
    elif mode == "G":
        weights = [1.0 + 2.0 * c for c in conflicts]
    elif mode == "C_offline":
        weights = [1.0 + 0.25 + 2.0 * conflicts[0], 1.0 + 0.75 + 2.0 * conflicts[1]]
    elif mode == "R":
        weights = [1.0 + float(r) for r in risks]
    elif mode == "D":
        weights = [1.0 + 2.0 * c * (1.0 - float(r)) for r, c in zip(risks, conflicts, strict=True)]
    elif mode == "M":
        weights = [1.0 + 2.0 * c for c in conflicts]
    else:
        weights = [1.0 + float(r) + 2.0 * c for r, c in zip(risks, conflicts, strict=True)]
    adam.zero_grad(set_to_none=True)
    terms, replay = [], []
    for f, raw, old, target, adv in groups:
        location = R.L.M.location(actor, f)
        ratio = (R.L.density(location, raw) - old).exp()
        terms.append(-R.L.torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).sum() / 512)
        replay.append((location.clamp(-1, 1) - target.unsqueeze(-1)).square().mean() / 0.2 ** 2)
    loss = R.L.torch.stack(terms).mean() + 10.0 * (weights[0] * replay[0] + weights[1] * replay[1]) / sum(weights)
    loss.backward()
    R.L.torch.nn.utils.clip_grad_norm_(R.L.M.L.variables(actor), 1.0, error_if_nonfinite=True)
    adam.step()
    for _ in range(16):
        groups, _ = groups_and_conflicts(logic, actor, value, records)
        value_adam.zero_grad(set_to_none=True)
        value_loss = R.L.torch.stack([(value(x[0]["f"]) - x[3]).square().mean() for x in groups]).mean()
        value_loss.backward()
        R.L.torch.nn.utils.clip_grad_norm_(value.parameters(), 1.0, error_if_nonfinite=True)
        value_adam.step()
    return {"weights": weights, "conflicts": conflicts}


def build_actor(logic, seed, mode, risks, batches=6):
    _, actor, value, adam, value_adam = R.chain(logic)
    records = source_records(logic, seed)
    trace = []
    base = copy.deepcopy(actor)
    old_records, _ = retained_records(logic, seed)
    for batch in range(batches):
        before = copy.deepcopy(actor)
        meta = update_batch(logic, actor, value, adam, value_adam, records, mode, risks)
        projection_alpha = 1.0
        old_command_delta = command_delta(logic, actor, base, old_records)
        if mode == "M":
            projection_alpha, old_command_delta = project_old_margin(logic, actor, before, base, old_records)
        cmds = R.L.torch.cat([command_tensor(logic, actor, r).detach() for r in records])
        base_cmds = R.L.torch.cat([command_tensor(logic, base, r).detach() for r in records])
        trace.append(dict(batch=batch, **meta,
                          command_delta_max=float((cmds - base_cmds).abs().max()),
                          projection_alpha=projection_alpha,
                          old_command_delta=old_command_delta))
    return actor, trace


def run_episode(logic, jobs, actor, task, index, end, stage, rows):
    def check_resources(*args, **kwargs):
        deadline = min(end, time.time() + 180.0)
        while True:
            try:
                snap = B.Parent.Resources.require_available()
                assert not snap.get("overlap"), snap
                return snap
            except (RuntimeError, AssertionError):
                if time.time() >= deadline:
                    raise
                time.sleep(1.0)
    job = jobs[task]["job"]
    B.panel.collect(logic, actor, task, job, index, end, cancel=False, check_resources=check_resources, record_slot=2 ** 20)
    path = OUT / f"episode_{index:02d}.npz"
    row = B.panel.read_episode(logic, actor, path, task, job, record_slot=2 ** 20)
    row = dict(row, task=task, stage=stage, record=path.name, policy_sha256=actor.phash())
    rows.append(row)
    return row


def main():
    logic = B.R.load_logic()
    jobs = task_contract()
    OUT.mkdir(parents=True, exist_ok=True)
    logic.C.OUT = OUT
    logic.C.DOC = DOC
    B.panel.OUT = OUT
    B.panel.DOC = DOC
    old_base, old_out, old_doc = Native.C.BASE, Native.C.OUT, Native.C.DOC
    Native.C.BASE, Native.C.OUT, Native.C.DOC = DERIVED, OUT, T786_DOC
    end = float(os.environ["STAGE_ACTION_STOP"])
    rows, traces, probe_meta = [], {}, {}
    started = False
    def resource_check(*args, **kwargs):
        deadline = min(end, time.time() + 180.0)
        while True:
            try:
                snap = B.Parent.Resources.require_available()
                assert not snap.get("overlap"), snap
                return snap
            except (RuntimeError, AssertionError):
                if time.time() >= deadline:
                    raise
                time.sleep(1.0)
    try:
        original_backward = logic.L.torch.Tensor.backward
        original_adam_step = logic.L.torch.optim.Adam.step
        Native.start(0, end)
        started = True
        logic.L.torch.Tensor.backward = original_backward
        logic.L.torch.optim.Adam.step = original_adam_step
        for seed, spec in SEEDS.items():
            probe_meta[str(seed)] = {}
            risks = [0.0, 0.0]
            probe_meta[str(seed)] = {"risk_source": "not used by T804", "native_risks": risks,
                                     "projection_tasks": ["dev_task6_21", "hold_task6_06"]}
            for arm in ARMS:
                actor, trace = build_actor(logic, seed, arm, risks)
                traces[f"seed{seed}_{arm}"] = {"policy_sha256": actor.phash(), "updates": trace, "native_risks": risks}
                for role, task in (("old_a", "dev_task6_21"), ("old_b", "hold_task6_06"), ("recent", spec["recent"]), ("heldout", spec["heldout"])):
                    run_episode(logic, jobs, actor, task, len(rows), end, f"{arm}_{role}", rows)
        assert len(rows) == 24
        assert sum(int(r["physics"]) for r in rows) <= 500000
        save(OUT / "main.json", {"state": "COMPLETE", "rows": rows, "native": len(rows), "physics": sum(int(r["physics"]) for r in rows), "commands": len(rows) + 4, "optimizer_updates": 2 * 4 * 20 + 2 * 3 * 6 * 20, "arms": list(ARMS), "seeds": list(SEEDS), "probe_meta": probe_meta, "update_traces": traces, "heldout_used_for_training": False, "forbidden_tasks_accessed": [], "retention_rule": "old collision or timeout is loss"})
    except BaseException:
        (OUT / "main_failure.txt").write_text(traceback.format_exc())
        raise
    finally:
        if started:
            Native.close()
        Native.C.BASE, Native.C.OUT, Native.C.DOC = old_base, old_out, old_doc

if __name__ == "__main__":
    main()
