"""Bounded T811 native mechanism pilot after the T810 zero-physics gate."""
from pathlib import Path
import copy
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261205/t811_native_protocol"
OUT = ROOT / "stage/runs/t811_native_protocol"
DERIVED = ROOT / "stage/experiments/overnight_retention_pilot_20261202/derived_protocol/t665_dependency_repaired.json"
T786_DOC = ROOT / "stage/docs/day_20261130/t786"
sys.path.insert(0, str(ROOT / "stage/experiments/retention_memory"))
sys.path.insert(0, str(ROOT / "stage/experiments/t792_paired_noise"))
sys.path.insert(0, str(ROOT / "stage/experiments/t786_ppo_retention_baseline"))

spec = importlib.util.spec_from_file_location("t804_margin", ROOT / "stage/experiments/t804_margin_projection/run.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
R = M.R
Native = M.Native
B = M.B
preflight_spec = importlib.util.spec_from_file_location("t810_preflight", ROOT / "stage/experiments/t810_q1_preflight/preflight.py")
P = importlib.util.module_from_spec(preflight_spec)
preflight_spec.loader.exec_module(P)

ARMS = ("G", "M_cmd", "M_state", "C_state")
SEEDS = (0, 1)
TASKS = {
    0: ("dev_task6_21", "hold_task6_06", "t502_field_sector2_offset1", "dev_task3_16"),
    1: ("dev_task6_21", "hold_task6_06", "t502_field_sector5_offset1", "dev_task4_22"),
}
PHYSICS_CAP = 560000


def read(path):
    return json.loads(Path(path).read_text())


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
    assert "dev_task6_00" not in contract and "dev_task6_23" not in contract
    return contract


def record(logic, path, task):
    item = R.rec(logic, path, task)
    item["source_sha256"] = sha(path)
    return item


def source_records(logic, seed):
    return P.source_records(logic, seed)


def build_actor(logic, seed, arm):
    _, actor, value, adam, value_adam = R.chain(logic)
    baseline = copy.deepcopy(actor)
    source = source_records(logic, seed)
    protected = P.retained_records(logic, seed)
    rows = []
    for batch in range(6):
        before = copy.deepcopy(actor)
        conflicts, dynamic, interaction, weights = P.update(logic, actor, value, adam, value_adam, source, arm)
        if arm == "G":
            alpha, local, hidden, closed = 1.0, *P.measure(logic, actor, before, protected)
        else:
            alpha, local, hidden, closed = P.project(logic, actor, before, protected, arm in ("M_state", "C_state"))
        rows.append({
            "batch": batch,
            "projection_alpha": alpha,
            "local_command_delta": local,
            "hidden_delta": hidden,
            "closed_loop_command_delta": closed,
            "source_command_delta": max(float((P.command(logic, actor, item) - P.command(logic, baseline, item)).abs().max()) for item in source),
            "parameter_delta_l2": float((P.vector(actor) - P.vector(baseline)).norm()),
            "conflicts": conflicts,
            "dynamic_consequence": dynamic,
            "interaction": interaction,
            "weights": weights,
        })
    return actor, rows


def run_episode(logic, jobs, actor, task, index, end, stage, rows):
    def check_resources(*args, **kwargs):
        deadline = min(end, time.time() + 180.0)
        while True:
            try:
                snapshot = B.Parent.Resources.require_available()
                assert not snapshot.get("overlap"), snapshot
                return snapshot
            except (RuntimeError, AssertionError):
                if time.time() >= deadline:
                    raise
                time.sleep(1.0)

    job = jobs[task]["job"]
    B.panel.collect(logic, actor, task, job, index, end, cancel=False, check_resources=check_resources, record_slot=2 ** 20)
    path = OUT / f"episode_{index:02d}.npz"
    item = B.panel.read_episode(logic, actor, path, task, job, record_slot=2 ** 20)
    rows.append(dict(item, task=task, stage=stage, record=path.name, policy_sha256=actor.phash(), source_sha256=sha(path)))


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
    rows, traces = [], {}
    started = False
    try:
        original_backward = logic.L.torch.Tensor.backward
        original_adam_step = logic.L.torch.optim.Adam.step
        Native.start(0, end)
        started = True
        logic.L.torch.Tensor.backward = original_backward
        logic.L.torch.optim.Adam.step = original_adam_step
        for seed in SEEDS:
            for arm in ARMS:
                actor, trace = build_actor(logic, seed, arm)
                traces[f"seed{seed}_{arm}"] = {"policy_sha256": actor.phash(), "updates": trace}
                for role, task in zip(("old_a", "old_b", "recent", "heldout"), TASKS[seed], strict=True):
                    run_episode(logic, jobs, actor, task, len(rows), end, f"seed{seed}_{arm}_{role}", rows)
        physics = sum(int(item["physics"]) for item in rows)
        assert len(rows) == 32 and physics <= PHYSICS_CAP
        (OUT / "main.json").write_text(json.dumps({
            "state": "COMPLETE",
            "rows": rows,
            "native": len(rows),
            "physics": physics,
            "commands": len(rows) + 8,
            "arms": list(ARMS),
            "seeds": list(SEEDS),
            "update_traces": traces,
            "heldout_used_for_training": False,
            "forbidden_tasks_accessed": [],
            "result_rule": "old collision or timeout is loss",
        }, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    except BaseException:
        (OUT / "main_failure.txt").write_text(traceback.format_exc())
        raise
    finally:
        if started:
            Native.close()
        Native.C.BASE, Native.C.OUT, Native.C.DOC = old_base, old_out, old_doc


if __name__ == "__main__":
    main()
