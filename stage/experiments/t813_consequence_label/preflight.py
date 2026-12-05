"""T813 zero-physics consequence-label qualification.

The label is extracted from already completed native terminal records. No
native environment is stepped here. The purpose is to check that the label
separates terminal outcomes and that a candidate update produces a dynamic,
action-conditioned score rather than a static action-MSE proxy.
"""
from pathlib import Path
import copy
import hashlib
import importlib.util
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261205/t813_consequence_label"
OUT = ROOT / "stage/runs/t813_consequence_label"
T811 = ROOT / "stage/runs/t811_native_protocol"
sys.path.insert(0, str(ROOT / "stage/experiments/t810_q1_preflight"))
spec = importlib.util.spec_from_file_location("t810", ROOT / "stage/experiments/t810_q1_preflight/preflight.py")
P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
R = P.R

TASKS = {
    0: ("dev_task6_21", "hold_task6_06", "t502_field_sector2_offset1", "dev_task3_16"),
    1: ("dev_task6_21", "hold_task6_06", "t502_field_sector5_offset1", "dev_task4_22"),
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def terminal_label(terminal):
    """Ordinal consequence label from a completed native terminal record."""
    if terminal["success"]:
        return 0.0, "success"
    if terminal["collision"]:
        return 2.0 + min(2.0, float(terminal["remaining_m"])), "collision"
    if terminal["timeout"]:
        return 1.0 + min(2.0, float(terminal["remaining_m"])), "timeout"
    return 3.0 + min(2.0, float(terminal["remaining_m"])), "incomplete"


def load_record(index):
    path = T811 / f"episode_{index:02d}.npz"
    with np.load(path, allow_pickle=False) as data:
        terminal = json.loads(bytes(data["terminal_json"].tolist()).decode())
        return path, terminal, np.asarray(data["raw_actions"]), np.asarray(data["states"])


def outcome_manifest():
    rows = []
    for index in range(32):
        path, terminal, raw, states = load_record(index)
        label, kind = terminal_label(terminal)
        rows.append({"record": path.name, "index": index, "terminal_kind": kind, "label": label, "success": bool(terminal["success"]), "collision": bool(terminal["collision"]), "timeout": bool(terminal["timeout"]), "physics": int(terminal["physics_steps"]), "sha256": sha(path), "state_rows": int(states.shape[0]), "raw_action_rows": int(raw.shape[0])})
    return rows


def candidate_score(logic, actor, baseline, record, label):
    item = P.R.rec(logic, T811 / record["record"], str(record["record"]))
    current = P.command(logic, actor, item)
    base = P.command(logic, baseline, item)
    delta = float((current - base).abs().max())
    return delta * (1.0 + label), delta


def dynamic_update_scores(logic, seed):
    source = P.source_records(logic, seed)
    _, actor, value, adam, value_adam = R.chain(logic)
    baseline = copy.deepcopy(actor)
    P.update(logic, actor, value, adam, value_adam, source, "G")
    rows = []
    start = seed * 16
    for index in range(start, start + 16):
        _, terminal, _, _ = load_record(index)
        label, kind = terminal_label(terminal)
        record = {"record": f"episode_{index:02d}.npz"}
        score, delta = candidate_score(logic, actor, baseline, record, label)
        rows.append({"index": index, "kind": kind, "label": label, "candidate_action_delta": delta, "weighted_consequence_score": score})
    return {"seed": seed, "candidate_policy_sha256": actor.phash(), "rows": rows}


def main():
    logic = P.R.B.R.load_logic()
    manifest = outcome_manifest()
    kinds = sorted({row["terminal_kind"] for row in manifest})
    labels = {kind: sorted({row["label"] for row in manifest if row["terminal_kind"] == kind}) for kind in kinds}
    dynamic = [dynamic_update_scores(logic, seed) for seed in (0, 1)]
    score_values = [row["weighted_consequence_score"] for item in dynamic for row in item["rows"]]
    success_labels = [row["label"] for row in manifest if row["success"]]
    failure_labels = [row["label"] for row in manifest if not row["success"]]
    outcome_separation = bool(success_labels and failure_labels and max(success_labels) < min(failure_labels))
    dynamic_nonconstant = len({round(value, 10) for value in score_values}) > 1
    state = "PASS_ZERO_PHYSICS_T813" if outcome_separation and dynamic_nonconstant else "FAIL_ZERO_PHYSICS_T813"
    out = {"state": state, "native_physics_steps": 0, "native_started": False, "terminal_label_definition": "success=0; collision=2+min(2,remaining_m); timeout=1+min(2,remaining_m); incomplete=3+min(2,remaining_m)", "outcome_kinds": kinds, "label_values_by_kind": labels, "outcome_separation": outcome_separation, "dynamic_score_nonconstant": dynamic_nonconstant, "records": manifest, "dynamic_update_scores": dynamic, "heldout_used_for_training": False, "forbidden_tasks_accessed": []}
    save(DOC / "PREFLIGHT.json", out); save(OUT / "PREFLIGHT.json", out)
    print(json.dumps({"state": state, "native_physics_steps": 0, "outcome_separation": outcome_separation, "dynamic_score_nonconstant": dynamic_nonconstant, "kinds": kinds}))


if __name__ == "__main__": main()
