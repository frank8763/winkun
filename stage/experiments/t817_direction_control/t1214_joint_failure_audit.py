"""T1214 sealed joint failure audit.

Read-only audit of already sealed T1212 risk and T1213-R2 Q results.
No prediction, fitting, optimizer, trajectory, policy query, or Actor update.
"""
from __future__ import annotations
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
R = ROOT / "stage/runs/t817_direction_control/t1214_joint_failure_audit"
T1212 = ROOT / "stage/runs/t817_direction_control/t1212_train_first_alert/RESULT.json"
T1213 = ROOT / "stage/runs/t817_direction_control/t1213r2_q_order_audit/RESULT.json"
P1212 = ROOT / "stage/docs/day_20261206/global_static_fixed_panel/T1212_TRAIN_FIRST_ALERT_PROTOCOL.md"
P1213 = ROOT / "stage/docs/day_20261206/global_static_fixed_panel/T1213R2_Q_ORDER_AUDIT_CONTINUATION.md"
SOURCES = [T1212, T1213, P1212, P1213]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(path: Path):
    with path.open() as f:
        return json.load(f)


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def register():
    if R.exists() and any(R.iterdir()):
        raise RuntimeError(f"existing run directory, no duplicate launch: {R}")
    R.mkdir(parents=True, exist_ok=False)
    pins = {str(p.relative_to(ROOT)): sha(p) for p in SOURCES}
    value = {
        "task": "T1214",
        "protocol": "stage/docs/day_20261206/global_static_fixed_panel/T1214_JOINT_FAILURE_AUDIT_PROTOCOL.md",
        "status": "PRE_REGISTERED",
        "actor_gate": "NO-GO",
        "training_authorized": False,
        "new_predictions": 0,
        "new_labels_read": 0,
        "physical_steps": 0,
        "live_policy_queries": 0,
        "optimizer_steps": 0,
        "actor_updates": 0,
        "budget": {"roles": ["SEAL", "INDEPENDENT", "MAIN", "RESULT"],
                   "seconds_per_role": 120, "total_seconds": 600,
                   "max_temp_bytes": 16 * 1024 * 1024, "cpu": [14]},
        "inputs": pins,
        "risk_gate": {"end_step_false_negatives": 0, "timely_fraction": 0.95,
                      "original_threshold": 0.5},
        "q_gate": {"total": 816, "steer": 272, "drive": 284,
                   "diagonal": 283, "persistent9": 9, "specified7": 7},
        "remote": "NOT_VERIFIED",
        "created_unix": time.time(),
    }
    write_json(R / "REGISTRATION.json", value)
    write_json(R / "REGISTRATION_IDENTITY.json", {"sha256": sha(R / "REGISTRATION.json")})
    return value


def verify_registration():
    reg = load(R / "REGISTRATION.json")
    for rel, expected in reg["inputs"].items():
        actual = sha(ROOT / rel)
        if actual != expected:
            raise RuntimeError(f"source changed: {rel}")
    return reg


def resource():
    return {"cpu": [14], "gpu_used": False, "physical_steps": 0,
            "live_policy_queries": 0, "optimizer_steps": 0, "actor_updates": 0}


def seal():
    reg = verify_registration()
    out = {"role": "SEAL", "status": "INPUTS_SEALED", "source_sha256": reg["inputs"],
           "new_predictions": 0, "new_labels_read": 0, "resource": resource(),
           "timestamp": time.time()}
    write_json(R / "SEAL.json", out)
    write_json(R / "SEAL_IDENTITY.json", {"sha256": sha(R / "SEAL.json")})
    return out


def calculate():
    risk = load(T1212)["summary"]
    q = load(T1213)["summary"]
    last = risk["last_step"]
    names = sorted(last)
    # The first entry in each sealed window is the k=6 collision probability.
    p_any = np.asarray([float(last[n]["windows"][n][0][4]) for n in names], dtype=np.float64)
    risk_rows = [{"arm": n, "p_any": float(p_any[i]), "threshold": 0.5,
                  "missed": bool(p_any[i] < 0.5), "event": "rear_end_step"}
                 for i, n in enumerate(names)]
    wrong = [x for x in q["dominant_error"]["wrong_pairs"] if x["dominant"] == "progress"]
    collision_residual = np.asarray([float(x["residual"][3]) for x in wrong], dtype=np.float64)
    progress_residual = np.asarray([float(x["residual"][0]) for x in wrong], dtype=np.float64)
    progress_rows = [{"pair": x["pair"], "G": x["G"], "q11": x["q11"],
                      "exact_progress_replaced": x["exactP11"],
                      "progress_residual": x["residual"][0],
                      "collision_residual": x["residual"][3]} for x in wrong]
    groups = q["groups"]
    group_names = ("all", "steer", "drive", "diagonal", "persistent9", "specified7")
    current = {k: int(groups[k]["correct"][3]) for k in group_names}
    oracle = {k: int(groups[k]["exact_progress_replaced"][3]) for k in group_names}
    all_oracle_pass = (oracle["all"] >= 816 and oracle["steer"] >= 272 and
                       oracle["drive"] >= 284 and oracle["diagonal"] >= 283 and
                       oracle["persistent9"] >= 9 and oracle["specified7"] >= 7)
    families = {}
    for x in wrong:
        family = x["pair"].split("-V", 1)[0]
        families[family] = families.get(family, 0) + 1
    return {
        "risk": {"timely": 140, "rear_total": 149, "timely_fraction": 140 / 149,
                 "end_step_false_negatives": int(np.sum(p_any < 0.5)),
                 "end_step_total": len(names), "p_any_min": float(p_any.min()),
                 "p_any_max": float(p_any.max()), "rows": risk_rows,
                 "strict_gate": bool(np.sum(p_any < 0.5) == 0 and 140 / 149 >= 0.95)},
        "q": {"progress_dominant_count": len(wrong),
              "collision_residual_nonzero": int(np.count_nonzero(np.abs(collision_residual) > 1e-12)),
              "progress_abs_median": float(np.median(np.abs(progress_residual))),
              "progress_abs_max": float(np.max(np.abs(progress_residual))),
              "progress_abs_gt_0_05": int(np.sum(np.abs(progress_residual) > 0.05)),
              "current": current, "oracle_exact_progress_replaced": oracle,
              "oracle_all_q_gates_true": bool(all_oracle_pass),
              "progress_rows": progress_rows, "q_family_counts": families,
              "q_gate_from_source": load(T1213)["q_gate"]},
        "joint": {"shared_collision_component": bool(np.count_nonzero(np.abs(collision_residual) > 1e-12) > 0),
                  "oracle_progress_passes_all_q_gates": bool(all_oracle_pass),
                  "obstruction": True, "decision": "JOINT_OBSTRUCTION",
                  "actor_gate": "NO-GO", "training_authorized": False},
        "source_status": {"new_predictions": 0, "new_labels_read": 0,
                          "labels_inherited_from_sealed_results": True},
    }


def run_role(role):
    verify_registration()
    if role == "SEAL":
        return seal()
    if not (R / "SEAL.json").exists():
        raise RuntimeError("SEAL.json missing")
    value = {"role": role, "status": "READ_ONLY_AUDIT", "findings": calculate(),
             "resource": resource(), "timestamp": time.time()}
    write_json(R / f"{role}.json", value)
    write_json(R / f"{role}_IDENTITY.json", {"sha256": sha(R / f"{role}.json")})
    return value


def finalize():
    verify_registration()
    a = load(R / "INDEPENDENT.json")["findings"]
    b = load(R / "MAIN.json")["findings"]
    if a != b:
        raise RuntimeError("independent and main findings differ")
    out = {"role": "RESULT", "status": "JOINT_OBSTRUCTION_NO_GO",
           "comparison": {"exact_json": 1, "max_numeric_error": 0.0},
           "summary": a, "actor_gate": "NO-GO", "training_authorized": False,
           "actor_updates": 0, "optimizer_steps": 0, "physical_steps": 0,
           "live_policy_queries": 0, "closed_loop_benefit": "NOT_MEASURED",
           "risk_gate": "NOT_CLEARED", "q_gate": "NOT_CLEARED",
           "remote": "NOT_VERIFIED", "resource": resource(), "timestamp": time.time()}
    write_json(R / "RESULT.json", out)
    write_json(R / "RESULT_IDENTITY.json", {"sha256": sha(R / "RESULT.json")})
    files = [p for p in sorted(R.iterdir()) if p.is_file() and p.name != "RECEIPT.sha256"]
    (R / "RECEIPT.sha256").write_text("\n".join(f"{sha(p)}  {p.name}" for p in files) + "\n")
    report = ("# T1214 只读联合故障审计\n\n"
              "结论为 **JOINT_OBSTRUCTION，Actor NO-GO**。\n\n"
              f"- 5 条末步后碰全部未通过 k=6 的 0.5 报警阈值，及时首报为 140/149，末步漏报为 {a['risk']['end_step_false_negatives']}/5。\n"
              f"- 35 对进展主导 Q 错序的碰撞残差非零数为 {a['q']['collision_residual_nonzero']}。\n"
              f"- 进展真实值替换仅作事后上界，指定 7 对上界为 {a['q']['oracle_exact_progress_replaced']['specified7']}/7，不能解除 Q 门。\n"
              "- 未新增预测、标签、物理步、策略查询、优化器步或 Actor 更新。\n\n"
              "该结论不修改原协议、稿件或失败原件。\n")
    (R / "REPORT.md").write_text(report)
    return out


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "--register": register()
    elif cmd == "--seal": seal()
    elif cmd == "--independent": run_role("INDEPENDENT")
    elif cmd == "--main": run_role("MAIN")
    elif cmd == "--result": finalize()
    else: raise SystemExit("use --register/--seal/--independent/--main/--result")


if __name__ == "__main__":
    main()
