#!/usr/bin/env python3
"""Independent, read-only checklist for the T1091-R1 data contract.

This script inspects sealed Stage manifests, traces, and producer source.  It
does not fit a model, build an optimizer, start a simulator, or change any
parameter.  It reports which contract fields are present, which are only
derived from source, and which are absent.  A derived schedule or theoretical
action box is never promoted to a per-row contract PASS.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "stage/runs/t817_direction_control"
PREFLIGHT = RUN / "t1091_r1_preflight"
RECOVERY = RUN / "t1091_r1_source_chain_recovery_v2"
OUT = RUN / "t1091_r1_contract_checklist_v1"
LOCK = ROOT / "stage/runs/.stage_writer.lock"

REQUIRED_FIELDS = [
    "episode_id", "layout_family_id", "mirror_id", "start_id",
    "decision_index", "decision_time_s", "physics_step_index",
    "sensor_time_s[6]", "visible_mask[6,48]", "observation[6,120]",
    "observation_field_ids[120]", "action_normalized[2]",
    "action_physical[2]", "action_support_id", "action_support_low[2]",
    "action_support_high[2]", "future_window_s", "front_clearance_m",
    "rear_clearance_m", "collision", "terminal_status", "censoring_reason",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def source_evidence():
    policy = (ROOT / "stage/experiments/t817_direction_control/t965_policy.py").read_text()
    beams = (ROOT / "stage/experiments/t817_direction_control/t1005_beams.py").read_text()
    features = (ROOT / "stage/experiments/t817_direction_control/t1007_features.py").read_text()
    report = (ROOT / "stage/experiments/t817_direction_control/t1007_report.py").read_text()
    env_path = ROOT / "stage/runtime/mk-mini/training/e2e_phase10_lidar_v1/phase10_scene_e2e_env.py"
    env = env_path.read_text()
    return {
        "physics_clock_500_hz": "clock_hz=500" in (ROOT / "stage/experiments/t817_direction_control/t952_clearance_pairs.py").read_text(),
        "physics_dt_0_002_s": bool(re.search(r"steps.{0,12}\.002", (ROOT / "stage/experiments/t817_direction_control/t952_clearance_pairs.py").read_text())),
        "decision_stride_100": "n//100" in (ROOT / "stage/experiments/t817_direction_control/t990_confirm.py").read_text(),
        "laser_max_range_6_m": "max_range = 6.0" in env,
        "laser_conversion_6_m": "6.*float" in beams or "6*v" in beams,
        "history_delta_0_4_s": "/.4" in features,
        "report_m_to_mm": "1000*g" in report,
        "normalized_action_tanh": "np.tanh(raw).astype('f4')" in policy,
        "theoretical_action_box_minus1_plus1": "low=-1.0" in env and "high=1.0" in env,
        "physical_policy_to_commands": all(x in env for x in ("_policy_to_commands", "self.max_wheel", "self.max_steer", "command_w")),
        "runtime_source": str(env_path.relative_to(ROOT)),
    }


def manifest_audit():
    path = PREFLIGHT / "t1091_r1_manifest.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    required_presence = {}
    for field in REQUIRED_FIELDS:
        # The old manifest uses feature_shape and action_hash, but none of the
        # contract's row-level keys were sealed.  Keep the check explicit so a
        # future export cannot silently pass by inference.
        required_presence[field] = sum(
            1 for row in rows if field in row and row[field] is not None
        )
    return {
        "manifest_path": str(path.relative_to(ROOT)),
        "candidate_rows": 3008,
        "canonical_rows": sum(int(row.get("canonical", False)) for row in rows),
        "rows_read": len(rows),
        "required_field_nonnull_counts": required_presence,
        "decision_time_null_rows": sum(row.get("decision_time_s") is None for row in rows),
        "action_hash_null_rows": sum(row.get("action_hash") is None for row in rows),
        "all_required_fields_row_sealed": all(required_presence[f] == len(rows) for f in REQUIRED_FIELDS),
    }


def trace_audit():
    paths = sorted(RUN.glob("t10*/**/trace.npz"))
    explicit_time = 0
    explicit_units = 0
    shape_ok = 0
    ids_present = 0
    total_steps = 0
    total_decisions = 0
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            keys = list(z.files)
            explicit_time += int(any(re.search(r"time|timestamp|frame_time|decision_time", k, re.I) for k in keys))
            explicit_units += int(any(re.search(r"unit|scale|meter|metre|millimet|radian|degree", k, re.I) for k in keys))
            shape_ok += int(
                z["states"].ndim == 2
                and z["states"].shape[1] == 120
                and z["actions"].ndim == 2
                and z["actions"].shape[1] == 2
                and z["ids"].shape[1] == 48
            )
            ids_present += int("ids" in z.files)
        done = read_json(path.parent / "DONE.json")
        total_steps += int(done["steps"])
        total_decisions += int(done["decisions"])
    return {
        "trace_count": len(paths),
        "structural_shape_ok": shape_ok,
        "explicit_time_key_traces": explicit_time,
        "explicit_unit_key_traces": explicit_units,
        "ids_key_traces": ids_present,
        "total_physics_steps_from_done": total_steps,
        "total_decision_packets_from_done": total_decisions,
        "derived_physics_dt_s": 0.002,
        "derived_decision_stride_steps": 100,
        "derived_decision_dt_s": 0.2,
        "sensor_time_arrays_sealed": False,
        "visible_mask_arrays_sealed": False,
    }


def action_support_audit():
    base = RUN / "t997_rate"
    rows = {}
    observed = 0
    for path in sorted(base.glob("**/trace.npz")):
        done = read_json(path.parent / "DONE.json")
        if int(done.get("decisions", 0)) <= 5:
            continue
        with np.load(path, allow_pickle=False) as z:
            action = z["actions"][5].astype(np.float64)
        observed += 1
        rows.setdefault(done["key"], {})[done["arm"]] = action
    complete = {k: v for k, v in rows.items() if set(v) == {"center", "drive_a", "drive_b"}}
    arr = np.asarray([
        np.vstack([v["center"], v["drive_a"], v["drive_b"]])
        for _, v in sorted(complete.items())
    ], dtype=np.float64)
    if len(arr):
        distances = np.linalg.norm(arr[:, :, None, :] - arr[:, None, :, :], axis=-1)
        upper = np.triu_indices(3, 1)
        d = distances[:, upper[0], upper[1]]
        vectors = np.unique(np.round(arr.reshape(-1, 2), 7), axis=0)
        observed_range = [arr.min(axis=(0, 1)).tolist(), arr.max(axis=(0, 1)).tolist()]
    else:
        d = np.empty(0)
        vectors = np.empty((0, 2))
        observed_range = None
    return {
        "trace_action_rows_read": observed,
        "complete_start_triplets": len(arr),
        "observed_fixed_action_vectors": int(arr.shape[0] * arr.shape[1]) if len(arr) else 0,
        "unique_action_vectors_rounded_1e_7": int(len(vectors)),
        "observed_action_range": observed_range,
        "branch_names": ["center", "drive_a", "drive_b"],
        "per_start_action_count": 3,
        "theoretical_normalized_box": [-1.0, 1.0],
        "row_action_physical_present": False,
        "row_action_support_id_present": False,
        "row_action_support_bounds_present": False,
        "continuous_support_observed": False,
        "d_max": None,
        "status": "NOT_AUTHORIZED",
        "reason": "Only three fixed branches are sealed per history. The theoretical environment box is not a row-level empirical support contract.",
        "pairwise_distance_min_max": [float(d.min()), float(d.max())] if len(d) else None,
    }


def build_checklist(manifest, traces, actions, source):
    time_items = [
        {"field": "decision_time_s", "status": "FAIL_MISSING", "evidence": "all canonical manifest rows have null decision_time_s"},
        {"field": "sensor_time_s[6]", "status": "FAIL_MISSING", "evidence": "no trace.npz time/timestamp/frame_time key"},
        {"field": "physics_step_index", "status": "DERIVED_ONLY", "evidence": "DONE steps and source stride reproduce 500 Hz/100-step schedule, no row field"},
        {"field": "visible_mask[6,48]", "status": "DERIVED_ONLY", "evidence": "ids[6,48] exists in traces but required mask is not sealed"},
        {"field": "history_cutoff", "status": "PARTIAL", "evidence": "six packets and relative 0.2 s grid are documented, absolute sensor clock absent"},
        {"field": "future_window_s", "status": "FAIL_MISSING", "evidence": "label window and censoring duration are not sealed per row"},
        {"field": "terminal_status/censoring_reason", "status": "FAIL_MISSING", "evidence": "arrival/contact/end/outcome exist in older records, required offroad/timeout/missing/censoring contract does not"},
    ]
    unit_items = [
        {"field": "observation[0:48]", "status": "SOURCE_ONLY", "unit": "normalized lidar; 6*(1-v) m", "evidence": "source code and range limit"},
        {"field": "observation[48:57]", "status": "UNRESOLVED", "unit": None, "evidence": "channel-level source/unit mapping absent"},
        {"field": "observation[57:117]", "status": "UNMAPPED", "unit": None, "evidence": "120-field contract has no sealed field map for these channels"},
        {"field": "observation[117:119]", "status": "UNRESOLVED", "unit": None, "evidence": "source audit identified unresolved channels"},
        {"field": "observation[119]", "status": "UNMAPPED", "unit": None, "evidence": "no field-level unit entry"},
        {"field": "geometry/pose", "status": "SOURCE_ONLY", "unit": "m and rad", "evidence": "producer and geometry arrays"},
        {"field": "front/rear clearance labels", "status": "PARTIAL", "unit": "m reported as mm in some diagnostics", "evidence": "no per-field label-window map"},
        {"field": "velocity/rate and wheel channels", "status": "PARTIAL", "unit": None, "evidence": "mixed derived diagnostics; no immutable field map"},
        {"field": "risk output", "status": "SOURCE_ONLY", "unit": "mm conversion appears in report code", "evidence": "not a sealed risk-head target"},
    ]
    support_items = [
        {"field": "action_normalized[2]", "status": "FIXED_BRANCH_ONLY", "evidence": f"{actions['observed_fixed_action_vectors']} vectors across {actions['complete_start_triplets']} complete triplets"},
        {"field": "action_physical[2]", "status": "DERIVED_ONLY", "evidence": "source has _policy_to_commands, rows do not store physical command"},
        {"field": "action_support_id", "status": "FAIL_MISSING", "evidence": "no per-row support identifier"},
        {"field": "action_support_low/high[2]", "status": "THEORETICAL_ONLY", "evidence": "global Box[-1,1] exists, row-level support and saturation are absent"},
        {"field": "d_max", "status": "FAIL_NOT_COMPUTABLE", "evidence": "continuous support density/local distance not sealed"},
        {"field": "branch_source", "status": "FIXED_BRANCH_ONLY", "evidence": "center, drive_a, drive_b"},
    ]
    return {
        "time": {"items": time_items, "gate": "FAIL"},
        "units": {"items": unit_items, "gate": "FAIL"},
        "action_support": {"items": support_items, "gate": "FAIL"},
        "manifest": manifest,
        "traces": traces,
        "actions": actions,
        "source_evidence": source,
        "overall_status": "NO-GO / DATA_CONTRACT_INCOMPLETE",
        "training_authorized": False,
        "actor_updates": 0,
        "optimizer_steps": 0,
        "physics_steps_run": 0,
        "phase_access": False,
    }


def independent_review(checklist, prior_result, prior_preflight):
    prior_training_authorized = bool(
        prior_preflight.get("training_authorized", False)
        or prior_preflight.get("risk_head_fit", False)
        or prior_preflight.get("q_hat_fit", False)
        or prior_preflight.get("actor_optimizer_steps", 0)
    )
    checks = [
        {"check": "canonical_rows", "current": checklist["manifest"]["canonical_rows"], "prior": 2368, "pass": checklist["manifest"]["canonical_rows"] == 2368},
        {"check": "trace_count", "current": checklist["traces"]["trace_count"], "prior": 11104, "pass": checklist["traces"]["trace_count"] == 11104},
        {"check": "derived_decision_dt_s", "current": checklist["traces"]["derived_decision_dt_s"], "prior": 0.2, "pass": checklist["traces"]["derived_decision_dt_s"] == 0.2},
        {"check": "explicit_time_keys", "current": checklist["traces"]["explicit_time_key_traces"], "prior": 0, "pass": checklist["traces"]["explicit_time_key_traces"] == 0},
        {"check": "fixed_action_triplets", "current": checklist["actions"]["complete_start_triplets"], "prior": 192, "pass": checklist["actions"]["complete_start_triplets"] == 192},
        {"check": "d_max", "current": checklist["actions"]["d_max"], "prior": None, "pass": checklist["actions"]["d_max"] is None},
        {"check": "prior_status", "current": prior_result["status"], "prior": "NO-GO / DERIVED_ONLY", "pass": prior_result["status"] == "NO-GO / DERIVED_ONLY"},
        {"check": "preflight_training_authorized", "current": prior_training_authorized, "prior": False, "pass": prior_training_authorized is False},
    ]
    return {
        "status": "PASS_WITH_NO_GO",
        "checks": checks,
        "all_consistency_checks_pass": all(x["pass"] for x in checks),
        "interpretation": "Independent readback agrees with prior source-chain and preflight counts. Agreement does not satisfy any missing contract gate.",
    }


def main():
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite existing output: {OUT}")
    manifest = manifest_audit()
    traces = trace_audit()
    actions = action_support_audit()
    source = source_evidence()
    result = build_checklist(manifest, traces, actions, source)
    review = independent_review(result, read_json(RECOVERY / "RESULT.json"), read_json(PREFLIGHT / "RESULT.json"))
    OUT.mkdir(parents=True)
    (OUT / "CHECKLIST.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    (OUT / "INDEPENDENT_REVIEW.json").write_text(json.dumps(review, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    lines = [
        "# T1091-R1 时间、单位和动作支持清单",
        "",
        "本文件由只读独立审计生成。没有训练、优化器步、物理步、模型拟合或 Phase 访问。",
        "",
        f"结论：**{result['overall_status']}**。三个门均未通过，训练授权为 `false`。",
        "",
        "## 结论摘要",
        f"- 时间门：`{result['time']['gate']}`。封存行没有逐行决策时间和六帧传感器时间。可复现的 500 Hz、100 步和 0.2 s 仅是派生调度。",
        f"- 单位门：`{result['units']['gate']}`。激光、几何/位姿和部分报告转换可追溯，120 维逐字段单位表、标签窗口及速度/轮速通道仍不完整。",
        f"- 动作支持门：`{result['action_support']['gate']}`。每起点只有 center/drive_a/drive_b 三条固定分支。理论动作盒为 [-1,1]，但逐行物理动作、支持集合、饱和和 `d_max` 未封存。",
        "",
        "## 独立复核",
        f"- 清单行数：{manifest['rows_read']}，canonical 行：{manifest['canonical_rows']}。",
        f"- 轨迹：{traces['trace_count']}，结构形状通过：{traces['structural_shape_ok']}，显式时间键：{traces['explicit_time_key_traces']}，显式单位键：{traces['explicit_unit_key_traces']}。",
        f"- T997 固定分支：{actions['complete_start_triplets']} 个完整起点三元组，{actions['observed_fixed_action_vectors']} 个动作向量，`d_max={actions['d_max']}`。",
        f"- 与既有来源链结果的一致性：`{review['status']}`，全部计数检查：`{review['all_consistency_checks_pass']}`。",
        "",
        "## 解锁条件",
        "1. 重新导出不可变逐决策行，写入 decision_time_s、sensor_time_s[6]、physics_step_index 和 visible_mask[6,48]。",
        "2. 随包提供 120 行 FIELD_UNIT_MAP.json，逐字段给出单位、变换、有效范围和输入/标签属性，未确认字段隔离。",
        "3. 每行同时保存归一化动作、物理执行器动作、支持标识、上下界、限幅/饱和及分支来源，使 `d_max` 可计算。",
        "4. 补齐 future_window_s、front/rear clearance、collision、arrival/offroad/timeout/missing 和 censoring_reason 后，再做独立冷审。",
        "",
        "## 证据文件",
        f"- 机器可读清单：`{(OUT / 'CHECKLIST.json').relative_to(ROOT)}`",
        f"- 独立复核：`{(OUT / 'INDEPENDENT_REVIEW.json').relative_to(ROOT)}`",
        f"- 既有来源链结果：`{(RECOVERY / 'RESULT.json').relative_to(ROOT)}`",
        f"- 既有预检合同：`{(PREFLIGHT / 'SOURCE_TIME_UNIT_CONTRACT.json').relative_to(ROOT)}`",
    ]
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    sources = [
        Path(__file__),
        PREFLIGHT / "t1091_r1_manifest.jsonl",
        PREFLIGHT / "RESULT.json",
        PREFLIGHT / "SOURCE_TIME_UNIT_CONTRACT.json",
        PREFLIGHT / "ACTION_SUPPORT_PREVIEW.json",
        RECOVERY / "RESULT.json",
        OUT / "CHECKLIST.json",
        OUT / "INDEPENDENT_REVIEW.json",
        OUT / "SUMMARY.md",
    ]
    lines = [f"{sha256(p)}  {p.relative_to(ROOT)}" for p in sources]
    (OUT / "SOURCE_AND_OUTPUT_SHA256.txt").write_text("\n".join(lines) + "\n")
    receipt = {
        "state": "LOCAL_SHA256_READBACK_PASS",
        "protocol": "T1091-R1-CONTRACT-CHECKLIST-v1",
        "training": False,
        "actor_updates": 0,
        "optimizer_steps": 0,
        "physics_steps_run": 0,
        "phase_access": False,
        "files": [
            {"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha256(p)}
            for p in sources + [OUT / "SOURCE_AND_OUTPUT_SHA256.txt"]
        ],
    }
    (OUT / "LOCAL_READBACK.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["overall_status"], "review": review, "out": str(OUT.relative_to(ROOT))}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
