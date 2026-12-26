#!/usr/bin/env python3
"""Read-only preflight for the shortest T1091-R1 data export.

The preflight checks whether a new immutable exporter can satisfy the time,
120-field unit, label, and continuous-action-support contracts.  It never
starts a simulator and never fits or updates a model.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "stage/runs/t817_direction_control"
PREVIOUS = RUN / "t1091_r1_contract_checklist_v1"
OUT = RUN / "t1091_r1_min_export_preflight_v1"
PREFLIGHT = RUN / "t1091_r1_preflight"
CONTRACT = ROOT / "stage/docs/day_20261206/global_static_fixed_panel/T1091_R1_NEXT_MINIMAL_DATA_CONTRACT.md"
PLAN = ROOT / "stage/docs/day_20261206/global_static_fixed_panel/T1091_R1_MIN_EXPORT_PREFLIGHT.md"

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


def source_static_audit():
    env_path = ROOT / "stage/runtime/mk-mini/training/e2e_phase10_lidar_v1/phase10_scene_e2e_env.py"
    env = env_path.read_text(encoding="utf-8")
    policy = (ROOT / "stage/experiments/t817_direction_control/t965_policy.py").read_text(encoding="utf-8")
    recorder_names = ("t915_pair.py", "t916_yield.py", "t917_learn.py", "t918_reset.py", "t918_panel.py", "t952_trial.py")
    recorder_candidates = [ROOT / "stage/experiments/t817_direction_control" / name for name in recorder_names]
    recorder_text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in recorder_candidates)
    return {
        "env_action_box": "low=-1.0" in env and "high=1.0" in env,
        "env_physical_mapping": all(token in env for token in ("_policy_to_commands", "self.max_wheel", "self.max_steer", "command_w")),
        "env_lidar48": "def _lidar48" in env,
        "env_frame_skip": "self.frame_skip" in env,
        "policy_tanh_output": "np.tanh(raw).astype('f4')" in policy,
        "record_decision_time_hook": bool(re.search(r"decision_time_s|sensor_time_s|physics_step_index", recorder_text)),
        "record_unit_map_hook": "FIELD_UNIT_MAP" in recorder_text or "observation_field_ids" in recorder_text,
        "record_support_hook": "action_support_low" in recorder_text or "action_support_id" in recorder_text,
        "env_source": str(env_path.relative_to(ROOT)),
    }


def old_manifest_audit():
    path = PREFLIGHT / "t1091_r1_manifest.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    counts = {f: sum(f in row and row[f] is not None for row in rows) for f in REQUIRED_FIELDS}
    return {
        "rows": len(rows),
        "canonical_rows": sum(bool(row.get("canonical")) for row in rows),
        "required_field_nonnull_counts": counts,
        "all_required_fields_present": all(counts[f] == len(rows) for f in REQUIRED_FIELDS),
        "retrofill_authorized": False,
    }


def old_trace_audit():
    paths = sorted(RUN.glob("t10*/**/trace.npz"))
    explicit_time = 0
    explicit_unit = 0
    valid_shape = 0
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            keys = list(z.files)
            explicit_time += int(any(re.search(r"time|timestamp|frame_time|decision_time", key, re.I) for key in keys))
            explicit_unit += int(any(re.search(r"unit|scale|meter|metre|millimet|radian|degree", key, re.I) for key in keys))
            valid_shape += int(z["states"].shape == (z["states"].shape[0], 120) and z["actions"].shape[1] == 2)
    return {
        "trace_count": len(paths),
        "valid_shape_count": valid_shape,
        "explicit_time_key_traces": explicit_time,
        "explicit_unit_key_traces": explicit_unit,
        "retrofill_time_pass": False,
        "retrofill_units_pass": False,
    }


def process_snapshot():
    try:
        text = subprocess.check_output(["ps", "-eo", "pid=,cmd="], text=True, timeout=5)
    except Exception as exc:
        return {"status": "UNAVAILABLE", "error": str(exc), "stage_related_other_pids": []}
    current = os.getpid()
    matches = []
    for line in text.splitlines():
        parts = line.strip().split(None, 1)
        if not parts or int(parts[0]) == current:
            continue
        command = parts[1] if len(parts) > 1 else ""
        if any(token in command for token in ("t1091", "stage-t1091", "t1091_r1")):
            matches.append({"pid": int(parts[0]), "command": command})
    return {"status": "PASS_NO_OTHER_T1091_PROCESS" if not matches else "ATTENTION", "stage_related_other_pids": matches}


def make_schema():
    return {
        "protocol": "T1091-R1-MIN-EXPORT-v1",
        "immutable_row_fields": REQUIRED_FIELDS,
        "field_unit_map": {"path": "FIELD_UNIT_MAP.json", "exact_entry_count": 120, "unresolved_policy": "quarantine"},
        "time_requirements": {"clock": "single monotonic simulation clock", "sensor_count": 6, "sensor_le_decision": True},
        "action_requirements": {"normalized_dim": 2, "physical_dim": 2, "support_bounds_required": True, "d_max_required": True, "branch_source_required": True},
        "label_requirements": {"future_only": True, "terminal_status": ["arrival", "collision", "offroad", "timeout", "missing"], "censoring_reason_required": True},
    }


def main():
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite existing output: {OUT}")
    previous = read_json(PREVIOUS / "CHECKLIST.json")
    source = source_static_audit()
    manifest = old_manifest_audit()
    traces = old_trace_audit()
    processes = process_snapshot()
    schema = make_schema()
    static_interface = all(source[k] for k in ("env_action_box", "env_physical_mapping", "env_lidar48", "env_frame_skip", "policy_tanh_output"))
    result = {
        "protocol": "T1091-R1-MIN-EXPORT-PREFLIGHT-v1",
        "mode": "READ_ONLY",
        "shortest_plan": [
            "add immutable row writer at the decision point",
            "write one 120-entry FIELD_UNIT_MAP.json with the bundle",
            "write paired normalized/physical action and support bounds",
            "write future labels and censoring after the frozen decision",
            "run independent cold gates before any fit",
        ],
        "static_export_interface": "PARTIAL_READY" if static_interface else "FAIL",
        "source_static_audit": source,
        "old_manifest_audit": manifest,
        "old_trace_audit": traces,
        "process_snapshot": processes,
        "schema": schema,
        "gates": {
            "time": "FAIL_OLD_DATA_MISSING_ROW_TIMES",
            "units": "FAIL_FIELD_UNIT_MAP_MISSING",
            "action_support": "FAIL_CONTINUOUS_SUPPORT_MISSING",
            "label_censoring": "FAIL_ROW_WINDOW_AND_CENSORING_MISSING",
            "all_gates_pass": False,
        },
        "training_authorized": False,
        "risk_head_fit": False,
        "q_hat_fit": False,
        "actor_updates": 0,
        "optimizer_steps": 0,
        "physics_steps_run": 0,
        "phase_access": False,
        "status": "NO-GO / EXPORT_REQUIRED",
        "prior_checklist_status": previous["overall_status"],
        "reason": "Existing traces prove the need for a new immutable export. Relative schedules, theoretical action bounds, or source-level mappings cannot satisfy row-level contract gates.",
    }
    OUT.mkdir(parents=True)
    (OUT / "EXPORT_SCHEMA.json").write_text(json.dumps(schema, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    (OUT / "PREFLIGHT_RESULT.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    summary = [
        "# T1091-R1 最小导出只读预检",
        "",
        "结论：**NO-GO / EXPORT_REQUIRED**。本轮未启动模拟器、训练、优化器或 Phase。",
        "",
        "## 最短路径",
        "1. 在决策点写入单调 `decision_time_s`、六个 `sensor_time_s` 和 `physics_step_index`。",
        "2. 同包写入正好 120 条 `FIELD_UNIT_MAP.json`，未确认字段隔离。",
        "3. 同行写入归一化动作、物理动作、支持上下界、限幅/饱和、`d_max` 和分支来源。",
        "4. 决策冻结后写未来窗口、净空、终止和删失标签。",
        "5. 通过四个冷审门后才考虑风险头，后续再分别决定 Q 和 Actor。",
        "",
        "## 预检结果",
        f"- 静态导出接口：`{result['static_export_interface']}`。环境存在动作盒、物理映射、48 束激光和帧步信息，但现有记录器没有新字段写入钩子。",
        f"- 旧 manifest：{manifest['rows']} 行，canonical {manifest['canonical_rows']} 行，合同字段全量存在：`{manifest['all_required_fields_present']}`。",
        f"- 旧轨迹：{traces['trace_count']} 条，显式时间键 {traces['explicit_time_key_traces']}，显式单位键 {traces['explicit_unit_key_traces']}。",
        f"- 时间门：`{result['gates']['time']}`。单位门：`{result['gates']['units']}`。动作支持门：`{result['gates']['action_support']}`。标签门：`{result['gates']['label_censoring']}`。",
        f"- 其他 T1091 进程：`{processes['status']}`。",
        "",
        "## 下一步门槛",
        "新导出完成后不得直接训练。先逐件 SHA 和布局族去重，再按时间、单位、标签、动作支持顺序冷审。任一门失败均保持 NO-GO。",
        "",
        f"合同：`{CONTRACT.relative_to(ROOT)}`",
        f"方案：`{PLAN.relative_to(ROOT)}`",
    ]
    (OUT / "SUMMARY.md").write_text("\n".join(summary) + "\n")
    sources = [
        Path(__file__), PLAN, CONTRACT, PREVIOUS / "CHECKLIST.json",
        OUT / "EXPORT_SCHEMA.json", OUT / "PREFLIGHT_RESULT.json", OUT / "SUMMARY.md",
    ]
    (OUT / "SOURCE_AND_OUTPUT_SHA256.txt").write_text("\n".join(f"{sha256(p)}  {p.relative_to(ROOT)}" for p in sources) + "\n")
    receipt = {
        "state": "LOCAL_SHA256_READBACK_PASS",
        "protocol": result["protocol"],
        "training": False,
        "risk_head_fit": False,
        "q_hat_fit": False,
        "actor_updates": 0,
        "optimizer_steps": 0,
        "physics_steps_run": 0,
        "phase_access": False,
        "files": [{"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in sources + [OUT / "SOURCE_AND_OUTPUT_SHA256.txt"]],
    }
    (OUT / "LOCAL_READBACK.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "static_export_interface": result["static_export_interface"], "gates": result["gates"], "out": str(OUT.relative_to(ROOT))}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
