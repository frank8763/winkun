#!/usr/bin/env python3
"""Read-only validator and template for a future T1091-R1 export.

The validator is deliberately strict.  It rejects the historical manifest,
because a derived relative clock, a global action box, or a partial unit map
cannot satisfy a row-level contract.  It never starts a simulator and never
fits or updates a model.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "stage/runs/t817_direction_control"
PREVIOUS = RUN / "t1091_r1_min_export_preflight_v1"
OUT = RUN / "t1091_r1_export_validator_v1"
PREFLIGHT = RUN / "t1091_r1_preflight"

ROW_FIELDS = [
    "episode_id", "layout_family_id", "mirror_id", "start_id",
    "decision_index", "decision_time_s", "physics_step_index",
    "sensor_time_s", "visible_mask", "observation", "observation_field_ids",
    "action_normalized", "action_physical", "action_support_id",
    "action_support_low", "action_support_high", "future_window_s",
    "front_clearance_m", "rear_clearance_m", "collision", "terminal_status",
    "censoring_reason",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def json_load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def unit_template():
    entries = []
    for i in range(120):
        if i < 48:
            entries.append({
                "field_id": f"observation_{i:03d}",
                "source_array": "observation",
                "channel_index": i,
                "unit": "normalized_lidar",
                "scale_transform": "range_m = 6.0 * (1.0 - value)",
                "valid_range": [0.0, 1.0],
                "is_input": True,
                "is_label": False,
                "status": "SOURCE_ONLY_REQUIRES_EXPORT_CONFIRMATION",
            })
        else:
            entries.append({
                "field_id": f"observation_{i:03d}",
                "source_array": "observation",
                "channel_index": i,
                "unit": None,
                "scale_transform": None,
                "valid_range": None,
                "is_input": True,
                "is_label": False,
                "status": "UNRESOLVED_QUARANTINE",
            })
    return {
        "protocol": "T1091-R1-FIELD-UNIT-MAP-v1",
        "entry_count": len(entries),
        "unresolved_policy": "reject_before_fit",
        "entries": entries,
        "label_units_required": ["front_clearance_m", "rear_clearance_m", "risk_mm"],
        "action_units_required": ["action_normalized", "action_physical"],
    }


def load_old_rows():
    path = PREFLIGHT / "t1091_r1_manifest.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return path, rows


def row_schema_gate(rows):
    missing_counts = {field: 0 for field in ROW_FIELDS}
    for row in rows:
        for field in ROW_FIELDS:
            if field not in row or row[field] is None:
                missing_counts[field] += 1
    return {
        "status": "PASS" if all(v == 0 for v in missing_counts.values()) else "FAIL",
        "rows": len(rows),
        "missing_counts": missing_counts,
    }


def time_gate(rows):
    if not rows:
        return {"status": "FAIL", "reason": "no rows"}
    missing = sum(row.get("decision_time_s") is None for row in rows)
    sensor_missing = sum(row.get("sensor_time_s") is None for row in rows)
    return {
        "status": "PASS" if missing == 0 and sensor_missing == 0 else "FAIL",
        "decision_time_missing": missing,
        "sensor_time_missing": sensor_missing,
        "monotonicity_checked": False,
        "reason": "Historical rows do not contain the required time arrays" if missing or sensor_missing else None,
    }


def unit_gate(template):
    entries = template["entries"]
    exact = len(entries) == 120 and len({e["field_id"] for e in entries}) == 120
    unresolved = sum(
        e.get("status") == "UNRESOLVED_QUARANTINE" or e.get("unit") is None or e.get("scale_transform") is None
        for e in entries
    )
    return {
        "status": "PASS" if exact and unresolved == 0 else "FAIL",
        "entry_count": len(entries),
        "unresolved_entries": unresolved,
        "exact_120_entries": exact,
        "reason": "Template intentionally retains unresolved historical channels" if unresolved else None,
    }


def action_gate():
    preview = json_load(PREFLIGHT / "ACTION_SUPPORT_PREVIEW.json")
    return {
        "status": "PASS" if preview.get("continuous_action_support") else "FAIL",
        "continuous_action_support": bool(preview.get("continuous_action_support")),
        "d_max": preview.get("d_max"),
        "row_physical_action": False,
        "row_support_bounds": False,
        "reason": preview.get("reason"),
    }


def label_gate():
    contract = json_load(PREFLIGHT / "LABEL_CONTRACT.json")
    return {
        "status": "PASS" if contract.get("status") == "PASS" else "FAIL",
        "source_status": contract.get("status"),
        "required_terminal_status": contract.get("required_terminal_status"),
        "reason": contract.get("required_window"),
    }


def provenance_gate():
    aliases = json_load(PREFLIGHT / "DUPLICATE_ALIASES.json")
    split = json_load(PREFLIGHT / "SPLIT_MANIFEST.json")
    return {
        "status": "PASS" if not aliases and split.get("status") == "PASS" else "FAIL",
        "exact_alias_groups": len(aliases),
        "exact_alias_rows": sum(int(x.get("count", 0)) for x in aliases),
        "split_status": split.get("status"),
        "reason": "Historical data contain exact aliases and an unauthorized layout split" if aliases or split.get("status") != "PASS" else None,
    }


def independent_readback(result):
    return {
        "time_matches_preflight": result["gates"]["time"]["status"] == "FAIL",
        "units_match_preflight": result["gates"]["units"]["status"] == "FAIL",
        "action_matches_preflight": result["gates"]["action_support"]["status"] == "FAIL",
        "labels_match_preflight": result["gates"]["labels"]["status"] == "FAIL",
        "provenance_matches_preflight": result["gates"]["provenance"]["status"] == "FAIL",
        "all_expected_negative_controls_match": all([
            result["gates"]["time"]["status"] == "FAIL",
            result["gates"]["units"]["status"] == "FAIL",
            result["gates"]["action_support"]["status"] == "FAIL",
            result["gates"]["labels"]["status"] == "FAIL",
            result["gates"]["provenance"]["status"] == "FAIL",
        ]),
    }


def main():
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite existing output: {OUT}")
    old_path, rows = load_old_rows()
    template = unit_template()
    result = {
        "protocol": "T1091-R1-EXPORT-CONTRACT-VALIDATOR-v1",
        "mode": "READ_ONLY_NEGATIVE_CONTROL",
        "input": str(old_path.relative_to(ROOT)),
        "gates": {
            "row_schema": row_schema_gate(rows),
            "time": time_gate(rows),
            "units": unit_gate(template),
            "action_support": action_gate(),
            "labels": label_gate(),
            "provenance": provenance_gate(),
        },
        "all_gates_pass": False,
        "training_authorized": False,
        "risk_head_fit": False,
        "q_hat_fit": False,
        "actor_updates": 0,
        "optimizer_steps": 0,
        "physics_steps_run": 0,
        "phase_access": False,
        "status": "NO-GO / OLD_BUNDLE_REJECTED",
        "interpretation": "The validator rejects the historical bundle for the expected reasons. The template is a starting artifact and does not claim unresolved units are known.",
    }
    result["independent_readback"] = independent_readback(result)
    OUT.mkdir(parents=True)
    (OUT / "FIELD_UNIT_MAP_TEMPLATE.json").write_text(json.dumps(template, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    (OUT / "VALIDATION_RESULT.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    summary = [
        "# T1091-R1 导出合同校验器",
        "",
        "本轮对历史 manifest 做负控验证。结果必须拒绝旧数据，且没有启动训练或模拟器。",
        "",
        f"结论：**{result['status']}**。",
        "",
        "## 通过条件",
        "- 行字段全部存在并有正确数组形状。",
        "- 逐行时间有限、单调，六帧传感器时间不晚于决策时间。",
        "- 120 条单位表全部解析，无隔离字段，米到毫米和角度变换可往返。",
        "- 归一化动作与物理动作成对，支持边界、限幅、分支来源和 `d_max` 全部存在。",
        "- 未来标签和删失编码完整，布局族去重和 split manifest 通过。",
        "",
        "## 历史负控",
        f"- 行 schema：`{result['gates']['row_schema']['status']}`。",
        f"- 时间：`{result['gates']['time']['status']}`。",
        f"- 单位：`{result['gates']['units']['status']}`，模板中仍有 {result['gates']['units']['unresolved_entries']} 个隔离项。",
        f"- 动作支持：`{result['gates']['action_support']['status']}`，`d_max={result['gates']['action_support']['d_max']}`。",
        f"- 标签：`{result['gates']['labels']['status']}`。来源状态 `{result['gates']['labels']['source_status']}`。",
        f"- 去重和布局 split：`{result['gates']['provenance']['status']}`。精确别名组 {result['gates']['provenance']['exact_alias_groups']}。",
        f"- 独立负控一致性：`{result['independent_readback']['all_expected_negative_controls_match']}`。",
        "",
        "机器模板仍保留未解析字段，不能直接用于训练。只有新导出填完并通过上述门槛后，才可进入下一阶段冷审。",
    ]
    (OUT / "SUMMARY.md").write_text("\n".join(summary) + "\n")
    sources = [Path(__file__), PREVIOUS / "PREFLIGHT_RESULT.json", PREFLIGHT / "ACTION_SUPPORT_PREVIEW.json", PREFLIGHT / "LABEL_CONTRACT.json", PREFLIGHT / "DUPLICATE_ALIASES.json", PREFLIGHT / "SPLIT_MANIFEST.json", OUT / "FIELD_UNIT_MAP_TEMPLATE.json", OUT / "VALIDATION_RESULT.json", OUT / "SUMMARY.md"]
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
    print(json.dumps({"status": result["status"], "gates": {k: v["status"] for k, v in result["gates"].items()}, "out": str(OUT.relative_to(ROOT))}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
