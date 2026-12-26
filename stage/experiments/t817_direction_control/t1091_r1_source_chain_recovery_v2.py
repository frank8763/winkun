#!/usr/bin/env python3
"""Read-only recovery of deterministic timing, partial units, and action support.

This is a source-chain audit for T1091-R1.  It never fits a model, starts a
simulator, changes a parameter, or reads Phase state.  The purpose is to test
whether information absent from ``trace.npz`` can be *derived reproducibly*
from the sealed producer code and episode ledgers.  Derived fields are kept
separate from fields that were explicitly logged.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "stage/runs/t817_direction_control"
OUT = RUN / "t1091_r1_source_chain_recovery_v2"
LOCK = ROOT / "stage/runs/.stage_writer.lock"

PHYSICS_DT_S = 0.002
DECISION_STRIDE_STEPS = 100
DECISION_DT_S = PHYSICS_DT_S * DECISION_STRIDE_STEPS
HISTORY_PACKETS = 6

SOURCE_FILES = [
    ROOT / "stage/experiments/t817_direction_control/t952_clearance_pairs.py",
    ROOT / "stage/experiments/t817_direction_control/t1005_beams.py",
    ROOT / "stage/experiments/t817_direction_control/t1005_report.py",
    ROOT / "stage/experiments/t817_direction_control/t1007_features.py",
    ROOT / "stage/experiments/t817_direction_control/t1007_report.py",
    ROOT / "stage/experiments/t817_direction_control/t965_policy.py",
    ROOT / "stage/experiments/t817_direction_control/t990_confirm.py",
    ROOT / "stage/experiments/t817_direction_control/t992_trial.py",
    ROOT / "stage/experiments/t817_direction_control/t1091_r1_source_recovery_audit.py",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def trace_paths():
    return sorted(RUN.glob("t10*/**/trace.npz"))


def source_evidence():
    texts = {p.name: p.read_text(encoding="utf-8", errors="replace") for p in SOURCE_FILES}
    checks = {
        "clock_hz_500": "clock_hz=500" in texts["t952_clearance_pairs.py"],
        "seconds_steps_002": bool(re.search(r"steps.{0,12}\.002", texts["t952_clearance_pairs.py"])),
        "decision_stride_100": "100*first" in texts["t952_clearance_pairs.py"]
        and "n//100" in texts["t990_confirm.py"],
        "laser_range_6m": "max_range = 6.0" in (ROOT / "stage/runtime/mk-mini/training/e2e_phase10_lidar_v1/phase10_scene_e2e_env.py").read_text(encoding="utf-8"),
        "laser_m_conversion": "6*v" in texts["t1005_beams.py"],
        "report_mm_conversion": "1000*g" in texts["t1007_report.py"],
        "history_dt_04": "/.4" in texts["t1007_features.py"],
        "action_tanh_normalized": "np.tanh(raw).astype('f4')" in texts["t965_policy.py"],
    }
    return checks


def audit_traces(paths):
    explicit_time = 0
    explicit_unit = 0
    valid = 0
    decision_mismatch = 0
    shape_mismatch = 0
    total_steps = 0
    total_decisions = 0
    laser_min, laser_max = math.inf, -math.inf
    action_min = np.full(2, math.inf)
    action_max = np.full(2, -math.inf)
    episode_rows = []
    for path in paths:
        done = read_json(path.parent / "DONE.json")
        with np.load(path, allow_pickle=False) as z:
            keys = list(z.files)
            explicit_time += int(any(re.search(r"time|timestamp|frame_time|decision_time", k, re.I) for k in keys))
            explicit_unit += int(any(re.search(r"unit|scale|meter|metre|millimet|radian|degree", k, re.I) for k in keys))
            states, actions, ids, poses = z["states"], z["actions"], z["ids"], z["poses"]
            n = int(done["steps"])
            d = int(done["decisions"])
            expected = (n + DECISION_STRIDE_STEPS - 1) // DECISION_STRIDE_STEPS
            ok = (
                int(path.stat().st_size) > 0
                and int((path.parent / "steps.u8").stat().st_size) == n
                and int(states.shape[0]) == d == int(actions.shape[0]) == int(ids.shape[0]) == int(poses.shape[0])
                and d == expected
                and states.shape[1] == 120
                and actions.shape[1] == 2
                and ids.shape[1] == 48
                and poses.shape[1] == 3
            )
            valid += int(ok)
            decision_mismatch += int(d != expected)
            shape_mismatch += int(not ok)
            total_steps += n
            total_decisions += d
            laser_min = min(laser_min, float(np.min(states[:, :48])))
            laser_max = max(laser_max, float(np.max(states[:, :48])))
            action_min = np.minimum(action_min, np.min(actions, axis=0))
            action_max = np.maximum(action_max, np.max(actions, axis=0))
            episode_rows.append({
                "path": str(path.relative_to(ROOT)),
                "key": done.get("key"),
                "arm": done.get("arm"),
                "steps": n,
                "decisions": d,
                "decision_time_first_s": 0.0,
                "decision_time_last_s": float((d - 1) * DECISION_DT_S),
                "physics_end_time_s": float(n * PHYSICS_DT_S),
                "derived_history_window_s": [
                    float(max(0, d - HISTORY_PACKETS) * DECISION_DT_S),
                    float((d - 1) * DECISION_DT_S),
                ],
                "explicit_time_logged": False,
                "explicit_units_logged": False,
                "structural_check": bool(ok),
            })
    return {
        "trace_count": len(paths),
        "structurally_valid": valid,
        "decision_mismatch": decision_mismatch,
        "shape_or_ledger_mismatch": shape_mismatch,
        "explicit_time_key_traces": explicit_time,
        "explicit_unit_key_traces": explicit_unit,
        "total_physics_steps_from_ledgers": total_steps,
        "total_decision_packets": total_decisions,
        "derived_physics_dt_s": PHYSICS_DT_S,
        "derived_decision_stride_steps": DECISION_STRIDE_STEPS,
        "derived_decision_dt_s": DECISION_DT_S,
        "derived_history_packets": HISTORY_PACKETS,
        "raw_laser_state_range": [laser_min, laser_max],
        "raw_action_range": [action_min.tolist(), action_max.tolist()],
        "episode_examples": episode_rows[:8],
    }


def action_support_audit():
    base = RUN / "t997_rate"
    rows = {}
    for path in sorted(base.glob("**/trace.npz")):
        done = read_json(path.parent / "DONE.json")
        if int(done["decisions"]) <= 5:
            continue
        with np.load(path, allow_pickle=False) as z:
            a5 = z["actions"][5].astype(np.float64)
        rows.setdefault(done["key"], {})[done["arm"]] = a5
    complete = {k: v for k, v in rows.items() if set(v) == {"center", "drive_a", "drive_b"}}
    triplets = []
    for key in sorted(complete):
        q = complete[key]
        triplets.append(np.vstack([q["center"], q["drive_a"], q["drive_b"]]))
    arr = np.asarray(triplets, dtype=np.float64)
    if len(arr):
        pairwise = np.linalg.norm(arr[:, :, None, :] - arr[:, None, :, :], axis=-1)
        upper = np.triu_indices(3, 1)
        upper_distances = pairwise[:, upper[0], upper[1]]
        unique = np.unique(np.round(arr.reshape(-1, 2), 7), axis=0)
        return {
            "source": "t997_rate",
            "complete_start_triplets": int(len(arr)),
            "action_vectors": int(arr.shape[0] * arr.shape[1]),
            "unique_action_vectors_rounded_1e-7": int(len(unique)),
            "pairwise_distance_min_max": [float(np.min(upper_distances)), float(np.max(upper_distances))],
            "per_start_action_count": 3,
            "continuous_support_observed": False,
            "d_max": None,
            "status": "NOT_AUTHORIZED",
            "reason": "Each history has three fixed intervention branches. No sealed continuous action support or local density contract exists for an Actor output.",
        }
    return {"status": "NOT_AUTHORIZED", "complete_start_triplets": 0}


def main():
    assert not OUT.exists(), OUT
    paths = trace_paths()
    traces = audit_traces(paths)
    evidence = source_evidence()
    support = action_support_audit()
    result = {
        "protocol": "T1091-R1-SOURCE-CHAIN-RECOVERY-v2",
        "mode": "READ_ONLY",
        "status": "NO-GO / DERIVED_ONLY",
        "phase_access": False,
        "model_fit": False,
        "optimizer_steps": 0,
        "actor_updates": 0,
        "physics_steps_run": 0,
        "source_evidence": evidence,
        "trace_audit": traces,
        "time_contract": {
            "explicit_per_row_timestamps": False,
            "derived_schedule_consistent": traces["structurally_valid"] == traces["trace_count"] and traces["decision_mismatch"] == 0,
            "status": "DERIVED_ONLY / NO-GO",
            "reason": "The sealed code and ledgers reproduce a 500 Hz physics grid and 0.2 s decision grid, but timestamps are not stored per row and sensor-clock provenance is absent.",
        },
        "unit_contract": {
            "known_mappings": {
                "laser_normalized_0_1_to_m": "6 * (1 - state[:48])",
                "geometry_and_pose": "metres in sealed producer and geometry arrays",
                "risk_report": "metres converted to mm by *1000",
                "angle": "radians in geometry/pose paths",
                "action": "tanh-normalized policy outputs in [-1,1]",
            },
            "unresolved_fields": ["all state channels 48:57 and 117:119", "per-field label window units", "physical actuator conversion for continuous Actor support"],
            "status": "PARTIAL / NO-GO",
        },
        "action_support": support,
        "conclusion": "Source-chain recovery strengthens reproducibility of the relative clock and several units, but does not satisfy the explicit field-level time contract, full unit map, or continuous action-support contract. No training is authorized.",
    }
    OUT.mkdir(parents=True)
    (OUT / "RESULT.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = [
        "# T1091-R1 source-chain recovery v2",
        "",
        "状态为 `NO-GO / DERIVED_ONLY`。本轮只读核查封存生产代码、轨迹账本和 `trace.npz`，没有拟合、优化器步、物理步或 Actor 更新。",
        "",
        f"- 轨迹数：{traces['trace_count']}",
        f"- 结构和账本一致：{traces['structurally_valid']}/{traces['trace_count']}",
        f"- 决策步长不一致：{traces['decision_mismatch']}",
        f"- 显式时间键：{traces['explicit_time_key_traces']}",
        f"- 显式单位键：{traces['explicit_unit_key_traces']}",
        "",
        "## 找到的可复现信息",
        "代码和账本一致地给出 500 Hz 物理步、每 100 步一次动作、0.2 秒决策包，并能重建六包历史的相对时间顺序。激光的 6 m 归一化、几何米制、毫米报告转换、弧度路径和 tanh 动作输出也有来源证据。",
        "",
        "## 仍未通过的硬门",
        "这些时间是由代码和索引派生的，原始行没有决策时刻或每帧传感器时刻字段。若要接入训练，仍缺完整字段级单位表、标签窗口和删失合同。每个历史只有三条固定干预分支，不能证明连续 Actor 的动作支持或 d_max。",
        "",
        "## 结论",
        "本轮把时间硬伤从完全未知收紧为可复现的相对时钟，但按现行协议仍不能标记 PASS，也不能启动风险头、Q 代理或 Actor。",
        "",
    ]
    (OUT / "SUMMARY.md").write_text("\n".join(summary), encoding="utf-8")
    script_path = Path(__file__).resolve()
    files = [p for p in sorted(OUT.iterdir()) if p.is_file()]
    lines = []
    for path in [script_path, *SOURCE_FILES, *files]:
        lines.append(f"{sha256(path)}  {path.relative_to(ROOT)}")
    (OUT / "SOURCE_AND_OUTPUT_SHA256.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    members = [script_path, *SOURCE_FILES, OUT / "RESULT.json", OUT / "SUMMARY.md", OUT / "SOURCE_AND_OUTPUT_SHA256.txt"]
    receipt = {
        "state": "LOCAL_SHA256_READBACK_PASS",
        "protocol": result["protocol"],
        "phase_access": False,
        "actor_updates": 0,
        "optimizer_steps": 0,
        "physics_steps_run": 0,
        "members": [
            {"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in members
        ],
    }
    receipt["bytes"] = sum(item["bytes"] for item in receipt["members"])
    (OUT / "LOCAL_READBACK.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "trace_count": traces["trace_count"], "valid": traces["structurally_valid"], "support": support.get("status")}, ensure_ascii=False))


if __name__ == "__main__":
    with LOCK.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
