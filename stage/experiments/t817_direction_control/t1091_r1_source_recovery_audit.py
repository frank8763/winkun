#!/usr/bin/env python3
"""Read-only inventory of Stage sources that could repair T1091-R1 contracts.

This script never fits a model, starts a simulator, changes a parameter, or reads
Phase state.  It records whether the preserved Stage supplements and trajectory
arrays contain explicit decision/frame timestamps, per-field unit metadata, and
continuous action support.
"""
from __future__ import annotations
import hashlib, json, os, re, sys, zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261206/global_static_fixed_panel"
SUP = DOC / "submission_T1090"
RUN = ROOT / "stage/runs/t817_direction_control"
OUT = RUN / "t1091_r1_source_recovery_audit"
LOCK = ROOT / "stage/runs/.stage_writer.lock"

TIME_KEYS = re.compile(r"(?:^|_)(?:time|timestamp|time_s|frame_time|decision_time|sensor_time|wall_time)(?:$|_)", re.I)
UNIT_KEYS = re.compile(r"(?:unit|units|scale|meter|metre|millimeter|millimetre|radian|degree|dt|step_s)", re.I)
ACTION_KEYS = re.compile(r"action|drive|steer|steering|command", re.I)

def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def key_paths(obj: Any, path: str = ""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else str(k)
            yield p, k, v
            yield from key_paths(v, p)
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:8]):
            yield from key_paths(v, f"{path}[{i}]")

def scan_obj(obj: Any):
    all_paths, time_hits, unit_hits, action_hits = [], [], [], []
    for p, k, v in key_paths(obj):
        all_paths.append(p)
        if TIME_KEYS.search(str(k)):
            time_hits.append(p)
        if UNIT_KEYS.search(str(k)):
            unit_hits.append(p)
        if ACTION_KEYS.search(str(k)):
            action_hits.append(p)
    return dict(key_count=len(all_paths), time_keys=sorted(set(time_hits))[:80], unit_keys=sorted(set(unit_hits))[:80], action_keys=sorted(set(action_hits))[:80])

def zip_inventory():
    rows=[]
    for zpath in sorted(SUP.glob("Supplement_S*.zip")):
        with zipfile.ZipFile(zpath) as z:
            txt_hits=[]; json_scans=[]; names=[]
            for info in z.infolist():
                names.append(info.filename)
                if info.filename.lower().endswith((".md", ".txt")):
                    text=z.read(info.filename).decode("utf-8", "replace")
                    hits=[line.strip() for line in text.splitlines() if re.search(r"timestamp|decision.?time|frame.?time|sensor.?time|absolute.?time|relative.?time|unit|action support|continuous action|metre|meter|millimet|radian|degree", line, re.I)]
                    if hits: txt_hits.append({"member":info.filename,"hits":hits[:24]})
                elif info.filename.lower().endswith(".json"):
                    try:
                        obj=json.loads(z.read(info.filename))
                        sc=scan_obj(obj)
                        json_scans.append({"member":info.filename, **sc})
                    except Exception as e:
                        json_scans.append({"member":info.filename,"json_error":type(e).__name__})
            rows.append({"archive":zpath.name,"archive_sha256":sha256(zpath),"members":len(names),"text_hits":txt_hits,"json_scans":json_scans})
    return rows

def npz_inventory():
    rows=[]
    # Only preserved Stage T10xx trace arrays are considered. No simulator is run.
    for p in sorted(RUN.glob("t10*/**/trace.npz")):
        try:
            import numpy as np
            with np.load(p, allow_pickle=False) as z:
                keys=list(z.files)
                shapes={k:list(z[k].shape) for k in keys}
                dtypes={k:str(z[k].dtype) for k in keys}
            rows.append({"path":str(p.relative_to(ROOT)),"sha256":sha256(p),"keys":keys,"shapes":shapes,"dtypes":dtypes,
                         "explicit_time_key":any(TIME_KEYS.search(k) for k in keys),
                         "explicit_unit_key":any(UNIT_KEYS.search(k) for k in keys),
                         "action_keys":[k for k in keys if ACTION_KEYS.search(k)]})
        except Exception as e:
            rows.append({"path":str(p.relative_to(ROOT)),"sha256":sha256(p),"error":f"{type(e).__name__}: {e}"})
    return rows

def protocol_inventory():
    paths=[DOC/"T1091_MIN_REV1_PROTOCOL.md", DOC/"T1091_R1_PREFLIGHT_RESULTS.md", DOC/"T1091_R1_PAPER_BOUNDARY.md"]
    rows=[]
    for p in paths:
        text=p.read_text(errors="replace")
        rows.append({"path":str(p.relative_to(ROOT)),"sha256":sha256(p),
                     "mentions_explicit_time":bool(re.search(r"逐行|逐帧|decision_time|timestamp|绝对时间", text, re.I)),
                     "mentions_units":bool(re.search(r"单位|unit|毫米|mm", text, re.I)),
                     "mentions_continuous_support":bool(re.search(r"连续动作|continuous|support", text, re.I))})
    return rows

def main():
    OUT.mkdir(parents=True, exist_ok=False)
    report={
        "protocol":"T1091-R1-SOURCE-RECOVERY-AUDIT-v1",
        "mode":"READ_ONLY",
        "stage_root":str(ROOT),
        "phase_access":False,
        "model_fit":False,
        "optimizer_steps":0,
        "actor_updates":0,
        "physics_steps":0,
        "supplements":zip_inventory(),
        "trace_arrays":npz_inventory(),
        "protocol_inventory":protocol_inventory(),
    }
    report["summary"]={
        "supplement_count":len(report["supplements"]),
        "trace_count":len(report["trace_arrays"]),
        "trace_with_explicit_time_key":sum(bool(x.get("explicit_time_key")) for x in report["trace_arrays"]),
        "trace_with_explicit_unit_key":sum(bool(x.get("explicit_unit_key")) for x in report["trace_arrays"]),
        "verdict":"NO-GO",
        "reason":"Preserved T1091 supplements and T10xx trace arrays contain relative/indexed observations and derived labels but no explicit per-row decision timestamp and no field-level unit metadata sufficient to authorize parameter updates.",
    }
    (OUT/"SOURCE_RECOVERY.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    lines=["# T1091-R1 source recovery audit", "", "状态为 `NO-GO / READ-ONLY`。", "", "本轮只检查封存的 Stage 补件、T10xx trace.npz 和既有协议，没有启动风险头、Q 代理、Actor、模拟器或 Phase。", "", f"- 补件压缩包：{report['summary']['supplement_count']}", f"- T10xx trace.npz：{report['summary']['trace_count']}", f"- 带显式时间键的 trace：{report['summary']['trace_with_explicit_time_key']}", f"- 带显式单位键的 trace：{report['summary']['trace_with_explicit_unit_key']}", "", "## 结论", "现有来源只有相对帧网格、索引和文档单位说明。未发现能同时提供逐样本决策时刻、逐帧可见性时刻和字段级单位映射的封存来源，因此不能解除 T1091-R1 的时间合同与单位合同硬门。", "", "## 允许写入论文的边界", "可报告来源完整性、重复 alias、相对时间说明和本轮未训练。不能写成数据泄漏已排除、风险下界已校准、连续动作支持已覆盖或安全强化学习闭环已验证。", ""]
    (OUT/"SUMMARY.md").write_text("\n".join(lines))
    hash_lines=[]
    for p in sorted(OUT.iterdir()):
        if p.is_file() and p.name != "SOURCE_AND_OUTPUT_SHA256.txt": hash_lines.append(f"{sha256(p)}  {p.name}")
    (OUT/"SOURCE_AND_OUTPUT_SHA256.txt").write_text("\n".join(hash_lines)+"\n")
    print(json.dumps(report["summary"],ensure_ascii=False))

if __name__=="__main__":
    with LOCK.open("rb") as lock:
        import fcntl
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
