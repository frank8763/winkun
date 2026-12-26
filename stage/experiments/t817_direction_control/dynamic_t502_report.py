"""Summarize audited T502 pairs and keep the original distance-group denominators."""
from collections import Counter
import hashlib

from dynamic_t502 import fixed, name_for, read, ROSTER, STATIC, PILOT

BASE = fixed.ROOT
OUTPUT = fixed.DOC / "DYNAMIC_T502_RESULTS.md"


def checked_members(index):
    receipt = read(index)
    assert receipt["state"] == "LOCAL_SHA256_READBACK_PASS"
    assert receipt["bytes"] == sum(row["bytes"] for row in receipt["members"])
    for row in receipt["members"]:
        path = BASE / row["path"]
        assert path.stat().st_size == row["bytes"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]


def write_report():
    roster = read(ROSTER)
    plan = {r["id"]: r for r in roster["rows"]}
    baseline = read(STATIC)
    before = {r["id"]:r["T786"]["outcome"] for r in baseline["ordered_results"] if r["id"] in plan}
    rows = {}
    links = []
    censored_folder = fixed.RUNS / (name_for(0)+"_recovery")
    censored_path = censored_folder / "CENSORED_AUDIT.json"
    censored = read(censored_path) if censored_path.is_file() else None
    if censored:
        checked_members(censored_folder / "LOCAL_READBACK.json")
        assert censored["state"] == "CENSORED_TELEMETRY_READBACK"
    for i in range(6):
        folder = fixed.RUNS / (name_for(i)+("_recovery" if i==0 else ""))
        progress = folder / "PROGRESS.json"
        receipt = folder / "LOCAL_READBACK.json"
        state = read(progress) if progress.is_file() else {}
        if state.get("state") != "COMPLETE" or not receipt.is_file():
            continue
        checked_members(receipt)
        path = folder / "AUDIT.json"
        audit = read(path)
        assert audit["state"] == "AUDIT_PASS" and audit["policy"] == baseline["model"]
        for row in audit["rows"]:
            task = row["id"]
            assert task not in rows and row["static"] == before[task] and row["steps"] <= plan[task]["cap"]
            rows[task] = row
        links.append(f"[第 {i+1} 批独审]({path.relative_to(BASE / 'stage')})".replace("(runs/", "(../../../runs/"))
    pilot = read(PILOT/"RESULT.json")["result"]
    assert pilot["verified"] and not pilot["gate"]["pass_gate"]
    missing = {r["id"] for r in censored["rows"]} if censored else set()
    assert missing.isdisjoint(rows)
    keys = ("arrival","collision","timeout","boundary")
    label = {"arrival":"到达","collision":"碰撞","timeout":"超时","boundary":"越界"}
    n = len(rows)
    lines = ["# T502 静态与单移动障碍动态结果", "",
        f"动态完成冷审及本地读回 {n}/24 项，合计 {sum(r['steps'] for r in rows.values()):,} 物理步。"
        "同一冻结 T786 从相同起点运行，静态成绩来自原有独审。所有动态尝试的模型更新数为零。", "",
        "| 距离 | 已独审／计划 | 静态全组到达／碰撞／超时／越界 | 同一子集静态 | 同一子集动态 | 工程缺测 | 待完成 |",
        "|---|---:|---|---|---|---:|---:|"]
    gained, lost, changed, exposed, moving_contacts = 0, 0, 0, 0, 0
    for i, distance in enumerate(("5.204 米","9.617 米","12.565 米"),1):
        tasks = [r["id"] for r in roster["rows"] if r["offset"] == i]
        pairs = [rows[t] for t in tasks if t in rows]
        def tally(outcomes):
            counts = Counter(outcomes)
            return "／".join(str(counts[k]) for k in keys)
        lines.append(f"| {distance} | {len(pairs)}/{len(tasks)} | {tally(before[t] for t in tasks)} | "
                     f"{tally(r['static'] for r in pairs)} | {tally(r['outcome'] for r in pairs)} | {len(set(tasks)&missing)} | {len(tasks)-len(pairs)-len(set(tasks)&missing)} |")
        gained += sum(p["static"]!="arrival" and p["outcome"]=="arrival" for p in pairs)
        lost += sum(p["static"]=="arrival" and p["outcome"]!="arrival" for p in pairs)
        changed += sum(p["static"]!=p["outcome"] for p in pairs)
        exposed += sum(p["policy_packets_with_hit"]>0 for p in pairs)
        moving_contacts += sum(p["moving_contact"] for p in pairs)
    lines += ["", f"已配对任务中，{gained} 项新增到达，{lost} 项失去到达，{changed} 项终局发生变化。"
                   f"{exposed} 项至少一次在策略观测中有雷达束击中移动圆柱，{moving_contacts} 项接触移动圆柱。", "",
              "| 任务 | 静态 | 动态 | 动态物理步 | 击中移动圆柱的决策数 | 接触对象 |",
              "|---|---|---|---:|---:|---|"]
    for row in sorted(rows.values(),key=lambda r:(plan[r["id"]]["sector"],plan[r["id"]]["offset"])):
        names="、".join(row["contacts"]) or "无"
        lines.append(f"| {row['id']} | {label[row['static']]} | {label[row['outcome']]} | {row['steps']:,} | "
                     f"{row['policy_packets_with_hit']} | {names} |")
    if censored:
        lines.extend(("", "首批端点保存时发生物理步计数溢出，四项已发出的任务共耗 118,298 步。"
                      "其中一条 12.565 米轨迹的逐步原件记录了碰撞，完整动作与接触对象凭据缺失，四项均列为工程缺测。"
                      " [首批缺测独审](../../../runs/t817_direction_control/dynamic_t502_t786_00_recovery/CENSORED_AUDIT.json)"))
    image = fixed.RUNS/"dynamic_t502_report/t502_sector5_short_static_dynamic.png"
    example = rows.get("t502_field_sector5_offset1")
    if image.is_file() and example:
        lines.extend(("", "5.204 米的扇区 5 示例，静态安全到达，动态无接触超时。"
                      f"动态有 {example['policy_packets_with_hit']} 个决策观测到移动圆柱，"
                      f"结束距目标 {example['remaining_m']:.2f} 米。"
                      " [同起点轨迹图](../../../runs/t817_direction_control/dynamic_t502_report/t502_sector5_short_static_dynamic.png)"))
    if links:
        lines.extend(("", " · ".join(links)))
    tmp = OUTPUT.with_suffix(".new")
    tmp.write_text("\n".join(lines)+"\n")
    tmp.replace(OUTPUT)


if __name__ == "__main__":
    write_report()
