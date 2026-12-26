"""One paired T502 panel with the original cylinders and reduced travel."""
from collections import Counter
import json
import math
import os
from pathlib import Path
import signal
import sys

import numpy as np

import dynamic_t502 as reference
from dynamic_t502_report import checked_members

fixed, leases = reference.fixed, reference.leases
ENTRY = Path(__file__).resolve()
PROTOCOL = fixed.DOC / "DYNAMIC_T502_SMALL_MOTION_PROTOCOL.md"
LITERATURE = fixed.DOC / "DYNAMIC_T502_SMALL_MOTION_LITERATURE.md"
OUTPUT = fixed.DOC / "DYNAMIC_T502_SMALL_MOTION_RESULTS.md"
SUMMARY = fixed.DOC / "DYNAMIC_T502_SMALL_MOTION_RESULTS.json"
AMPLITUDE = .25
BLOCKS = tuple(f"dynamic_t502_small_motion_{i:02d}" for i in range(6))
OUTCOMES = ("arrival", "collision", "timeout", "boundary")
LABELS = dict(zip(OUTCOMES, ("到达", "碰撞", "超时", "越界"), strict=True))


def folder(name):
    assert name in BLOCKS
    return fixed.RUNS / name


def configuration(name):
    roster, panel, rows = reference.configuration(reference.name_for(BLOCKS.index(name)))
    for row in rows:
        motion = row["motion"]
        direction = np.asarray(motion["unit_motion_xy"])
        assert math.isclose(np.linalg.norm(direction), 1.0, abs_tol=1e-12, rel_tol=0)
        assert AMPLITUDE < roster["amplitude_m"] and motion["min_swept_static_clearance_lower_m"] >= .05
        # The pinned runner expresses displacement as its original amplitude
        # multiplied by this vector. Preserve the true unit direction for the
        # independent check against the newly registered amplitude.
        row["motion"] = dict(motion, original_unit_motion_xy=direction.tolist(),
                             amplitude_m=AMPLITUDE,
                             unit_motion_xy=(direction * (AMPLITUDE / roster["amplitude_m"])).tolist())
    return roster, panel, rows


def plan(name):
    cfg = fixed.read(fixed.authorization(name))
    _, panel, rows = configuration(name)
    assert cfg["row_ids"] == [row["id"] for row in rows]
    assert (cfg["amplitude_m"], cfg["period_s"], cfg["model"]) == (AMPLITUDE, 12, panel["policy"])
    assert cfg["max_physics"] == sum(row["step_cap"] for row in rows)
    return cfg, rows, {int(slot): indices for slot, indices in cfg["assignment"].items()}


def register(name):
    index = BLOCKS.index(name)
    target = fixed.authorization(name)
    assert not target.exists() and not folder(name).exists()
    _, panel, rows = configuration(name)
    baseline_registration = fixed.DOC / "DYNAMIC_T502_T786_05_AUTHORIZATION.json"
    inputs = fixed.read(baseline_registration)["inputs"].copy()
    dependencies = [ENTRY, PROTOCOL, LITERATURE, baseline_registration,
                    fixed.ENTRY.with_name("global_static_report.py"),
                    fixed.ENTRY.with_name("dynamic_t502_report.py")]
    if index:
        previous = folder(BLOCKS[index-1])
        assert fixed.read(previous/"PROGRESS.json")["state"] == "COMPLETE"
        audit = previous/"AUDIT.json"
        assert fixed.read(audit)["amplitude_m"] == AMPLITUDE
        checked_members(previous/"LOCAL_READBACK.json")
        dependencies.extend((audit, previous/"LOCAL_READBACK.json"))
    inputs.update({str(path.relative_to(fixed.ROOT)): fixed.sha(path) for path in dependencies})
    slots = len(rows)
    value = dict(name=name, unit=fixed.unit(name), model=panel["policy"],
                 amplitude_m=AMPLITUDE, period_s=12, phase_rad=0, physical_step_s=.002,
                 max_physics=sum(row["step_cap"] for row in rows), optimizer_updates=0,
                 max_native=slots, max_reset_checks=slots, assignment={8+i:[i] for i in range(slots)},
                 wall_seconds=720, max_cpu_pause_seconds=120, own_bytes=50*2**20,
                 row_ids=[row["id"] for row in rows], inputs=inputs)
    leases.verify_inputs(value)
    with target.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def audit(name, cpu):
    run = folder(name)
    _, rows, _ = plan(name)
    # Verify each obstacle trace against the original unit direction and the
    # absolute amplitude in the new registration before the inherited audit.
    for index, row in enumerate(rows):
        motion = row["motion"]
        telemetry = np.fromfile(run/f"PHYSICS_{index:02d}.f64", dtype="<f8").reshape(-1, reference.COLUMNS)
        steps = telemetry[:, 0]
        origin = np.asarray(motion["origin_xy"])
        direction = np.asarray(motion["original_unit_motion_xy"])
        expected = origin + np.outer(AMPLITUDE*np.sin(2*np.pi*steps*.002/12), direction)
        np.testing.assert_allclose(telemetry[:, 2:4], expected, rtol=0, atol=1e-12)
    reference.audit(name, cpu)
    path = run/"AUDIT.json"
    result = fixed.read(path)
    result.update(amplitude_m=AMPLITUDE, period_s=12)
    fixed.base.write(path, result)


def summarize():
    roster = fixed.read(reference.ROSTER)
    static = fixed.read(reference.STATIC)
    old = {}
    old_missing = fixed.RUNS/"dynamic_t502_t786_00_recovery"/"CENSORED_AUDIT.json"
    assert fixed.read(old_missing)["state"] == "CENSORED_TELEMETRY_READBACK"
    for index in range(1,6):
        directory = fixed.RUNS/reference.name_for(index)
        checked_members(directory/"LOCAL_READBACK.json")
        for row in fixed.read(directory/"AUDIT.json")["rows"]:
            old[row["id"]] = row
    assert len(old) == 20
    audited, attempts, steps, links = {}, set(), 0, []
    for name in BLOCKS:
        directory = folder(name)
        progress = directory/"PROGRESS.json"
        attempts.update(fixed.read(path)["id"] for path in directory.glob("ATTEMPT_*.json"))
        steps += sum(path.stat().st_size for path in directory.glob("STEPS_*.u8"))
        if not progress.is_file() or fixed.read(progress)["state"] != "COMPLETE":
            continue
        checked_members(directory/"LOCAL_READBACK.json")
        path = directory/"AUDIT.json"
        audit_result = fixed.read(path)
        assert audit_result["policy"] == static["model"] and audit_result["amplitude_m"] == AMPLITUDE
        assert audit_result["state"] == "AUDIT_PASS"
        for row in audit_result["rows"]:
            assert row["id"] not in audited and row["outcome"] in OUTCOMES
            audited[row["id"]] = row
        links.append(f"[第 {len(links)+1} 批独审](../../../runs/t817_direction_control/{name}/AUDIT.json)")
    assert len(attempts) <= 24 and steps <= 1460600
    static_by_task = {row["id"]:row["T786"]["outcome"] for row in static["ordered_results"]}
    result_rows = []
    for task in roster["rows"]:
        task_id = task["id"]
        result_rows.append(dict(id=task_id, offset=task["offset"], static=static_by_task[task_id],
                                previous=old[task_id]["outcome"] if task_id in old else None,
                                new=audited.get(task_id), attempted=task_id in attempts))
    data = dict(planned=24, attempted=len(attempts), audited=len(audited), physical_steps=steps,
                optimizer_updates=0, amplitude_m=AMPLITUDE, rows=result_rows)
    fixed.base.write(SUMMARY, data)
    lines = ["# T502 全场小幅运动障碍复验结果", "",
             f"固定 24 项，已尝试 {len(attempts)} 项，独审及本地读回 {len(audited)} 项，"
             f"合计 {steps:,}／1,460,600 物理步，零模型更新。", "",
             "终局按到达／碰撞／超时／越界排列。原 0.45 米条件在固定分母上保留四项工程缺测。", "",
             "| 距离 | 固定项数 | 原静态 | 原 0.45 米动态 | 新 0.25 米动态 | 新轮工程缺测 | 尚未尝试 |",
             "|---|---:|---|---|---|---:|---:|"]

    def tally(values):
        counts = Counter(values)
        return "／".join(str(counts[key]) for key in OUTCOMES)

    for index, distance in enumerate(("5.204 米","9.617 米","12.565 米"),1):
        group = [row for row in result_rows if row["offset"] == index]
        lines.append(f"| {distance} | {len(group)} | {tally(row['static'] for row in group)} | "
                     f"{tally(row['previous'] for row in group)} | "
                     f"{tally(row['new']['outcome'] for row in group if row['new'])} | "
                     f"{sum(row['attempted'] and not row['new'] for row in group)} | "
                     f"{sum(not row['attempted'] for row in group)} |")
    lines.extend(("", "| 同任务对照 | 可比任务 | 新增到达 | 丢失到达 | 碰撞数变化 | 终局变化 |",
                  "|---|---:|---:|---:|---:|---:|"))
    for column, title in (("static","原静态"),("previous","原 0.45 米动态")):
        pairs = [(r[column],r["new"]["outcome"]) for r in result_rows if r[column] and r["new"]]
        gained = sum(a != "arrival" and b == "arrival" for a,b in pairs)
        lost = sum(a == "arrival" and b != "arrival" for a,b in pairs)
        contact_change = sum(int(b=="collision")-int(a=="collision") for a,b in pairs)
        lines.append(f"| {title} | {len(pairs)} | {gained} | {lost} | {contact_change:+d} | "
                     f"{sum(a!=b for a,b in pairs)} |")
    exposed = sum(row["policy_packets_with_hit"] > 0 for row in audited.values())
    contacted = sum(row["moving_contact"] for row in audited.values())
    lines.extend(("", f"新轮有 {exposed} 项的策略激光观测命中移动圆柱，{contacted} 项与移动圆柱接触。",
                  "", "| 固定任务 | 静态 | 原 0.45 米动态 | 新 0.25 米动态 | 新轮物理步 | 移动圆柱命中观测数 |",
                  "|---|---|---|---|---:|---:|"))
    for row in result_rows:
        new = row["new"]
        prior = LABELS.get(row["previous"], "缺测")
        outcome = LABELS[new["outcome"]] if new else "缺测" if row["attempted"] else "待采集"
        native_steps = new["steps"] if new else "—"
        hits = new["policy_packets_with_hit"] if new else "—"
        lines.append(f"| {row['id']} | {LABELS[row['static']]} | {prior} | {outcome} | {native_steps} | {hits} |")
    lines.extend(("", "[复验协议](DYNAMIC_T502_SMALL_MOTION_PROTOCOL.md) · [相关工作](DYNAMIC_T502_SMALL_MOTION_LITERATURE.md) · "
                   "[逐项数据](DYNAMIC_T502_SMALL_MOTION_RESULTS.json)", "", " · ".join(links)))
    temporary = OUTPUT.with_suffix(".new")
    temporary.write_text("\n".join(lines)+"\n")
    temporary.replace(OUTPUT)


def main():
    mode, *args = sys.argv[1:]
    if mode == "report":
        summarize()
        return
    name, *args = args
    assert name in BLOCKS
    fixed.folder = folder
    fixed.FILE_BYTES = reference.FILE_CAP
    fixed.load_plan = reference.plan = plan
    fixed.consumed_attempts = lambda: {
        fixed.read(p)["id"] for block in BLOCKS for p in folder(block).glob("ATTEMPT_*.json")
    }
    signal.signal(signal.SIGTERM, fixed.stop)
    if mode == "register":
        register(name)
    elif mode == "supervise":
        leases.ENTRY = ENTRY
        sys.exit(leases.supervise(name))
    elif mode == "worker":
        reference.worker(name, int(args[0]), int(args[1]), float(args[2]))
    elif mode == "audit":
        audit(name, int(args[0]))
    elif mode == "closeout":
        reference.report.closeout(name)
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main()
