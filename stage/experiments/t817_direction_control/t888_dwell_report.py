"""Read back the matched T888 trial, summarize fixed denominators, and plot the long routes."""
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
import t888_dwell_cost as trial

b = trial.base
report = b.fixed.RUNS / "t888_dwell_report"
docs = b.DOC
SCENES = ("static", "dynamic")
LABEL = {"static": "静态", "dynamic": "动态", "arrival": "到达", "collision": "碰撞", "timeout": "超时"}


def checked(run):
    b.window.small.checked_members(run / "LOCAL_READBACK.json")
    p = b.read(run / "PROGRESS.json")
    assert p["state"] == "COMPLETE"
    identities = [(p["supervisor"], p["startticks"])]
    identities.extend((w["pid"], w["startticks"]) for w in p["workers"].values())
    assert all(b.fixed.base.service.startticks(pid) != ticks for pid, ticks in identities)
    a = b.read(run / "AUDIT.json")
    assert a["state"] == "AUDIT_PASS" and p["steps_recorded"] == a["physics"]
    return a, p


def measures(run, index, row, motion):
    ep = run / f"roll_{index}/ep_00"
    with np.load(ep / "trace.npz") as z:
        data = np.fromfile(ep / "physics.f64", dtype="<f8").reshape(-1, 9)
        assert len(data) == row["steps"]
        xy = np.vstack((z["poses"][0, :2], data[:, :2]))
        d = np.linalg.norm(xy - z["goal"], axis=1)
        clearance = z["states"][:, :48].min(1).astype(float) * 6
        contact = motion["moving_geom"] in row["contacts"]
        if row.get("environment") == "static":
            contact = False
        return dict(outcome=row["outcome"], final_m=float(d[-1]), closest_m=float(d.min()),
                    steps=row["steps"], path_m=float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()),
                    native_pose_flags_sha256=sha256(data[:, :7].tobytes()).hexdigest(),
                    min_decision_lidar_m=float(clearance.min()),
                    in_band_s=float(z["counts"][clearance < .6].sum() * .002),
                    moving_hit_packets=row["moving_hit_packets"], moving_contact=contact,
                    wall_ends=row["wall_ends"], contacts=row["contacts"], trace=b.pin(ep / "trace.npz"))


def report_data():
    design = b.read(trial.DESIGN)
    roster = {r["id"]: r for r in b.read(docs / "DYNAMIC_T502_ROSTER.json")["rows"]}
    dynamic = {r["id"]: r["new"] for r in b.read(b.window.RESULTS)["rows"]}
    assert set(roster) == set(dynamic) == set(design["cards"]) and len(roster) == 24
    table = {}
    for task, card in design["cards"].items():
        table[task] = {"static": {"T786": card["baseline"]["outcome"]},
                       "dynamic": {"T786": dynamic[task]["outcome"]}}
    totals = dict(T887=Counter(), T888=Counter())
    audits = []
    previous = b.read(trial.PREVIOUS)["blocks"]
    for model, blocks in (("T887", [n for n in previous if "_eval_" in n or "_dynamic_" in n]),
                          ("T888", trial.PANELS)):
        for name in blocks:
            run = b.BASE / name
            a, p = checked(run)
            jobs = (previous if model == "T887" else design["blocks"])[name]
            assert len(a["rows"]) == len(jobs) == p["completed"]
            audits.append(dict(name=name, rows=len(jobs), steps=a["physics"], audit=b.pin(run / "AUDIT.json"),
                               index=b.pin(run / "LOCAL_READBACK.json")))
            for i, (job, row) in enumerate(zip(jobs, a["rows"], strict=True)):
                task = job["task"]
                assert task == row["task"]
                env = job.get("environment", "dynamic" if "_dynamic_" in name else "static")
                if model == "T888":
                    assert env == row["environment"]
                assert model not in table[task][env]
                table[task][env][model] = measures(run, i, dict(row, environment=env), roster[task])
                totals[model][env] += row["steps"]
    fit, _ = checked(trial.folder(trial.FIT))
    cold, _ = checked(trial.folder(trial.VERIFY))
    assert cold["update"] == fit["update"]
    summary = {}
    for env in SCENES:
        summary[env] = {}
        for model in ("T786", "T887", "T888"):
            def outcome(task):
                datum = table[task][env][model]
                return datum if model == "T786" else datum["outcome"]
            groups = {}
            for offset in (1, 2, 3):
                tasks = [task for task in table if roster[task]["offset"] == offset]
                assert len(tasks) == 8
                counts = Counter(outcome(task) for task in tasks)
                assert sum(counts.values()) == 8 and set(counts) <= {"arrival","timeout","collision","boundary"}
                groups[offset] = [counts[k] for k in ("arrival", "collision", "timeout", "boundary")]
            baseline = {task for task in table if table[task][env]["T786"] == "arrival"}
            reached = {task for task in table if outcome(task) == "arrival"}
            summary[env][model] = dict(groups=groups, retained=len(baseline & reached), total_old=len(baseline),
                                      lost=sorted(baseline - reached), gained=sorted(reached - baseline))
    training = []
    for rel in design["traces"]:
        with np.load(trial.ORIGINAL_RUN / rel) as z:
            c = z["states"][:, :48].min(1).astype(float) * 6
            charges = .02 * (z["counts"] / 100) * np.maximum(0, 1 - c / .60) ** 2
            training.append(dict(trace=rel, decisions=len(c), affected=int((charges > 0).sum()),
                                 total_cost=float(charges.sum()), peak_cost=float(charges.max())))
    return dict(table=table, groups=summary, physics=totals, batches=audits,
                fit=fit, cold=cold, training_cost=training)


def plot_long(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.5), sharex=True, sharey=True, layout="constrained")
    for sector, ax in enumerate(axes.flat):
        task = f"t502_field_sector{sector}_offset3"
        for env, color in zip(SCENES, ("#155e75", "#b45309")):
            r = data["table"][task][env]["T888"]
            with np.load(b.fixed.ROOT / r["trace"]) as z:
                pos = np.vstack((z["poses"], z["last_pose"]))
                dist = np.linalg.norm(pos[:, :2] - z["goal"], axis=1)
                time_s = np.r_[0, np.cumsum(z["counts"])] * .002
            ax.plot(time_s, dist, color=color, ls="-" if env == "static" else "--", lw=1.8, label=env)
            ax.plot(time_s[-1], dist[-1], color=color, marker="x" if r["outcome"]=="collision" else "o", ms=5)
        ax.axhline(.2, color="#59636a", lw=.8)
        ax.set_title(f"Sector {sector}")
        ax.grid(alpha=.17)
        ax.set_xlim(-3,172)
        ax.set_ylim(-.4,13.5)
    axes[0,0].legend(loc="lower left", fontsize=8)
    fig.supxlabel("Simulated time (s)")
    fig.supylabel("Distance to goal (m)")
    fig.suptitle("T888  |  12.565 m paired routes")
    fig.savefig(report / "LONG_ROUTES.png", dpi=160)
    plt.close(fig)


def main():
    data = report_data()
    report.mkdir(exist_ok=True)
    b.write(report / "CHECKED_RESULTS.json", data)
    plot_long(data)
    lines = ["# 近障停留代价的静动配对结果", "",
             "每格依次为到达／碰撞／超时／越界，每个距离固定 8 项。T786 与 T887 均复用已审原件。", "",
             "| 环境 | 策略 | 5.204 米 | 9.617 米 | 12.565 米 | 保留同环境 T786 到达 |",
             "|---|---|---|---|---|---|"]
    for env in SCENES:
        for model, summary in data["groups"][env].items():
            cells = ["／".join(map(str, g)) for g in summary["groups"].values()]
            lines.append("| " + " | ".join([LABEL[env],model,*cells,
                         f'{summary["retained"]}/{summary["total_old"]}']) + " |")
    lines.extend(["", "## 12.565 米逐项终局", "",
                  "| 扇区 | 静态 T887 → T888 | 动态 T887 → T888 | T888 静／动终距（米） | 动态雷达命中移动柱的决策数 |",
                  "|---:|---|---|---:|---:|"])
    for i in range(8):
        pair = data["table"][f"t502_field_sector{i}_offset3"]
        labels = [" → ".join(LABEL[pair[env][m]["outcome"]] for m in ("T887","T888")) for env in SCENES]
        vals = [pair[env]["T888"]["final_m"] for env in SCENES]
        lines.append(f'| {i} | {labels[0]} | {labels[1]} | {vals[0]:.3f}／{vals[1]:.3f} | {pair["dynamic"]["T888"]["moving_hit_packets"]} |')
    long_pairs = [data["table"][f"t502_field_sector{i}_offset3"] for i in range(8)]
    exact = sum(p["static"]["T888"]["native_pose_flags_sha256"] ==
                p["dynamic"]["T888"]["native_pose_flags_sha256"] for p in long_pairs)
    training = data["training_cost"]
    lines.extend(["", f"八个长距任务中，{exact} 项的静态和动态从第一步直到终局的原生位姿及终止标志逐字节相同。", "",
                  "![八个长距扇区的静动态余距](../../../runs/t817_direction_control/t888_dwell_report/LONG_ROUTES.png)", "",
                  "横轴为仿真秒，纵轴为车到目标的距离（米）。实线为静态，虚线为动态，两线重合处只显出一条。0.20 米横线为到达半径。", "",
                  "## 对照、成本与证据", "",
                  "两模型用相同的第一批末状态和第二批 80,000 步轨迹，只有候选末批多一项靠近障碍的逐决策代价。原对照重建、候选冷审均逐位匹配各自完整训练状态。固定面板只用于验收，历史训练和候选开发用过部分相关场景，结果适用于这次训练流和回归面板。", "",
                  f'第二批 {sum(r["decisions"] for r in training)} 次决策中有 {sum(r["affected"] for r in training)} 次产生新增代价。左侧长距开发根为零次，右侧为 {training[1]["affected"]} 次，右根未折扣代价合计 {training[1]["total_cost"]:.5f}。两条长距片段均在 40 秒预算处截断。', "",
                  f'候选静态 24 项 {data["physics"]["T888"]["static"]:,} 物理步，动态 24 项 {data["physics"]["T888"]["dynamic"]:,} 步。逐项动作、位姿、原生终局、动态轨迹与命中束均经独审，工程缺测为零。八批服务及登记的主进程、采集与冷审进程均已退出。本地逐件 SHA-256 已读回，远端待补。', "",
                  "[协议](T888_DWELL_PROTOCOL.md) · [完整 48 项与各批原件索引](../../../runs/t817_direction_control/t888_dwell_report/CHECKED_RESULTS.json) · [模型冷审](../../../runs/t817_direction_control/memory_weighted_fork/t888_dwell_verify/AUDIT.json) · [T887 对照](T887_CLEARANCE_REWARD_RESULTS.md)"])
    (docs / "T888_DWELL_RESULTS.md").write_text("\n".join(lines) + "\n")
    print(data["groups"], data["physics"])


if __name__ == "__main__":
    main()
