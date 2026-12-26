"""Summarize the fixed T502 comparison from checked archives and per-block audits."""
from collections import Counter
import json
from pathlib import Path
import subprocess

import numpy as np

import static_sampling_t786 as trial


OUT = trial.fixed.RUNS / "static_sampling_t786_report"
ARMS = ("T786", *trial.ARMS)
LABEL = dict(T786="冻结 T786", ordinary="普通采样", focused="重点采样")
EVENT = dict(arrival="到达", collision="碰撞", timeout="超时", boundary="越界")
BANDS = ("5.204", "9.617", "12.565")
BASE = trial.fixed.ROOT


def relative(path):
    from os.path import relpath
    return relpath(path, trial.DOC)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def summarize():
    result, design = trial.read(trial.RESULT), trial.read(trial.DESIGN)
    cards = design["cards"]
    assert result["static"]["complete"] and len(cards) == 24
    dynamic = {row["task"]: row for row in result["dynamic"]}
    assert set(dynamic) == (set(cards) if result["static"]["gained"] else set())
    arms = result["static"]["arms"]
    services = []
    traces = {}
    train = []
    for name in trial.TRAIN + trial.EVAL + (trial.DYNAMIC if dynamic else []):
        run = trial.folder(name)
        progress = trial.read(run / "PROGRESS.json")
        audit = trial.read(run / "AUDIT.json")
        receipt = trial.read(run / "LOCAL_READBACK.json")
        trial.window.small.checked_members(run / "LOCAL_READBACK.json")
        assert progress["state"] == "COMPLETE" and audit["state"] == "AUDIT_PASS"
        assert progress["steps_recorded"] == audit["physics"]
        identities = [(progress["supervisor"], progress["startticks"])]
        identities.extend((w["pid"], w["startticks"]) for w in progress["workers"].values())
        assert all(trial.fixed.base.service.startticks(pid) != ticks for pid, ticks in identities)
        unit = subprocess.run(["systemctl","--user","is-active", trial.window.unit(name)], capture_output=True, text=True)
        assert unit.stdout.strip() == "inactive", unit.stdout
        events = Counter(json.loads(line)["action"] for line in (run / "CPU_EVENTS.jsonl").read_text().splitlines())
        services.append(dict(name=name, steps=audit["physics"], members=len(receipt["members"]),
                             bytes=receipt["bytes"], events=events, pid_startticks_gone=True,
                             unit=unit.stdout.strip(), audit=trial.pin(run / "AUDIT.json"),
                             readback=trial.pin(run / "LOCAL_READBACK.json")))
        if name in trial.TRAIN:
            train.append(dict(block=name, update=audit["update"], rows=audit["rows"]))
        if name in trial.EVAL:
            for i, r in enumerate(audit["rows"]):
                traces[r["arm"], r["task"]] = run / f"roll_{i}/ep_00/trace.npz"
    geometry = trial.read(OUT / "WALL_CONTACTS.json")
    geom = {(r["arm"], r["task"]):r for r in geometry["rows"]}
    summary = {}
    windows = {}
    for task, card in cards.items():
        base = card["baseline"]
        traces["T786", task] = BASE / base["source"]
        summary[task] = {}
        for arm in ARMS:
            row = base if arm == "T786" else arms[arm][task]
            event = row["outcome"]
            with np.load(traces[arm, task]) as z:
                d = np.linalg.norm(np.vstack((z["poses"][:, :2], z["last_pose"][None, :2])) - z["goal"], axis=1)
                comparable = []
                if arm == "T786":
                    for k in card["windows"]:
                        delta = -np.diff(d[k:k + 26:5])
                        assert len(delta) == 5 and np.mean(delta) < .074
                        comparable.append(dict(k=k, status="comparable", m_s=float(delta.mean()), sustained=False))
                else:
                    comparable = row["windows"]
                    for v in comparable:
                        if v["status"] == "comparable":
                            k = v["k"]
                            delta = -np.diff(d[k:k+26:5])
                            np.testing.assert_allclose(delta.mean(), v["m_s"], rtol=0, atol=1e-10)
                for v in comparable:
                    windows.setdefault((task, v["k"]), {})[arm] = v
                final_m = float(d[-1])
            if arm == "T786":
                contact = geom.get((arm, task), {})
                walls = contact.get("wall_ends", []) if event != "collision" or contact.get("names") else None
            else:
                walls = row["wall_ends"]
            summary[task][arm] = dict(outcome=event, steps=row["steps"], final_m=final_m, wall_ends=walls)
    assert len(windows) == 98 and all(set(v) == set(ARMS) for v in windows.values())
    common = [v for v in windows.values() if all(v[a]["status"] == "comparable" for a in ARMS)]
    metrics = {}
    for a in ARMS:
        rows = [v[a] for v in windows.values()]
        elig = [r for r in rows if r["status"] == "comparable"]
        common_rows = [v[a] for v in common]
        metrics[a] = dict(status=Counter(v["status"] for v in rows), sustained=sum(v["sustained"] for v in elig),
                          eligible=len(elig), common=len(common_rows),
                          common_sustained=sum(v["sustained"] for v in common_rows),
                          mean_common_m_s=float(np.mean([v["m_s"] for v in common_rows])) if common else None,
                          mean_eligible_m_s=float(np.mean([v["m_s"] for v in elig])) if elig else None)
    changed = []
    for task in cards:
        if len({summary[task][a]["outcome"] for a in ARMS}) > 1:
            changed.append(task)
    suff = dict(services=services, training=train, static=summary, windows=metrics, changed=changed,
                geometry_confirmed=sum(r["matches_native"] is True for r in geom.values()),
                geometry_disagreements=[(a,k) for (a,k),v in geom.items() if v["matches_native"] is False],
                dynamic=dynamic, dynamic_reference={k:v["dynamic"] for k,v in cards.items()})
    OUT.mkdir(exist_ok=True)
    write_json(OUT / "CHECKED_SUMMARY.json", suff)
    return suff, traces, common


def make_figure(summary, traces, common):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib import font_manager
    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font_manager.fontManager.addfont(font_path)
    font = font_manager.FontProperties(fname=font_path)
    plt.rcParams.update({"font.family":font.get_name(), "axes.spines.top":False, "axes.spines.right":False,
                         "axes.unicode_minus":False, "font.size":11})
    colors = ["#555d68", "#bb6c24", "#087b80"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.7), layout="constrained")
    ax = axes[0]
    for a, c in zip(ARMS, colors):
        speeds = np.sort([v[a]["m_s"] * 100 for v in common])
        if len(speeds):
            ax.step(speeds, np.arange(1, len(speeds)+1)/len(speeds), where="post", color=c, label=LABEL[a])
    ax.axvline(7.4, color="0.5", ls=":", label="登记阈值 7.4 cm/s")
    ax.set(xlabel="5 秒窗口内平均净接近速度（厘米/秒）", ylabel="窗口累计比例", ylim=(0,1.025),
           title=f"开阔段速度 · {len(common)} 个三方可比窗口")
    ax.legend(fontsize=9)
    ax = axes[1]
    for a, c in zip(ARMS, colors):
        with np.load(traces[a, "t502_field_sector4_offset3"]) as z:
            steps = z["counts"] if "counts" in z else z["native_counts"]
            t = np.r_[0, np.cumsum(steps)] * .002
            d = np.linalg.norm(np.vstack((z["poses"][:,:2], z["last_pose"][None,:2]))-z["goal"],axis=1)
            ax.plot(t,d,lw=1.6,label=f"{LABEL[a]}   {d[-1]:.2f} 米",color=c)
    ax.axhline(.2,ls=":",color="0.45")
    ax.set(xlabel="仿真时间（秒）", ylabel="距目标（米）", ylim=(0,None), title="12.565 米 · 扇区 4 全程")
    ax.legend(fontsize=9)
    for ax in axes: ax.grid(axis="y",alpha=.16)
    fig.savefig(OUT / "STATIC_COMPARISON.png",dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    data, traces, common = summarize()
    make_figure(data, traces, common)
