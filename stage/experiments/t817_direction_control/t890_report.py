"""Reconcile original static/dynamic pairs, ledger, local archives and safety gates."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import fcntl
import os
import subprocess
import json
import numpy as np
import t889_report as old
import t890_calibration as exp

base, fixed, read = exp.base, exp.fixed, exp.read
SCENES = old.SCENES
DISTANCE = old.DISTANCE
MODELS = ("T786", "continuous", "calibrated")
LABELS = dict(old.LABELS, T786="T786", continuous="T889 连续", calibrated="T890 校准")
OUT = fixed.RUNS / "t890_calibration_report"
DOC = base.DOC / "T890_CALIBRATION_RESULTS.md"


def record(run, i, job, row, roster):
    scene = job["environment"]
    item = old.measures(run, i, row, roster[job["task"]])
    ep = run / f"roll_{i}/ep_00"
    raw = np.fromfile(ep / "physics.f64", dtype="<f8").reshape(-1,9)
    with np.load(ep / "trace.npz") as z:
        flags = raw[-1,3:7].astype(bool)
        event = "boundary" if flags[3] else "collision" if flags[0] else "arrival" if flags[1] else "timeout"
        assert flags.any() and not raw[:-1,3:7].any() and event == row["outcome"]
        assert len(raw) == row["steps"] <= job["limit"]
        assert event != "timeout" or len(raw) == job["limit"]
        assert np.array_equal(z["actions"], np.clip(z["location"], -1, 1).astype("f4"))
        assert np.array_equal(z["location"], z["raw"]) and z["flags"].tolist() == flags.tolist()
        assert abs(item["final_m"] - row["final_m"]) < 1e-12
        assert event != "arrival" or item["final_m"] <= .2
        poses = np.vstack((z["poses"][0], raw[:,:3]))
        delta = z["goal"] - poses[:,:2]
        d = np.linalg.norm(delta, axis=1)
        assert abs(d[0] - float(DISTANCE[roster[job["task"]]["offset"]])) < .0006
        assert not np.any(d[:-1] <= .20)
        a = np.arctan2(delta[:,1],delta[:,0]) - poses[:,2]
        for key, dist in (("m",1.),("half_m",.5)):
            idx = np.flatnonzero(d <= dist)
            item["heading_at_"+key+"_deg"] = float(np.abs(np.rad2deg(np.arctan2(np.sin(a[idx[0]]),np.cos(a[idx[0]]))))) if len(idx) else None
        item.update(elapsed_s=len(raw)*.002, net_speed_cm_s=float((d[0]-d[-1])/(.002*len(raw))*100),
                    closest_step=int(d.argmin()), mean_drive=float(z["actions"][:,0].mean()),
                    mean_abs_steer=float(np.abs(z["actions"][:,1]).mean()),
                    distance_40s_m=float(d[20000]) if len(raw)>=20000 else None)
        if scene=="static":
            assert not raw[:,7:].any()
            item["window_counts"]=Counter(w["status"] for w in row["windows"])
            item["sustained"]=sum(w.get("sustained",False) for w in row["windows"])
        else:
            assert z["hits"].shape == (len(z["counts"]),48)
            assert int(z["hits"].any(1).sum()) == row["moving_hit_packets"]
    return item


def validate():
    design = read(exp.DESIGN)
    assert design["order"] == exp.NAMES and design["identity"]["calibration"] == exp.fit()
    base.leases.verify_inputs(design)
    base.window.small.checked_members(exp.REPORT / "LOCAL_READBACK.json")
    prior = read(exp.REPORT / "CHECKED_RESULTS.json")
    assert prior["status"]=="T889_AUDITED" and prior["missing"]==0
    assert prior["model_hashes"]["continuous"]==design["identity"]["parent"]
    table = prior["table"]
    roster = {r["id"]:r for r in read(base.ref.ROSTER)["rows"]}
    assert set(table)==set(roster)==set(design["cards"]) and len(table)==24
    for task,v in table.items():
        for scene in SCENES:
            del v[scene]["reset"]
            v[scene]["continuous"]["window_counts"] = Counter(v[scene]["continuous"].get("window_counts",{}))
    records=[]
    for name in exp.NAMES:
        with patch.object(old.trial, "folder", exp.folder):
            audit, stats = old.check_block(name, design)
        records.append(stats)
        assert len(audit["rows"])==6 and audit["update"] is None
        for i, (job, row) in enumerate(zip(design["blocks"][name], audit["rows"], strict=True)):
            key, scene = job["task"], job["environment"]
            assert row["policy"]==design["policy"] and row["seed"] is None
            assert all(job[k]==row[k] for k in ("task","arm","environment"))
            assert job["arm"]=="calibrated" and "calibrated" not in table[key][scene]
            table[key][scene]["calibrated"]=record(exp.folder(name),i,job,row,roster)
    assert all(set(r[s])==set(MODELS) for r in table.values() for s in SCENES)
    with patch.object(old,"MODELS",MODELS):
        summary=old.summarize(table)
    assert sum(s["steps"] for s in records)==sum(summary[s]["calibrated"]["steps"] for s in SCENES)<=2921200
    changes={}; comparisons={}
    for task,v in table.items():
        comparisons[task]=dict(static_dynamic=old.compare(v["static"]["calibrated"],v["dynamic"]["calibrated"]),
                                **{s:old.compare(v[s]["continuous"],v[s]["calibrated"]) for s in SCENES})
    for scene in SCENES:
        env=changes[scene]={}
        for arm in MODELS[:2]:
            before={k for k,v in table.items() if v[scene][arm]["outcome"]=="arrival"}
            after={k for k,v in table.items() if v[scene]["calibrated"]["outcome"]=="arrival"}
            transitions={k:[v[scene][arm]["outcome"],v[scene]["calibrated"]["outcome"]] for k,v in table.items()
                         if v[scene][arm]["outcome"]!=v[scene]["calibrated"]["outcome"]}
            env[arm]=dict(retained=sorted(before&after),gained=sorted(after-before),lost=sorted(before-after),
                          transitions=transitions, extra_collisions=summary[scene]["calibrated"]["collisions"]-summary[scene][arm]["collisions"])
        env["passed"]=bool(summary[scene]["calibrated"]["groups"][3]["arrival"] and
                           all(not env[m]["lost"] and env[m]["extra_collisions"]<=0 for m in MODELS[:2]))
    assert not subprocess.check_output(["systemctl","--user","list-units","--no-legend",
            "--state=active,activating,deactivating","stage-t890-*"],text=True).strip()
    return dict(status="T890_AUDITED", measured=48, missing=0, records=records, policy=design["policy"],
                calibration=design["identity"]["calibration"], table=table, comparisons=comparisons,
                changes=changes, summary=summary, steps=sum(s["steps"] for s in records),
                passed=all(x["passed"] for x in changes.values()), remote_readback=False)
def figures(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Rectangle, Circle
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    plt.rcParams.update({"font.family":font.get_name(), "axes.unicode_minus":False,
                         "text.color":"#193242","axes.labelcolor":"#334e5c",
                         "xtick.color":"#496370","ytick.color":"#496370",
                         "axes.spines.top":False,"axes.spines.right":False,
                         "axes.edgecolor":"#abbdc4","axes.grid":False})
    fills={"arrival":"#d2eee5","collision":"#fae0d8","timeout":"#e4eaf4","boundary":"#fae6b6"}
    fg={"arrival":"#00684d","collision":"#a43c20","timeout":"#385279","boundary":"#705011"}
    fig=plt.figure(figsize=(12.4,8.6),facecolor="white")
    fig.text(.048,.947,"T890    校准前后，哪些任务安全到达？",fontsize=18,weight="bold")
    fig.text(.048,.905,"每栏按扇区 0 至 7 排列，格内为原生终局。每行 24 项，同一环境内的三行逐项配对。",fontsize=11)
    ax=fig.add_axes([.038,.116,.932,.76])
    ax.set(xlim=(-3.4,25.25),ylim=(-.2,8.8))
    ax.axis("off")
    for off,dist in DISTANCE.items():
        x0=(off-1)*8.55
        ax.text(x0+3.98,8.35,dist+" 米",ha="center",va="center",size=13,weight="bold")
        for sector in range(8):
            x=x0+sector
            ax.text(x+.47,7.72,str(sector),ha="center",va="center",size=10,color="#54707c")
            task=f"t502_field_sector{sector}_offset{off}"
            for j,scene in enumerate(SCENES):
                for i,model in enumerate(MODELS):
                    y=6.52-j*3.84-i*1.09
                    cell=data["table"][task][scene][model]
                    event=cell["outcome"]
                    diff=event!=data["table"][task][scene]["T786"]["outcome"]
                    ax.add_patch(FancyBboxPatch((x,y),.93,.96,boxstyle="round,pad=0.003,rounding_size=0.07",
                          fc=fills[event],ec="#203948" if diff else "none",lw=1.45))
                    ax.text(x+.465,y+.48,LABELS[event],ha="center",va="center",size=9.4,color=fg[event])
    for j,scene in enumerate(SCENES):
        for i,model in enumerate(MODELS):
            y=6.52-j*3.84-i*1.09
            ax.text(-.28,y+.48,LABELS[model],ha="right",va="center",size=10)
        ax.text(-3.31,6.52-j*3.84-.61,LABELS[scene],va="center",weight="bold",size=12)
    ax.plot([-3.3,25],[4.02,4.02],lw=.8,color="#c9d5da")
    fig.text(.048,.077,"深色边框标出相对同环境冻结 T786 发生变化的终局。到达半径为 0.20 米。",fontsize=10)
    fig.text(.048,.044,"沿用原到达半径、时限和动态轨迹。两条基线复用已有独审原件，新方案只拟合开发数据。",fontsize=10,color="#54707c")
    fig.savefig(OUT/"PANEL.png",dpi=165)
    plt.close(fig)

    fig, axes = plt.subplots(2,4,figsize=(13.,6.7),facecolor="white")
    fig.subplots_adjust(left=.042, right=.977, top=.836, bottom=.116, hspace=.33,wspace=.18)
    fig.text(.04,.926,"12.565 米    同一起点的静态与动态轨迹",size=18,weight="bold")
    fig.text(.04,.878,"灰虚线为 T889 连续组静态，蓝色为 T890 静态，橙色虚线为 T890 动态。每图保留完整场界。",size=11)
    geometry=read(base.BASE/"training_geometry_inventory/main_result.json")
    for sector,ax in enumerate(axes.flat):
        row=data["table"][f"t502_field_sector{sector}_offset3"]
        ax.set_xlim(-7.5,7.5); ax.set_ylim(-7.5,7.5); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.spines[["right","top"]].set_visible(True)
        for obj in geometry["obstacles"].values():
            x,y=obj["position"][:2]; u,v=obj["size"][:2]
            geom=Rectangle((x-u,y-v),2*u,2*v) if obj["kind"]=="box" else Circle((x,y),u)
            geom.set(facecolor="#dce3e6",edgecolor="#bbc8cf",linewidth=.6)
            ax.add_patch(geom)
        labels=[]
        for scene,arm,color,ls,width in [("static","continuous","#677785",":",2.2),
                       ("static","calibrated","#00668d","-",2.1),("dynamic","calibrated","#db6326","--",1.4)]:
            item=row[scene][arm]
            path=fixed.ROOT/item["trace"]
            xy=np.fromfile(path.with_name("physics.f64"),dtype="<f8").reshape(-1,9)[:,:2]
            with np.load(path) as z:
                assert str(z["scene"])==geometry["identity"]["scene_sha256"]
                if arm=="continuous":
                    ax.scatter(*z["goal"],marker="*",s=80,c="#258454",zorder=8)
                    ax.scatter(*z["poses"][0,:2],marker="o",s=16,c="#1c3341",zorder=8)
            ax.plot(*np.vstack((xy[::25],xy[-1])).T,color=color,ls=ls,lw=width)
            if arm=="calibrated":
                labels.append(LABELS[item["outcome"]])
                ax.plot(*xy[-1],marker="x" if item["outcome"]=="collision" else "o",ms=4,c=color,mew=1.3)
        ax.set_title("扇区 "+str(sector)+"    "+" / ".join(labels),size=10,pad=5)
    fig.text(.04,.045,"黑点为起点，绿星为目标，叉号为碰撞。标题依次列出校准后静态和动态终局。底图仅示固定障碍。",size=10,color="#54707c")
    fig.savefig(OUT/"LONG_ROUTES.png",dpi=160)
    plt.close(fig)


def task_list(keys,table):
    groups=[]
    for offset,dist in DISTANCE.items():
        secs=sorted(str(table[k]["sector"]) for k in keys if table[k]["offset"]==offset)
        if secs:
            groups.append(dist+" 米扇区 "+"、".join(secs))
    return "，".join(groups) or "无"


def report(data):
    table, summary=data["table"],data["summary"]
    text=["# T890 · 用开发轨迹校准速度与转向后的全场验收","",
          "静态、动态各 24 项，三组各 8 项。每格按安全到达／碰撞／超时排列。到达半径仍为 0.20 米，时限、起点、移动柱运动与 T889 相同。","",
          "| 环境 | 策略 | 5.204 米 | 9.617 米 | 12.565 米 | 到达 | 到达率 | 越界／缺测 |",
          "|---|---|---|---|---|---:|---:|---:|"]
    for scene in SCENES:
        for arm in MODELS:
            s=summary[scene][arm]
            cells=["／".join(str(s["groups"][g][k]) for k in ("arrival","collision","timeout")) for g in DISTANCE]
            bound=sum(g["boundary"] for g in s["groups"].values())
            text.append("| "+" | ".join([LABELS[scene],LABELS[arm],*cells,str(s["arrivals"])+"/24",
                         f'{s["arrivals"]/24:.1%}',f'{bound}／0'])+" |")
    text+=["","**联合目标"+("已达到" if data["passed"] else "未达到")+"。** 要求静动各有长距到达，保住 T786 与 T889 连续组各自的原成功，且碰撞数均不增加。",
           "","![逐项结果](../../../runs/t817_direction_control/t890_calibration_report/PANEL.png)","",
           "## 原成功保留与碰撞变化","",
           "| 环境 | 比较基线 | 原成功保留 | 新增到达 | 丢失到达 | 碰撞变化 | 超时转碰撞 |",
           "|---|---|---:|---|---|---:|---|"]
    for scene in SCENES:
        for arm in MODELS[:2]:
            r=data["changes"][scene][arm]
            bad=[k for k,p in r["transitions"].items() if p==["timeout","collision"]]
            text.append(f'| {LABELS[scene]} | {LABELS[arm]} | {len(r["retained"])}/{summary[scene][arm]["arrivals"]} | {task_list(r["gained"],table)} | {task_list(r["lost"],table)} | {r["extra_collisions"]:+d} | {task_list(bad,table)} |')
    text+=["","T889 连续组 9.617 米扇区 0 的静态、动态均在第 38,299 步到达。动态在扇区 7 同时丢失相对 T786 的到达，所以该组动态净增为零。这里采用已审原件。","",
           "## 动态障碍暴露","",
           "| 组别 | 移动柱雷达命中任务 | 命中且到达 | 接触移动柱 | 静动位姿和终止标志逐步相同 |","|---|---:|---:|---:|---:|"]
    for offset,dist in list(DISTANCE.items())+[(0,"全场")]:
        keys=[k for k,v in table.items() if not offset or v["offset"]==offset]
        dyn=[table[k]["dynamic"]["calibrated"] for k in keys]
        exposed=[x for x in dyn if x["moving_hit_packets"]]
        same=sum(data["comparisons"][k]["static_dynamic"]["identical_pose_flags"] for k in keys)
        text.append(f'| {dist}{" 米" if offset else ""} | {len(exposed)}/{len(keys)} | {sum(x["outcome"]=="arrival" for x in exposed)} | {sum(x["moving_contact"] for x in dyn)} | {same}/{len(keys)} |')
    text+=["","动态场景中未观测到移动柱且与静态同轨的到达只能算完成该任务。雷达命中本身也不能证明策略主动避让。","",
           "## 末段对正","",
           "比较 T889 连续组与 T890 第一次进入距目标 1 米时的绝对方位误差，以及全程最近目标距离。未进入 1 米记作 —。只列短中距到达状态有变化的项。","",
           "| 环境 | 距离／扇区 | 终局 | 目标偏角（度） | 最近距（米） |","|---|---|---|---:|---:|"]
    for scene in SCENES:
        for k,v in sorted(table.items(),key=lambda x:(x[1]["offset"],x[1]["sector"])):
            a,b=(v[scene][arm] for arm in MODELS[1:])
            if v["offset"]==3 or (a["outcome"]=="arrival")== (b["outcome"]=="arrival"):
                continue
            def heading(x):
                value=x["heading_at_m_deg"]
                return "—" if value is None else f"{value:.1f}"
            text.append(f'| {LABELS[scene]} | {DISTANCE[v["offset"]]}／{v["sector"]} | {LABELS[a["outcome"]]} → {LABELS[b["outcome"]]} | {heading(a)} → {heading(b)} | {a["closest_m"]:.3f} → {b["closest_m"]:.3f} |')
    text+=["","## 长距逐扇区核对","",
           "箭头左为 T889 连续组，右为 T890。接触物和用时为 T890 的实测值。发生碰撞时的较高平均速度不代表路线可通过。","",
           "| 扇区 | 环境 | 终局 | 终距（米） | 用时（秒） | 净接近（厘米／秒） | 接触物 |","|---:|---|---|---:|---:|---:|---|"]
    for sector in range(8):
        v=table[f"t502_field_sector{sector}_offset3"]
        for scene in SCENES:
            a,b=(v[scene][arm] for arm in MODELS[1:])
            hit="、".join(x.replace("real_rect_obs_","矩形 ").replace("real_circle_obs_","圆柱 ") for x in b["contacts"]) or "无"
            text.append(f'| {sector} | {LABELS[scene]} | {LABELS[a["outcome"]]} → {LABELS[b["outcome"]]} | {a["final_m"]:.3f} → {b["final_m"]:.3f} | {b["elapsed_s"]:.3f} | {a["net_speed_cm_s"]:.2f} → {b["net_speed_cm_s"]:.2f} | {hit} |')
    w=data["calibration"]
    text+=["","![长距静动轨迹](../../../runs/t817_direction_control/t890_calibration_report/LONG_ROUTES.png)","",
           "## 实验范围与核验","",
           f'从连续采样两批 16 个开发片段的 {w["count"]:,} 个决策期拟合。速度模型为 {w["intercept"]:.5f} + {w["slope"]:.5f} × 驱动，转向到曲率的过原点斜率为 {w["gain"]:.5f}。输出层用到的驱动参考值为 {w["cruise"]:.5f}。本次未新增 PPO 更新，采用了显式运动学先验。两处残差共同生效，无法由这轮对比拆分两者的独立效应。固定面板已曝光，不能据此推断新场景泛化或跨种子稳定性。',"",
           f'初次资源准入等待超时，未登记任务或发出物理步。资源满足后按原设计执行。8 批共 {data["steps"]:,}／2,921,200 步，48 项全部独审。重建动作、起点、动态轨迹与终局。已确认服务及登记进程退出，原件按 SHA-256 本地读回，远端读回待补。',"",
           "[协议](T890_CALIBRATION_PROTOCOL.md) · [参数与依赖](T890_CALIBRATION_DESIGN.json) · [逐项审计汇总](../../../runs/t817_direction_control/t890_calibration_report/CHECKED_RESULTS.json) · [T889 原报告](T889_HORIZON_RESULTS.md)","",
           "| 批次 | 物理步 | 独审 | 逐件读回 |","|---|---:|---|---|"]
    for r in data["records"]:
        path="../../../runs/t817_direction_control/memory_weighted_fork/"+r["name"]
        text.append(f'| {r["name"]} | {r["steps"]:,} | [通过]({path}/AUDIT.json) | [{r["files"]} 件]({path}/LOCAL_READBACK.json) |')
    DOC.write_text("\n".join(text)+"\n")


def main():
    with (fixed.RUNS/".stage_writer.lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert os.sched_getaffinity(0)<=base.leases.resource_sample()[0]
        data=validate()
        OUT.mkdir(exist_ok=True)
        base.write(OUT/"CHECKED_RESULTS.json", data)
        figures(data)
        report(data)
        files=[DOC,Path(__file__).resolve(),exp.ENTRY,exp.PROTOCOL,exp.DESIGN,OUT/"CHECKED_RESULTS.json",
               OUT/"PANEL.png",OUT/"LONG_ROUTES.png",exp.REPORT/"LOCAL_READBACK.json",base.BASE/"training_geometry_inventory/main_result.json"]
        files.extend(fixed.ROOT/r["index"] for r in data["records"])
        members=[dict(path=base.pin(p),bytes=p.stat().st_size,sha256=fixed.sha(p)) for p in files]
        base.write(OUT/"LOCAL_READBACK.json",dict(state="LOCAL_SHA256_READBACK_PASS",members=members,
                   bytes=sum(m["bytes"] for m in members),remote_readback=False))
        base.window.small.checked_members(OUT/"LOCAL_READBACK.json")
        print(json.dumps(dict(steps=data["steps"],changes=data["changes"],passed=data["passed"]),ensure_ascii=False))


if __name__=="__main__":
    main()
