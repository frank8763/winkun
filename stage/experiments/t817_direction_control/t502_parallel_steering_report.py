"""Read the existing T502 archives and check each paired block before reporting."""
from collections import Counter
from pathlib import Path
from os.path import relpath
import json
import subprocess

import numpy as np
import t502_parallel_steering_geometry as geo

trial = geo.trial
old = trial.old
fixed = trial.fixed
OUT = trial.OUT
DOC = trial.DOC
MODELS = ("T786","focused","restored")
SCENES = ("static","dynamic")
OUTCOMES = ("arrival","collision","timeout","boundary")
LABEL = dict(T786="冻结 T786", focused="重点采样", restored="恢复原转向", static="静态", dynamic="动态",
             arrival="到达", collision="碰撞", timeout="超时", boundary="越界")
FOCUS = old.window.FOCUS[0]
BANDS = ("5.204","9.617","12.565")
read = trial.read


def link(path):
    return relpath(path, DOC)


def measure(path, goal):
    geom = np.fromfile(path, dtype="<f8").reshape(-1,9)[:,:3]
    offsets = goal - geom[:,:2]
    d = np.linalg.norm(offsets, axis=1)
    first = np.flatnonzero(d <= .5)
    k = int(np.argmin(d))
    def bearing(i):
        delta = np.arctan2(offsets[i,1],offsets[i,0]) - geom[i,2]
        return float(np.rad2deg(np.arctan2(np.sin(delta),np.cos(delta))))
    return dict(closest_step=k+1, closest_m=float(d[k]), closest_heading_deg=bearing(k),
                first_half_m_step=int(first[0])+1 if len(first) else None,
                first_half_m_heading_deg=bearing(first[0]) if len(first) else None)


def build():
    cfg = read(geo.recovery)
    cards = cfg["cards"]
    table = {task:{s:{} for s in SCENES} for task in cards}
    audits = []
    baseline = old.window
    for block in baseline.BLOCKS:
        directory = baseline.folder(block)
        if not (directory / "AUDIT.json").exists():
            directory = directory.with_name(directory.name + "_recovery")
        receipt = directory/"LOCAL_READBACK.json"
        baseline.small.checked_members(receipt)
        audit = read(directory/"AUDIT.json")
        for i,row in enumerate(audit["rows"]):
            task = row["id"]
            table[task]["dynamic"]["T786"] = dict(row,
                trace=old.pin(directory/f"episode_{i:02d}.npz"), physics=old.pin(directory/f"PHYSICS_{i:02d}.f64"))
    for task,card in cards.items():
        row=card["baseline"]
        assert fixed.sha(fixed.ROOT/row["source"]) == row["sha256"]
        table[task]["static"]["T786"] = dict(row,trace=row["source"])
    for name in old.EVAL:
        directory=old.folder(name)
        baseline.small.checked_members(directory/"LOCAL_READBACK.json")
        for idx,row in enumerate(read(directory/"AUDIT.json")["rows"]):
            if row["arm"] == "focused":
                ep=directory/f"roll_{idx}/ep_00"
                table[row["task"]]["static"]["focused"]=dict(row, trace=old.pin(ep/"trace.npz"),physics=old.pin(ep/"physics.f64"))
    for block in [geo.replacement,*trial.BLOCKS[1:]]:
        directory=trial.BASE/block
        receipt=directory/"LOCAL_READBACK.json"
        baseline.small.checked_members(receipt)
        progress=read(directory/"PROGRESS.json")
        audit=read(directory/"AUDIT.json")
        assert progress["state"] == "COMPLETE" and audit["state"] == "AUDIT_PASS"
        assert progress["steps_recorded"] == audit["physics"] and len(audit["rows"]) == 6
        assert subprocess.run(["systemctl","--user","is-active",baseline.unit(block)],
                              text=True,capture_output=True).stdout.strip() == "inactive"
        pairs=[(progress["supervisor"], progress["startticks"])]
        pairs += [(v["pid"],v["startticks"]) for v in progress["workers"].values()]
        assert all(fixed.base.service.startticks(pid) != ticks for pid,ticks in pairs)
        index=read(receipt)
        audits.append(dict(name=block,steps=audit["physics"],members=len(index["members"]),bytes=index["bytes"],
                           audit=old.pin(directory/"AUDIT.json"),readback=old.pin(receipt),
                           cpu_events=Counter(json.loads(line)["action"] for line in (directory/"CPU_EVENTS.jsonl").read_text().splitlines())))
        for r in audit["rows"]:
            target=table[r["task"]][r["scene"]]
            assert r["arm"] not in target and r["policy"] == cfg[r["arm"]]
            ep=directory/f"roll_{r['slot']}/ep_00"
            target[r["arm"]]=dict(r,trace=old.pin(ep/"trace.npz"),physics=old.pin(ep/"physics.f64"))
    counts,delta={},{}
    for scene in SCENES:
        counts[scene]={}
        for arm in MODELS:
            groups=[]
            for offset in (1,2,3):
                rows=[a[scene][arm] for k,a in table.items() if cards[k]["job"]["sector_offset"]==offset]
                assert len(rows)==8 and all(r["outcome"] in OUTCOMES for r in rows)
                groups.append(dict(Counter(r["outcome"] for r in rows)))
            counts[scene][arm]=groups
        for arm,ref in (("focused","T786"),("restored","T786"),("restored","focused")):
            changed=[k for k,v in table.items() if v[scene][ref]["outcome"] != v[scene][arm]["outcome"]]
            delta[scene,arm,ref]=dict(changed=changed,
                gained=[k for k in changed if table[k][scene][arm]["outcome"]=="arrival"],
                lost=[k for k in changed if table[k][scene][ref]["outcome"]=="arrival"])
    goal=np.asarray(cards[FOCUS]["reset"]["goal_xy"])
    detail={}
    for scene in SCENES:
        for arm,row in table[FOCUS][scene].items():
            if arm != "T786": detail[scene,arm]=measure(fixed.ROOT/row["physics"],goal)
    ordinary_dir=old.folder(old.EVAL[5])/"roll_0/ep_00"
    ordinary=measure(ordinary_dir/"physics.f64",goal)
    with np.load(ordinary_dir/"trace.npz") as o, np.load(fixed.ROOT/table[FOCUS]["static"]["focused"]["trace"]) as f:
        n=min(len(o["actions"]),len(f["actions"]))
        first={name:int(np.flatnonzero(np.any(o[name][:n]!=f[name][:n],axis=1))[0])*100 for name in ("actions","poses")}
        first["lidar"]=int(np.flatnonzero(np.any(o["states"][:n,:48]!=f["states"][:n,:48],axis=1))[0])*100
    a=np.fromfile(ordinary_dir/"physics.f64",dtype="<f8").reshape(-1,9)
    b=np.fromfile(fixed.ROOT/table[FOCUS]["static"]["focused"]["physics"],dtype="<f8").reshape(-1,9)
    n=min(len(a),len(b))
    first["native_pose"]=int(np.flatnonzero(np.any(a[:n,:3]!=b[:n,:3],axis=1))[0])+1
    mid = old.window.FOCUS[1]
    target = np.asarray(cards[mid]["reset"]["goal_xy"])
    mid_pair = {}
    paths = {}
    for scene in SCENES:
        row = table[mid][scene]["restored"]
        mid_pair[scene] = measure(fixed.ROOT/row["physics"], target)
        paths[scene] = (fixed.ROOT/row["trace"], fixed.ROOT/row["physics"])
    with np.load(paths["static"][0]) as a, np.load(paths["dynamic"][0]) as b:
        n = min(len(a["actions"]), len(b["actions"]))
        def first_changed(v,w):
            changed = np.flatnonzero((v != w).any(axis=1))
            return int(changed[0]) if len(changed) else None
        k = first_changed(a["states"][:n], b["states"][:n])
        mid_pair["first_packet_step"] = k*100
        mid_pair["packet_columns"] = np.flatnonzero(a["states"][k] != b["states"][k]).tolist()
        mid_pair["first_command_step"] = first_changed(a["actions"][:n], b["actions"][:n])*100
        mid_pair["first_current_scan_step"] = first_changed(a["states"][:n,:48], b["states"][:n,:48])*100
    a,b = (np.fromfile(paths[s][1],dtype="<f8").reshape(-1,9) for s in SCENES)
    n = min(len(a),len(b))
    mid_pair["first_native_pose_step"] = first_changed(a[:n,:3], b[:n,:3])+1
    gates={}
    for s in SCENES:
        gates[s]=dict(kept=not delta[s,"restored","T786"]["lost"],
                      collisions_ok=sum(g.get("collision",0) for g in counts[s]["restored"])<=
                                    sum(g.get("collision",0) for g in counts[s]["T786"]))
    passed=all(v["kept"] and v["collisions_ok"] for v in gates.values()) and any(delta[s,"restored","T786"]["gained"] for s in SCENES)
    return dict(table=table,counts=counts,changes={"_".join(k):v for k,v in delta.items()},gate=gates,passed=passed,
                focus={"_".join(k):v for k,v in detail.items()},ordinary=ordinary,first_difference=first,sector7_medium=mid_pair,audits=audits)


def plot(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    p="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    fm.fontManager.addfont(p)
    plt.rcParams.update({"font.family":fm.FontProperties(fname=p).get_name(),"axes.unicode_minus":False,
                         "font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    table=data["table"][FOCUS]
    fig,axes=plt.subplots(1,2,figsize=(10,4.6),layout="constrained",sharey=True)
    colors=["#45505c","#c66520","#00766c"]
    for scene,axis in zip(SCENES,axes):
        axis.axhspan(0,20,color="#dfeee6",alpha=.75)
        for color,arm,style in zip(colors,MODELS,("-","--","-.")):
            r=table[scene][arm]
            with np.load(fixed.ROOT/r["trace"]) as z:
                goal=z["goal"]
                if arm=="T786" and scene=="static":
                    xy=np.vstack([z["poses"][:,:2],z["last_pose"][None,:2]])
                    telem=z["counts"] if "counts" in z else z["native_counts"]
                    ts=np.r_[0,np.cumsum(telem)]*.002
                else:
                    historical=arm=="T786"
                    log=np.fromfile(fixed.ROOT/r["physics"],dtype="<f8").reshape(-1,10 if historical else 9)
                    xy=log[:,4:6] if historical else log[:,:2]
                    ts=np.arange(1,len(xy)+1)*.002
                dist=np.linalg.norm(xy-goal,axis=1)*100
                mask=(ts>=29)&(ts<=36)
                xi,yi=ts[mask],dist[mask]
                pick=np.unique(np.r_[np.arange(0,len(xi),1 if arm=="T786" and scene=="static" else 8),len(xi)-1])
                axis.plot(xi[pick],yi[pick],linestyle=style,color=color,label=LABEL[arm])
                idx=np.argmin(yi)
                axis.scatter(xi[idx],yi[idx],s=20,color=color,zorder=5)
        axis.axhline(20,linewidth=1,ls=":",color="#24452d")
        axis.set(xlim=(29,36),ylim=(17,62),xlabel="仿真时间（秒）",title=LABEL[scene])
        axis.grid(axis="y",alpha=.15)
    axes[0].set_ylabel("距目标中心（厘米）")
    axes[1].legend(frameon=False)
    fig.suptitle("5.204 米 · 扇区 5 首次接近目标",fontsize=15)
    fig.savefig(OUT/"SECTOR5_APPROACH.png",dpi=180)
    plt.close(fig)


def render(data):
    lines=["# T502 静态和动态同批转向复验","",
           "复用原 T786 动静全场及重点组静态原件。新跑重点组动态 24 项、恢复原转向模型静态及动态各 24 项。每个条件均从原正常起点开始。候选沿用重点组驱动适配层，转向适配层换回 T786，零训练更新。","",
           "| 环境 | 冻结策略 | 5.204 米 | 9.617 米 | 12.565 米 | 越界／工程缺测 |",
           "|---|---|---:|---:|---:|---:|"]
    for s in SCENES:
        for a in MODELS:
            groups=data["counts"][s][a]
            cells=["／".join(str(g.get(e,0)) for e in OUTCOMES[:3]) for g in groups]
            lines.append("| "+" | ".join([LABEL[s],LABEL[a],*cells,f"{sum(g.get('boundary',0) for g in groups)}／0"])+" |")
    lines+=["","每个距离固定 8 项，表内依次为安全到达、碰撞、超时。转向复验的预登记联合标准"+("通过。" if data["passed"] else "未通过。"),"",
            "## 重点组短距退化的位置",""]
    m=data["focus"]["static_focused"];o=data["ordinary"];f=data["first_difference"]
    lines += [f"静态扇区 5 从同一初态出发，普通和重点两组的执行命令在第 {f['actions']} 步分开，原生位姿从第 {f['native_pose']} 步分开，首个观测到的雷达差异在第 {f['lidar']} 步。进入半米范围时航向与目标方向的夹角分别为 {o['first_half_m_heading_deg']:.1f}°、{m['first_half_m_heading_deg']:.1f}°。普通组在第 {o['closest_step']:,} 步到达。重点组在第 {m['closest_step']:,} 步最近，距目标 {m['closest_m']*100:.2f} 厘米，超出登记到达半径 {(m['closest_m']-.2)*1000:.2f} 毫米，此刻目标相对车头方位 {m['closest_heading_deg']:.1f}°。此后无碰撞超时，终距 2.580 米。","",
              "上轮等步训练中，普通组采到 6 次安全终局，重点组 2 次。重点组新增的开阔和墙端起点各两个采样段均在 20,000 步预算处截断。两组各有 1 次训练碰撞。这表明两组的成功终局反馈数量不同；只有一套配对训练随机流，尚不能由此确定训练退化的唯一成因。上轮采样对照使用普通 PPO，损失函数未引入安全乘子。","",
              "| 扇区 5 短距 | 环境 | 终局 | 最近距离（厘米） | 最近原生步 | 进入半米时目标偏角 |",
              "|---|---|---|---:|---:|---:|"]
    for s in SCENES:
        for a in ("focused","restored"):
            r=data["focus"][s+"_"+a]
            lines.append(f"| {LABEL[a]} | {LABEL[s]} | {LABEL[data['table'][FOCUS][s][a]['outcome']]} | {r['closest_m']*100:.3f} | {r['closest_step']:,} | {r['first_half_m_heading_deg']:.1f}° |")
    lines+=["",f"![扇区 5 两个场景首次接近目标的目标余距]({link(OUT/'SECTOR5_APPROACH.png')})","",
            "## 按同一任务配对","",
            "| 扇区 | 距离（米） | 静态 T786／重点／恢复原转向 | 动态 T786／重点／恢复原转向 |",
            "|---:|---:|---|---|"]
    for k,v in data["table"].items():
        sector=k.split("sector")[1].split("_")[0]
        distance=BANDS[int(k.split("offset")[1])-1]
        cells=["／".join(LABEL[v[s][a]["outcome"]] for a in MODELS) for s in SCENES]
        lines.append(f"| {sector} | {distance} | {cells[0]} | {cells[1]} |")
    m=data["sector7_medium"]
    lines += ["","## 扇区 7 的中距静动分歧","",
              f"恢复原转向模型在两个环境使用同一初态和权重。第 {m['first_packet_step']:,} 步，策略输入列 {', '.join(map(str,m['packet_columns']))}（从零计）首次变化，同一步两个策略命令分开。车体位姿从第 {m['first_native_pose_step']:,} 步分开，当前帧 48 束雷达从第 {m['first_current_scan_step']:,} 步出现数值差异。动态回合中共有 {data['table'][old.window.FOCUS[1]]['dynamic']['restored']['moving_hit_packets']} 次策略决策观测到移动柱。",
              f"进入半米范围时，静态的目标方位偏差为 {m['static']['first_half_m_heading_deg']:.1f}°，动态为 {m['dynamic']['first_half_m_heading_deg']:.1f}°。静态第 {m['static']['closest_step']:,} 步到达；动态第 {m['dynamic']['closest_step']:,} 步最近，剩 {m['dynamic']['closest_m']*100:.2f} 厘米，随后超时。"]
    lines+=["","动态沿用逐项锁定的单周期 ±0.25 米、其余周期 ±0.45 米及原 12 秒周期。"]
    for a in MODELS:
        exposed=sum((r["dynamic"][a].get("moving_hit_packets",r["dynamic"][a].get("policy_packets_with_hit",0))>0) for r in data["table"].values())
        lines.append(f"{LABEL[a]}有 {exposed}/24 项在执行策略的雷达观测中实际命中移动圆柱。")
    lines.extend(["","## 全表保留与变化",""])
    for scene in SCENES:
        for arm in ("focused","restored"):
            changes=data["changes"][scene+"_"+arm+"_T786"]
            denominator=sum(v[scene]["T786"]["outcome"]=="arrival" for v in data["table"].values())
            compact=lambda k: f"扇区 {k.split('sector')[1].split('_')[0]}、{BANDS[int(k.split('offset')[1])-1]} 米"
            gains="；".join(compact(k) for k in changes["gained"]) or "无"
            losses="；".join(compact(k) for k in changes["lost"]) or "无"
            lines.append(f"- {LABEL[scene]}{LABEL[arm]}相对同环境 T786 保留原到达 {denominator-len(changes['lost'])}/{denominator}。新增到达 {gains}。丢失到达 {losses}。")
    walls={a:sum(bool(v["static"][a]["wall_ends"]) for v in data["table"].values())
           for a in ("focused","restored")}
    lines+=["",f"静态墙端碰撞按原固定矩形长短轴及距端面 0.50 米定义，重点组 {walls['focused']}/24，恢复原转向组 {walls['restored']}/24。"]
    lines+=["","## 独审与原件","",
            f"12 批合计 {sum(b['steps'] for b in data['audits']):,} 个新增物理步。各批独立重放完整命令，逐步核验终局、运动圆柱轨迹与命中束。首次入口在批名检查时停止；首次服务因几何模块导入路径缺失在放行前停止，正式尝试与物理步均为零。修正导入后按原物理预算执行。各批登记服务、PID 及启动时钟均已退出。已完成本地读回，远端读回待补。","",
            "| 批次 | 物理步 | 独审 | 本地原件索引 |","|---|---:|---|---|"]
    for i,r in enumerate(data["audits"]):
        lines.append(f"| {i+1} | {r['steps']:,} | [记录]({link(fixed.ROOT/r['audit'])}) | [{r['members']} 件]({link(fixed.ROOT/r['readback'])}) |")
    lines+=["",f"[登记协议]({link(trial.PROTOCOL)}) · [逐项原件路径及统计]({link(OUT/'PAIRED_RESULTS.json')})"]
    (DOC/"T502_PARALLEL_STEERING_RESULTS.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    result=build()
    (OUT/"PAIRED_RESULTS.json").write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    plot(result)
    render(result)
