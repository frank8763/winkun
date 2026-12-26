"""Full-panel readback for T891, including a raw dynamic-exposure check."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import fcntl
import json
import os
import subprocess
import numpy as np

import t890_report as prev
import t891_lidar as exp

base, fixed, read = exp.base, exp.fixed, exp.read
old = prev.old
SCENES, DISTANCE = prev.SCENES, prev.DISTANCE
MODELS = (*prev.MODELS, "lidar")
LABELS = dict(prev.LABELS, lidar="T891 雷达")
OUT = fixed.RUNS / "t891_lidar_report"
DOC = base.DOC / "T891_LIDAR_RESULTS.md"
ROOT = "../../../runs/t817_direction_control"
ROSTER = {r["id"]:r for r in read(base.ref.ROSTER)["rows"]}


def raw(row):
    return np.fromfile((fixed.ROOT/row["trace"]).with_name("physics.f64"),dtype="<f8").reshape(-1,9)


def extra(row, task, scene):
    path=fixed.ROOT/row["trace"]
    data=raw(row)
    with np.load(path) as z:
        assert len(data)==int(z["counts"].sum())
        row["decisions"]=len(z["counts"])
        row["early_drive"]=float(z["actions"][0,0])
        row["early_turn"]=float(z["actions"][0,1])
        if scene=="dynamic":
            hits=np.flatnonzero(z["hits"].any(axis=1))
            row["first_hit_step"]=100*int(hits[0]) if len(hits) else None
            row["last_hit_step"]=100*int(hits[-1]) if len(hits) else None
            center=np.vstack((ROSTER[task]["origin_xy"],data[:,7:9]))
            positions=np.vstack((z["poses"][0,:2],data[:,:2]))
            d=np.linalg.norm(positions-center,axis=1)
            row["closest_center_step"]=int(d.argmin())
            row["closest_center_m"]=float(d.min())
            row["moving_contact"]=ROSTER[task]["moving_geom"] in row["contacts"]


def validate():
    design=read(exp.DESIGN)
    assert design["order"]==exp.NAMES and design["identity"]["calibration"]==exp.fit()
    base.leases.verify_inputs(design)
    prior=prev.validate()
    assert prior["status"]=="T890_AUDITED" and prior["policy"]==design["identity"]["calibrated_policy"]
    assert json.loads(json.dumps(prior,allow_nan=False))==read(exp.REPORT/"CHECKED_RESULTS.json")
    table=prior["table"]; records=[]
    assert len(table)==24 and set(table)==set(ROSTER)
    for index,name in enumerate(exp.NAMES):
        with patch.object(old.trial,"folder",exp.folder):
            audit,stats=old.check_block(name,design)
        records.append(stats)
        assert len(audit["rows"])==6 and audit["update"] is None
        parent=read(exp.PARENT_DESIGN)
        for i,(job,row) in enumerate(zip(design["blocks"][name],audit["rows"],strict=True)):
            task,scene=job["task"],job["environment"]
            assert row["policy"]==design["policy"] and row["seed"] is None
            assert job==dict(parent["blocks"][parent["order"][index]][i],arm="lidar")
            assert all(job[k]==row[k] for k in ("task","arm","environment"))
            assert "lidar" not in table[task][scene]
            item=prev.record(exp.folder(name),i,job,row,ROSTER)
            extra(item,task,scene)
            table[task][scene]["lidar"]=item
    assert all(set(v[s])==set(MODELS) for v in table.values() for s in SCENES)
    with patch.object(old,"MODELS",MODELS):
        summary=old.summarize(table)
    steps=sum(r["steps"] for r in records)
    assert steps==sum(summary[s]["lidar"]["steps"] for s in SCENES)<=2921200
    changes={}; comparisons={}
    for task,v in table.items():
        comparisons[task]=dict(static_dynamic=old.compare(v["static"]["lidar"],v["dynamic"]["lidar"]),
                               **{s:old.compare(v[s]["calibrated"],v[s]["lidar"]) for s in SCENES})
        for scene in SCENES:
            with np.load(fixed.ROOT/v[scene]["calibrated"]["trace"]) as z:
                assert v[scene]["lidar"]["early_drive"]==float(z["actions"][0,0])
    for scene in SCENES:
        env=changes[scene]={}
        for arm in MODELS[:-1]:
            before={k for k,v in table.items() if v[scene][arm]["outcome"]=="arrival"}
            after={k for k,v in table.items() if v[scene]["lidar"]["outcome"]=="arrival"}
            transitions={k:[v[scene][arm]["outcome"],v[scene]["lidar"]["outcome"]] for k,v in table.items()
                         if v[scene][arm]["outcome"]!=v[scene]["lidar"]["outcome"]}
            env[arm]=dict(retained=sorted(before&after),gained=sorted(after-before),lost=sorted(before-after),
                          transitions=transitions,extra_collisions=summary[scene]["lidar"]["collisions"]-summary[scene][arm]["collisions"])
        env["passed"]=bool(summary[scene]["lidar"]["groups"][3]["arrival"] and not env["calibrated"]["lost"]
                           and summary[scene]["lidar"]["collisions"]<=summary[scene]["T786"]["collisions"]==10)
    assert not subprocess.check_output(["systemctl","--user","list-units","--no-legend",
            "--state=active,activating,deactivating","stage-t89[01]-*"],text=True).strip()
    return dict(status="T891_AUDITED",measured=48,missing=0,records=records,policy=design["policy"],
                table=table,comparisons=comparisons,changes=changes,summary=summary,steps=steps,
                previous_steps=prior["steps"],passed=all(x["passed"] for x in changes.values()),remote_readback=False)


def figures(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle, FancyBboxPatch
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    plt.rcParams.update({"font.family":font.get_name(),"axes.unicode_minus":False,
        "text.color":"#163141","axes.labelcolor":"#324e60","xtick.color":"#506579",
        "ytick.color":"#506579","axes.edgecolor":"#b7c9d0","axes.spines.top":False,"axes.spines.right":False})
    table=data["table"]
    fills={"arrival":"#d1f0e4","collision":"#fbe2d8","timeout":"#e4eaf4","boundary":"#f7e3b7"}
    fg={"arrival":"#00664c","collision":"#9d3d23","timeout":"#385279","boundary":"#705011"}
    fig=plt.figure(figsize=(13.4,7.6),facecolor="white")
    fig.text(.044,.935,"T502 全场   |   从连续采样、末段校准到雷达转向",fontsize=18,weight="bold")
    fig.text(.044,.885,"每行固定 24 个正常起点任务。各距离从左至右为扇区 0–7，深框标出 T891 相对 T890 的终局变化。",size=11)
    ax=fig.add_axes([.026,.112,.955,.745])
    ax.set(xlim=(-3.6,27),ylim=(-.05,10.45)); ax.axis("off")
    for off,dist in DISTANCE.items():
        x0=(off-1)*8.48
        ax.text(x0+3.98,10,dist+" 米",ha="center",va="center",size=13,weight="bold")
        for sector in range(8):
            x=x0+sector
            ax.text(x+.46,9.39,str(sector),ha="center",va="center",size=9,color="#54707c")
            v=table[f"t502_field_sector{sector}_offset{off}"]
            for j,scene in enumerate(SCENES):
                for i,arm in enumerate(MODELS):
                    y=8.23-j*4.62-i*1.02
                    event=v[scene][arm]["outcome"]
                    diff=arm=="lidar" and event!=v[scene]["calibrated"]["outcome"]
                    ax.add_patch(FancyBboxPatch((x,y),.925,.895,boxstyle="round,pad=0.002,rounding_size=0.07",
                        fc=fills[event],ec="#274052" if diff else "none",lw=1.4))
                    ax.text(x+.462,y+.448,LABELS[event],ha="center",va="center",size=9,color=fg[event])
    ax.text(25.96,9.72,"到达",ha="center",size=11,weight="bold")
    for j,scene in enumerate(SCENES):
        for i,arm in enumerate(MODELS):
            y=8.23-j*4.62-i*1.02
            ax.text(-.25,y+.45,LABELS[arm],ha="right",va="center",size=10,weight="bold" if i==3 else "normal")
            ax.text(25.96,y+.45,str(data["summary"][scene][arm]["arrivals"])+"/24",ha="center",va="center",size=10,weight="bold" if i==3 else "normal")
        ax.text(-3.45,7.15-j*4.62,LABELS[scene],size=12,weight="bold",va="center")
    ax.plot([-3.4,26.68],[4.81,4.81],lw=.85,color="#c9d5da")
    fig.text(.044,.075,"动态场景使用单移动圆柱。同一任务的静态和动态各计一次，静动均到达也只对应一个起点。",size=10)
    fig.text(.044,.036,"安全到达半径 0.20 米。所有模型使用原距离组时限，全部工程缺测为零。",size=10,color="#54707c")
    fig.savefig(OUT/"PANEL.png",dpi=155)
    plt.close(fig)
    geometry=read(base.BASE/"training_geometry_inventory/main_result.json")
    def background(ax,k):
        for name,obj in geometry["obstacles"].items():
            x,y=obj["position"][:2];u,v=obj["size"][:2]
            if name==ROSTER[k]["moving_geom"]:
                continue
            patch=Rectangle((x-u,y-v),2*u,2*v) if obj["kind"]=="box" else Circle((x,y),u)
            patch.set(facecolor="#dce4e7",edgecolor="#b8c8cd",linewidth=.6);ax.add_patch(patch)
        v=table[k]
        a=raw(v["dynamic"]["lidar"])
        c=a[:,7:9]
        endpoints=np.array([c[np.argmin(c[:,1])],c[np.argmax(c[:,1])]])
        ax.plot(*endpoints.T,color="#925eb7",lw=1.5)
        for center in endpoints:
            ax.add_patch(Circle(center,ROSTER[k]["radius_m"],fc="#e8d8f3",ec="#8862aa",alpha=.77,lw=.7))
        with np.load(fixed.ROOT/v["dynamic"]["lidar"]["trace"]) as z:
            assert str(z["scene"])==geometry["identity"]["scene_sha256"]
            ax.scatter(*z["goal"],marker="*",s=91,c="#26805a",zorder=8)
            ax.scatter(*z["poses"][0,:2],s=20,c="#162f41",zorder=8)
        ax.set(xlim=(-7.5,7.5),ylim=(-7.5,7.5),aspect="equal")
        ax.spines[["right","top"]].set_visible(True)
    def routes(ax,k):
        v=table[k]
        background(ax,k)
        for scene,arm,color,ls,width in [("static","calibrated","#73818c",":",2.4),
                          ("static","lidar","#00668d","-",2.25),("dynamic","lidar","#dd5920","--",1.45)]:
            item=v[scene][arm];xy=raw(item)[:,:2]
            ax.plot(*np.vstack((xy[::20],xy[-1])).T,color=color,lw=width,ls=ls)
            if item["outcome"]!="arrival":
                ax.plot(*xy[-1],marker="x" if item["outcome"]=="collision" else "s",ms=5,c=color,mew=1.4)
    fig,axes=plt.subplots(2,4,figsize=(13.2,7.4),facecolor="white")
    fig.subplots_adjust(left=.038,right=.971,top=.82,bottom=.11,hspace=.30,wspace=.14)
    fig.text(.04,.928,"12.565 米   |   八个扇区逐项对照",size=18,weight="bold")
    fig.text(.04,.871,"灰点线为 T890 静态，蓝实线为 T891 静态，橙虚线为 T891 动态。各图标题依次为 T891 静态、动态终局。",size=11)
    for i,ax in enumerate(axes.flat):
        k=f"t502_field_sector{i}_offset3";v=table[k]
        routes(ax,k);ax.set_xticks([]);ax.set_yticks([])
        ax.set_title(f"扇区 {i}    "+" / ".join(LABELS[v[s]["lidar"]["outcome"]] for s in SCENES),size=11,pad=5)
    fig.text(.04,.04,"黑点为起点，绿星为目标，紫色标出移动柱的两端位置。叉号为碰撞，方块为超时。轨迹和标记均来自实测。",size=10,color="#54707c")
    fig.savefig(OUT/"LONG_ROUTES.png",dpi=150)
    plt.close(fig)
    k="t502_field_sector5_offset3"
    row=table[k]
    fig=plt.figure(figsize=(12.4,6.9),facecolor="white")
    fig.text(.052,.927,"扇区 5    |    从撞上 8 号矩形到两次全程到达",size=17,weight="bold")
    fig.text(.052,.865,"12.565 米，原定时限 167.532 秒。实线为静态，橙色虚线为动态，灰色点线为校准组的静态对照。",size=10.5)
    ax=fig.add_axes([.055,.16,.399,.63]);routes(ax,k)
    ax.set(xlabel="横坐标（米）",ylabel="纵坐标（米）",xticks=[-6,-3,0,3,6],yticks=[-6,-3,0,3,6])
    ax.text(-6.6,-6.1,"起点",size=10)
    ax.text(5.25,.65,"目标",size=10,color="#077850")
    ax.annotate("8 号矩形",xy=(-2.2,-3.8),xytext=(-6.7,-2.0),fontsize=9,color="#546a77",
                arrowprops=dict(arrowstyle="-",color="#708995",lw=.8))
    ax.annotate("移动柱",xy=(.9,-3.1),xytext=(2.2,-5.9),fontsize=9,color="#795096",
                arrowprops=dict(arrowstyle="-",color="#926db3",lw=.8))
    right=fig.add_axes([.555,.515,.402,.266]);bottom=fig.add_axes([.555,.153,.402,.222])
    for scene,arm,color,ls in [("static","calibrated","#6a7b88",":"),("static","lidar","#00668d","-"),("dynamic","lidar","#dd5920","--")]:
        item=row[scene][arm]; traj=raw(item)
        with np.load(fixed.ROOT/item["trace"]) as z:
            dist=np.linalg.norm(np.vstack((z["poses"][0,:2],traj[:,:2]))-z["goal"],axis=1)
        right.plot(.002*np.arange(len(dist)),dist,c=color,ls=ls,lw=2.)
        right.scatter(len(traj)*.002,dist[-1],c=color,s=24)
    right.set(ylabel="距目标（米）",ylim=(-.5,13.5),xlim=(0,126),xticks=np.arange(0,121,20))
    right.grid(axis="y",alpha=.22)
    right.text(17.,11.2,"对照碰撞",size=9,color="#546a77")
    right.text(94.,2.35,"两次到达",size=9,color="#15715c")
    a,b=(raw(row[s]["lidar"]) for s in SCENES)
    n=min(len(a),len(b));sep=100*np.linalg.norm(a[:n,:2]-b[:n,:2],axis=1)
    bottom.plot(.002*np.arange(1,n+1),sep,c="#016d70",lw=1.7)
    bottom.fill_between(.002*np.arange(1,n+1),0,sep,color="#e0f2ed")
    bottom.set(xlabel="仿真时间（秒）",ylabel="静动位置差（厘米）",xlim=(0,126),ylim=(0,1.36*max(sep)),xticks=np.arange(0,121,20))
    bottom.grid(axis="y",alpha=.2)
    bottom.text(5.,max(sep)*1.06,f"最大相差 {max(sep):.2f} 厘米",size=9,color="#00615e")
    fig.text(.052,.037,"紫色圆表示移动柱行程两端。右下图按相同物理步比较车体参考点，仅展示共同运行时段。",size=10,color="#526e7c")
    fig.savefig(OUT/"SECTOR5.png",dpi=150)
    plt.close(fig)


def title_names(keys,table):
    return prev.task_list(keys,table)


def report(data):
    table,summary=data["table"],data["summary"]
    panels=ROOT+"/t891_lidar_report"
    lines=["# T891 · 静态和动态全场的雷达转向对照","",
        "同一张 T502 固定清单，各模型每种环境 24 项。每个距离固定 8 项。表格内依次为安全到达／碰撞／超时。到达要求距目标不超过 0.20 米，且未碰撞、未越界。","",
        "| 环境 | 策略 | 5.204 米 | 9.617 米 | 12.565 米 | 安全到达 | 到达率 | 碰撞 | 越界／缺测 |",
        "|---|---|---|---|---|---:|---:|---:|---:|"]
    for scene in SCENES:
        for arm in MODELS:
            s=summary[scene][arm]
            cells=["／".join(str(s["groups"][g][k]) for k in ("arrival","collision","timeout")) for g in DISTANCE]
            bound=sum(g["boundary"] for g in s["groups"].values())
            lines.append("| "+" | ".join([LABELS[scene],LABELS[arm],*cells,str(s["arrivals"])+"/24",
                         f'{s["arrivals"]/24:.1%}',str(s["collisions"]),f'{bound}／0'])+" |")
    lines+=["","**联合门槛"+("通过" if data["passed"] else "未通过")+"。** 预先要求两种环境各至少一次长距安全到达，保留 T890 在该环境的全部 12 项成功，且各自总碰撞不超过冻结 T786 的 10 次。",
            "",f"![静动态逐项对照]({panels}/PANEL.png)","","## 成功的逐项保留","",
            "| 环境 | 比较基线 | 保留 | 新增 | 丢失 | 到达率变化（百分点） | 碰撞变化 |","|---|---|---:|---:|---|---:|---:|"]
    for scene in SCENES:
        for arm in MODELS[:-1]:
            r=data["changes"][scene][arm]
            basecount=summary[scene][arm]["arrivals"]
            diff=100*(summary[scene]["lidar"]["arrivals"]-basecount)/24
            lines.append(f'| {LABELS[scene]} | {LABELS[arm]} | {len(r["retained"])}/{basecount} | {len(r["gained"])} | {title_names(r["lost"],table)} | {diff:+.1f} | {r["extra_collisions"]:+d} |')
    lines.append("")
    for scene in SCENES:
        r=data["changes"][scene]["calibrated"]
        lines.append(f'- {LABELS[scene]}相对 T890 新增到达为{title_names(r["gained"],table)}。')
    lines+=["","T889 连续组的 9.617 米扇区 0 在两种环境都到达，动态同时丢失了扇区 7。T890 用开发数据校准输出，短距由 5/8 提高至 8/8，中距由 3/8 提高至 4/8，但两项长距超时都转为碰撞。","",
            "T891 冻结 T890 的驱动和循环网络，只改转向读出。新读出结合 48 束雷达的邻束量距、目标方位和上一转向，距目标 2 米内保留原转向公式。独审从同一观测和记忆逐条核对驱动，并用独立 NumPy 公式复算雷达转向。闭环中观测会改变，后续实际驱动也可随之改变。两轮都是含显式先验的结构实验，没有新增 PPO 更新。","",
            "## 12.565 米全场","",
            "T890 在两种环境的长距各 8 项均碰撞。下表为 T891 的实测。最后一列表示每一个物理步的车体位姿和终止标志是否完全相同。","",
            "| 扇区 | 静态终局 | 动态终局 | 用时（秒，静／动） | 终距（米，静／动） | 动态命中决策数 | 静动同轨 |","|---:|---|---|---:|---:|---:|---|"]
    def result(v):
        hit="、".join(x.replace("real_rect_obs_","矩形 ").replace("real_circle_obs_","圆柱 ") for x in v["contacts"])
        return LABELS[v["outcome"]]+(" · "+hit if hit else "")
    for i in range(8):
        k=f"t502_field_sector{i}_offset3"
        a,b=(table[k][s]["lidar"] for s in SCENES)
        same=data["comparisons"][k]["static_dynamic"]["identical_pose_flags"]
        lines.append(f'| {i} | {result(a)} | {result(b)} | {a["elapsed_s"]:.3f}／{b["elapsed_s"]:.3f} | {a["final_m"]:.3f}／{b["final_m"]:.3f} | {b["moving_hit_packets"]} | {"是" if same else "否"} |')
    lines+=["",f"![长距全场轨迹]({panels}/LONG_ROUTES.png)","","## 移动障碍实际暴露","",
            "| 距离 | 扫到移动柱 | 扫到且到达 | 接触移动柱 | 静动同轨 |","|---|---:|---:|---:|---:|"]
    for off,dist in list(DISTANCE.items())+[(0,"全场")]:
        keys=[k for k,v in table.items() if not off or v["offset"]==off]
        rows=[table[k]["dynamic"]["lidar"] for k in keys]
        hits=[item for item in rows if item["moving_hit_packets"]]
        same=sum(data["comparisons"][k]["static_dynamic"]["identical_pose_flags"] for k in keys)
        lines.append(f'| {dist}{" 米" if off else ""} | {len(hits)}/{len(keys)} | {sum(r["outcome"]=="arrival" for r in hits)} | {sum(r["moving_contact"] for r in rows)} | {same}/{len(keys)} |')
    k="t502_field_sector5_offset3"
    a,b=(table[k][s]["lidar"] for s in SCENES)
    comp=data["comparisons"][k]["static_dynamic"]
    assert a["outcome"]==b["outcome"]=="arrival"
    crossed="t502_field_sector3_offset3"
    deviation=data["comparisons"][crossed]["static_dynamic"]
    lost=table[crossed]["dynamic"]["lidar"]
    assert table[crossed]["static"]["lidar"]["outcome"]=="arrival" and lost["moving_contact"]
    assert table[k]["static"]["calibrated"]["steps"]==table[k]["dynamic"]["calibrated"]["steps"]==7245
    near=table["t502_field_sector7_offset3"]["static"]["lidar"]
    with np.load(fixed.ROOT/near["trace"]) as z:
        first_range=float(z["states"][0,:48].min()*6)
        peak=float(abs(z["actions"][:,1]).max())
        displacement=float(np.linalg.norm(z["last_pose"][:2]-z["poses"][0,:2]))
    lines+=["","### 长距仍有三类碰撞风险","",
         f'- 扇区 3 静态到达，动态撞到移动的 8 号圆柱。静动雷达和动作在第 {deviation["first_action_step"]:,} 步发生分歧，位姿在第 {deviation["first_native_pose_step"]:,} 步分开。动态共有 {lost["moving_hit_packets"]} 个决策时刻扫到移动柱，仍在 {lost["elapsed_s"]:.3f} 秒接触。扇区 2 同样由静态到达变为动态碰撞，259 个决策时刻扫到移动的 8 号圆柱，在 91.820 秒与它接触，余距 2.631 米。局部感知已经产生动作差异，但未能保持安全间隔。',
         '- 扇区 4 和 6 在两种环境都撞到固定 9 号矩形。动态记录中均出现移动柱回波，最终接触物仍是固定墙。',
         f'- 扇区 7 两次都撞到 7 号矩形。静态初始最短雷达量距 {first_range:.3f} 米，发生碰撞前仅有 {near["decisions"]} 次决策，最大绝对转向为 {peak:.3f}，车体参考点净位移 {displacement:.3f} 米。初始雷达量距与整车净空含义不同，不能由这次失败推断起点无解。',
         "","### 扇区 5 的长距到达","",
         f'T890 两次都在第 7,245 步撞到 8 号矩形。T891 静态行驶 {a["path_m"]:.3f} 米，在第 {a["steps"]:,} 步到达。动态行驶 {b["path_m"]:.3f} 米，在第 {b["steps"]:,} 步到达。两次均在 167.532 秒内完成。',"",
         f'静动首次雷达分歧在第 {comp["first_current_lidar_step"]:,} 步，动作在第 {comp["first_action_step"]:,} 步分开，位姿在第 {comp["first_native_pose_step"]:,} 步分开。动态首次直接扫到移动柱在第 {b["first_hit_step"]:,} 步，共命中 {b["moving_hit_packets"]} 个决策包。共同运行时段的最大位置差为 {100*comp["max_separation_m"]:.2f} 厘米。车体参考点与移动柱中心最近相距 {b["closest_center_m"]:.3f} 米，这一读数没有扣除整车与圆柱尺寸。首次静动雷达差与动态直接命中是两种不同的统计。',"",
         f"![扇区 5 对照]({panels}/SECTOR5.png)","",
         "## 解释边界与证据","",
         "本轮在同一已曝光面板各验收一次。两种环境共享起点、地图和策略，不能把两次到达当作两个独立训练种子。扫描到移动柱与成功同时出现，也不能单独证明主动避让。T891 用了预先指定的池化、注意力和转向增益，不能据此宣称安全强化学习、本方法新颖性或跨场景稳定性已经得到验证。","",
         f'T891 共 {data["steps"]:,}／2,921,200 物理步。加上 T890 的 {data["previous_steps"]:,} 步，两轮共 {data["steps"]+data["previous_steps"]:,} 步，96 项逐批独审。各批均核验登记、PID 与 startticks、起点、上一步命令、动作、终局、原始步数、移动柱位置和雷达命中，服务与登记进程已退出。本地原件及索引 SHA-256 读回通过，远端读回待补。',"",
         f"[协议](T891_LIDAR_PROTOCOL.md) · [输入与固定任务](T891_LIDAR_DESIGN.json) · [逐项原件和审计汇总]({panels}/CHECKED_RESULTS.json) · [T890 校准](T890_CALIBRATION_RESULTS.md) · [T889 采样](T889_HORIZON_RESULTS.md)","",
         "| 批次 | 物理步 | 独审 | 本地 SHA-256 读回 |","|---|---:|---|---|"]
    for record in data["records"]:
        path=ROOT+"/memory_weighted_fork/"+record["name"]
        lines.append(f'| {record["name"]} | {record["steps"]:,} | [通过]({path}/AUDIT.json) | [{record["files"]} 件]({path}/LOCAL_READBACK.json) |')
    DOC.write_text("\n".join(lines)+"\n")


def main():
    with (fixed.RUNS/".stage_writer.lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert os.sched_getaffinity(0)<=base.leases.resource_sample()[0]
        data=validate()
        OUT.mkdir(exist_ok=True)
        base.write(OUT/"CHECKED_RESULTS.json",data)
        figures(data)
        report(data)
        files=[DOC,Path(__file__).resolve(),exp.ENTRY,exp.PROTOCOL,exp.DESIGN,OUT/"CHECKED_RESULTS.json",
               OUT/"PANEL.png",OUT/"LONG_ROUTES.png",OUT/"SECTOR5.png",exp.REPORT/"LOCAL_READBACK.json",
               base.BASE/"training_geometry_inventory/main_result.json"]
        files.extend(fixed.ROOT/r["index"] for r in data["records"])
        members=[dict(path=base.pin(p),bytes=p.stat().st_size,sha256=fixed.sha(p)) for p in files]
        base.write(OUT/"LOCAL_READBACK.json",dict(state="LOCAL_SHA256_READBACK_PASS",members=members,
                   bytes=sum(m["bytes"] for m in members),remote_readback=False))
        base.window.small.checked_members(OUT/"LOCAL_READBACK.json")
        print(json.dumps(dict(steps=data["steps"],passed=data["passed"],
                results={s:data["summary"][s]["lidar"] for s in SCENES}),ensure_ascii=False))


if __name__=="__main__":
    main()
