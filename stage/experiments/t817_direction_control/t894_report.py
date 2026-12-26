"""T894 paired transfer report, preserving the two interrupted trajectories as missing."""
from pathlib import Path
from collections import Counter
from unittest.mock import patch
import fcntl, os, json, subprocess
import numpy as np
import t894_censored as recovery
import t892_report as template
from t888_dwell_report import checked

exp=recovery.t
fixed,base,read,history=exp.fixed,exp.base,exp.read,template.history
OUT=fixed.RUNS/"t894_transfer_report"
DOC=base.DOC/"T894_TRANSFER_RESULTS.md"
SCENES,GROUPS=template.SCENES,template.GROUPS
LABELS=dict(template.LABELS,missing="缺测")
ROOT="../../../runs/t817_direction_control"


def interrupted():
    progress,cfg=recovery.original()
    run=recovery.ORIG
    cold=recovery.folder(recovery.COLD)
    a,p=checked(cold)
    original_index=run/"LOCAL_READBACK.json"
    cold_index=cold/"LOCAL_READBACK.json"
    proof=read(fixed.authorization(recovery.COLD))
    exp.leases.verify_inputs(proof)
    assert a["source"]==run.name and a["missing"]==2
    assert a["physics"]==a["audit_physics"]==p["native_attempts"]==p["steps_recorded"]==proof["max_native"]==proof["max_physics"]==0
    assert a["archived_steps"]==progress["steps_recorded"]==sum(row["steps"] for row in a["rows"])
    assert cfg["max_physics"]==sum(job["limit"] for job in read(exp.DESIGN)["blocks"][run.name])
    return a,dict(name=run.name,steps=a["archived_steps"],audit=base.pin(cold/"AUDIT.json"),
                  files=len(read(original_index)["members"]),index=base.pin(original_index),
                  index_sha256=fixed.sha(original_index),original_state=progress["state"],
                  cold_index=base.pin(cold_index),cold_index_sha256=fixed.sha(cold_index))


def raw(row):
    if row["outcome"]=="missing":
        return np.fromfile(fixed.ROOT/row["physics"],dtype="<f8").reshape(-1,9)
    return history.raw(row)


def collect():
    exp.select()
    design=read(exp.DESIGN)
    parent=read(exp.PARENT_DESIGN)
    assert exp.SOURCE is exp.clearance and parent["identity"]==design["identity"] and design["identity"]["calibration"]==exp.fit()
    for path in (exp.DESIGN,recovery.DESIGN):
        exp.leases.verify_inputs(read(path))
    base.window.small.checked_members(exp.REPORT/"LOCAL_READBACK.json")
    before=read(exp.REPORT/"CHECKED_RESULTS.json")
    assert before["passed"] and before["policy"]==design["policy"]
    table={k:dict(sector=v["sector"],offset=v["offset"],distance_m=v["distance_m"],
            **{s:dict(parent=v[s]["new"]) for s in SCENES}) for k,v in before["table"].items()}
    records=[]
    assert len(table)==24 and set(table)==set(history.ROSTER)==set(design["cards"])
    for b,name in enumerate(exp.NAMES):
        run=exp.folder(name)
        if name==recovery.SOURCE:
            audit,stats=interrupted()
        else:
            with patch.object(history.old.trial,"folder",exp.folder):
                audit,stats=history.old.check_block(name,design)
        exp.verify_pairs(run,design)
        stats["pause_count"]=sum(json.loads(x)["action"]=="pause" for x in (run/"CPU_EVENTS.jsonl").read_text().splitlines())
        records.append(stats)
        assert len(audit["rows"])==6 and audit["update"] is None
        for i,(job,row) in enumerate(zip(design["blocks"][name],audit["rows"],strict=True)):
            k,s=job["task"],job["environment"]
            assert job==dict(parent["blocks"][parent["order"][b]][i],arm=exp.ARM)
            assert row["policy"]==design["policy"] and row["seed"] is None
            assert all(job[m]==row[m] for m in ("task","arm","environment")) and "new" not in table[k][s]
            card=design["cards"][k]
            goal=card["job"]["fullfield_goal_xy"]
            expected=exp.moved(parent["cards"][k]["job"]["fullfield_start_pose"],goal)
            assert goal==parent["cards"][k]["job"]["fullfield_goal_xy"]
            assert expected==card["job"]["fullfield_start_pose"]
            if row["outcome"]=="missing":
                assert name==recovery.SOURCE and i<2
                item=dict(row,physics=base.pin(run/f"roll_{i}/ep_00/physics.f64"),moving_hit_packets=None,
                          moving_contact=None,contacts=[],terminal_available=False)
            else:
                item=history.prev.record(run,i,job,row,history.ROSTER)
                history.extra(item,k,s)
                with np.load(fixed.ROOT/item["trace"]) as z:
                    assert np.array_equal(z["goal"],goal)
                    np.testing.assert_allclose(z["poses"][0],expected,rtol=0,atol=1.e-12)
            a=raw(item)
            assert len(a)==row["steps"] and np.isfinite(a).all() and np.max(np.abs(a[:,:2]))<=7.5
            assert (np.linalg.norm(a[-1,:2]-goal)<=.2)==bool(a[-1,4])
            if s=="dynamic":
                m=next(r["motion"] for n in base.window.BLOCKS for r in base.window.configuration(n)[1] if r["id"]==k)
                ticks=np.arange(1,len(a)+1)
                amp=np.where((ticks>m["window_start"])&(ticks<m["window_end"]),.25,.45)
                np.testing.assert_allclose(a[:,7:9],np.array(m["origin_xy"])-np.outer(amp*np.sin(np.pi*ticks/3000),m["unit_motion_xy"]),rtol=0,atol=1e-12)
            table[k][s]["new"]=item
    summary={};changes={}
    for s in SCENES:
        old={k for k,v in table.items() if v[s]["parent"]["outcome"]=="arrival"}
        rows={k:v[s]["new"] for k,v in table.items()}
        arr={k for k,v in rows.items() if v["outcome"]=="arrival"}
        miss={k for k,v in rows.items() if v["outcome"]=="missing"}
        assert miss=={"t502_field_sector3_offset3"}
        counts=Counter(v["outcome"] for v in rows.values())
        groups={str(i):Counter(v["outcome"] for k,v in rows.items() if table[k]["offset"]==i) for i in GROUPS}
        assert all(sum(g.values())==8 for g in groups.values())
        hits=[v for v in rows.values() if v["moving_hit_packets"]]
        summary[s]=dict(parent=before["summary"][s]["new"],new=dict(groups=groups,arrivals=len(arr),
            collisions=counts["collision"],timeouts=counts["timeout"],boundary=counts["boundary"],
            missing=len(miss),seen=len(hits),seen_arrivals=sum(v["outcome"]=="arrival" for v in hits),
            moving_contacts=sum(bool(v["moving_contact"]) for v in rows.values()),steps=sum(v["steps"] for v in rows.values())))
        changes[s]=dict(retained=sorted(old&arr),gained=sorted(arr-old),lost=sorted(old-arr-miss),
                        missing=sorted(miss),unknown_retention=sorted(old&miss))
    steps=sum(rec["steps"] for rec in records)
    assert steps==sum(summary[s]["new"]["steps"] for s in SCENES)<=2921200
    assert not subprocess.check_output(["systemctl","--user","list-units","--no-legend",
        "--state=active,activating,deactivating","stage-t89[2-4]-*"],text=True).strip()
    return dict(status="TRANSFER_AUDITED_WITH_MISSING",measured=46,attempted=48,missing=2,records=records,
        policy=design["policy"],parent="T893",table=table,changes=changes,summary=summary,steps=steps,
        passed=False,different_starts=True,remote_readback=False)


def figures(data,out,title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle, FancyBboxPatch
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    plt.rcParams.update({"font.family":font.get_name(),"axes.unicode_minus":False,"text.color":"#163141",
        "axes.edgecolor":"#b7c9d0","axes.spines.top":False,"axes.spines.right":False})
    colors={"missing":("#eae6f8","#684d8e"),"arrival":("#cfeee1","#00664c"),"collision":("#fbe1da","#a13922"),"timeout":("#e4eaf4","#395079"),"boundary":("#f7e3b7","#705011")}
    fig=plt.figure(figsize=(13,5.2),facecolor="white")
    fig.text(.04,.911,title,size=18,weight="bold")
    note="下排采用新起点及反向运动相位。深框标注同一扇区与原场景不同的终局。" if data["different_starts"] else "每个距离按扇区 0–7 排列。深框标注相对同环境父策略发生变化的终局。"
    fig.text(.04,.837,note,size=11)
    ax=fig.add_axes([.03,.115,.95,.68]);ax.axis("off");ax.set(xlim=(-3.45,27),ylim=(0,6.3))
    for off,dist in GROUPS.items():
        start=(off-1)*8.52
        ax.text(start+4,5.92,dist+" 米",ha="center",va="center",size=13,weight="bold")
        for sector in range(8):
            x=start+sector;v=data["table"][f"t502_field_sector{sector}_offset{off}"]
            ax.text(x+.45,5.27,str(sector),ha="center",va="center",size=9,color="#506c79")
            for j,s in enumerate(SCENES):
                for i,arm in enumerate(("parent","new")):
                    y=3.96-j*2.46-i*1.04
                    event=v[s][arm]["outcome"]; bg,fg=colors[event]
                    changed=i and event!=v[s]["parent"]["outcome"]
                    ax.add_patch(FancyBboxPatch((x,y),.92,.89,boxstyle="round,pad=0.002,rounding_size=0.07",
                                fc=bg,ec="#234152" if changed else "none",lw=1.4))
                    ax.text(x+.46,y+.445,LABELS[event],ha="center",va="center",size=9,color=fg)
    for j,s in enumerate(SCENES):
        ax.text(-3.29,3.88-j*2.46,LABELS[s],weight="bold",size=12,va="center")
        for i,arm in enumerate(("parent","new")):
            y=4.41-j*2.46-i*1.04
            ax.text(-.27,y,data["parent"] if i==0 else title.split()[0],size=10,va="center",ha="right")
            ax.text(26,y,str(data["summary"][s][arm]["arrivals"])+"/24",ha="center",va="center",size=11,weight="bold")
    ax.plot([-3.3,26.78],[2.64,2.64],color="#c7d6df",lw=.8)
    fig.text(.04,.057,"每行 24 项，目标半径 0.20 米。碰撞和越界优先，长距扇区 3 两条前缀均计为工程缺测。",size=10,color="#526e7c")
    fig.savefig(out/"PANEL.png",dpi=150);plt.close(fig)
    geom=read(base.BASE/"training_geometry_inventory/main_result.json")
    fig,axes=plt.subplots(2,4,figsize=(13.,7.1),facecolor="white")
    fig.subplots_adjust(left=.035,right=.975,top=.827,bottom=.103,hspace=.30,wspace=.12)
    fig.text(.042,.926,title.split()[0]+"    |    12.565 米全场轨迹",size=17,weight="bold")
    fig.text(.042,.869,"灰点线为原静态对照，蓝实线为本次静态，橙虚线为本次动态。标题依次标出静态和动态终局。",size=11)
    for i,ax in enumerate(axes.flat):
        k=f"t502_field_sector{i}_offset3";v=data["table"][k];ob=history.ROSTER[k]
        ax.set(xlim=(-7.5,7.5),ylim=(-7.5,7.5),aspect="equal",xticks=[],yticks=[])
        ax.spines[["right","top"]].set_visible(True)
        for name,obj in geom["obstacles"].items():
            if name==ob["moving_geom"]:continue
            x,y=obj["position"][:2];u,w=obj["size"][:2]
            shp=Rectangle((x-u,y-w),2*u,2*w) if obj["kind"]=="box" else Circle((x,y),u)
            shp.set(facecolor="#dce4e7",edgecolor="#b8c8cd",linewidth=.6);ax.add_patch(shp)
        c=raw(v["dynamic"]["new"])[:,7:9]
        t=(c-np.array(ob["origin_xy"]))@np.array(ob["unit_motion_xy"])
        ends=c[[np.argmin(t),np.argmax(t)]]
        ax.plot(*ends.T,color="#925eb7",lw=1.5)
        for xy in ends:ax.add_patch(Circle(xy,ob["radius_m"],fc="#e8d8f3",ec="#8862aa",alpha=.8,lw=.7))
        for s,arm,color,ls,width in [("static","parent","#71848d",":",2.2),("static","new","#00668d","-",2.25),("dynamic","new","#dd5920","--",1.4)]:
            item=v[s][arm];xy=raw(item)[:,:2]
            ax.plot(*np.vstack((xy[::20],xy[-1])).T,color=color,lw=width,ls=ls)
            if item["outcome"]!="arrival":
                ax.plot(*xy[-1],marker="x" if item["outcome"]=="collision" else "^" if item["outcome"]=="missing" else "s",ms=5,c=color,mew=1.4)
        job=read(exp.DESIGN)["cards"][k]["job"]
        ax.scatter(*job["fullfield_goal_xy"],marker="*",s=84,c="#25805a",zorder=7)
        ax.scatter(*job["fullfield_start_pose"][:2],s=18,c="#162f41",zorder=8)
        ax.set_title(f"扇区 {i}    "+" / ".join(LABELS[v[s]["new"]["outcome"]] for s in SCENES),size=11,pad=5)
    fig.text(.042,.04,"黑点为起点，绿星为目标。紫色标出本次移动柱行程两端，叉号为碰撞，三角为工程中断。",size=10,color="#54707c")
    fig.savefig(out/"LONG_ROUTES.png",dpi=150);plt.close(fig)


def report(data):
    rel=ROOT+"/"+OUT.name
    lines=["# T894 起点扰动与移动柱反向复验","",
           "**稳定性门槛未通过。** 已按固定清单发出 48 次，46 项有完整终局。长距扇区 3 的静态和动态均在工程中断时缺测。原分母保留，不补跑、不插补。","",
           "冻结 T893，起点绕目标旋转 0.5° 且朝向同转，动态柱初速度反向。周期、幅度、目标和时限不变。两项条件同时变化，不能单独归因于动态初相。每格依次为到达、碰撞、超时、缺测，各档固定 8 项。","",
           "| 环境 | 条件 | 5.204 米 | 9.617 米 | 12.565 米 | 到达 | 越界 |","|---|---|---|---|---|---:|---:|"]
    for s in SCENES:
        for arm,label in (("parent","原条件"),("new","新条件")):
            v=data["summary"][s][arm]
            cells=["／".join(str(v["groups"][str(i)].get(k,0)) for k in ("arrival","collision","timeout","missing")) for i in GROUPS]
            lines+=["| "+" | ".join([LABELS[s],label,*cells,f'{v["arrivals"]}/24（{v["arrivals"]/24:.1%}）',str(v["boundary"])])+" |"]
    lines+=["",f"![按任务对照]({rel}/PANEL.png)","","## 保留及变化",""]
    for s in SCENES:
        c=data["changes"][s]
        tasks=lambda k:history.prev.task_list(c[k],data["table"])
        lines+=[f'- {LABELS[s]}保留 {len(c["retained"])}/{data["summary"][s]["parent"]["arrivals"]}，新增 {tasks("gained")}，确认丢失 {tasks("lost")}，保留情况未知 {tasks("unknown_retention")}。']
    dyn=data["summary"]["dynamic"]["new"]
    lines+=["",f'动态 23 条完整记录中有 {dyn["seen"]} 项扫到移动柱，其中 {dyn["seen_arrivals"]} 项到达，实际接触移动柱 {dyn["moving_contacts"]} 次。缺测项没有完整的回波记录。',"",
            "## 长距各扇区","","| 扇区 | 静态 | 动态 | 已记录时间（秒，静／动） |","|---:|---|---|---:|"]
    for i in range(8):
        a,b=(data["table"][f"t502_field_sector{i}_offset3"][s]["new"] for s in SCENES)
        def event(r):
            return LABELS[r["outcome"]]+" "+"、".join(v.replace("real_rect_obs_","矩形 ").replace("real_circle_obs_","圆柱 ") for v in r["contacts"])
        lines.append(f'| {i} | {event(a)} | {event(b)} | {a["steps"]*.002:.3f}／{b["steps"]*.002:.3f} |')
    lines+=["",f"![轨迹和中断位置]({rel}/LONG_ROUTES.png)","","## 审计边界","",
        "第五批监督枚举线程后读取 CPU 亲和性时遇到 ProcessLookupError，联动停发。原批保留 INCOMPLETE，131,719 步。冷审无新增原生步，核对 4 条完整轨迹的动作与终局，以及两条未完成前缀的账本、位姿记录、运动和终止标志。前缀分别为 25,254 和 24,221 步，无终局、无完整动作原件。后续三批仅发出原清单中未尝试的 18 项。","",
        f'总计 {data["steps"]:,}／2,921,200 个物理步。无新训练。已核服务退出、进程启动时钟、原件与索引的本地 SHA-256，远端未读回。每项一次，未检验跨地图、跨种子泛化。',"",
        f'[原协议]({exp.PROTOCOL.name}) · [中断审计协议]({recovery.PROTOCOL.name}) · [逐项核对]({rel}/CHECKED_RESULTS.json) · [本地读回]({rel}/LOCAL_READBACK.json)',"",
        "| 批次 | 步数 | 审计 | 原件索引 |","|---|---:|---|---|"]
    for rec in data["records"]:
        path=ROOT+"/memory_weighted_fork/"+rec["name"]
        label="4 终局和 2 前缀" if "cold_index" in rec else "6 终局"
        lines.append(f'| {rec["name"]} | {rec["steps"]:,} | [{label}]({path+("_cold" if "cold_index" in rec else "")}/AUDIT.json) | [{rec["files"]} 件]({path}/LOCAL_READBACK.json) |')
    DOC.write_text("\n".join(lines)+"\n")


def main():
    with (fixed.RUNS/".stage_writer.lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert os.sched_getaffinity(0)<=exp.leases.resource_sample()[0]
        data=collect()
        print(data["steps"],data["summary"],flush=True)
        index=OUT/"LOCAL_READBACK.json"
        if index.exists():
            base.window.small.checked_members(index)
            assert read(OUT/"CHECKED_RESULTS.json")==json.loads(json.dumps(data,allow_nan=False))
            return
        OUT.mkdir(exist_ok=True)
        figures(data,OUT,"T894 起点扰动与移动柱反向复验")
        report(data)
        base.write(OUT/"CHECKED_RESULTS.json",data)
        files=[DOC,Path(__file__).resolve(),exp.DESIGN,exp.ENTRY,exp.PROTOCOL,recovery.DESIGN,
            recovery.ENTRY,recovery.PROTOCOL,exp.REPORT/"LOCAL_READBACK.json",OUT/"CHECKED_RESULTS.json",
            OUT/"PANEL.png",OUT/"LONG_ROUTES.png",base.BASE/"training_geometry_inventory/main_result.json",
            recovery.folder(recovery.COLD)/"LOCAL_READBACK.json",*(fixed.ROOT/r["index"] for r in data["records"])]
        members=[dict(path=base.pin(p),sha256=fixed.sha(p),bytes=p.stat().st_size) for p in files]
        base.write(index,dict(state="LOCAL_SHA256_READBACK_PASS",members=members,
            bytes=sum(m["bytes"] for m in members),remote_readback=False))
        base.window.small.checked_members(index)


if __name__=="__main__":
    main()
