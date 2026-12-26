"""Reconcile complete static/dynamic T502 panels, their parent and native archives."""
from pathlib import Path
from unittest.mock import patch
from collections import Counter
import os,sys,fcntl,json,subprocess
import numpy as np
import t891_report as history
import t895_open_side as side

base,fixed,read=history.base,history.fixed,history.read
old=history.old
SCENES=history.SCENES
LABELS=history.LABELS
GROUPS=history.DISTANCE
ROOT="../../../runs/t817_direction_control"


def collect(exp,parent,arm_id,new_start=False):
    design=read(exp.DESIGN)
    assert design["order"]==exp.NAMES and design["identity"]["calibration"]==exp.fit()
    base.leases.verify_inputs(design)
    base.window.small.checked_members(exp.REPORT/"LOCAL_READBACK.json")
    source=read(exp.REPORT/"CHECKED_RESULTS.json")
    assert source["policy"]==design.get("source_policy",design["identity"]["lidar_policy"])
    assert source["missing"]==0
    for rec in source["records"]:
        index=fixed.ROOT/rec["index"]
        assert fixed.sha(index)==rec["index_sha256"]
        base.window.small.checked_members(index)
    originals=source["table"]
    table={k:dict(sector=v["sector"], offset=v["offset"],distance_m=v["distance_m"],
                  **{s:{"parent":v[s][arm_id]} for s in SCENES}) for k,v in originals.items()}
    assert len(table)==24 and set(table)==set(history.ROSTER)==set(design["cards"])
    records=[];comparisons={};identities={};policies=set()
    ancestor=read(exp.PARENT_DESIGN)
    for index,name in enumerate(exp.NAMES):
        with patch.object(old.trial,"folder",exp.folder):
            audit,stats=old.check_block(name,design)
        run=exp.folder(name)
        stats["pause_count"]=sum(json.loads(x)["action"]=="pause" for x in (run/"CPU_EVENTS.jsonl").read_text().splitlines())
        records.append(stats)
        assert len(audit["rows"])==6 and audit["update"] is None
        for i,(job,row) in enumerate(zip(design["blocks"][name],audit["rows"],strict=True)):
            k,s=job["task"],job["environment"]
            assert job==dict(ancestor["blocks"][ancestor["order"][index]][i],arm=exp.ARM)
            assert row["policy"]==design["policy"] and row["seed"] is None
            assert all(job[m]==row[m] for m in ("task","arm","environment"))
            assert "new" not in table[k][s]
            policies.add(row["policy"])
            reset=read(run/f"READY_{8+i}.json")["resets"][str(i)]
            assert identities.setdefault(k,reset)==reset and reset["native_steps"]==0
            item=history.prev.record(run,i,job,row,history.ROSTER)
            history.extra(item,k,s)
            raw=history.raw(item)
            with np.load(fixed.ROOT/item["trace"]) as z:
                delta=np.linalg.norm(raw[:,:2]-z["goal"],axis=1)
                assert (delta[-1]<=.2)==bool(raw[-1,4])
                assert not (np.abs(raw[:,:2])>7.5).any() or row["outcome"]=="boundary"
                np.testing.assert_allclose(z["poses"][0],design["cards"][k]["job"]["fullfield_start_pose"],atol=1e-12,rtol=0)
                if new_start:
                    assert reset["initial120_sha256"]!=ancestor["cards"][k]["reset"]["initial120_sha256"]
                    assert np.array_equal(z["goal"],ancestor["cards"][k]["job"]["fullfield_goal_xy"])
                    if s=="dynamic":
                        motion=next(r["motion"] for b in base.window.BLOCKS for r in base.window.configuration(b)[1] if r["id"]==k)
                        axis=np.asarray(motion["unit_motion_xy"])
                        pos=np.asarray(motion["origin_xy"])
                        ticks=np.arange(1,len(raw)+1)
                        amp=np.where((ticks>motion["window_start"])&(ticks<motion["window_end"]),.25,.45)
                        np.testing.assert_allclose(raw[:,7:9],pos+design["sine_sign"]*np.outer(amp*np.sin(np.pi*ticks/3000),axis),rtol=0,atol=1e-12)
                else:
                    assert ancestor["cards"][k]["reset"]==design["cards"][k]["reset"]
                    with np.load(fixed.ROOT/table[k][s]["parent"]["trace"]) as orig:
                        assert np.array_equal(z["states"][0],orig["states"][0])
                        assert z["actions"][0,0]==orig["actions"][0,0]
            table[k][s]["new"]=item
    assert len(policies)==1 and all(set(v[s])=={"new","parent"} for v in table.values() for s in SCENES)
    for k,v in table.items():
        comparisons[k]={"static_dynamic":old.compare(v["static"]["new"],v["dynamic"]["new"])}
        if not new_start:
            comparisons[k].update({s:old.compare(v[s]["parent"],v[s]["new"]) for s in SCENES})
    summary={};changes={}
    for s in SCENES:
        summary[s]={}
        for arm in ("parent","new"):
            rows={k:v[s][arm] for k,v in table.items()}
            groups={str(i):Counter(v["outcome"] for k,v in rows.items() if table[k]["offset"]==i) for i in GROUPS}
            assert all(sum(g.values())==8 for g in groups.values())
            hits=[v for v in rows.values() if v["moving_hit_packets"]]
            summary[s][arm]=dict(groups=groups,arrivals=sum(v["outcome"]=="arrival" for v in rows.values()),
                                 collisions=sum(v["outcome"]=="collision" for v in rows.values()),
                                 timeouts=sum(v["outcome"]=="timeout" for v in rows.values()),
                                 boundary=sum(v["outcome"]=="boundary" for v in rows.values()),
                                 seen=len(hits),seen_arrivals=sum(v["outcome"]=="arrival" for v in hits),
                                 moving_contacts=sum(v["moving_contact"] for v in rows.values()),
                                 steps=sum(v["steps"] for v in rows.values()))
        a,b=({k for k,v in table.items() if v[s][arm]["outcome"]=="arrival"} for arm in ("parent","new"))
        changes[s]=dict(retained=sorted(a&b),gained=sorted(b-a),lost=sorted(a-b),
                        long_gains=sorted(k for k in b-a if table[k]["offset"]==3),
                        extra_collisions=summary[s]["new"]["collisions"]-summary[s]["parent"]["collisions"])
    passed=all(not changes[s]["lost"] and changes[s]["extra_collisions"]<=0 and not summary[s]["new"]["boundary"] for s in SCENES)
    if not new_start:
        passed=passed and any(changes[s]["long_gains"] for s in SCENES)
    if new_start:
        assert design["identity"]==ancestor["identity"] and design["policy"]==ancestor["policy"]
        assert design["sine_sign"]==exp.SIGN and design["rotation_deg"]==exp.ANGLE
        for name in exp.NAMES:
            side.recovery.t.verify_pairs(exp.folder(name),design)
        for k,card in design["cards"].items():
            old_pose=ancestor["cards"][k]["job"]["fullfield_start_pose"]
            assert card["original_pose"]==old_pose
            xy=card["job"]["fullfield_start_pose"]
            goal=np.asarray(card["job"]["fullfield_goal_xy"])
            delta=np.array(old_pose[:2])-goal
            phi=np.arctan2(delta[1],delta[0])+np.deg2rad(exp.ANGLE)
            expected=goal+np.linalg.norm(delta)*np.array([np.cos(phi),np.sin(phi)])
            np.testing.assert_allclose(xy[:2],expected,rtol=0,atol=1.e-12)
            assert abs(np.exp(1j*(xy[2]-old_pose[2]-np.deg2rad(exp.ANGLE)))-1)<1.e-12
    else:
        for k,v in table.items():
            if v["offset"]<=2:
                for s in SCENES:
                    pair=comparisons[k][s]
                    assert pair["identical_pose_flags"] and pair["first_action_step"] is None and pair["first_packet_step"] is None
                    assert np.array_equal(history.raw(v[s]["parent"]),history.raw(v[s]["new"]))
    steps=sum(r["steps"] for r in records)
    assert steps==sum(summary[s]["new"]["steps"] for s in SCENES)<=2921200
    assert not subprocess.check_output(["systemctl","--user","list-units","--no-legend",
            "--state=active,activating,deactivating","stage-t89[5-9]-*"],text=True).strip()
    return dict(status=exp.ARM.upper()+"_AUDITED",measured=48,missing=0,records=records,policy=design["policy"],
                parent=parent,table=table,comparisons=comparisons,changes=changes,summary=summary,steps=steps,
                passed=bool(passed),
                wall_targets=all(table[f"t502_field_sector{i}_offset3"][s]["new"]["outcome"]=="arrival" for i in (4,6) for s in SCENES),
                reaches_23=all(summary[s]["new"]["arrivals"]>=23 for s in SCENES),
                different_starts=new_start,remote_readback=False)


def figures(data,out,title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle, FancyBboxPatch
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    plt.rcParams.update({"font.family":font.get_name(),"axes.unicode_minus":False,"text.color":"#163141",
        "axes.edgecolor":"#b7c9d0","axes.spines.top":False,"axes.spines.right":False})
    colors={"arrival":("#cfeee1","#00664c"),"collision":("#fbe1da","#a13922"),"timeout":("#e4eaf4","#395079"),"boundary":("#f7e3b7","#705011")}
    fig=plt.figure(figsize=(13,5.2),facecolor="white")
    fig.text(.04,.911,title,size=18,weight="bold")
    note="下排采用新起点。深框标注同一扇区与原场景不同的终局。" if data["different_starts"] else "每个距离按扇区 0–7 排列。深框标注相对同环境父策略发生变化的终局。"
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
    fig.text(.04,.057,"每行 24 项，目标半径 0.20 米。碰撞和越界优先，工程缺测为零。",size=10,color="#526e7c")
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
        c=history.raw(v["dynamic"]["new"])[:,7:9]
        t=(c-np.array(ob["origin_xy"]))@np.array(ob["unit_motion_xy"])
        ends=c[[np.argmin(t),np.argmax(t)]]
        ax.plot(*ends.T,color="#925eb7",lw=1.5)
        for xy in ends:ax.add_patch(Circle(xy,ob["radius_m"],fc="#e8d8f3",ec="#8862aa",alpha=.8,lw=.7))
        for s,arm,color,ls,width in [("static","parent","#71848d",":",2.2),("static","new","#00668d","-",2.25),("dynamic","new","#dd5920","--",1.4)]:
            item=v[s][arm];xy=history.raw(item)[:,:2]
            ax.plot(*np.vstack((xy[::20],xy[-1])).T,color=color,lw=width,ls=ls)
            if item["outcome"]!="arrival":
                ax.plot(*xy[-1],marker="x" if item["outcome"]=="collision" else "s",ms=5,c=color,mew=1.4)
        with np.load(fixed.ROOT/v["static"]["new"]["trace"]) as z:
            assert str(z["scene"])==geom["identity"]["scene_sha256"]
            ax.scatter(*z["goal"],marker="*",s=84,c="#25805a",zorder=7)
            ax.scatter(*z["poses"][0,:2],s=18,c="#162f41",zorder=8)
        ax.set_title(f"扇区 {i}    "+" / ".join(LABELS[v[s]["new"]["outcome"]] for s in SCENES),size=11,pad=5)
    fig.text(.042,.04,"黑点为起点，绿星为目标。紫色标出本次移动柱行程两端，叉号为碰撞，方块为超时。",size=10,color="#54707c")
    fig.savefig(out/"LONG_ROUTES.png",dpi=150);plt.close(fig)


def report(data,out,doc,title,exp,description):
    t=data["table"]; new=data["different_starts"]
    place=ROOT+"/"+out.name
    label=title.split()[0]
    result="通过" if data["passed"] else "未通过"
    lines=["# "+title,"",description,"",
           "各环境固定 24 项，距离组各 8 项。表内顺序为安全到达／碰撞／超时。所有任务沿用 0.20 米目标半径和三档原时限。","",
           "| 环境 | 版本 | 5.204 米 | 9.617 米 | 12.565 米 | 到达 | 到达率 | 越界／缺测 |","|---|---|---|---|---|---:|---:|---:|"]
    for s in SCENES:
        for arm in ("parent","new"):
            v=data["summary"][s][arm]
            cells=["／".join(str(v["groups"][str(g)][k]) for k in ("arrival","collision","timeout")) for g in GROUPS]
            lines.append("| "+" | ".join([LABELS[s],data["parent"] if arm=="parent" else label,*cells,
                f'{v["arrivals"]}/24',f'{v["arrivals"]/24:.1%}',f'{v["boundary"]}／0'])+" |")
    goal="要求在新条件下逐项保留原成功，静动分别不增加碰撞，无越界及缺测。" if new else "要求两环境分别保留父策略全部原成功、碰撞不增、至少新增一项长距到达，无越界及缺测。"
    lines+=["",f"**预定门槛{result}。** "+goal,"",f"![逐项核对]({place}/PANEL.png)","",
            "## 逐项变化与移动柱暴露",""]
    for s in SCENES:
        v=data["changes"][s];before=data["summary"][s]["parent"];after=data["summary"][s]["new"]
        lines.append(f'- {LABELS[s]}保留 {len(v["retained"])}/{before["arrivals"]}，新增 {history.prev.task_list(v["gained"],t)}，丢失 {history.prev.task_list(v["lost"],t)}。碰撞从 {before["collisions"]} 次变为 {after["collisions"]} 次。')
    wall="达成" if data["wall_targets"] else "未达成"
    target="达成" if data["reaches_23"] else "未达成"
    lines+=["",f"长距扇区 4、6 静动全部到达目标{wall}。两种环境各至少 23/24 目标{target}。"]
    if not new:
        lines+=["","32 条短中距轨迹的感知包、实际动作和逐步物理记录均与父策略一致。"]
    dyn=data["summary"]["dynamic"]["new"]
    lines+=["",f'动态 {dyn["seen"]}/24 项的决策雷达扫到移动柱，其中 {dyn["seen_arrivals"]} 项安全到达。直接接触移动柱 {dyn["moving_contacts"]} 次。']
    if new:
        lines+=["","此处保留、新增、丢失均按原扇区和距离编号配对。静态和动态在每对任务共享新起点。该组单列，未合并原任务分母。"]
    lines+=["","## 长距各扇区","",
            "| 扇区 | 静态终局 | 动态终局 | 用时（秒，静／动） | 终距（米，静／动） | 扫到移动柱的决策数 | 静动同轨 |",
            "|---:|---|---|---:|---:|---:|---|"]
    def event(v):
        contacts="、".join(x.replace("real_rect_obs_","矩形 ").replace("real_circle_obs_","圆柱 ") for x in v["contacts"])
        return LABELS[v["outcome"]]+(" · "+contacts if contacts else "")
    for i in range(8):
        k=f"t502_field_sector{i}_offset3"
        a,b=(t[k][s]["new"] for s in SCENES)
        same=data["comparisons"][k]["static_dynamic"]["identical_pose_flags"]
        lines.append(f'| {i} | {event(a)} | {event(b)} | {a["elapsed_s"]:.3f}／{b["elapsed_s"]:.3f} | {a["final_m"]:.3f}／{b["final_m"]:.3f} | {b["moving_hit_packets"]} | {"是" if same else "否"} |')
    lines+=["",f"![长距原生轨迹]({place}/LONG_ROUTES.png)","","## 机制与边界",""]
    for i in (2,3,4,6,7):
        k=f"t502_field_sector{i}_offset3"
        v=t[k]["dynamic"]["new"]
        c=data["comparisons"][k]["static_dynamic"]
        same=c["identical_pose_flags"]
        diff="逐步位姿与终止标志相同" if same else f'首次动作分歧在第 {c["first_action_step"]} 步，共同运行时最大位置差 {c["max_separation_m"]:.3f} 米'
        lines.append(f'- 长距扇区 {i} 静动{diff}。动态{event(v)}，用时 {v["elapsed_s"]:.3f} 秒，车体参考点与移动柱中心最小间距 {v["closest_center_m"]:.3f} 米。')
    lines+=["","中心间距没有扣除整车和障碍物尺寸。扫描到移动柱本身不能证明主动避让。每个条件各一次，本轮没有新 PPO 更新，没有验证跨地图或跨训练种子泛化。","",
        f'本轮 {data["steps"]:,}／2,921,200 个原生物理步，8 个批次均通过独立进程审计。校核任务身份、起点、策略命令、步数、终局、动态障碍运动和回波。阶段服务及注册进程均退出。逐件本地 SHA-256 读回，远端待补。',"",
        f'[协议]({exp.PROTOCOL.name}) · [固定输入]({exp.DESIGN.name}) · [逐项结果]({place}/CHECKED_RESULTS.json) · [本地索引]({place}/LOCAL_READBACK.json) · [阶段计划](T895_ONWARD.md)',"",
        "| 批次 | 物理步 | 独审 | 逐件读回 |","|---|---:|---|---|"]
    for r in data["records"]:
        path=ROOT+"/memory_weighted_fork/"+r["name"]
        lines.append(f'| {r["name"]} | {r["steps"]:,} | [通过]({path}/AUDIT.json) | [{r["files"]} 件]({path}/LOCAL_READBACK.json) |')
    doc.write_text("\n".join(lines)+"\n")


def finalize(exp,out,doc,title,description,parent,arm_id,new_start=False,extra=()):
    with (fixed.RUNS/".stage_writer.lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert os.sched_getaffinity(0)<=base.leases.resource_sample()[0]
        data=collect(exp,parent,arm_id,new_start)
        out.mkdir(exist_ok=True)
        index=out/"LOCAL_READBACK.json"
        if index.exists():
            base.window.small.checked_members(index)
            assert read(out/"CHECKED_RESULTS.json")==json.loads(json.dumps(data,allow_nan=False))
            print("Rechecked",title,data["passed"])
            return
        base.write(out/"CHECKED_RESULTS.json",data)
        figures(data,out,title)
        report(data,out,doc,title,exp,description)
        files=[doc,Path(__file__).resolve(),exp.ENTRY,exp.PROTOCOL,exp.DESIGN,out/"CHECKED_RESULTS.json",
               out/"PANEL.png",out/"LONG_ROUTES.png",exp.REPORT/"LOCAL_READBACK.json",
               base.BASE/"training_geometry_inventory/main_result.json",*extra]
        files.extend(fixed.ROOT/r["index"] for r in data["records"])
        members=[dict(path=base.pin(p),bytes=p.stat().st_size,sha256=fixed.sha(p)) for p in dict.fromkeys(files)]
        base.write(index,dict(state="LOCAL_SHA256_READBACK_PASS",members=members,
                   bytes=sum(m["bytes"] for m in members),remote_readback=False))
        base.window.small.checked_members(index)
        print(json.dumps(dict(steps=data["steps"],passed=data["passed"],wall_targets=data["wall_targets"],reaches_23=data["reaches_23"],
                 results={s:data["summary"][s]["new"] for s in SCENES}),ensure_ascii=False))



if __name__=="__main__":
    finalize(side,side.OUT,base.DOC/"T895_OPEN_SIDE_RESULTS.md","T895 远距宽侧转向记忆",
             "冻结 T893 的驱动和循环主干，用初始左右雷达宽度差和底盘尺度提前改变远距转向，近障或接近目标时回到父读出。",
             "T893","new",extra=(side.PLAN,))
