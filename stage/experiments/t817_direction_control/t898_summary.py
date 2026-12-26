"""Recount from native terminal states and compare the shared successful tasks."""
from collections import Counter
from pathlib import Path
import fcntl, json, os, subprocess
import numpy as np
import t897_confirmation as conf
import t891_report as hist
from t888_dwell_report import checked

base,fixed,read=conf.base,conf.fixed,conf.read
OUT=fixed.RUNS/"t898_summary"
DOC=base.DOC/"T895_T898_SUMMARY.md"
REL="../../../runs/t817_direction_control"
SCENES={"static":"静态","dynamic":"动态"}
EVENT={"arrival":"到达","collision":"碰撞","timeout":"超时","boundary":"越界"}


def panel(folder):
    info=conf.audited(folder)
    counter=Counter()
    seen=set()
    identities=set()
    records=0
    budget=0
    indexes=[]
    for rec in info["records"]:
        index=fixed.ROOT/rec["index"]
        assert fixed.sha(index)==rec["index_sha256"]
        indexes.append(index)
        fold=index.parent
        audit,p=checked(fold)
        config=read(fixed.authorization(rec["name"]))
        conf.leases.verify_inputs(config)
        assert config["max_native"]==p["native_attempts"]==p["completed"]==6
        assert audit["audit_physics"]==0 and audit["update"] is None
        records+=len(read(index)["members"])
        budget+=config["max_physics"]
        for i,row in enumerate(audit["rows"]):
            record=read(fold/f"ATTEMPT_{i:02d}.json")
            spec=record["spec"]
            task,scene=spec["task"],spec["environment"]
            assert (task,scene) not in seen and record["id"]==config["row_ids"][i]
            assert row["task"]==task and row["environment"]==scene
            identities.add(record["policy"])
            seen.add((task,scene))
            ep=fold/f"roll_{i}/ep_00"
            raw=np.fromfile(ep/"physics.f64",dtype="<f8").reshape(-1,9)
            item=info["table"][task][scene]["new"]
            assert fixed.ROOT/item["trace"]==ep/"trace.npz"
            assert raw.shape[0]==item["steps"]==row["steps"]<=spec["limit"]
            assert not raw[:-1,3:7].any() and np.isfinite(raw).all()
            with np.load(ep/"trace.npz") as z:
                d=np.linalg.norm(raw[:,:2]-z["goal"],axis=1)
                boundary=bool(np.any(np.abs(raw[:,:2])>7.5))
                assert not (d[:-1]<=.20).any()
                contact=bool(z["contacts"].size)
                assert contact==bool(raw[-1,3]) and boundary==bool(raw[-1,6])
                event="boundary" if boundary else "collision" if contact else "arrival" if d[-1]<=.2 else "timeout"
                assert event==row["outcome"]==item["outcome"]
                if event=="timeout":
                    assert len(raw)==spec["limit"]
                if scene=="dynamic":
                    assert int(z["hits"].any(1).sum())==row["moving_hit_packets"]==item["moving_hit_packets"]
                counter[scene,event]+=1
    assert len(seen)==48 and identities=={info["policy"]} and budget==2921200
    for s in SCENES:
        m=info["summary"][s]["new"]
        assert [counter[s,k] for k in EVENT]==[m[k] for k in ("arrivals","collisions","timeouts","boundary")]
    return info,records,indexes


def distance_from_wall(xy,g):
    assert g["kind"]=="box" and g["quaternion"]==[1.,0.,0.,0.]
    return np.linalg.norm(np.maximum(0.,np.abs(xy-g["position"][:2])-g["size"][:2]),axis=1)


def quantify(data):
    geom=read(base.BASE/"training_geometry_inventory/main_result.json")["obstacles"]
    result={}
    for name,d in data.items():
        terms={}
        for s in SCENES:
            rows={k:v[s]["new"] for k,v in d["table"].items() if v["offset"]==3}
            wall={};duration=[];distance=[];encounters={}
            for k,v in rows.items():
                i=d["table"][k]["sector"]
                if s=="dynamic":
                    moving=hist.raw(v)
                    static=hist.raw(d["table"][k]["static"]["new"])
                    n=min(len(moving),len(static))
                    with np.load(fixed.ROOT/v["trace"]) as z:
                        rays=6*np.clip(z["states"][:,8:40].astype(float),0.,1.)
                        assert v["early_turn"]==float(z["actions"][0,1])
                        closest=float(np.linalg.norm(moving[:,:2]-moving[:,7:9],axis=1).min())
                        initial=float(np.linalg.norm(z["poses"][0,:2]-hist.ROSTER[k]["origin_xy"]))
                        assert min(closest,initial)==v["closest_center_m"]
                        encounters[str(i)]=dict(max_xy_gap_m=float(np.linalg.norm(moving[:n,:2]-static[:n,:2],axis=1).max()),
                            common_steps=n,initial_min_m=float(rays[0].min()),max_min_m=float(rays.min(1).max()),
                            closest_center_m=v["closest_center_m"],early_turn=v["early_turn"],
                            first_hit_step=v["first_hit_step"],hit_packets=v["moving_hit_packets"],
                            first_action_step=d["comparisons"][k]["static_dynamic"]["first_action_step"])
                if i in (4,6):
                    a=hist.raw(v)
                    wall[str(i)]=dict(event=v["outcome"],closest_m=float(distance_from_wall(a[:,:2],geom["real_rect_obs_9"]).min()),
                        elapsed_s=v["elapsed_s"],path_m=v["path_m"],hits=v["moving_hit_packets"])
                baseline=data["T893"]["table"][k][s]["new"]
                if v["outcome"]==baseline["outcome"]=="arrival":
                    duration.append(v["elapsed_s"]-baseline["elapsed_s"])
                    distance.append(v["path_m"]-baseline["path_m"])
            terms[s]=dict(wall=wall,encounters=encounters,common_successes=len(distance),
                 median_extra_m=float(np.median(distance)) if distance else None,
                 median_extra_s=float(np.median(duration)) if duration else None,
                 long_seen=sum(bool(v["moving_hit_packets"]) for v in rows.values()),
                 long_same=sum(d["comparisons"][k]["static_dynamic"]["identical_pose_flags"] for k in rows))
        result[name]=terms
    return result


def verify_gate(data,best):
    for label in ("T897","T898"):
        current=data[label]
        assert current["policy"]==data[best]["policy"] and current["different_starts"]
        for k,v in current["table"].items():
            for s in SCENES:
                assert v[s]["parent"]==data[best]["table"][k][s]["new"]
    def retained(ref,new):
        for s in SCENES:
            a,b=ref["summary"][s]["new"],new["summary"][s]["new"]
            if b["collisions"]>a["collisions"] or b["boundary"] or new["missing"]:
                return False
            for k,v in new["table"].items():
                if (v["offset"]<3 or ref["table"][k][s]["new"]["outcome"]=="arrival") and v[s]["new"]["outcome"]!="arrival":
                    return False
        return True
    gates=[retained(data[best],data[k]) for k in ("T897","T898")]
    assert gates==[data[k]["passed"] for k in ("T897","T898")]
    return all(gates)


def figure(data,best):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle,Rectangle
    from matplotlib.font_manager import FontProperties
    from matplotlib.lines import Line2D
    font=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    plt.rcParams.update({"font.family":font.get_name(),"text.color":"#16334a","axes.unicode_minus":False,
        "axes.edgecolor":"#c7d4da","xtick.color":"#556d79","ytick.color":"#556d79"})
    geom=read(base.BASE/"training_geometry_inventory/main_result.json")["obstacles"]
    fig,axs=plt.subplots(1,2,figsize=(11.5,6.75),facecolor="white")
    fig.subplots_adjust(top=.81,bottom=.13,left=.059,right=.974,wspace=.12)
    fig.text(.04,.927,"12.565 米    |    两个墙端任务的路线变化",size=16,weight="bold")
    fig.text(.04,.863,"原起点和原障碍运动。黑点为起点，绿星为目标，叉号为接触位置。红色矩形为 9 号障碍。",size=10.5)
    legends=[("T893 静态","#6b7280",":",2.6),("T893 动态","#a34b37","--",1.5),
             (best+" 静态","#00698d","-",2.7),(best+" 动态","#df7713","--",1.7)]
    if best=="T893":
        legends=legends[2:]
    for i,ax in zip([4,6],axs):
        k=f"t502_field_sector{i}_offset3"
        t=data[best]["table"][k]
        ax.set(aspect="equal",xlim=(-7.5,7.5),ylim=(-7.5,7.5),xticks=[-6,-3,0,3,6],yticks=[-6,-3,0,3,6])
        ax.tick_params(labelsize=8)
        ax.set_title(f"扇区 {i}    "+best+" 静态"+EVENT[t["static"]["new"]["outcome"]]+" · 动态"+EVENT[t["dynamic"]["new"]["outcome"]],size=11,pad=8)
        for name,obj in geom.items():
            x,y=obj["position"][:2];u,v=obj["size"][:2]
            art=Rectangle((x-u,y-v),2*u,2*v) if obj["kind"]=="box" else Circle((x,y),u)
            art.set(fc="#f1beb4" if name=="real_rect_obs_9" else "#dae4e6",
                    ec="#aa3b2c" if name=="real_rect_obs_9" else "#b0c0c8",lw=.8)
            ax.add_patch(art)
        a=hist.raw(t["dynamic"]["new"])[:,7:9]
        ax.plot(*a[::20].T,c="#8053a3",lw=3,zorder=2)
        for j,(label,c,ls,w) in enumerate(legends):
            item=data[label.split()[0]]["table"][k][list(SCENES)[j%2]]["new"]
            xy=hist.raw(item)[:,:2]
            ax.plot(*np.vstack([xy[::24],xy[-1]]).T,lw=w,ls=ls,c=c)
            if item["outcome"]!="arrival":
                ax.scatter(*xy[-1],s=54,c=c,marker="x" if item["outcome"]=="collision" else "s",lw=2,zorder=5)
        with np.load(fixed.ROOT/t["static"]["new"]["trace"]) as z:
            ax.scatter(*z["poses"][0,:2],c="#102d44",s=29,zorder=6)
            ax.scatter(*z["goal"],c="#108462",s=126,marker="*",zorder=6)
    handles=[Line2D([0],[0],label=n,color=c,ls=ls,lw=w) for n,c,ls,w in legends]
    handles.append(Line2D([0],[0],label="移动柱中心行程",color="#8053a3",lw=3))
    fig.legend(handles=handles,ncol=len(handles),loc="lower center",bbox_to_anchor=(.5,.028),frameon=False,fontsize=10)
    fig.savefig(OUT/"WALL_ROUTES.png",dpi=160)
    plt.close(fig)


def report(data,best,metrics,stable,total,attempts,files):
    def score(d,s):
        return d["summary"][s]["new"]
    def wall(d):
        return all(d["table"][f"t502_field_sector{i}_offset3"][s]["new"]["outcome"]=="arrival" for i in (4,6) for s in SCENES)
    rows=["# Stage 全场原任务和对称起点复验","",
      f"按原成功逐项保留规则冻结 **{best}**。两组相邻初姿稳定性门槛**{'通过' if stable else '未通过'}**。原场景与两组复验共用同一张地图，各自计分，不合并分母。","",
      "静态、动态各 24 项，三档各 8 项。到达要求距目标不超过 0.20 米且无接触或越界。下表的到达数按 5.204、9.617、12.565 米排列。","",
      "| 组别 | 环境 | 短／中／长到达 | 到达率 | 碰撞 | 超时 | 越界／缺测 |","|---|---|---|---|---:|---:|---|"]
    for name,d in data.items():
        for s in SCENES:
            v=score(d,s)
            group="／".join(str(v["groups"][str(g)].get("arrival",0)) for g in range(1,4))
            rows.append(f'| {name} | {SCENES[s]} | {group} | {v["arrivals"]}/24（{v["arrivals"]/24:.1%}） | {v["collisions"]} | {v["timeouts"]} | {v["boundary"]}／0 |')
    rows+=["","T895 使用初始雷达的左右空间差。T897 保持障碍运动，将起始位姿绕目标旋转 −0.30°。T898 旋转 +0.30° 并反转移动柱初速度。后者不能分离位姿和相位的效应。","",
        "## 重点任务与目标","",
        "| 组别 | 扇区 4 静／动 | 扇区 6 静／动 | 两边均 ≥23/24 | 长距动态见柱 | 长距静动同轨 |","|---|---|---|---|---:|---:|"]
    for name,d in data.items():
        cells=["／".join(EVENT[d["table"][f"t502_field_sector{i}_offset3"][s]["new"]["outcome"]] for s in SCENES) for i in (4,6)]
        ok=all(score(d,s)["arrivals"]>=23 for s in SCENES)
        m=metrics[name]["dynamic"]
        rows+=[f'| {name} | {cells[0]} | {cells[1]} | {"是" if ok else "否"} | {m["long_seen"]}/8 | {m["long_same"]}/8 |']
    rows+=["",f"![长距 4、6 的实测轨迹]({REL}/t898_summary/WALL_ROUTES.png)","",
      "雷达见柱按决策包实际回波统计。静动同轨要求逐步位姿与终止标志相同。更早绕开拥挤区域可能减少实际交互，不能从动态到达率直接推断学会预测。",""]
    if best=="T895":
        a,b=(metrics[k]["dynamic"] for k in ("T893",best))
        rows+=["### 早转与近障","",
               "新策略只根据第一包雷达保留左右可用空间差，远距离时偏向较开阔的一侧。下表列出原起点动态实测。转向为实际下发的归一化动作，距离从车体参考点量到墙面或柱心，均不代表外壳净距。","",
               "| 扇区 | 首次转向 T893 → T895 | 距 9 号墙最近（米） | 距移动柱中心最近（米） | T895 静动最大位置差（米） |",
               "|---|---:|---:|---:|---:|"]
        for i in ("2","3","4","6","7"):
            u,v=a["encounters"][i],b["encounters"][i]
            w=(f'{a["wall"][i]["closest_m"]:.2f} → {b["wall"][i]["closest_m"]:.2f}' if i in a["wall"] else "—")
            rows.append(f'| {i} | {u["early_turn"]:+.3f} → {v["early_turn"]:+.3f} | {w} | {u["closest_center_m"]:.2f} → {v["closest_center_m"]:.2f} | {v["max_xy_gap_m"]:.3f} |')
        h=b["encounters"]["7"]
        assert h["max_min_m"]<conf.side.RADIUS
        for s in SCENES:
            pair=data[best]["comparisons"]["t502_field_sector7_offset3"][s]
            assert pair["identical_pose_flags"] and pair["first_action_step"] is None
        rows+=["","静动最大位置差只在两条轨迹共同的物理步内按相同时刻计算。扇区 4、6 从第一步已改变转向，两种环境下都绕开了墙端。扇区 2 也提前绕开了原碰撞区域。这些表现支持提前选侧的解释，尚无法证明策略会预判移动柱。","",
               f'扇区 7 在 3.132 秒接触固定矩形 7。首包中央 32 束最小量距为 {h["initial_min_m"]:.3f} 米，全部决策的相同统计量均小于 {conf.side.RADIUS:.3f} 米。近障下新增转向权重始终为零，两侧动作和位姿均与 T893 逐步一致。',""]
    rows+=["### 两组相邻起点",""]
    for kind in (best,"T897","T898"):
        d=data[kind];dy=score(d,"dynamic")
        rows.append(f'- {kind} 动态任务共 {dy["seen"]}/24 项扫到移动柱，其中 {dy["seen_arrivals"]} 项到达，直接接触移动柱 {dy["moving_contacts"]} 次。')
        if kind in ("T897","T898"):
            for s in SCENES:
                changes=d["changes"][s]
                losses="、".join(str(d["table"][k]["sector"])+" 号扇区（"+format(d["table"][k]["distance_m"],".3f")+" 米）" for k in changes["lost"]) or "无"
                rows.append(f'  - {SCENES[s]}保留 {len(changes["retained"])}/{d["summary"][s]["parent"]["arrivals"]}，丢失项为{losses}。')
    rows+=["","### 长距逐项复验","",
        "每格为静态／动态。两次复验均使用相同的策略和任务编号，分别和保留策略的原始起点配对。","",
        "| 扇区 | 原起点 | −0.30° | +0.30° 与反向运动 |","|---|---|---|---|"]
    for i in range(8):
        k=f"t502_field_sector{i}_offset3"
        def outcome(label,s):
            row=data[label]["table"][k][s]["new"]
            end=EVENT[row["outcome"]]
            if row["contacts"]:
                end+="、".join(x.replace("real_circle_obs_","柱 ").replace("real_rect_obs_","墙 ") for x in row["contacts"])
            return end
        cells=["／".join(outcome(label,s) for s in SCENES) for label in (best,"T897","T898")]
        rows.append("| "+str(i)+" | "+" | ".join(cells)+" |")
    rows+=["","### 长距扇区 7 的起步差异","",
       "这里只比较静态，避免混入移动柱反向的影响。位置和朝向同时变化，无法单独识别哪一项起作用。","",
       "| 初态 | 起点 x、y（米） | 首包中央最小量距（米） | 首次转向 | 终局 | 用时（秒） |",
       "|---|---|---:|---:|---|---:|"]
    for label in (best,"T897","T898"):
        row=data[label]["table"]["t502_field_sector7_offset3"]["static"]["new"]
        with np.load(fixed.ROOT/row["trace"]) as z:
            x,y=z["poses"][0,:2]
            m=6*float(z["states"][0,8:40].min())
            rows.append(f'| {label} | {x:.3f}，{y:.3f} | {m:.3f} | {row["early_turn"]:+.3f} | {EVENT[row["outcome"]]} | {row["elapsed_s"]:.3f} |')
    rows+=["","三组首包最近量距都在近障区。正向微扰时量距较大、首个向右转向指令更强，车辆成功绕过 7 号矩形。原起点失败仍保留，不能把这次成功视为起步碰撞已解决。"]
    if best!="T893":
        rows+=["","同一原任务上，仅比较 T893 与保留策略都到达的长距记录。"]
        for s in SCENES:
            v=metrics[best][s]
            rows.append(f'- {SCENES[s]}共 {v["common_successes"]} 项，保留策略减去 T893 的路程差中位数为 {v["median_extra_m"]:+.3f} 米，用时差中位数为 {v["median_extra_s"]:+.3f} 秒。')
    rows+=["","## 证据","",f"本轮 {attempts} 次，共 {total:,} 物理步。{files:,} 件批次成员本地 SHA-256 读回通过，另核验原基线。远端未读回。各组没有新 PPO 更新，每个任务每种条件只执行一次。开发面板已知，位置扰动不构成未见地图或多训练种子的泛化证据。","",
           f"[预先计划](T895_ONWARD.md) · [复验协议](T897_T898_CONFIRMATION_PROTOCOL.md) · [逐项复核]({REL}/t898_summary/RECONCILED.json) · [本地读回]({REL}/t898_summary/LOCAL_READBACK.json)",""]
    for n,d in data.items():
        folder=(fixed.ROOT/d["table"]["t502_field_sector0_offset1"]["static"]["new"]["trace"]).parents[2]
        assert folder.name.startswith(n.lower())
        dr=locations()[n]
        rows+=[f'- {n} [独审汇总]({REL}/{dr.name}/CHECKED_RESULTS.json) · [逐项表]({REL}/{dr.name}/PANEL.png) · [长距轨迹]({REL}/{dr.name}/LONG_ROUTES.png)']
    DOC.write_text("\n".join(rows)+"\n")


def locations():
    _,_,_,refs=conf.selected()
    result={"T893":conf.side.REPORT,"T895":conf.side.OUT}
    if len(refs)>1:
        result["T896"]=refs[-1]
    return dict(result,T897=conf.MINUS_REPORT,T898=conf.PLUS_REPORT)


def main():
    with (fixed.RUNS/".stage_writer.lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(["systemctl","--user","list-units","--no-legend",
            "--state=active,activating,deactivating","stage-t89[5-9]-*"],text=True).strip()
        assert os.sched_getaffinity(0)<=conf.leases.resource_sample()[0]
        source,_,best,_=conf.selected()
        data={}
        files=total=attempts=0
        receipts=[conf.side.PLAN,conf.PROTOCOL,source.DESIGN,Path(__file__).resolve(),
                  Path(conf.__file__).resolve(),base.BASE/"training_geometry_inventory/main_result.json"]
        for label,path in locations().items():
            info,n,indexes=panel(path)
            assert info["steps"]==sum(r["steps"] for r in info["records"])
            assert n==sum(r["files"] for r in info["records"])
            assert len(indexes)==len(set(indexes))==8
            data[label]=info
            receipts.extend([path/"LOCAL_READBACK.json",path/"CHECKED_RESULTS.json",*indexes])
            if label!="T893":
                files+=n
                total+=info["steps"]
                attempts+=info["measured"]
        assert attempts==48*(len(data)-1)<=192 and total<=2921200*(len(data)-1)
        stable=verify_gate(data,best)
        metrics=quantify(data)
        target=all(data[k].get("reaches_23",False) and data[k].get("wall_targets",False)
                   for k in (best,"T897","T898"))
        result=dict(selected=best,policy=data[best]["policy"],stable=stable,both_targets_all_panels=target,
            attempts=attempts,steps=total,files=files,missing=0,remote_readback=False,metrics=metrics,
            panels={k:{f:v[f] for f in ("summary","changes","records","steps","policy","passed")} for k,v in data.items()})
        OUT.mkdir(exist_ok=True)
        index=OUT/"LOCAL_READBACK.json"
        archive=OUT/"RECONCILED.json"
        if index.exists():
            base.window.small.checked_members(index)
            assert read(archive)==json.loads(json.dumps(result,allow_nan=False))
        else:
            assert os.sched_getaffinity(0)<=conf.leases.resource_sample()[0]
            figure(data,best)
            report(data,best,metrics,stable,total,attempts,files)
            base.write(archive,result)
            receipts.extend([archive,OUT/"WALL_ROUTES.png",DOC])
            rows=[dict(path=base.pin(path),bytes=path.stat().st_size,sha256=fixed.sha(path))
                  for path in dict.fromkeys(receipts)]
            base.write(index,dict(state="LOCAL_SHA256_READBACK_PASS",members=rows,
                       bytes=sum(x["bytes"] for x in rows),remote_readback=False))
            base.window.small.checked_members(index)
        print({k:v for k,v in result.items() if k not in ("metrics","panels")})


if __name__=="__main__":
    main()
