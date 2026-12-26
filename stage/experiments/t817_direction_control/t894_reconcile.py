"""Read-only reclassification of the 144 episodes and T891 reference from native rows."""
from pathlib import Path
from collections import Counter
import os, fcntl
import numpy as np
import t894_transfer as stage
import t891_report as hist

fixed, base, read = stage.fixed, stage.base, stage.read
ROOT = fixed.ROOT
OUT = fixed.RUNS / "t894_comparison"
DOC = base.DOC / "T892_T894_COMPARISON.md"
SOURCES = {"T891":stage.temporal.REPORT, "T892":stage.clearance.PRECEDING,
           "T893":stage.PRECEDING, "T894":fixed.RUNS / "t894_transfer_report"}
SCENES = ("static", "dynamic")
EVENTS = {"arrival":"到达","collision":"碰撞","timeout":"超时","boundary":"越界","missing":"工程缺测"}
LABEL = {"static":"静态","dynamic":"动态"}


def check():
    reports, stats, files = {}, {}, []
    for kind, folder in SOURCES.items():
        index = folder / "LOCAL_READBACK.json"
        base.window.small.checked_members(index)
        data = reports[kind] = read(folder / "CHECKED_RESULTS.json")
        files.append(index)
        assert (data["measured"],data["missing"]) == ((46,2) if kind=="T894" else (48,0))
        counts, seen = {}, set()
        for rec in data["records"]:
            member = ROOT / rec["index"]
            assert fixed.sha(member) == rec["index_sha256"]
            base.window.small.checked_members(member)
            run = member.parent
            if "cold_index" in rec:
                assert kind=="T894" and fixed.sha(ROOT/rec["cold_index"])==rec["cold_index_sha256"]
                base.window.small.checked_members(ROOT/rec["cold_index"])
                assert read(run/"PROGRESS.json")["state"]=="INCOMPLETE"
            audit = read(ROOT/rec["audit"])
            assert audit["state"] == "AUDIT_PASS" and audit["audit_physics"] == 0
            for i,row in enumerate(audit["rows"]):
                job = read(run / f"ATTEMPT_{i:02d}.json")["spec"]
                k,s = job["task"],job["environment"]
                assert (k,s) not in seen and row["policy"] == data["policy"]
                seen.add((k,s))
                obj = data["table"][k][s]["lidar" if kind == "T891" else "new"]
                path = run / f"roll_{i}" / "ep_00" / "trace.npz"
                if obj["outcome"]=="missing":
                    assert kind=="T894" and row["outcome"]=="missing" and not path.exists()
                    a=np.fromfile(path.with_name("physics.f64"),dtype="<f8").reshape(-1,9)
                    assert not a[:,3:7].any() and len(a)==row["steps"]==obj["steps"]<job["limit"]
                    counts.setdefault(s,Counter())["missing"]+=1
                    continue
                assert path == ROOT / obj["trace"]
                a = np.fromfile(path.with_name("physics.f64"), dtype="<f8").reshape(-1,9)
                with np.load(path) as z:
                    d = np.linalg.norm(a[:,:2]-z["goal"],axis=1)
                    assert not (d[:-1] <= .2).any() and np.all(np.abs(a[:,:2]) <= 7.5)
                    assert len(a) == obj["steps"] == z["counts"].sum() <= job["limit"]
                    assert bool(z["contacts"].size) == bool(a[-1,3])
                    assert not a[:-1,3:7].any() and not a[-1,6]
                    event = "collision" if z["contacts"].size else "arrival" if d[-1] <= .2 else "timeout"
                    assert event == obj["outcome"] == row["outcome"]
                    assert event != "timeout" or len(a) == job["limit"]
                counts.setdefault(s,Counter())[event] += 1
        assert len(seen) == 48 and all(sum(counts[s].values()) == 24 for s in SCENES)
        stats[kind] = counts
    assert not reports["T892"]["passed"] and reports["T893"]["passed"]
    assert reports["T894"]["policy"] == reports["T893"]["policy"] and reports["T894"]["different_starts"]
    for k,t in reports["T894"]["table"].items():
        for s in SCENES:
            assert t[s]["parent"] == reports["T893"]["table"][k][s]["new"]
            for version in ("T892","T893"):
                assert reports[version]["table"][k][s]["parent"] == reports["T891"]["table"][k][s]["lidar"]
    return reports,stats,files


def encounter(data):
    result = {}
    for i in (3,2):
        k = f"t502_field_sector{i}_offset3"
        pair = data["table"][k]["dynamic"]
        old,new = [hist.raw(pair[a]) for a in ("parent","new")]
        assert len(old) <= len(new) and np.array_equal(old[:,7:9],new[:len(old),7:9])
        assert pair["parent"]["moving_contact"] and pair["parent"]["contacts"] == ["real_circle_obs_8"]
        gap = lambda a: np.linalg.norm(a[:,:2] - a[:,7:9], axis=1)
        item = data["comparisons"][k]["dynamic"]
        result[str(i)] = dict(tick=len(old),time_s=len(old)*.002,old_m=float(gap(old)[-1]),
                new_at_tick_m=float(gap(new)[len(old)-1]),new_min_m=float(gap(new).min()),
                first_action=item["first_action_step"],first_pose=item["first_native_pose_step"],
                first_scan=item["first_current_lidar_step"],first_post=pair["new"]["first_hit_step"])
    return result


def figure(data,detail):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import FontProperties
    font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    plt.rcParams.update({"font.family":font.get_name(),"text.color":"#1a3748","axes.unicode_minus":False,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#b9c9d2",
                         "xtick.color":"#485e70","ytick.color":"#485e70"})
    fig,axes=plt.subplots(1,2,figsize=(11,4.6))
    fig.subplots_adjust(top=.72,left=.075,right=.965,bottom=.245,wspace=.28)
    fig.text(.035,.9,"12.565 米动态任务   |   经过 8 号移动圆柱时的距离",size=16,weight="bold")
    fig.text(.037,.816,"相同起点和障碍运动。竖虚线标出 T891 碰撞时刻，点标出该时刻两版的实测距离。",size=10.5)
    for i,ax in zip((3,2),axes):
        v=detail[str(i)]
        pair=data["table"][f"t502_field_sector{i}_offset3"]["dynamic"]
        ax.set_title(f"扇区 {i}    T891 碰撞，T893 "+EVENTS[pair["new"]["outcome"]],loc="left",size=11.5,pad=9)
        ax.axvline(v["time_s"],lw=1,ls="--",color="#5a6e79")
        ax.grid(axis="y",alpha=.17)
        for arm,c,name in [("parent","#b44b28","T891"),("new","#006c80","T893")]:
            a=hist.raw(pair[arm])
            d=np.linalg.norm(a[:,:2]-a[:,7:9],axis=1)
            ticks=np.arange(1,len(d)+1)*.002
            ax.plot(ticks,d,lw=2.1,color=c,label=name)
            ax.scatter(v["time_s"],d[v["tick"]-1],s=33,zorder=4,fc=c,ec="white",lw=.65)
        ax.set(xlim=(v["time_s"]-7,v["time_s"]+4),ylim=(.49,2.25))
        ax.text(.02,.90,"%.3f 秒    %.3f → %.3f 米"%(v["time_s"],v["old_m"],v["new_at_tick_m"]),
                fontsize=9.3,transform=ax.transAxes,bbox=dict(fc="white",alpha=.9,ec="none",pad=2))
        ax.set_xlabel("时间（秒）",size=9)
    axes[0].set_ylabel("车体参考点至柱中心（米）",size=9)
    axes[0].legend(frameon=False,ncol=2,loc="upper right",bbox_to_anchor=(2.29,1.49),fontsize=10)
    fig.text(.037,.052,"距离未扣除车身和柱半径。是否碰撞由仿真接触记录判断，两条曲线在各自回合结束处截止。",size=9.5,color="#486373")
    fig.savefig(OUT/"POST_8.png",dpi=175)
    plt.close(fig)


def markdown(reports,stats,detail,steps):
    test=reports["T894"]
    def task_ids(items):
        return "、".join(f"{test['table'][k]['distance_m']:.3f} 米扇区 {test['table'][k]['sector']}" for k in items) or "无"
    rows=["# T502 全场结果和相邻起点复验","",
          "**保留 T893。** 原 24 对任务中，静态 21 项到达，动态 20 项到达。相对 T891，唯一改变终局的是 12.565 米动态扇区 3，碰撞转为到达。短、中距静态和动态均为 16/16。","",
          "每格依次为安全到达、碰撞、超时、工程缺测。每档均为 8 项，目标半径 0.20 米，均无越界。T894 使用 T893 的同一策略，另列新条件，不合并计分。","",
          "| 条件 | 环境 | 5.204 米 | 9.617 米 | 12.565 米 | 到达率 |","|---|---|---|---|---|---|"]
    for kind,r in reports.items():
        for s in SCENES:
            c=stats[kind][s]
            part=r["summary"][s]["lidar" if kind=="T891" else "new"]
            assert [c[k] for k in ("arrival","collision","timeout")]==[part.get(k,0) for k in ("arrivals","collisions","timeouts")]
            groups=["／".join(str(part["groups"][str(i)].get(k,0)) for k in ("arrival","collision","timeout","missing")) for i in (1,2,3)]
            label={"T891":"原基线","T892":"侧向接近量","T893":"前轮范围","T894":"新起点复验"}[kind]
            rows.append("| "+" | ".join([kind+" "+label,LABEL[s],*groups,f'{c["arrival"]}/24（{c["arrival"]/24:.1%}）'])+" |")
    rows+=["","T892 的一秒雷达变化特征使动态扇区 3 到达，但丢失动态扇区 0 和静态扇区 0、2。按保留门槛弃用。T893 从 T891 单独出发，利用前轮横向范围和近场量距调整转向。驱动读出、循环网络和原起点未改。两版都没有新增 PPO 更新。","",
           "## 同一路线编号在新条件下是否仍到达","",
           "**稳定性门槛"+("通过" if test["passed"] else "未通过")+"。** 第五批在核对线程亲和性时中断。长距扇区 3 的两条前缀均没有终局，无法确认原成功是否保留。起点绕目标逆时针旋转 0.5°，初始朝向同步旋转。动态组还将移动柱初速度反向。目标、距离、运动幅度和时限保持原值。"]
    for s in SCENES:
        a=test["changes"][s]
        v=test["summary"][s]
        rows+=["",f'- {LABEL[s]}保留 {len(a["retained"])}/{v["parent"]["arrivals"]}，新增 {task_ids(a["gained"])}，已确认丢失 {task_ids(a["lost"])}，缺测 {task_ids(a["missing"])}。']
    rows+=["","| 12.565 米扇区 | 原静态 | 原动态 | 新静态 | 新动态 |","|---:|---|---|---|---|"]
    def event(item):
        contacts="、".join(x.replace("real_rect_obs_","矩形 ").replace("real_circle_obs_","圆柱 ") for x in item["contacts"])
        return EVENTS[item["outcome"]]+(" · "+contacts if contacts else "")
    for i in range(8):
        t=test["table"][f"t502_field_sector{i}_offset3"]
        rows.append("| "+str(i)+" | "+" | ".join(event(t[s][a]) for a in ("parent","new") for s in SCENES)+" |")
    rows+=["","原起点扇区 7 静、动均在 3.132 秒碰到固定矩形 7。新起点平移约 10.96 厘米并旋转航向后两边均到达。静态对照本身已显示初姿敏感性。动态组同时改变了位姿和运动相位，两者的贡献无法分离。","",
           "## 为什么只多救回一个原动态任务","",
           "下图按同一物理步比较原任务 T891 与 T893。两条轨迹的移动柱位置在共同时间内逐步相同。","",
           "![与移动柱相遇](../../../runs/t817_direction_control/t894_comparison/POST_8.png)",""]
    for i,v in detail.items():
        rows+=[f'- 扇区 {i} 的转向在第 {v["first_action"]:,} 步首次分开，位姿在第 {v["first_pose"]:,} 步分开，雷达当前帧在第 {v["first_scan"]:,} 步分开。T893 首次扫到移动柱为第 {v["first_post"]:,} 步。原碰撞时刻 {v["time_s"]:.3f} 秒，参考点到柱中心的距离由 {v["old_m"]:.3f} 米变为 {v["new_at_tick_m"]:.3f} 米。']
    rows+=["","扇区 3 在看到移动柱前已改变路线，T893 后续最小中心距 0.747 米，107.936 秒到达。扇区 2 虽拉开约 5 厘米，两个版本在同一时刻仍发生接触。中心距离没有计入车体外形与朝向，不能当作安全余量。现有结果支持近场几何对路线有影响，尚不能据此断言学会预测动态障碍。","",
           "## 证据范围",""]
    for kind in ("T893","T894"):
        a=reports[kind]["summary"]["dynamic"]["new"]
        rows.append(f'- {kind} 的完整动态记录中有 {a["seen"]}/{24-a.get("missing",0)} 扫到移动柱，其中 {a["seen_arrivals"]} 项到达，直接接触移动柱 {a["moving_contacts"]} 次。')
    rows+=["",f"本轮 T892 至 T894 共 144 次验收，{steps:,} 个物理步。24 批均有独立进程冷审和原件本地 SHA-256 读回。另对本轮 142 条完整轨迹和 T891 的 48 条原轨迹，从逐步位姿、接触、目标和时限重算终局。2 条前缀单列缺测。没有新增优化器更新，每个条件只跑一次。复用同一地图，不能据此推断其他地图或多训练种子的成功率。旧远端 Release 曾返回 HTTP 422，本轮未完成远端读回。","",
           "[固定计划](T892_ONWARD.md) · [T891 基线](T891_LIDAR_RESULTS.md) · [T892 未采用方案](T892_TEMPORAL_RESULTS.md) · [T893 原任务](T893_CLEARANCE_RESULTS.md) · [T894 新条件](T894_TRANSFER_RESULTS.md) · [复核索引](../../../runs/t817_direction_control/t894_comparison/LOCAL_READBACK.json)"]
    DOC.write_text("\n".join(rows)+"\n")


def main():
    with (fixed.RUNS / ".stage_writer.lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert os.sched_getaffinity(0)<=stage.leases.resource_sample()[0]
        reports,stats,files=check()
        idx=OUT/"LOCAL_READBACK.json"
        if idx.exists():
            base.window.small.checked_members(idx)
            print("verified",stats)
            return
        OUT.mkdir(exist_ok=True)
        detail=encounter(reports["T893"])
        steps=sum(reports[k]["steps"] for k in ("T892","T893","T894"))
        figure(reports["T893"],detail)
        markdown(reports,stats,detail,steps)
        files += [DOC,Path(__file__).resolve(),OUT/"POST_8.png"]
        members=[dict(path=base.pin(p),bytes=p.stat().st_size,sha256=fixed.sha(p)) for p in files]
        base.write(idx,dict(state="LOCAL_SHA256_READBACK_PASS",members=members,remote_readback=False,
              bytes=sum(m["bytes"] for m in members),physical_steps_added=0,completed_episodes_rechecked=190,interrupted_prefixes=2,
              steps_in_three_panels=steps,counts=stats,encounters=detail))
        base.window.small.checked_members(idx)
        print("verified",steps,stats)


if __name__ == "__main__":
    main()
