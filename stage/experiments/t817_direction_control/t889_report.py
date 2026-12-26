"""Read back the fixed T889 panel and compare each arm with the same T786 task."""
from collections import Counter
from pathlib import Path
import json
import subprocess
import t889_resume as resume
import dynamic_t502_window_recovery as archived_window

import numpy as np

import t889_horizon as trial
from t888_dwell_report import checked, measures

base = trial.base
read = base.read
OUT = base.fixed.RUNS / "t889_horizon_report"
DOC = base.DOC / "T889_HORIZON_RESULTS.md"
SCENES = ("static", "dynamic")
MODELS = ("T786", *trial.ARMS)
LABELS = {"T786":"冻结 T786", "reset":"40 秒截断", "continuous":"连续采样",
          "static":"静态", "dynamic":"动态", "arrival":"到达", "collision":"碰撞",
          "timeout":"超时", "boundary":"越界", "truncated":"截断"}
OUTCOMES = ("arrival", "collision", "timeout", "boundary")
DISTANCE = {1: "5.204", 2: "9.617", 3: "12.565"}


def check_block(name, design):
    run = trial.folder(name)
    audit_run = run
    if name == resume.SOURCE:
        base.window.small.checked_members(run / "LOCAL_READBACK.json")
        p = read(run / "PROGRESS.json")
        assert p["state"] == "INCOMPLETE" and not (run / "AUDIT.json").exists()
        identities = [(p["supervisor"], p["startticks"])]
        identities.extend((w["pid"], w["startticks"]) for w in p["workers"].values())
        assert all(base.fixed.base.service.startticks(pid) != ticks for pid, ticks in identities)
        audit_run = resume.COLD_RUN
        archived, cold = checked(audit_run)
        assert cold["native_attempts"] == cold["steps_recorded"] == archived["physics"] == 0
        assert archived["source"] == name and p["steps_recorded"] == archived["archived_steps"] == 207532
        cold_config = read(base.fixed.authorization(resume.COLD))
        base.leases.verify_inputs(cold_config)
        assert cold_config["max_physics"] == cold_config["max_native"] == 0
        a = dict(archived, physics=archived["archived_steps"], recovery_physics=0)
    else:
        a, p = checked(run)
    config = read(base.fixed.authorization(name))
    base.leases.verify_inputs(config)
    assert config["name"] == name and config["unit"] == base.window.unit(name)
    receipt = read(run / "LOCAL_READBACK.json")
    expected = {base.pin(path) for path in run.rglob("*") if path.is_file() and path.name != "LOCAL_READBACK.json"}
    expected.add(base.pin(base.fixed.authorization(name)))
    assert {m["path"] for m in receipt["members"]} == expected
    jobs = design["blocks"][name]
    assert p["native_attempts"] == p["completed"] == len(jobs)
    assert p["max_physics"] == config["max_physics"] == sum(j["limit"] for j in jobs)
    assert a["audit_physics"] == 0 and a["physics"] <= p["max_physics"]
    assert a["physics"] == sum(r["steps"] for r in a["rows"])
    assert receipt["bytes"] <= config["own_bytes"]
    for i, job in enumerate(jobs):
        attempt = read(run / f"ATTEMPT_{i:02d}.json")
        assert attempt["id"] == config["row_ids"][i] and attempt["spec"] == job
        assert attempt["policy"] == a["rows"][0]["policy"]
        ready = read(run / f"READY_{8+i}.json")
        if name in trial.TRAIN:
            ref = design["roots"][job["task"]]["reset"]
        else:
            card = design["cards"][job["task"]]
            ref = card["job"]["initial_contract"]
            assert ref == card["reset"]
        worker = p["workers"][str(8+i)]
        assert ready["steps"] == 0 and (ready["pid"],ready["startticks"]) == (worker["pid"],worker["startticks"])
        assert all(ready["resets"][str(i)][k] == value for k,value in ref.items())
    stats = dict(name=name, steps=a["physics"], audit=base.pin(audit_run / "AUDIT.json"),
                 index=base.pin(run / "LOCAL_READBACK.json"), files=len(receipt["members"]),
                 index_sha256=base.fixed.sha(run / "LOCAL_READBACK.json"))
    if audit_run != run:
        cold_index = audit_run / "LOCAL_READBACK.json"
        stats.update(cold_index=base.pin(cold_index), cold_index_sha256=base.fixed.sha(cold_index),
                     cold_files=len(read(cold_index)["members"]), original_state=p["state"])
    return a, stats


def check_training(design):
    audits, digest, logs = {}, {}, []
    for name in trial.TRAIN:
        audit, record = check_block(name, design)
        logs.append(record)
        jobs = design["blocks"][name]
        arm, batch = jobs[0]["arm"], jobs[0]["batch"]
        update = audit["update"]
        source = design["initial"] if batch == 1 else digest[arm]
        assert update["initial"] == source and all(r["policy"] == source for r in audit["rows"])
        assert update["checkpoint"] == base.fixed.sha(trial.folder(name) / "trained.pt")
        assert update["actor_updates"] == 4 and update["value_updates"] == 16
        assert audit["physics"] == 207532
        for i, job in enumerate(jobs):
            rows = [r for r in audit["rows"] if r["slot"] == i]
            assert sum(r["steps"] for r in rows) == job["limit"]
            assert all(r["task"] == job["task"] and r["seed"] == job["seed"] for r in rows)
            assert all(r["steps"] <= job["episode_cap"] for r in rows)
            for r in rows:
                if r["outcome"] == "truncated":
                    assert r["steps"] == job["episode_cap"] or r["slot_steps"] == job["limit"]
        digest[arm] = update["final"]
        audits[name] = audit
    assert audits[trial.TRAIN[1]]["matched_first_batch"]
    for batch in (1, 2):
        pairs = [design["blocks"][f"t889_{arm}_b{batch}"] for arm in trial.ARMS]
        for left, right in zip(*pairs, strict=True):
            assert all(left[k] == right[k] for k in ("limit","task","batch","seed"))
    return audits, digest, logs


def read_panel(design, digest, logs):
    roster = {r["id"]: r for r in read(base.ref.ROSTER)["rows"]}
    dynamic = {r["id"]: r["new"] for r in read(base.window.RESULTS)["rows"]}
    assert set(roster) == set(dynamic) == set(design["cards"]) and len(roster) == 24
    archived = {}
    for block in base.window.BLOCKS:
        folder = archived_window.folder(block)
        base.window.small.checked_members(folder / "LOCAL_READBACK.json")
        record = read(folder / "AUDIT.json")
        assert record["state"] == "AUDIT_PASS"
        for i, r in enumerate(record["rows"]):
            key = r["id"]
            assert key not in archived and dynamic[key] == r
            ep = folder / f"episode_{i:02d}.npz"
            assert base.fixed.sha(ep) == r["sha256"]
            assert base.fixed.sha(folder / f"PHYSICS_{i:02d}.f64") == r["physics_sha256"]
            archived[key] = dict(r, trace=base.pin(ep))
    assert set(archived) == set(roster)
    table = {}
    for task, card in design["cards"].items():
        ref = card["baseline"]
        assert base.fixed.sha(base.fixed.ROOT / ref["source"]) == ref["sha256"]
        assert card["dynamic"] == dynamic[task]["outcome"]
        with np.load(base.fixed.ROOT / ref["source"]) as archive:
            distance = float(np.linalg.norm(archive["poses"][0,:2] - archive["goal"]))
            assert abs(distance - float(DISTANCE[roster[task]["offset"]])) < .0006
            final = float(np.linalg.norm(archive["last_pose"][:2] - archive["goal"]))
        table[task] = dict(sector=roster[task]["sector"], offset=roster[task]["offset"],
                           distance_m=distance, static={"T786": dict(outcome=ref["outcome"],
                           steps=ref["steps"], final_m=final, trace=ref["source"])},
                           dynamic={"T786": archived[task]})
    for name in trial.TEST:
        audit, record = check_block(name, design)
        logs.append(record)
        assert len(audit["rows"]) == 6 and audit["update"] is None
        for i, (job, row) in enumerate(zip(design["blocks"][name], audit["rows"], strict=True)):
            task, arm, scene = job["task"], job["arm"], job["environment"]
            assert row["policy"] == digest[arm] and row["seed"] is None
            assert all(row[k] == job[k] for k in ("task", "arm", "environment"))
            assert arm not in table[task][scene] and row["outcome"] in OUTCOMES
            run = trial.folder(name)
            item = measures(run, i, row, roster[task])
            ep = run / f"roll_{i}/ep_00"
            raw = np.fromfile(ep / "physics.f64", dtype="<f8").reshape(-1,9)
            flags = raw[-1,3:7].astype(bool)
            event = "boundary" if flags[3] else "collision" if flags[0] else "arrival" if flags[1] else "timeout"
            assert event == row["outcome"] and flags.any() and not raw[:-1,3:7].any()
            assert len(raw) == row["steps"] and row["steps"] <= job["limit"]
            assert event != "timeout" or len(raw) == job["limit"]
            assert event != "arrival" or item["final_m"] <= .20
            assert abs(item["final_m"] - row["final_m"]) < 1e-12
            if scene == "static":
                assert not raw[:,7:].any()
                item["window_counts"] = Counter(w["status"] for w in row["windows"])
                item["sustained"] = sum(w.get("sustained", False) for w in row["windows"])
            else:
                with np.load(ep / "trace.npz") as z:
                    assert z["hits"].shape == (len(z["counts"]), 48)
                    assert int(z["hits"].any(1).sum()) == row["moving_hit_packets"]
            table[task][scene][arm] = item
    assert len({r["name"] for r in logs}) == len(trial.ALL)
    assert all(set(r[s]) == set(MODELS) for r in table.values() for s in SCENES)
    return table


def summarize(table):
    summary = {}
    for scene in SCENES:
        summary[scene] = {}
        for arm in MODELS:
            rows = {task:r[scene][arm] for task,r in table.items()}
            before = {k for k,r in table.items() if r[scene]["T786"]["outcome"] == "arrival"}
            reached = {k for k,r in rows.items() if r["outcome"] == "arrival"}
            groups = {}
            for off in DISTANCE:
                selected = [r for k,r in rows.items() if table[k]["offset"] == off]
                assert len(selected) == 8
                groups[off] = Counter(r["outcome"] for r in selected)
            result = dict(groups=groups, retained=sorted(before & reached), lost=sorted(before-reached),
                          gained=sorted(reached-before), steps=sum(r["steps"] for r in rows.values()),
                          arrivals=len(reached), collisions=sum(r["outcome"]=="collision" for r in rows.values()))
            if scene == "dynamic":
                key = "policy_packets_with_hit" if arm == "T786" else "moving_hit_packets"
                result.update(exposed=sum(r[key]>0 for r in rows.values()),
                              moving_contacts=sum(r["moving_contact"] for r in rows.values()))
            elif arm != "T786":
                result.update(sustained=sum(r["sustained"] for r in rows.values()),
                              comparable=sum(r["window_counts"]["comparable"] for r in rows.values()),
                              wall_ends=sum(bool(r["wall_ends"]) for r in rows.values()))
            summary[scene][arm] = result
    return summary


def first_difference(a, b):
    n = min(len(a), len(b))
    assert a.dtype == b.dtype and a.shape[1:] == b.shape[1:]
    aa = np.ascontiguousarray(a[:n]).view('u1').reshape(n,-1)
    bb = np.ascontiguousarray(b[:n]).view('u1').reshape(n,-1)
    rows = np.flatnonzero((aa != bb).any(axis=1))
    return int(rows[0]) if len(rows) else None


def compare(first, second):
    paths = [base.fixed.ROOT / d["trace"] for d in (first,second)]
    raw = [np.fromfile(path.with_name("physics.f64"), dtype="<f8").reshape(-1,9) for path in paths]
    n = min(map(len,raw))
    with np.load(paths[0]) as left, np.load(paths[1]) as right:
        for k in ("initial","goal","scene"):
            base.equal(left[k],right[k])
        base.equal(left["poses"][0],right["poses"][0])
        def stamp(u,v):
            i = first_difference(u,v)
            return i*100 if i is not None else None
        lidar = stamp(left["states"][:,:48],right["states"][:,:48])
        packet = stamp(left["states"],right["states"])
        action = stamp(left["actions"],right["actions"])
        pose = first_difference(raw[0][:,:3],raw[1][:,:3])
        sep = np.linalg.norm(raw[0][:n,:2]-raw[1][:n,:2],axis=1)
        return dict(first_current_lidar_step=lidar,first_packet_step=packet,first_action_step=action,
                    first_native_pose_step=pose+1 if pose is not None else None,
                    common_steps=n,max_separation_m=float(sep.max()),
                    identical_pose_flags=first["native_pose_flags_sha256"]==second["native_pose_flags_sha256"],
                    outcome=[first["outcome"],second["outcome"]])


def details(table, design, training, summary):
    comparisons, changes, gate = {}, {}, {}
    for key, row in table.items():
        comparisons[key] = dict(
            static_to_dynamic={m:compare(row["static"][m],row["dynamic"][m]) for m in trial.ARMS},
            reset_to_continuous={s:compare(row[s]["reset"],row[s]["continuous"]) for s in SCENES})
        for scene in SCENES:
            for arm in trial.ARMS:
                item = row[scene][arm]
                path = base.fixed.ROOT / item["trace"]
                with np.load(path) as z:
                    data = np.fromfile(path.with_name("physics.f64"),dtype="<f8").reshape(-1,9)
                    poses = np.vstack([z["poses"][0],data[:,:3]])
                    distances = np.linalg.norm(z["goal"] - poses[:,:2],axis=1)
                    assert abs(row["distance_m"]-distances[0]) < 1e-12
                    entry = np.flatnonzero(distances <= .5)
                    metre = np.flatnonzero(distances <= 1.)
                    angles = np.arctan2(*(z["goal"] - poses[:,:2]).T[::-1])-poses[:,2]
                    headings = np.abs(np.degrees((angles+np.pi)%(2*np.pi)-np.pi))
                    item.update(first_radar_min_m=float(z["states"][0,:48].min())*6,
                                closest_step=int(distances.argmin()), elapsed_s=.002*len(data),
                                first_m_step=int(metre[0]) if len(metre) else None,
                                heading_at_m_deg=float(headings[metre[0]]) if len(metre) else None,
                                first_half_m_step=int(entry[0]) if len(entry) else None,
                                heading_at_half_m_deg=float(headings[entry[0]]) if len(entry) else None,
                                net_speed_cm_s=100*(distances[0]-distances[-1])/(.002*len(data)),
                                required_cm_s=100*(distances[0]-.2)/(.002*design["cards"][key]["job"]["case"]["step_cap"]),
                                distance_40s_m=float(distances[20000]) if len(data)>=20000 else None)
                    if scene=="dynamic":
                        hits=np.flatnonzero(z["hits"].any(axis=1))
                        item["first_hit_step"]=int(hits[0])*100 if len(hits) else None
                        item["last_hit_step"]=int(hits[-1])*100 if len(hits) else None
    for scene in SCENES:
        results=summary[scene]
        changes[scene] = dict(
            gained=[k for k,r in table.items() if r[scene]["reset"]["outcome"]!="arrival"
                    and r[scene]["continuous"]["outcome"]=="arrival"],
            lost=[k for k,r in table.items() if r[scene]["reset"]["outcome"]=="arrival"
                  and r[scene]["continuous"]["outcome"]!="arrival"],
            transitions={k:comparisons[k]["reset_to_continuous"][scene]["outcome"]
                         for k,r in table.items() if r[scene]["reset"]["outcome"]!=r[scene]["continuous"]["outcome"]})
        for model in trial.ARMS:
            s=results[model]
            s["passed"]=bool(s["groups"][3]["arrival"] and not s["lost"]
                              and s["collisions"]<=results["T786"]["collisions"])
            s["missing"]=0
            s["long_identical_static_dynamic"]=sum(v["static_to_dynamic"][model]["identical_pose_flags"]
                    for k,v in comparisons.items() if table[k]["offset"]==3)
    for model in trial.ARMS:
        gate[model]=all(summary[scene][model]["passed"] for scene in SCENES)
    prior=read(base.DOC / "T887_CLEARANCE_REWARD_DYNAMIC_RESULTS.json")["static"]
    focus="t502_field_sector7_offset2"
    assert prior["gained"]==[focus] and prior["arms"]["clearance"][focus]["outcome"]=="arrival"
    control={}
    for arm in trial.ARMS:
        long_rows=[]
        for batch in (1,2):
            name=f"t889_{arm}_b{batch}"
            rows=training[name]["rows"]
            for row in rows:
                if row["slot"] not in (0,1):
                    continue
                ep=trial.folder(name)/f'roll_{row["slot"]}/ep_{row["episode"]:02d}'
                with np.load(ep/"trace.npz") as z:
                    data=np.fromfile(ep/"physics.f64",dtype="<f8").reshape(-1,9)
                    long_rows.append(dict(batch=batch, root=row["task"], outcome=row["outcome"],
                       steps=row["steps"], contacts=row["contacts"], final_m=row["final_m"],
                       first_radar_min_m=float(z["states"][0,:48].min())*6, trace=base.pin(ep/"trace.npz"),
                       after_40s_steps=max(0,len(data)-20000), at_40s_m=float(np.linalg.norm(data[19999,:2]-z["goal"]))
                       if len(data)>=20000 else None))
        assert sum(r["steps"] for r in long_rows)==335064
        control[arm]=dict(episodes=long_rows, outcomes=Counter(r["outcome"] for r in long_rows),
                          after_40s_steps=sum(r["after_40s_steps"] for r in long_rows))
    return dict(pairwise=comparisons, changes=changes, passed=gate,
                t887_extra_static_retained={a:table[focus]["static"][a]["outcome"]=="arrival" for a in trial.ARMS},
                long_training=control)


def validate():
    design = read(trial.DESIGN)
    amended = read(resume.DESIGN)
    assert design["order"]==trial.ALL and len(design["inputs"])==452
    assert read(base.ref.STATIC)["model"]==design["initial"]==read(base.window.PANEL)["model"]
    assert all(design[k]==amended[k] for k in ("roots","cards","initial","order"))
    assert all(amended["blocks"][k]==v for k,v in design["blocks"].items())
    base.leases.verify_inputs(amended)
    audits, digest, logs=check_training(design)
    table=read_panel(design,digest,logs)
    summary=summarize(table)
    stats=details(table,design,audits,summary)
    training_steps=sum(a["physics"] for a in audits.values())
    panel_steps=sum(summary[s][a]["steps"] for s in SCENES for a in trial.ARMS)
    assert training_steps==830128 and panel_steps<=5842400
    assert sum(x["steps"] for x in logs)==training_steps+panel_steps
    assert sum(len(a["rows"]) for a in audits.values())<=256
    assert not subprocess.check_output(["systemctl","--user","list-units","--no-legend",
            "--state=active,activating,deactivating","stage-t889-*"],text=True).strip()
    return dict(status="T889_AUDITED", training_steps=training_steps, panel_steps=panel_steps,
                measured=96, missing=0, summary=summary, model_hashes=digest, table=table,
                training=audits, records=logs, remote_readback=False, **stats)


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
    fig.text(.048,.947,"T889    同一任务下，两种采样方式保住了哪些到达？",fontsize=18,weight="bold")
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
    fig.text(.048,.044,"每组训练 415,064 物理步，测试各 24 项静态和 24 项动态。历史基线复用既有独审记录。",fontsize=10,color="#54707c")
    fig.savefig(OUT/"PANEL.png",dpi=165)
    plt.close(fig)

    fig=plt.figure(figsize=(12,6.3),facecolor="white")
    fig.text(.05,.92,"12.565 米    训练中的碰撞与全场失败发生在哪里？",fontsize=17,weight="bold")
    left=fig.add_axes([.062,.175,.365,.63])
    geometry=read(base.BASE/"training_geometry_inventory/main_result.json")
    assert geometry["identity"]["scene_sha256"]==read(trial.DESIGN)["cards"]["t502_field_sector7_offset3"]["reset"]["scene_sha256"]
    for name,obj in geometry["obstacles"].items():
        x,y=obj['position'][:2]
        u,v=obj['size'][:2]
        if obj["kind"]=="box":
            left.add_patch(Rectangle((x-u,y-v),2*u,2*v,fc="#b7c6cb",ec="#8ea2aa",lw=.65))
        else:
            left.add_patch(Circle((x,y),u,fc="#d7e1e4",ec="#aabac1",lw=.65))
    left.text(2.45,.22,"3 号矩形",size=10,color="#526871")
    left.text(3.26,-3.2,"7 号矩形",size=10,color="#526871",rotation=90,ha="center",va="center")
    for i,row in enumerate(data["long_training"]["continuous"]["episodes"]):
        if row["root"]!="long_right" or row["outcome"]!="collision":
            continue
        p=base.fixed.ROOT / row["trace"]
        xy=np.fromfile(p.with_name("physics.f64"),dtype="<f8").reshape(-1,9)[:,:2]
        left.plot(*xy[::18].T,color="#007e73",lw=1.3,alpha=.72)
        left.plot(*xy[-1],marker="x",color="#007e73",ms=7,mew=1.6)
        left.plot(*xy[0],marker="o",color="#007e73",ms=4)
    row=data["table"]["t502_field_sector7_offset3"]["static"]["continuous"]
    path=base.fixed.ROOT/row["trace"]
    arr=np.fromfile(path.with_name("physics.f64"),dtype="<f8").reshape(-1,9)
    left.plot(*arr[:,:2].T,color="#be4829",lw=2.6)
    left.plot(*arr[0,:2],marker="o",color="#be4829",ms=5)
    left.plot(*arr[-1,:2],marker="x",color="#be4829",ms=8,mew=2)
    left.annotate("全场原起点\n扇区 7",xy=arr[0,:2],xytext=(2.25,-4.8),color="#a0381c",
                  arrowprops=dict(arrowstyle="-",color="#be4829",lw=1),size=10)
    left.text(5.3,-4.85,"训练起点",color="#007569",size=10)
    left.text(4.83,-1.43,"训练轨迹",color="#007569",size=10)
    left.set(xlim=(1.83,6.8),ylim=(-5.35,.74),xlabel="横坐标（米）",ylabel="纵坐标（米）")
    left.set_aspect("equal",adjustable="box")
    left.set_title("连续组 · 右侧训练起点与静态扇区 7",loc="left",fontsize=12,pad=12)
    for i,sector in enumerate((2,4)):
        ax=fig.add_axes([.515,.55-.371*i,.445,.243])
        task=f"t502_field_sector{sector}_offset3"
        for model,c,style in zip(MODELS,("#8c9ea9","#ac541c","#007e73"),(":","--","-")):
            item=data["table"][task]["static"][model]
            with np.load(base.fixed.ROOT/item["trace"]) as z:
                xy=np.vstack((z["poses"][:,:2],z["last_pose"][:2]))
                distance=np.linalg.norm(xy-z["goal"],axis=1)
                t=np.r_[0,z["counts"].cumsum()]*.002
            ax.plot(t,distance,style,lw=2 if model=="continuous" else 1.6,color=c,label=LABELS[model])
        ax.set(xlim=(0,170),ylim=(0,13.55),xticks=[0,40,80,120,160],yticks=[0,4,8,12])
        ax.grid(axis="y",color="#e1e8ea",lw=.7)
        ax.plot([0,167.532],[12.564761642,.20],lw=1,ls="-.",color="#8393a3",label="匀速达标参考")
        ax.set_title(f"静态扇区 {sector} · 目标余距（米）",loc="left",fontsize=12,pad=7)
        if not i:
            ax.legend(loc="lower left",frameon=False,ncol=2,fontsize=8.5,handlelength=2.5)
        else:
            ax.set_xlabel("仿真时间（秒）")
    fig.text(.05,.045,"左图的圆点为起点，叉号为发生接触时的车体参考点。右图的灰色点划线表示在时限内进入 0.20 米半径所需的平均净进度。",size=10,color="#496370")
    fig.savefig(OUT/"LONG_DIAGNOSIS.png",dpi=170)
    plt.close(fig)


def task_label(key):
    return f"{DISTANCE[int(key[-1])]} 米扇区 {int(key[-9])}"


def names(keys):
    return "、".join(task_label(k) for k in keys) or "无"


def report(data):
    summary, table = data["summary"],data["table"]
    out = "../../../runs/t817_direction_control/t889_horizon_report"
    runs = "../../../runs/t817_direction_control/memory_weighted_fork"
    lines=["# T889 等步数对照｜40 秒截断与连续采样","",
           "两组都从 T786 出发，用相同的正常开发起点、分槽噪声种子和 PPO 参数训练。只改变长距回合在 40 秒处是否强制重置。每组 415,064 个静态物理步、8 次策略和 32 次价值更新。冻结末模型后，每组从全场原起点跑 24 对静态、动态任务。","",
           "## 全场验收","",
           "每个距离固定 8 项，格内依次为安全到达／碰撞／超时。保留按同环境、同任务的 T786 成功集合逐个核验。","",
           "| 环境 | 模型 | 5.204 米 | 9.617 米 | 12.565 米 | 总到达 | 原成功保留 | 越界／缺测 |",
           "|---|---|---|---|---|---:|---:|---:|"]
    for scene in SCENES:
        for m in MODELS:
            result=summary[scene][m]
            counts=["／".join(str(g[x]) for x in OUTCOMES[:3]) for g in result["groups"].values()]
            boundary=sum(g["boundary"] for g in result["groups"].values())
            lines.append("| " + " | ".join([LABELS[scene],LABELS[m],*counts,f'{result["arrivals"]}/24',
                     f'{len(result["retained"])}/{summary[scene]["T786"]["arrivals"]}',f'{boundary}／0'])+" |")
    lines+=["", f"![全场逐项终局]({out}/PANEL.png)", "",
             "通过条件为两种环境各至少一次长距安全到达，保住各自 T786 的全部成功，且各自总碰撞数不增加。"]
    for m in trial.ARMS:
        desc="通过" if data["passed"][m] else "未通过"
        lines+=["",f"**{LABELS[m]}{desc}联合门槛。** " + " ".join(
              f'{LABELS[s]}相对 T786 新增 {names(summary[s][m]["gained"])}，丢失 {names(summary[s][m]["lost"])}。' for s in SCENES)]
    lines+=["","连续组相对截断组的到达变化如下。",""]
    for s,c in data["changes"].items():
        lines.append(f'- {LABELS[s]}新增 {names(c["gained"])}，丢失 {names(c["lost"])}。全部终局发生变化的任务共 {len(c["transitions"])} 项。')
    gain_key="t502_field_sector0_offset2"
    gain=table[gain_key]["static"]
    assert all(gain[m]["outcome"]=="timeout" for m in ("reset","T786"))
    assert gain["continuous"]["outcome"]=="arrival"
    assert all(data["pairwise"][gain_key]["static_to_dynamic"][m]["identical_pose_flags"]
               and table[gain_key]["dynamic"][m]["moving_hit_packets"]==0 for m in trial.ARMS)
    lines+=["","## 9.617 米扇区 0 的新增到达","",
          f'截断组与连续组首次进入距目标 1 米时，车头与目标方向的绝对夹角分别为 {gain["reset"]["heading_at_m_deg"]:.1f}°、{gain["continuous"]["heading_at_m_deg"]:.1f}°。截断组最近仅到 {gain["reset"]["closest_m"]:.3f} 米，随后远离目标并超时。连续组在第 {gain["continuous"]["steps"]:,} 步（{gain["continuous"]["elapsed_s"]:.3f} 秒）进入 0.20 米半径。该任务两组均未在决策雷达中命中移动柱，各自静动原生位姿与终止标志完全一致。它支持同任务末段对正改善，不能作为应对移动柱的独立成功证据。',"",
          "## 9.617 米扇区 7 的保留情况","",
            "T786 在这个任务静态超时、动态到达。T887 静态曾到达，动态超时。下表给出本轮从正常起点出发的原生读数。","",
            "| 环境 | 模型 | 终局 | 最近目标距离（米） | 最近时刻（秒） | 首次进入半米的目标偏角 | 移动柱命中决策数 |",
            "|---|---|---|---:|---:|---:|---:|"]
    focus="t502_field_sector7_offset2"
    for s in SCENES:
        for m in trial.ARMS:
            x=table[focus][s][m]
            ang=x["heading_at_half_m_deg"]
            txt=f"{ang:.1f}°" if ang is not None else "未进入"
            lines.append(f'| {LABELS[s]} | {LABELS[m]} | {LABELS[x["outcome"]]} | {x["closest_m"]:.6f} | {x["closest_step"]*.002:.3f} | {txt} | {x["moving_hit_packets"]} |')
    lines+=["","## 12.565 米的八个扇区","",
         "每个箭头左侧为截断组，右侧为连续组。终距是终止时车体参考点到目标的距离。","",
         "| 扇区 | 静态终局 | 动态终局 | 静态终距（米） | 动态终距（米） | 动态命中决策数 | 连续组静／动接触物 |",
         "|---:|---|---|---:|---:|---:|---|"]
    for i in range(8):
        row=table[f"t502_field_sector{i}_offset3"]
        ends=[" → ".join(LABELS[row[s][m]["outcome"]] for m in trial.ARMS) for s in SCENES]
        d=[" → ".join(f'{row[s][m]["final_m"]:.3f}' for m in trial.ARMS) for s in SCENES]
        hits=" → ".join(str(row["dynamic"][m]["moving_hit_packets"]) for m in trial.ARMS)
        def pretty(name):
            return name.replace("real_rect_obs_","矩形 ").replace("real_circle_obs_","圆柱 ")
        contact="／".join("、".join(map(pretty,row[s]["continuous"]["contacts"])) or "无" for s in SCENES)
        lines.append("| "+" | ".join([str(i),*ends,*d,hits,contact])+" |")
    lines.append("")
    for m in trial.ARMS:
        x=summary["dynamic"][m]
        long_rows=[r for r in table.values() if r["offset"]==3]
        exposed=sum(r["dynamic"][m]["moving_hit_packets"]>0 for r in long_rows)
        moving=sum(r["dynamic"][m]["moving_contact"] for r in long_rows)
        walls=sum(bool(r["static"][m]["wall_ends"]) for r in long_rows)
        lines.append(f'- {LABELS[m]}的动态全场有 {x["exposed"]}/24 项雷达命中移动柱，{x["moving_contacts"]} 项与它接触。长距分别为 {exposed}/8 和 {moving}/8，长距静动逐步位姿及标志完全相同的有 {x["long_identical_static_dynamic"]}/8 项。静态长距发生 {walls} 次固定墙端碰撞。')
    lines+=["",f"![长距接触位置与余距]({out}/LONG_DIAGNOSIS.png)","",
            "## 连续采样改变了哪些训练经历","",
            "| 采样 | 长距片段 | 到达 | 碰撞 | 超时 | 截断 | 每回合超过 40 秒的合计步数 | 全部训练决策数 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m in trial.ARMS:
        train=data["long_training"][m]
        numbers=[str(train["outcomes"][k]) for k in ("arrival","collision","timeout","truncated")]
        decisions=sum((row["steps"]+99)//100 for b in (1,2) for row in data["training"][f"t889_{m}_b{b}"]["rows"])
        lines.append("| "+" | ".join([LABELS[m],str(len(train["episodes"])),*numbers,f'{train["after_40s_steps"]:,}',f"{decisions:,}"])+" |")
    c=data["long_training"]["continuous"]["episodes"]
    impacts=[x for x in c if x["outcome"]=="collision"]
    assert len(impacts)==6 and all(x["contacts"]==["real_rect_obs_3"] and x["root"]=="long_right" for x in impacts)
    times=[x["steps"]*.002 for x in impacts]
    impact_weights=[(.995*.95)**((x["steps"]-1)//100-200) for x in impacts]
    r7=table["t502_field_sector7_offset3"]["static"]["continuous"]
    lines+=["","第一批两条长距轨迹前 20,000 步的观测、动作、位姿及原生记录逐位相同，南北槽也匹配。两批都按实际物理步配平，部分末动作不足 100 步，因而决策条数略有不同。后续采样从各自更新后的策略出发。","",
         f'**起点差异。** 右侧训练起点沿 x 方向平移了 0.35 米，初始最短雷达读数为 {impacts[0]["first_radar_min_m"]:.3f} 米，6 次碰撞都发生在 {min(times):.3f} 至 {max(times):.3f} 秒，接触固定 3 号矩形。连续组在扇区 7 原起点的初始读数为 {r7["first_radar_min_m"]:.3f} 米，{r7["elapsed_s"]:.3f} 秒时碰到 7 号矩形。两处面对的障碍和失败时机均不同。雷达量距与整车净空含义不同。',"",
         f'**延迟反馈。** 按本轮 GAE 递推，单独考察这 6 次碰撞终罚，在第 40 秒那条决策的未归一化优势中，终罚的直接权重仅为 {min(impact_weights):.2%} 至 {max(impact_weights):.2%}。这里按 (0.995 × 0.95) 的实际间隔次幂计算，未计价值估计、策略参数共享及优势标准化的间接影响。该量只解释时间衰减，无法单独确定失败原因。',"",
         "**净推进。** 在 167.532 秒内从 12.565 米进入 0.20 米半径，至少需要平均净接近 7.38 厘米／秒。",""]
    for sector in (2,4):
        pair=table[f"t502_field_sector{sector}_offset3"]["static"]
        lines.append(f'- 静态扇区 {sector} 的截断组和连续组分别为 {pair["reset"]["net_speed_cm_s"]:.2f}、{pair["continuous"]["net_speed_cm_s"]:.2f} 厘米／秒。')
    lines+=["","## 可复核范围","",
         "每组只有一条配对训练流。长距训练用偏移起点，T786 历史训练曾使用部分相关任务。结果可用于这批固定任务的回归比较，尚不能证明跨种子稳定性或新场景泛化。动态采用原单周期减幅合同，移动圆柱周期 12 秒，预先固定的一周期振幅为 0.25 米，其余周期为 0.45 米。","",
         f'合计训练 {data["training_steps"]:,} 步，验收 {data["panel_steps"]:,} 步，总计 {data["training_steps"]+data["panel_steps"]:,} 步。两组各 24 对静动任务全部独审。连续组第一批采完后，第一次独审因迁核退出，保留原始中断记录。独立恢复从原件重建命令、优化器和模型，新增物理步为 0。训练与测试的本地原件和索引已逐件核验 SHA-256，远端读回待补。相关服务及登记 PID 和 startticks 均已退出。',"",
         f"[预注册协议](T889_HORIZON_PROTOCOL.md) · [原中断记录]({runs}/t889_continuous_b1/PROGRESS.json) · [恢复独审]({runs}/t889_continuous_b1_cold/AUDIT.json) · [逐项原件及审计索引]({out}/CHECKED_RESULTS.json) · [同环境动态基线](DYNAMIC_T502_WINDOW_RESULTS.md)","",
         "| 批次 | 物理步 | 独审 | 原件索引 |","|---|---:|---|---|"]
    for item in data["records"]:
        name=item["name"]
        audit=item["audit"].split("memory_weighted_fork/")[-1]
        extra=f" · [冷审读回]({runs}/{resume.COLD}/LOCAL_READBACK.json)" if name==resume.SOURCE else ""
        lines.append(f'| {name} | {item["steps"]:,} | [通过]({runs}/{audit}) | [本地读回]({runs}/{name}/LOCAL_READBACK.json){extra} |')
    DOC.write_text("\n".join(lines)+"\n")


def main():
    import fcntl
    import os
    with (base.fixed.RUNS/".stage_writer.lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert os.sched_getaffinity(0)<=base.leases.resource_sample()[0]
        data=validate()
        OUT.mkdir(exist_ok=True)
        base.write(OUT/"CHECKED_RESULTS.json",data)
        figures(data)
        report(data)
        files=[DOC,Path(__file__).resolve(),OUT/"CHECKED_RESULTS.json",OUT/"PANEL.png",OUT/"LONG_DIAGNOSIS.png"]
        files.extend(base.fixed.ROOT/row["index"] for row in data["records"])
        files.extend([resume.COLD_RUN/"LOCAL_READBACK.json",trial.DESIGN,resume.DESIGN,trial.PROTOCOL])
        members=[dict(path=base.pin(p),bytes=p.stat().st_size,sha256=base.fixed.sha(p)) for p in files]
        base.write(OUT/"LOCAL_READBACK.json",dict(state="LOCAL_SHA256_READBACK_PASS",members=members,
                   bytes=sum(row["bytes"] for row in members),remote_readback=False))
        base.window.small.checked_members(OUT/"LOCAL_READBACK.json")
        print(json.dumps(dict(summary=data["summary"],passed=data["passed"],changes=data["changes"],
                  steps=data["panel_steps"],records=len(data["records"])),ensure_ascii=False))


if __name__=="__main__":
    main()
