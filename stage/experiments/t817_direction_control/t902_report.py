"""Read back original traces, independently reconcile paired outcomes and draw comparisons."""
from collections import Counter
from pathlib import Path
import fcntl,os,json,subprocess
import numpy as np
import t902_factor as fac
from t902_factor import a,mit,base,read,leases,fixed,side
OUT=fixed.RUNS/"t902_factor_report"
DOC=base.DOC/"T901_T902_RESULTS.md"
R="../../../runs/t817_direction_control"
LABEL={"collision":"撞","arrival":"达","timeout":"超","boundary":"界"}
def verify(module):
    d=read(module.DESIGN)
    leases.verify_inputs(d)
    rows={}; indexes=[]; total=0
    for n in module.NAMES:
        f=base.BASE/n
        auth=read(fixed.authorization(n))
        leases.verify_inputs(auth)
        audit,p=mit.checked(f)
        assert p["native_attempts"]==p["completed"]==auth["max_native"]==6
        assert audit["update"] is None and audit["audit_physics"]==0
        assert sum(v["steps"] for v in audit["rows"])==audit["physics"]<=auth["max_physics"]
        indexes.append(f/"LOCAL_READBACK.json")
        total+=len(read(indexes[-1])["members"])
        for i,row in enumerate(audit["rows"]):
            k=row["task"]; assert k not in rows
            job=d["blocks"][n][i]; spec=read(f/f"ATTEMPT_{i:02d}.json")
            assert spec["id"]==auth["row_ids"][i] and spec["spec"]==job and job["task"]==k
            assert row["policy"]==d["policy"]==spec["policy"]
            ep=f/f"roll_{i}/ep_00"
            raw=np.fromfile(ep/"physics.f64",dtype="<f8").reshape(-1,9)
            assert np.isfinite(raw).all() and len(raw)==row["steps"]<=job["limit"] and not raw[:-1,3:7].any()
            card=d["cards"][k]
            with np.load(ep/"trace.npz") as z:
                assert np.array_equal(z["goal"],card["goal"])
                np.testing.assert_allclose(z["poses"][0],card["pose"],atol=1.e-12,rtol=0)
                dist=np.linalg.norm(raw[:,:2]-z["goal"],axis=1)
                assert not (dist[:-1]<=.2).any() and bool(raw[-1,4])==(dist[-1]<=.2)
                event="boundary" if (np.abs(raw[:,:2])>7.5).any() else "collision" if len(z["contacts"]) else "arrival" if dist[-1]<=.2 else "timeout"
                assert event==row["outcome"] and (event!="timeout" or len(raw)==job["limit"])
                motion=card["motion"]
                other=np.vstack((motion["origin_xy"],raw[:,7:9]))
                xy=np.vstack((z["poses"][0,:2],raw[:,:2]))
                delta=np.linalg.norm(xy-other,axis=1)
                np.testing.assert_allclose(other[1:],mit.positions(motion,np.arange(1,len(raw)+1)),atol=1e-12,rtol=0)
                h=np.flatnonzero(z["hits"].any(axis=1))
                assert len(h)==row["moving_hit_packets"]
                rows[k]=dict(**a.memory(z["states"][0]),event=event,seconds=len(raw)*.002,steps=len(raw),speed=motion["speed"],
                    nearest_m=float(min(delta)),at_s=float(delta.argmin()*.002),drive=float(z["actions"][0,0]),
                    steer=float(z["actions"][0,1]),hits=len(h),first_hit_s=float(h[0]*.2) if len(h) else None,
                    path_m=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()),trace=base.pin(ep/"trace.npz"))
    return rows,indexes,total
def compare(ref,new):
    changes={}
    for k,x in ref.items():
        y=new[k]
        with np.load(fixed.ROOT/x["trace"]) as u,np.load(fixed.ROOT/y["trace"]) as v:
            for key in ("initial","goal","scene"):
                assert np.array_equal(u[key],v[key])
            assert np.array_equal(u["states"][0],v["states"][0]) and x["drive"]==y["drive"]
            n=min(len(u["actions"]),len(v["actions"]))
            diff=np.flatnonzero(np.any(u["actions"][:n]!=v["actions"][:n],axis=1))
            assert diff.size and diff[0]==0
        raw=lambda z:np.fromfile((fixed.ROOT/z["trace"]).with_name("physics.f64"),dtype="<f8").reshape(-1,9)
        l,r=raw(x),raw(y); n=min(len(l),len(r))
        assert np.array_equal(l[:n,7:9],r[:n,7:9])
        changes[k]=dict(peak_m=float(np.linalg.norm(l[:n,:2]-r[:n,:2],axis=1).max()),first_action_step=0,
            gain=y["event"]=="arrival" and x["event"]!="arrival",loss=x["event"]=="arrival" and y["event"]!="arrival")
    return changes
def factor(rows):
    effects={}
    for f,g in ("BD","BE","DC","EC"):
        gains=[];losses=[]
        for k in rows:
            if k[0]!=f:continue
            q=rows[k]["event"]=="arrival"; r=rows[g+k[1:]]["event"]=="arrival"
            if q!=r:(gains if r else losses).append(k[1:])
        effects[f+g]=dict(gain=gains,loss=losses,support=bool(gains and not losses))
    return effects

def archive(out,doc,lines,data,files):
    assert not out.exists() and not doc.exists()
    out.mkdir()
    result=out/"CHECKED_RESULTS.json"
    base.dump(result,dict(data,remote_readback=False))
    with doc.open("x") as w:
        w.write("\n".join(lines)+"\n")
    files=list(dict.fromkeys([doc,result,Path(__file__).resolve(),a.PROTOCOL,*files]))
    rec=[dict(path=base.pin(p),bytes=p.stat().st_size,sha256=fixed.sha(p)) for p in files]
    base.dump(out/"LOCAL_READBACK.json",dict(state="LOCAL_SHA256_READBACK_PASS",members=rec,
              bytes=sum(x["bytes"] for x in rec),remote_readback=False))
    base.window.small.checked_members(out/"LOCAL_READBACK.json")
    print(doc, len(rec), "read back")

def report_ablation():
    old,oldidx,_=verify(mit)
    parent,idx,count=verify(a)
    frozen=read(a.DESIGN)
    assert {k:{f:v[f] for f in ("c","alpha")} for k,v in old.items()}==frozen["first"]
    assert list(parent)==[k for k,v in old.items() if v["c"]!=0]==a.KEYS
    assert all(frozen["cards"][k]==read(mit.DESIGN)["cards"][k] for k in parent)
    changes=compare(parent,old)
    assert all(parent[k]["event"]==old[k]["event"]=="arrival" for k in parent)
    total=sum(x["steps"] for x in parent.values())
    diffs=[round(old[k]["seconds"]-parent[k]["seconds"],3) for k in parent]
    lines=["# T901　首包记忆对迁移任务的影响","",
      "**到达率没有增加。** 在 T899 首包记忆非零的全部 6 项上，T893 与 T895 各到达 6/6，新增和丢失均为 0。两臂碰撞、超时、越界、工程缺测均为 0。未通过预定到达增益门槛。","",
      "每列按 T893 → T895 排列。时间差为带记忆减去父策略，负值代表提前。位置差取相同物理时刻、共同轨迹区间的最大平面距离。最近中心距包含初始帧，不能代表车身净空。","",
      "|任务|首包 c|首步转向|用时（秒）|时间差（秒）|最大位置差（米）|最近中心距（米）|",
      "|---|---:|---:|---:|---:|---:|---:|"]
    for k,dt in zip(parent,diffs):
        x,y=parent[k],old[k]
        lines.append(f"|{k}|{x['c']:.4f}|{x['steer']:.4f} → {y['steer']:.4f}|{x['seconds']:.3f} → {y['seconds']:.3f}|{dt:+.3f}|{changes[k]['peak_m']:.3f}|{x['nearest_m']:.4f} → {y['nearest_m']:.4f}|")
    lines+=["",f"首包、初始积分、几何、目标、首次驱动及重叠区间的对车运动一致。6 对均从首步改变转向。{sum(d<0 for d in diffs)} 项更快，{sum(d>0 for d in diffs)} 项更慢，中位时间差 {np.median(diffs):+.3f} 秒。最近中心距有增有减。只有 3 种几何，每种两速，不能外推效率或安全性。",
      "",f"复算 T899 全部 48 条首包记忆与权重。其余 42 条增量为零，仅作解析对照。新增 6 次、{total:,} 步，零训练，独审和 {count} 件本地 SHA-256 读回通过。资源重叠时暂停并恢复原进程。远端未读回。","",
      f"[协议](T901_ABLATION_PROTOCOL.md) · [冷审]({R}/memory_weighted_fork/{a.NAMES[0]}/AUDIT.json) · [原件索引]({R}/memory_weighted_fork/{a.NAMES[0]}/LOCAL_READBACK.json) · [配对数据]({R}/t901_ablation_report/CHECKED_RESULTS.json)"]
    archive(fixed.RUNS/"t901_ablation_report",base.DOC/"T901_ABLATION_RESULTS.md",lines,
        dict(parent=parent,reference={k:old[k] for k in parent},changes=changes,first=frozen["first"],
             physics=total,measured=6,missing=0,gate=False),[a.DESIGN,mit.DESIGN,*idx,*oldidx])

def locked_report(fn):
    with (fixed.RUNS/".stage_writer.lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert os.sched_getaffinity(0)<=leases.resource_sample()[0]
        assert not subprocess.check_output(["systemctl","--user","list-units","--no-legend","--state=active,activating,deactivating","stage-t90*"],text=True).strip()
        fn()
