"""Independent zero-step accounting for the interrupted slots. Never dispatch them again."""
import os, sys, time
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import t894_transfer as t
from t888_dwell_report import checked

base, fixed, leases, read, core = t.base, t.fixed, t.leases, t.read, t.core
ENTRY=Path(__file__).resolve()
PROTOCOL=base.DOC/"T894_CENSORED_AUDIT_PROTOCOL.md"
DESIGN=base.DOC/"T894_CENSORED_AUDIT_DESIGN.json"
SOURCE=t.NAMES[4]
ORIG=t.folder(SOURCE)
COLD=SOURCE+"_cold"
REMAIN=[COLD,*t.NAMES[5:]]
ALL=[*t.NAMES,COLD]
mask=leases.checked_mask


def folder(name):
    assert name in ALL
    return base.BASE/name


def mask_snapshot(pid,cpu):
    start=fixed.base.service.startticks(pid)
    if not start:
        raise ProcessLookupError(pid)
    for _ in range(3):
        try:
            if fixed.base.service.startticks(pid)!=start:
                raise ProcessLookupError(pid)
            ok=mask(pid,cpu)
            if fixed.base.service.startticks(pid)==start:
                return ok
        except (FileNotFoundError,ProcessLookupError):
            if fixed.base.service.startticks(pid)!=start:
                raise
    raise ProcessLookupError(pid)


def original():
    base.window.small.checked_members(ORIG/"LOCAL_READBACK.json")
    cfg=read(fixed.authorization(SOURCE))
    leases.verify_inputs(cfg)
    members=read(ORIG/"LOCAL_READBACK.json")["members"]
    assert {m["path"] for m in members}==({base.pin(p) for p in ORIG.rglob("*") if p.is_file() and p.name!="LOCAL_READBACK.json"} | {base.pin(fixed.authorization(SOURCE))})
    a=read(ORIG/"PROGRESS.json")
    assert a["state"]=="INCOMPLETE" and "ProcessLookupError" in a["error"]
    assert (a["native_attempts"],a["completed"],a["steps_recorded"])==(6,4,131719)
    assert (ORIG/"STOP").exists() and not (ORIG/"AUDIT.json").exists()
    assert fixed.base.service.startticks(a["supervisor"])!=a["startticks"]
    for w in a["workers"].values():
        assert fixed.base.service.startticks(w["pid"])!=w["startticks"]
    assert read(ORIG/"GO.json")["tasks"]==cfg["row_ids"]
    t.verify_pairs(ORIG,read(t.DESIGN))
    return a,cfg


def prepare():
    assert not DESIGN.exists()
    assert not any(folder(n).exists() or fixed.authorization(n).exists() for n in REMAIN)
    original()
    design=read(t.DESIGN)
    pins=design["inputs"]
    for name in t.NAMES[:5]:
        if name!=SOURCE:
            checked(folder(name))
        idx=folder(name)/"LOCAL_READBACK.json"
        pins[base.pin(idx)]=fixed.sha(idx)
        if name==SOURCE:
            for rec in read(idx)["members"]:
                pins[rec["path"]]=rec["sha256"]
    for p in [ENTRY,PROTOCOL,t.DESIGN]:
        pins[base.pin(p)]=fixed.sha(p)
    assert design["policy"]==read(t.PARENT_DESIGN)["policy"]
    jobs=[j for name in t.NAMES for j in design["blocks"][name]]
    assert len(jobs)==len({(j["task"],j["environment"]) for j in jobs})==48
    assert sum(j["limit"] for j in jobs)==2921200
    design["blocks"][COLD]=[]
    design["recovery"]=dict(source=SOURCE,censored=[0,1],new_physics=0,remaining=t.NAMES[5:])
    leases.verify_inputs(design)
    base.dump(DESIGN,design)
    print("locked",len(pins),"cold only then",REMAIN[1:],flush=True)


def audit(cpu):
    status,cfg=original()
    design=read(t.DESIGN)
    jobs=design["blocks"][SOURCE]
    rows=[]
    with ExitStack() as stack:
        run=folder(COLD)
        lease=leases.Lease(run/"LEASE_audit.u8")
        stack.callback(lease.close)
        guard=lambda:lease.check(run)
        guard()
        _,learner,_,_=leases.bind(stack,cpu)
        for i,job in enumerate(jobs):
            guard()
            ep=ORIG/f"roll_{i}/ep_00"
            ready=read(ORIG/f"READY_{i+8}.json")
            worker=status["workers"][str(i+8)]
            assert all(ready[k]==worker[k] for k in ("pid","startticks"))
            identity=ready["resets"][str(i)]
            attempt=read(ORIG/f"ATTEMPT_{i:02d}.json")
            assert attempt==dict(id=cfg["row_ids"][i],spec=job,policy=design["policy"])
            assert read(ep/"ATTEMPT.json")==dict(task=job["task"],episode=0)
            a=np.fromfile(ep/"physics.f64",dtype="<f8").reshape(-1,9)
            assert 0<len(a)<=job["limit"] and np.isfinite(a).all()
            assert (ORIG/f"STEPS_{i:02d}.u8").read_bytes()==b"\1"*len(a)
            assert not a[:-1,3:7].any() and np.max(np.abs(a[:,:2]))<=7.5
            if job["environment"]=="dynamic":
                mot=next(r["motion"] for b in base.window.BLOCKS for r in t.original_config(b)[1] if r["id"]==job["task"])
                ticks=np.arange(1,len(a)+1)
                amp=np.where((ticks>mot["window_start"]) & (ticks<mot["window_end"]),.25,.45)
                np.testing.assert_allclose(a[:,7:9],np.array(mot["origin_xy"])-np.outer(amp*np.sin(ticks*np.pi/3000),mot["unit_motion_xy"]),atol=1e-12,rtol=0)
            else:
                assert not a[:,7:9].any()
            done=ORIG/f"DONE_{i:02d}.json"
            if i<2:
                assert not done.exists() and not (ep/"trace.npz").exists() and not a[-1,3:7].any()
                assert np.linalg.norm(a[:,:2]-identity["goal_xy"],axis=1).min()>.20
                row=dict(task=job["task"],environment=job["environment"],arm=job["arm"],policy=design["policy"],
                         outcome="missing",steps=len(a),seed=None,reason="interrupted_no_action_archive_or_terminal",
                         prefix_seconds=.002*len(a),prefix_final_m=float(np.linalg.norm(a[-1,:2]-identity["goal_xy"])))
            else:
                policy,=t.model(learner,core.PARENT)
                account,=read(done)["episodes"]
                row=core.trial.evaluation_review(learner,policy,job,ep,account,identity,SOURCE,design,None,guard)
                assert row["steps"]==len(a)==read(done)["steps"] and row["outcome"]!="truncated"
            rows.append(row)
        assert sum(v["steps"] for v in rows)==status["steps_recorded"]
        guard()
    base.write(folder(COLD)/"AUDIT.json",dict(state="AUDIT_PASS",source=SOURCE,scope="4 terminal records and 2 censored prefixes",
       rows=rows,archived_steps=status["steps_recorded"],missing=2,physics=0,audit_physics=0,update=None))


def main():
    t.select()
    mode,*args=sys.argv[1:]
    if mode=="prepare":
        return prepare()
    design=read(DESIGN)
    old=read(t.DESIGN)
    assert all(old[k]==design[k] for k in ("identity","policy","order","cards","roots"))
    assert all(design["blocks"][n]==old["blocks"][n] for n in t.NAMES)
    assert design["blocks"][COLD]==[]
    core.ENTRY,core.DESIGN,core.PROTOCOL=ENTRY,DESIGN,PROTOCOL
    core.NAMES,core.model=ALL,t.model
    core.configure()
    base.TRAIN,base.EVAL,base.DYNAMIC=[],REMAIN,[]
    name=args[0] if args else None
    if mode=="execute":
        assert not args
        for n in REMAIN:
            if not folder(n).exists():
                deadline=time.monotonic()+120
                while len(leases.resource_sample()[0])<max(2,len(design["blocks"][n])+1):
                    assert time.monotonic()<deadline,"Stage physical core admission"
                    time.sleep(1)
            base.execute(n)
            result,progress=checked(folder(n))
            if n==COLD:
                assert result["missing"]==2 and result["physics"]==progress["native_attempts"]==progress["steps_recorded"]==0
                assert result["archived_steps"]==131719
            else:
                assert len(result["rows"])==6
            print(n,result["physics"],[(r["task"][17:],r["outcome"]) for r in result["rows"]],flush=True)
        return
    assert name in REMAIN
    with ExitStack() as stack:
        stack.enter_context(patch.object(leases,"checked_mask",mask_snapshot))
        stack.enter_context(patch.object(base.window,"configuration",t.opposite))
        stack.enter_context(patch.object(base,"open_session",t.open_session))
        if name!=COLD:
            stack.enter_context(patch.object(fixed.base,"write",t.checked_write))
            proof,_=checked(folder(COLD))
            assert proof["missing"]==2 and proof["archived_steps"]==131719
        if mode=="supervise":
            sys.exit(leases.supervise(name))
        elif mode=="audit":
            if name==COLD:
                return audit(int(args[1]))
            t.verify_pairs(folder(name),old)
            with patch.object(base,"review_episode",core.trial.evaluation_review):
                base.audit(name,int(args[1]))
        elif mode=="worker":
            assert name!=COLD
            job=old["blocks"][name][int(args[1])-8]
            with patch.object(base,"DYNAMIC",[name] if job["environment"]=="dynamic" else []):
                base.worker(name,int(args[1]),int(args[2]),float(args[3]))
        else:
            raise ValueError(mode)


if __name__=="__main__":
    main()
