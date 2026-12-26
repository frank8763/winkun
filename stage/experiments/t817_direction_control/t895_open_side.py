"""One recurrent, sensor-only steering residual on the frozen T893 readout."""
from pathlib import Path
from unittest.mock import patch
import hashlib, json, sys
import numpy as np
import t893_clearance as parent
import t894_censored as recovery
from t888_dwell_report import checked

base, fixed, leases, read, core = parent.base, parent.fixed, parent.leases, parent.read, parent.core
fit=core.fit
ENTRY=Path(__file__).resolve()
PROTOCOL=base.DOC/"T895_OPEN_SIDE_PROTOCOL.md"
PLAN=base.DOC/"T895_ONWARD.md"
DESIGN=base.DOC/"T895_OPEN_SIDE_DESIGN.json"
PARENT_DESIGN=parent.DESIGN
REPORT=fixed.RUNS/"t893_clearance_report"
OUT=fixed.RUNS/"t895_open_side_report"
NAMES=[f"t895_open_side_panel_{i:02d}" for i in range(8)]
ARM="open_side895"
GEOM=base.BASE/"vehicle_geometry_topology"
RADIUS=float(np.hypot(.43,.395000001))


def folder(name):
    assert name in NAMES
    return base.BASE/name


def pins_for(design,source,files):
    pins=dict(design["inputs"])
    prior=read(source/"CHECKED_RESULTS.json")
    assert prior["missing"]==0 and prior["measured"]==48 and prior["policy"]==design["policy"]
    base.window.small.checked_members(source/"LOCAL_READBACK.json")
    for rec in prior["records"]:
        idx=fixed.ROOT/rec["index"]
        checked(idx.parent)
        assert fixed.sha(idx)==rec["index_sha256"]
        pins[rec["index"]]=rec["index_sha256"]
    for p in [*files,source/"CHECKED_RESULTS.json",source/"LOCAL_READBACK.json"]:
        pins[base.pin(p)]=fixed.sha(p)
    leases.verify_inputs(dict(inputs=pins))
    return pins


def freeze(path,entry,parent_design,pins,names,arm):
    ancestor=read(parent_design)
    blocks={name:[dict(j,arm=arm) for j in ancestor["blocks"][ancestor["order"][i]]] for i,name in enumerate(names)}
    jobs=sum(blocks.values(),[])
    assert len(jobs)==len(set((j["task"],j["environment"]) for j in jobs))==48
    assert sum(j["limit"] for j in jobs)==2921200
    identity=dict(ancestor["identity"],code=fixed.sha(entry),prior_policy=ancestor["policy"])
    assert identity["calibration"]==fit()
    policy=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    base.dump(path,dict(inputs=pins,cards=ancestor["cards"],roots={},blocks=blocks,order=names,
                identity=identity,policy=policy,source_policy=ancestor["policy"],source=base.pin(parent_design)))
    print("locked",len(pins),policy,"isolated",sorted(leases.resource_sample()[0]),flush=True)


def prepare():
    assert not DESIGN.exists() and not any(folder(n).exists() or fixed.authorization(n).exists() for n in NAMES)
    source=read(PARENT_DESIGN)
    prior=read(REPORT/"CHECKED_RESULTS.json")
    assert prior["passed"] and [prior["summary"][s]["new"]["arrivals"] for s in ("static","dynamic")]==[21,20]
    geometry=read(GEOM/"main_result.json")
    assert geometry==read(GEOM/"audit_result.json")
    assert next(g["size_m"] for g in geometry["geometries"] if g["name"]=="chassis_collision")==[.43,.27,.1]
    assert {tuple(g["center_body_m"][:2]) for g in geometry["geometries"] if g["id"] in (25,27,29,31)}=={(a,b) for a in (.3,-.3) for b in (.27,-.27)}
    base.window.small.checked_members(fixed.RUNS/"t894_comparison/LOCAL_READBACK.json")
    deps=(PLAN,PROTOCOL,ENTRY,parent.ENTRY,PARENT_DESIGN,recovery.ENTRY,recovery.t.ENTRY,
          fixed.RUNS/"t894_comparison/LOCAL_READBACK.json",GEOM/"main_result.json",GEOM/"audit_result.json")
    freeze(DESIGN,ENTRY,PARENT_DESIGN,pins_for(source,REPORT,deps),NAMES,ARM)


def attach(q,torch,gain,audit):
    previous=q.location
    reset=q.reset_noise
    state=[]
    ref=[]
    def clear():
        reset()
        state.clear()
        ref.clear()

    def location(h,n):
        mu=previous(h,n)
        obs=n*q.scale+q.mean
        dist=obs[...,96]*10
        rays=6*obs[...,:48].clamp(0,1)
        if not state:
            spans=(rays.unfold(-1,3,1).amin(-1)-RADIUS).relu()
            diff=spans[...,23:39].mean(-1)-spans[...,7:23].mean(-1)
            state.append(((diff/RADIUS).clamp(-1.,1.)*core.smooth((dist-10.5)/1.5)).detach())
        c=state[0]
        weight=c.abs()*core.smooth((dist-9)/2)*core.smooth(rays[...,8:40].amin(-1)/RADIUS-1.)
        turn=(1.35*(torch.pi*obs[...,97]+(torch.pi/3)*c).sin()/gain).tanh()
        out=torch.stack((mu[...,0],mu[...,1]+weight*(turn-mu[...,1])),-1)
        if audit:
            x=obs[0].numpy()
            a=np.clip(x[:48],0.,1.)*6.
            r=np.sqrt(.43**2+.395000001**2)
            def smooth(y):
                z=np.clip(y,0.,1.)
                return 3*z**2-2*z**3
            if not q.tape:
                assert not ref
                space=[max(0.,min(a[i-1:i+2])-r) for i in range(8,40)]
                signed=np.clip((np.mean(space[16:])-np.mean(space[:16]))/r,-1.,1.)
                ref.append(signed*smooth((10*x[96]-10.5)/1.5))
            b,=ref
            alpha=abs(b)*smooth((10*x[96]-9)/2)*smooth((min(a[8:40])-r)/r)
            u=np.tanh(1.35*np.sin(np.pi*(x[97]+b/3))/gain)
            target=float(mu[0,1])*(1.-alpha)+alpha*u
            assert abs(float(c[0])-b)<1e-12 and abs(float(out[0,1])-target)<1e-12
            assert torch.equal(out[...,0],mu[...,0])
            if b==0:
                assert torch.equal(mu,out)
        return out

    q.reset_noise=clear
    q.location=location
    return q


def model(learner,path,full=False):
    q,=parent.model(learner,path,full)
    gain=read(DESIGN)["identity"]["calibration"]["gain"]
    return (attach(q,learner.torch,gain,sys.argv[1]=="audit"),)


def main():
    if sys.argv[1]=="prepare":
        return prepare()
    core.ENTRY,core.DESIGN,core.PROTOCOL=ENTRY,DESIGN,PROTOCOL
    core.NAMES,core.model=NAMES,model
    with patch.object(leases,"checked_mask",recovery.mask_snapshot):
        core.main()


if __name__=="__main__":
    main()
