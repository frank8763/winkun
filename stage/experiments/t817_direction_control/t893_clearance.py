"""Frontal footprint readout. Keep T891 because T892 did not preserve its arrivals."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import t892_temporal as temporal

lidar,core=temporal.lidar,temporal.core
base,fixed,leases,read=temporal.base,temporal.fixed,temporal.leases,temporal.read
ENTRY=Path(__file__).resolve()
PROTOCOL=base.DOC/"T893_CLEARANCE_PROTOCOL.md"
DESIGN=base.DOC/"T893_CLEARANCE_DESIGN.json"
PARENT_DESIGN=lidar.DESIGN
REPORT=temporal.REPORT
PRECEDING=fixed.RUNS/"t892_temporal_report"
GEOMETRY=base.DOC.parent/"memory_weighted_fork/front_steering_geometry_contract/FINDINGS.md"
NAMES=[f"t893_clearance_panel_{i:02d}" for i in range(8)]
ARM="clearance893"
fit=temporal.fit


def folder(name):
    assert name in NAMES
    return base.BASE/name


def prepare():
    from t888_dwell_report import checked
    assert not DESIGN.exists() and not any(folder(n).exists() or fixed.authorization(n).exists() for n in NAMES)
    parent=read(PARENT_DESIGN)
    pins=dict(parent["inputs"])
    for source in (REPORT,PRECEDING):
        receipt=source/"LOCAL_READBACK.json"
        base.window.small.checked_members(receipt)
        preceding=read(source/"CHECKED_RESULTS.json")
        assert preceding["missing"]==0 and preceding["measured"]==48
        for rec in preceding["records"]:
            index=fixed.ROOT/rec["index"]
            checked(index.parent)
            assert fixed.sha(index)==rec["index_sha256"]
            pins[rec["index"]]=rec["index_sha256"]
        for p in (receipt,source/"CHECKED_RESULTS.json"):
            pins[base.pin(p)]=fixed.sha(p)
    assert preceding["passed"] is False and preceding["parent"]=="T891"
    assert read(REPORT/"CHECKED_RESULTS.json")["policy"]==parent["policy"]
    assert "0.395000001" in GEOMETRY.read_text()
    for p in (ENTRY,PROTOCOL,temporal.PLAN,temporal.ENTRY,PARENT_DESIGN,lidar.ENTRY,GEOMETRY):
        pins[base.pin(p)]=fixed.sha(p)
    leases.verify_inputs(dict(inputs=pins))
    blocks={n:[dict(j,arm=ARM) for j in parent["blocks"][parent["order"][i]]] for i,n in enumerate(NAMES)}
    jobs=sum(blocks.values(),[])
    assert len(jobs)==len(set((j["environment"],j["task"]) for j in jobs))==48
    assert sum(j["limit"] for j in jobs)==2921200
    identity=dict(parent["identity"],code=fixed.sha(ENTRY),lidar_code=fixed.sha(lidar.ENTRY),lidar_policy=parent["policy"])
    assert fit()==identity["calibration"]
    policy=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    base.dump(DESIGN,dict(inputs=pins,cards=parent["cards"],roots={},blocks=blocks,order=NAMES,
                          identity=identity,policy=policy))
    print("locked",len(pins),"policy",policy,"free Stage cores",sorted(leases.resource_sample()[0]),flush=True)


def attach(q,torch,audit):
    parent=q.location
    theta=torch.linspace(-.75*torch.pi,.75*torch.pi,48,dtype=torch.float64)
    cosine,sine=theta.cos(),theta.sin().abs()
    smooth=core.smooth

    def location(h,n):
        mu=parent(h,n)
        beams=6*(n*q.scale+q.mean)[...,:48].clamp(0.,1.)
        x,y=beams*cosine,beams*sine
        pressure=smooth((x+.4)/.4)*smooth((1.8-x)/1.4)*smooth((.595000001-y)/.2)
        right,left=pressure[...,:24].amax(-1),pressure[...,24:].amax(-1)
        ranges=beams.clamp_max(3.)
        opening=ranges[...,28:36].mean(-1)-ranges[...,12:20].mean(-1)
        bias=right-left+.8*torch.minimum(right,left)*(opening/.75).tanh()
        turn=(1.-bias.abs())*mu[...,1]+bias
        output=torch.stack((mu[...,0],turn),-1)
        if audit:
            assert torch.equal(output[...,0],mu[...,0])
            a=np.deg2rad(np.linspace(-135,135,48))
            b=6*np.clip((n*q.scale+q.mean)[0,:48].numpy(),0,1)
            def step(u):
                t=np.clip(u,0,1)
                return 3*t*t-2*t*t*t
            offset=b*np.cos(a)
            w=step(1+offset/.4)*step((1.8-offset)/1.4)*step((.595000001-np.abs(b*np.sin(a)))/.2)
            r,l=max(w[:24]),max(w[24:])
            diff=np.minimum(b[28:36],3).mean()-np.minimum(b[12:20],3).mean()
            ref=r-l+.8*min(l,r)*np.tanh(diff/.75)
            assert abs(ref)<=1.000000000001
            assert abs(float(turn[0])-(float(mu[0,1])*(1-abs(ref))+ref))<1e-12
        return output
    q.location=location
    return q


def model(learner,path,full=False):
    q,=lidar.model(learner,path,full)
    return (attach(q,learner.torch,sys.argv[1]=="audit"),)


def main():
    if sys.argv[1]=="prepare":
        return prepare()
    core.ENTRY,core.DESIGN,core.PROTOCOL=ENTRY,DESIGN,PROTOCOL
    core.NAMES,core.model=NAMES,model
    core.main()


if __name__=="__main__":
    main()
