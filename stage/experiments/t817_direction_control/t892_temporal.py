"""Causal side-range prediction on the frozen T891 policy. No scene inputs."""
from collections import deque
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import t891_lidar as lidar

base, fixed, leases, read = lidar.base, lidar.fixed, lidar.leases, lidar.read
core = lidar.previous
ENTRY = Path(__file__).resolve()
PROTOCOL = base.DOC / "T892_TEMPORAL_PROTOCOL.md"
PLAN = base.DOC / "T892_ONWARD.md"
DESIGN = base.DOC / "T892_TEMPORAL_DESIGN.json"
PARENT_DESIGN = lidar.DESIGN
REPORT = fixed.RUNS / "t891_lidar_report"
NAMES = [f"t892_temporal_panel_{i:02d}" for i in range(8)]
ARM = "temporal"
fit = lidar.fit


def folder(name):
    assert name in NAMES
    return base.BASE / name


def prepare():
    assert not DESIGN.exists() and not any(folder(n).exists() or fixed.authorization(n).exists() for n in NAMES)
    parent = read(PARENT_DESIGN)
    receipt = REPORT / "LOCAL_READBACK.json"
    base.window.small.checked_members(receipt)
    prior = read(REPORT / "CHECKED_RESULTS.json")
    assert prior["status"]=="T891_AUDITED" and prior["missing"]==0 and prior["policy"]==parent["policy"]
    assert [prior["summary"][s]["lidar"]["arrivals"] for s in ("static","dynamic")]==[21,19]
    pins = dict(parent["inputs"])
    from t888_dwell_report import checked
    for record in prior["records"]:
        p = fixed.ROOT / record["index"]
        checked(p.parent)
        assert fixed.sha(p)==record["index_sha256"]
        pins[record["index"]]=record["index_sha256"]
    for p in (ENTRY, PROTOCOL, PLAN, receipt, REPORT/"CHECKED_RESULTS.json", PARENT_DESIGN, lidar.ENTRY):
        pins[base.pin(p)]=fixed.sha(p)
    leases.verify_inputs(dict(inputs=pins))
    blocks={n:[dict(j,arm=ARM) for j in parent["blocks"][parent["order"][i]]] for i,n in enumerate(NAMES)}
    jobs=sum(blocks.values(),[])
    assert len(jobs)==len(set((j["environment"],j["task"]) for j in jobs))==48
    assert sum(j["limit"] for j in jobs)==2921200
    identity=dict(parent["identity"], code=fixed.sha(ENTRY), lidar_code=fixed.sha(lidar.ENTRY),
                  lidar_policy=parent["policy"])
    assert fit()==identity["calibration"]
    policy=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    base.dump(DESIGN,dict(inputs=pins, cards=parent["cards"], roots={}, blocks=blocks, order=NAMES,
                          identity=identity, policy=policy))
    print("locked",len(pins),"policy",policy,"free Stage cores",sorted(leases.resource_sample()[0]),flush=True)


def attach(q,torch,audit):
    parent=q.location
    reset=q.reset_noise
    history=deque(maxlen=5)
    reference=[]

    def reset_history():
        reset()
        history.clear()
        reference.clear()

    def location(h,n):
        mu=parent(h,n)
        x=n*q.scale+q.mean
        beams=6*x[...,:48].clamp(0.,1.)
        pair=torch.stack((beams[...,:22].amin(-1),beams[...,26:].amin(-1)),-1)
        speed=(history[0]-pair)/(.2*len(history)) if history else torch.zeros_like(pair)
        projected=pair-1.6*speed.clamp(0.,.25)
        risk=core.smooth((1.05-projected)/.70)
        bias=risk[...,0]-risk[...,1]
        output=torch.stack((mu[...,0],mu[...,1]+bias-bias.abs()*mu[...,1]),-1)
        if audit:
            assert len(reference)==len(q.tape) and torch.equal(output[...,0],mu[...,0])
            obs=np.clip(x[0,:48].numpy(),0,1)*6.
            sides=np.array([min(obs[:22]),min(obs[26:])])
            dt=min(5,len(reference))
            slope=(reference[-dt]-sides)*5/dt if dt else np.zeros(2)
            t=np.clip((1.05-sides+1.6*np.clip(slope,0,.25))/.70,0,1)
            right,left=t*t*(3.-2.*t)
            expected=(1-abs(right-left))*float(mu[0,1])+right-left
            assert abs(float(output[0,1])-expected)<1e-12
            reference.append(sides)
        history.append(pair.detach())
        return output

    q.location=location
    q.reset_noise=reset_history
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
