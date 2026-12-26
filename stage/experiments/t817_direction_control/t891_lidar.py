"""Single, fixed spatial pooling residual within the T890 recurrent actor."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import t890_calibration as previous

base, fixed, leases, read = previous.base, previous.fixed, previous.leases, previous.read
ENTRY = Path(__file__).resolve()
PROTOCOL = base.DOC / "T891_LIDAR_PROTOCOL.md"
DESIGN = base.DOC / "T891_LIDAR_DESIGN.json"
REPORT = fixed.RUNS / "t890_calibration_report"
NAMES = [f"t891_lidar_panel_{i:02d}" for i in range(8)]
PARENT_DESIGN, PARENT_ENTRY = previous.DESIGN, previous.ENTRY
ORIGINAL = previous.model
fit = previous.fit


def folder(name):
    assert name in NAMES
    return base.BASE / name


def prepare():
    assert not DESIGN.exists() and not any(folder(n).exists() or fixed.authorization(n).exists() for n in NAMES)
    parent = read(PARENT_DESIGN)
    receipt = REPORT / "LOCAL_READBACK.json"
    base.window.small.checked_members(receipt)
    prior = read(REPORT / "CHECKED_RESULTS.json")
    assert prior["status"]=="T890_AUDITED" and prior["missing"]==0 and prior["policy"]==parent["policy"]
    assert all(prior["summary"][s]["calibrated"]["arrivals"]==12 for s in ("static","dynamic"))
    pins = dict(parent["inputs"])
    for record in prior["records"]:
        p = fixed.ROOT / record["index"]
        base.window.small.checked_members(p)
        assert fixed.sha(p)==record["index_sha256"]
        pins[record["index"]]=record["index_sha256"]
    for p in (ENTRY, PROTOCOL, receipt, REPORT/"CHECKED_RESULTS.json", PARENT_DESIGN, PARENT_ENTRY):
        pins[base.pin(p)] = fixed.sha(p)
    leases.verify_inputs(dict(inputs=pins))
    blocks = {n:[dict(j,arm="lidar") for j in parent["blocks"][parent["order"][i]]] for i,n in enumerate(NAMES)}
    jobs=sum(blocks.values(),[])
    assert len(jobs)==len(set((j["environment"],j["task"]) for j in jobs))==48
    assert sum(j["limit"] for j in jobs)==2921200
    identity=dict(parent["identity"], code=fixed.sha(ENTRY), parent_code=fixed.sha(PARENT_ENTRY),
                  calibrated_policy=parent["policy"])
    assert fit()==identity["calibration"]
    policy=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    base.dump(DESIGN,dict(inputs=pins, cards=parent["cards"], roots={}, blocks=blocks, order=NAMES,
                          identity=identity, policy=policy))
    print("locked",len(pins),"policy",policy,"free Stage cores",sorted(leases.resource_sample()[0]),flush=True)


def model(learner,path,full=False):
    q,=ORIGINAL(learner,path,full)
    torch=learner.torch
    calibrated=q.location
    theta=torch.linspace(-.75*torch.pi,.75*torch.pi,48,dtype=torch.float64)
    separation=2*torch.sin(.5*(theta[:,None]-theta[None,:])).abs()
    sine,cosine=theta.sin(),theta.cos()
    gain=read(DESIGN)["identity"]["calibration"]["gain"]
    audit=sys.argv[1]=="audit"

    def location(h,n):
        mu=calibrated(h,n)
        x=n*q.scale+q.mean
        rays=6*x[...,:48].clamp(0.,1.)
        near=(1.-rays/4.5).relu()
        pool=torch.sigmoid((.50-separation*rays.unsqueeze(-2))/.055)
        occupancy=(pool*near.unsqueeze(-2)).amax(dim=-1)
        heading=torch.pi*x[...,97:98]
        logits=6*(theta-heading).cos()+3*cosine+1.5*x[...,118:119]*sine-13*occupancy
        moment=(logits.softmax(dim=-1)*sine).sum(dim=-1)
        weight=.90*previous.smooth((10*x[...,96]-2.)/1.5)
        turn=mu[...,1]+weight*((1.35*moment/gain).tanh()-mu[...,1])
        out=torch.stack((mu[...,0],turn),-1)
        if audit:
            assert torch.equal(out[...,0],mu[...,0])
            if float(x[0,96])<=.2:
                assert torch.equal(out,mu)
            # Recompute the spatial readout from the same observation using NumPy.
            obs=x[0].numpy()
            angles=np.linspace(-.75*np.pi,.75*np.pi,48)
            dist=6*np.clip(obs[:48],0,1)
            width=2*np.abs(np.sin((angles[:,None]-angles)*.5))*dist
            risk=(np.maximum(0,1-dist/4.5)/(1+np.exp((width-.5)/.055))).max(axis=1)
            scores=6*np.cos(angles-np.pi*obs[97])+3*np.cos(angles)+1.5*obs[118]*np.sin(angles)-13*risk
            probs=np.exp(scores-scores.max())
            t=np.clip((10*obs[96]-2)/1.5,0,1)
            target=np.tanh(1.35*(probs@np.sin(angles))/probs.sum()/gain)
            ref=float(mu[0,1])+.9*t*t*(3-2*t)*(target-float(mu[0,1]))
            assert abs(float(turn[0])-ref)<1.e-12
        return out

    q.location=location
    return (q,)


def main():
    if sys.argv[1]=="prepare":
        return prepare()
    previous.ENTRY, previous.DESIGN, previous.PROTOCOL = ENTRY, DESIGN, PROTOCOL
    previous.NAMES, previous.model = NAMES, model
    previous.main()


if __name__=="__main__":
    main()
