"""Matched parent-only ablation. Original scene, order and actor remain immutable."""
import os,sys,fcntl,subprocess,time
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack
import numpy as np
import t899_mit as mit
side,base,fixed,leases,read,core=mit.side,mit.base,mit.fixed,mit.leases,mit.read,mit.core
ENTRY=Path(__file__).resolve()
PROTOCOL=base.DOC/"T901_ABLATION_PROTOCOL.md"
DESIGN=base.DOC/"T901_ABLATION_DESIGN.json"
NAMES=["t901_ablation_panel_00"]
REF=fixed.RUNS/"t899_mit_report"
PROOF=base.BASE/"t899_mit_reset_recovery"/"RESULT.json"
KEYS=[f"C{i}_{s}" for i in (2,3,7) for s in ("source","scaled")]
def memory(x):
    a=np.clip(x[:48].astype(float),0,1)*6
    r=side.RADIUS
    widths=[max(0,min(a[i-1:i+2])-r) for i in range(8,40)]
    def smooth(y):
        u=np.clip(y,0,1)
        return float(u*u*(3-2*u))
    c=float(np.clip((sum(widths[16:])-sum(widths[:16]))/(16*r),-1,1))*smooth((10*float(x[96])-10.5)/1.5)
    return dict(c=c,alpha=abs(c)*smooth((10*float(x[96])-9)/2)*smooth(min(a[8:40])/r-1))
def check_source():
    d=read(mit.DESIGN)
    leases.verify_inputs(d)
    base.window.small.checked_members(REF/"LOCAL_READBACK.json")
    files=[mit.DESIGN,PROTOCOL,ENTRY,mit.ENTRY,PROOF,REF/"LOCAL_READBACK.json",REF/"CHECKED_RESULTS.json",side.parent.DESIGN]
    values={}
    for n in mit.NAMES:
        run=mit.folder(n)
        a,p=mit.checked(run)
        leases.verify_inputs(read(fixed.authorization(n)))
        mit.paired(run)
        files.append(run/"LOCAL_READBACK.json")
        for i,row in enumerate(a["rows"]):
            k=row["task"]
            assert k not in values and row["policy"]==d["policy"]
            with np.load(run/f"roll_{i}/ep_00/trace.npz") as z:
                values[k]=memory(z["states"][0])
    assert len(values)==48 and [k for k,v in values.items() if abs(v["c"])>1.e-12]==KEYS
    assert all(v["c"]==0 for k,v in values.items() if k not in KEYS)
    return files,values
def prepare():
    assert not DESIGN.exists() and all(not (base.BASE/n).exists() and not fixed.authorization(n).exists() for n in NAMES)
    assert os.sched_getaffinity(0)<=leases.resource_sample()[0]
    files,values=check_source()
    parent=read(side.parent.DESIGN)
    assert parent["policy"]==read(side.DESIGN)["source_policy"]
    d=read(mit.DESIGN)
    pins=dict(d["inputs"])
    pins.update({base.pin(p):fixed.sha(p) for p in files})
    leases.verify_inputs(dict(inputs=pins))
    jobs=[dict(j,arm="T893") for n in mit.NAMES for j in d["blocks"][n] if j["task"] in KEYS]
    assert [j["task"] for j in jobs]==KEYS and sum(j["limit"] for j in jobs)==480000
    base.dump(DESIGN,dict(inputs=pins,blocks={NAMES[0]:jobs},order=NAMES,policy=parent["policy"],
        identity=parent["identity"],roots={},cards={k:d["cards"][k] for k in KEYS},first=values))
    print("T901 locked",len(pins),KEYS,flush=True)
def run(entry,design,names,source,proof):
    d=read(design)
    assert d["identity"]==read(source.DESIGN)["identity"] and d["policy"]==read(source.DESIGN)["policy"]
    def paired(path):
        checks=read(proof)["checks"]
        rows=d["blocks"][path.name]
        for i in (0,2,4):
            k,l=[rows[j]["task"] for j in (i,i+1)]
            assert l==k.replace("_source","_scaled")
            a,b=[read(path/f"READY_{8+j}.json")["resets"][str(j)] for j in (i,i+1)]
            assert a==b==checks[k]==checks[l] and not a["native_steps"]
    def model(L,p,full=False):
        with patch.object(core,"ENTRY",source.ENTRY):
            return source.model(L,p,full)
    def config(b):
        return None,[dict(id=k,motion=v["motion"]) for k,v in d["cards"].items()]
    if sys.argv[1]=="audit":
        paired(base.BASE/sys.argv[2])
    core.ENTRY,core.DESIGN,core.PROTOCOL,core.NAMES,core.model=entry,design,PROTOCOL,names,model
    with ExitStack() as stack:
        for obj,k,v in [(leases,"checked_mask",side.recovery.mask_snapshot),(base,"open_session",mit.opened),
          (mit,"paired",paired),(fixed.base,"write",mit.checked_write),(base.window,"BLOCKS",["mit"]),(base.window,"configuration",config),
          (base.window,"motion_xy",mit.xy),(base.window,"positions",mit.positions),(base.window,"phase_checks",mit.checks)]:
            stack.enter_context(patch.object(obj,k,v))
        core.main()
if __name__=="__main__":
    if sys.argv[1]=="prepare":prepare()
    else:run(ENTRY,DESIGN,NAMES,side.parent,PROOF)
