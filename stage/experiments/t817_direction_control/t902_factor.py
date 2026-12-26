"""Complete the crossed offset-by-span controls for three declared encounter shapes."""
import sys,os,copy
from pathlib import Path
import numpy as np
import t901_ablation as a
from t901_ablation import mit,base,fixed,leases,side,read

ENTRY=Path(__file__).resolve()
FAILED=base.BASE/"t902_factor_reset"
PROOF=base.BASE/"t902_factor_reset_recovery"/"RESULT.json"
DESIGN=base.DOC/"T902_FACTOR_DESIGN.json"
NAMES=["t902_factor_panel_00","t902_factor_panel_01"]
def build():
    assert not DESIGN.exists() and all(not (base.BASE/n).exists() and not fixed.authorization(n).exists() for n in NAMES)
    assert os.sched_getaffinity(0)<=leases.resource_sample()[0]
    audit,p=mit.checked(base.BASE/a.NAMES[0])
    assert len(audit["rows"])==6 and p["native_attempts"]==6
    receipt=fixed.RUNS/"t901_ablation_report"/"LOCAL_READBACK.json"
    base.window.small.checked_members(receipt)
    d=read(mit.DESIGN)
    files,_=a.check_source()
    files.extend([base.DOC/"T902_ZERO_RECOVERY.md",*(x for x in FAILED.rglob("*") if x.is_file()),receipt,ENTRY,ENTRY.with_name("t902_zero.py"),a.DESIGN,base.BASE/a.NAMES[0]/"LOCAL_READBACK.json"])
    cards={};blocks={}
    for mode,n in zip("DE",NAMES):
        blocks[n]=[]
        for i in [0,2,3]:
            for speed in ("source","scaled"):
                tail=f"{i}_{speed}"
                k=mode+tail
                b,c=(d["cards"][m+tail] for m in "BC")
                row=copy.deepcopy(b)
                s,g=np.array(b["pose"][:2]),np.array(b["goal"])
                left=np.array([s[1]-g[1],g[0]-s[0]])/np.linalg.norm(g-s)
                org,end=[np.array(b["motion"][f]) for f in ("origin_xy","dest")]
                for f,x in (("origin_xy",org),("dest",end)):
                    half=.5*x+.25*(org+end)
                    expected=half+.5*left
                    np.testing.assert_allclose(c["motion"][f],expected,rtol=0,atol=1e-13)
                    point=half if mode=="D" else x+.5*left
                    assert np.abs(point).max()<7.5
                    row["motion"][f]=point.tolist()
                assert row["limit"]==80000 and np.linalg.norm(s-row["motion"]["origin_xy"])>1.25
                cards[k]=row
                blocks[n].append(dict(task=k,arm="T895",seed=None,limit=80000,environment="dynamic"))
    assert len(cards)==12 and sum(j["limit"] for n in NAMES for j in blocks[n])==960000
    pins=dict(d["inputs"])
    pins.update({base.pin(p):fixed.sha(p) for p in files})
    leases.verify_inputs(dict(inputs=pins))
    return dict(inputs=pins,cards=cards,roots={},blocks=blocks,order=NAMES,policy=d["policy"],identity=d["identity"])
def main():
    if sys.argv[1]=="prepare":
        d=build()
        proof=read(PROOF)
        assert proof["source"]==fixed.sha(ENTRY) and proof["protocol"]==fixed.sha(a.PROTOCOL)
        assert proof["steps"]==0 and set(proof["checks"])==set(d["cards"])
        assert proof["cards"]==d["cards"]
        d["inputs"][base.pin(PROOF)]=fixed.sha(PROOF)
        base.dump(DESIGN,d)
        print("locked",len(d["inputs"]),sorted(leases.resource_sample()[0]),flush=True)
    else:
        a.run(ENTRY,DESIGN,NAMES,side,PROOF)
if __name__=="__main__":main()
