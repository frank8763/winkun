"""T1039 independent accounting of the failed, non-blind T1038 readout."""
from __future__ import annotations
import fcntl, hashlib, json, math, os, statistics, time
from pathlib import Path
import numpy as np
import t1035_audit as old
from t1026_early import s, workers, guard, write, read, R, D, E, base, fixed, t
from t990_confirm import _sha, _retired, _receipt, _ledger

ROOT=Path('/home/linghu/Documents/Codex/2026-10-30/new-chat/winkun')
H=R/'t1037_factor'; P=R/'t1038_evidence'; OUT=R/'t1039_accounting'
REG=D/'T1037_FACTOR_AUTHORIZATION.json'; AUTH=D/'T1039_ACCOUNTING_AUTHORIZATION.json'
HERE=Path(__file__).resolve(); FROZEN=R/'t1035_evidence'/'FROZEN.json'
FROZEN_SHA='139cb2c7294bd7df1b88fe1f575c0ea61b25b6f16f8af5fe1c25cc1fb6a9a6fe'
FORECAST_SHA='8a8d2be538a4787b8068d0163bbf7c8f7437e7e3988f848516f250c533deb10d'
ARMS=['center','base','advance','unbraked']
old.H=H; old.PRE=R/'t1035_evidence'; old.OUT=P; old.REG=REG
old.clone_read=lambda i,base:(None,None)

def prior():
    assert not OUT.exists() and not AUTH.exists()
    assert _sha(REG)=='8866aef633930e88bed30fdb68cd65fe9219cb4cf4f02c80c160550f52832a5a'
    assert _sha(H/'LOCAL_READBACK.json')=='bd298dcc3b08f0370665ea74d7d869bf2ca9de91d3110bb2ccc5dc1fd498a203'
    assert _sha(FROZEN)==FROZEN_SHA
    assert _sha(P/'FORECAST.json')==FORECAST_SHA
    q=read(H/'audit/RESULT.json'); assert q['state']=='AUDIT_PASS' and q['actor_updates']==0
    assert read(P/'FAILURE_read.json') and not list(OUT.rglob('FAIL*'))
    files=[HERE,E/'t1035_audit.py',E/'t1035_risk.py',E/'t1038_readout.py',
           D/'T1037_FACTOR_PROTOCOL.md',D/'T1037_FACTOR_SOURCES.md',REG,
           H/'LOCAL_READBACK.json',H/'audit/RESULT.json',FROZEN,
           P/'FORECAST.json',P/'test_read/RESULT.json',P/'FAILURE_read.json',
           D/'T1038_FAILURE.md']
    meta=dict(inputs={base.pin(x):_sha(x) for x in files}, physical_receipt=_sha(H/'LOCAL_READBACK.json'),
              forecast=FORECAST_SHA,frozen=FROZEN_SHA,blind=False,physical=0,fit=0,
              actor_updates=0,optimizer_steps=0,start_ns=time.time_ns(),cpu=workers.topology(),
              seconds=3600,bytes_max=64*2**20)
    write(AUTH,meta); OUT.mkdir()

def rows_read():
    spec=read(REG); proof=read(H/'verify/RESULT.json')
    raw={(r['key'],r['arm']):r for r in read(H/'score/RESULT.json')['rows']}
    out=[]
    for i in range(64):
        guard(); rec,_=old.read_one(i,spec,proof,raw)
        assert rec['clone'] is None
        out.append(rec)
    return out

def sg(x):
    return int(x>1e-9)-int(x< -1e-9)

def metric(x,y,valid):
    e=(np.asarray(x)-np.asarray(y))*1000
    ok=np.asarray(valid,bool); z=np.sign(np.asarray(x)); t0=np.sign(np.asarray(y))
    return dict(n=int(ok.sum()),mae=float(np.abs(e[ok]).mean()),rmse=float(np.sqrt(np.mean(e[ok]**2))),
                correct=np.flatnonzero(ok&(z==t0)&(t0!=0)).tolist(),
                opposite=np.flatnonzero(ok&(z*t0<0)).tolist(),
                missed=np.flatnonzero(ok&(z==0)&(t0!=0)).tolist(),
                ties=np.flatnonzero(ok&(z==0)&(t0==0)).tolist(),
                spurious=np.flatnonzero(ok&(z!=0)&(t0==0)).tolist())

def evaluate(rows,pred):
    assert len(rows)==len(pred)==64
    truth=np.array([min(r['arms'][2]['gap'])-min(r['arms'][3]['gap']) for r in rows],float)
    valid=np.array([p.get('late') is not None and all(r['arms'][j]['future'] is not None for j in (2,3)) for r,p in zip(rows,pred)])
    temporal=np.zeros(64); separate=np.zeros(64); joint=np.zeros(64)
    for i,p in enumerate(pred):
        if not valid[i]: continue
        v=p['late']; temporal[i]=min(*v['history'],*v['future'][1])-min(*v['history'],*v['future'][0])
        separate[i]=v['separate'][1]-v['separate'][0]
        joint[i]=v['joint'][1]-v['joint'][0]
    models={'temporal':temporal,'joint':joint,'separate':separate}
    contact=np.array([any(r['arms'][j]['contact'] is not None for j in (2,3)) for r in rows])
    actual=np.array([[r['arms'][3]['contact'] is not None,r['arms'][2]['contact'] is not None] for r in rows])
    hit=np.array([[p['late']['hit'][0]>=.5,p['late']['hit'][1]>=.5] if p.get('late') else [False,False] for p in pred])
    reject=np.array([[p['late']['reject'][0],p['late']['reject'][1]] if p.get('late') else [False,False] for p in pred])
    sep_rel=np.array([[p['late']['separate'][0]>=.05,p['late']['separate'][1]>=.05] if p.get('late') else [False,False] for p in pred]) & ~reject
    joint_rel=np.array([[p['late']['joint'][0]>=.05,p['late']['joint'][1]>=.05] if p.get('late') else [False,False] for p in pred]) & ~np.array([[p['late']['breach']>=.5,p['late']['breach']>=.5] if p.get('late') else [False,False] for p in pred])
    assert np.array_equal(sep_rel,joint_rel)
    subgroup={}
    selectors={'all':np.ones(64,bool),'contact':contact,'no_contact':~contact,'tie':np.isclose(truth,0,atol=1e-12)}
    selectors.update({f'layout{k}':np.arange(64)//8==k for k in range(8)})
    for name,sel in selectors.items():
        use=sel&valid
        subgroup[name]=dict(indices=np.flatnonzero(sel).tolist(),n=int(sel.sum()),valid=int(use.sum()),
                            layouts=len(set(np.flatnonzero(use)//8)),
                            metrics={k:metric(v,truth,use) for k,v in models.items()})
    rng=np.random.default_rng(1037)
    strata=[np.array([0,1]),np.array([2,3]),np.array([4,5,6,7])]
    layout_ix=np.hstack([rng.choice(g,size=(10000,len(g)),replace=True) for g in strata])
    row_ix=layout_ix[:,:,None]*8+np.arange(8)[None,None,:]
    ok=valid.reshape(8,8)
    errs={k:((v-truth)*1000).reshape(8,8) for k,v in models.items()}
    ok_ix=ok[row_ix]
    den=ok_ix.sum(axis=(1,2)); keep=den>0
    rms={k:np.sqrt((errs[k][row_ix]**2*ok_ix).sum(axis=(1,2))[keep]/den[keep]) for k in models}
    diff=rms['temporal']-rms['separate']
    return dict(state='AUDIT_PASS',n=64,valid=int(valid.sum()),missing=np.flatnonzero(~valid).tolist(),
                models={k:metric(v,truth,valid) for k,v in models.items()},
                subgroups=subgroup,primary=dict(bounds=np.quantile(diff,[.025,.975]).tolist(),empty=int((~keep).sum())),
                actual_contact=actual.sum(0).tolist(),predicted_contact=hit.sum(0).tolist(),
                false_positive=[np.flatnonzero(hit[:,j]&~actual[:,j]).tolist() for j in range(2)],
                false_negative=[np.flatnonzero(~hit[:,j]&actual[:,j]).tolist() for j in range(2)],
                release_equal=True,actor_updates=0,optimizer_steps=0,blind=False,
                criterion=dict(coverage=bool(valid.mean()>=.95),contact_layouts=subgroup['contact']['layouts'],
                    no_contact_layouts=subgroup['no_contact']['layouts'],tie_layouts=subgroup['tie']['layouts'],
                    direction_noninferior=len(subgroup['no_contact']['metrics']['separate']['correct'])>=len(subgroup['no_contact']['metrics']['joint']['correct']),
                    release_equal=True,mae_nonincrease=subgroup['all']['metrics']['separate']['mae']<=subgroup['all']['metrics']['joint']['mae'],
                    contact_rmse_nonincrease=subgroup['contact']['metrics']['separate']['rmse']<=subgroup['contact']['metrics']['joint']['rmse'],
                    positive_interval=bool(diff.size and diff.min()>0)),
                physically_blind=False)

def main():
    prior()
    d=read(AUTH); s.leases.verify_inputs(d)
    rows=rows_read(); pred=read(P/'FORECAST.json')['predictions']
    result=evaluate(rows,pred)
    write(OUT/'RESULT.json',result)
    rec=dict(result)
    rec['rows_hash']=hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    rec['forecast_sha']=_sha(P/'FORECAST.json')
    write(OUT/'RECOUNT.json',rec)
    write(OUT/'START.json',dict(pid=os.getpid(),ticks=fixed.base.service.startticks(os.getpid()),auth=_sha(AUTH),cpu=14))
    write(OUT/'END.json',dict(state='PASS',actor_updates=0,physical=0,fit=0))
    files=[AUTH,H/'LOCAL_READBACK.json',H/'audit/RESULT.json',FROZEN,P/'FORECAST.json',P/'test_read/RESULT.json',P/'FAILURE_read.json',
           D/'T1038_FAILURE.md',D/'T1039_ACCOUNTING_PROTOCOL.md',HERE,OUT/'RESULT.json',OUT/'RECOUNT.json',OUT/'START.json',OUT/'END.json']
    t.receipt(files,OUT/'LOCAL_READBACK.json')
    print(json.dumps({k:result[k] for k in ('valid','models','primary','criterion','actual_contact','predicted_contact','false_positive','false_negative','blind')},indent=2))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
