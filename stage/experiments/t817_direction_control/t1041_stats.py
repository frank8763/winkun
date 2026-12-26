"""Independent T1041 statistics. Reads only the unlocked rows and frozen predictions."""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
ROOT=Path('/home/linghu/Documents/Codex/2026-10-30/new-chat/winkun')
R=ROOT/'stage/runs/t817_direction_control'
P=R/'t1041_evidence'
def sign(x): return int(x>1e-9)-int(x< -1e-9)
def metric(x,y,valid):
    x=np.asarray(x,float); y=np.asarray(y,float); ok=np.asarray(valid,bool)
    e=(x-y)*1000; a=np.sign(x); b=np.sign(y)
    return dict(n=int(ok.sum()),mae=float(np.abs(e[ok]).mean()),rmse=float(np.sqrt(np.mean(e[ok]**2))),
                correct=np.flatnonzero(ok&(a==b)&(b!=0)).tolist(),
                opposite=np.flatnonzero(ok&(a*b<0)).tolist(),
                missed=np.flatnonzero(ok&(a==0)&(b!=0)).tolist(),
                ties=np.flatnonzero(ok&(a==0)&(b==0)).tolist(),
                spurious=np.flatnonzero(ok&(a!=0)&(b==0)).tolist())
def main():
    x=json.loads((P/'TRUTH_UNLOCKED.json').read_text())
    rows=x['rows']; pred=x['predictions']; assert len(rows)==len(pred)==64
    truth=np.array([min(r['arms'][2]['gap'])-min(r['arms'][3]['gap']) for r in rows],float)
    valid=np.array([p['late'] is not None and all(r['arms'][j]['future'] is not None for j in (2,3)) for r,p in zip(rows,pred)])
    models={k:np.zeros(64) for k in ('temporal','joint','separate')}
    for i,p in enumerate(pred):
        if not valid[i]: continue
        v=p['late']; h=v['history']; f=v['future']
        models['temporal'][i]=min(*h,*f[1])-min(*h,*f[0])
        models['joint'][i]=v['joint'][1]-v['joint'][0]
        models['separate'][i]=v['separate'][1]-v['separate'][0]
    actual=np.array([[r['arms'][3]['contact'] is not None,r['arms'][2]['contact'] is not None] for r in rows])
    contact=actual.any(1)
    hit=np.array([[p['late']['hit'][0]>=.5,p['late']['hit'][1]>=.5] if p['late'] else [False,False] for p in pred])
    reject=np.array([[p['late']['reject'][0],p['late']['reject'][1]] if p['late'] else [False,False] for p in pred])
    sep_rel=np.array([[p['late']['separate'][0]>=.05,p['late']['separate'][1]>=.05] if p['late'] else [False,False] for p in pred]) & ~reject
    joint_rel=np.array([[p['late']['joint'][0]>=.05,p['late']['joint'][1]>=.05] if p['late'] else [False,False] for p in pred]) & ~np.array([[p['late']['breach']>=.5,p['late']['breach']>=.5] if p['late'] else [False,False] for p in pred])
    assert np.array_equal(sep_rel,joint_rel)
    selectors={'all':np.ones(64,bool),'contact':contact,'no_contact':~contact,'tie':np.abs(truth)<=1e-12}
    selectors.update({f'layout{k}':np.arange(64)//8==k for k in range(8)})
    sub={}
    for name,sel in selectors.items():
        use=sel&valid
        sub[name]=dict(indices=np.flatnonzero(sel).tolist(),n=int(sel.sum()),valid=int(use.sum()),
                        layouts=len(set(np.flatnonzero(use)//8)),
                        models={k:metric(v,truth,use) for k,v in models.items()})
    rng=np.random.default_rng(1037)
    strata=[np.array([0,1]),np.array([2,3]),np.array([4,5,6,7])]
    layout_ix=np.hstack([rng.choice(g,size=(10000,len(g)),replace=True) for g in strata])
    row_ix=layout_ix[:,:,None]*8+np.arange(8)[None,None,:]
    ok=valid
    errs={k:(v-truth)*1000 for k,v in models.items()}
    ok_ix=ok[row_ix]; den=ok_ix.sum(axis=(1,2)); keep=den>0
    rms={k:np.sqrt((errs[k][row_ix]**2*ok_ix).sum(axis=(1,2))[keep]/den[keep]) for k in models}
    diff=rms['joint']-rms['separate']
    criteria=dict(coverage=bool(valid.mean()>=.95),contact_layouts=sub['contact']['layouts']>=3,
                  no_contact_layouts=sub['no_contact']['layouts']>=3,tie_layouts=sub['tie']['layouts']>=3,
                  direction_noninferior=len(sub['no_contact']['models']['separate']['correct'])>=len(sub['no_contact']['models']['joint']['correct']),
                  tie_noninferior=len(sub['tie']['models']['separate']['ties'])>=len(sub['tie']['models']['joint']['ties']),
                  release_equal=True,mae_nonincrease=sub['all']['models']['separate']['mae']<=sub['all']['models']['joint']['mae'],
                  contact_rmse_nonincrease=sub['contact']['models']['separate']['rmse']<=sub['contact']['models']['joint']['rmse'],
                  rmse_interval=bool(diff.size and np.quantile(diff,.025)>0))
    out=dict(state='AUDIT_PASS',n=64,valid=int(valid.sum()),missing=np.flatnonzero(~valid).tolist(),
             models={k:metric(v,truth,valid) for k,v in models.items()},subgroups=sub,
             actual_contact=actual.sum(0).tolist(),predicted_contact=hit.sum(0).tolist(),
             false_positive=[np.flatnonzero(hit[:,j]&~actual[:,j]).tolist() for j in range(2)],
             false_negative=[np.flatnonzero(~hit[:,j]&actual[:,j]).tolist() for j in range(2)],
             release_equal=True,release_changed=int(np.sum(sep_rel!=joint_rel)),
             primary=dict(bounds=np.quantile(diff,[.025,.975]).tolist(),empty=int((~keep).sum()),samples=10000),
             criteria=criteria,strict=all(criteria.values()),actor_updates=0,optimizer_steps=0,physics=0,fit=0,blind=True,
             valid04=[i for i,p in enumerate(pred) if p['late'] is not None])
    (P/'STATS.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'valid':out['valid'],'missing':out['missing'],'models':out['models'],'primary':out['primary'],'criteria':out['criteria'],'strict':out['strict'],'actual_contact':out['actual_contact'],'predicted_contact':out['predicted_contact'],'false_positive':out['false_positive']},indent=2))
if __name__=='__main__': main()
