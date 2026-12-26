"""Post-registration interpretation. Read receipts only. No simulator or predictor fitting."""
import math,hashlib,fcntl,itertools,os
from pathlib import Path
import numpy as np
from t952_trial import read,write,fixed,base,t,cal
D=base.DOC;R=fixed.RUNS;raw=R/'t968_pair';out=R/'t968_report'
ARMS=['brake_minus','brake_plus','drive_minus','drive_plus']

def confirm():
    for r in ('t965_paper','t966_967_report','t968_pair'):t.check_receipt(R/r/'LOCAL_READBACK.json')
    assert fixed.base.service.startticks(882371)!='36032019'
    starts=[]
    for p in sorted(raw.rglob('START.json')):
        a=read(p);assert fixed.base.service.startticks(a['pid'])!=a['ticks']
        starts.append(a)
    assert len(starts)==23 and not list(raw.rglob('FAIL*'))
    au=read(raw/'audit/RESULT.json');assert au['state']=='AUDIT_PASS'
    assert fixed.sha(raw/'score/RESULT.json')==au['score_sha']
    assert read(raw/'review/RESULT.json')==read(raw/'predict/RESULT.json')
    assert read(raw/'verify/RESULT.json')==read(raw/'zero/RESULT.json')
    return starts

def analyze():
    starts=confirm();au=read(raw/'audit/RESULT.json');trial=read(raw/'review/RESULT.json')
    src=read(raw/'score/RESULT.json');roots=src['data']['roots']
    auth=read(D/'T968_PAIR_AUTHORIZATION.json')
    assert len(roots)==256 and src['data']['physics']==au['physics']
    rows=read(raw/'measure/RESULT.json');assert len(rows)==1024
    assert not any(r['outcome'] not in ('timeout','collision') for r in rows)
    assert sum(r['steps'] for r in rows)==au['physics']
    counts=dict(steps=au['physics'],decisions=au['decisions'],geometry=au['geometry_rechecked'],
        contacts=sum(r['outcome']=='collision' for r in rows),censored=sum(r['outcome']=='timeout' for r in rows),
        stopped=sum(r['stopped_hit'] for r in rows),clear=sum(r['outcome']=='timeout' and r['min_gap']>=.05 for r in rows),
        post_clear=sum(a['clear'] for r in roots.values() for a in r['arms'].values()),entries=len(starts))
    summary=dict(note='Post-registration descriptive checks only. No change to gates or model.',counts=counts,
        physical=au,matched=src['analysis']['groups'],gate=trial['gate'])
    if not au['quality']:
        summary['problems']={k:v for k,v in src['analysis']['pairs'].items() if not v['matched']}
        return summary
    keys=sorted(roots)[192:];assert all(auth['cards'][k]['split']=='test' for k in keys)
    result=[];den=trial['denom'];pre_low=[];hmatch=[]
    for i,k in enumerate(keys):
        r=roots[k];a=[r['arms'][name] for name in ARMS]
        entry=dict(key=k,layout=r['layout'],side=r['side'],parked=r['parked'],
              label=src['analysis']['labels'][k],prefix=min(v['pre_gap'] for v in a),
              margin=[0. if v['hit'] else min(.25,max(0.,min(v['gap']))) for v in a],
              contact=[bool(v['hit']) for v in a],steps=sum(v['steps'] for v in a),
              during=[v['forced_min'] for v in a],released=[v['continuation_min'] for v in a],
              continued=sum(v['continued'] for v in a),memory=r['signatures']['memory'])
        assert entry['margin']==trial['truth'][192+i] and entry['contact']==trial['contacts'][192+i]
        ep=raw/'measure'/f'slot{i%16}'/str((192+i)//16)
        with np.load(ep/'trace.npz',allow_pickle=False) as f:
            packet=f['states'][:11].copy()
        now=packet[-1,np.r_[0:57,117:119]]
        if i%2:
            assert prev.tobytes()==now.tobytes() and old.tobytes()!=packet[:10,:48].tobytes()
            hmatch.append(dict(pair=k[:4],rays_different=int((old!=packet[:10,:48]).sum()),
                          current_sha=hashlib.sha256(now.tobytes()).hexdigest()))
        else:prev,old=now.copy(),packet[:10,:48].copy()
        result.append(entry)
    y=np.array([r['margin'] for r in result])*100
    safe=y>=5;ok=safe.any(1);pairs=safe.reshape(32,2,4)
    assert int(ok.sum())==den['feasible'] and int(safe.sum())==den['safe']
    common=pairs.all(1).any(1);either=pairs.any((1,2));disjoint=pairs.any(2).all(1)&~common
    y2=y.reshape(32,2,4);mid=y2.mean(1)
    bound=math.sqrt(float(((y2[:,1]-y2[:,0])**2).mean())/4)
    assert abs(bound-math.sqrt(float(((y2-mid[:,None,:])**2).mean())))<1.e-12
    metrics=trial['metrics'];details=trial['details']
    single=np.array(details['last']['pred'])*100
    assert np.allclose(single[::2],single[1::2],rtol=0,atol=1.e-9)
    assert abs(float(((single[::2]-mid)**2).mean())+bound**2-metrics['last']['rmse_cm']**2)<1.e-9
    # Enumerate the 16 possible release masks separately per pair to check the bound.
    best=0
    for pair in pairs:
        values=[]
        for a in itertools.product((False,True),repeat=4):
            if not (np.array(a)&~pair).any():values.append(int((pair&np.array(a)).any(1).sum()))
        best+=max(values)
    assert best==2*int(common.sum())
    pred={};errors={}
    for name,j in details.items():
        z=np.array(j['pred'])*100
        assert abs(float(np.sqrt(((z-y)**2).mean()))-metrics[name]['rmse_cm'])<1.e-10
        accepted=z>=5
        assert int((accepted&~safe).sum())==metrics[name]['miss']
        pred[name]=(100*np.array(j['pred'])).tolist()
        errors[name]=dict(unsafe_arms=[[keys[a],ARMS[b]] for a,b in zip(*np.nonzero(accepted&~safe))],
            feasible_rejected=[keys[a] for a in np.where(ok&~(accepted&safe).any(1))[0]],
            released_none=[keys[a] for a in np.where(~ok&accepted.any(1))[0]],
            safe_arms_accepted=int((accepted&safe).sum()))
    summary.update(denom=den,metrics=metrics,interval=trial['interval'],predicted_cm=pred,errors=errors,
        offset_cm={name:100*x['cut_m'] for name,x in trial['calibration'].items()},
        bound=dict(rmse_cm=bound,best_zero_miss_kept=best,common=int(common.sum()),disjoint_both_possible=int(disjoint.sum()),
          neither_possible=int((~either).sum()),just_one_possible=int((ok.reshape(32,2).sum(1)==1).sum())),
        pairs=hmatch,rows=result,
        test=dict(prefix_below=sum(r['prefix']<.05 for r in result),steps=sum(r['steps'] for r in result),
                  contacts=sum(sum(r['contact']) for r in result),continued=sum(r['continued'] for r in result)))
    return summary
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cal.resource()
        s=analyze();out.mkdir();write(out/'CHECK.json',s)
        print(s['counts'],s.get('bound'),s.get('denom'),s.get('offset_cm'),s.get('gate'))
