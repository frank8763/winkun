"""Post-exit arithmetic audit only. Does not call learners, controllers or simulation."""
from pathlib import Path
import hashlib,math,fcntl
import numpy as np
from t952_trial import base,cal,read,write,fixed,t,leases
R=fixed.RUNS; D=base.DOC; E=Path(__file__).resolve().parent
raw=R/'t974_segment'
out=R/'t974_report'
auth=D/'T974_SEGMENT_AUTHORIZATION.json'
names=['brake_minus','brake_plus','drive_minus','drive_plus']
def check():
    res=cal.resource()
    assert fixed.base.service.startticks(923635)!='37189976'
    assert fixed.sha(auth)=='c192781f2700775f125d06a11ddb5245aa502f7f7b6b92229f87641bdce3937b'
    d=read(auth);leases.verify_inputs(d);t.check_receipt(raw/'LOCAL_READBACK.json')
    starts=list(raw.rglob('START.json'));assert len(starts)==24
    for f in starts:
        z=read(f)
        assert z['auth']==fixed.sha(auth) and fixed.base.service.startticks(z['pid'])!=str(z['ticks'])
    assert not list(raw.rglob('FAIL*')) and read(raw/'zero/RESULT.json')==read(raw/'verify/RESULT.json')
    audit=read(raw/'audit/RESULT.json');confirm=read(raw/'confirm/RESULT.json')
    p=read(raw/'review/RESULT.json')
    assert audit['state']=='AUDIT_PASS' and confirm['state']=='RAW_CHECK_PASS' and not audit['missing']
    assert audit['score_sha']==fixed.sha(raw/'score/RESULT.json')
    assert p==read(raw/'predict/RESULT.json') and p['actor_updates']==0
    loc={j:(s,k) for s,a in enumerate(d['slots']) for k,j in enumerate(a)}
    assert sorted(loc)==list(range(1024))
    stats=dict(steps=0,contacts=0,stopped=0,deadlines=0,clear=0,decisions=0)
    y=np.zeros((256,4));early=y.copy();late=np.full_like(y,np.nan);hit=np.zeros_like(y,bool);stop=hit.copy()
    keys=sorted(d['cards'])
    for j in range(1024):
        if j%16==0:cal.guard()
        a,i=divmod(j,256)
        s,k=loc[j];f=raw/'measure'/f'slot{s}'/str(k)
        item=read(f/'DONE.json');assert item['key']==keys[i] and item['arm']==names[a]
        with np.load(f/'trace.npz',allow_pickle=False) as z:flags=z['flags'].astype(bool)
        xyz=np.fromfile(f/'pose.f64','<f8').reshape(-1,3)
        gap=np.load(f/'geometry.npy',allow_pickle=False)[:,20:23].min(1)
        n=len(xyz)
        assert len(gap)==n+1 and n==item['steps'] and n<=2400
        assert not flags[1] and not flags[3] and bool(flags[0])==bool(item['contacts'])
        assert flags[0] or (flags[2] and n==2400)
        hit[i,a]=flags[0]
        stop[i,a]=flags[0] and n>500 and math.dist(xyz[-1,:2],xyz[-501,:2])<.025
        assert stop[i,a]==item['stopped_hit']
        if flags[0]:gap[-1]=0
        gap=np.clip(gap,0,.25)
        y[i,a]=gap.min();early[i,a]=gap[:1101].min()
        if n>1100:late[i,a]=gap[1101:].min()
        stats['steps']+=n;stats['decisions']+=(n+99)//100
    stats.update(contacts=int(hit.sum()),stopped=int(stop.sum()),deadlines=int((~hit).sum()),clear=int((y>=.05).sum()))
    assert stats['steps']==audit['physics']==confirm['frames']-1024 and stats['decisions']==audit['decisions']
    for f,k in [('contacts','contacts'),('stopped','stopped'),('deadlines','completed'),('clear','clear')]:
        assert stats[f]==sum(v[k] for v in audit['arms'].values())
    assert np.array_equal(np.fmin(early,late),y)
    masks=[np.isfinite(v).sum(0).tolist() for v in [late[:128],late[128:192],late[192:]]]
    meta=dict(physical=stats,starts=len(starts),receipt_count=len(read(raw/'LOCAL_READBACK.json')['members']),
              actor_updates=0,remote_readback=False,resource=res,sampling=read(raw/'measure/SAMPLING.json'),
              observed_by_arm=masks,frames=confirm['frames'],geometry_rechecked=audit['geometry_rechecked'],
              wait_s=sum(read(raw/'measure'/f'slot{s}'/'END.json')['wait'] for s in range(16)),
              stages={k:read(raw/k/'END.json')['seconds'] for k in d['roles'][:-1]},
              groups=audit['groups'],gate=p['gate'] if 'gate' in p else {},passed=p['passed'])
    if not p['fits']:
        return dict(**meta,reason=p['reason'])
    assert masks==p['observed_by_arm'] and y.tolist()==p['truth'] and hit.tolist()==p['contacts']
    metrics={};kept={};target=y[192:];safe=target>=.05;feasible=safe.any(1)
    for name in ['whole','split']:
        z=np.asarray(p['models'][name]['predicted_segments'])
        pred=np.minimum(z[:,:,0],z[:,:,1])
        q=sorted(max(0.,max((pred[w]-y[w]).max() for w in (k,k+1))) for k in range(128,192,2))[29]
        assert q==p['calibration'][name]['q']
        test=pred[192:]
        ceiling=sum(any(c>=.05 and c>test[~safe].max() for c in r[b]) for b,r in zip(safe,test))
        assert ceiling==p['ceiling'][name]['upper']
        for tag,values in [(name+'_raw',test),(name,test-q)]:
            m=p['metrics'][tag];opened=values>=.05
            assert values.tolist()==p['details'][tag]['pred']
            miss=opened&~safe;valid=opened&safe
            assert int(miss.sum())==m['miss'] and int((hit[192:]&opened).sum())==m['contact_miss']
            assert int((stop[192:]&opened).sum())==p['mechanism'][tag]['parked']
            assert int((miss&(early[192:]<.05)).sum())==p['mechanism'][tag]['first']
            assert int((miss&(early[192:]>=.05)).sum())==p['mechanism'][tag]['later']
            assert int((opened.any(1)&~feasible).sum())==m['false_release']
            keep=valid.any(1);kept[tag]=keep
            assert int(keep.sum())==m['retained']
            assert abs(math.sqrt(math.fsum((x-v)**2 for x,v in zip(values.ravel(),target.ravel()))/256)*100-m['rmse_cm'])<1e-10
            # For each feasible but rejected root, distinguish the two reasons
            # for rejecting its real options, including complementary vetoes.
            causes={'first_only':0,'second_only':0,'both':0,'different_arms':0}
            cutoff=q if name==tag else 0.
            for j in np.flatnonzero(feasible&~keep):
                choices=z[192+j,safe[j]]-cutoff
                first,second=(choices<.05).all(0)
                reason=('both' if first and second else 'first_only' if first else 'second_only' if second else 'different_arms')
                causes[reason]+=1
            assert sum(causes.values())==int(feasible.sum()-keep.sum())
            metrics[tag]=dict(**m,vetoes=causes)
    assert [keys[192+i] for i,v in enumerate(kept['split']&~kept['whole']) if v]==p['added']
    assert [keys[192+i] for i,v in enumerate(kept['whole']&~kept['split']) if v]==p['lost']
    assert all(p['gate'].values())==p['passed']
    return dict(**meta,metrics=metrics,denom=p['denom'],gain_ci=p['gain_ci'],valid=p['valid'],
        added=p['added'],lost=p['lost'],errors=p['mechanism'],ceilings=p['ceiling'],gpu=read(raw/'predict/GPU.json'))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        z=check()
        out.mkdir(exist_ok=True)
        write(out/'CHECK.json',z)
        print(z['physical'],z['passed'],z['gate'])

