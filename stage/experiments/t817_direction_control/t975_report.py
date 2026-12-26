"""Post-exit independent T975 ledger and analysis of the two frozen cutoffs."""
import fcntl,math
from pathlib import Path
import numpy as np
from t952_trial import base,cal,fixed,leases,t,read,write

R=fixed.RUNS
D=base.DOC
E=Path(__file__).resolve().parent
raw=R/'t975_event'
out=R/'t975_report'
auth=D/'T975_EVENT_AUTHORIZATION.json'
sha='2cededbb6eb275fb13fcaba32f259cb9ca6487d078b18e3c159619236cd2ff99'
names=['brake_minus','brake_plus','drive_minus','drive_plus']


def verify():
    assert fixed.base.service.startticks(934815)!='37331757'
    assert fixed.sha(auth)==sha
    d=read(auth);leases.verify_inputs(d)
    assert not list(raw.rglob('FAIL*')) and not (raw/'STOP').exists()
    assert read(raw/'zero/RESULT.json')==read(raw/'verify/RESULT.json')
    t.check_receipt(raw/'LOCAL_READBACK.json')
    procs=[read(v) for v in raw.rglob('START.json')]
    assert len(procs)==24
    assert all(v['auth']==sha and fixed.base.service.startticks(v['pid'])!=str(v['ticks']) for v in procs)
    a=read(raw/'audit/RESULT.json');c=read(raw/'confirm/RESULT.json');p=read(raw/'review/RESULT.json')
    assert p==read(raw/'predict/RESULT.json') and not p['actor_updates'] and not p['fits']
    assert a['state']=='AUDIT_PASS' and a['score_sha']==fixed.sha(raw/'score/RESULT.json') and a['missing']==0
    assert c['state']=='RAW_CHECK_PASS'
    labs=read(raw/'score/RESULT.json')['analysis']
    loc={j:(s,k) for s,v in enumerate(d['slots']) for k,j in enumerate(v)}
    assert sorted(loc)==list(range(512))
    steps=decisions=0;keys=sorted(d['cards'])
    y=np.empty((128,4));hits=np.zeros_like(y,bool);parked=hits.copy()
    times=np.full_like(y,-1,dtype=int);who=times.copy()
    for j,(i,b) in enumerate(( (i,b) for b in range(4) for i in range(128) )):
        if j%8==0:cal.guard()
        s,k=loc[j];ep=raw/'measure'/f'slot{s}'/str(k)
        v=read(ep/'DONE.json')
        with np.load(ep/'trace.npz',allow_pickle=False) as z:
            flags=z['flags'].astype(bool)
            decisions+=len(z['actions'])
            assert len(z['actions'])==(v['steps']+99)//100
        assert v['key']==keys[i] and v['arm']==names[b]
        assert not flags[1] and not flags[3] and bool(flags[0])==bool(v['contacts'])
        pos=np.fromfile(ep/'pose.f64','<f8').reshape(-1,3)
        geo=np.load(ep/'geometry.npy',allow_pickle=False)[:,20:23]
        n=len(pos);assert n==v['steps'] and n+1==len(geo) and n<=2400
        assert flags[0] or (flags[2] and n==2400)
        hits[i,b]=flags[0];steps+=n
        parked[i,b]=flags[0] and n>500 and math.dist(pos[-1,:2],pos[-501,:2])<.025
        assert parked[i,b]==v['stopped_hit']
        y[i,b]=0. if flags[0] else max(0.,min(.25,float(geo.min())))
        crossed=np.flatnonzero(geo.min(1)<.05)
        if len(crossed) or flags[0]:
            first=int(crossed[0]) if len(crossed) else n
            times[i,b]=first;who[i,b]=geo[first].argmin()
    assert steps==a['physics']==c['frames']-512 and decisions==a['decisions']
    assert (y<.05).tolist()==(times>=0).tolist()
    phys=dict(steps=steps,decisions=decisions,contacts=int(hits.sum()),stopped=int(parked.sum()),
              clear=int((y>=.05).sum()),deadlines=int((~hits).sum()),arrivals=0,boundary=0,missing=0)
    for field,old in [('contacts','contacts'),('stopped','stopped'),('clear','clear'),('deadlines','completed')]:
        assert phys[field]==sum(e[old] for e in a['arms'].values())
    info=dict(physical=phys,pids_checked=len(procs),receipt_count=len(read(raw/'LOCAL_READBACK.json')['members']),
              frames=c['frames'],geometry_rechecked=a['geometry_rechecked'],gpu_check=c['gpu'],
              sampling=read(raw/'measure/SAMPLING.json'),wait_s=sum(read(raw/'measure'/f'slot{s}'/'END.json')['wait'] for s in range(16)),
              seconds={k:read(raw/k/'END.json')['seconds'] for k in d['roles'][:-1]},structure=a['groups'],
              actor_updates=0,predictor_fits=0,remote_readback=False)
    if not a['passed']:
        assert not p['passed'] and p['reason']=='STRUCTURE_GATE'
        return dict(**info,reason=p['reason'],passed=False)
    assert p['keys']==keys and y.tolist()==p['truth'] and hits.tolist()==p['contacts']
    pred=np.asarray(p['segments']);m=np.minimum(pred[:,:,0],pred[:,:,1])
    safe=y>=.05
    q=max([0.]+[float(v-u) for v,u in zip(m[:64].flat,y[:64].flat)])
    u=max((float(v) for v,s in zip(m[:64].flat,safe[:64].flat) if not s),default=None)
    assert u==p['calibration']['event'] and q==p['calibration']['numeric']
    def item(i,b):
        return dict(key=keys[i],layout=d['cards'][keys[i]]['layout'],arm=names[b],score_cm=float(m[i,b]*100),
            output_cm=(pred[i,b]*100).tolist(),actual_cm=float(y[i,b]*100),failure_at_s=float(times[i,b]*.002) if times[i,b]>=0 else None,
            closest_pedestrian=int(who[i,b]+1) if times[i,b]>=0 else None,contact=bool(hits[i,b]),parked=bool(parked[i,b]))
    numeric=[item(i,b) for i,b in np.argwhere(m[:64]-y[:64]==q)]
    event=[item(i,b) for i,b in np.argwhere((~safe[:64])&(m[:64]==u))] if u is not None else []
    extrema=dict(numeric=numeric,event=event)
    fit=m[64:];truth=y[64:];good=safe[64:];possible=good.any(1)
    open_m={'raw':fit>=.05,'numeric':fit>=q+.05,'event':fit>=.05 if u is None else (fit>=.05)&(fit>u)}
    assert np.all(~open_m['numeric']|open_m['event']) and np.all(~open_m['event']|open_m['raw'])
    top=float(fit[~good].max())
    extrema['test_worst']=[item(i+64,b) for i,b in np.argwhere((~good)&(fit==top))]
    best=np.where(good,fit,-np.inf).max(1)
    cap=(best>top)&(best>=.05)
    assert p['ceiling']==dict(max_unsafe=top,upper=int(cap.sum()))
    tags=np.asarray([labs['labels'][k]['category'] for k in keys[64:]])
    layouts=np.asarray([d['cards'][k]['layout'] for k in keys[64:]])
    kept={};checks={};profiles={}
    for name,passed in open_m.items():
        assert passed.tolist()==p['details'][name]['accepted']
        miss=passed&~good;keep=(passed&good).any(1);kept[name]=keep
        assert keep.tolist()==p['details'][name]['retained']
        assert int(miss.sum())==len(p['details'][name]['errors'])
        v=p['metrics'][name]
        assert (v['miss'],v['parked_miss'],v['contact_miss'],v['retained'],v['pair_miss'],v['false_release'])==(
          miss.sum(),(miss&parked[64:]).sum(),(miss&hits[64:]).sum(),keep.sum(),miss.reshape(32,8).any(1).sum(),(passed.any(1)&~possible).sum())
        assert v['early_miss']==(miss&(times[64:]<=1100)).sum() and v['late_miss']==(miss&(times[64:]>1100)).sum()
        for group,row in p['groups'][name].items():
            filt=((tags==group)|(layouts==group)) if group!='all' else np.ones(64,bool)
            assert (row['roots'],row['feasible'],row['retained'],row['miss'])==(filt.sum(),(possible&filt).sum(),(keep&filt).sum(),miss[filt].sum())
        checks[name]=[item(i+64,j) for i,j in np.argwhere(miss)]
    for group in ('all','brake','drive','both','flank','cross_front','cross_back'):
        fil=possible.copy() if group=='all' else possible&((tags==group)|(layouts==group))
        profiles[group]=dict(eligible=int(fil.sum()),best_safe_cm=sorted((best[fil]*100).tolist()),
            possible_above_unsafe=int((fil&cap).sum()),lost_to_floor=int((fil&(best<.05)).sum()),
            lost_to_overlap=int((fil&(best>=.05)&(best<=top)).sum()),
            rejected_despite_separation=int((fil&cap&~kept['event']).sum()))
    blocked=open_m['raw']&~open_m['event']
    assert int((blocked&~good).sum())==p['blocked_unsafe'] and int((blocked&good).sum())==p['blocked_safe']
    assert not p['lost'] and [keys[i+64] for i in np.flatnonzero(kept['event']&~kept['numeric'])]==p['added']
    assert (not blocked.any())==p['equivalent_to_raw']
    assert p['denom']['early']==((times[64:]>=0)&(times[64:]<=1100)).sum() and p['denom']['late']==(times[64:]>1100).sum()
    g=p['gate'];v=p['metrics']
    gate=dict(control_zero=not v['numeric']['miss'],zero_miss=not v['event']['miss'],
       zero_parked=not v['event']['parked_miss'],zero_contact=not v['event']['contact_miss'],
       no_false_release=not v['event']['false_release'],
       retention=v['event']['retained']>=math.ceil(.8*p['denom']['feasible']),
       gain=bool(p['added']))
    for group in ('brake','drive'):
        s=p['groups']['event'][group];gate[group]=s['retained']>=math.ceil(.75*s['feasible'])
    assert gate==g and all(g.values())==p['passed']
    cells=np.array([[int(x[i:i+2].sum()) for x in (possible,kept['numeric'],kept['event'])] for i in range(0,64,2)])
    assert cells.tolist()==p['counts']
    rng=np.random.default_rng(975);draw=rng.integers(0,32,(10000,32))
    den,lower,upper=cells[draw].sum(axis=1).T;sel=den>0
    assert sel.sum()==p['valid']
    assert np.percentile((upper[sel]-lower[sel])/den[sel],[2.5,97.5]).tolist()==p['gain_ci']
    return dict(**info,passed=p['passed'],gate=g,denom=p['denom'],metrics=p['metrics'],calibration=p['calibration'],
        gain_ci=p['gain_ci'],profiles=profiles,extrema=extrema,unsafe_releases=checks,
        gpu=read(raw/'predict/GPU.json'),raw_equivalence=p['equivalent_to_raw'],
        blocked_safe=p['blocked_safe'],blocked_unsafe=p['blocked_unsafe'],upper=int(cap.sum()))


if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print(cal.resource(),flush=True)
        res=verify()
        out.mkdir(exist_ok=False)
        write(out/'CHECK.json',res)
        print(res['physical'],res['passed'],res.get('gate'),flush=True)

