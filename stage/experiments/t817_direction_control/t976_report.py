"""Post-exit independent T976 ledger and audit of the paired predictions."""
import fcntl,math
from pathlib import Path
import numpy as np
from t952_trial import base,cal,fixed,leases,t,read,write

R=fixed.RUNS
D=base.DOC
E=Path(__file__).resolve().parent
raw=R/'t976_feasible'
out=R/'t976_report'
auth=D/'T976_FEASIBLE_AUTHORIZATION.json'
sha='49d43d4a6c9bc2799edba6507be2fbd5e17809b9b2c8e8b89e0ce627e5017e43'
names=['brake_minus','brake_plus','drive_minus','drive_plus']


def verify():
    assert fixed.base.service.startticks(945395)!='37425408'
    assert fixed.sha(auth)==sha
    d=read(auth);leases.verify_inputs(d)
    assert not list(raw.rglob('FAIL*')) and not (raw/'STOP').exists()
    assert read(raw/'zero/RESULT.json')==read(raw/'verify/RESULT.json')
    t.check_receipt(raw/'LOCAL_READBACK.json')
    procs=[read(v) for v in raw.rglob('START.json')]
    assert len(procs)==24
    assert all(v['auth']==sha and fixed.base.service.startticks(v['pid'])!=str(v['ticks']) for v in procs)
    a=read(raw/'audit/RESULT.json');c=read(raw/'confirm/RESULT.json');p=read(raw/'review/RESULT.json')
    assert p==read(raw/'predict/RESULT.json') and not p['actor_updates'] and p['fits'] in (0,2)
    assert a['state']=='AUDIT_PASS' and a['score_sha']==fixed.sha(raw/'score/RESULT.json') and a['missing']==0
    assert c['state']=='RAW_CHECK_PASS'
    labs=read(raw/'score/RESULT.json')['analysis']
    loc={j:(s,k) for s,v in enumerate(d['slots']) for k,j in enumerate(v)}
    assert sorted(loc)==list(range(1024))
    steps=decisions=0;keys=sorted(d['cards'])
    y=np.empty((256,4));hits=np.zeros_like(y,bool);parked=hits.copy()
    times=np.full_like(y,-1,dtype=int);who=times.copy()
    for j,(i,b) in enumerate(( (i,b) for b in range(4) for i in range(256) )):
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
    assert steps==a['physics']==c['frames']-1024 and decisions==a['decisions']
    assert (y<.05).tolist()==(times>=0).tolist()
    phys=dict(steps=steps,decisions=decisions,contacts=int(hits.sum()),stopped=int(parked.sum()),
              clear=int((y>=.05).sum()),deadlines=int((~hits).sum()),arrivals=0,boundary=0,missing=0)
    for field,old in [('contacts','contacts'),('stopped','stopped'),('clear','clear'),('deadlines','completed')]:
        assert phys[field]==sum(e[old] for e in a['arms'].values())
    info=dict(physical=phys,pids_checked=len(procs),receipt_count=len(read(raw/'LOCAL_READBACK.json')['members']),
              frames=c['frames'],geometry_rechecked=a['geometry_rechecked'],gpu_check=c['gpu'],
              sampling=read(raw/'measure/SAMPLING.json'),wait_s=sum(read(raw/'measure'/f'slot{s}'/'END.json')['wait'] for s in range(16)),
              seconds={k:read(raw/k/'END.json')['seconds'] for k in d['roles'][:-1]},structure=a['groups'],
              actor_updates=0,predictor_fits=p['fits'],remote_readback=False)
    if not p['fits']:
        assert not p['passed'] and 'reason' in p
        return dict(**info,reason=p['reason'],passed=False)
    assert p['keys']==keys and y.tolist()==p['truth'] and hits.tolist()==p['contacts']
    assert p['solves']==10 and p['fits']==2
    yc=y[128:192];yt=y[192:];safe=yt>=.05;ok=safe.any(1)
    tags=np.asarray([labs['labels'][k]['category'] for k in keys[192:]])
    layouts=np.asarray([d['cards'][k]['layout'] for k in keys[192:]])
    assert (tags!='neither').tolist()==ok.tolist()
    den=p['denom']
    assert den==dict(pairs=32,feasible=int(ok.sum()),none=int((~ok).sum()),
        opposite=a['groups']['test']['opposite'],unsafe=int((yt<.05).sum()),contacts=int(hits[192:].sum()),
        safe=int(safe.sum()),stopped=int(parked[192:].sum()),early=int(((times[192:]>=0)&(times[192:]<=1100)).sum()),
        late=int((times[192:]>1100).sum()))
    kept={};scores={};keeps={};sources={};slices={};seps={};admit={};extrema={};cutoffs={}
    def item(i,b):
        return dict(key=keys[i],layout=d['cards'][keys[i]]['layout'],category=labs['labels'][keys[i]]['category'],
                   arm=names[b],score_cm=float(m[i,b]*100),actual_cm=float(y[i,b]*100),
                   failure_at_s=float(times[i,b]*.002) if times[i,b]>=0 else None,
                   closest_pedestrian=int(who[i,b]+1) if times[i,b]>=0 else None,contact=bool(hits[i,b]),parked=bool(parked[i,b]))
    for model in ['control','joint']:
        m=np.asarray(p['models'][model]['predicted_segments']).min(axis=2)
        assert np.isfinite(m).all() and m.shape==(256,4)
        scores[model]=m
        mc=m[128:192];test=m[192:]
        # Both partitions have all-fail starts, so both maxima exist.
        bads=[max([v for row,ys in zip(mc[i:i+2],yc[i:i+2]) for v,u in zip(row,ys) if u<.05],default=None)
              for i in range(0,64,2)]
        q=max(v for v in bads if v is not None);cutoffs[model]=float(q)
        assert p['calibration'][model]['threshold']==q and bads==p['calibration'][model]['pair_max']
        assert not ((mc>=.05)&(mc>q)&(yc<.05)).any()
        assert p['calibration'][model]['raw_miss']==int(((mc>=.05)&(yc<.05)).sum())
        top=float(test[~safe].max())
        best=np.where(safe,test,-np.inf).max(1)
        seps[model]=best>top
        extrema[model]=dict(calibration=[item(128+i,b) for i,b in np.argwhere((mc==q)&(yc<.05))],
                            test=[item(192+i,b) for i,b in np.argwhere((test==top)&~safe)])
        assert p['ceiling'][model]==dict(max_unsafe=top,separated=int((best>top).sum()),
                                        upper=int(((best>=.05)&(best>top)).sum()))
        for name,passed in ((model+'_raw',test>=.05),(model,(test>=.05)&(test>q))):
            assert passed.tolist()==p['details'][name]['opened']
            miss=passed&~safe;keep=(passed&safe).any(1);kept[name]=keep;admit[name]=passed
            assert keep.tolist()==p['details'][name]['kept']
            assert int(miss.sum())==len(p['details'][name]['misses'])
            v=p['metrics'][name]
            assert (v['miss'],v['parked_miss'],v['contact_miss'],v['retained'],v['pair_miss'],v['false_release'])==(
              miss.sum(),(miss&parked[192:]).sum(),(miss&hits[192:]).sum(),keep.sum(),
              miss.reshape(32,8).any(1).sum(),(passed.any(1)&~ok).sum())
            assert v['early_miss']==(miss&(times[192:]<=1100)).sum() and v['late_miss']==(miss&(times[192:]>1100)).sum()
            assert abs(v['raw_rmse_cm']-math.sqrt(math.fsum(((test-yt)**2).ravel())/256)*100)<1e-10
            for group,row in p['groups'][name].items():
                filt=((tags==group)|(layouts==group)) if group!='all' else np.ones(64,bool)
                assert (row['roots'],row['feasible'],row['retained'],row['miss'])==(filt.sum(),(ok&filt).sum(),(keep&filt).sum(),miss[filt].sum())
            sources[name]=[item(i+192,j) for i,j in np.argwhere(miss)]
        slices[model]={}
        for group in ('all','brake','drive','both','flank','cross_front','cross_back'):
            sel=ok.copy() if group=='all' else ok&((tags==group)|(layouts==group))
            slices[model][group]=dict(feasible=int(sel.sum()),separated=int((sel&seps[model]).sum()),
                retained=int((sel&kept[model]).sum()),below_floor=int((sel&(best<.05)).sum()),
                overlap=int((sel&(best>=.05)&(best<=top)).sum()),
                calibration_rejection=int((sel&(best>=.05)&(best>top)&~kept[model]).sum()))
    # A single state correction may move absolute scores, not their action differences.
    shift=np.asarray(p['models']['joint']['shift_m'])
    assert not np.count_nonzero(p['models']['control']['shift_m'])
    err=float(np.abs(scores['joint']-scores['control']-shift[:,None]).max())
    err2=float(np.abs(np.diff(scores['joint'],axis=1)-np.diff(scores['control'],axis=1)).max())
    assert err<=1e-10 and err2<=1e-10
    assert p['details']['control']['choices']==p['details']['joint']['choices']
    ma=kept['control'];mb=kept['joint']
    def keys_for(mask):
        return [keys[k+192] for k in np.flatnonzero(mask)]
    assert keys_for(mb&~ma)==p['added'] and keys_for(ma&~mb)==p['lost']
    def changes(mask):
        g=shift[192:][mask]*100
        return dict(n=len(g),added=keys_for(mask&mb&~ma),lost=keys_for(mask&ma&~mb),
                    gained_separation=keys_for(mask&seps['joint']&~seps['control']),
                    lost_separation=keys_for(mask&seps['control']&~seps['joint']),
                    shift_cm=np.quantile(g,[0,.5,1]).tolist() if len(g) else [])
    changes_by_group={group:changes((tags==group)|(layouts==group)) for group in
                      ('brake','drive','both','neither','flank','cross_front','cross_back')}
    changes_by_group['feasible']=changes(ok)
    changes_by_group['all_fail']=changes(~ok)
    gate=dict(control_zero=not sources['control'],zero_miss=not sources['joint'],
      zero_parked=not p['metrics']['joint']['parked_miss'],zero_contact=not p['metrics']['joint']['contact_miss'],
      no_false_release=not p['metrics']['joint']['false_release'],
      retention=int(mb.sum())>=math.ceil(.8*den['feasible']),gain=int(mb.sum())>int(ma.sum()),
      separation=int(seps['joint'].sum())>int(seps['control'].sum()))
    for group in ('brake','drive'):
        v=slices['joint'][group];gate[group]=v['retained']>=math.ceil(.75*v['feasible'])
    assert gate==p['gate'] and all(gate.values())==p['passed']
    cells=np.array([[int(x[i:i+2].sum()) for x in (ok,ma,mb)] for i in range(0,64,2)])
    assert cells.tolist()==p['counts']
    rng=np.random.default_rng(976);draw=rng.integers(0,32,(10000,32))
    size,first,second=cells[draw].sum(axis=1).T;sel=size>0
    assert sel.sum()==p['valid']
    assert np.percentile((second[sel]-first[sel])/size[sel],[2.5,97.5]).tolist()==p['gain_ci']
    switched={}
    for tail in ('','_raw'):
        orig=admit['control'+tail];joint=admit['joint'+tail]
        switched['raw' if tail else 'event']=dict(
            added_unsafe=int((~orig&joint&~safe).sum()),removed_unsafe=int((orig&~joint&~safe).sum()),
            added_safe=int((~orig&joint&safe).sum()),removed_safe=int((orig&~joint&safe).sum()))
    return dict(**info,passed=p['passed'],gate=gate,denom=den,metrics=p['metrics'],thresholds_m=cutoffs,
        ceiling=p['ceiling'],gain_ci=p['gain_ci'],profiles=slices,extrema=extrema,unsafe_releases=sources,
        gpu=read(raw/'predict/GPU.json'),action_difference_error=err2,translation_error=err,changes=changes_by_group,
        branch_changes=switched,added=p['added'],lost=p['lost'])


if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print(cal.resource(),flush=True)
        result=verify()
        out.mkdir(exist_ok=False)
        write(out/'CHECK.json',result)
        print(result['physical'],result['passed'],result.get('gate'),flush=True)

