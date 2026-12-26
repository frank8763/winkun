"""Recovery of reporting only. Never call a training, rollout or forecast entry point."""
import fcntl,io,os,time
import numpy as np
from t1033_audit import (s,R,E,D,ROOT,AUTH,REG,PRE,OUT,H,workers,guard,t,write,read,base,ARMS,loc,observation_only,
    _counts,_retired,_ledger,_receipt,_unpack,_sha)
from t1033_stats import evaluate
from t1033_recount import check
FIRST=R/'t1033_reconciliation'
REC=R/'t1033_accounting'
FAIL=REC/'FAILURE_READBACK.json'
NOTE=D/'T1033_CONTACT_ACCOUNTING.md'
def partition(g,hit):
    h=g[:1801,20:22].min(0).tolist()
    f=g[1801:,20:22].min(0).tolist() if len(g)>1801 else None
    if hit is not None:(h if f is None else f)[hit]=0.
    return h,f
def synthetic():
    x=np.ones((1803,23));x[1800,21]=.02;x[1801,20]=-.001
    assert partition(x,0)==([1.,.02],[0.,1.])
    assert partition(x[:1801],1)==([1.,0.],None)
    assert partition(x,None)==([1.,.02],[-.001,1.])
def integrity():
    info=read(AUTH)
    assert _sha(AUTH)=='dc756fb487c038b0b8b04e8a236c625f5cd38fd4a41b80cdc80d17b8fb5f60e8'
    s.leases.verify_inputs(info)
    assert _receipt(H,REG,guard)==info['physical_receipt']
    assert _sha(OUT/'check/FAILED.json')=='04ecbf1c4d2bc6678de46074258c5ecfb63e3d920f8eb19e33af536fe3a73b8c'
    assert _sha(OUT/'FAILURE_check.json')=='8f92ab53034b82af0a4578df84e9cb8b8261f3ea23b9cf0fc9dd41120a8dc67e'
    assert _sha(OUT/'read/RESULT.json')=='ab6a830d911cca49cccbc18a1b8a2f7f83a29d9004c776b4a4d9230435790d02'
    assert _sha(OUT/'FORECAST.json')==s.end('forecast')['sha']=='d2e4f86db7a4681ca61951b594d53dcd4f863934d9a6c92b9c82caf8e4c50c65'
    assert _sha(OUT/'FROZEN.json')==s.end('fit')['frozen']=='628b6a17bbdfac12a6b80e0c9177a9f345e4897962c905c4372f1faf678e00cd'
    assert not (OUT/'check/RESULT.json').exists()
    assert len(list(OUT.rglob('START.json')))==56
    for f in OUT.rglob('START.json'):
        v=read(f);assert _retired(v['pid'],v['ticks']) and _sha(AUTH)==v['auth']
        if f.parent!=OUT/'check':assert read(f.parent/'END.json')['state']=='PASS'
    assert time.time_ns()-info['start_ns']<3600*10**9
    return info
def reconcile():
    guard();synthetic();info=integrity()
    t.check_receipt(FIRST/'FAILURE_READBACK.json')
    x=read(FIRST/'START.json')
    assert (FIRST/'FAILED.json').exists() and _retired(x['pid'],x['ticks'])
    REC.mkdir()
    t.receipt([AUTH,NOTE,E/'t1033_reconcile.py',E/'t1033_accounting.py',D/'T1033_ACCOUNTING_CORRECTION.md',*sorted(FIRST.glob('*.json')),*sorted(p for p in OUT.rglob('*') if p.is_file())],FAIL)
    write(REC/'START.json',dict(pid=os.getpid(),ticks=workers.fixed.base.service.startticks(os.getpid()),cpu=14,inputs=_sha(FAIL),physics=0,forecasts=0,fits=0))
    rows=s.end('read');obs=s.end('test_read');changes=[];ncontacts=0
    phys=read(H/'audit/RESULT.json')
    for i,r in enumerate(rows):
        guard()
        assert r['i']==i and obs[i]['primary']==observation_only(i,False)
        for j,v in enumerate(r['arms']):
            p=loc(i,j);d=read(p/'DONE.json')
            assert d['key']==f'L{i:02d}' and d['arm']==v['arm']==ARMS[j]
            g=np.load(io.BytesIO(_unpack(p,d,'geometry.npy',240)),allow_pickle=False)
            n=len(g)-1;assert n==d['steps']==v['steps']
            hit=v['contact'];h,f=partition(g,hit)
            if hit is not None:
                ncontacts+=1
                assert d['contacts']==['real_circle_obs_'+str(hit)]
                seg=g[:1801] if n<=1800 else g[1801:]
                assert (f if n>1800 else h)[hit]==0.
            else:assert not d['contacts']
            if [h,f]!=[v['pre'],v['future']]:
                assert hit is not None
                old=(v['pre'] if f is None else v['future'])[hit]
                idx=int(np.argmin(seg[:-1,20+hit]))
                assert old<0 and old==seg[idx,20+hit] and idx<len(seg)-1
                assert old==min(0.,float(min(seg[:-1,20+hit])))
                changes.append(dict(i=i,arm=ARMS[j],who=hit,segment='pre' if f is None else 'future',
                    mm=old*1000,raw_min_mm=float(min(seg[:,20+hit]))*1000,prior_steps=len(seg)-1-idx))
                (v['pre'] if f is None else v['future'])[hit]=0.
            assert [h,f]==[v['pre'],v['future']]
            assert (h if f is None else np.minimum(h,f).tolist())==v['gap']
        assert r['arms'][2]['pre']==r['arms'][3]['pre']
    assert len([v for v in changes if v['segment']=='future'])==42
    totals=_counts([v for r in rows for v in r['arms']])
    by={arm:_counts([r['arms'][i] for r in rows]) for i,arm in enumerate(ARMS)}
    assert totals==phys['totals'] and by==phys['analysis']['by_arm'] and ncontacts==totals['collision']
    ledger={k:_ledger(OUT/k,read(OUT/k/'SAMPLING.json')) for k in ('train_read','test_read','read')}
    preds=read(OUT/'FORECAST.json')['predictions']
    result=evaluate(rows,preds);recount=check(result,rows,preds)
    t.check_receipt(FAIL);guard()
    write(REC/'SEGMENTS.json',rows)
    write(REC/'RESULT.json',dict(state='INDEPENDENT_RECONCILIATION_PASS',first_check='FAILED',changes=changes,
        totals=totals,by_arm=by,ledger=ledger,actor_updates=0,missing=0,auxiliary=phys['aux_steps'],independent=recount,**result))
    write(REC/'END.json',dict(state='PASS',result_sha=_sha(REC/'RESULT.json'),segments_sha=_sha(REC/'SEGMENTS.json')))
    print('Read-only reconciliation passed',len(changes),recount)
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:reconcile()
        except BaseException:
            import traceback
            if REC.exists() and not (REC/'END.json').exists():write(REC/'FAILED.json',dict(error=traceback.format_exc()))
            raise
