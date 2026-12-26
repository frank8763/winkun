"""Post-run accounting only. No simulator, model inference or new geometry queries."""
from collections import Counter,defaultdict
from pathlib import Path
import fcntl,statistics
import t946_calibration as cal
from t946_calibration import OUT,AUTH,PROTO,LAST,read,write,resource,old,fixed,base,t,end,leases
HERE=Path(__file__).resolve()
RECORD=OUT/'DISPOSITION.json'
DOC=base.DOC/'T946_CALIBRATION_RESULTS.md'
def check():
    resource()
    t.check_receipt(OUT/'LOCAL_READBACK.json')
    t.check_receipt(LAST)
    leases.verify_inputs(read(AUTH))
    result=end('main');audit=end('audit')
    assert audit['state']=='AUDIT_PASS' and audit['counts']==result['counts']
    assert result['qualified']==audit['qualified']==False
    assert audit['main_sha']==fixed.sha(OUT/'main/RESULT.json')
    assert fixed.sha(AUTH)=='761f04607bea7e515cd1abfc899496cd1d1e1790116451cc63c0b6674202c323'
    # Independently reapply the registered inequalities and pair the original training ledger.
    levels={};failures=[]
    for g in read(AUTH)['levels']:
        rows=[x for x in result['controls'].values() if x['expect']==g]
        errors=[]
        for r in rows:
            expected=g*1000
            vals=[1000*r[k] for k in ('raw_target','calibrated')]
            err=max(abs(v-expected) for v in vals)
            signs=(not g or (g>0 and not r['contact'] and min(vals)>0) or
                   (g<0 and r['part'] in r['contact'] and max(vals)<0))
            assert r['passed']==bool(err<=2 and signs)
            if not r['passed']:failures.append(r)
            errors.append(err)
        assert len(rows)==16
        levels[str(g)]=dict(n=len(rows),passed=sum(int(r['passed']) for r in rows),
                            any_contact=sum(bool(r['contact']) for r in rows),max_error_mm=max(errors))
    assert len(failures)==2
    train=read(old.OUT/'train/RESULT.json');fit=read(old.OUT/'fit/RESULT.json')['training']
    assert len(train)==len(fit)==96
    by_start=defaultdict(list);lower=[];widths=[];kinds=Counter()
    for j,(x,y) in enumerate(zip(train,fit,strict=True)):
        idx=f'slot{j%16}/{j//16}'
        assert x==read(old.OUT/'train'/idx/'DONE.json')
        assert (x['key'],x['cal']['offset'],x['surface'],x['outcome'],x['stopped_hit'])==(
                y['key'],y['offset'],y['surface'],y['outcome'],y['stop_hit'])
        assert y['active']>0
        stress=result['stress'][idx]
        if stress:
            assert stress['passed'] and not stress['contact'] and stress['raw']==0
            proof=stress['proof']
            assert .05<proof['lo']<=proof['hi']<=proof['lo']+.0001
            widths.append(proof['hi']-proof['lo']);lower.append(proof['lo'])
            kinds[x['outcome']]+=1
        if x['outcome']=='arrival':
            assert stress and y['surface']==0 and y['cost']==1.
            by_start[x['key']].append(idx)
        else:assert x['outcome']=='collision'
    assert len(by_start)==16 and sum(map(len,by_start.values()))==50
    assert len(lower)==87
    return dict(state='CLOSED_CALIBRATION_FAILED',audit='PASS',qualified=False,levels=levels,failures=failures,
        historical_first_zero=dict(by_outcome=dict(kinds),n=len(lower),lower_m_min_median_max=[min(lower),statistics.median(lower),max(lower)],
                                   max_interval_width_m=max(widths),unit='one pair per affected T945 training trace, not whole vehicle minimum'),
        historical_same_arrival_cost=dict(cost=1.,arrival_slots=dict(by_start),counts=dict(Counter(map(len,by_start.values())))),
        physics=0,actor_forwards=0,optimizer_updates=0,engineering_missing=0,
        risk_diagnostic='NOT_STARTED',lead_seconds=None,recall=None,actor_training=False,global_validation=False,ds_rnn=False,
        remote_readback=False,inputs={base.pin(f):fixed.sha(f) for f in
        [AUTH,OUT/'LOCAL_READBACK.json',LAST,old.OUT/'train/RESULT.json',old.OUT/'fit/RESULT.json',HERE]})
if __name__=='__main__':
    assert __debug__
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        record=check()
        assert DOC.is_file()
        write(RECORD,record)
        files=[cal.HERE,HERE,Path(cal.geo.__file__),AUTH,PROTO,DOC,*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<cal.LIMIT-100000
        t.receipt(files,OUT/'LOCAL_READBACK_FINAL.json')
        print(len(files),read(OUT/'LOCAL_READBACK_FINAL.json')['bytes'],record['state'])
