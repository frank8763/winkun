"""Descriptive checks only, from sealed results. No policy evaluation or fitting."""
import fcntl,os,math,statistics
from pathlib import Path
import numpy as np
import t965_trial as s
from t965_trial import fixed,read,write,t,cal,net,OUT,AUTH,guard,TEST
REPORT=fixed.RUNS/'t965_paper'
def confirm():
    d=read(AUTH);s.leases.verify_inputs(d)
    t.check_receipt(OUT/'LOCAL_READBACK.json')
    procs=[]
    for f in sorted(OUT.rglob('START.json')):
        item=read(f);pid=item['pid']
        assert fixed.base.service.startticks(pid)!=item['ticks']
        procs.append([str(f.relative_to(OUT)),pid,item['ticks'],item['cpu']])
    assert len(procs)==43
    return procs
def details():
    procs=confirm()
    a=read(OUT/'audit_recovered/RESULT.json');fit=read(OUT/'fit/RESULT.json');score=read(OUT/'score/RESULT.json')
    assert a['state']=='AUDIT_PASS' and a['analysis']==score['analysis']
    v=fit['labels'];z=score['labels']
    co={m:net.advantages(v,m,True) for m in net.MODES}
    b,c,d=co.values()
    sides={}
    for i in range(16):
        part=v[i::16]
        assert len({r['key'] for r in part})==1
        sides[part[0]['key']]=dict(status=[r['outcome'] if r['contact'] is None else ('front','rear')[r['contact']] for r in part],
            both_sides=all(any(r['costs'][k]>0 for r in part) for k in (0,1)),
            informative=bool((np.abs(d[i::16]-c[i::16])>1.e-10).any()),
            goal_contrast=len({r['goal'] for r in part})>1)
    traces={};summ={}
    for j,r in enumerate(z):
        guard()
        f=OUT/'test'/f'slot{j%16}'/str(j//16)/'trace.npz'
        row=read(f.with_name('DONE.json'))
        assert fixed.sha(f)==row['hashes']['trace.npz'] and row['key']==r['key'] and row['arm']==r['arm']
        with np.load(f,allow_pickle=False) as y:
            g=traces.setdefault(r['key'],{})
            g[r['arm']]=y['actions'].astype('f8')
    cards=read(AUTH)['cards']
    for arm in TEST:
        rows=[r for r in z if r['arm']==arm]
        summary={}
        for side in ('front','rear'):
            part=[r for r in rows if cards[r['key']]['layout']==side]
            assert len(part)==16
            summary[side]=s.counts(part)
        summary['mean_first']=np.mean([g[arm][0] for g in traces.values()],axis=0).tolist()
        summary['mean_episode']=np.mean([g[arm].mean(0) for g in traces.values()],axis=0).tolist()
        summary['median_success_s']=statistics.median(r['steps']*.002 for r in rows if r['goal']) if any(r['goal'] for r in rows) else None
        summ[arm]=summary
    pairs={}
    for arm in TEST[:-1]:
        records=[]
        for k,g in traces.items():
            u,w=g['split'],g[arm];n=min(len(u),len(w))
            diff=abs(u[:n]-w[:n])
            left,right=({r['arm']:r for r in z if r['key']==k}[m] for m in ('split',arm))
            records.append(dict(key=k,first=diff[0].tolist(),mean=diff.mean(0).tolist(),peak=diff.max(0).tolist(),
                same=left['outcome']==right['outcome'] and left['contact']==right['contact'],
                gap_delta_mm=(min(left['gap'])-min(right['gap']))*1000,steps_delta=left['steps']-right['steps']))
        pairs[arm]=dict(median_first_abs=np.median([r['first'] for r in records],0).tolist(),
            median_mean_abs=np.median([r['mean'] for r in records],0).tolist(),
            max_abs=np.max([r['peak'] for r in records],0).tolist(),same=sum(r['same'] for r in records),records=records)
    arms={arm:[('G' if r['clear'] else 'A' if r['goal'] else 'F' if r['contact']==0 else 'R' if r['contact']==1 else 'T')
                    for r in z if r['arm']==arm] for arm in TEST}
    assert all(len(x)==32 for x in arms.values())
    return dict(scope='post hoc, no optimization, no physics',dead_processes=procs,
        train_structure=sides,changed_draws=int((abs(c-d)>1.e-10).sum()),cosine_CD=float(c@d/np.linalg.norm(c)/np.linalg.norm(d)),
        norm_relative=float(np.linalg.norm(c-d)/np.linalg.norm(c)),test_structure=summ,action_pairs=pairs,
        arms=arms,sampling={m:read(OUT/m/'SAMPLING.json') for m in ('train','test')},
        waits={str(f.relative_to(OUT)):read(f)['wait'] for f in OUT.rglob('END.json') if read(f)['wait']})
if __name__=='__main__':
    assert os.sched_getaffinity(0)=={14}
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);cal.resource()
        result=details()
        REPORT.mkdir()
        write(REPORT/'DETAIL.json',result)
        print('Verified',len(result['dead_processes']),result['arms'])

