"""Post-exit cold accounting and descriptive visibility audit on training centers only."""
from pathlib import Path
import fcntl,os,math
import numpy as np
from t982_verify import process,load
from t969_analysis import query_gpu
import t983_trial as s
from t983_trial import OUT,AUTH,plan,fixed,base,guard,t,read,write
D=base.DOC;R=fixed.RUNS;E=Path(__file__).parent
EXPECTED='17e339fe9b92d68cf67a8aa8678383c0646f01fa284877fed0de8e885397eeda'
REPORT=R/'t983_report'
def visibility(z,p,g,c,who):
    # At the last decision before or at the first observed entry into the cost band.
    hits=(z['ids']==who).sum(1)
    steps=np.flatnonzero(g[:,20+who]<=.1)
    if not len(steps):return dict(entered=False,seen=bool(hits.any()),peak_beams=int(hits.max()))
    b=int(steps[0]);k=min(b//100,len(hits)-1)
    seen=np.flatnonzero(hits[:k+1]);last=int(seen[-1]) if len(seen) else None
    x,y,yaw=z['poses'][k]
    xy=p[100*k-1,7+who*2:9+who*2] if k else c['org'][who]
    dx=xy[0]-x-.48*math.cos(yaw);dy=xy[1]-y-.48*math.sin(yaw)
    a=abs(math.remainder(math.atan2(dy,dx)-yaw,2*math.pi))
    da=math.asin(min(1.,c['radii'][who]/math.hypot(dx,dy)))
    outside=bool(a-da>3*math.pi/4+1.e-6)
    assert not (outside and hits[k])
    return dict(entered=True,time=b*.002,packet=k,seen=last is not None,last=last,visible=bool(hits[k]),outside=outside,
                age_s=None if last is None else (b-100*last)*.002,peak_beams=int(hits[:k+1].max()),
                seen_packets=len(seen),arc_packets=int((hits[:k+1]>=3).sum()),edge_degrees=math.degrees(a-da))
def verify():
    assert fixed.sha(AUTH)==EXPECTED
    d=read(AUTH);s.leases.verify_inputs(d)
    procs=process(OUT,EXPECTED,984721,37998760)
    assert len(procs)==22
    t.check_receipt(plan.ROOT/'LOCAL_READBACK.json')
    a=s.end('audit');data=s.end('score')
    assert a['analysis']==data['analysis'] and a['state']=='AUDIT_PASS' and a['missing']==a['actor_updates']==0
    assert data['raw']==fixed.sha(OUT/'measure/RESULT.json') and a['score_sha']==fixed.sha(OUT/'score/RESULT.json')
    q=d['schedule'];plan.configure(q);assert q==plan.schedule(True)
    meta=query_gpu();frames=0;records=[]
    if meta['enabled']:
        import torch
        torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.15,0)
        meta.update(device=torch.cuda.get_device_name())
    for j,r in enumerate(data['rows']):
        slot,i=plan.LOC['measure'][j];path=OUT/'measure'/f'slot{slot}'/str(i)
        z,p,g=load(path,r);frames+=len(g)
        if meta['enabled']:
            y=torch.as_tensor(g[:,20:23].copy(),device='cuda')
            assert np.array_equal(y.amin(0).cpu().numpy(),g[:,20:23].min(0))
        seed=980000+4*int(r['key'][1:])+int(r['arm']=='b')
        assert r['seed']==seed and np.array_equal(np.tanh(np.asarray(r['mu'])+np.random.default_rng(seed).normal(size=2)*[.4,.31]).astype('f4'),z['actions'][r['fork']])
        records.append(base.pin(path))
    assert frames==a['physics']+len(data['rows'])
    if meta['enabled']:meta.update(frames=frames,peak_bytes=torch.cuda.max_memory_allocated())
    centers=read(plan.ROOT/'score/RESULT.json')['rows'];metrics={};table={}
    for i in range(48):
        key=f'L{i:02d}';c=d['cards'][key]
        z,p,g=load(plan.original(i),centers[i])
        side=int(c['layout']=='rear')
        vis=visibility(z,p,g,c,side)
        rec=dict(key=key,side=c['layout'],clear=centers[i]['clear'],contact=centers[i]['contact'],
                 gap=centers[i]['gap'],vis=vis,source=base.pin(plan.original(i)),groups={})
        for name in plan.GROUP:
            sel=q['table'][i][name];src=sel['source']
            row=a['analysis']['groups'][name]['rows'][i];assert sel['k']==row['k']
            paths=[];draws=[]
            if src is not None:
                if src=='fixed':
                    draws=[centers[i+48*b] for b in (1,2)]
                    paths=[base.pin(plan.original(i,b)) for b in (1,2)]
                else:
                    draws=data['rows'][src:src+2];paths=records[src:src+2]
                assert [u['key'] for u in draws]==[key]*2
                assert row['rescue']==(not rec['clear'] and any(v['clear'] for v in draws))
                assert row['harm']==(rec['clear'] and not all(v['clear'] for v in draws))
                assert row['switch']==(sum(v['clear'] for v in draws)==1)
            rec['groups'][name]=dict(**row,paths=paths,draws=draws)
        table[key]=rec
    for side in ('front','rear','all'):
        x=[v for v in table.values() if side=='all' or v['side']==side]
        vis=[v['vis'] for v in x if v['vis']['entered']]
        age=[r['age_s'] for r in vis if r['age_s'] is not None]
        details=dict(roots=len(x),center_clear=sum(r['clear'] for r in x),entered=len(vis),
            prior_echo=sum(r['seen'] for r in vis),visible=sum(r['visible'] for r in vis),outside=sum(r['outside'] for r in vis),
            age_median=float(np.median(age)) if age else None,age_range=[min(age),max(age)] if age else None,
            trace3=sum(r['arc_packets']>=2 for r in vis),collision=sum(v['contact'] is not None for v in x),
            unsafe_side=sum(v['gap'][int(v['side']=='rear')]<.05 for v in x),groups={})
        for name in plan.GROUP:
            block=[r['groups'][name] for r in x];timings=[r['k']*.2 for r in block if r['status']=='observed']
            summary=a['analysis']['groups'][name][side]
            for fld in ('rescue','harm','active','switch','late'):assert sum(r[fld] for r in block)==summary[fld]
            counts=plan.counts([v for r in block for v in r['draws']])
            assert 2*summary['observed']==counts['n']
            details['groups'][name]=dict(**summary,draws=counts,times=([min(timings),float(np.median(timings)),max(timings)] if timings else None))
        details['same']=sum(r['groups']['event']['source'] is not None and r['groups']['event']['k']==r['groups']['yoked']['k'] for r in x)
        metrics[side]=details
    return dict(registered=EXPECTED,procs=procs,table=table,metrics=metrics,frames=frames,gpu=meta,
        sample=read(OUT/'measure/SAMPLING.json'),source=fixed.sha(OUT/'LOCAL_READBACK.json'),remote_readback=False)
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);s.cal.resource()
        r=verify();REPORT.mkdir();write(REPORT/'DETAIL.json',r)
        print({k:v for k,v in r.items() if k not in ('procs','table')})
