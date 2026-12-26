"""Post hoc T963 attribution. Reads sealed records only. No policy, fit or dynamics."""
from pathlib import Path
import time,os,fcntl,traceback,math
from collections import Counter
import numpy as np
from t952_trial import fixed,base,read,write,smt,leases,t
from t962_paper_check import available
HERE=Path(__file__).resolve()
RUN=fixed.RUNS/'t963_risk'
OUT=fixed.RUNS/'t963_attribution'
AUTH=base.DOC/'T963_RISK_AUTHORIZATION.json'
ARMS=['brake_minus','brake_plus','drive_minus','drive_plus']
def contrast(v):return (v[2]+v[3]-v[0]-v[1])/2
def classify(v):return int(v>=.005)-int(v<=-.005)
def work(i,until):
    cpu=smt.CPUS[i];os.sched_setaffinity(0,{cpu});available(cpu,until)
    pid=os.getpid();ticks=fixed.base.service.startticks(pid)
    actual=int(Path('/proc/self/stat').read_text().rsplit(') ',1)[1].split()[36])
    assert cpu==actual
    out={}
    for role,tag,n,source in [('train','F',64,'fit'),('test','H',32,'score')]:
        sealed=read(RUN/source/'RESULT.json')
        manifest=read(RUN/role/'RESULT.json')
        for u in range(i,n,16):
            key=f'{tag}{u:02d}';x=sealed[role]['rows'][key]
            arrays=[];hit=[];counts=None
            for a,name in enumerate(ARMS):
                available(cpu,until)
                j=a*n+u
                p=RUN/role/f'slot{i}'/str(j//16)
                d=read(p/'DONE.json');assert d==manifest[j] and d['key']==key and d['arm']==name
                for f,sha in d['hashes'].items():assert fixed.sha(p/f)==sha
                with np.load(p/'trace.npz',allow_pickle=False) as z:
                    ray=[[int((ids==k).sum()) for k in [0,1,2]] for ids in z['ids'][:7]]
                if counts is None:counts=ray
                assert counts==ray and len(counts)==7
                g=np.load(p/'geometry.npy',allow_pickle=False)[600:,20:22].copy()
                assert len(g)==d['steps']-599
                if d['contacts']:
                    for who in d['contacts']:g[-1,int(who[-1])]=0.
                arrays.append(np.clip(g,0.,.25))
                hit.append(bool(d['contacts']))
            limit=min(map(len,arrays))
            short=[float(g[:limit].min()) for g in arrays]
            y=np.array([g.min(axis=0) for g in arrays])
            v=y.min(axis=1)
            assert np.array_equal(np.column_stack((y,v)),[z['gap'] for z in x['arms'].values()])
            delta=contrast(v)
            row=dict(rays=counts,front_arc_count=round(x['x'][7]*7),rear_range_count=round(x['x'][11]*7),
                n_full=4-sum(hit),layout=x['layout'],common_steps=limit-1,observed=v.tolist(),
                contacts=hit,direction=classify(delta),delta=float(delta),common_delta=float(contrast(short)),
                front_delta=float(contrast(y[:,0])),rear_delta=float(contrast(y[:,1])),
                clear=int(sum(v>=.05)))
            if tag=='H':
                an=sealed['analysis'];assert an['keys'][u]==key
                order=[0,1,2,3] if x['x'][0]>0 else [1,0,3,2]
                assert np.array_equal(np.array(an['observed'][u])[order,2],v)
                preds={k:np.array(w[u])[order,2] for k,w in an['predicted'].items()}
                row['predictions']={k:p.tolist() for k,p in preds.items()}
                row['pred_delta']=float(contrast(preds['conditioned']))
            out[key]=row
    write(OUT/f'{i:02d}.json',dict(pid=pid,ticks=ticks,cpu=actual,rows=out))

def group(rows):
    n=len(rows)
    d=dict(n=n,direction=[sum(r['direction']==j for r in rows) for j in (1,-1,0)],
        common_direction=[sum(classify(r['common_delta'])==j for r in rows) for j in (1,-1,0)],
        changed=sum(r['direction']!=classify(r['common_delta']) for r in rows),
        four_complete=sum(r['n_full']==4 for r in rows),
        at_least_one_contact=sum(r['n_full']<4 for r in rows),
        all_contact=sum(r['n_full']==0 for r in rows),
        at_least_one_clear=sum(r['clear']>0 for r in rows),all_clear=sum(r['clear']==4 for r in rows),
        clear_counts=[sum(r['clear']==i for r in rows) for i in range(5)],
        full_front_arcs=sum(r['front_arc_count']==7 for r in rows),
        any_rear_ever=sum(any(v[1] for v in r['rays']) for r in rows),
        rear_at_action=sum(r['rays'][-1][1]>0 for r in rows),
        front_at_action=sum(r['rays'][-1][0]>0 for r in rows),
        opposite_effects=sum(r['front_delta']<=-.005 and r['rear_delta']>=.005 for r in rows),
        opposite_full=sum(r['n_full']==4 and r['front_delta']<=-.005 and r['rear_delta']>=.005 for r in rows))
    if 'predictions' in rows[0]:
        for j,name in [(1,'drive'),(-1,'brake')]:
            v=[r for r in rows if r['direction']==j]
            d[name+'_correct']=sum(j*r['pred_delta']>1e-10 for r in v)
        d['wrong']=[k for k,r in zip([r['key'] for r in rows],rows) if r['direction'] and r['pred_delta']*r['direction']<=1e-10]
    return d

def analyze(rows):
    report={}
    for tag in ('F','H'):
        roots=[dict(r,key=k) for k,r in sorted(rows.items()) if k[0]==tag]
        assert len(roots)==(64 if tag=='F' else 32)
        report[tag]=group(roots)
    complete=[r for r in roots if r['n_full']==4]
    if complete:report['H_complete']=group(complete)
    scores=read(RUN/'score/RESULT.json')['analysis'];metrics=scores['summary']['metrics']
    detail={}
    for name,est in scores['predicted'].items():
        p=np.array(est)*100.;y=np.array(scores['observed'])*100.
        m=metrics[name];e=p[:,:,2]-y[:,:,2]
        level=float(np.mean(e.mean(axis=1)**2))
        center=float(np.mean((e-e.mean(axis=1,keepdims=True))**2))
        assert abs(level+center-m['rmse_cm']**2)<1e-10
        missed=(p[:,:,2]>=5)&(y[:,:,2]<5)
        conflict=(p[:,:,2]>=5)&(p[:,:,:2].min(axis=2)<5)
        assert int(missed.sum())==m['false_safe']
        byid={k:int(a.sum()) for k,a in zip(scores['keys'],missed) if any(a)}
        bad=p[:,:,2]-p[:,:,:2].min(axis=2)
        detail[name]=dict(level_mse_cm2=level,contrast_mse_cm2=center,avg_mse_cm2=level+center,
            level_only_rmse_cm=math.sqrt(level),missed_roots=byid,
            false_safe_contacts=sum(int(z and v>=.05) for r in roots for z,v in zip(r['contacts'],r['predictions'][name])),
            rear_limiting_misses=int((missed&(y[:,:,1]<y[:,:,0])).sum()),
            front_limiting_misses=int((missed&(y[:,:,0]<y[:,:,1])).sum()),
            roots_with_contact=sum(any(r['contacts']) for r in roots),
            inconsistent=int((bad>1.e-8).sum()),inconsistent_5mm=int((bad>.5).sum()),
            inconsistent_5cm_label=int(conflict.sum()),inconsistent_misses=int((missed&conflict).sum()),
            negative_minimum=int((p[:,:,2]<0).sum()),max_excess_cm=float(bad.max()),
            max_possible_improvement_with_level_fixed=1.-math.sqrt(level)/m['rmse_cm'])
    assert max(x['level_mse_cm2'] for x in detail.values())-min(x['level_mse_cm2'] for x in detail.values())<1e-10
    report['error']=detail
    report.update(physics=0,new_fit=0,post_hoc=True,rows=rows)
    return report

def main():
    until=time.monotonic()+300;available(14,until);smt.topology()
    assert not OUT.exists() and read(RUN/'audit_recovered/RESULT.json')['state']=='AUDIT_PASS'
    t.check_receipt(RUN/'LOCAL_READBACK.json')
    while leases.resource_sample()[0]!=set(range(8,16)):
        assert time.monotonic()<until;time.sleep(.5)
    OUT.mkdir()
    files=[HERE,HERE.with_name('t962_paper_check.py'),AUTH,RUN/'LOCAL_READBACK.json',RUN/'score/RESULT.json',RUN/'fit/RESULT.json',RUN/'audit_recovered/RESULT.json',base.DOC/'T963_RISK_PROTOCOL.md',base.DOC/'T963_RISK_SOURCES.md']
    write(OUT/'INPUTS.json',dict(scope='Descriptive T963 attribution. Common window, exposure, false safety, orthogonal error decomposition, partial identification of action margin. No new selection.',
        max_roots=96,max_branches=384,seconds=300,physics=0,updates=0,inputs={base.pin(x):fixed.sha(x) for x in files}))
    kids=[]
    for i in range(16):
        k=os.fork()
        if not k:
            try:work(i,until)
            except BaseException:
                write(OUT/f'FAILED_{i}.json',dict(error=traceback.format_exc()));os._exit(1)
            os._exit(0)
        kids.append(k)
    assert not any([os.waitpid(k,0)[1] for k in kids])
    rows={}
    for i,k in enumerate(kids):
        v=read(OUT/f'{i:02d}.json')
        assert v['pid']==k and v['cpu']==smt.CPUS[i] and fixed.base.service.startticks(k)!=v['ticks']
        assert not set(v['rows']).intersection(rows)
        rows.update(v['rows'])
    leases.verify_inputs(read(OUT/'INPUTS.json'));available(14,until)
    out=analyze(rows);write(OUT/'RESULT.json',out)
    t.receipt([HERE,*sorted(OUT.glob('*.json'))],OUT/'LOCAL_READBACK.json')
    print({k:v for k,v in out.items() if k!='rows'})
if __name__=='__main__':
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
