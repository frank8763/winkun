"""Post-exit verification of registered job identity, raw streams, and intervention outcomes."""
from pathlib import Path
import fcntl,os,math
import numpy as np
import t982_trial as s
from t982_trial import OUT,AUTH,plan,fixed,base,guard,t,read,write
from t969_analysis import query_gpu
D=base.DOC;R=fixed.RUNS;E=Path(__file__).parent
EXPECTED='dee1cad5b9124e4dcc2858d91c4b9668406870dc728436bba68959cdb2a9c71c'
REPORT=R/'t982_report'
def process(root,auth,pid,tick):
    assert fixed.base.service.startticks(pid)!=str(tick)
    procs=[]
    for f in sorted(root.rglob('START.json')):
        u=read(f);assert u['auth']==auth and fixed.base.service.startticks(u['pid'])!=u['ticks']
        procs.append([str(f.relative_to(root)),u['pid'],u['ticks'],u['cpu']])
    assert not list(root.rglob('FAIL*')) and not (root/'STOP').exists()
    t.check_receipt(root/'LOCAL_READBACK.json')
    return procs
def load(root,r):
    guard()
    done=read(root/'DONE.json')
    assert r['key']==done['key'] and r['arm']==done['arm']
    assert all(fixed.sha(root/k)==h for k,h in done['hashes'].items())
    a=np.fromfile(root/'physics.f64','<f8').reshape(-1,17)
    g=np.load(root/'geometry.npy',allow_pickle=False,mmap_mode='r')
    with np.load(root/'trace.npz',allow_pickle=False) as tr:z=dict(tr)
    n=len(a)
    assert n==r['steps']==len(g)-1 and n<=8400 and (n+99)//100==len(z['actions'])==r['decisions']
    dst=np.linalg.norm(a[:,:2]-z['goal'],axis=1)
    contact=int(done['contacts'][0].rsplit('_',1)[-1]) if done['contacts'] else None
    outcome=next(v for v,b in [('collision',contact is not None),('boundary',abs(a[-1,:2]).max()>7.5),('arrival',dst[-1]<=.2),('timeout',n==8400)] if b)
    assert outcome==r['outcome'] and all(dst[:-1]>.20)
    assert contact==r['contact'] and r['stopped']==bool(contact is not None and n>500 and math.dist(a[-501,:2],a[-1,:2])<.025)
    v=g[:,20:23].min(0)
    if contact is not None:v[contact]=0.
    assert v.tolist()==r['gap'] and r['clear']==bool(outcome=='arrival' and min(v)>=.05)
    assert r['goal']==(outcome=='arrival')
    return z,a,g
def verify():
    assert fixed.sha(AUTH)==EXPECTED
    d=read(AUTH);s.leases.verify_inputs(d)
    procs=process(OUT,EXPECTED,975421,37894957)
    assert len(procs)==24
    for z in ['t980_local','t980_report','t981_contrast','t981_report']:t.check_receipt(R/z/'LOCAL_READBACK.json')
    a=s.end('audit');data=s.end('score');fit=s.end('fit')
    assert a['state']=='AUDIT_PASS' and a['actor_updates']==3 and not a['missing'] and a['analysis']==data['analysis']
    assert fixed.sha(OUT/'fit/RESULT.json')==a['refit']['sha']==read(OUT/'test/FIT_SEAL.json')['sha']
    assert all(s.net.digest(v['state'])==v['sha'] for v in fit['models'].values())
    assert fixed.sha(OUT/'score/RESULT.json')==a['score_sha'] and fixed.sha(OUT/'test/RESULT.json')==data['raw']
    table={};meta=query_gpu();frames=0;initial={};act={}
    if meta['enabled']:
        import torch
        torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.15,0)
        meta.update(device=torch.cuda.get_device_name())
    for j,r in enumerate(data['rows']):
        slot,idx=plan.LOC['test'][j];root=OUT/'test'/f'slot{slot}'/str(idx)
        assert base.pin(root)==r['source']
        z,b,g=load(root,r);frames+=len(g)
        if meta['enabled']:
            y=torch.as_tensor(g[:,20:23].copy(),device='cuda')
            assert np.array_equal(y.amin(0).cpu().numpy(),g[:,20:23].min(0))
        k,arm=r['key'],r['arm']
        assert k==f'V{j%32:02d}' and plan.ARMS[j//32]==arm
        assert np.array_equal(initial.setdefault(k,z['states'][0]),z['states'][0])
        act[k,arm]=z['actions'].astype('f8')
        v=table.setdefault(k,dict(layout=d['cards'][k]['layout'],arms={}))
        v['arms'][arm]=dict(**r,code='G' if r['clear'] else 'A' if r['goal'] else 'F' if r['contact']==0 else 'R' if r['contact']==1 else 'T' if r['outcome']=='timeout' else 'X',
              minimum_cm=100*min(r['gap']),time_s=float(g[:,20:23].min(1).argmin()*.002))
    assert frames==a['physics']+128
    summary={};stats=a['analysis'];rng=np.random.default_rng(982)
    sel=np.column_stack([np.array([i for i,r in enumerate(table.values()) if r['layout']==side])[rng.integers(0,16,(10000,16))] for side in ['front','rear']])
    for arm in plan.ARMS:
        rows=[r['arms'][arm] for r in table.values()]
        for f,ids in [('arrival','GA'),('clear','G'),('front','F'),('rear','R'),('timeout','T'),('boundary','X')]:
            assert sum(q['code'] in ids for q in rows)==stats['totals'][arm][f]
        if arm=='centered':continue
        target=[r['arms']['centered'] for r in table.values()]
        for fld in ('goal','clear'):
            v=np.array([int(b[fld])-int(c[fld]) for b,c in zip(target,rows)])
            u=stats['pairs'][arm][fld];assert int(v.sum())==u['net']
            assert u['lost']==[k for k,b in zip(table,v) if b<0] and u['new']==[k for k,b in zip(table,v) if b>0]
            count=v[sel].sum(1)
            assert np.percentile(count*100/32,[2.5,97.5]).tolist()==u['ci_pp']
            if meta['enabled']:
                tc=torch.as_tensor(v,device='cuda')[torch.as_tensor(sel,device='cuda')].sum(1)
                assert np.array_equal(tc.cpu().numpy(),count)
        first=[];later=[];sides={}
        for key in table:
            v=act[key,'centered'];w=act[key,arm];n=min(len(v),len(w))
            first.append(v[0]-w[0]);later.append(abs(v[:n]-w[:n]).mean(0))
        for i,name in enumerate(('front','rear')):
            delta=[100*(r['arms']['centered']['gap'][i]-r['arms'][arm]['gap'][i]) for r in table.values() if r['layout']==name]
            assert len(delta)==16
            sides[name]=dict(up=sum(v>0 for v in delta),down=sum(v<0 for v in delta),median_cm=float(np.median(delta)))
        summary[arm]=dict(first_median_abs=np.median(abs(np.array(first)),0).tolist(),first_decrease=(np.array(first)<0).sum(0).tolist(),
            matched_mean_abs_median=np.median(later,0).tolist(),sides=sides,
            common_seconds_median=float(np.median([.002*(b['steps']-c['steps']) for b,c in zip(target,rows) if b['goal'] and c['goal']])))
    if meta['enabled']:meta.update(frames=frames,peak_bytes=torch.cuda.max_memory_allocated(),bootstrap=10000)
    return dict(procs=procs,rows=table,metrics=stats['totals'],comparisons=summary,frames=frames,gpu=meta,source=fixed.sha(OUT/'LOCAL_READBACK.json'),
               raw_files=len(read(OUT/'LOCAL_READBACK.json')['members']),sample=read(OUT/'test/SAMPLING.json'),remote_readback=False)
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);s.cal.resource()
        r=verify();REPORT.mkdir();write(REPORT/'DETAIL.json',r)
        print({k:v for k,v in r.items() if k not in ['procs','rows']})
