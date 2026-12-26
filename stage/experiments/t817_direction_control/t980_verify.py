"""Post-exit verification of registered job identity, raw streams, and intervention outcomes."""
from pathlib import Path
import fcntl,os,math
import numpy as np
import t980_trial as s
from t980_trial import OUT,AUTH,plan,fixed,base,guard,t,read,write
from t969_analysis import query_gpu
D=base.DOC;R=fixed.RUNS;E=Path(__file__).parent
EXPECTED='f676fb12358c7c321391b70029484be49e1e363e9a12795ab14d18c874a1c70f'
REPORT=R/'t980_report'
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
def loc(j):
    slot,i=plan.LOC['measure'][j]
    return OUT/'measure'/f'slot{slot}'/str(i)
def verify():
    assert fixed.sha(AUTH)==EXPECTED
    s.leases.verify_inputs(read(AUTH))
    procs=process(OUT,EXPECTED,974101,37817822)
    assert len(procs)==22
    a=s.end('audit');data=s.end('score')
    assert a['analysis']==data['analysis'] and a['state']=='AUDIT_PASS' and not a['missing']
    assert a['actor_updates']==0 and data['raw']==fixed.sha(OUT/'measure/RESULT.json')
    assert a['score_sha']==fixed.sha(OUT/'score/RESULT.json')
    rows=data['rows'];meta=query_gpu();frames=0
    if meta['enabled']:
        import torch
        torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.15,0)
        meta.update(device=torch.cuda.get_device_name())
    table={};checks=[]
    for i in range(48):
        key=f'L{i:02d}';q=[];prefix=None;paths=[];summary=[]
        for k in range(5):
            j=48*k+i;r=rows[j];root=loc(j)
            z,b,g=load(root,r);frames+=len(g)
            if meta['enabled']:
                y=torch.as_tensor(g[:,20:23].copy(),device='cuda')
                assert np.array_equal(y.amin(0).cpu().numpy(),g[:,20:23].min(0))
            assert key==r['key'] and r['arm']==plan.ARMS[k]
            saved=[z['states'][:6],z['actions'][:5],z['ids'][:6],g[:501],b[:500]]
            if prefix is None:prefix=[m.copy() for m in saved]
            assert all(np.array_equal(x,y) for x,y in zip(saved,prefix))
            latent=np.array(rows[i]['mu'])
            if k:latent+=np.random.default_rng(980000+4*i+k-1).normal(size=2)*[.4,.31]
            assert np.array_equal(latent,r['latent']) and np.array_equal(np.tanh(latent).astype('f4'),z['actions'][5])
            pts=b[:,:2];paths.append(pts)
            q.append(r)
            summary.append(dict(source=base.pin(root),code='G' if r['clear'] else 'A' if r['goal'] else 'F' if r['contact']==0 else 'R' if r['contact']==1 else 'T' if r['outcome']=='timeout' else 'X',
              cm=100*min(r['gap']),steps=len(b),action=r['action'],peak=r['peak_at']))
        info=a['analysis']['roots'][key]
        assert info['switches']==sum(q[j]['clear']!=q[j+1]['clear'] for j in (1,3))
        assert info['mixed']==(0<sum(r['clear'] for r in q[1:])<4)
        for l,j in enumerate((1,3)):
            n=min(len(paths[j]),len(paths[j+1]))
            dist=np.linalg.norm(paths[j][:n]-paths[j+1][:n],axis=1)*100
            checks.append(dict(key=key,pair=l,side=info['side'],early_cm=[float(dist[a-1]) if a<=n else None for a in (600,700,1000)],
                 max_cm=float(dist.max()),action_l2=float(np.linalg.norm(np.subtract(q[j]['action'],q[j+1]['action'])))))
        table[key]=dict(side=info['side'],outcomes=summary)
    assert frames==a['physics']+240
    if meta['enabled']:meta.update(frames=frames,peak_bytes=torch.cuda.max_memory_allocated())
    summary={}
    for side in ('front','rear','all'):
        pick=[u for u in checks if side=='all' or u['side']==side]
        summary[side]=dict(n=len(pick),median_peak_cm=float(np.median([u['max_cm'] for u in pick])),
            median_displacement_cm=[float(np.median([u['early_cm'][j] for u in pick if u['early_cm'][j] is not None])) for j in range(3)],
            median_action=float(np.median([u['action_l2'] for u in pick])))
    return dict(procs=procs,table=table,checks=checks,summary=summary,frames=frames,gpu=meta,source=fixed.sha(OUT/'LOCAL_READBACK.json'),
                raw_files=len(read(OUT/'LOCAL_READBACK.json')['members']),sample=read(OUT/'measure/SAMPLING.json'),remote_readback=False)
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);s.cal.resource()
        r=verify();REPORT.mkdir();write(REPORT/'DETAIL.json',r)
        print({k:v for k,v in r.items() if k not in ['procs','table','checks']})
