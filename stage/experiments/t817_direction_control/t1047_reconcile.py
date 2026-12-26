"""Retrospective erratum. No fitting, simulator calls or policy changes."""
import fcntl, os, sys, time, math, traceback
from pathlib import Path
import numpy as np
from t1035_audit import R,D,E,ROOT,s,read,write,t,base,guard,workers,_sha,_retired,IdleGPU
HERE=Path(__file__).resolve()
P=R/'t1047_reconcile'
REG=D/'T1047_RECONCILE_AUTHORIZATION.json'
PRO=D/'T1047_RECONCILE_PROTOCOL.md'
s.pilot.OUT=P;s.pilot.AUTH=REG
names=['common','future_full','future_future','temporal','joint','separate','person_contrast']
def check_receipts():
    files=[HERE,PRO,E/'t1043_history_diagnostic.py',E/'t1045_stats.py',E/'t1035_risk.py',E/'t1035_stats.py',D/'T1034_FACTOR_PROTOCOL.md',D/'T1034_FACTOR_SOURCES.md',R/'t1043_history_diagnostic/RESULT.json',R/'t1042_contact_gate/RESULT.json',D/'T1046_SUBMISSION_UPDATE.md',D/'T1046_REVIEW_CHECKLIST.md']
    for num in (1040,1044):
        for n,name in [(num,'factor'),(num+1,'evidence')]:
            q=R/f't{n}_{name}'; seal=q/'LOCAL_READBACK.json';guard();t.check_receipt(seal);files.append(seal)
            auth=D/f'T{n}_{name.upper() if name=="factor" else "BLIND"}_AUTHORIZATION.json';files.append(auth)
            if name=='factor':
                c=read(auth);assert _retired(c['service_pid'],c['service_ticks'])
                files.extend([q/'score/RESULT.json',q/'audit/RESULT.json'])
            else:
                files.extend([q/'FORECAST.json',q/'read/RESULT.json',q/'TRUTH_UNLOCKED.json',q/'forecast/RESULT.json'])
                assert _sha(q/'FORECAST.json')==read(q/'forecast/RESULT.json')['sha']
                assert (q/'FORECAST.json').stat().st_mtime_ns<(q/'read/START.json').stat().st_mtime_ns
            starts=list(q.rglob('START.json'));assert len(starts)==(58 if name=='factor' else 38)
            for f in starts:
                v=read(f);assert _retired(v['pid'],v['ticks']) and read(f.parent/'END.json')['state']=='PASS'
    files.extend([R/'t1041_evidence/STATS.json',R/'t1045_evidence/THRESHOLD_STATS.json'])
    return {base.pin(f):_sha(f) for f in files}
def matrix(rows,pred,gpu):
    h=np.array([r['arms'][2]['pre'] for r in rows]).min(1)
    f=np.array([[r['arms'][j]['future'] for j in [3,2]] for r in rows]).min(2)
    real=np.minimum(h[:,None],f)
    def a(key):return np.array([v['late'][key] for v in pred])
    def diff(v):return v[:,1]-v[:,0]
    y=diff(real);m=a('history');z=a('future').min(2)
    err=1000*np.stack([-y,diff(z)-y,diff(z)-diff(f),diff(a('temporal'))-y,diff(a('joint'))-y,diff(a('separate'))-y,diff(m)-y])
    rms=np.sqrt((err**2).mean(1));gpu.check()
    if gpu.meta['enabled']:
        import torch
        val=torch.tensor(err,device='cuda').square().mean(1).sqrt().cpu().numpy()
        np.testing.assert_allclose(val,rms,rtol=0,atol=1e-10);gpu.check()
    hit=a('hit');ok=(a('joint')>=.05)&(hit<.5);release=ok&(a('breach')[:,None]<.5)
    mask=real>=.05;contact=np.array([[r['arms'][j]['contact'] is not None for j in [3,2]] for r in rows])
    dom=h<=f.min(1);est=m.min(1)<=z.min(1)
    groups=[mask,release,release&mask,release&~mask,release&contact,~release&mask,ok&~release,contact,(hit>=.5)&contact,(hit>=.5)&~contact,(hit<.5)&contact,(hit<0)|(hit>1)]
    return dict(rmse_mm=dict(zip(names,rms.tolist())),counts=np.stack(groups).sum(1).tolist(),history=[int(x.sum()) for x in (dom,est,dom&est,abs(y)<=1e-9,(abs(y)<=1e-9)&(abs(diff(f))>1e-9))],bad=[np.flatnonzero(release[:,j]&~mask[:,j]).tolist() for j in range(2)])
def scalar(num,rows,pred):
    raw=read(R/f't{num}_factor/score/RESULT.json')['rows'];lookup={(r['key'],r['arm']):r for r in raw};assert len(lookup)==256
    hist=[0]*5;counts=[[0,0] for _ in range(12)];bad=[[],[]];sq=[[] for _ in names]
    for i,(r,p) in enumerate(zip(rows,pred,strict=True)):
        guard();assert r['i']==p['i']==i
        a,u=r['arms'][2:];assert a['pre']==u['pre']
        v=p['late'];f=[min(u['future']),min(a['future'])];h=min(u['pre']);ph=min(v['history']);pf=list(map(min,v['future']))
        joint=[];sep=[];gap=[]
        for j,b in enumerate((u,a)):
            q=lookup[f'L{i:02d}',b['arm']];assert q['gap'][2]>.15 and q['gap'][:2]==b['gap']
            assert min(q['gap'])==min(f[j],h) and q['outcome'] in ('arrival','collision')
            safe=q['clear'];collision=q['outcome']=='collision';score=v['hit'][j];alarm=score>=.5
            w=min(v['free'][j]);sep.append(min(w,ph));joint.append(min(ph,0. if alarm else w));gap.append(min(q['gap']))
            plain=not alarm and w>=.05 and ph>=.05;allow=plain and v['breach']<.5
            if allow and not safe:bad[j].append(i)
            for k,val in enumerate([safe,allow,allow and safe,allow and not safe,allow and collision,safe and not allow,plain and not allow,collision,alarm and collision,alarm and not collision,collision and not alarm,not 0<=score<=1]):counts[k][j]+=int(val)
        y=gap[1]-gap[0];dy=f[1]-f[0];df=pf[1]-pf[0]
        for k,e in enumerate([0-y,df-y,df-dy,min(ph,pf[1])-min(ph,pf[0])-y,joint[1]-joint[0]-y,sep[1]-sep[0]-y,v['history'][1]-v['history'][0]-y]):sq[k].append((1000*e)**2)
        for k,val in enumerate([h<=min(f),ph<=min(pf),h<=min(f) and ph<=min(pf),abs(y)<=1e-9,abs(y)<=1e-9 and abs(dy)>1e-9]):hist[k]+=int(val)
    return dict(rmse_mm={n:math.sqrt(math.fsum(a)/64) for n,a in zip(names,sq)},counts=counts,history=hist,bad=bad)
def run(role):
    guard();assert os.sched_getaffinity(0)=={14}
    if role=='register':
        assert not REG.exists() and not P.exists() and workers._resources()[0]==workers.CORES
        write(REG,dict(inputs=check_receipts(),start_ns=time.time_ns(),seconds=600,bytes_max=8388608,actor_updates=0,steps=0,fit=0,cores=workers.topology()));P.mkdir();return
    d=read(REG);s.leases.verify_inputs(d);assert time.time_ns()-d['start_ns']<600e9
    def unit():
        q={};gpu=IdleGPU() if role=='matrix' else None
        for n in (1040,1044):
            folder=R/f't{n+1}_evidence';x=read(folder/'TRUTH_UNLOCKED.json');rows=read(folder/'read/RESULT.json');pred=read(folder/'FORECAST.json')['predictions']
            assert x==dict(rows=rows,predictions=pred) and len(rows)==len(pred)==64
            q[str(n)]=matrix(rows,pred,gpu) if gpu else scalar(n,rows,pred)
        if gpu:q['gpu']=gpu.meta
        return q
    if role in ('matrix','scalar'):s.l.record(P/role,unit);return
    a=s.end('matrix');b=s.end('scalar')
    for n,v in b.items():
        for k in ('counts','history','bad'):assert v[k]==a[n][k]
        for k,m in v['rmse_mm'].items():assert abs(m-a[n]['rmse_mm'][k])<1e-9
    assert round(b['1040']['rmse_mm']['person_contrast'],3)==138.773
    assert round(b['1040']['rmse_mm']['joint'],3)==6.966 and round(b['1044']['rmse_mm']['joint'],3)==7.128
    write(P/'RESULT.json',dict(state='INDEPENDENT_RECOUNT_PASS',panels=b,gpu=a['gpu'],order=['U','A'],count_keys='safe allowed retained unsafe_release contact_release lost blocked_by_breach contact TP FP FN out_of_range'.split(),history_keys='true predicted both true_ties hidden_change'.split(),actor_updates=0,physics=0,fit=0))
    files=[ROOT/f for f in d['inputs']]+[REG]+[f for f in P.rglob('*') if f.is_file()]
    assert sum(f.stat().st_size for f in P.rglob('*') if f.is_file())<d['bytes_max']-65536
    t.receipt(files,P/'LOCAL_READBACK.json');print(read(P/'RESULT.json'))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:run(sys.argv[1])
        except BaseException:
            if P.exists() and not (P/'LOCAL_READBACK.json').exists() and not (P/'FAILURE.json').exists():write(P/'FAILURE.json',dict(error=traceback.format_exc()))
            raise
