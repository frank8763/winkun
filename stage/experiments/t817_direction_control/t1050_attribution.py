"""Post-hoc decomposition for two sealed readouts. CPU reference; GPU only on a clean lease."""
from pathlib import Path
from itertools import permutations
import fcntl,os,sys,time,math,traceback,statistics
import numpy as np
from t1049_report import lock_check,DIR as PRE
from t1049_audit import R,D,E,ROOT,REG,AUTH,H,OUT,base,s,t,workers,guard,write,read,_sha,_retired,IdleGPU
from t1035_risk import confirm
HERE=Path(__file__).resolve()
DEST=s.pilot.OUT=R/'t1050_attribution'
PIN=s.pilot.AUTH=D/'T1050_ATTRIBUTION_AUTHORIZATION.json'
PROTO=D/'T1050_ATTRIBUTION_PROTOCOL.md'
METRICS=['response_mse','full_mse','U_unsafe','A_unsafe','U_keep','A_keep']
INPUT=[OUT/'FORECAST.json',OUT/'read/RESULT.json',OUT/'test_read/RESULT.json',REG,OUT/'matrix/RESULT.json']
def prepare():
    assert not PIN.exists() and not DEST.exists()
    assert _sha(OUT/'LOCAL_READBACK.json')=='33373ebc8f144d1cb32d13b8a6720c726a2cb86ee519ffbbfe1cfc24bad4a74e'
    assert _sha(PRE/'LOCAL_READBACK.json')=='c1cd314b2b78f82678021c627c13ad411ca46cb35574c353b7d3c007d929d35a'
    a,q,_=lock_check()
    assert a['meta']['n']==len(a['meta']['used'])==64 and a['pairs']['rear']['n']==32 and not q['strict']
    t.check_receipt(PRE/'LOCAL_READBACK.json')
    x=read(PRE/'EXIT_AND_HASH.json');assert _retired(x['pid'],x['ticks'])
    fs=INPUT+[H/'LOCAL_READBACK.json',OUT/'LOCAL_READBACK.json',PRE/'LOCAL_READBACK.json',D/'T1049_RESPONSE_RESULTS.md',
       E/'t1049_report.py',E/'t1049_audit.py',E/'t1035_risk.py',E/'t1006_readback.py',E/'t969_analysis.py',HERE,PROTO]
    assert workers._resources()[0]==workers.CORES and workers.available_gib()>10
    write(PIN,dict(inputs={base.pin(f):_sha(f) for f in fs},seconds=600,bytes_max=16*2**20,starts=64,masks=8,physics=0,
          actor_updates=0,fit=0,posthoc=True,cpu=workers.topology(),start_ns=time.time_ns()))
    DEST.mkdir()

def groups(lo,rows):
    return {'all':np.ones(len(lo),bool),'positive':lo%2==0,'negative':lo%2==1,'front_slow':lo%8<4,'front_fast':lo%8>=4,
        'any_front_contact':np.array([any(rows[i]['arms'][j]['contact']==0 for i in (k,k+2) for j in [2,3]) for k in lo]),
        'no_contact':np.array([all(rows[i]['arms'][j]['contact'] is None for i in (k,k+2) for j in [2,3]) for k in lo])}

def vector(pred,rows,sensor,cards,stats):
    y=np.array([[min(r['arms'][j]['gap']) for j in [3,2]] for r in rows])
    truth=np.diff(y,axis=1).ravel()
    safe=np.array([[r['arms'][j]['clear'] for j in [3,2]] for r in rows])
    lo=np.sort(np.arange(64).reshape(8,4,2)[:,::2,:].ravel());hi=lo+2
    def get(k):return np.array([[v['late'][k] for v in pred[name]] for name in ['base','update']])
    H0=get('history').min(2);B=get('breach');C=get('hit')>=.5;F=get('free').min(3)
    m=np.arange(8);h=m&1;c=m>>1&1;f=m>>2
    out=np.minimum(H0[h,:,None],np.where(C[c],0.,F[f]))
    test=(out>=.05)&(B[h,:,None]<.5)&~C[c]
    err=(out[:,:,1]-out[:,:,0]-truth)*1000
    pair=(err[:,hi]-err[:,lo])**2
    vals=np.column_stack([-pair.mean(1),-(err**2).mean(1),-(test&~safe).sum(1),(test&safe).sum(1)])
    W=np.zeros((3,8))
    for k in range(3):
        for mask in range(8):
            if mask&(1<<k):continue
            w=[1/3,1/6,1/3][mask.bit_count()]
            W[k,mask]-=w;W[k,mask+(1<<k)]+=w
    phi=W@vals;pp=-(W@pair).T
    np.testing.assert_allclose(phi.sum(0),vals[7]-vals[0],atol=1e-9,rtol=0)
    np.testing.assert_allclose(pp.sum(1),pair[0]-pair[7],atol=1e-9,rtol=0)
    gain=pair[0]-pair[7]
    side={}
    for k,mask in groups(lo,rows).items():
        side[k]=dict(n=int(mask.sum()),mean=float(gain[mask].mean()) if mask.any() else None,
            parts=pp[mask].mean(0).tolist() if mask.any() else None)
    card=[cards['cards'][f'L{i:02d}'] for i in range(64)]
    v0,v1=np.abs(np.array([x['paths'][1] for x in card])[:,:,2]).T
    distance=np.abs(np.array([x['org'][1][1]-x['pose'][1] for x in card]))
    ref=np.c_[distance-.8*v0,v1,.2+(distance-v0)/v1]
    measured=np.array([[x['primary'][n][7:10] for x in sensor] for n in ['late','updated']])
    ae=np.abs(measured-ref)*1000
    features={}
    for k,ix in [('all',np.ones(64,bool)),('faster',v1>v0),('slower',v1<v0),('low',np.arange(64)%4<2),('high',np.arange(64)%4>=2)]:
        features[k]=dict(n=int(ix.sum()),median=np.median(ae[:,ix],axis=1).tolist() if ix.any() else None,
                         maximum=ae[:,ix].max(axis=1).tolist() if ix.any() else None)
    with (R.parent/'.stage_gpu.lock').open('rb') as fp:
        try:fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:os.environ['CUDA_VISIBLE_DEVICES']=''
        gpu=IdleGPU()
        if gpu.meta['enabled']:
            import torch
            z=torch.as_tensor(W,device='cuda')@torch.as_tensor(np.column_stack([vals,-pair]),device='cuda')
            np.testing.assert_allclose(z.cpu().numpy(),np.column_stack([phi,pp.T]),atol=1.e-8,rtol=0)
            gpu.check()
    return dict(endpoints=vals[[0,7]].tolist(),phi=phi.tolist(),pair_parts=pp.tolist(),groups=side,
             gains=gain.tolist(),layout=gain.reshape(8,4).mean(1).tolist(),leave=[float(gain[lo//8!=i].mean()) for i in range(8)],
             largest=float(np.abs(gain).max()/np.abs(gain).sum()) if np.abs(gain).sum() else None,features=features,gpu=gpu.meta)

def scalar(pred,rows,sensor,cards,stats):
    # Build the factorial pairs from metadata, without reusing vector row indices.
    lookup={(r['family'],r['variant'],r['side']):r['i'] for r in rows};assert len(lookup)==64
    pairs=[(lookup[g,k,s0],lookup[g,k+1,s0]) for g in range(8) for k in (0,2) for s0 in (1,-1)]
    def value(key):
        errors=[];bad=[0,0];good=[0,0]
        for i,r in enumerate(rows):
            x=[pred['update' if tok in key else 'base'][i]['late'] for tok in 'HCF']
            a={j['arm']:j for j in r['arms']};obs=[];predicted=[]
            for j,arm in enumerate(['unbraked','advance']):
                v=a[arm];obs.append(min(v['gap']))
                hit=x[1]['hit'][j]>=.5
                z=min(x[0]['history']+([0.] if hit else x[2]['free'][j]));predicted.append(z)
                if not hit and x[0]['breach']<.50 and z>=.05:
                    if v['outcome']=='arrival' and min(v['gap'])>=.05:good[j]+=1
                    else:bad[j]+=1
            errors.append(((predicted[1]-obs[1])-(predicted[0]-obs[0]))*1000.)
        pa=[-(errors[j]-errors[i])**2 for i,j in pairs]
        return [statistics.mean(pa),-statistics.mean([v**2 for v in errors]),-bad[0],-bad[1],*good,*pa]
    from functools import lru_cache
    value=lru_cache(None)(value)
    start=value(frozenset());end=value(frozenset('HCF'))
    details={k:[0.]*len(start) for k in 'HCF'}
    for order in permutations('HCF'):
        guard();prev=start;mask=frozenset()
        for k in order:
            mask=mask.union(k);nxt=value(mask)
            for j,(x,y) in enumerate(zip(nxt,prev)):details[k][j]+=(x-y)/6.
            prev=nxt
    assert value.cache_info().currsize==8
    diff=[b-a for a,b in zip(start,end)]
    for j,d in enumerate(diff):assert abs(sum(v[j] for v in details.values())-d)<1.e-8
    gain=diff[6:];parts=[list(x) for x in zip(*[v[6:] for v in details.values()])]
    sub={k:[] for k in ('all','positive','negative','front_slow','front_fast','any_front_contact','no_contact')}
    for n,(i,j) in enumerate(pairs):
        r=rows[i];sub['all'].append(n)
        sub['positive' if r['side']>0 else 'negative'].append(n)
        sub['front_slow' if r['variant']==0 else 'front_fast'].append(n)
        ids=[a['contact'] for t0 in (i,j) for a in rows[t0]['arms'] if a['arm'] in ['unbraked','advance']]
        if 0 in ids:sub['any_front_contact'].append(n)
        if set(ids)=={None}:sub['no_contact'].append(n)
    group={k:dict(n=len(v),mean=statistics.mean(gain[j] for j in v) if v else None,
        parts=[statistics.mean(parts[j][x] for j in v) for x in range(3)] if v else None) for k,v in sub.items()}
    err={k:[] for k in ('all','faster','slower','low','high')}
    for i,r in enumerate(sensor):
        card=cards['cards']['L%02d'%i]
        (t0,_,w0),(_,_,w1)=card['paths'][1]
        y=card['org'][1][1]-card['pose'][1]+w0*t0
        distance=abs(y-w0*.2)
        ref=(distance,abs(w1),t0-y/w1-.8)
        v=[[abs(q-b)*1000 for q,b in zip(r['cold'][key][7:10],ref)] for key in ('late','updated')]
        err['all'].append(v);err['low' if abs(w1)<.25 else 'high'].append(v)
        if abs(w0)!=abs(w1):err['faster' if abs(w1)>abs(w0) else 'slower'].append(v)
    def summarize(v,op):
        return [[op(x[j][i] for x in v) for i in range(3)] for j in range(2)] if v else None
    features={k:dict(n=len(v),median=summarize(v,statistics.median),maximum=summarize(v,max)) for k,v in err.items()}
    family=[rows[i]['family'] for i,j in pairs]
    return dict(endpoints=[start[:6],end[:6]],phi=[v[:6] for v in details.values()],pair_parts=parts,groups=group,gains=gain,
        layout=[statistics.mean(x for x,a in zip(gain,family) if a==k) for k in range(8)],
        leave=[statistics.mean(x for x,a in zip(gain,family) if a!=k) for k in range(8)],
        largest=max(map(abs,gain))/math.fsum(map(abs,gain)) if any(gain) else None,features=features)

def run(role):
    guard()
    if role=='prepare':return prepare()
    cfg=read(PIN)
    assert time.time_ns()-cfg['start_ns']<600e9 and not list(DEST.rglob('FAIL*')) and not (DEST/'LOCAL_READBACK.json').exists()
    s.leases.verify_inputs(cfg)
    if role=='vector':return s.l.record(DEST/role,lambda:vector(*map(read,INPUT)))
    if role=='scalar':return s.l.record(DEST/role,lambda:scalar(*map(read,INPUT)))
    assert role=='close';a=s.end('vector');b=s.end('scalar')
    for k,v in b.items():confirm(v,a[k])
    orig=read(INPUT[-1])
    for m,key in enumerate(['base','update']):
        z=orig['models'][key];ref=[-orig['pairs']['rear'][key]['rmse']**2,-z['rmse']**2,*[-len(v) for v in z['unsafe']],*map(len,z['kept'])]
        np.testing.assert_allclose(a['endpoints'][m],ref,atol=1.e-8,rtol=0)
        np.testing.assert_allclose(b['endpoints'][m],ref,atol=1.e-8,rtol=0)
    assert len(a['layout'])==len(a['leave'])==8 and len(a['gains'])==32
    proof=dict(state='AUDIT_PASS',metrics=METRICS,columns=['history','contact','free'],max_abs_endpoint_gap=float(np.max(np.abs(np.array(a['endpoints'])-np.array(b['endpoints'])))),
          stable=min(a['leave'])>0 or max(a['leave'])<0,pid=os.getpid(),ticks=workers.fixed.base.service.startticks(os.getpid()),fit=0,physics=0,actor_updates=0,remote=False)
    write(DEST/'CHECK.json',proof)
    fs=[HERE,PROTO,PIN]+[p for p in sorted(DEST.rglob('*')) if p.is_file()]
    assert sum(f.stat().st_size for f in fs)<cfg['bytes_max']-2**20
    t.receipt(fs,DEST/'LOCAL_READBACK.json')
if __name__=='__main__':
    assert __debug__
    with (R/'.stage_writer.lock').open('rb') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:run(sys.argv[1])
        except BaseException:
            if DEST.exists() and not (DEST/'LOCAL_READBACK.json').exists():
                write(DEST/('FAILURE_'+sys.argv[1]+'.json'),dict(error=traceback.format_exc()))
            raise

